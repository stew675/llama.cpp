#include "common-reduce.cuh"
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-moe-weighted-reduction.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common-arch.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda-instrument.cuh"
#include "common-rdna-host.cuh"
#include "ggml-cuda/inkling2.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fp8.cuh"
#include "ggml-cuda/fattn-qsa.cuh"
#include "ggml-cuda/indexer-topk.cuh"
#include "ggml-cuda/kv-pool.cuh"
#include "ggml-cuda/indexer-score.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/gdn-conv.cuh"
#include "ggml-cuda/gdn-conv-store.cuh"
#include "ggml-cuda/ple-conv.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/internal-ops.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmb.cuh"
#include "ggml-cuda/moe-expert-cache.h"
#include "ggml-cuda/moe-split-prefill-plan.h"
#include "ggml-cuda/cpy-batch.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mm.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/ggml-cuda-gdn-arms.cuh"   // the GDN family's SSM fusion arms (patch-restructure T4: H-1)
#include "ggml-cuda/tq.cuh"
#include "ggml-cuda/mmvq-wmma.cuh"
#include "ggml-cuda/mmf32.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/norm-gated.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/hc-mix.cuh"
#include "ggml-cuda/hyperconn.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml.h"

#include <algorithm>
#include <numeric>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#if !defined(_WIN32)
#include <execinfo.h>   // backtrace (the GGML_CUDA_POOL_TRACE diagnostic; POSIX only)
#endif
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <cerrno>
#include <cstring>
#include <sys/mman.h>
#endif
#include "ggml-cuda-try-fuse.cuh"
#include "ggml-cuda-vmm.h"
#include "ggml-cuda-vmm-region.h"
#include "ggml-cuda-moe-cache-hooks.cuh"
#include "ggml-cuda-arena.cuh"
#include "gtt-expert-store.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

// The CURRENT device as a position in this library's device table -- the index space every caller of this
// function uses (`ctx->device`, `ggml_cuda_info().devices[i]`, a buffer type's `device`).  The HIP/CUDA runtime
// reports its own ORDINAL, which r401's per-arch filter renumbers (issue #415), so translate it through the
// inverse table `ggml_cuda_init()` builds.  One library serving the whole visible set -- a plain source build,
// every image before r401 -- maps every ordinal to itself, so its behaviour does not move.
int ggml_cuda_get_device() {
    int physical;
    CUDA_CHECK(cudaGetDevice(&physical));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (physical >= 0 && physical < GGML_CUDA_MAX_DEVICES && info.physical_to_device[physical] >= 0) {
        return info.physical_to_device[physical];
    }

    // The current runtime device is not one this library serves: each variant library owns its own ordinal
    // set, so another library in this process can be the one that made its device current.  There is no table
    // entry to name it, so answer with entry 0 rather than an index past `devices[]` -- which is what the raw
    // ordinal was on a filtered table (issue #415: `devices[1]` on a one-entry table read a garbage
    // `warp_size` of 0, i.e. a zero-width block dimension and `ROCm error: invalid configuration argument` on
    // the first kernel launch).
    static std::once_flag unresolved_warned;
    return 0;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static bool ggml_cuda_register_host_enabled() {
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int def = 1;
#else
    // pinning the mmap'd model hung or slowed some Linux systems (#6149), and the open kernel modules cannot pin read-only memory
    const int def = 0;
#endif
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_REGISTER_HOST", def) != 0 && !ggml_cuda_pinned_memory_disabled();
    return enabled;
}

bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

// Issue/TODO #42: shared device-allocation helper.  It yields the lowest-priority MoE expert-cache
// arena when an allocation cannot otherwise be satisfied, so EVERY device allocation inherits the same
// fail-soft policy (defined in ggml-cuda.cu).  The slab query is declared here because the slab itself
// is defined further down this TU.
bool ggml_cuda_slab_active(int device);
bool ggml_cuda_slab_enabled();

cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device);

// Opt-in device budget: refuse an allocation that would leave the device with less than
// GGML_CUDA_MIN_FREE_MIB free (0 = off, the default).  The failure is reported exactly like a driver
// out-of-memory, so every fail-soft path above it (the MoE arena's shrink/release, the workspace pool's
// flush, the FA staging stand-down) runs unchanged and the run ends with a clear message.
//
// WHY: on Windows/WDDM a device allocation that over-commits is NOT refused -- it is paged into shared
// system memory and the loss surfaces later, as `unspecified launch failure` or a bugcheck inside dxgkrnl
// (issue #219: a 16 GiB card, a 12 GiB model and -c 65536).  `cudaMemGetInfo` still reports the real
// budget there, so a floor set below the card's usable VRAM keeps the process off that path.  On Linux
// the same config does not fault: it aborts with `ROCm error: out of memory`.  (The "~30x slower in a
// narrow band" that r135 saw here is NOT an over-commit: HIP refuses an allocation that does not fit and
// never demotes a resident working set, and what a squeezed driver does instead is migrate another
// client's buffers out of VRAM, which costs this run PCIe time -- measured and closed as TODO #103,
// archive/work/vram-limit-103/.)  Either way the floor makes the outcome deterministic instead.
//
// Skipped while the movable-boundary slab is armed: the slab parks nearly all of the device's free VRAM
// by design, so a floor read from `cudaMemGetInfo` would refuse every legitimate outside-the-slab
// allocation on an MoE config.
    static const long long floor_mib = [] {
        const char * env = getenv("GGML_CUDA_MIN_FREE_MIB");
        return env != nullptr ? atoll(env) : 0;
    }();
    if (floor_mib <= 0 || ggml_cuda_slab_enabled()) {
        return false;
    }
    size_t f = 0;
    size_t t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;   // fail-soft: never invert a working run on a driver hiccup
    }
    const size_t floor = (size_t) floor_mib << 20;
    if (f >= size + floor) {
        return false;
    }
    static bool warned = false;
        warned = true;
static void ggml_cuda_low_free_warn(int device, size_t size, size_t free_b, size_t total_b) {
    static const long long low_mib = [] {
        const char * env = getenv("GGML_CUDA_LOW_FREE_MIB");
        return env != nullptr ? atoll(env) : 512;
    }();
    if (low_mib <= 0 || ggml_cuda_slab_enabled()) {
        return;
    }
    if (free_b >= ((size_t) low_mib << 20)) {
        return;
    }
    static bool warned[GGML_CUDA_MAX_DEVICES] = {};
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || warned[device]) {
        return;
    }
    warned[device] = true;
    GGML_LOG_WARN("%s: device %d is at its VRAM limit: %.2f MiB free of %.2f MiB after a %.2f MiB allocation.  "
                  "The next growth can fail with out-of-memory (on Windows/WDDM the allocation is paged "
                  "instead and a later access can fault -- issue #219), and a driver that has to migrate "
                  "another client's buffers to make room costs this run PCIe time.  Lower -c / -ub / -ngl or "
                  "use a smaller quant; GGML_CUDA_MIN_FREE_MIB=<MiB> turns this into a deterministic refusal "
                  "first.  (Diagnostic only -- silence it with GGML_CUDA_LOW_FREE_MIB=0.)\n",
}

// One-shot report for a device allocation the driver refused after the MoE-arena yield above it has already
// tried.  It names the free/total and the run's low-water mark, which is what turns "ROCm error: out of
// memory" into something actionable.  The slab's own message is more specific, so this stands down for a
// slab-armed device.
static void ggml_cuda_oom_warn(int device, size_t size) {
    if (ggml_cuda_slab_enabled()) {
        return;
    }
    static bool warned[GGML_CUDA_MAX_DEVICES] = {};
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || warned[device]) {
        return;
    }
    warned[device] = true;
    size_t f = 0;
    size_t t = 0;
    const bool measured = cudaMemGetInfo(&f, &t) == cudaSuccess;
    if (!measured) {
        (void) cudaGetLastError();
    }
    GGML_LOG_WARN("%s: a %.2f MiB device allocation failed on device %d: %.2f MiB free of %.2f MiB, run "
                  "low-water mark %.2f MiB.  Lower -c / -ub / -ngl or use a smaller quant; "
                  "GGML_CUDA_MIN_FREE_MIB=<MiB> refuses earlier with a message like this one, and "
                  "GGML_CUDA_LOW_FREE_MIB (default 512) warns before the run reaches this state.\n",
                  __func__, size / 1024.0 / 1024.0, device, f / 1024.0 / 1024.0, t / 1024.0 / 1024.0,
                  ggml_cuda_free_min_bytes(device) / 1024.0 / 1024.0);
}

// Diagnostic (GGML_CUDA_SLAB_STATS): the largest single allocation made through the device-allocation
// choke point AFTER the slab became active.  Everything counted here is outside the slab by construction,
// so it is the number to compare against the reserve: the 400 MiB Meta all-reduce temp that a 70k-token
// prefill needs was invisible in the old accounting.  Relaxed max, one update per allocation.
static std::atomic<size_t> g_outside_alloc_max[GGML_CUDA_MAX_DEVICES];
// Largest allocation the choke point REFUSED after the slab became active: this is the number to compare
// against the outside reserve (a failed 400 MiB Meta all-reduce temp is the symptom of a short reserve).
static std::atomic<size_t> g_outside_fail_max[GGML_CUDA_MAX_DEVICES];
// Low-water mark of the free VRAM OUTSIDE the slab, per device, sampled at every large device allocation
// and at every slab stats point (GGML_CUDA_SLAB_STATS).  This is the real margin the reserve gives: the
// wide-arm / wide-drop lines only bracket the prefill, the dip can be in the middle of it.
static std::atomic<size_t> g_free_min[GGML_CUDA_MAX_DEVICES];
static std::atomic<bool>   g_free_min_set[GGML_CUDA_MAX_DEVICES];

void ggml_cuda_free_min_sample(int device, size_t free_b) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
        size_t first = 0;
        (void) g_free_min[device].compare_exchange_strong(first, free_b, std::memory_order_relaxed);
        g_free_min_set[device].store(true, std::memory_order_relaxed);
    while (free_b < prev &&
           !g_free_min[device].compare_exchange_weak(prev, free_b, std::memory_order_relaxed)) {
    }
}

    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
static void ggml_cuda_outside_fail_note(int device, size_t size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || size < ((size_t) 1 << 20)) {
        return;
    }
    if (!ggml_cuda_slab_active(device)) {
        return;
    }
    while (size > prev && !g_outside_fail_max[device].compare_exchange_weak(prev, size, std::memory_order_relaxed)) {
    }
}

static void ggml_cuda_outside_alloc_note(int device, size_t size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || size < ((size_t) 1 << 20)) {
        return;
    }
    while (size > prev && !g_outside_alloc_max[device].compare_exchange_weak(prev, size, std::memory_order_relaxed)) {
    }
}

cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);   // the floor reads the free VRAM of the CURRENT device
        return cudaErrorMemoryAllocation;
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, ggml_cuda_get_physical_device(device));
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    if (err == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        // OPEN 2 slab: with the movable-boundary slab the arena's physical is MAPPED INTO the slab, so
        // freeing a table returns its bytes to the slab's free list -- never to the driver -- and ROCm
        // will not unmap a sub-range of the slab's single mapping.  Churning the cache here cannot make
        // the retry succeed and only throws away residency, so say what actually helps instead: whatever
        // this allocation needs must have been reserved OUTSIDE the slab at creation time.
        // Issue #136 (item D): guard on the predicate that chose the arena backing (`use_slab` is the
        // global `ggml_cuda_slab_enabled()`), not the failing device's own slab.  When the slab is armed
        // the arena's physical is mapped into it on every device, so freeing tables cannot return bytes to
        // the driver and the stand-down loop below only throws residency away.  (`ggml_cuda_slab_active`
        // let a device whose slab failed to initialise enter that loop even though every table is
        // slab-backed.)
        if (ggml_cuda_slab_enabled()) {
            GGML_LOG_WARN("%s: %.2f MiB allocation failed on device %d while the movable-boundary slab holds "
                          "the VRAM; the arena cannot yield physical back to the driver.  Raise "
                          "GGML_CUDA_SLAB_RESERVE_MIB (or disable the slab with GGML_CUDA_SLAB=0) so the "
                          "weights / KV cache / workspaces stay outside it.\n",
                          __func__, size / 1024.0 / 1024.0, device);
            moe_cache_validate("device-malloc-yield");
            ggml_cuda_outside_fail_note(device, size);
            return err;
        }
        // WIP r42 (TODO #42) fail-soft policy at the ONE choke point every device allocation can share.
        // The MoE expert-cache arena is the LOWEST-priority VRAM consumer, so it yields -- largest table
        // first (usually a few hundred MiB is enough for a grow-in-place realloc), then whole -- before an
        // allocation is allowed to fail.  Measured: the compute buffer's growth, the mmq workspace pool
        // (`ggml_cuda_pool_leg::alloc`) and the Q8_1 cache arena (`q8_1_cache_get`) can each be the
        // allocation that runs when the arena holds the last free VRAM, so patching them one by one is a
        // losing game; the policy belongs here.  Every allocator that already has its own recovery (the
        // workspace pool flushes its cached blocks) keeps it -- this simply adds the arena to the pool of
        // things that can be given back.  Nothing changes when the cache is off.
        while (moe_cache_shrink_step(device)) {
            GGML_LOG_WARN("%s: %.2f MiB allocation failed on device %d; shrank the MoE arena and retrying\n",
                          __func__, size / 1024.0 / 1024.0, device);
            err = cudaMalloc(ptr, size);
            (void) cudaGetLastError();
        }
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            if (moe_cache_release_arena()) {
                GGML_LOG_WARN("%s: %.2f MiB allocation still failed on device %d; released the MoE arena and retrying\n",
                              __func__, size / 1024.0 / 1024.0, device);
                err = cudaMalloc(ptr, size);
            }
        }
        // OPEN 2 debug validator (no-op unless MOE_EXPERT_CACHE_VALIDATE is set): catch a cache the
        // stand-down left inconsistent before the next graph reads it.
        moe_cache_validate("device-malloc-yield");
    }
    if (err == cudaSuccess) {
        ggml_cuda_outside_alloc_note(device, size);
        // Low-water mark of the free VRAM, sampled on every config (until r167 only a slab-armed MoE run
        // tracked it, and only GGML_CUDA_SLAB_STATS printed it), plus the one-shot GGML_CUDA_LOW_FREE_MIB
        // warning from the same reading.  The 16 MiB gate is deliberate: `cudaMemGetInfo` is a driver call,
        // and the workspace pool's misses (the only frequent caller) are mostly small transients -- a card
        // reaches the limit through its large allocations, which are what this samples.  Measured cost of
        // the gate: a 15.8k-token prefill on the 27B GSQ arm is neutral within run-to-run noise versus the
        // pre-r167 binary (archive/work/vram-limit-103/).
        if (size >= ((size_t) 16 << 20)) {
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                ggml_cuda_free_min_sample(device, fb);
                ggml_cuda_low_free_warn(device, size, fb, tb);
            } else {
                (void) cudaGetLastError();
            }
        }
    } else {
        ggml_cuda_outside_fail_note(device, size);
        ggml_cuda_oom_warn(device, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}

// r401: this library's device arch list (set from CMAKE_HIP_ARCHITECTURES by ggml/src/ggml-hip/
// CMakeLists.txt), i.e. one `libggml-hip-<arch>.so` variant.  A device whose parsed id is not in the list
// is NOT exposed by this library, which is what lets several per-arch libraries coexist in one process:
// `ggml_backend_score()` reports the number of served devices, so the loader skips a library that can
// serve none, and a machine with 3 architectures registers 3 registries and uses all 3 GPUs.
//
// No define (an arch-agnostic build) = serve every device, i.e. the pre-r401 behaviour.
static bool ggml_cuda_device_served(const int cc) {
#ifndef GGML_CUDA_DEVICE_ARCHES
    GGML_UNUSED(cc);
    return true;
#else
    static const std::vector<int> served = [] {
        const std::string list = GGML_CUDA_DEVICE_ARCHES;  // e.g. "gfx1200,gfx1201"
        std::vector<int> out;
        size_t pos = 0;
        while (pos < list.size()) {
            size_t comma = list.find(',', pos);
            if (comma == std::string::npos) {
                comma = list.size();
            }
            std::string arch = list.substr(pos, comma - pos);
            const size_t first = arch.find_first_not_of(" \t");
            const size_t last  = arch.find_last_not_of(" \t");
            if (first != std::string::npos) {
                arch = arch.substr(first, last - first + 1);
                out.push_back(ggml_cuda_parse_id(arch.c_str()));
            }
            pos = comma + 1;
        }
        return out;
    }();
    return std::find(served.begin(), served.end(), cc) != served.end();
#endif
}

#endif // defined(GGML_USE_HIP)

// r496 (issue #485): a cuBLAS handle is not free, and its cost is paid once per CUDA CONTEXT, not once per
// process.  Measured on gfx1201 with `wip/vram-headroom-audit/hipalloc-trace.so` (the reporter's own
// instrument, see the issue) on a Qwen4-35B-A3B + mmproj run: the first GEMM of a context allocates
//   32 MiB  inside librocblas   (rocBLAS's own device memory; boundable via ROCBLAS_DEVICE_MEMORY_SIZE)
//   25 MiB  inside libhipblaslt (not controllable)
//    8 MiB  inside libhipblaslt (not controllable)
//   32 MiB  llama.cpp's own `cublasSetWorkspace` buffer
// = 97 MiB per context, so a multimodal run (the mtmd clip context + the text context) pays ~194 MiB -- on a
// 16 GiB card that is the difference between a prefill that fits and one that does not.  It multiplies by the
// device count on a split (`-sm tensor`/`-sm layer` reach cuBLAS per device) and by the stream count.
//
// The two the delivery owns are bounded here; both are default-ON with a kill switch (=0), because both were
// measured value-neutral: the same greedy text and the same encode/prefill rate with 32 MiB as with 8.
//   GGML_CUDA_CUBLAS_WS_MIB       -- llama.cpp's own workspace (default 8, was a flat 32 on HIP)
//   GGML_CUDA_ROCBLAS_DEVMEM_MIB  -- exported as ROCBLAS_DEVICE_MEMORY_SIZE (default 8, rocBLAS's own is 32)
int ggml_cuda_cublas_ws_mib() {
    static const int mib = [] {
        const char * e = getenv("GGML_CUDA_CUBLAS_WS_MIB");
        return e != nullptr ? atoi(e) : 8;
    }();
    return mib > 0 ? mib : 0;
}

// What ROCBLAS_DEVICE_MEMORY_SIZE resolves to (0 = rocBLAS left alone), for the census line.
long ggml_cuda_rocblas_devmem_mib() {
    static const long mib = [] {
        const char * env = getenv("ROCBLAS_DEVICE_MEMORY_SIZE");
        const long long bytes = env != nullptr ? atoll(env) : 0;
        return bytes > 0 ? (long) (bytes >> 20) : 0L;
    }();
    return mib;
}

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    // r496 (issue #485): bound rocBLAS's own device memory for every context of this process.  rocBLAS reads
    // ROCBLAS_DEVICE_MEMORY_SIZE when it creates a handle (the first GEMM of a context), so exporting it here --
    // from the backend's init, before any handle exists -- needs no API call and no ROCm version dependency.
    // A value the user exported themselves always wins; GGML_CUDA_ROCBLAS_DEVMEM_MIB=0 leaves rocBLAS alone.
    // See ggml_cuda_cublas_ws_mib() above for the measurement and the rest of the per-context cost.
#if defined(GGML_USE_HIP)
    {
        static const bool once = [] {
            const char * e = getenv("GGML_CUDA_ROCBLAS_DEVMEM_MIB");
            const long   mib = e != nullptr ? atol(e) : 8;
            if (mib > 0) {
                char buf[32];
                snprintf(buf, sizeof(buf), "%lld", (long long) mib << 20);
#if defined(_WIN32)
                // no "set if absent" spelling on Windows: the getenv guard is the closest equivalent (this is
                // single-threaded init, so the gap is harmless)
                if (getenv("ROCBLAS_DEVICE_MEMORY_SIZE") == nullptr) {
                    _putenv_s("ROCBLAS_DEVICE_MEMORY_SIZE", buf);
                }
#else
                setenv("ROCBLAS_DEVICE_MEMORY_SIZE", buf, /*overwrite =*/ 0);
#endif
            }
            return true;
        }();
        (void) once;
    }
#endif

    // the physical device ids this library serves, in order (identity except for a filtered per-arch library)
    int served_ids[GGML_CUDA_MAX_DEVICES] = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    for (int id = 0; id < info.physical_device_count; id++) {
        served_ids[id] = id;
    }

#if defined(GGML_USE_HIP)
    // r401: this library serves ONLY the architectures it was compiled for (a per-arch variant library; no
    // define = serve everything).  Filter the DEVICE TABLE here, never just the registry: the whole library
    // indexes devices by position in this table (`ggml_cuda_info().device_count`), so a filtered registry on
    // an unfiltered table is an inconsistency -- measured as `GGML_ASSERT(index < ctx->devices.size())` in
    // ggml_backend_cuda_reg_get_device on a box where an iGPU shares the machine with a served card, and it
    // is also what makes `HIP_VISIBLE_DEVICES` pinning unnecessary on those boxes.
    int n_physical = 0;
    for (int id = 0; id < info.physical_device_count; id++) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, id) != cudaSuccess) {
            continue;
        }
        const int cc = ggml_cuda_parse_id(prop.gcnArchName);
        if (!ggml_cuda_device_served(cc)) {
            GGML_LOG_INFO("%s: device %d (%s) is not served by this backend library (arch list: %s)\n",
                          __func__, id, prop.gcnArchName,
#ifdef GGML_CUDA_DEVICE_ARCHES
                          GGML_CUDA_DEVICE_ARCHES
#else
                          "<any>"
#endif
            );
            continue;
        }
        served_ids[n_physical++] = id;
    }
    if (n_physical < info.physical_device_count) {
        GGML_LOG_INFO("%s: serving %d of %d physical device(s) -- this library covers its own architectures\n",
                      __func__, n_physical, info.physical_device_count);
    }
    info.physical_device_count = n_physical;
#endif

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].physical_device = served_ids[id % info.physical_device_count];
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    // r410 (issue #415): the INVERSE of the mapping above -- which table position each runtime ORDINAL names.
    // `ggml_cuda_get_device()` needs it to translate the runtime's current ordinal into the table position
    // every caller indexes by.  A (virtual) device that shares its physical GPU with siblings resolves to the
    // FIRST of them, which is what the pre-r401 code did implicitly when an ordinal was also a position.
    for (int p = 0; p < GGML_CUDA_MAX_DEVICES; ++p) {
        info.physical_to_device[p] = -1;
    }
    for (int id = 0; id < info.device_count; ++id) {
        const int p = info.devices[id].physical_device;
        if (p >= 0 && p < GGML_CUDA_MAX_DEVICES && info.physical_to_device[p] < 0) {
            info.physical_to_device[p] = id;
        }
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, served_ids[id]));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    CUDA_CHECK(cudaDriverGetVersion(&info.driver_version));
    CUDA_CHECK(cudaRuntimeGetVersion(&info.runtime_version));
    GGML_LOG_INFO("%s: driver %d.%d, runtime %d.%d\n", __func__,
                  info.driver_version / 1000, info.driver_version % 1000 / 10,
                  info.runtime_version / 1000, info.runtime_version % 1000 / 10);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
#if defined(GGML_USE_VMM) || defined(GGML_USE_HIP)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
#endif // defined(GGML_USE_VMM) || defined(GGML_USE_HIP)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        // Fork divergence from PR #24233 (restored prop.integrated on HIP builds): the CUDA
        // host-buffer path (zero-copy UMA weights) it enables on APUs corrupts full-model
        // results under async execution on this box (PPL 5.9243 -> 8.51+ without
        // HIP_LAUNCH_BLOCKING).  Upstream reverted #24233 in #28604 (2026-09-08), making
        // forced-integrated-false the upstream default again.
        //
        // Re-tested 2026-09-23 (closing-the-gap host-buffer investigation): the corruption was
        // the scheduler reading a host-resident graph input in place; see the host-input guard
        // in ggml_backend_sched_buffer_supported().  With that guard the real flag is stable on
        // this box, and it is what lets an APU gather the input embeddings on the GPU (no CPU
        // backend dispatch) while the embedding weights stay in zero-copy host memory.
        // GGML_FORCE_NO_INTEGRATED=1 restores the previous default for A/B and bisection.
#if defined(GGML_USE_HIP)
        static const bool force_no_integrated = getenv("GGML_FORCE_NO_INTEGRATED") != nullptr;
        info.devices[id].integrated = force_no_integrated ? false : prop.integrated;
#else
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
#endif
        // the cached type follows the same forced value as `integrated` (see the fork divergence above):
        // a `GGML_FORCE_NO_INTEGRATED` run must not still be classified as an IGPU
        info.devices[id].type       = info.devices[id].integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
        // Name the device the way the registry and `-dev` name it (`ROCm<runtime ordinal>`, issue #413), never
        // by this library's TABLE POSITION: with one library per architecture each library renumbers its own
        // table from 0, so a two-library log printed "Device 0" twice for two different GPUs and a reader could
        // not tell which device a line was about (issue #453 follow-up).
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#elif defined(GGML_USE_HGGC)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_HGGC + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
        // CUDA 13 dropped compute_61, so the Pascal code can only be compiled with an older toolkit
        GGML_LOG_INFO(
            "Consider compiling with CUDA 12, -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing (CUDA 13 cannot compile for compute_61).\n");
#else
        GGML_LOG_INFO(
            "Consider compiling with -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing.\n");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            if (info.physical_to_device[id] < 0) {
                continue;
            }
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
static std::atomic<uint64_t> g_cuda_graph_mem_gen[GGML_CUDA_MAX_DEVICES];

void ggml_cuda_graph_mem_freed(int device) {
    g_cuda_graph_mem_gen[device]++;
}

// Free-VRAM floor for the workspace pool's first attempt (the current device).  With host-expert tables in the
// MoE expert cache, letting the pool take a device down to ~40 MiB free left the slab extension's arena tables
// overwritten with live data (pinned -sm layer, the greedy decode right after a 61k prefill).  We have not found
// what writes there; keeping 512 MiB free avoids the state.  GGML_CUDA_POOL_MIN_FREE_MIB sets the floor (0 = off).
static bool ggml_cuda_pool_floor_refuses(size_t size) {
    // read the value once: a cached getenv() pointer is not safe on Windows (the CRT buffer is reused)
    static const long long floor_env_mib = [] {
        const char * env = getenv("GGML_CUDA_POOL_MIN_FREE_MIB");
        return env != nullptr ? atoll(env) : -1;
    }();
    const size_t floor = floor_env_mib >= 0 ? (size_t) floor_env_mib << 20 : (moe_cache_floor_active() ? (size_t) 512 << 20 : 0);
    if (floor == 0 || size < ((size_t) 1 << 20)) {
        return false;
    }
    size_t f = 0;
    size_t t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return f < size + floor;
}

static bool ggml_cuda_graph_capture_active();

// wip/slab-transient-absorption: physical retained by the workspace pools, per device.  `pool_leg` keeps
// every freed block cached (up to 256) and the VMM pool never unmaps, so this is the pool high-water --
// one of the outside-slab consumers the slab headroom pays for.  Diagnostic only (GGML_CUDA_SLAB_STATS).
static std::atomic<size_t> g_pool_mapped[GGML_CUDA_MAX_DEVICES];

    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
static std::atomic<size_t> g_pool_wide_bytes[GGML_CUDA_MAX_DEVICES];
static std::atomic<size_t> g_pool_wide_blocks[GGML_CUDA_MAX_DEVICES];
// bytes the armed band REFUSED (diagnostic: those stay outside the slab as pool high-water).
static std::atomic<size_t> g_pool_wide_refused[GGML_CUDA_MAX_DEVICES];

    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
void ggml_cuda_pool_wide_refused_reset(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    g_pool_wide_refused[device].store(0, std::memory_order_relaxed);
}

// wip/slab-transient-absorption (step 2b): the WIDE-PHASE pool redirect's shared policy.  Both pools use it
// (see `ggml_cuda_pool_leg` and `ggml_cuda_pool_vmm`).
static bool ggml_cuda_pool_wide_enabled() {
    // Kill switch / A-B knob (default ON; set to 0 to keep every pool allocation outside the slab).
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_POOL_WIDE");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static bool ggml_cuda_pool_wide_debug() {
    static const bool on = getenv("GGML_CUDA_POOL_WIDE_DEBUG") != nullptr;
    return on;
}

static size_t ggml_cuda_pool_wide_min_bytes() {
    // The band rounds a block up to the slab unit (the VMM granularity, 2 MiB here), so a tiny
    // allocation would cost a whole unit of the band.  Only sizes at or above one unit are worth
    // redirecting; the many small prefill scratch blocks stay in the pool.
    static const size_t v = [] {
        const char * e = getenv("GGML_CUDA_POOL_WIDE_MIN_MIB");
        const long long mb = e ? atoll(e) : 1;
        return (size_t) (mb > 0 ? mb : 1) << 20;
    }();
    return v;
}

struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;
    // wip/slab-transient-absorption (step 2b): concurrent wide-band blocks one pool can hold.  The band
    // serves the LARGE prefill temporaries (>= GGML_CUDA_POOL_WIDE_MIN_MIB), a handful at a time; when the
    // table is full the block is handed straight back to the band instead of being handed out untracked.

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
static bool ggml_cuda_pool_trace_on() {
    static const bool on = getenv("GGML_CUDA_POOL_TRACE") != nullptr;
    return on;
}

struct ggml_cuda_pool_trace_entry {
    size_t      size = 0;
    size_t      off  = 0;
    std::string trace;
};

struct ggml_cuda_pool_trace_map {
    std::map<void *, ggml_cuda_pool_trace_entry> m;
};

static ggml_cuda_pool_trace_map & ggml_cuda_pool_trace() {
    static thread_local ggml_cuda_pool_trace_map t;
    return t;
}

struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif
    // wip/flash-next-prefill: the WIDE-PHASE redirect.  The legacy pool has served its large prefill temporaries
    // from the slab's wide band since wip/slab-transient-absorption, and the comment above
    // `ggml_cuda_pool_leg::alloc` states the design consequence ("the workspace pool's large temporaries now live
    // in the slab") -- but on a VMM build (the default on
    // gfx1201) `new_pool_for_device` returns THIS pool, so every large temporary came out of the slab
    // headroom instead and became permanent pool high-water.  Measured consequence (2026-11-26, Flash-Next
    // GSQ-RCO-IQ3_XXS, `-sm tensor -dev ROCm0,ROCm1 -ncmoe 47 --host-experts pool`, `-ub 8192`): free VRAM at
    // the wide arm 1201/1211 MiB, this pool at 108 MiB and asking for a 225 MiB scratch, 192 MiB free on the
    // card -> `HipVMM Failure: out of memory` and exit 134, on BOTH transports (the gather arm too), i.e. a
    // 2-card tensor split could not run this shape at all.  `GGML_CUDA_SLAB_RESERVE_MIB=4096` worked around it
    // (3028 t/s) by withholding 2.5 GiB more from the arena -- the alternative to fixing it here.
    bool wide_routing = true;
    static const int MAX_WIDE = 64;
    struct ggml_cuda_wide_block {
        void * ptr  = nullptr;
        size_t size = 0;   // the REQUESTED size, i.e. what `free` is handed back
        size_t gen  = 0;   // the band generation the block was served in (stale detection)
    };
    ggml_cuda_wide_block wide_blocks[MAX_WIDE];
    int n_wide = 0;

    bool set_wide_routing(bool on) override {
        const bool prev = wide_routing;
        wide_routing = on;
        return prev;
    }

    // wip/flash-next-prefill: serve `size` from the slab's wide band, bookkeeping it so `free`
    // recognises it.  Returns nullptr when the band cannot take it (not armed, pinned off, small, a capture is
    // active, or the band is full) -- the caller then reports/aborts as it did before.
    // `force` ignores the size floor: it is used on the GROWTH-FAILURE path, where any block at all is
    // better than aborting a correct run -- a 128 B scratch still needs a whole VMM granularity (2 MiB) of
    // backing, and with the card 54 MiB from full that create is what failed (measured 2026-11-26 on the
    // 2-card staged arm: the run completed its generation and died on the first decode step's pool growth).
    void * wide_try_alloc(size_t size, size_t * actual_size, bool force = false) {
        if (!wide_routing || (!force && size < ggml_cuda_pool_wide_min_bytes()) ||
            !ggml_cuda_pool_wide_enabled() || ggml_cuda_graph_capture_active() || n_wide >= MAX_WIDE ||
            !ggml_cuda_slab_wide_available(device)) {
            return nullptr;
        }
        size_t gen = 0;
        void * p = ggml_cuda_slab_wide_aux_alloc(device, size, &gen);
        if (p == nullptr) {
            if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
                g_pool_wide_refused[device].fetch_add(size, std::memory_order_relaxed);
            }
            return nullptr;
        }
        wide_blocks[n_wide].ptr  = p;
        wide_blocks[n_wide].size = size;
        wide_blocks[n_wide].gen  = gen;
        n_wide++;
        wide_account(+1, (long long) size);
        if (ggml_cuda_pool_wide_debug()) {
            GGML_LOG_WARN("%s pool[%d]: wide-band alloc %.3f MiB -> %p (live %d, the pool could not grow)\n",
                          __func__, device, (double) size / 1048576.0, p, n_wide);
        }
        *actual_size = size;
        return p;
    }

    void wide_account(int delta_blocks, long long delta_bytes) {
        if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
            return;
        }
        if (delta_blocks > 0) {
            g_pool_wide_blocks[device].fetch_add((size_t) delta_blocks, std::memory_order_relaxed);
        } else if (delta_blocks < 0) {
            g_pool_wide_blocks[device].fetch_sub((size_t) -delta_blocks, std::memory_order_relaxed);
        }
        if (delta_bytes != 0) {
            g_pool_wide_bytes[device].fetch_add((size_t) delta_bytes, std::memory_order_relaxed);
        }
    }

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
            if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
                g_pool_mapped[device].fetch_sub(pool_size, std::memory_order_relaxed);
            }
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            // wip/flash-next-prefill: a workspace-pool growth that the driver refuses is a VRAM exhaustion, and
            // a bare `CU_CHECK` here aborts with the driver's `out of memory` string, which made a 2-card
            // `-sm tensor` host-expert arm unrunnable: the arm is correct and fast, it just asked for its scratch
            // when the card was 192 MiB from full.  A failed transient must be FAIL-SOFT
            // (`MANIFESTS.md`, the optional-transient rule), so the scratch is taken from the slab's wide band
            // -- the region a prefill already claims -- while that band is armed; if there is no band either,
            // abort with the sizes (the bare driver string named none of them).
            const hipError_t cerr = cuMemCreate(&handle, reserve_size, &prop, 0);
            if (cerr != hipSuccess) {
                (void) cudaGetLastError();
                void * band = wide_try_alloc(size, actual_size, /*force=*/true);
                if (band != nullptr) {
                    return band;
                }
                size_t free_b = 0, total_b = 0;
                CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                GGML_ABORT("HipVMM Failure: out of memory\n"
                           "  the workspace pool on device %d cannot grow by %.1f MiB "
                           "(pool already %.1f MiB of %.1f MiB VA, this request %.1f MiB)\n"
                           "  device %d has %.1f MiB free of %.1f MiB, and the slab's wide band has no room "
                           "either (armed=%d, routing=%d)\n"
                           "  (%s)\n",
                           device, (double) reserve_size / 1048576.0,
                           (double) pool_size / 1048576.0, (double) CUDA_POOL_VMM_MAX_SIZE / 1048576.0,
                           (double) size / 1048576.0,
                           device, (double) free_b / 1048576.0, (double) total_b / 1048576.0,
                           (int) ggml_cuda_slab_wide_available(device), (int) wide_routing,
                           hipGetErrorString(cerr));
            }

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;
            if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
                g_pool_mapped[device].fetch_add(reserve_size, std::memory_order_relaxed);
            }

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        const size_t off = pool_used;
        pool_used += size;

#if !defined(_WIN32)
        if (ggml_cuda_pool_trace_on()) {
            void * bt[16];
            const int  n = backtrace(bt, 16);
            char ** syms = backtrace_symbols(bt, n);
            std::string trace;
            for (int i = 0; i < n; i++) {
                trace += syms[i];
                trace += '\n';
            }
            if (syms != nullptr) { ::free(syms); }   // `free` is the pool member in this scope
            ggml_cuda_pool_trace().m[ptr] = { size, off, std::move(trace) };
        }
#endif

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    // The bump stack's newest live allocation is `pool_addr + pool_used`; a wide-band block was never part of
    // the bump stack at all, so it is never the newest (its own free path is order-independent).
    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        for (int i = 0; i < n_wide; i++) {
            const size_t size_b = wide_blocks[i].size;
            const size_t gen    = wide_blocks[i].gen;
            n_wide--;
            wide_blocks[i] = wide_blocks[n_wide];
            wide_blocks[n_wide] = {};
            wide_account(-1, -(long long) size_b);
            if (ggml_cuda_pool_wide_debug()) {
                GGML_LOG_WARN("%s pool[%d]: wide-band free  %.3f MiB <- %p (live %d, gen %zu/%zu)\n",
                              __func__, device, (double) size_b / 1048576.0, ptr, n_wide, gen,
                              ggml_cuda_slab_wide_aux_gen(device));
            }
            if (gen != ggml_cuda_slab_wide_aux_gen(device)) {
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: freeing a wide-band block (%.2f MiB) from a dead "
                                  "generation: a pool allocation outlived the prefill band\n",
                                  device, (double) size / 1048576.0);
                }
                return;
            }
            ggml_cuda_slab_wide_aux_free(device, ptr, size_b);
            return;
        }

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations.
        //
        // Diagnose BEFORE the assert: `pool_used` alone says "wrong", not "what".  stderr (not the log) because
        // this runs on the abort path, from destructors, where the log callback may already be gone.
        const size_t off_expect = pool_used;   // the LIFO top, after the decrement
        const size_t off_actual = (size_t) ((char *) ptr - (char *) pool_addr);
        if (ptr != (void *) ((char *)(pool_addr) + off_expect)) {
            fprintf(stderr, "%s: device %d: pool free OUT OF ORDER: freeing %zu bytes at offset %zu, but the LIFO "
                    "contract expects the newest allocation at offset %zu (live extent %zu).  A pool block was "
                    "freed below a live one: look for a plain allocation made before a pool block in the same "
                    "scope, or a pool_stack push/pop that does not nest\n",
                    __func__, device, size, off_actual, off_expect, pool_used + size);
#if !defined(_WIN32)
            if (ggml_cuda_pool_trace_on()) {
                auto & tr = ggml_cuda_pool_trace().m;
                auto show = [&](const char * what, void * p) {
                    const auto it = tr.find(p);
                    if (it == tr.end()) {
                        fprintf(stderr, "  %s %p: no recorded allocation\n", what, p);
                        return;
                    }
                    fprintf(stderr, "  %s %p: %zu bytes at offset %zu, allocated from:\n%s",
                            what, p, it->second.size, it->second.off, it->second.trace.c_str());
                };
                show("the block being freed", ptr);
                show("the block ON TOP (must be freed first)", (void *) ((char *)(pool_addr) + off_expect));
            }
#endif
            fflush(stderr);
        }
#if !defined(_WIN32)
        if (ggml_cuda_pool_trace_on()) {
            ggml_cuda_pool_trace().m.erase(ptr);
        }
#endif
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()),
    internal_async(std::make_unique<ggml_cuda_internal_async>()) {
}

#ifdef USE_CUDA_GRAPH
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(const void * first_node_ptr, int64_t time_now) {
// The key is (first node, token width, weight identity, structural signature) -- a superset of upstream's
// bare first_node_ptr -- so decode, the speculative verify widths and per-layer subgraphs each keep their own
// captured graph.  Out of line here because the eviction/insert path needs the complete `ggml_cuda_graph`,
// which lives in graph.cuh.
    // Give all cached graphs 10s to be reused after an idle period, without updating each graph.
    if (!cuda_graphs.empty() && time_now - last_graph_use_time >= 10'000'000) {
        next_graph_eviction_time = time_now + 10'000'000;
    }
    last_graph_use_time = time_now;

    // Sweep every 5s during active use, evicting graphs unused for at least 10s.
    if (time_now >= next_graph_eviction_time) {
        next_graph_eviction_time = time_now + 5'000'000;
        for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
            if (it->first != first_node_ptr && time_now - it->second->last_used_time >= 10'000'000) {
                it = cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto it = cuda_graphs.find(first_node_ptr);
    auto it = cuda_graphs.find(key);
    if (it == cuda_graphs.end()) {
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
        // P1-1: hard cap on the number of cached graph entries.  TTL-only eviction (10 s idle) bounds the
        // lifetime of a stale entry, not how many distinct shapes a burst of requests / a growing context
        // leaves resident at once (every n_kv 256-cell bucket is a distinct entry, e.g. 85 splits x 2
        // buckets on 2x R9700 -sm layer).  Inserting above the cap evicts the least-recently-used entry
        // (the eviction destroys the ggml_cuda_graph and its captured instances via cudaGraphExecDestroy).
        // GGML_CUDA_GRAPH_MAX_ENTRIES overrides the default (see graph-cache-lru.h).
        it = cuda_graphs.emplace(key, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

static void ggml_cuda_async_input_flush_done(int device, cudaStream_t stream);   // GGML_CUDA_ASYNC_INPUT_LAZY_DONE, below

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    ggml_cuda_mmb_fp8_log_census(device);
    ggml_cuda_mmb_release_all();
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    // wip/slab-transient-absorption: steady-state accounting for the headroom campaign (gated on
    // GGML_CUDA_SLAB_STATS).  Printed before the transients are released, so it reports the live layout.
    ggml_cuda_slab_log_stats(device, "context-exit");

    if (q8_1_arena != nullptr) {
        CUDA_CHECK(cudaFree(q8_1_arena));
    }
    for (char * p : q8_1_arena_retired) {
        CUDA_CHECK(cudaFree(p));
    }
    if (hc_q8_cnt != nullptr) {
        CUDA_CHECK(cudaFree(hc_q8_cnt));
    }
    if (hc_down_done != nullptr) {
        CUDA_CHECK(cudaFree(hc_down_done));
    }
    if (gdn_ng_cnt != nullptr) {
        CUDA_CHECK(cudaFree(gdn_ng_cnt));
    }
    if (moe_glu_q8_cnt != nullptr) {
        CUDA_CHECK(cudaFree(moe_glu_q8_cnt));
    }
    if (moe_red_cnt != nullptr) {
        CUDA_CHECK(cudaFree(moe_red_cnt));
    }
    ggml_cuda_fattn_kq_blocks_free(*this);   // the shared FA KV-group bitmap (GGML_CUDA_FA_KQ_BLOCKS_REUSE)
    {
        // the GDN norm-gate census (GGML_CUDA_FUSE_GDN_NORM_GATE_CENSUS=1): decisions counted at the gate node, once
        // per host walk, so a replayed graph adds nothing.  [2] is non-zero only with GGML_CUDA_FUSE_GDN_NORM_GATE_SILU=0.
        static const bool census = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_NORM_GATE_CENSUS"); return e != nullptr && atoi(e) != 0; }();
        if (census) {
            const char * e = getenv("GGML_CUDA_FUSE_GDN_NORM_GATE_SILU");
            GGML_LOG_WARN("GDN_NORM_GATE_CENSUS dev=%d silu=%s fused sigmoid=%llu silu=%llu declined silu=%llu\n", device,
                          e == nullptr || atoi(e) != 0 ? "on" : "off", (unsigned long long) gdn_norm_gate_census[0],
                          (unsigned long long) gdn_norm_gate_census[1], (unsigned long long) gdn_norm_gate_census[2]);
        }
    }
    {
        static const bool census = [] { const char * e = getenv("GGML_CUDA_TQ_CENSUS"); return e != nullptr && atoi(e) != 0; }();
        if (census) {
            GGML_LOG_WARN("TQ_CENSUS dev=%d mul_mat small=%llu mma=%llu get_rows=%llu vec=%llu vec_fused=%llu\n", device,
                          (unsigned long long) tq_census[0], (unsigned long long) tq_census[1], (unsigned long long) tq_census[2],
                          (unsigned long long) tq_census[3], (unsigned long long) tq_census[4]);
        }
    }
        // the routed-expert k-quant GEMM census (GGML_CUDA_MOE_KQ_CENSUS=1): see moe_kq_census in common.cuh
        static const bool census = [] { const char * e = getenv("GGML_CUDA_MOE_KQ_CENSUS"); return e != nullptr && atoi(e) != 0; }();
                          device, (unsigned long long) moe_kq_census[0], (unsigned long long) moe_kq_census[1],
                          (unsigned long long) moe_kq_census[2], (unsigned long long) moe_kq_census[3],
                          (unsigned long long) moe_kq_census[4], (unsigned long long) moe_kq_census[5],
    h2d_stage_free();

    for (int i = 0; i < GGML_CUDA_MAX_STREAMS; ++i) {
        if (fattn_stage[i] != nullptr && !fattn_stage_slab[i]) {
            CUDA_CHECK(cudaFree(fattn_stage[i]));
        }
    }

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    // Release the splice-gather ring before its streams go away: the events were recorded on them.
    for (auto & s : splice_pin_ring) {
        if (s.ev != nullptr) { (void) cudaEventSynchronize(s.ev); CUDA_CHECK(cudaEventDestroy(s.ev)); }
        if (s.buf != nullptr) { CUDA_CHECK(hipHostFree(s.buf)); }
    }
    splice_pin_ring.clear();
    // a lazy done event still pending on one of these streams is recorded before the stream goes away
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                ggml_cuda_async_input_flush_done(i, streams[i][j]);
            }
        }
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

// wip/adaptive-kv-stream-comparison: the stage's pinned transport mirror and its device ring (defined with the
// KV region, below).
struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    bool slab_view = false;
    // The size this view REQUESTED (what bounds its tensor layout) and its base offset in the slab work
    // region; together they form the boundary contribution `ggml_cuda_slab_work_release` removes.
    size_t slab_need = 0;
    size_t slab_off  = 0;
    // wip/kv-residency (TODO #117): the buffer is backed by a grow-only VMM region (provider P1 for the KV
    // cache).  `dev_ptr` is the region's base, `size` (on the ggml_backend_buffer) is the VA reservation and
    // only the mapped units hold physical.  The region owns the VA *and* the physical, so freeing the buffer
    // frees it here instead of a cudaFree.
    ggml_cuda_vmm_region * vmm_region = nullptr;
    // wip/kv-residency (TODO #118) A2: the windowed KV -- W cells resident, the rest of the used extent in
    // pinned system RAM.  0 = no window.  The slide's two watermarks are PER TENSOR (see
    // `vmm_tens`): the boundary is a cell count, and a tensor split can give two tensors of the same cache
    // different row lengths, so one byte boundary shared by all of them is wrong in both directions (it
    // short-maps the shorter tensors -- a GPU fault -- and runs past the region end on the last one).
    size_t kv_resident_cells = 0;
    size_t kv_lead_bytes     = 0;   // MAX over the tensors of the unit-aligned spill boundary (debug only)
    size_t kv_dev_bytes      = 0;   // MAX over the tensors of the unit-aligned VRAM watermark (debug only)
    bool   kv_tail_logged    = false;
    // The layout of every tensor placed in the region, so a cell-count grow can compute each tensor's
    // [off + s*nb2, off + s*nb2 + n_cells*nb1) extent without knowing anything about the KV cache.  The two
    // watermarks live here, not on the context: `nb1` is one cell of THIS tensor, and a tensor split shards
    // the KV row by ratio, so two tensors of one cache legitimately have different `nb1` (an uneven ratio
    // rounds each sharded row to its own head grid: measured `-ts 24/16` on a 27B gives 1024 B and 512 B rows
    // in the SAME region).
    struct vmm_tens {
        size_t   off;        // the tensor's place in the region
        size_t   nb1;        // one cell
        size_t   nb2;        // one stream
        int64_t  ne2;        // streams
        int64_t  cells;      // cells per stream
        size_t   lead_bytes; // the unit-aligned spill boundary inside one stream of this tensor
        size_t   dev_bytes;  // the unit-aligned VRAM watermark inside one stream of this tensor
    };
    std::vector<vmm_tens>  vmm_tensors;
    // wip/adaptive-kv-stream-comparison (DESIGN §2.1/§2.4): the stage's pinned transport mirror -- one
    // `thp`-shaped segment per region tensor, refreshed when the window slides.  Allocated lazily on the
    // first slide, so a non-windowed region pays nothing.  nullptr until then.
    std::string name;

#ifdef GGML_USE_HIP
    // hipMemcpyAsync() from pageable memory keeps the source range mapped for DMA.
    // For mmap() models this can exceed the resident memory limit and hang (ggml-org/llama.cpp#19482).
    // Stage large uploads through a 2x1 MiB pinned buffer on two streams.
    // Stream ordering synchronizes each host memcpy with its H2D DMA.

    static constexpr size_t staged_memcpy_min_bytes  = 128 * 1024 * 1024;
    static constexpr size_t staged_memcpy_chunk_size =   1 * 1024 * 1024;

    struct upload_chunk {
        char       * dst;
        const char * src;
        size_t       row_size;
        size_t       stride_src;
        size_t       n_rows;
    };

    static void upload_memcpy(void * user_data) {
        auto * c = (upload_chunk *) user_data;
        if (c->stride_src == c->row_size || c->n_rows == 1) {
            memcpy(c->dst, c->src, c->row_size * c->n_rows);
        } else {
            for (size_t r = 0; r < c->n_rows; r++) {
                memcpy(c->dst + r*c->row_size, c->src + r*c->stride_src, c->row_size);
            }
        }
    }

    std::mutex   staged_mutex;
    cudaStream_t staged_stream   = nullptr;
    char *       staged_host_buf = nullptr;

    bool memcpy_host_to_device_staged(
            char * dst, size_t stride_dst,
            const char * src, size_t stride_src,
            size_t row_size, size_t n_rows, cudaStream_t stream) {
        if (row_size == 0 || n_rows == 0) {
            return true;
        }

        std::lock_guard<std::mutex> lock(staged_mutex);

        if (staged_host_buf == nullptr) {
            staged_host_buf = (char *) ggml_cuda_host_malloc(2 * staged_memcpy_chunk_size);
            if (staged_host_buf == nullptr) {
                return false;
            }
        }

        if (staged_stream == nullptr) {
            if (cudaStreamCreateWithFlags(&staged_stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }

        cudaStream_t strm[2] = { stream, staged_stream };
        std::vector<upload_chunk> chunks;

        if (row_size < staged_memcpy_chunk_size && n_rows > 1) {
            const size_t rows_per_chunk = staged_memcpy_chunk_size / row_size;
            const size_t n_chunks       = (n_rows + rows_per_chunk - 1) / rows_per_chunk;
            chunks.reserve(n_chunks);

            for (size_t r = 0, i = 0; r < n_rows; r += rows_per_chunk, i++) {
                const size_t chunk_rows = std::min(rows_per_chunk, n_rows - r);
                const int    s          = i % 2;
                char *       h          = staged_host_buf + s*staged_memcpy_chunk_size;

                chunks.push_back({ h, src + r*stride_src, row_size, stride_src, chunk_rows });
                CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                if (stride_dst == row_size) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst + r*stride_dst, h, row_size*chunk_rows, cudaMemcpyHostToDevice, strm[s]));
                } else {
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        dst + r*stride_dst, stride_dst, h, row_size, row_size, chunk_rows, cudaMemcpyHostToDevice, strm[s]));
                }
            }
        } else {
            const size_t chunk_size     = std::min(row_size, staged_memcpy_chunk_size);
            const size_t chunks_per_row = (row_size + chunk_size - 1) / chunk_size;
            chunks.reserve(n_rows * chunks_per_row);

            for (size_t r = 0; r < n_rows; r++) {
                for (size_t c = 0; c < chunks_per_row; c++) {
                    const size_t nbytes = std::min(chunk_size, row_size - c*chunk_size);
                    const int    s      = (r*chunks_per_row + c) % 2;
                    char *       h      = staged_host_buf + s*staged_memcpy_chunk_size;

                    chunks.push_back({ h, src + r*stride_src + c*chunk_size, nbytes, nbytes, 1 });
                    CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                    CUDA_CHECK(cudaMemcpyAsync(dst + r*stride_dst + c*chunk_size, h, nbytes, cudaMemcpyHostToDevice, strm[s]));
                }
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(strm[0]));
        CUDA_CHECK(cudaStreamSynchronize(strm[1]));

        return true;
    }
#endif // GGML_USE_HIP

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
#ifdef GGML_USE_HIP
        if (staged_host_buf != nullptr) {
            CUDA_CHECK(cudaFreeHost(staged_host_buf));
        }
        if (staged_stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(staged_stream));
        }
#endif // GGML_USE_HIP
        if (vmm_region != nullptr) {
            ggml_cuda_vmm_region_free(vmm_region);   // unmaps its units and releases the VA
            vmm_region = nullptr;
            return;
        }
        if (slab_view) {
            ggml_cuda_slab_work_release(device, slab_off, slab_need);   // the slab owns the region; the slack may go to the arena
            return;
        }
        // A compute buffer allocated from the slab is a VIEW (handled above); everything else here is a
        // plain cudaMalloc pointer.
        // P2-2: a captured graph may bake this VA as a kernel argument (weights / KV / scratch), so a
        // plain cudaFree invalidates in-flight graphs exactly like a pool or slab free does.
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_cuda_async_input_drain(int device);   // GGML_CUDA_ASYNC_INPUT_BATCH, defined with the async input ring below

// A row-block DEVICE->HOST read, defined with the 2-D interfaces below.  The CUDA buffer's own 2-D read reaches it
// long before that, because this backend never issues a 2-D D2H into host memory (see the definition).
static void ggml_cuda_rows_to_host(int device, const char * name, const char * src, void * data, size_t size,
        size_t n_copies, size_t stride_tensor, size_t stride_data, cudaStream_t stream, bool sync);

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    ggml_cuda_async_input_drain(ctx->device);   // a queued upload into this buffer must not run after it is freed
    ggml_cuda_mmb_fp8_invalidate_buffer(buffer, ctx->device, ctx->dev_ptr, buffer->size);
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_async_input_drain(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}
struct ggml_cuda_async_input_origin {
    cudaStream_t stream       = nullptr;   // the issuing stream (`cudaStreamPerThread`: a sentinel, not an identity)
    cudaEvent_t  ev           = nullptr;   // recorded after the last per-copy upload on `stream`
    bool         pending      = false;
    cudaEvent_t  done_ev      = nullptr;   // recorded on `done_stream` when that graph_compute returns
    bool         has_done     = false;
    // Lazy done event (GGML_CUDA_ASYNC_INPUT_LAZY_DONE; default on with GGML_CUDA_ASYNC_INPUT_BATCH=1): a graph_compute
    // only marks it pending, and the next upload records it on that graph's stream.
    bool         done_pending = false;
    cudaStream_t done_stream  = nullptr;
    // GGML_CUDA_ASYNC_INPUT_BATCH: uploads queued until the next graph on this origin
    struct queued { char * dst; size_t off; size_t size; };
    std::vector<queued> q;
    cudaEvent_t  flush_ev     = nullptr;   // recorded after the last batch kernel: the ring is free once it completes
    bool         has_flush    = false;
    int64_t      hits         = 0;
};

struct ggml_cuda_async_input_dev {
    std::mutex  mtx;                 // serializes the ring bytes for this device
    char *      ring     = nullptr;  // pinned host ring
    size_t      cap      = 0;
    size_t      head     = 0;
    char *      ring_dev = nullptr;  // device alias of `ring` (batched uploads)
    std::map<std::thread::id, ggml_cuda_async_input_origin> origins;   // one entry per host thread that uploads
};
static ggml_cuda_async_input_dev g_async_input[GGML_CUDA_MAX_DEVICES];
// Default ON (GGML_CUDA_ASYNC_INPUT=0 disables): the synchronous path blocks the host on every small
// graph-input copy, which is a measurable cost on a slow host and invisible on a fast one.  The async path
// stages through a pinned ring and orders the graph on that ring with an event, so the host does not wait
// per copy.
// This was opt-in up to r89 because a run was NOT start-to-start deterministic when the consuming graph was
// captured.  That was NOT the ring: the uploads verify byte-correct at the graph's first read, consecutive
// graphs do not overlap, and HIP's wait-before-replay / event-after-replay ordering is correct (two
// standalone reproducers).  The defect was in `ggml_backend_cuda_set_tensor_async` /
// `_set_tensor_2d_async`: they issued a pinned-source `cudaMemcpyAsync` straight from the caller's live host
// pointer, and the scheduler uses that path for a host-resident *split* input -- a CPU split's output that
// the next ubatch rewrites in place -- so the copy could read the next ubatch's bytes (a rare single-graph
// corruption that propagates to the end of the chunk).  Both now snapshot through the pinned ring (below),
// so no upload reads memory the caller may still be writing.
// Record: wip/async-input-graph-ordering/FINDINGS-2026-10-19b.md, WORKLOG 261019.007.
static const bool g_async_input_on = [] {
    const char * e = getenv("GGML_CUDA_ASYNC_INPUT");
    return e == nullptr || atoi(e) != 0;
}();
// r235: the ring's snapshot limit and the scheduler's asynchronous-host-input gate are the SAME value, defined
// once in ggml-backend-impl.h -- above it the scheduler copies a non-weight host input synchronously instead of
// handing this backend a live pointer it will not snapshot (GGML_SCHED_ASYNC_LARGE_HOST_INPUT=1 restores the old
// asynchronous copy, for A/B only).
static constexpr size_t GGML_CUDA_ASYNC_INPUT_MAX  = GGML_BACKEND_ASYNC_SNAPSHOT_MAX;
static constexpr size_t GGML_CUDA_ASYNC_INPUT_RING = 16u << 20;

// Default ON inside the (opt-in) async path; GGML_CUDA_ASYNC_INPUT_BATCH=0 restores the per-copy uploads.
static const bool g_async_input_batch = [] {
    const char * e = getenv("GGML_CUDA_ASYNC_INPUT_BATCH");
    return e == nullptr || atoi(e) != 0;
}();
static constexpr int GGML_CUDA_AIN_BATCH = 64;
struct ggml_cuda_ain_batch {
    int          n;
    char *       dst[GGML_CUDA_AIN_BATCH];
    const char * src[GGML_CUDA_AIN_BATCH];
    unsigned int size[GGML_CUDA_AIN_BATCH];
};
// blockIdx.x = the upload, blockIdx.y = a 64 KiB chunk of it; byte-exact copy from the mapped pinned ring
static __global__ void ggml_cuda_ain_batch_kernel(const ggml_cuda_ain_batch b) {
    const int i = blockIdx.x;
    if (i >= b.n) {
        return;
    }
    char * __restrict__       d = b.dst[i];
    const char * __restrict__ s = b.src[i];
    const size_t n  = b.size[i];
    for (size_t c0 = (size_t) blockIdx.y * 65536; c0 < n; c0 += (size_t) gridDim.y * 65536) {
        const size_t c1 = c0 + 65536 < n ? c0 + 65536 : n;
        if ((((uintptr_t) (d + c0)) | ((uintptr_t) (s + c0)) | (c1 - c0)) % 16 == 0) {
            for (size_t k = c0 + 16 * threadIdx.x; k < c1; k += 16 * blockDim.x) {
                *(int4 *) (d + k) = *(const int4 *) (s + k);
            }
        } else {
            for (size_t k = c0 + threadIdx.x; k < c1; k += blockDim.x) {
                d[k] = s[k];
            }
        }
    }
}

// GGML_CUDA_ASYNC_INPUT_DEBUG=1: diagnostic only -- it reports what the ring actually did and never changes
// what is computed.  First N prints only, same convention as GGML_CUDA_MMF32_LOG: every origin CREATED (the
// map key, the calling thread, the resulting per-device origin count) and the first few waits (origin count +
// how many queued uploads THAT wait issued).  It is the instrument that makes the origin count a measurement
// instead of an assumption: two contexts decoding on one device from two host threads must log origins=2, and
// a wait must issue its OWN queue (issued=1), never another thread's.
static const int g_async_input_dbg = [] {
    const char * e = getenv("GGML_CUDA_ASYNC_INPUT_DEBUG");
    return e == nullptr ? 0 : atoi(e);
}();
// The map key: the origin, i.e. the HOST THREAD.  This one line is the whole fix for issue #201 -- the previous
// key was `cudaStreamPerThread`, the sentinel `((hipStream_t)2)` that is `2` in every thread.
static std::thread::id ggml_cuda_async_input_origin_key() {
    return std::this_thread::get_id();
}
static unsigned long long ggml_cuda_ain_tid(std::thread::id id) {
    return (unsigned long long) std::hash<std::thread::id>()(id);   // stable within a process
}

// this thread's ordering state (caller holds d.mtx); created on first use
static ggml_cuda_async_input_origin & ggml_cuda_async_input_origin_locked(ggml_cuda_async_input_dev & d, int device) {
    const std::thread::id key = ggml_cuda_async_input_origin_key();
    auto it = d.origins.find(key);
    if (it == d.origins.end()) {
        it = d.origins.emplace(key, ggml_cuda_async_input_origin()).first;
        it->second.stream = cudaStreamPerThread;
        if (g_async_input_dbg) {
            fprintf(stderr, "AIN origin: dev=%d key=%llx thread=%llx origins=%zu\n", device,
                    ggml_cuda_ain_tid(key), ggml_cuda_ain_tid(std::this_thread::get_id()), d.origins.size());
        }
    }
    return it->second;
}

// Allocate the ring (per device) and this origin's events (caller holds d.mtx).  false = fall back to the
// synchronous path for this copy.
static bool ggml_cuda_async_input_arm_locked(ggml_cuda_async_input_dev & d, ggml_cuda_async_input_origin & o) {
    if (d.ring == nullptr) {
        if (cudaMallocHost((void **) &d.ring, GGML_CUDA_ASYNC_INPUT_RING) != cudaSuccess) {
            (void) cudaGetLastError();
            d.ring = nullptr;
            return false;
        }
        d.cap = GGML_CUDA_ASYNC_INPUT_RING;
        if (g_async_input_batch) {
            void * dp = nullptr;
            if (cudaHostGetDevicePointer(&dp, d.ring, 0) == cudaSuccess) {
                d.ring_dev = (char *) dp;
                GGML_LOG_INFO("%s: device ring: batched graph-input uploads on (GGML_CUDA_ASYNC_INPUT_BATCH=0 disables)\n", __func__);
            } else {
                (void) cudaGetLastError();
                d.ring_dev = nullptr;
            }
        }
    }
    if (o.ev == nullptr && cudaEventCreateWithFlags(&o.ev, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        o.ev = nullptr;
        return false;
    }
    if (o.done_ev == nullptr && cudaEventCreateWithFlags(&o.done_ev, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        o.done_ev = nullptr;
        return false;
    }
    if (g_async_input_batch && o.flush_ev == nullptr &&
        cudaEventCreateWithFlags(&o.flush_ev, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        o.flush_ev = nullptr;
    }
    return true;
}

// the old path for one upload already in the ring (caller holds d.mtx)
static void ggml_cuda_async_input_copy_locked(ggml_cuda_async_input_dev & d, ggml_cuda_async_input_origin & o,
                                              void * dst, const char * slot, size_t size) {
    if (o.done_pending) {
        CUDA_CHECK(cudaEventRecord(o.done_ev, o.done_stream));
        o.done_pending = false;
        o.has_done     = true;
    }
    if (o.has_done) {
        // the previous graph on this origin may still read this input: copy only after it (a GPU-side wait)
        CUDA_CHECK(cudaStreamWaitEvent(o.stream, o.done_ev, 0));
    }
    CUDA_CHECK(cudaMemcpyAsync(dst, slot, size, cudaMemcpyHostToDevice, o.stream));
    CUDA_CHECK(cudaEventRecord(o.ev, o.stream));
    o.pending = true;
}

// issue the queued uploads of ONE origin through the old per-copy path, in order (caller holds d.mtx)
static void ggml_cuda_async_input_drain_locked(ggml_cuda_async_input_dev & d, ggml_cuda_async_input_origin & o) {
    for (const auto & e : o.q) {
        ggml_cuda_async_input_copy_locked(d, o, e.dst, d.ring + e.off, e.size);
    }
    o.q.clear();
}

// issue an origin's queued uploads as one batch kernel on its own stream (caller holds d.mtx)
static void ggml_cuda_async_input_batch_locked(ggml_cuda_async_input_dev & d, ggml_cuda_async_input_origin & o) {
    if (o.done_pending) {
        CUDA_CHECK(cudaEventRecord(o.done_ev, o.done_stream));
        o.done_pending = false;
        o.has_done     = true;
    }
    if (o.has_done) {
        CUDA_CHECK(cudaStreamWaitEvent(o.stream, o.done_ev, 0));
    }
    ggml_cuda_ain_batch b;
    b.n = (int) o.q.size();
    size_t mx = 0;
    for (int i = 0; i < b.n; ++i) {
        b.dst[i]  = o.q[i].dst;
        b.src[i]  = d.ring_dev + o.q[i].off;
        b.size[i] = (unsigned int) o.q[i].size;
        mx = std::max(mx, o.q[i].size);
    }
    const unsigned int ny = (unsigned int) std::min<size_t>(16, std::max<size_t>(1, (mx + 65535) / 65536));
    ggml_cuda_ain_batch_kernel<<<dim3(b.n, ny), 256, 0, o.stream>>>(b);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(o.flush_ev, o.stream));
    o.has_flush = true;
    o.q.clear();
}

// any access to a CUDA buffer other than a graph-input upload or a graph compute calls this first.  EVERY
// origin's queue is issued (on that origin's own stream), because the buffer being freed or read synchronously
// may have been filled by any of them.
static void ggml_cuda_async_input_drain(int device) {
    if (!g_async_input_batch || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    ggml_cuda_async_input_dev & d = g_async_input[device];
    std::lock_guard<std::mutex> lock(d.mtx);
    bool armed = false;
    for (auto & kv : d.origins) {
        ggml_cuda_async_input_origin & o = kv.second;
        if (o.q.empty() && !o.has_flush) {
            continue;
        }
        if (!armed) {
            ggml_cuda_set_device(device);
            armed = true;
        }
        if (o.has_flush) {
            // the synchronous path shares this origin's stream with the old-path uploads: keep it after the last batch kernel too
            CUDA_CHECK(cudaStreamWaitEvent(o.stream, o.flush_ev, 0));
        }
        if (!o.q.empty()) {
            if (d.ring_dev != nullptr) {
                ggml_cuda_async_input_batch_locked(d, o);
            } else {
                ggml_cuda_async_input_drain_locked(d, o);
            }
        }
    }
}

static bool ggml_cuda_async_input_set(int device, void * dst, const void * src, size_t size) {
    ggml_cuda_async_input_dev & d = g_async_input[device];
    std::lock_guard<std::mutex> lock(d.mtx);
    ggml_cuda_async_input_origin & o = ggml_cuda_async_input_origin_locked(d, device);
    if (!ggml_cuda_async_input_arm_locked(d, o)) {
        return false;
    }
    const size_t need = (size + 255) & ~(size_t) 255;
    if (d.head + need > d.cap) {
        // The ring bytes are per DEVICE while the ordering state is per origin thread, so the head may only wrap
        // once NO origin can still read the slots: another origin's copies may be in flight (`ev`/`flush_ev`), and
        // its uploads may still be QUEUED -- not even issued -- in which case their bytes would be overwritten
        // before the copy ever reads them.  So issue every origin's queue first, then let the device drain, and
        // only then reset the head.  This is the only place the ring is reused, it happens once per 16 MiB of
        // small uploads, and it is host-blocking by design: correctness outranks that cost.
        for (auto & kv : d.origins) {
            ggml_cuda_async_input_origin & e = kv.second;
            if (e.q.empty()) {
                continue;
            }
            if (d.ring_dev != nullptr) {
                ggml_cuda_async_input_batch_locked(d, e);
            } else {
                ggml_cuda_async_input_drain_locked(d, e);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        for (auto & kv : d.origins) {
            kv.second.pending   = false;
            kv.second.has_flush = false;
        }
        d.head = 0;
    }
    char * slot = d.ring + d.head;
    d.head += need;
    memcpy(slot, src, size);
    if (d.ring_dev != nullptr && size <= 0xffffffffu) {
        char * const dc = (char *) dst;
        for (const auto & e : o.q) {
            if (dc < e.dst + e.size && e.dst < dc + size) {   // overlaps a queued upload: keep the write order
                ggml_cuda_async_input_drain_locked(d, o);
                break;
            }
        }
        if ((int) o.q.size() >= GGML_CUDA_AIN_BATCH) {
            ggml_cuda_async_input_batch_locked(d, o);
        }
        o.q.push_back({ dc, (size_t) (slot - d.ring), size });
    } else {
        ggml_cuda_async_input_copy_locked(d, o, dst, slot, size);
    }
    if (o.hits++ == 0) {
        GGML_LOG_INFO("%s: device %d: async graph-input uploads on (GGML_CUDA_ASYNC_INPUT=1 enables)\n", __func__, device);
    }
    return true;
}

struct ggml_cuda_async_input_done_guard {
    int          device;
    cudaStream_t stream;
    ~ggml_cuda_async_input_done_guard() {
        // unconditional: the ring also carries the set_tensor_async / set_tensor_2d_async snapshots, which
        // are taken with GGML_CUDA_ASYNC_INPUT=0 too (see those functions)
        ggml_cuda_async_input_dev & d = g_async_input[device];
        std::lock_guard<std::mutex> lock(d.mtx);
        ggml_cuda_async_input_origin & o = ggml_cuda_async_input_origin_locked(d, device);
        if (o.done_ev == nullptr && cudaEventCreateWithFlags(&o.done_ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            o.done_ev = nullptr;
            return;
        }
        // default on only with GGML_CUDA_ASYNC_INPUT_BATCH=1 (i.e. the default): with per-copy uploads alone it measured
        // ~1 % slower on one GPU
        static const bool lazy = [] { const char * e = getenv("GGML_CUDA_ASYNC_INPUT_LAZY_DONE"); return e ? atoi(e) != 0 : g_async_input_batch; }();
        if (lazy) {
            o.done_pending = true;
            o.done_stream  = stream;
            return;
        }
        CUDA_CHECK(cudaEventRecord(o.done_ev, stream));
        o.has_done = true;
    }
};

static void ggml_cuda_async_input_flush_done(int device, cudaStream_t stream) {
    // Unconditional, exactly like the done guard and ggml_cuda_async_input_wait: since r90 the ring also
    // carries the `set_tensor_async` / `set_tensor_2d_async` snapshots, which are taken with
    // GGML_CUDA_ASYNC_INPUT=0 too.  Returning early here left a pending done-event naming a stream that the
    // context destructor destroys right after this call, so the next context on that device recorded the
    // event on a dead handle ("invalid resource handle", ggml_cuda_async_input_copy_locked) the first time it
    // reused the device -- reproduced by test-llama-archs -a deepseek4 with GGML_CUDA_ASYNC_INPUT=0, whose
    // Meta row is the first one to reuse a device after the per-device row's context is gone.  A no-op when
    // nothing is pending.  Scans EVERY origin: the destroying thread need not be the decoding thread.
    ggml_cuda_async_input_dev & d = g_async_input[device];
    std::lock_guard<std::mutex> lock(d.mtx);
    for (auto & kv : d.origins) {
        ggml_cuda_async_input_origin & o = kv.second;
        if (o.done_pending && o.done_stream == stream) {
            CUDA_CHECK(cudaEventRecord(o.done_ev, o.done_stream));
            o.done_pending = false;
            o.has_done     = true;
        }
    }
}

static void ggml_cuda_async_input_wait(int device, cudaStream_t stream) {
    // unconditional (see the done guard): a no-op when nothing is pending.  Every origin is waited for / issued
    // here: a graph input may have been queued by another thread (the loader, or a second context), and an upload
    // must never be left queued when the graph that reads it runs.
    ggml_cuda_async_input_dev & d = g_async_input[device];
    std::lock_guard<std::mutex> lock(d.mtx);
    const std::thread::id self = std::this_thread::get_id();
    int issued = 0, ev_waits = 0, flush_waits = 0;
    for (auto & kv : d.origins) {
        ggml_cuda_async_input_origin & o = kv.second;
        // Only the OWNING thread may CONSUME this origin's state.  A foreign wait must still order itself behind
        // the events (it may read the buffer), but if it cleared `pending`/`has_flush` the owner's next graph
        // would find nothing to wait on and could read the buffer before its copy lands -- which is exactly the
        // defect a shared origin produced (issue #201).
        const bool owned = kv.first == self;
        // the events are waited for even when the queue is EMPTY: a queue another thread drained leaves this
        // origin unordered behind that drain's flush, and the flush must be consumed before the early-out.
        if (o.pending) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, o.ev, 0));
            ev_waits++;
            if (owned) {
                o.pending = false;
            }
        }
        if (o.has_flush) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, o.flush_ev, 0));
            flush_waits++;
            if (owned) {
                o.has_flush = false;
            }
        }
        if (o.q.empty()) {
            continue;
        }
        // after the waits above: an older old-path copy to the same bytes must land first.  Like each old-path
        // copy, wait for the last graph on this origin (it may run on another stream and still read these inputs).
        issued += (int) o.q.size();
        if (d.ring_dev != nullptr) {
            // batched: issued on THIS graph's stream (o.stream resolves to the caller's); the origin's flush event
            // orders its later graphs behind it
            ggml_cuda_async_input_batch_locked(d, o);
            CUDA_CHECK(cudaStreamWaitEvent(stream, o.flush_ev, 0));
            flush_waits++;
            o.has_flush = !owned;   // a foreign drain leaves the flush for the owner to consume
        } else {
            ggml_cuda_async_input_drain_locked(d, o);
            if (o.pending) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, o.ev, 0));
                ev_waits++;
                o.pending = owned;
            }
        }
    }
    if (g_async_input_dbg) {
        static std::atomic<int> printed{0};
        if (printed.fetch_add(1) < 16) {
            fprintf(stderr, "AIN wait: dev=%d key=%llx thread=%llx origins=%zu issued=%d ev=%d flush=%d\n",
                    device, ggml_cuda_ain_tid(ggml_cuda_async_input_origin_key()), ggml_cuda_ain_tid(self),
                    d.origins.size(), issued, ev_waits, flush_waits);
        }
    }
}

// One reused pinned chunk per device for the bounce of pageable host copies (ggml_cuda_bounce_min).  The caller holds
// `lock` for as long as it uses the chunk.  Returns nullptr if the chunk
// cannot be allocated (pinned host memory exhausted; the error is cleared).  A failed allocation is not retried: the
// bounce runs on every small copy, so a retry per call would put a failing 64 MiB hipHostMalloc on the hot path.
static constexpr size_t ggml_cuda_pin_chunk_bytes = 64ull << 20;

static char * ggml_cuda_pin_chunk(int device, std::unique_lock<std::mutex> & lock) {
    static std::mutex mutex[GGML_CUDA_MAX_DEVICES];
    static void *     buf[GGML_CUDA_MAX_DEVICES] = {};
    static bool       failed[GGML_CUDA_MAX_DEVICES] = {};
    lock = std::unique_lock<std::mutex>(mutex[device]);
    if (buf[device] == nullptr && !failed[device]) {
        ggml_cuda_set_device(device);
        if (cudaMallocHost(&buf[device], ggml_cuda_pin_chunk_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            buf[device]    = nullptr;
            failed[device] = true;
        }
    }
    return (char *) buf[device];
}

// A copy between the device and pageable host memory is slow on ROCm at any size: a large one runs at ~2 GB/s through
// the runtime's own staging, and a small one still costs ~25 us (1-D) / ~57 us (2-D) on gfx1201.  The server's context
// checkpoint (~118 MB of recurrent state in 512 KiB tensors) is saved after every prompt, before the first token, and
// its prompt-cache save of a slot reads the KV / recurrent state as thousands of small row ranges (twice as many under
// -sm tensor, one per device), so all such copies bounce through the reused pinned chunk instead.
// Only a pageable host pointer bounces: a pinned one (e.g. a CUDA_Host graph input) already copies at full speed, so
// the extra memcpy would be pure overhead.  If the chunk cannot be allocated the copy stays direct.
// GGML_CUDA_BOUNCE_MIN sets the threshold in bytes (default 1 = every size, 0 or an unparsable value = off).
static size_t ggml_cuda_bounce_min() {
    static const size_t v = [] {
        const char * e = getenv("GGML_CUDA_BOUNCE_MIN");
        const size_t n = e != nullptr ? (size_t) atoll(e) : (size_t) 1;
        return n != 0 ? n : SIZE_MAX;
    }();
    return v;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
static bool ggml_cuda_host_ptr_pageable(const void * ptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();   // an unregistered host pointer is an error on some runtimes
        return true;
    }
    return attr.type != cudaMemoryTypeHost && attr.type != cudaMemoryTypeDevice && attr.type != cudaMemoryTypeManaged;
}
#if defined(_WIN32) && defined(GGML_USE_HIP)
// On Windows WDDM/HIP, a VMM region (`--kv-window`) only grants OWNER access, and `hipMemcpyAsync` between a
// device's VMM VA and a `hipHostMalloc` buffer allocated on a DIFFERENT device aborts with `unspecified launch
// failure` (e.g. mirrored `cache_idx` restore from device 0's state stage onto device 1's VMM region).
static bool ggml_cuda_win32_host_ptr_foreign(int device, const void * ptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.device != ggml_cuda_get_physical_device(device);
}
#endif
#else
// vendors/musa.h has no cudaPointerGetAttributes/cudaMemoryType* aliases; keep the MUSA transport direct rather
// than add untested defines (the bounce is a ROCm win).  The threshold also makes the call sites short-circuit.
static bool ggml_cuda_host_ptr_pageable(const void * /*ptr*/) { return false; }
#endif

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (g_async_input_on && size <= GGML_CUDA_ASYNC_INPUT_MAX &&
        ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_cuda_async_input_set(ctx->device, (char *) tensor->data + offset, data, size)) {
        return;
    }
    ggml_cuda_async_input_drain(ctx->device);
    std::unique_lock<std::mutex> lock;
    char * pin = nullptr;
    const bool need_bounce =
#if defined(_WIN32) && defined(GGML_USE_HIP)
        (ctx->vmm_region != nullptr && ggml_cuda_win32_host_ptr_foreign(ctx->device, data)) ||
#endif
        (size >= ggml_cuda_bounce_min() && ggml_cuda_host_ptr_pageable(data));
    if (need_bounce && (pin = ggml_cuda_pin_chunk(ctx->device, lock)) != nullptr) {
        for (size_t done = 0; done < size; done += ggml_cuda_pin_chunk_bytes) {
            const size_t n = std::min(ggml_cuda_pin_chunk_bytes, size - done);
            memcpy(pin, (const char *) data + done, n);
            CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset + done, pin, n, cudaMemcpyHostToDevice, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
        return;
    }
#ifdef GGML_USE_HIP
    if (size >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, size,
                (const char *) data, size, size, 1, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_async_input_drain(ctx->device);
    std::unique_lock<std::mutex> lock;
    char * pin = nullptr;
    const bool need_bounce =
#if defined(_WIN32) && defined(GGML_USE_HIP)
        (ctx->vmm_region != nullptr && ggml_cuda_win32_host_ptr_foreign(ctx->device, data)) ||
#endif
        (size >= ggml_cuda_bounce_min() && ggml_cuda_host_ptr_pageable(data));
    if (need_bounce && (pin = ggml_cuda_pin_chunk(ctx->device, lock)) != nullptr) {
        for (size_t done = 0; done < size; done += ggml_cuda_pin_chunk_bytes) {
            const size_t n = std::min(ggml_cuda_pin_chunk_bytes, size - done);
            CUDA_CHECK(cudaMemcpyAsync(pin, (const char *) tensor->data + offset + done, n, cudaMemcpyDeviceToHost, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            memcpy((char *) data + done, pin, n);
        }
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// Load-path 2-D staging: a grow-only pinned buffer per device, reused across the tensors of a model
// load instead of one `cudaMallocHost`+`cudaFreeHost` pair per tensor.  The loader uploads a `-sm
// tensor` model one tensor at a time through `set_tensor_2d`; each call used to allocate ~30 MB of
// pinned memory, copy, sync and free it, and a 27B Q8_0 at 3 devices does that 678 times (measured
// `hipHostMalloc` 2.2 s + `hipHostFree` 1.1 s of a ~10 s load on gfx1201).  Grow-only with a cap so
// the retained pinned footprint stays bounded; above the cap the copy falls back to the one-shot
// allocation.  `GGML_CUDA_STAGE_PIN=0` restores the per-call allocation.
static constexpr size_t ggml_cuda_stage_pin_max = 64ull << 20;
static const bool ggml_cuda_stage_pin_on = [] {
    const char * e = getenv("GGML_CUDA_STAGE_PIN");
    return e == nullptr || atoi(e) != 0;
}();

static char * ggml_cuda_stage_pin(int device, size_t need, std::unique_lock<std::mutex> & lock) {
    static std::mutex mutex[GGML_CUDA_MAX_DEVICES];
    static void *     buf[GGML_CUDA_MAX_DEVICES] = {};
    static size_t     cap[GGML_CUDA_MAX_DEVICES] = {};
    lock = std::unique_lock<std::mutex>(mutex[device]);
    if (cap[device] >= need) {
        return (char *) buf[device];
    }
    if (buf[device] != nullptr) {
        (void) cudaFreeHost(buf[device]);
        buf[device] = nullptr;
        cap[device] = 0;
    }
    if (cudaMallocHost(&buf[device], need) != cudaSuccess) {
        (void) cudaGetLastError();
        buf[device] = nullptr;
        return nullptr;
    }
    cap[device] = need;
    return (char *) buf[device];
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_async_input_drain(ctx->device);
    if (n_copies > 1) {
        const size_t full    = (n_copies - 1) * stride_data   + size;
        const size_t compact = (n_copies - 1) * stride_tensor + size;
        const size_t need    = (stride_tensor == size) ? compact : full;
        void * pin = nullptr;
        // Reuse the per-device staging buffer for the repeated same-size uploads a model load makes
        // (see ggml_cuda_stage_pin); a one-shot allocation is the fallback and the path for a size
        // beyond the retention cap.
        std::unique_lock<std::mutex> lock;
        if (ggml_cuda_stage_pin_on && need <= ggml_cuda_stage_pin_max) {
            pin = ggml_cuda_stage_pin(ctx->device, need, lock);
        }
        const bool one_shot = pin == nullptr;
        if (one_shot) {
            CUDA_CHECK(cudaMallocHost(&pin, need));
        }
        if (stride_tensor == size) {
            for (size_t e = 0; e < n_copies; ++e) {
                memcpy((char *) pin + e * size, (const char *) data + e * stride_data, size);
            }
            CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, pin, compact, cudaMemcpyHostToDevice, cudaStreamPerThread));
        } else {
            memcpy(pin, data, full);
            CUDA_CHECK(cudaMemcpy2DAsync((char *) tensor->data + offset, stride_tensor, pin, stride_data, size, n_copies,
                    cudaMemcpyHostToDevice, cudaStreamPerThread));
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        if (one_shot) {
            CUDA_CHECK(cudaFreeHost(pin));   // a cached staging buffer is kept for the next tensor
        }
        return;
    }
#ifdef GGML_USE_HIP
    if (size*n_copies >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, stride_tensor,
                (const char *) data, stride_data, size, n_copies, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_async_input_drain(ctx->device);
    // A 2-D D2H into pageable memory is slow on ROCm even when small (~57 us per call on gfx1201): under -sm tensor the
    // server's prompt-cache save reads every split KV / recurrent-state row range this way, thousands of calls per slot.
    // So the row block is packed through the device staging + pinned chunk and scattered on the host when that is
    // worth it -- and it is NEVER read with a 2-D copy: a PINNED destination is one device's allocation read by
    // every device of a split, and the peer grant that direction needs is refused here (see
    // ggml_cuda_rows_to_host, which also serves the region buffer and the async form).
    ggml_cuda_rows_to_host(ctx->device, tensor->name, (const char *) tensor->data + offset, data, size, n_copies,
            stride_tensor, stride_data, cudaStreamPerThread, /*sync =*/ true);
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_cuda_peer_copy_staged(
        int src_device, cudaStream_t src_stream,
        int dst_device, cudaStream_t dst_stream,
        void * dst, const void * src, size_t nbytes);

// Windows WDDM ROCm (measured on Win11 + ROCm 10.0.3688.0, 2x R9700 gfx1201, hipDeviceCanAccessPeer == 0):
// hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, nbytes, src_stream) does NOT wait for prior work queued on
// `src_stream` (20/20 failures across 16 KiB..16 MiB in a standalone HIP probe, copying stale bytes from the
// previous iteration; manifests under 2-GPU `-sm layer` as severe decode gibberish both with and without HIP
// graphs).  Routing non-P2P Windows HIP peer copies through `ggml_cuda_peer_copy_staged` (async pinned D2H on
// src_stream -> event -> async pinned H2D on dst_stream) is strictly stream-ordered (0/20 failures) with zero
// host synchronize and matches host-bounce bandwidth when direct PCIe P2P is unavailable.
// GGML_CUDA_WIN32_STAGED_PEER=0 disables this guard for A/B bisection.
static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        ggml_cuda_async_input_drain(src_ctx->device);
        ggml_cuda_async_input_drain(dst_ctx->device);
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
                ggml_cuda_peer_copy_staged(src_ctx->device, cudaStreamPerThread,
                                           dst_ctx->device, cudaStreamPerThread,
                                           dst->data, src->data, ggml_nbytes(src));
                CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_async_input_drain(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
    /* .get_tensor_split_plan = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
    // wip/kv-residency (TODO #118) A2: the windowed KV's resident window, in CELLS.  0 = no window (the O1
    // behaviour: the whole tensor in VRAM, mapped lazily).  The window is the newest W cells of the USED
    // extent, so the host/VRAM boundary slides forward as the watermark advances (see the buffer context's
    // kv_lead_cells).  Set when the buffer type is instantiated, so one buft instance per window size.
    size_t kv_resident_cells = 0;
};

// See ggml-cuda-arena.cuh: the compute-buffer chunk decision needs this buffer type's device, because
// the slab can decline on one device while another keeps a live slab.
int ggml_backend_cuda_buffer_type_device(ggml_backend_buffer_type_t buft) {
    return ((const ggml_backend_cuda_buffer_type_context *) buft->context)->device;
}

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    // WIP r42 (TODO #42): the fail-soft MoE-arena yield lives inside `ggml_cuda_device_malloc` (the
    // choke point shared with the workspace pool and the Q8_1 cache arena), so this path needs no retry
    // loop of its own.
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

// r42 (OPEN 2): allocate the COMPUTE buffer from the per-device VMM pool when enabled.  Only the graph
// allocator calls this (with the real usage); model weights go through alloc_buffer and are untouched.
static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer_usage(ggml_backend_buffer_type_t buft, size_t size, enum ggml_backend_buffer_usage usage) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    if (usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE && ggml_cuda_work_alloc_debug()) {
        GGML_LOG_WARN("COMPUTE_ALLOC %.1f MiB dev=%d slab_on=%d flag=%d\n", (double) size/1048576.0,
                      buft_ctx->device, (int) ggml_cuda_slab_enabled(), (int) ggml_cuda_slab_compute_enabled());
    }

    if (usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // OPEN 2: the movable-boundary slab.  The compute buffer is a VIEW of the slab's work region: its
        // base is the slab base (so a growing layout keeps its tensor addresses) and its REPORTED size is
        // the boundary (so growth inside the region does not look like a realloc to the graph allocator).
        // Growing past the boundary moves the split -- evicting the arena tables in the taken chunks -- and
        // HIP is NOT called at runtime.
        if (ggml_cuda_slab_enabled() && ggml_cuda_slab_compute_enabled()) {
            ggml_cuda_set_device(buft_ctx->device);
            void * dev_ptr = ggml_cuda_slab_work_alloc(buft_ctx->device, size);
            if (dev_ptr != NULL) {
                // REPORT the size that was actually REQUESTED, not the slab's boundary.  The boundary is
                // shared by every view (the widest one pins it), so reporting it makes a small buffer
                // claim the whole region: `ggml_vbuffer_size()` feeds the graph allocator AND the
                // `--fit` memory accounting, and a fit probe buffer claiming ~11.5 GiB instead of its
                // requested 512 MiB sends the fit into seven extra rounds, where a pre-existing Meta
                // backend assert can fire (measured: 1-2 starts in 5 crashed with the boundary reported,
                // 5/5 clean with the request reported -- and 5/5 clean with the slab off entirely).
                // Growth is unaffected: the requested size already carries the chunk rounding and the
                // spare chunk, and beyond that a "realloc" under the slab re-uses the SAME base (the
                // work region's VA never moves), so it costs a layout pass, not a move.
                GGML_LOG_INFO("%s: compute buffer %.2f MiB from the slab work region (boundary %.2f MiB) on device %d\n",
                              __func__, size / 1024.0 / 1024.0, ggml_cuda_slab_work_size(buft_ctx->device) / 1024.0 / 1024.0,
                              buft_ctx->device);
                ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);
                ctx->slab_view     = true;
                ctx->slab_need     = size;
                ctx->slab_off      = (size_t) ((char *) dev_ptr - (char *) ggml_cuda_slab_work_base(buft_ctx->device));
                return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
            }
            GGML_LOG_WARN("%s: slab work region has no room for %.2f MiB on device %d; falling back\n",
                          __func__, size / 1024.0 / 1024.0, buft_ctx->device);
            // The slab can also fail because `work estimate + cache floor` does not fit at all, which is
            // not a "no room right now" case: the arena and a wide prefill can never coexist here, so the
            // cache must STREAM instead of building one.  This is the earliest point the answer exists and
            // it is before any cache-consulting graph, which is what makes the disable safe (see
            // `moe_cache_disable_streaming`); the slab lock is already released here.
            if (ggml_cuda_slab_cache_unusable(buft_ctx->device)) {
                // issue #640: an explicit small budget (<= the old 2048 MiB slab floor) can still run in
                // the plain (no-slab) raw-arena path, bounded by the operator's budget and the same
                // reserve clamp.  The AUTO budget keeps the streaming fallback (#136: an auto-sized raw
                // arena can starve a later wide prefill).
                if (moe_cache_explicit_small_budget() && ggml_cuda_slab_plain_fallback_begin()) {
                    static bool warned_fb = false;
                    if (!warned_fb) {
                        warned_fb = true;
                        GGML_LOG_WARN("%s: device %d: the movable-boundary slab cannot hold the work buffers "
                                      "plus the explicit small MoE cache budget; falling back to the plain "
                                      "(no-slab) path with a bounded raw-arena cache.  Set GGML_CUDA_SLAB=0 "
                                      "to make this choice explicit, or raise --kv-window / free VRAM to "
                                      "keep the slab and its staging ring.\n",
                                      __func__, buft_ctx->device);
                    }
                } else {
                    moe_cache_disable_streaming("the movable-boundary slab cannot hold the work buffers plus the "
                                                "minimum MoE cache on this device (MOE_EXPERT_CACHE_MIB / "
                                                "GGML_CUDA_SLAB_MIN_ARENA_MIB set the floor); lower "
                                                "GGML_CUDA_SLAB_RESERVE_MIB if the reserve is too large");
                }
            } else if (ggml_cuda_slab_configured() && ggml_cuda_slab_declined(buft_ctx->device)) {
                // Issue #136 (item F): the slab was armed for a host-expert model but could not be CREATED on
                // this device at all (VMM unavailable, bad chunk geometry, cudaMemGetInfo failure, or too
                // little free VRAM for the reserve).  Nothing was committed (`!inited`; the single
                // mid-init failure frees its VA), so streaming is safe -- but never silently build a raw
                // arena.  This is the earliest point the answer exists and is before any cache-consulting
                // graph, which is what makes the disable safe (see `moe_cache_disable_streaming`).  If it
                // is somehow too late, that would be an inconsistent run: refuse to continue.
                const char * why = ggml_cuda_slab_decline_reason(buft_ctx->device);
                if (moe_cache_is_sized()) {
                    GGML_ABORT("%s: device %d: the movable-boundary slab was armed but could not be created "
                               "(%s), and the MoE expert cache is already sized -- it is too late to stream "
                               "without an inconsistent run.  Set GGML_CUDA_SLAB=0 and restart, or report the "
                               "reproduction at https://github.com/stew675/llama-cpp-rdna-boosts/issues\n",
                               __func__, buft_ctx->device, why != nullptr ? why : "unknown reason");
                }
                const bool explicit_small = moe_cache_explicit_small_budget();
                if ((explicit_small || ggml_cuda_slab_fit_failed(buft_ctx->device)) &&
                    ggml_cuda_slab_plain_fallback_begin()) {
                    static bool warned_fb = false;
                    if (!warned_fb) {
                        warned_fb = true;
                        GGML_LOG_WARN("%s: device %d: the movable-boundary slab could not be created%s (%s); "
                                      "falling back to the plain (no-slab) path with the %s expert-cache arena.  "
                                      "Set GGML_CUDA_SLAB=0 to make this choice explicit, or raise --kv-window / "
                                      "free VRAM to keep the slab and its staging ring.\n",
                                      __func__, buft_ctx->device,
                                      explicit_small ? " for the explicit small MoE cache budget" : "",
                                      why != nullptr ? why : "unknown reason",
                                      explicit_small ? "bounded raw" : "automatic raw");
                    }
                } else {
                    static bool warned[GGML_CUDA_MAX_DEVICES] = {};
                    if (!warned[buft_ctx->device]) {
                        warned[buft_ctx->device] = true;
                        GGML_LOG_ERROR("%s: device %d: the movable-boundary slab was armed for this host-expert "
                                       "model but could not be created (%s).  Disabling the MoE expert cache and "
                                       "streaming the experts from the host; the run is correct but slower.  "
                                       "Workarounds: free VRAM / lower GGML_CUDA_SLAB_RESERVE_MIB (or "
                                       "MOE_EXPERT_CACHE_MIB), or set "
                                       "GGML_CUDA_SLAB=0 to silently take the plain path.  If this is unexpected, "
                                       "please report the reproduction at "
                                       "https://github.com/stew675/llama-cpp-rdna-boosts/issues\n",
                                       __func__, buft_ctx->device, why != nullptr ? why : "unknown reason");
                    }
                    moe_cache_disable_streaming("the movable-boundary slab was armed but could not be created on "
                                                "this device");
                }
            }
        }
    }

}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}


        const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    ggml_backend_cuda_kv_region_grow_for(ctx, tensor, offset, size);
    if (!ggml_cuda_kv_region_range_ok(ctx, tensor, offset, size)) {
        ggml_backend_cuda_kv_region_warn_range("a write");
        return;
    }
    ggml_backend_cuda_buffer_set_tensor(buffer, tensor, data, offset, size);
}

}

        return;
        return;
        return;
    // `size <= ggml_cuda_pin_chunk_bytes`: a row bigger than the staging pair cannot be staged at all (the chunk
    // is capped, so the gather would overflow it) -- such a block is read one 1-D copy per row instead.
        return;
        return;
        return;
        return;
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    const size_t span = n_copies > 0 ? (n_copies - 1) * stride_tensor + size : 0;
    if (!ggml_cuda_kv_region_range_ok(ctx, tensor, offset, span)) {
        ggml_backend_cuda_kv_region_warn_range("a 2-D read");
        memset(data, 0, n_copies > 0 ? (n_copies - 1) * stride_data + size : 0);
        return;
    }
    if (n_copies == 0 || size == 0) {
        return;
    }
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_async_input_drain(ctx->device);
    if (ggml_cuda_kv_region_debug()) {
        static int n_dbg = 0;
        if (n_dbg++ < 8) {
            GGML_LOG_INFO("%s: device %d: 2-D read of %zu rows x %zu B as 1-D copies (region-backed, no 2-D copy)\n",
                    __func__, ctx->device, n_copies, size);
        }
    }
    ggml_backend_cuda_kv_region_rows_to_host(ctx, buffer, tensor, offset, (const char *) tensor->data + offset, data, size, n_copies, stride_tensor, stride_data);

// `clear` must not memset the VA reservation: only the mapped units exist.  Every mapped unit is already zero
// at the moment it is mapped (`grow_span` clears what it maps), so this is normally a no-op on the KV's own
// construction-time clear and the real thing on a mid-run `llama_kv_cache::clear(true)`.
    static bool init[GGML_CUDA_MAX_DEVICES] = {};

                /* .alloc_buffer_n      = */ NULL,
                /* .get_alloc_size_n    = */ NULL,
                /* .is_host             = */ NULL,
            /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        init[device] = true;
                /* .alloc_buffer_n      = */ NULL,
                /* .get_alloc_size_n    = */ NULL,
                /* .is_host             = */ NULL,
            /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
            (void) cudaGetLastError();
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

static bool ggml_backend_cuda_comm_is_small(int64_t ne, size_t n_ranks) {
    return (n_ranks <= 2 && ne < 131072) ||
           (n_ranks == 3 && ne < 131072) ||
           (n_ranks >= 4 && ne < 262144);
}

// Make rank `i`'s GPU current, and name its queue.  For a rank this library owns these are the context's own
// (translated) device and compute stream; for a foreign rank they are the runtime ordinal resolved at init and
// the stream this context created, which is why the caller brackets a mixed call with a device synchronise.
#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_internal(ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors);

// NCCL failed at runtime.  The communicators are in an unknown state, so
// never retry them: clear the sticky HIP errors the failed dispatch left on
// each AR device, re-route subsequent AllReduce to the internal pipeline
// when it is available, and warn once.  The call that failed returns false,
// so the meta backend's butterfly handles that one.
//
// Known trigger: RCCL >= 2.30.4 refuses to dispatch its generic kernels
// (hipErrorIllegalState: "the operation cannot be performed in the present
// state") when the upstream PCIe root port lacks 32/64-bit AtomicOp
// completer support, e.g. a GPU behind a chipset/PCH root port.  Init
// (ncclCommInitAll) succeeds, so this only surfaces on the first collective.
// No NCCL_* env var helps (the refusal happens at kernel dispatch, before
// any transport is used).  Verify: `dmesg | grep -i atomic`; see
// ROCm/ROCm#6520.
static void ggml_backend_cuda_comm_nccl_failed(ggml_backend_cuda_comm_context * comm_ctx, const char * err) {
    if (comm_ctx->nccl_failed) {
        return;
    }
    comm_ctx->nccl_failed = true;
        (void) cudaGetLastError(); // clear the sticky error from the failed dispatch
    if (comm_ctx->ar_pipeline != nullptr) {
        comm_ctx->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
    }
    GGML_LOG_WARN("NCCL AllReduce failed (%s) - not retrying NCCL, falling back to %s for the rest of this run. "
                  "If the error is hipErrorIllegalState, the PCIe root port most likely lacks AtomicOp completer "
                  "support (check: dmesg | grep -i atomic; see ROCm/ROCm#6520). Run with NCCL_DEBUG=INFO for details.\n",
                  err, comm_ctx->ar_pipeline != nullptr ? "the internal AllReduce pipeline" : "butterfly AllReduce");
}

// AllReduce via NCCL. F32 tensors are reduced as FP32 if they are small and as BF16 if they are large
// (bandwidth-bound), then converted back to FP32. F16 and BF16 tensors are reduced in their own type.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const ggml_type type = tensors[0]->type;

    ncclDataType_t nccl_type;
    switch (type) {
        case GGML_TYPE_F32:  nccl_type = ncclFloat;    break;
        case GGML_TYPE_F16:  nccl_type = ncclHalf;     break;
        case GGML_TYPE_BF16: nccl_type = ncclBfloat16; break;
        default:
            return false;
    }

    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    // the reductions below read and write F32, other types take the generic implementation of the meta backend
    if (tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(tensors[i]->type == type);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // A failure here is terminal for NCCL but not for the run: see
    // ggml_backend_cuda_comm_nccl_failed().
    const auto nccl_try = [&](ncclResult_t rc) {
        if (rc != ncclSuccess) {
            ggml_backend_cuda_comm_nccl_failed(comm_ctx, ncclGetErrorString(rc));
            return false;
        }
        return true;
    };

    // For F16/BF16 tensors and for small F32 tensors, simply reduce them in their own type.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    const bool small = (n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144);
    if (type != GGML_TYPE_F32 || small) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        if (!nccl_try(ncclGroupStart())) {
            return false;
        }
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, nccl_type, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
                return false;
        }
        NCCL_CHECK(ncclGroupEnd());
        if (!nccl_try(ncclGroupEnd())) {
            return false;
        }
        return true;
    }

    // a mixed set is served by `mixedce`, which never reaches this arm (and could not: the staging below is
    // THIS library's kernels)

    // For large F32 tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        ggml_cuda_pool_wide_pin wide_pin(cuda_ctx->pool());
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    if (!nccl_try(ncclGroupStart())) {
        return false;
    }
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        if (!nccl_try(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()))) {
            return false;
        }
    }
    NCCL_CHECK(ncclGroupEnd());
    if (!nccl_try(ncclGroupEnd())) {
        return false;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends >= 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
        return true;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
    GGML_LOG_DEBUG("internal AllReduce init failed (n_devices != 2?); "
                   "not using the internal path\n");
    return false;
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
// Try to bring up the NCCL/RCCL comms.  Returns true on success.
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
        GGML_LOG_WARN("NCCL disabled: virtual devices in use\n");
        return false;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, nccl_dev.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
        return true;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
    GGML_LOG_WARN("NCCL init failed (%s)\n", ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
    return false;
}

// ---------------------------------------------------------------------------------------------
// Copy-engine (SDMA) P2P AllReduce (GGML_CUDA_ALLREDUCE=ce; opt-in, 2 GPUs).  The platform
// default stays the hybrid NCCL + internal pipeline described above.
//
// Same dtype story as the NCCL large-tensor path (fp32 -> bf16 -> reduce -> fp32) but the peer
// exchange is hipMemcpyPeerAsync on the compute streams, ordered with cross-device events, instead
// of NCCL's SM-driven kernels.  Rationale (measured): copy-engine transfers
// hide completely behind a WMMA-saturating GEMM while SM-driven transfers steal ~84-95% of the
// compute; the store here is therefore the prerequisite for any overlapped all-reduce.  2 ranks only.
// ---------------------------------------------------------------------------------------------
// `GGML_CUDA_ALLREDUCE=q8ce` (r259): the copy-engine chain above with an 8-BIT WIRE.
//
// The shape, the scratch, the events and the ordering are the reduce-scatter/all-gather above; only
// the staged payload differs.  Each rank stages its contribution as a q8_0 block stream (32 values and
// one fp16 scale = 34 B, 53 % of the bf16 bytes) of each block multiplied by the normalized 32-point
// Walsh-Hadamard matrix H/sqrt(32).  H is orthogonal, linear and its own inverse, so the ranks add in
// the rotated domain and the receiving rank rotates back.  The rotation is what makes the format
// usable: a single outlier sets the whole block's scale otherwise, and LLM activations are full of
// them (the contributor of the concept measured a `q8` wire at mean KLD 0.0099 / same-top-p 97.9 %
// against a `q8h` one at 0.0098 / 98.1 % on a full WikiText-2 run, for 0.5 % of the speed).
//
// Only the wire changes: phase 1b reduces the rank's own chunk in fp32 (it is already in its output
// buffer) against the dequantized peer slices and re-quantizes, and phase 2b dequantizes BOTH halves of
// the reduced data -- including the rank's own chunk -- so every rank holds bit-identical values, the
// property the bf16 wire gets from both ranks converting the same bf16 bytes.
//
// WHY IT IS AN ALGORITHM AND NOT A KNOB: it is LOSSY.  Two q8_0 roundings per element (one on the
// staged contribution, one on the reduced chunk) cost mean KLD ~0.011 against an f16-cache/bf16-wire
// reference over the full WikiText-2 set -- about what a q8_0 KV cache costs on its own (0.010), and
// the two do not accumulate (0.011 together).  A lossy path must never be entered implicitly, so there
// is no env variable to flip: `GGML_CUDA_ALLREDUCE=q8ce` is what selects it, and the prefill-logit gate
// deliberately FAILS when it is selected (same-top-p 97.7 % < 98.0 %); with it unselected the delivery
// is bit-identical (mean KLD 0.000000).
//
// WHAT IT PAYS ON: prefill on a bandwidth-constrained inter-GPU link.  Measured on an RX 9070 (CPU
// lanes) + RX 7900 GRE (chipset PCIe 3.0 x4, 2.5 GB/s): 27B Q4_K_M pp4096 876 -> 1059 t/s (+21 %),
// pp4096@16k 767 -> 901 (+17 %); 35B-A3B Q6_K 2829 -> 3302 (+17 %); decode unchanged (decode-sized
// tensors never reach this arm).  Reported independently on a bifurcated PCIe 5.0 x8/x8 pair: pp4096
// 1294 -> 1560 (+20.6 %), pp4096@16k 1172 -> 1385 (+18.2 %), tg64 unchanged.
//
// WHERE IT DOES NOT ENGAGE (it declines, and the bf16 wire runs -- a silent no-op downgrade, never an
// abort): `ne` not a multiple of 32 (a q8_0 block), fewer than 2 ranks, or a tensor small enough to go
// to the internal pipeline (the dispatcher sends every decode/verify-sized tensor there).
#define GGML_CUDA_CE_Q8_GROUPS 8   // 32-lane workgroups per 256-thread block, one q8_0 block each
#define GGML_CUDA_CE_Q8_RANKS  16  // peer-pointer slots per launch (sum kernel argument)

template <int m>
static __device__ __forceinline__ float ggml_cuda_ce_xor(float v) {
#if defined(GGML_CUDA_DPP_XOR)
    return ggml_cuda_xor_lane<m>(v);
#else
    // width 32 partitions a wave (32 or 64 lanes) into 32-lane groups, which is the mapping the
    // kernels below use: `lane = threadIdx.x % 32`.  The mask comes from upstream's typed helper: HIP's
    // `__shfl_*_sync` now static_asserts a 64-bit mask, so a literal 0xffffffff does not compile (r328).
    return ggml_cuda_shfl_xor(v, m, 32);
#endif
}

template <int m>
static __device__ __forceinline__ float ggml_cuda_ce_fwht_step(float v, int lane) {
    const float o = ggml_cuda_ce_xor<m>(v);
    return (lane & m) ? (o - v) : (v + o);
}

// One normalized 32-point Walsh-Hadamard transform, five butterflies.  Its own inverse: each step is an
// involution that doubles the value, and 2^5/32 = 1.
static __device__ __forceinline__ float ggml_cuda_ce_fwht32(float v, int lane) {
    v = ggml_cuda_ce_fwht_step<1>(v, lane);
    v = ggml_cuda_ce_fwht_step<2>(v, lane);
    v = ggml_cuda_ce_fwht_step<4>(v, lane);
    v = ggml_cuda_ce_fwht_step<8>(v, lane);
    v = ggml_cuda_ce_fwht_step<16>(v, lane);
    return v * 0.17677669529663687f; // 1/sqrt(32)
}

// Quantize the 32 values held by one lane group into one q8_0 block, with the scale rounded to fp16
// FIRST so that the dequantize side of the same block sees exactly the scale the quantize side used.
static __device__ __forceinline__ void ggml_cuda_ce_q8_store(float v, block_q8_0 * __restrict__ dst, int lane) {
    const float     amax = warp_reduce_max<32>(fabsf(v));
    const ggml_half dh   = __float2half(amax / 127.0f);
    const float     d    = __half2float(dh);
    dst->qs[lane] = d > 0.0f ? (int8_t) max(-127, min(127, __float2int_rn(v / d))) : (int8_t) 0;
    if (lane == 0) {
        dst->d = dh;
    }
}

// phase 0: fp32 -> q8_0 of the rotated block
static __global__ void ggml_cuda_ce_q8_quant(const float * __restrict__ x, block_q8_0 * __restrict__ y,
                                             int64_t nblocks) {
    const int     lane = threadIdx.x % 32;
    for (int64_t b = (int64_t) blockIdx.x * GGML_CUDA_CE_Q8_GROUPS + threadIdx.x / 32; b < nblocks;
         b += (int64_t) gridDim.x * GGML_CUDA_CE_Q8_GROUPS) {
        ggml_cuda_ce_q8_store(ggml_cuda_ce_fwht32(x[b * QK8_0 + lane], lane), &y[b], lane);
    }
}

// phase 1b: own fp32 chunk (may be null = this rank holds no contribution) + every peer's dequantized
// slice -> one reduced q8_0 chunk, in the rotated domain (the peer slices already are).
struct ggml_cuda_ce_q8_peers {
    const block_q8_0 * p[GGML_CUDA_CE_Q8_RANKS];
};

static __global__ void ggml_cuda_ce_q8_sum_requant(const float * __restrict__ own,
                                                   ggml_cuda_ce_q8_peers peers, int npeers,
                                                   block_q8_0 * __restrict__ dst, int64_t nblocks) {
    const int lane = threadIdx.x % 32;
    for (int64_t b = (int64_t) blockIdx.x * GGML_CUDA_CE_Q8_GROUPS + threadIdx.x / 32; b < nblocks;
         b += (int64_t) gridDim.x * GGML_CUDA_CE_Q8_GROUPS) {
        float v = 0.0f;
        for (int p = 0; p < npeers; ++p) {
            v += __half2float(peers.p[p][b].d) * (float) peers.p[p][b].qs[lane];
        }
        if (own != nullptr) {
            v += ggml_cuda_ce_fwht32(own[b * QK8_0 + lane], lane);
        }
        ggml_cuda_ce_q8_store(v, &dst[b], lane);
    }
}

// phase 2b: q8_0 -> fp32, rotated back
static __global__ void ggml_cuda_ce_q8_dequant(const block_q8_0 * __restrict__ x, float * __restrict__ y,
                                               int64_t nblocks) {
    const int lane = threadIdx.x % 32;
    for (int64_t b = (int64_t) blockIdx.x * GGML_CUDA_CE_Q8_GROUPS + threadIdx.x / 32; b < nblocks;
         b += (int64_t) gridDim.x * GGML_CUDA_CE_Q8_GROUPS) {
        float v = __half2float(x[b].d) * (float) x[b].qs[lane];
        y[b * QK8_0 + lane] = ggml_cuda_ce_fwht32(v, lane);
    }
}

// 2-rank single-exchange phase 2: own q8_0 + peer q8_0 -> fp32, rotated back.
// One quantization rounding per element instead of two (roughly halving KLD), one peer transfer per
// rank instead of two, and commutative fp32 sum -> bit-identical across both ranks.
static inline unsigned ggml_cuda_ce_q8_grid(int64_t nblocks) {
    const int64_t g = (nblocks + GGML_CUDA_CE_Q8_GROUPS - 1) / GGML_CUDA_CE_Q8_GROUPS;
    return (unsigned) std::max<int64_t>(1, std::min<int64_t>(g, 4096));
}

static __global__ void ggml_cuda_ce_add_bf16(const nv_bfloat16 * __restrict__ a,
                                             const nv_bfloat16 * __restrict__ b,
                                             nv_bfloat16 * __restrict__ o, long n) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) {
        o[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

// Single-exchange form for 2 ranks (the `ce` arm's fast path).  ITS IMPLEMENTATION IS NOT HERE ANY MORE: it moved
// to `allreduce-hip.cu` (`ggml_cuda_ar_ce_single_raw`, TODO #461), because the cross-architecture collective
// module compiles that file and could not use an arm that lived in one per-arch library's `ggml-cuda.cu`.  One
// implementation, two callers; the delivery keeps its own scratch and its budget (see the reserve below) and hands
// them over in a `ggml_cuda_ar_ce_scratch`.
// `mixedce`'s fp32 wire (`GGML_CUDA_AR_MIXED_CE_WIRE=fp32`, issue #453 / TODO #456): the CONTROL for the bf16
// wire, and the same shape with no rounding at all -- one fp32 add, written wherever the caller wants it.  A
// switch of the wire therefore changes the transfer size and the rounding, and nothing else about the arm.
// It is NOT a bit-identical reference for the butterfly: a reduce-scatter sums in a different ORDER from the
// butterfly's pairwise rounds, so fp32 `mixedce` and the butterfly still differ in the last bits (README sec 5.1).
enum ggml_cuda_ce_for { GGML_CUDA_CE_FOR_ALLREDUCE, GGML_CUDA_CE_FOR_REDUCE_SCATTER, GGML_CUDA_CE_FOR_ALL_GATHER };

// A sequence-parallel collective that cannot use the scratch: one warning per caller, naming what runs instead.
static bool ggml_backend_cuda_comm_ce_seqpar_unavailable(ggml_backend_cuda_comm_context * comm_ctx, ggml_cuda_ce_for who,
                                                         size_t need, const char * why) {
    bool & warned = who == GGML_CUDA_CE_FOR_REDUCE_SCATTER ? comm_ctx->ce_rs_warned : comm_ctx->ce_ag_warned;
    if (!warned) {
        warned = true;
        GGML_LOG_WARN("%s: copy-engine scratch %.2f MiB for the sequence-parallel %s unavailable (%s); %s for the rest "
                      "of this run\n", __func__, need / 1024.0 / 1024.0,
                      who == GGML_CUDA_CE_FOR_REDUCE_SCATTER ? "reduce-scatter" : "all_gather", why,
                      who == GGML_CUDA_CE_FOR_REDUCE_SCATTER ? "all-reduce + local slice" : "the meta backend's generic copies");
    }
    return false;
}

static bool ggml_backend_cuda_comm_ce_reserve(ggml_backend_cuda_comm_context * comm_ctx, size_t need,
                                              ggml_cuda_ce_for who = GGML_CUDA_CE_FOR_ALLREDUCE) {
    const size_t nb = comm_ctx->backends.size();
    if (comm_ctx->ce_bytes < need) {
        // Optional scratch budget (`GGML_CUDA_AR_CE_SCRATCH_MIB`; 0 = unlimited, the default): an
        // oversized prefill degrades to the internal pipeline instead of eating the slab reserve.  CE is
        // an opt-in (+2..4 % prefill), so a graceful fallback is strictly better than an abort.
        static const size_t ce_budget = []() {
            const char * e = getenv("GGML_CUDA_AR_CE_SCRATCH_MIB");
            return e != nullptr ? (size_t) atoll(e) << 20 : (size_t) 0;
        }();
        if (comm_ctx->ce_grow_disabled || (ce_budget > 0 && need > ce_budget)) {
            // Issue #136 (item C): the scratch could not be grown (or exceeds the budget).  Return false
            // BEFORE any collective phase runs, so the dispatcher falls back cleanly to the internal
            // pipeline (`ggml_backend_cuda_comm_allreduce_tensor`).  Never a hard abort.
            if (who != GGML_CUDA_CE_FOR_ALLREDUCE) {
                return ggml_backend_cuda_comm_ce_seqpar_unavailable(comm_ctx, who, need,
                    comm_ctx->ce_grow_disabled ? "an earlier allocation failed" : "over GGML_CUDA_AR_CE_SCRATCH_MIB");
            }
            if (!comm_ctx->ce_fallback_warned) {
                comm_ctx->ce_fallback_warned = true;
                GGML_LOG_WARN("%s: copy-engine all-reduce scratch %.2f MiB unavailable%s; falling back to the "
                              "internal all-reduce for the rest of this run (GGML_CUDA_AR_CE_SCRATCH_MIB=%zu)\n",
                              __func__, need / 1024.0 / 1024.0,
                              comm_ctx->ce_grow_disabled ? " (allocation failed)" : " (over the scratch budget)",
                              ce_budget >> 20);
            }
            return false;
        }
        // Grow without ever freeing mid-run: a previous call's peer copy may still be writing the old
        // scratch from the OTHER device's stream (a cross-device use-after-free), and cudaFree /
        // cudaDeviceSynchronize are not safe under graph capture.  Retire the old buffers to teardown at
        // the END, and only if every rank got all three buffers.  Issue #136 (item C): every allocation
        // goes through `ggml_cuda_device_malloc` (the fail-soft choke point) instead of a bare cudaMalloc,
        // so an OOM retires the partial attempt and returns false instead of aborting the process.
        std::vector<void *> new_buf (nb, nullptr);
        std::vector<void *> new_tmp (nb, nullptr);
        std::vector<void *> new_tmp2(nb, nullptr);
        bool ok = true;
        for (size_t i = 0; i < nb && ok; ++i) {
            const int dev = (int) comm_ctx->dev_ids[i];
            ok = ggml_cuda_device_malloc(&new_buf [i], need, dev) == cudaSuccess &&
                 ggml_cuda_device_malloc(&new_tmp [i], need, dev) == cudaSuccess &&
                 ggml_cuda_device_malloc(&new_tmp2[i], need, dev) == cudaSuccess;
            if (!ok) {
                (void) cudaGetLastError();
                comm_ctx->ce_grow_disabled = true;
                for (size_t j = 0; j <= i; ++j) {
                    const int d = (int) comm_ctx->dev_ids[j];
                    if (new_buf [j] != nullptr) comm_ctx->ce_old.push_back({ d, new_buf [j] });
                    if (new_tmp [j] != nullptr) comm_ctx->ce_old.push_back({ d, new_tmp [j] });
                    if (new_tmp2[j] != nullptr) comm_ctx->ce_old.push_back({ d, new_tmp2[j] });
                }
                if (who != GGML_CUDA_CE_FOR_ALLREDUCE) {
                    return ggml_backend_cuda_comm_ce_seqpar_unavailable(comm_ctx, who, need, "allocation failed");
                }
                if (!comm_ctx->ce_fallback_warned) {
                    comm_ctx->ce_fallback_warned = true;
                    GGML_LOG_WARN("%s: could not allocate the copy-engine all-reduce scratch (%.2f MiB on "
                                  "device %d); falling back to the internal all-reduce for the rest of this "
                                  "run\n", __func__, need / 1024.0 / 1024.0, dev);
                }
                return false;
            }
        }
        // Success: retire the old buffers (freed at teardown) and install the new ones.
        for (size_t i = 0; i < nb; ++i) {
            const int d = (int) comm_ctx->dev_ids[i];
            if (comm_ctx->ce_buf [i] != nullptr) comm_ctx->ce_old.push_back({ d, comm_ctx->ce_buf [i] });
            if (comm_ctx->ce_tmp [i] != nullptr) comm_ctx->ce_old.push_back({ d, comm_ctx->ce_tmp [i] });
            if (comm_ctx->ce_tmp2[i] != nullptr) comm_ctx->ce_old.push_back({ d, comm_ctx->ce_tmp2[i] });
            comm_ctx->ce_buf [i] = new_buf [i];
            comm_ctx->ce_tmp [i] = new_tmp [i];
            comm_ctx->ce_tmp2[i] = new_tmp2[i];
        }
        // the scratch is raw device memory outside the ggml allocators: say what it holds (3 buffers per device; the
        // retired ones stay until teardown)
        const size_t old_bytes = comm_ctx->ce_bytes;
        GGML_LOG_INFO("%s: copy-engine scratch now 3 x %.2f MiB per device (%s; was 3 x %.2f MiB, kept until teardown)\n",
                      __func__, need / 1048576.0,
                      who == GGML_CUDA_CE_FOR_ALLREDUCE ? "all-reduce" : who == GGML_CUDA_CE_FOR_REDUCE_SCATTER ? "seqpar reduce-scatter" : "seqpar all_gather",
                      old_bytes / 1048576.0);
        comm_ctx->ce_bytes = need;
    }
    return true;
}

static bool ggml_backend_cuda_comm_allreduce_ce(ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    if (ne == 0) {
        return true;
    }
    const size_t nb = comm_ctx->backends.size();
    if (nb < 2) {
        return false;
    }
    for (size_t i = 0; i < nb; ++i) {
        GGML_ASSERT(tensors[i] != nullptr && ggml_nelements(tensors[i]) == ne &&
                    ggml_is_contiguously_allocated(tensors[i]));
    }

    const int n = (int) nb;

    // Chunk c covers [off[c], off[c+1]); the first `rem` chunks take one extra element when ne is
    // not divisible by n.  Direct sends (no ring relay): for n = 3 every transfer is one hop.
    std::vector<int64_t> off(n + 1);
    for (int c = 0; c <= n; ++c) {
        off[c] = (int64_t) c * (ne / n) + std::min<int64_t>(c, ne % n);
    }
    const int64_t chunk_max = (ne + n - 1) / n;   // padded tmp region (sender-indexed)

    // ce_buf[i] : this rank's staged bf16 copy (ne elements)
    // ce_tmp[i] : n receive regions of chunk_max elements, region <sender>; used for the
    //             reduce-scatter slices and then for the all-gather of the reduced chunks.
    // The 8-bit wire stages 34 B per 32 values (1.0625 B/value) instead of 2 B/value, so it always fits
    // in the bf16 layout -- but the q8 chunk boundaries are block-aligned (a whole q8_0 block per side),
    // which can add one padded receive region.  Size for whichever is larger; a call that cannot use the
    // 8-bit wire (ne not a multiple of QK8_0) then still has a bf16 layout to fall back into.
    const int64_t nblk_q8  = ne / QK8_0;
    const int64_t blk_max  = (nblk_q8 + n - 1) / n;
    const size_t need_bf16 = (size_t) n * (size_t) chunk_max * sizeof(nv_bfloat16);
    const size_t need_q8   = (size_t) std::max<int64_t>(nblk_q8, (int64_t) n * blk_max) * sizeof(block_q8_0);
    const size_t need = comm_ctx->ce_wire_q8 ? std::max(need_bf16, need_q8) : need_bf16;
    if (!ggml_backend_cuda_comm_ce_reserve(comm_ctx, need)) {
        return false;
    }

    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    auto cctx = [&](int i) -> ggml_backend_cuda_context * {
        return (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
    };
    // `cdev(i)` is the runtime ORDINAL of rank i: `dev_ids[]` holds TABLE POSITIONS (what
    // `ggml_cuda_set_device()` and `devices[]` take), while `cudaMemcpyPeerAsync` takes an ordinal, and the
    // two differ in a per-arch variant library (issue #415).
    auto cdev = [&](int i) -> int { return ggml_cuda_get_physical_device((int) comm_ctx->dev_ids[i]); };
    auto cbuf  = [&](int i) -> char * { return (char *) comm_ctx->ce_buf[i]; };
    auto ctmp1 = [&](int i) -> char * { return (char *) comm_ctx->ce_tmp[i]; };
    auto ctmp2 = [&](int i) -> char * { return (char *) comm_ctx->ce_tmp2[i]; };
    const size_t esz = sizeof(nv_bfloat16);

    // --- 8-bit wire (GGML_CUDA_ALLREDUCE=q8ce) -------------------------------------------------
    // Same four phases, events and ordering as the bf16 path below; only the staged payload and the two
    // reduce/dequant conversions differ.  Chunk c is a whole number of q8_0 blocks so that the Hadamard
    // rotation of a block is the same transform on every rank (a block straddling two chunks would be
    // rotated over different data on the two sides and the sum would be meaningless).  The first
    // `nblk % n` chunks carry one extra block.
    if (comm_ctx->ce_wire_q8) {
            if (!comm_ctx->ce_q8_shrunk_warned) {
                comm_ctx->ce_q8_shrunk_warned = true;
                GGML_LOG_WARN("%s: GGML_CUDA_ALLREDUCE=q8ce cannot use the 8-bit wire here (%lld elements "
                              "is not a multiple of %d, or %d ranks exceed the %d this launch carries); "
                              "using the bf16 wire (a downgrade, not a failure)\n",
                              __func__, (long long) ne, QK8_0, n, GGML_CUDA_CE_Q8_RANKS + 1);
            }
            const int64_t rem = nblk_q8 % n;
            std::vector<int64_t> qblk(n);   // q8_0 blocks in chunk c
            std::vector<size_t>  qoff(n);   // byte offset of chunk c inside a staged buffer
            std::vector<int64_t> qele(n);   // element offset of chunk c inside the tensor
            {
                int64_t acc = 0;
                for (int c = 0; c < n; ++c) {
                    qblk[c] = nblk_q8 / n + (c < rem ? 1 : 0);
                    qoff[c] = (size_t) acc * sizeof(block_q8_0);
                    qele[c] = acc * QK8_0;
                    acc += qblk[c];
                }
                GGML_ASSERT(acc == nblk_q8);
            }
            const size_t qbytes = sizeof(block_q8_0);
            auto treg = [&](int sender) -> size_t { return (size_t) sender * (size_t) blk_max * qbytes; };

            // phase 0: quantize each rank's whole contribution
            for (int i = 0; i < n; ++i) {
                ggml_cuda_set_device(cctx(i)->device);
                cudaStream_t s = cctx(i)->stream();
                if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
                    ggml_cuda_ce_q8_quant<<<ggml_cuda_ce_q8_grid(nblk_q8), 256, 0, s>>>(
                        (const float *) tensors[i]->data, (block_q8_0 *) cbuf(i), nblk_q8);
                    CUDA_CHECK(cudaGetLastError());
                } else {
                    CUDA_CHECK(cudaMemsetAsync(cbuf(i), 0, (size_t) nblk_q8 * qbytes, s));
                }
            }

            // phase 1a: rank i ships its q8 chunk c to rank c (same cross-call guard as the bf16 path)
            for (int i = 0; i < n; ++i) {
                ggml_cuda_set_device(cctx(i)->device);
                cudaStream_t s = cctx(i)->stream();
                for (int c = 0; c < n; ++c) {
                    if (c != i) {
                        CUDA_CHECK(cudaStreamWaitEvent(s, comm_ctx->ce_ev_done[c], 0));
                    }
                }
                for (int c = 0; c < n; ++c) {
                    if (c == i) {
                        continue;
                    }
                    CUDA_CHECK(cudaMemcpyPeerAsync(ctmp1(c) + treg(i), cdev(c), cbuf(i) + qoff[c], cdev(i),
                                                   (size_t) qblk[c] * qbytes, s));
                }
                CUDA_CHECK(cudaEventRecord(comm_ctx->ce_ev_send[i], s));
            }

            // phase 1b: own fp32 chunk + every peer's dequantized slice -> the reduced q8 chunk
            for (int i = 0; i < n; ++i) {
                ggml_cuda_set_device(cctx(i)->device);
                cudaStream_t s = cctx(i)->stream();
                for (int c = 0; c < n; ++c) {
                    if (c != i) {
                        CUDA_CHECK(cudaStreamWaitEvent(s, comm_ctx->ce_ev_send[c], 0));
                    }
                }
                ggml_cuda_ce_q8_peers peers;
                int npeers = 0;
                for (int p = 0; p < n; ++p) {
                    if (p == i) {
                        continue;
                    }
                    GGML_ASSERT(npeers < GGML_CUDA_CE_Q8_RANKS);
                    peers.p[npeers++] = (const block_q8_0 *) (ctmp1(i) + treg(p));
                }
                const float * own = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE)
                                        ? (const float *) tensors[i]->data + qele[i]
                                        : nullptr;
                ggml_cuda_ce_q8_sum_requant<<<ggml_cuda_ce_q8_grid(qblk[i]), 256, 0, s>>>(
                    own, peers, npeers, (block_q8_0 *) (cbuf(i) + qoff[i]), qblk[i]);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaEventRecord(comm_ctx->ce_ev_done[i], s));
            }

            // phase 2a: all-gather -- rank i ships its reduced q8 chunk to every peer
            for (int i = 0; i < n; ++i) {
                ggml_cuda_set_device(cctx(i)->device);
                cudaStream_t s = cctx(i)->stream();
                for (int c = 0; c < n; ++c) {
                    if (c != i) {
                        CUDA_CHECK(cudaStreamWaitEvent(s, comm_ctx->ce_ev_out[c], 0));
                    }
                }
                for (int p = 0; p < n; ++p) {
                    if (p == i) {
                        continue;
                    }
                    CUDA_CHECK(cudaMemcpyPeerAsync(ctmp2(p) + treg(i), cdev(p), cbuf(i) + qoff[i], cdev(i),
                                                   (size_t) qblk[i] * qbytes, s));
                }
                CUDA_CHECK(cudaEventRecord(comm_ctx->ce_ev_recv[i], s));
            }

            // phase 2b: dequantize the own reduced chunk AND every peer's, so all ranks hold identical
            // values (the bf16 wire gets the same property by both ranks converting the same bytes)
            for (int i = 0; i < n; ++i) {
                ggml_cuda_set_device(cctx(i)->device);
                cudaStream_t s = cctx(i)->stream();
                for (int c = 0; c < n; ++c) {
                    if (c != i) {
                        CUDA_CHECK(cudaStreamWaitEvent(s, comm_ctx->ce_ev_recv[c], 0));
                    }
                }
                ggml_cuda_ce_q8_dequant<<<ggml_cuda_ce_q8_grid(qblk[i]), 256, 0, s>>>(
                    (const block_q8_0 *) (cbuf(i) + qoff[i]),
                    (float *) tensors[i]->data + qele[i], qblk[i]);
                for (int p = 0; p < n; ++p) {
                    if (p == i) {
                        continue;
                    }
                    ggml_cuda_ce_q8_dequant<<<ggml_cuda_ce_q8_grid(qblk[p]), 256, 0, s>>>(
                        (const block_q8_0 *) (ctmp2(i) + treg(p)),
                        (float *) tensors[i]->data + qele[p], qblk[p]);
                }
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaEventRecord(comm_ctx->ce_ev_out[i], s));
            }

            return true;
    }

    // --- the 2-rank SINGLE-EXCHANGE form (TODO #461) ----------------------------------------------------
    // ONE implementation, two callers: this arm and the cross-architecture collective module both call
    // `ggml_cuda_ar_ce_single_raw` (`allreduce-hip.cu`), so the algorithm cannot drift between them.  The scratch
    // reserved above already covers it -- ce_buf holds the whole staged partial (ne bf16) and a rank's receive
    // region ctmp1(i) holds n*chunk_max >= ne elements, i.e. the peer's whole partial -- so nothing here allocates.
    // `GGML_CUDA_AR_CE_SINGLE=0` (read by the shared entry) leaves the two-phase form below in place, and the 8-bit
    // wire keeps its own staging and its own phases.
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(cctx(i)->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, (nv_bfloat16 *) comm_ctx->ce_buf[i], ne, cctx(i)->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(comm_ctx->ce_buf[i], 0, need, cctx(i)->stream()));
        }
    }

    // phase 1a: dev i ships its chunk c to dev c, which owns the reduced chunk c.
    // tmp1 is reused across calls, so wait for the peer's previous phase-1b read -- that record is
    // from the previous call, so this wait does not stall.
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(cctx(i)->device);
        cudaStream_t s = cctx(i)->stream();
        for (int c = 0; c < n; ++c) {
            if (c != i) {
                CUDA_CHECK(cudaStreamWaitEvent(s, comm_ctx->ce_ev_done[c], 0));
            }
        }
        for (int c = 0; c < n; ++c) {
            if (c == i) {
                continue;
            }
            CUDA_CHECK(cudaMemcpyPeerAsync(ctmp1(c) + (size_t) i * chunk_max * esz, cdev(c),
                                           cbuf(i)  + (size_t) off[c] * esz,     cdev(i),
                                           (size_t) (off[c + 1] - off[c]) * esz, s));
        }
        CUDA_CHECK(cudaEventRecord(comm_ctx->ce_ev_send[i], s));
    }

    // phase 1b: reduce the received slices into the own chunk in place
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(cctx(i)->device);
        cudaStream_t s = cctx(i)->stream();
        for (int c = 0; c < n; ++c) {
            if (c != i) {
                CUDA_CHECK(cudaStreamWaitEvent(s, comm_ctx->ce_ev_send[c], 0));
            }
        }
        const int64_t w = off[i + 1] - off[i];
        for (int c = 0; c < n; ++c) {
            if (c == i) {
                continue;
            }
            ggml_cuda_ce_add_bf16<<<256, 256, 0, s>>>(
                (const nv_bfloat16 *) (cbuf(i)  + (size_t) off[i] * esz),
                (const nv_bfloat16 *) (ctmp1(i) + (size_t) c * chunk_max * esz),
                (nv_bfloat16 *)       (cbuf(i)  + (size_t) off[i] * esz), w);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaEventRecord(comm_ctx->ce_ev_done[i], s));
    }

    // phase 2a: all-gather -- dev i ships its reduced chunk i to every peer.
    // tmp2 is a SEPARATE buffer from tmp1, so this needs no wait on the peers' phase-1b adds: the
    // only dependency is the peer's previous phase-2b read (cross-call guard, non-stalling).
    // That removes a full barrier between the reduce-scatter and the all-gather.
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(cctx(i)->device);
        cudaStream_t s = cctx(i)->stream();
        for (int c = 0; c < n; ++c) {
            if (c != i) {
                CUDA_CHECK(cudaStreamWaitEvent(s, comm_ctx->ce_ev_out[c], 0));
            }
        }
        for (int p = 0; p < n; ++p) {
            if (p == i) {
                continue;
            }
            CUDA_CHECK(cudaMemcpyPeerAsync(ctmp2(p) + (size_t) i * chunk_max * esz, cdev(p),
                                           cbuf(i)   + (size_t) off[i] * esz,     cdev(i),
                                           (size_t) (off[i + 1] - off[i]) * esz, s));
        }
        CUDA_CHECK(cudaEventRecord(comm_ctx->ce_ev_recv[i], s));
    }

    // phase 2b: own reduced chunk from buf, every other chunk from tmp
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(cctx(i)->device);
        cudaStream_t s = cctx(i)->stream();
        for (int c = 0; c < n; ++c) {
            if (c != i) {
                CUDA_CHECK(cudaStreamWaitEvent(s, comm_ctx->ce_ev_recv[c], 0));
            }
        }
        to_fp32((const nv_bfloat16 *) (cbuf(i) + (size_t) off[i] * esz),
                (float *) tensors[i]->data + off[i], off[i + 1] - off[i], s);
        for (int c = 0; c < n; ++c) {
            if (c == i) {
                continue;
            }
            to_fp32((const nv_bfloat16 *) (ctmp2(i) + (size_t) c * chunk_max * esz),
                    (float *) tensors[i]->data + off[c], off[c + 1] - off[c], s);
        }
        CUDA_CHECK(cudaEventRecord(comm_ctx->ce_ev_out[i], s));
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}

// ---------------------------------------------------------------------------------------------
// mixedce: the copy-engine SHAPE for a split that spans per-arch backend libraries (issue #453, TODO #456).
//
// WHY IT EXISTS.  Every other arm of this library -- the internal pipeline, `ce`, the q8 wire and every
// f32<->bf16 conversion -- launches THIS library's kernels on `dev_ids[i]`, which is -1 for a rank another
// per-arch library owns (r401's one-library-per-arch split), so none of them can serve a mixed set.  r454
// answered that with an RCCL ring; upstream does not validate a mixed communicator (rccl#2138/#2189) and the
// reported box died at model load, so that branch is deleted and this arm replaces it.  mixedce keeps CE's
// ALGORITHM (reduce-scatter then all-gather over a bf16 staging buffer) and runs every per-rank step through
// the PUBLIC backend API of the rank that owns it: the stage conversion and the sum are one-node graphs on
// that rank's backend, and the chunk exchange is a peer DMA this comm layer issues.  No library launches a
// kernel on a device it does not serve, and RCCL is never involved.
//
// TRAFFIC.  2(n-1)/n tensor sizes per rank, against the Meta backend's butterfly (fold-in, log2 rounds of
// full-size copies, copy-back on the excess ranks) that served this split before.
//
// THE WIRE IS BF16 BY DEFAULT, and that is a numerics choice, not a detail: it is the wire the homogeneous `ce`
// arm stages, and `GGML_OP_CPY`'s f32->bf16 is byte-identical to the `to_bf16` that arm uses -- measured on both
// arches, 0 differing bytes over 1 MiB (wip/mixed-ce-allreduce/README.md sec 7.4) -- so a mixed split does not
// differ from a homogeneous one because of the conversion.  `GGML_CUDA_AR_MIXED_CE_WIRE=fp32` selects an fp32
// wire instead, which is the CONTROL arm the wire is graded against (sec 5.1 of the same file): same algorithm,
// double the transfer, no rounding.  The ORDER of the summation differs from the butterfly's in both cases (a
// reduce-scatter is not a butterfly), so neither wire is bit-identical to a single-library arm.
//
// WHY IT IS WORTH A DMA.  Measured on the r461 campaign's mixed pair (R9700 + gfx1036 iGPU): the cross-library
// `ggml_backend_tensor_copy_async` the butterfly uses is HOST-STAGED (4.2 GB/s on a 40 MB tensor) while a peer
// DMA on the same pair reaches 13.1 GB/s, so the transport is 60-82 % of that collective and this arm's ceiling
// on one collective is 2.5-3.0x.
//
// FAILURE IS LATCHED, ONCE.  Any decline -- an allocation, a peer copy the driver refuses, a rank that cannot
// be addressed -- sets `mce_failed` and returns false for this call; the Meta backend's butterfly then serves
// this call and every later one.  The arm must not oscillate between transports mid-run.
// ---------------------------------------------------------------------------------------------

        return false;
        return true;

    // A GROW frees the staging, and the previous call's peer DMAs may still be WRITING it: the exchange is
    // asynchronous (step 1b), so a free here is a use-after-free unless every rank is quiesced first -- the same
    // rule the teardown follows.  A grow happens a handful of times per run (the shapes only get wider), so the
    // device drains are not on any hot path; a free that races a DMA is nondeterministic text, which is worse.
    return true;

// A RANK's streams and the events that order it.  `mce_stream[i]` is a comm-owned stream on rank i's device (what
// a peer DMA and the collective module launch on).  `mce_kern[i]` is that rank's OWN compute stream, or nullptr
// when its backend belongs to another per-arch library -- a stream this library cannot address, which is why such
// a rank is ordered through the public `ggml_backend_event_*` pair instead (`mce_be_kern` in, `mce_be_xfer` out).
    return true;

// =============================================================================================
// THE CROSS-ARCHITECTURE COLLECTIVE MODULE (`libggml-multi-ar.so`) -- issue #453, TODO #456.
//
// WHY: a `-sm tensor` split whose devices come from DIFFERENT per-arch backend libraries cannot use any arm of one
// of those libraries, because every arm launches kernels that exist for one architecture.  The module holds the
// collective's kernels for EVERY architecture in the image, so each rank gets one launch of its own instruction
// set -- the same single-kernel-per-rank structure the fused pipeline has, which is what a per-rank exchange over
// the public API could not match (-23 % at decode, campaign README sec 0).
//
// WHERE IT LIVES: next to the per-arch backend libraries (`/app/lib` in the image), under a name OUTSIDE the
// loader's `libggml-<backend>-*` pattern (sec 14.1 finding (a): an arch-less candidate that matches that pattern is
// selected as a variant and opened on every start).  `GGML_CUDA_AR_MODULE` overrides the path: an absolute file
// name is used as given, `0` or an empty value disables the module for the run.
//
// IT IS NOT A BACKEND.  There is no registry entry and no `ggml_backend_init`: the comm layer is its only caller,
// it opens the library for its own rank set, and it closes it with the context.
// =============================================================================================
            return false;
        // `self_dir` carries no trailing separator, so the join supplies the platform's own (`/`, or `\` on
        // Windows -- both are accepted by the Windows loader, and neither is compiled in here).
    return true;

// THE PER-RANK LAUNCH STREAMS AND THE EVENT BRACKETS every module collective needs (issue #453, S2).  Factored out
// of the all-reduce when the sequence-parallel slice forms joined it (TODO #464): the ordering argument is the same
// for all three, and three copies of it would drift.  Nothing here depends on which collective follows.
//
// ORDERING, which is the whole difficulty of a split spanning libraries: a rank this library owns is launched on its
// own compute stream, so the producer and the consumer are ordered by stream order and cost nothing.  A foreign rank
// is launched on the comm-owned stream (or on its OWN stream when its library answers for it), ordered IN by that
// rank's public event recorded on its own stream and OUT by the reverse.  No host synchronise on either side, which
// is the property r454's bracket cost 25 % of decode without (campaign README sec 7.11).
        return false;
            return false;
    return true;

// IN: a foreign rank's producer is on a stream this library cannot enqueue to, so it is ordered through that rank's
// public event -- recorded on ITS stream by its own backend, then waited here.  A rank we CAN enqueue to needs none
// of this: our launch is simply later in its stream.
        return false;
        }
    }

    }

    } else {
        } else {
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
        }
    }

}



    }
    }

    }
    }



    }

        return nullptr;
    }
}

    }



}


}


    if (ptr == nullptr) {
    }
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    return buffer;
}



            /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        init[device] = true;

    return &bufts[device];
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_op_mul_mat(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_QSA:
            ggml_cuda_flash_attn_qsa(ctx, dst);
            break;
        case GGML_OP_KV_POOL:
            ggml_cuda_kv_pool(ctx, dst);
            break;
        case GGML_OP_INDEXER_TOPK:
            ggml_cuda_indexer_top_k(ctx, dst);
            break;
            break;
        case GGML_OP_INDEXER_SCORE:
            ggml_cuda_indexer_score(ctx, dst);
            break;
        case GGML_OP_INDEXER_FILL:
            ggml_cuda_indexer_fill(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_HC_MIX:
            ggml_cuda_op_hc_mix(ctx, dst);
            break;
        case GGML_OP_HC_COMBINE:
            ggml_cuda_op_hc_combine(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            if (!ggml_cuda_op_internal(ctx, dst)) {
                return false;
            }
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}


// wip/kv-residency (TODO #118) B-A: the ATTENDANCE POOL's mirror is pinned host memory in a device-carrying
// buffer type, so the four async tensor copies below must not treat its pointer as device VRAM: a
// `cudaMemcpyAsync` "H2D" into host memory is not a legal description of the copy, and the "D2H" reads are
// really host-to-host.  Do them as a host copy, ordered behind the compute stream so a state save cannot read
// the mirror while a graph is still writing it.  (The pool's own read path never goes through here.)
static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (moe_cache_has_prefill_l1_staged() && tensor->data != nullptr && size > 0) {
        const uintptr_t base = (uintptr_t) tensor->data;
        if (offset > UINTPTR_MAX - base) {
            moe_cache_invalidate_prefill_l1(cuda_ctx->device, tensor->data, SIZE_MAX);
        } else {
            moe_cache_invalidate_prefill_l1(cuda_ctx->device, (const char *) tensor->data + offset, size);
        }
    }
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));


}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {


}






    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }


    if (backend_src != backend_dst) {
        // the copy runs on the src stream, so it must wait for the work queued on the dst stream that still reads dst
        if (!cuda_ctx_dst->copy_event) {
            ggml_cuda_set_device(cuda_ctx_dst->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));

        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
#endif // GGML_CUDA_NO_PEER_COPY

        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY



        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_internal_async_serve(*cuda_ctx);

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph


    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {


        }


    }

    for (int i = 0; i < cgraph->n_nodes; i++) {

        // [TAG_CONVERT_SCRATCH] the scratch is not a src of any node, but the captured kernels use its data
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            }
        }
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        // [TAG_CONVERT_SCRATCH] the scratch is not a src of any node, but the captured kernels use its data
        if (const ggml_tensor * scratch = ggml_cuda_convert_scratch(cgraph->nodes[i])) {
            prop.extra_data = scratch->data;
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    // TODO: upper bound once fixed in the CUDA runtime
    if (ggml_cuda_info().runtime_version < 11080 || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

static void ggml_cuda_graph_update_executable(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device) {
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
        instance.clusters = std::move(clusters);
        return;
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

        return;
#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

// end the capture of chunk `idx`, update or create its executable and launch it
static void ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    if (idx < graph->instances.size()) {
        ggml_cuda_graph_update_executable(graph->instances[idx], cuda_graph, cuda_ctx->device);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        CUDA_CHECK(cudaGraphInstantiate(&graph->instances[idx].handle, cuda_graph, nullptr, nullptr, 0));
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));

    // the next chunk is instantiated after the host calls of this one: the runtime does not instantiate a graph while a host function waits
    ggml_cuda_internal_async_serve(*cuda_ctx);
}
#endif // USE_CUDA_GRAPH

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;


    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
    size_t            n_chunks   = 0;
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active && !ggml_cuda_internal_async_open(*cuda_ctx)) {
                    ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                ggml_cuda_internal_async_join(*cuda_ctx, node);

                int nodes_to_skip = ggml_cuda_fusion_disabled() ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                // only the first node of a fused group can join
                for (int j = i + 1; j <= i + nodes_to_skip; ++j) {
                    GGML_ASSERT(!ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j]));
                }

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
            }

            ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);

            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(n_chunks);
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    // [TAG_CONVERT_SCRATCH]
    cuda_ctx->convert_scratch_clear();

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

// GGML_CUDA_GRAPH_OPT=1 turns on the concurrent stream interleave of graph_optimize
static bool ggml_cuda_graph_opt_enabled() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_GRAPH_OPT", 0) == 1;
    return enabled;
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_internal_async_reorder(cgraph);

    if (!ggml_cuda_fusion_disabled()) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
                    }
                }
                    }
                }
            }
        }
    }

    }



        };
    }

                        continue;
                    const ggml_tensor * r = t;
                    n_pre = 7;
                    cur_src = cgraph->nodes[c - 7]->src[0];
                    msg_src = cgraph->nodes[c - 4];
                        cgraph->nodes[c - 1]->op == GGML_OP_RESHAPE && cc0->src[1] == cgraph->nodes[c - 1] &&
                    n_pre = 3;
                    msg_src = cgraph->nodes[c - 3]->src[0];
                auto keep = [&](const ggml_tensor * t) {
                    if (t == nullptr) { return; }
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), dst);
                    const ggml_tensor * r = t;
                    while (r->view_src) { r = r->view_src; }
                    if (r != t) {
                        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(r), dst);
                    }
                };
                keep(cur_src);
                keep(msg_src);
                    keep(cur);
                    keep(cgraph->nodes[c - 7]);
                    keep(cgraph->nodes[c - 7]->src[0]);
                    keep(msg);
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);

        // the concurrent-stream reordering can move the matmuls past the end of the scratch lifetime
        if (!ggml_cuda_graph_opt_enabled()) {
            ggml_cuda_convert_add_scratch(cgraph, params);
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    if (!ggml_cuda_graph_opt_enabled()) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static bool ggml_backend_cuda_moe_cache_pool_backed(ggml_backend_t backend, const struct ggml_tensor * weight);
static void ggml_backend_cuda_moe_cache_residency(ggml_backend_t backend, int64_t * covered, int64_t * host,
                                                 int64_t * gather_read);

static void ggml_backend_cuda_moe_cache_split_scope(ggml_backend_t backend, bool enter) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    moe_cache_split_scope(cuda_ctx->device, (void *) cuda_ctx->stream(), enter);
}

// graph_optimize with the MMVQ group reorder, which GGML_CUDA_DISABLE_FUSION=1 turns off
static void ggml_backend_cuda_graph_optimize_mmvq_groups(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    // without the interleave the reorder runs first, so the deps pass and the convert scratch lifetimes see the final order
    if (!ggml_cuda_fusion_disabled() && !ggml_cuda_graph_opt_enabled()) {
        ggml_cuda_fusion_reorder_mul_mat_vec_q(cuda_ctx, cgraph);
    }
    ggml_backend_cuda_graph_optimize(backend, cgraph, params);
    // with GGML_CUDA_GRAPH_OPT=1 (no convert scratch) the reorder runs after the interleave, and only if it added no concurrent events
    if (!ggml_cuda_fusion_disabled() && ggml_cuda_graph_opt_enabled() && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_fusion_reorder_mul_mat_vec_q(cuda_ctx, cgraph)) {
        // the reorder can make other fusions adjacent, add their alloc deps for the new order (deps may repeat a tensor)
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .stage_buffer            = */ ggml_backend_cuda_stage_buffer,
    /* .stage_upload            = */ ggml_backend_cuda_stage_upload,
    /* .stage_gather            = */ ggml_backend_cuda_stage_gather,
    /* .stage_wait              = */ ggml_backend_cuda_stage_wait,
    /* .stage_d2d               = */ ggml_backend_cuda_stage_d2d,
    /* .stage_h2d_gbps          = */ ggml_backend_cuda_stage_h2d_gbps,
    /* .stage_input             = */ nullptr, // the CUDA backend stages into a single ring: stage_buffer
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize_mmvq_groups,
    /* .moe_cache_update        = */ ggml_backend_cuda_moe_cache_update,
    /* .moe_cache_take_over     = */ ggml_backend_cuda_moe_cache_take_over,
    /* .moe_cache_band          = */ ggml_backend_cuda_moe_cache_band,
    /* .moe_cache_gather        = */ ggml_backend_cuda_moe_cache_gather,
    /* .moe_cache_remap         = */ ggml_backend_cuda_moe_cache_remap,
    /* .moe_cache_pool_backed   = */ ggml_backend_cuda_moe_cache_pool_backed,
    /* .cpy_tensor_async_nowait = */ ggml_backend_cuda_cpy_tensor_async_nowait,
    /* .moe_cache_pending      = */ ggml_backend_cuda_moe_cache_pending,
    /* .moe_cache_register     = */ ggml_backend_cuda_moe_cache_register,
    /* .moe_cache_in_place     = */ ggml_backend_cuda_moe_cache_in_place,
    /* .moe_cache_prefill_stream = */ ggml_backend_cuda_moe_cache_prefill_stream,
    /* .stage_release           = */ ggml_backend_cuda_stage_release,
    /* .moe_cache_residency     = */ ggml_backend_cuda_moe_cache_residency,
    /* .moe_cache_pass_view     = */ ggml_backend_cuda_moe_cache_pass_view,
    /* .moe_cache_identity_nosplit = */ ggml_backend_cuda_moe_cache_identity_nosplit,
    /* .moe_cache_split_scope   = */ ggml_backend_cuda_moe_cache_split_scope,
};

// A per-arch VARIANT library (r401) is a different backend implementation, not another handle on one: it owns
// its own device table, so its device indices are positions in ITS table, and it owns its own comm domain.  The
// guid is this tree's identity check for "is this backend object one of MY backends" (`ggml_backend_is_cuda()`,
// used by the copy-engine fast path and the comm entry points), and base's cross-backend copy dispatch asks it
// from the DESTINATION library, so two variant libraries that answered the same guid for each other handed one
// library's `ctx->device` to the other's index space -- a split across two architectures drained/synced the
// wrong GPU, or aborted in `ggml_cuda_set_device` when the position was outside the other library's table
// (issue #453; the guid check says "same backend" and the tables say otherwise).  Folding the arch list into the
// tail bytes makes the identity follow the table: a copy between two libraries declines the fast path and takes
// the generic (host-staged) one, which is correct by construction.  A library that serves every visible device
// -- a plain source build, and every image before r401 -- keeps the historic guid and does not move.
struct ggml_backend_cuda_guid_holder {
    ggml_guid g = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };

    ggml_backend_cuda_guid_holder() {
#ifdef GGML_CUDA_DEVICE_ARCHES
        uint32_t h = 2166136261u;   // FNV-1a over the arch list this library was compiled for
        for (const char * a = GGML_CUDA_DEVICE_ARCHES; *a != '\0'; ++a) {
            h ^= (uint32_t) (unsigned char) *a;
            h *= 16777619u;
        }
        g[12] ^= (uint8_t) (h      );
        g[13] ^= (uint8_t) (h >>  8);
        g[14] ^= (uint8_t) (h >> 16);
        g[15] ^= (uint8_t) (h >> 24);
#endif
    }
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_backend_cuda_guid_holder holder;
    return &holder.g;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    // expose the AMD gfx id in the description: host-side (model-layer) code keys per-arch
    // policies (e.g. the qwen4exp QSA dense-vs-sparse decode crossover) off the device string
    const int cc = info.devices[device].cc;
    if (cc >= GGML_CUDA_CC_OFFSET_AMD) {
        char buf[16];
        snprintf(buf, sizeof(buf), " (gfx%x)", cc & 0xffff);
        description += buf;
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || defined(GGML_USE_HGGC)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || defined(GGML_USE_HGGC)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_info().devices[ctx->device].type;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
        /* .fast_async_host_input = */ true,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    return ggml_backend_cuda_host_buffer_type_dev(ctx->device);
}

// TODO: move these functions here
// TQ1_0 / TQ2_0 (ternary) weights on the GPU: MUL_MAT (tq.cu, bit-identical to the CPU backend's x86 AVX2 path) and
// GET_ROWS.  GGML_CUDA_TQ=0: not supported, so the weights stay in host memory and the CPU backend runs them, as before.
static bool ggml_cuda_tq_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_TQ"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU &&
                            (op->src[0]->type == GGML_TYPE_BF16 || !ggml_is_contiguous(op->src[0]))) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (a->type == GGML_TYPE_TQ1_0 || a->type == GGML_TYPE_TQ2_0) {
                    // MUL_MAT only: MUL_MAT_ID has no TQ path, its experts stay with the CPU backend
                    return ggml_cuda_tq_on() && op->op == GGML_OP_MUL_MAT && ggml_cuda_mul_mat_tq_supported(a, b, op);
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_BF16) {
                    return false;
                }
                    return false;
                if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                    return false;
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16) &&
                    (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                    ggml_cuda_should_use_mmvf(a, b->type, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2],
                        /*mul_mat_id =*/ true);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16)) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                if (op->src[0]->type == GGML_TYPE_TQ1_0 || op->src[0]->type == GGML_TYPE_TQ2_0) {
                    return ggml_cuda_tq_on();
                }
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                        // 32-value sub-blocks: the QK_K super-block path needs ne00 % QK_K == 0,
                        // while the sub-block path (dequantize_q4_nl) handles any row width
                        return op->src[0]->ne[0] % QK4_NL == 0;
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ALL_GATHER:
                return ggml_is_contiguous(op->src[0]);
        case GGML_OP_TOKEN_SCATTER:
                return ggml_is_contiguous(op->src[0]);
        case GGML_OP_ARGMAX:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT32_MAX - 1024;
        case GGML_OP_COUNT_EQUAL:
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16/BF16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_ADD_ID:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                op->src[1]->type == GGML_TYPE_F32 && op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
            if (op->src[0]->type != GGML_TYPE_F32) {
                return false;
            }
#ifndef GGML_CUDA_USE_CUB
            // bitonic path: the row padded to a power of 2 must fit in an int
            return op->src[0]->ne[0] <= (1 << 30);
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_LEAKY_RELU:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[0]);
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type;
        case GGML_OP_DSV4_HC_POST:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type && op->src[2]->type == op->type &&
                (op->src[3] == nullptr || op->src[3]->type == op->type);
        case GGML_OP_HC_MIX:
            if (op->src[2]->type == GGML_TYPE_BF16) {
                // the BF16 arm replays the mmvf block for K = hc_lr (320 or 256) at n_embd >= 1024 and
                // hc_dim % 512 == 0 (the chain's rms and down blocks); other shapes take the unfused chain
                return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                    op->src[3]->type == GGML_TYPE_BF16 && op->src[0]->ne[1] == 4 &&
                    (op->src[2]->ne[1] == 320 || op->src[2]->ne[1] == 256) && op->src[3]->ne[0] == op->src[2]->ne[1] &&
                    op->src[0]->ne[0] >= 1024 && (op->src[0]->ne[0]*4) % 512 == 0 &&
                    (op->src[4] == nullptr || op->src[4]->type == GGML_TYPE_BF16) &&
                    op->type == GGML_TYPE_F32;
            }
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_Q8_0 &&
                (op->src[3]->type == GGML_TYPE_Q8_0 ||
                 // Q6_K up rows: the low-rank-256 rows8 kernel only (hc 4, K = 256)
                 (op->src[3]->type == GGML_TYPE_Q6_K && op->src[3]->ne[0] == QK_K && op->src[2]->ne[1] == QK_K &&
                  op->src[0]->ne[1] == 4 && op->src[0]->ne[0] % 32 == 0 &&
                  op->src[3]->ne[1] == 4*op->src[0]->ne[0])) &&
                (op->src[4] == nullptr || op->src[4]->type == GGML_TYPE_F32 || op->src[4]->type == GGML_TYPE_Q8_0) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_HC_COMBINE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_FLASH_ATTN_QSA:
            return ggml_cuda_flash_attn_qsa_supported(dev_ctx->device, op);
        case GGML_OP_KV_POOL:
            if (ggml_get_op_params_i32(op, 1) == 1) {
                // ours: the drop form (ggml_kv_pool_drop)
                return op->type == GGML_TYPE_I32 && op->src[0] != nullptr &&
                    (op->src[0]->type == GGML_TYPE_I64 || op->src[0]->type == GGML_TYPE_I32) &&
                    op->src[1] != nullptr && op->src[1]->type == GGML_TYPE_I32;
            }
            // the page-table resolve: I32 ids -> I32 pool positions, plus the mirror->pool fills
            return op->type == GGML_TYPE_I32 && op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
                op->src[1] != nullptr && op->src[1]->type == GGML_TYPE_I32 &&
                op->src[2] != nullptr && op->src[2]->type == GGML_TYPE_I32 &&
                op->src[3] != nullptr && op->src[3]->type == GGML_TYPE_I32 &&
                op->src[4] != nullptr && op->src[4]->type == op->src[6]->type &&
                op->src[5] != nullptr && op->src[5]->type == op->src[7]->type;
        case GGML_OP_INDEXER_TOPK:
            return ggml_cuda_indexer_top_k_supported(dev_ctx->device, op);
        case GGML_OP_INDEXER_SCORE:
            return ggml_cuda_indexer_score_supported(dev_ctx->device, op);
        case GGML_OP_INDEXER_FILL:
            return ggml_cuda_indexer_fill_supported(dev_ctx->device, op);
        case GGML_OP_CUMSUM:
            // only F32 is implemented, and rows must be contiguous (same as the CPU implementation)
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && op->nb[0] == ggml_type_size(op->type);
        case GGML_OP_FILL:
            // BF16 is needed by the generic reduction of BF16 partial sums in the meta backend (the NCCL path takes F32 only)
            return op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16;
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_CUSTOM:
            return ggml_cuda_internal_op_supported(op);
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft)) ||
        // wip/apu-expert-gtt P2: the GTT expert store.  It is a DEVICE buffer type on this device (its backing
        // is registered host memory, one address with the device VA), so an expert table placed in it stays in
        // this device's split and `MUL_MAT_ID` reads it in place.  Not a host buft on purpose: a host buft would
        // make the table a scheduler INPUT and re-upload the expert bank on every ubatch.
        (ggml_backend_buft_is_cuda_gtt_store(buft) && buft->device == dev) ||
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_buft_is_cuda_host_expert(ggml_backend_buffer_type_t buft) {
    // r307: the pageable model mapping behind the pool (`ROCm_HostMap`) is the second half of the tier.  It is
    // recognised by its name because `ggml_backend_buft_is_cuda_host()` above is the PINNED type's identity, and
    // this block is where that buffer type is defined.
    return buft != nullptr && (ggml_backend_buft_is_cuda_host(buft) ||
        buft->iface.get_name == ggml_backend_cuda_host_map_buffer_type_name);
}

// Issue #323: the host-expert offload relaxation, default ON.  `GGML_MOE_HOST_OFFLOAD=0` restores the
// pre-#323 behaviour (a host-expert routed MoE is judged by `GGML_OP_OFFLOAD_MIN_BATCH` alone), for A/B and
// bisection.
static bool ggml_cuda_moe_host_offload() {
    static const bool on = [] {
        const char * e = getenv("GGML_MOE_HOST_OFFLOAD");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // wip/moe-expert-cache: a cache-managed MoE op has its resident experts on the device even at
    // a one-token decode (where `get_op_batch_size` is 1), so offload it so the slot-remap
    // consumer can read the compact arena.  ONLY within the decode band: above it the cache is not
    // involved, and forcing offload there took the >8-token batched decode off its normal path
    // (measured: `llama-batched-bench -npl 16` 137 -> 52 t/s with the cache merely enabled).
    if (moe_cache_enabled() && op->op == GGML_OP_MUL_MAT_ID &&
        op->ne[2] <= MOE_EXPERT_CACHE_MAX_TOK) {
        return true;
    }

    // Issue #323: a routed MoE whose expert bank is in the delivery's HOST-EXPERT tier ALWAYS runs on the
    // GPU, whatever the ubatch width.
    //
    // `GGML_OP_OFFLOAD_MIN_BATCH` (default 32) exists because a host weight is uploaded whole before the op
    // runs, so for a small batch the copy costs more than the CPU compute -- true for a plain host weight and
    // NOT true here, on both axes of the comparison:
    //   * the GPU arm does not upload the bank: the expert cache serves the routed set from the arena/pool,
    //     or streams only the experts that are not resident, through the delivery's own coalesced parallel
    //     read engine (block 15's prefill stream / block 12's staging ring);
    //   * the CPU arm reads the SAME bytes out of the pageable model mapping (Brian's trace: a page fault and
    //     `do_sync_mmap_readahead` per 4 KiB, all OpenMP threads on one page-cache lock) and then computes
    //     them at CPU rates.
    // So between the cache band and 32 tokens the CPU arm was dominated on both counts, and only that window
    // was affected -- at or below the band the take-over above already forces the GPU, at 32 and above the
    // generic threshold did.  Measured (Flash-Next GSQ-RCO IQ3_S, 2 x R9700, `-ncmoe 47 -lme 47`, a 19-token
    // prompt, prompt eval): pool tier **2.2 -> 102.5 t/s**, pinned master **67.6 -> 93.7**, cache off
    // (`MOE_EXPERT_CACHE_MIB=0`) **3.0 -> 17.2**.  It also removes a purity split: the same routed op used to
    // run on a different backend depending on how many tokens happened to share its ubatch.
    //
    // The width-independent offload is the whole point: `MOE_EXPERT_PREFILL_IN_PLACE`-style width gates are
    // decisions about a table the cache manages, and this one is not a width gate.
    if (ggml_cuda_moe_host_offload() && op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * w = op->src[0];
        if (w != nullptr && w->buffer != nullptr && ggml_backend_buft_is_cuda_host_expert(w->buffer->buft)) {
            return true;
        }
    }

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    // block 0019 (two-lane-prefill): only the elapsed-time diagnostic (GGML_SCHED_PAIR_DEBUG>=3) needs a TIMING
    // event, and a timing event is the more expensive one to record.  Keep every other event non-timing so the
    // patch costs the default path nothing.  `hipEventDefault`/`cudaEventDefault` and the elapsed-time query
    // have no hipify alias, so they follow the `#ifdef GGML_USE_HIP` form this file already uses (the per-op
    // timing block) -- an unguarded `hip*` spelling does not compile for CUDA (nvcc).

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
static size_t g_h2d_stage_cap_bytes = 0;
static size_t g_stage_max_table    = 0;
// wip/flash-next-prefill: ONE transport buffer's bytes, published by `llama_context` (`slab_set_stage_unit`).  The
// region request is DERIVED from it -- `unit x depth`, capped -- so the depth has exactly one owner and no layer
// re-derives the other's half of the number.  0 = the context did not size a unit (a pre-context preflight only;
// the context always publishes one for a host-expert model).
static size_t g_transport_unit_bytes = 0;

// wip/flash-next-prefill: the H2D transport's buffer COUNT -- the backend's own number (declared in `ggml-cuda.h`,
// so the CUDA layer reads it without pulling `ggml-backend.h` into `common.cuh`).  The generic layers do not call
// it: they read it through the existing `slab_stage_slots` device hook, which returns it, so the scheduler's
// pipeline depth, this backend's stage slots + the slab's transport region and the Meta backend's per-device ring
// depth cannot drift apart.
//
// Precedence: `GGML_SCHED_PIPELINE_BUFS`, then the LATE decision from the settled arena
// (`ggml_backend_cuda_transport_bufs_set`), then 3.  The decision is 0..3: **0 means GATHER** (no region carved,
// so the selector leaves every host weight to the gather), 1..3 is a pipeline of that many buffers.  The one alias
// is `GGML_SCHED_STAGE_SLOTS`, the name the released block documents for the depth it used to set.
//
// This is the ONE parser: the scheduler and the Meta backend read the answer through the `slab_stage_slots` device
// hook instead of reading the environment themselves, so a rename cannot leave one layer on the old spelling.
static int g_transport_bufs_env     = -2;  // -2 = not read yet, -1 = unset, 0..3 = the override (0 = GATHER)
static int g_transport_bufs_decided = -1;  // -1 = not decided yet; 0..3 = the decision (0 = GATHER)

static int ggml_cuda_transport_bufs_env(void) {
    if (g_transport_bufs_env != -2) {
        return g_transport_bufs_env;
    }
    const char * e = getenv("GGML_SCHED_PIPELINE_BUFS");
    if (e == nullptr || e[0] == '\0') {
        e = getenv("GGML_SCHED_STAGE_SLOTS");   // the released block's name for the depth
    }
    int v = (e != nullptr && e[0] != '\0') ? atoi(e) : -1;
    if (v < 0) {
        v = -1;                 // unset (or unparseable): the residency rule decides
    } else if (v > 3) {
        // 1..3 is the pipeline's range (the scheduler's buffer arrays are [4]).
        v = 3;
    }
    // v == 0 is a REAL ANSWER and not "unset": it means GATHER (no region carved, the selector leaves every
    // host weight to the gather).  Reading it as unset made `GGML_SCHED_PIPELINE_BUFS=0` inert -- the documented
    // arm silently became "let the residency rule pick 3" (issue #368, reported by @DanoPTT).
    g_transport_bufs_env = v;
    return v;
}

int ggml_backend_cuda_transport_bufs(void) {
    const int env = ggml_cuda_transport_bufs_env();
    if (env >= 0) {
        return env;
    }
    return g_transport_bufs_decided >= 0 ? g_transport_bufs_decided : 3;
}

void ggml_backend_cuda_transport_bufs_set(int n) {
    const int env = ggml_cuda_transport_bufs_env();
    if (env >= 0) {
        GGML_LOG_INFO("%s: the transport's buffer count is pinned at %d by GGML_SCHED_PIPELINE_BUFS (or an alias); "
                      "the residency rule's answer (%d) is not applied\n", __func__, env, n);
        return;
    }
    const int v = n < 0 ? 0 : (n > 3 ? 3 : n);   // 0 = GATHER; 1..3 = the pipeline's buffers (arrays are [4])
    if (g_transport_bufs_decided >= 0) {
        // Decided ONCE.  A count that follows every arena re-size flaps (measured before: 1 on the priming
        // pass, 3 once the slab settled, then 1 again, and every 1-buffer graph costs ~21 %), so a later
        // disagreement is reported and ignored.
        if (v != g_transport_bufs_decided) {
            GGML_LOG_INFO("%s: the transport's buffer count is already decided as %d; keeping it (a later call "
                          "wants %d)\n", __func__, g_transport_bufs_decided, v);
        }
        return;
    }
    g_transport_bufs_decided = v;
}

size_t ggml_cuda_h2d_stage_cap_bytes() {
    return g_h2d_stage_cap_bytes != 0 ? g_h2d_stage_cap_bytes : (size_t) 6144 << 20;
}

void ggml_cuda_h2d_stage_cap_set(size_t bytes) {
    g_h2d_stage_cap_bytes = bytes;
}

// r362 (issue #368): the ZERO-CARVE rule -- when this run wants NO whole-table H2D staging region at all, so the
// slab should reserve nothing for the transport.
//
// The region is not free.  It sits above the decode/verify band, so placing the wide (prefill) compute view behind it
// moves the slab's work boundary by the region's whole extent, and the arena stands those tables down -- residency
// the prefill then re-reads from the host every ubatch, and the arena has to REFILL after the drop before decode runs
// at its steady rate again.  Measured (1 x R9700, Flash-Next GSQ-RCO-IQ3_XXS, `-ncmoe 47 --host-experts pool
// -c 131072 -ub 8192`, an 89199-token prompt): a 6656 MiB staging region moved the boundary 3264 -> 11776 MiB and
// 8500 MiB / 51 tables stood down at every prefill plus their 54-table re-arm at the drop, 1895.4 t/s prefill /
// 34.18 t/s decode; without it the boundary stays at 3328 MiB, no table stands down, and the same run reads
// 1942.7 / 35.00 t/s (+2.5 % / +2.5 %).
//
// So when nothing will fill the region, reserve nothing.  That is true on the loader's POOL tier when the transport
// is the gather (`GGML_SCHED_STAGE_SELECT=0` with `GGML_SCHED_DEVGATHER` still gathering pool-backed tables -- the arm
// the r362 measurements were taken on), and it is true whenever staging is switched off outright
// (`GGML_SCHED_STAGE=0`, whose transport is then the gather for a pool-backed table).  A region carved for a
// transport that will not run is pure loss: it evicts arena during the prefill and buys no overlap.
//
// The answer is LATCHED at the preflight that can ask it.  The test needs `moe_cache_host_pool_requested()`, which
// takes the expert cache's mutex, while every LATE caller of the region request runs UNDER that mutex.  It was not
// re-asked at all before, which undid the answer: a `GGML_SCHED_STAGE=0` or `GGML_SCHED_STAGE_SELECT=0` run carved
// the full `unit x depth` region anyway (issue #368: the gather arm's `SLAB_INIT ... transport_req=1.32 GiB` and its
// 3642 MiB of prefill-time stand-downs were identical to the staging arm's), and `GGML_SCHED_STAGE=0` then took the
// scheduler's SERIAL whole-table upload rather than the gather because a carved region made the selector choose
// staging.  Latched once, read by every request.  -1 = not asked yet.
static int g_transport_zero_carve = -1;

// issue #388/#389: THE FILL MUST BE ABLE TO KEEP UP.  The staged fill moves one DMA per host RUN of experts
// (~1.6-1.9 MiB on this model class) and the copy engine serializes them, so what a fill achieves is
// `piece / (latency + piece/bandwidth)` -- NOT the 512 MiB ceiling the transport policy was written against.
// Two boxes can calibrate within 10 % of each other and fill 1.7x apart (measured: 13.4 GB/s here against 8.1 on
// the reporter's PCIe 3.0 x16 box, whose 512 MiB rates are 14.4 and 12.5-13.3).  The fill has to hide behind the
// prefill's compute, and the compute consumes ~3 MB/token at 2 500-3 100 t/s on the delivery's own shapes, i.e.
// the fill needs >= 7.5 GB/s and comfortably ~10.
//
// Below the floor the staged transport cannot pay for itself on ANY shape, and it does not merely fail to pay:
// the transport region is what pushes the prefill view above the always-resident decode band, so a carve for a
// transport that cannot keep up costs the arena twice -- once while the prefill evicts into it, once after the
// drop when the arena has to refill (issue #389: the reporter's short decode after a long prefill is 21 % slow
// against r368, whose layout had no region at all).  So the region is not carved: the r362 zero-carve layout
// stands, the transport is the gather, and the decision cannot be re-taken at runtime because the link cannot
// change under it.  That is the same answer `GGML_SCHED_STAGE_SELECT=0` gives, arrived at from a measurement
// instead of from the operator.
//
// This is a GATE, not a re-tuning: a box whose fill is above the floor keeps every decision it had (the runtime
// rule below is untouched), so the delivery's own arms are behaviourally identical by construction.
//
// `TODO` #471: the verdict is per DEVICE, with a sticky process-wide DECLINE that wins.  The floor asks a question
// about a LINK, so it can only be answered per card -- but its answer is spent on a process-wide decision (the
// region request is one value applied to every idle slab, and a split's consumer waits for all of its children),
// so it must be taken over the pair the same way every other pair-wide answer in this transport already is
// (`ggml_backend_meta_stage_h2d_gbps` returns the min link, `ggml_backend_meta_device_slab_stage_slots` the min
// depth).  A KEEP therefore latches only for the device that measured it; a DECLINE latches for the process.  That
// is what makes the answer follow the hardware instead of the enumeration order: before the fix one bit answered
// for every device and the rest were never probed, so a mixed-link pair carved whenever its FAST card came first.
// A mixed carve/no-carve outcome therefore cannot arise, and the region request stays one process-wide value
// (the minimum across the devices that kept, which a decline pins to zero).
struct transport_fill_memo_t {
    int  verdict [GGML_CUDA_MAX_DEVICES];   // 1 = keeps up, 0 = below the floor, -1 = not asked on this device
    bool declined = false;                  // sticky: any device's decline wins, process-wide
    transport_fill_memo_t() { for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) { verdict[d] = -1; } }
};
static transport_fill_memo_t g_transport_fill_memo;
// Whether the r381 check is part of this run's decision at all (the preflight found the staged transport in play).
// Read by the latch's escalation path so a device that is not behind a staged transport is never probed.
static bool g_transport_fill_in_play = false;

// The floor, in GB/s.  `GGML_SCHED_STAGE_FILL_GBPS` overrides; `GGML_SCHED_STAGE_FILL_KEEPUP=0` removes the test
// (restores the pre-r381 rule: carve whenever staging could be chosen).
static float slab_transport_fill_floor_gbps(void) {
    static const float v = [] {
        const char * e = getenv("GGML_SCHED_STAGE_FILL_GBPS");
        const double d = e != nullptr ? atof(e) : 0.0;
        return (float) (d > 0.0 ? d : 10.0);
    }();
    return v;
}

// The probe's copy size, in bytes: the staged fill's own granularity.
static size_t slab_transport_fill_piece(size_t max_host_table) {
    static const size_t mib = [] {
        const char * e = getenv("GGML_SCHED_STAGE_FILL_MIB");
        const long v = e != nullptr ? atol(e) : 0;
        return (size_t) (v > 0 ? v : 2);
    }();
    size_t piece = mib << 20;
    // Never probe wider than the largest table a fill can move (a tiny model would otherwise measure a copy the
    // transport never issues).
    if (max_host_table > 0 && piece > max_host_table) {
        piece = max_host_table;
    }
    return piece < (size_t) 4096 ? (size_t) 4096 : piece;
}

static bool slab_transport_fill_keepup(int device, size_t max_host_table) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return true;   // no device to measure: keep the pre-existing behaviour
    }
    if (g_transport_fill_memo.declined) {
        return false;   // TODO #471: a decline from ANY device is process-wide and wins
    }
    int & memo = g_transport_fill_memo.verdict[device];
    if (memo >= 0) {
        return memo != 0;
    }
    const char * off = getenv("GGML_SCHED_STAGE_FILL_KEEPUP");
    if (off != nullptr && off[0] != '\0' && atoi(off) == 0) {
        memo = 1;
        return true;
    }
    const size_t piece = slab_transport_fill_piece(max_host_table);
    const float  fill  = ggml_cuda_device_h2d_fill_gbps(device, piece);
    if (fill <= 0.0f) {
        memo = 1;   // no verdict: keep the pre-existing behaviour
        return true;
    }
    const float floor_gbps = slab_transport_fill_floor_gbps();
    const float link       = ggml_cuda_device_h2d_gbps(device);   // 0.0 when the scheduler has not calibrated yet
    memo = fill < floor_gbps ? 0 : 1;
    if (memo == 0) {
        g_transport_fill_memo.declined = true;
    }
    if (link > 0.0f) {
        GGML_LOG_INFO("%s: device %d: the 512 MiB link ceiling is %.1f GB/s against the fill's %.1f GB/s at "
                      "%.1f MiB per copy\n", __func__, device, (double) link, (double) fill,
                      (double) piece / 1048576.0);
    }
    GGML_LOG_INFO("%s: device %d: transport fill check: the staged fill moves %.1f MiB per copy at %.1f GB/s, "
                  "the floor is %.1f GB/s -> %s\n", __func__, device, (double) piece / 1048576.0, (double) fill,
                  (double) floor_gbps,
                  fill < floor_gbps ? "BELOW it: the staged transport cannot hide behind the prefill's compute on "
                                      "this link, so no transport region is carved and the gather is the "
                                      "transport (GGML_SCHED_STAGE_FILL_GBPS overrides, "
                                      "GGML_SCHED_STAGE_FILL_KEEPUP=0 disables this test)"
                                    : "at or above it: the staged transport stays reachable and the runtime "
                                      "selector decides as before");
    return memo != 0;
}

// Latch the answer.  Only legal where the cache mutex is NOT held, so it runs from `slab_stage_region_bytes`
// (the model-load preflight and the context's stage-cap hook), never from the region request itself.
static bool slab_stage_region_zero_carve_latch(int device, size_t max_host_table) {
    if (g_transport_zero_carve < 0) {
        bool zero = false;
        g_transport_fill_in_play = moe_cache_host_pool_requested();
        if (g_transport_fill_in_play) {
            const char * stage_env  = getenv("GGML_SCHED_STAGE");
            const char * select_env = getenv("GGML_SCHED_STAGE_SELECT");
            const char * dg         = getenv("GGML_SCHED_DEVGATHER");
            const bool staging_disabled = stage_env  != nullptr && atoi(stage_env) == 0;
            const bool selector_off     = select_env != nullptr && select_env[0] != '\0' && atoi(select_env) == 0;
            // `GGML_SCHED_DEVGATHER`: 0 = off (stage), 1 = pool-backed tables only (the default), 2 = force.  Both
            // gather modes gather a pool-backed table, so the test is `!= 0`.
            const bool gathers_pool     = dg == nullptr || dg[0] == '\0' || atoi(dg) != 0;
            zero = staging_disabled || (selector_off && gathers_pool);
            // issue #388/#389: and a link whose fill cannot keep up gets the same answer, whatever the operator's
            // switches say (a transport region for a fill that cannot hide is pure loss -- see
            // `slab_transport_fill_keepup`).
            if (!zero) {
                zero = !slab_transport_fill_keepup(device, max_host_table);
            }
        }
        g_transport_zero_carve = zero ? 1 : 0;
    } else if (g_transport_zero_carve == 0 && g_transport_fill_in_play &&
               !slab_transport_fill_keepup(device, max_host_table)) {
        // TODO #471: the carve answer is latched once (it is asked under the cache's mutex rules), but a LATER
        // device's fill check can still DECLINE for the whole process -- a decline wins.  Every preflight runs at
        // model load, before any slab exists, so this escalation lands before a carve is taken: the device's own
        // `slab_stage_region_bytes` then reads 0 and the following `ggml_cuda_slab_set_stage_region(0)` withdraws
        // the request for every slab.
        g_transport_zero_carve = 1;
    }
    return g_transport_zero_carve == 1;
}

// The latched answer, safe to read under the cache mutex.  Unlatched means CARVE (the pre-latch behaviour), which
// only happens for a device whose preflight never ran.
static bool slab_stage_region_zero_carve(void) {
    return g_transport_zero_carve == 1;
}

static size_t slab_stage_region_bytes(int device, size_t max_host_table) {
    // Bytes the movable-boundary slab should reserve for the whole-table H2D staging transport: one slot per
    // host table (see `h2d_stage_region_bytes`), or nothing when this run's transport is not the staging one.
    // This is the one place the rule is ASKED, so it is also where the answer is latched for the late callers.
    if (slab_stage_region_zero_carve_latch(device, max_host_table)) {
        return 0;
    }
    return ggml_backend_cuda_context::h2d_stage_region_bytes(max_host_table);
}

// wip/flash-next-prefill: DERIVE the transport region's request -- one buffer's bytes times the
// transport's DEPTH, capped -- and publish it to the slab.  This is the ONLY place the two halves are combined:
// the context publishes the unit (it knows the model's largest split set), the residency rule publishes the
// depth (it knows the arena), and neither multiplies by a number it does not own.
static void ggml_cuda_transport_region_request(void) {
    if (g_transport_unit_bytes == 0) {
        return;
    }
    // A depth of 0 requests NO region: the selector's "is a region carved?" test then answers no and every
    // host weight gathers, which is the transport this shape wants.
    size_t want = g_transport_unit_bytes * (size_t) ggml_backend_cuda_transport_bufs();
    const size_t cap = ggml_cuda_h2d_stage_cap_bytes();
    if (want > 0 && cap > 0 && want > cap) {
        want = cap;
    }
    // `ggml_cuda_slab_set_stage_region` drops an IDLE carve when the value changes, so the first prefill of a
    // process uses the depth the residency rule settled on instead of the provisional one.
    //
    // A ZERO-CARVE run requests no region whatever the depth says -- the depth is only half the request, and the
    // other half is the r362 rule below (`slab_stage_region_bytes`).  Every late caller of this helper runs under the
    // expert cache's mutex, so the rule is read from the answer latched at the preflight instead of re-asked.
    if (slab_stage_region_zero_carve()) {
        want = 0;
    }
    ggml_cuda_slab_set_stage_region(want);
}

// wip/flash-next-prefill: choose the H2D transport's buffer COUNT from the expert cache's SETTLED ARENA, not from
// the free VRAM at startup (which knows nothing about the arena the run actually gets).
//
// The buffers are a carve INSIDE the slab (`transport region`), so the real trade is PREFILL overlap against the
// DECODE arena: three buffers are ~2 % faster at prefill than two, but the third one's set comes out of the
// arena, and on a shape whose arena cannot hold a good working/hot set that costs more decode than the prefill
// gains.  Hence, once the slab has grown and the arena is settled (the `MoE expert cache (auto): arena ...
// residency` line is the moment), with one buffer of slack at each step -- the marginal question is always
// "what does the NEXT buffer leave behind":
//
//   * the arena left after TWO buffers holds < 20 % of the host set  ->  1 buffer
//   * the arena left after THREE buffers holds < 40 % of the host set  ->  2 buffers
//   * otherwise                                                         ->  3 buffers
//
// One buffer's bytes are the ones the CONTEXT published (`g_transport_unit_bytes`), i.e. exactly what the region
// is sized from; a pre-context call prices a buffer from the carve itself.  The answer is FROZEN
// (`ggml_backend_cuda_transport_bufs_set`) -- a count that follows every arena re-size flaps -- and the region
// request is then re-derived from `unit x depth`, which the next wide view carves.
void ggml_cuda_moe_transport_decide(int64_t arena_bytes, int64_t host_total_bytes) {
    if (arena_bytes <= 0 || host_total_bytes <= 0) {
        return;
    }
    const int      cur    = ggml_backend_cuda_transport_bufs();
    const size_t   region = ggml_cuda_slab_stage_request();
    if (region == 0 || g_stage_max_table == 0) {
        return;   // no transport region requested (staging off, or the cache keeps the whole host set)
    }
    // One buffer's bytes: what the context published when it can, else the carve itself over the current depth.
    const size_t unit = g_transport_unit_bytes > 0 ? g_transport_unit_bytes
                                                  : region / (size_t) (cur > 0 ? cur : 1);
    if (unit == 0) {
        return;
    }
    const auto left_after = [&](int n) -> int64_t {
        return arena_bytes - (int64_t) n * (int64_t) unit;
    };
    const auto res_after = [&](int n) -> double {
        const int64_t left = left_after(n);
        return left <= 0 ? 0.0 : 100.0 * (double) left / (double) host_total_bytes;
    };
    // The maintainer's table.  The floor is the slab's own minimum arena (`GGML_CUDA_SLAB_MIN_ARENA_MIB`,
    // default 2048 MiB), so the low end asks what the arena must be left with rather than a percentage of the
    // host set -- and the third buffer has to earn its arena:
    //
    //   one buffer would take the arena below the minimum  ->  0 buffers: GATHER (no carve, no staging)
    //   two buffers would take the arena below the minimum  ->  1 buffer
    //   three buffers would leave < 40 % of the host set    ->  2 buffers
    //   otherwise                                           ->  3 buffers
    //
    // 0 is a real answer, not a fallback: the region request becomes 0, the selector's "is a region carved?"
    // test answers no, and every host weight gathers -- the honest transport for a shape whose arena cannot
    // afford even one buffer (a one-buffer pipeline cannot overlap, so staging there buys nothing and costs
    // the carve).  Measured on 122B-A10B (15 % coverage): gather 1030 t/s, a forced 1 buffer 1031 (no
    // overlap), 2 buffers 1186, 3 buffers 1274.
    //
    // WHAT THE DEPTH COSTS, and it is NOT the final arena size: the region is a carve inside the work band, so
    // it sits above the decode/verify band and under the wide (prefill) view, and every MiB it takes during a
    // prefill is a MiB of arena the wide pass has to EVICT -- and the arena then has to REFILL after the drop
    // (re-reading those tables from the host) before decode runs at its steady rate again.  So the trade is
    // prefill overlap against eviction-during-prefill + refill-after-drop, which is why the answer is a table and
    // why the UNIT below matters as much as the count: a region sized 2.5-3x the real split input evicted that
    // much extra for nothing (measured on 122B-A10B, 1500 greedy tokens after an 89k prefill, with the unit
    // fixed: gather pp 939 / tg 18.5, fills 108k, evictions 95k; 2 buffers pp 1190 / tg 18.4, fills 107k,
    // evictions 93k; 3 buffers pp 1274 / tg 18.5, fills 104k, evictions 92k -- i.e. on this shape more staging
    // evicts LESS, because it stops the per-expert gather hammering the arena).
    const size_t  min_arena = (size_t) ggml_cuda_slab_min_arena_mib() << 20;
    int n = 3;
    if (res_after(3) < 40.0) {                       n = 2; }
    if (left_after(2) < (int64_t) min_arena) {       n = 1; }
    if (left_after(1) < (int64_t) min_arena) {       n = 0; }
    ggml_backend_cuda_transport_bufs_set(n);
    const int now = ggml_backend_cuda_transport_bufs();
    if (now != cur) {
        // The region is `unit x depth`: re-derive it through the ONE helper.  This runs under the cache mutex, so
        // it must NOT go through `slab_stage_region_bytes`, which re-runs the zero-carve test and that calls
        // `moe_cache_host_pool_requested()` -- which takes the same mutex (a self-deadlock: the run stops dead at
        // the census line, with no host tier allocated).  A changed request also drops an idle carve, so the depth
        // applies to the NEXT wide view rather than only after the next prefill -> decode transition.
        ggml_cuda_transport_region_request();
    }
    // Report the request BEFORE and AFTER the re-derive (not a prediction).
    const size_t region_after = ggml_cuda_slab_stage_request();
    GGML_LOG_INFO("%s: transport buffers: %d -> %d%s.  Settled arena %.1f MiB (%.1f %% of the %.1f MiB host set), "
                  "%.1f MiB per buffer: the arena left after 1/2/3 buffer(s) is %.1f/%.1f/%.1f MiB (%.1f/%.1f/%.1f %% "
                  "residency); one buffer must leave >= the %.0f MiB slab minimum (it leaves %.1f MiB, %s), two "
                  "buffers the same (%.1f MiB, %s) and the third needs >= 40 %% residency (it leaves %.1f %%).  The "
                  "transport region request goes %.1f -> %.1f MiB.\n",
                  __func__, cur, now, now == 0 ? " (GATHER: the transport declines for this run)" : "",
                  (double) arena_bytes / 1048576.0, 100.0 * (double) arena_bytes / (double) host_total_bytes,
                  (double) host_total_bytes / 1048576.0, (double) unit / 1048576.0,
                  (double) left_after(1) / 1048576.0, (double) left_after(2) / 1048576.0,
                  (double) left_after(3) / 1048576.0, res_after(1), res_after(2), res_after(3),
                  (double) min_arena / 1048576.0, (double) left_after(1) / 1048576.0,
                  left_after(1) >= (int64_t) min_arena ? "ok" : "TOO TIGHT",
                  (double) left_after(2) / 1048576.0,
                  left_after(2) >= (int64_t) min_arena ? "ok" : "TOO TIGHT -- 1 buffer",
                  res_after(3),
                  (double) region / 1048576.0, (double) region_after / 1048576.0);
}

static bool ggml_backend_cuda_device_moe_cache_preflight(ggml_backend_dev_t dev, size_t host_expert_bytes, size_t aux_reserve_bytes, size_t max_host_table_bytes) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool on = moe_cache_preflight(ctx->device, host_expert_bytes, aux_reserve_bytes);
    if (on && moe_cache_gtt_arena()) {
        // wip/apu-expert-gtt P3: the GTT tier's arena is REGISTERED HOST MEMORY, not a VRAM slab, so the
        // movable-boundary slab has nothing to do here -- and arming it is actively wrong on a UMA device:
        // it sizes itself as `free VRAM - reserve`, which on a shared host/device pool is the whole machine
        // (measured elsewhere at `SLAB_INIT size(VA)=98.44 GiB mapped=98.19 GiB` on this 123 GiB box, the
        // over-commit).  The tier's budget is the store's extent and nothing else.  Disarm so the compute
        // buffers take their plain path and the census has no slab to report.
        ggml_cuda_slab_disarm();
        return on;
    }
    if (on) {
        // fit-slab-accounting revival (G3): remember the draft-context estimate for the slab reserve (it
        // is created BEFORE the draft context, so the reserve has to leave room for it).
        ggml_cuda_slab_set_aux_reserve(aux_reserve_bytes);
        // wip/slab-ring-region: size the slab's reserved, non-evictable staging region from the largest
        // host-resident weight table.  Done here, before the slab is created, so the hole is part of the
        // slab from birth and never competes with the post-slab consumers for free VRAM.  The context may
        // later re-apply an auto-size cap (`slab_set_stage_cap`) before the slab actually exists.
        g_stage_max_table = max_host_table_bytes;
        ggml_cuda_slab_set_stage_region(slab_stage_region_bytes(ctx->device, max_host_table_bytes));
        // This model HAS host-resident experts, so the work/arena split is meaningful -- arm the slab.
        // Dense models never reach here (`llama_model_moe_cache_preflight` skips an empty host-expert map),
        // which is what keeps the slab off them.  Runs before the context, so before any compute buffer.
        ggml_cuda_slab_arm();
    } else {
        // The preflight now runs once at model load (universal, aux 0) and again from `common` with the
        // draft/MTP aux; if the better-informed call declines the cache, undo the earlier arm so a
        // cache-off run does not still withhold VRAM for an arena it will never use.
        ggml_cuda_slab_disarm();
    }
    return on;
}

static void ggml_backend_cuda_device_moe_cache_set_reserve(ggml_backend_dev_t dev, size_t bytes) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    moe_cache_set_extra_reserve(ctx->device, bytes);
}

static bool ggml_backend_cuda_device_moe_cache_stats(ggml_backend_dev_t dev, int64_t * hits, int64_t * misses, int64_t * arena_bytes) {
    (void) dev;
    return moe_cache_get_stats(hits, misses, arena_bytes);
}

// TODO #59: the expert cache's decode/verify band for this device (0 = the cache is not active, so a
// speculative verify batch has no band to respect).  `common` clamps the draftless speculators' draft
// length to `band - 1` so every verify batch stays inside it: above the band the routed `MUL_MAT_ID`
// leaves the arena and its experts are streamed from the pinned host master every step, which on a
// host-expert config costs far more than the extra accepted tokens buy.
static int ggml_backend_cuda_device_moe_cache_band(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    return moe_cache_enabled() ? moe_cache_max_tok_dev(ctx->device) : 0;
}

static bool ggml_backend_cuda_moe_cache_pool_backed(ggml_backend_t backend, const struct ggml_tensor * weight) {
    // wip/host-pool-speed (#131): see the iface comment.  `backend->context` is the CUDA backend context.
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    return moe_cache_table_is_pool(weight, ctx->device);
}

// wip/flash-next-prefill: the transport selector's input (see the iface comment).
static void ggml_backend_cuda_moe_cache_residency(ggml_backend_t backend, int64_t * covered, int64_t * host,
                                                 int64_t * gather_read) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (covered != nullptr) { *covered = 0; }
    if (host != nullptr)    { *host    = 0; }
    if (ctx == nullptr) {
        if (gather_read != nullptr) { *gather_read = 0; }
        return;
    }
    (void) moe_cache_residency(ctx->device, covered, host, gather_read);
}

static void ggml_backend_cuda_device_moe_cache_forget(ggml_backend_dev_t dev) {
    // r143: the model that registered this device's host-expert tables is being freed (`llama_model_free`).
    // Drop them before its host masters go: the deferred arena sizing fills EVERY registered table, so a
    // surviving table would read freed memory (a host memcpy SIGSEGV in `fill_slot_from_host`).
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    if (moe_cache_enabled() || moe_cache_has_tables() || moe_cache_has_preflight(ctx->device)) {
        moe_cache_forget_all(ctx->device);
    }
}

static bool ggml_backend_cuda_device_moe_cache_rearm(ggml_backend_dev_t dev) {
    // OPEN 2 (TODO #42): re-arm the expert-cache arena after a compute-buffer drop returned the VRAM.
    (void) dev;
    const bool rearmed = moe_cache_rearm();
    // Debug validator (no-op unless MOE_EXPERT_CACHE_VALIDATE is set); runs outside the cache lock.
    moe_cache_validate("after-rearm");
    return rearmed;
}

// issue #130: route the host-pool entry points through the device API so that libllama does not
// forward-declare and call a ggml-cuda symbol directly (a backend-DL build, and a Windows DLL, only
// export what is marked GGML_API).  The pool is global in ggml-cuda, so any CUDA device serves.
static void ggml_backend_cuda_device_moe_cache_set_host_pool(ggml_backend_dev_t dev, bool on) {
    (void) dev;
    moe_cache_set_host_pool(on);
}

// wip/host-expert-tier: the persisted heat prior, so the loader can fill the pinned host-master tier in
// descending hotness.  The prior is process-global in the cache, so any CUDA device serves.
static void ggml_backend_cuda_device_moe_cache_set_host_fill_mode(ggml_backend_dev_t dev, int direct) {
    GGML_UNUSED(dev);
    moe_cache_set_host_fill_mode(direct);
}

static void ggml_backend_cuda_device_moe_cache_set_host_pool_budget(ggml_backend_dev_t dev, size_t bytes,
                                                                    bool explicit_abs) {
    (void) dev;
    moe_cache_set_host_pool_budget(bytes, explicit_abs);
}

static void ggml_backend_cuda_device_moe_heat_open(ggml_backend_dev_t dev, const char * model_path) {
    (void) dev;
    moe_cache_heat_open(model_path);
}

static int64_t ggml_backend_cuda_device_moe_heat_score(ggml_backend_dev_t dev, int layer, const char * name,
                                                       int n_experts, size_t host_bytes) {
    (void) dev;
    return moe_cache_heat_table_score(layer, name, n_experts, host_bytes);
}

static void ggml_backend_cuda_device_moe_cache_set_host_source(ggml_backend_dev_t dev,
        const void * tensor_data, const char * path, size_t offs,
        int n_experts, size_t host_bytes, size_t total_bytes) {
    (void) dev;
    moe_cache_set_host_source(tensor_data, path, offs, n_experts, host_bytes, total_bytes);
}

// wip/host-expert-master-drop (TODO #55): the pool-backed host expert master buffer type, or NULL when
// this device must keep the pinned master.  A discrete GPU reads a pageable mapping only through the
// pinned pool, so the mode is offered there.  An INTEGRATED (APU) device shares host memory with the
// GPU, so there is no pinned duplicated copy to drop and its host buffers are directly usable -- it
// keeps the historical pinned master.
static ggml_backend_buffer_type_t ggml_backend_cuda_device_moe_host_master_buft(ggml_backend_dev_t dev) {
    const ggml_backend_cuda_device_context * dev_ctx = (const ggml_backend_cuda_device_context *) dev->context;
    if (dev_ctx == nullptr) {
        return nullptr;
    }
    if (ggml_cuda_info().devices[dev_ctx->device].integrated) {
        // wip/apu-expert-gtt P3: with the GTT store as the ARENA there is no pinned master at all -- the expert
        // tensors stay in the read-only model mapping (nothing allocated, nothing pinned) and the cache serves
        // every read from the GTT store.  `llama-model.cpp`'s `host_master_mapped` path then places them straight
        // into the mapping, which is the zero-copy source of truth this tier wants, and the buffer type still
        // carries this device so the scheduler offloads each expert op to its own layer's GPU.
        return moe_cache_gtt_arena() ? ggml_backend_cuda_host_map_buffer_type_dev(dev_ctx->device) : nullptr;
    }
    return ggml_backend_cuda_host_map_buffer_type_dev(dev_ctx->device);
}

// wip/apu-expert-gtt P2: the two device hooks the model loader reaches the GTT expert store through.
//
// `open` accepts (or refuses) a budget and answers the buffer type the resident expert tables should be
// placed in; the loader makes the placement decision itself (`plan_host_expert_placement`, so `-lme` and the
// heat ranking are the DISCRETE path's own code, not a second policy).  `report` prints the once-per-load
// census, with the bytes the loader read from the GGUF into the GTT store.
static ggml_backend_buffer_type_t ggml_backend_cuda_device_gtt_store_open(ggml_backend_dev_t dev,
        size_t extent_bytes, const char * source) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    if (dev_ctx == nullptr || !ggml_cuda_gtt_store_wanted()) {
        return nullptr;
    }
    // An APU only: on a discrete device the expert set belongs in VRAM, and this tier would be host memory
    // read across PCIe.  Same `prop.integrated` question the expert cache's own guard asks, and the reason
    // the GTT store must be provably inert on every non-APU device.
    if (!ggml_cuda_info().devices[dev_ctx->device].integrated) {
        return nullptr;
    }
    ggml_cuda_set_device(dev_ctx->device);
    char err[192] = {0};
    if (!ggml_cuda_gtt_store_open(dev_ctx->device, extent_bytes, source, err, sizeof(err))) {
        GGML_LOG_WARN("%s: device %d: no GTT expert store: %s\n", __func__, dev_ctx->device, err);
        return nullptr;
    }
    return ggml_backend_cuda_gtt_store_buffer_type(dev_ctx->device);
}

static bool ggml_backend_cuda_device_gtt_store_arena(ggml_backend_dev_t dev, size_t extent_bytes,
                                                    const int * pinned_layers, int n_pinned_layers) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    if (dev_ctx == nullptr || !ggml_cuda_gtt_store_wanted() || moe_cache_gtt_arena()) {
        return moe_cache_gtt_arena();
    }
    if (!ggml_cuda_info().devices[dev_ctx->device].integrated) {
        return false;
    }
    ggml_cuda_set_device(dev_ctx->device);
    char err[192] = {0};
    if (!ggml_cuda_gtt_store_open(dev_ctx->device, extent_bytes, "arena", err, sizeof(err))) {
        GGML_LOG_WARN("%s: device %d: no GTT arena: %s\n", __func__, dev_ctx->device, err);
        return false;
    }
    return moe_cache_preflight_store(dev_ctx->device, extent_bytes, pinned_layers, n_pinned_layers);
}

static size_t ggml_backend_cuda_device_gtt_store_arena_min(ggml_backend_dev_t dev) {
    const ggml_backend_cuda_device_context * dev_ctx = (const ggml_backend_cuda_device_context *) dev->context;
    if (dev_ctx == nullptr || !ggml_cuda_gtt_store_wanted()) {
        return 0;
    }
    // Only an integrated device offers the arena (`gtt_store_arena` refuses every other device), and the floor
    // belongs to the cache that serves it -- one definition, `moe_cache_gtt_arena_floor()`.
    if (!ggml_cuda_info().devices[dev_ctx->device].integrated) {
        return 0;
    }
    return moe_cache_gtt_arena_floor();
}

static size_t ggml_backend_cuda_device_gtt_store_free_bytes(ggml_backend_dev_t dev) {
    const ggml_backend_cuda_device_context * dev_ctx = (const ggml_backend_cuda_device_context *) dev->context;
    if (dev_ctx == nullptr) {
        return SIZE_MAX;
    }
    if (moe_cache_gtt_arena()) {
        // The live store IS this run's arena: its extent is the trunk's budget and the cache reserves its slots
        // out of the same free list, so there is nothing to share.  A second model taking bytes from here would
        // silently shrink the trunk's residency (measured: a 2 550 MiB head out of an 8 192 MiB arena).
        return 0;
    }
    return ggml_cuda_gtt_store_free_bytes(dev_ctx->device);
}

static size_t ggml_backend_cuda_device_gtt_store_lockable(ggml_backend_dev_t dev) {
    const ggml_backend_cuda_device_context * dev_ctx = (const ggml_backend_cuda_device_context *) dev->context;
    if (dev_ctx == nullptr) {
        return SIZE_MAX;
    }
    return ggml_cuda_gtt_store_lockable();
}

// issue #439: does a weight placed on this device come out of a pool of its own, i.e. memory the CPU cannot
// allocate from and the platform's system-RAM figure does not describe?
//
// Windows/WDDM is where this matters.  An APU's frame buffer there is a DEDICATED segment the firmware carves
// out at boot, so the OS's available-RAM figure excludes it and the CPU cannot allocate from it -- which is
// why a 32 GiB carve-out box reports ~10 GiB of MemAvailable while the adapter reports ~44 GiB free.  Past the
// segment's commit limit WDDM does not refuse an allocation, it spills to the adapter's APERTURE segments, and
// those ARE system RAM: so the number the loader needs is the LOCAL segments' free, which is exactly what
// `cudaMemGetInfo` returns on Windows (`ggml_hip_mem_get_info` takes the smaller of HIP's and WDDM's, see
// `wddm-mem.cu`), and the spill over it is charged to the host pool by the caller.
//
// Linux/amdgpu is the other way round: an APU's device allocations are GTT pages, i.e. THE SAME system RAM the
// CPU allocates from, and `MemAvailable` describes them.  Counting them a second time against a device pool of
// their own would drop the over-commit guard that stops a >RAM load (measured 2026-10-19: 121 GiB resident +
// 13 GiB swap on a 123 GiB box), so an integrated device answers FALSE there -- byte for byte today's
// arithmetic.
static void ggml_backend_cuda_device_gtt_store_report(ggml_backend_dev_t dev, size_t filled_bytes,
        int n_tables, int64_t n_slots) {
    const ggml_backend_cuda_device_context * dev_ctx = (const ggml_backend_cuda_device_context *) dev->context;
    if (dev_ctx == nullptr) {
        return;
    }
    ggml_cuda_gtt_store_report(dev_ctx->device, filled_bytes, n_tables, n_slots);
}

static size_t ggml_backend_cuda_device_slab_work_size(ggml_backend_dev_t dev) {
    // OPEN 2 (TODO #42): the movable-boundary slab WORK region's current size (the boundary), or 0 when this
    // device has no slab.  `llama_context` compares it against the narrow size it last settled on to decide
    // whether the compute reserve should follow the workload instead of holding the widest-graph reserve.
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    return ggml_cuda_slab_active(ctx->device) ? ggml_cuda_slab_work_size(ctx->device) : 0;
}

static size_t ggml_backend_cuda_device_slab_stage_region(ggml_backend_dev_t dev) {
    // wip/slab-ring-region (issue #164): the reserved staging region size, or 0 when the slab
    // carved none.  Valid on the narrow side of a narrow -> wide transition, where the ring is disarmed
    // but its region exists, so `llama_context` can skip the drop that would only churn the layout.
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    return ggml_cuda_slab_active(ctx->device) ? ggml_cuda_slab_stage_region(ctx->device) : 0;
}

static bool ggml_backend_cuda_device_slab_enabled(ggml_backend_dev_t dev) {
    // issue #164: the slab's global arm state (`GGML_CUDA_SLAB` env AND the MoE preflight's arm).
    GGML_UNUSED(dev);
    return ggml_cuda_slab_enabled();
}

static size_t ggml_backend_cuda_device_slab_stage_slots(ggml_backend_dev_t dev) {
    // issue #164: the H2D staging-ring depth; the context sizes the slab stage region so one staged table
    // fits per slot.  Model-global, so the device is not consulted.  This is ALSO the generic layers' read of
    // the transport's buffer count (`GGML_SCHED_PIPELINE_BUFS` and its deprecated aliases, or the late residency
    // decision) -- the scheduler and the Meta backend call this hook rather than parsing the environment.
    GGML_UNUSED(dev);
    return (size_t) ggml_backend_cuda_context::h2d_stage_slots();
}

static void ggml_backend_cuda_device_slab_set_stage_cap(ggml_backend_dev_t dev, size_t bytes) {
    // wip/slab-ring-region (issue #164): apply the context's auto-sized ring cap and recompute the region
    // the slab will carve.  Runs BEFORE the slab exists (context reserve), so the whole layout sees it.
    ggml_cuda_h2d_stage_cap_set(bytes);
    if (g_transport_unit_bytes > 0) {
        ggml_cuda_transport_region_request();   // the region is `unit x depth`, capped by this
    } else {
        const ggml_backend_cuda_device_context * dev_ctx =
            (const ggml_backend_cuda_device_context *) dev->context;
        ggml_cuda_slab_set_stage_region(slab_stage_region_bytes(dev_ctx != nullptr ? dev_ctx->device : 0,
                                                                g_stage_max_table));
    }
}

static void ggml_backend_cuda_device_slab_set_stage_unit(ggml_backend_dev_t dev, size_t bytes) {
    // wip/flash-next-prefill: ONE transport buffer's bytes, from `llama_context`.  The request is
    // derived here (`unit x depth`), so publishing the unit is the whole API the depth's owner needs.
    GGML_UNUSED(dev);
    g_transport_unit_bytes = bytes;
    ggml_cuda_transport_region_request();
}

static size_t ggml_backend_cuda_device_slab_headroom_bytes(ggml_backend_dev_t dev) {
    // wip/fit-slab-accounting (Phase 1, re-cut for r37): the configured slab headroom, reported even
    // though the slab is not armed yet.  `--fit` runs BEFORE the MoE preflight arms the slab, and r37
    // makes `ggml_cuda_slab_enabled()` false until then (`env_on && g_slab_armed`), so it cannot gate
    // this getter.  Report the headroom whenever the slab could be created (the env kill switch is on);
    // the fit only consults it for a model that actually has host-resident experts.  On Windows/HIP
    // (WDDM), GGML_CUDA_SLAB defaults to 0 yet `--fit` still needs the headroom reserve, so an explicit
    // GGML_CUDA_SLAB=0 must match unset (GGML_CUDA_SLAB_HEADROOM_MIB=0 still zeroes the floor).
    GGML_UNUSED(dev);
#if defined(_WIN32) && defined(GGML_USE_HIP)
    // Windows WDDM/HIP: GGML_CUDA_SLAB defaults to 0; keep headroom reserve for unset and =0 alike.
#elif defined(GGML_USE_HIP)
    if (!ggml_cuda_slab_configured()) {
        return 0;
    }
#else
    const char * env = getenv("GGML_CUDA_SLAB");
    if (env != NULL && atoi(env) == 0) {
        return 0;
    }
#endif
    return ggml_cuda_slab_headroom_bytes();
}

static void ggml_backend_cuda_device_slab_stage_set(ggml_backend_dev_t dev, bool arm) {
    // wip/slab-ring-region (issue #164): arm/disarm the reserved staging region.  One meta-unit
    // with the wide compute layout: armed at a wide (prefill) pass, disarmed at the prefill -> decode
    // transition so a decode-only stretch returns the ring (and the wide slack) to the arena, which lets
    // the deferred `alloc_all_locked` size the decode arena across it (measured GSQ -ncmoe 48:
    // 8371 -> 33571 MiB, hit 0.94 -> 0.985).  A prefill that follows re-arms the hole and evicts only the
    // tables that filled it while decode-only -- the designed trade-off.
    //
    // A disarm used to be held back until the cache had sized, because the arena could place its hottest
    // tables in the hole and the next arm evicted them -- the "cold re-arm" MTP NaN of
    // archive/work/slab-ring-region §9.4.  That consumer (whole-table staging FROM the cache,
    // `stage_from_cache`) has since been removed and the NaN no longer reproduces (GSQ and the IQ4_NL
    // field config, 0 NaN); the hold-until-sized gate is retired with it.
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    ggml_cuda_slab_stage_set(ctx->device, arm);
}

static void ggml_backend_cuda_device_slab_narrow_floor(ggml_backend_dev_t dev, size_t bytes) {
    // wip/slab-ring-region: pin the narrow (decode/verify) work size; the ring is placed just above it.
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    ggml_cuda_slab_set_narrow_floor(ctx->device, bytes);
}

static void ggml_backend_cuda_device_slab_reserve_wide(ggml_backend_dev_t dev, size_t bytes) {
    // wip/first-prefill-latency: reserve the wide (prefill) work region above the narrow floor + ring.
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    ggml_cuda_slab_reserve_wide(ctx->device, bytes);
}

static void ggml_backend_cuda_device_slab_narrow2_floor(ggml_backend_dev_t dev, size_t bytes) {
    // wip/moe-verify-fusions (narrow-2): pin (idempotently) the MTP draft's compute region from its
    // measured narrow size.  No-op when the slab is not live on this device.
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    ggml_cuda_slab_narrow2_floor(ctx->device, bytes);
}

static void ggml_backend_cuda_device_slab_compute_narrow2(ggml_backend_dev_t dev, bool enable) {
    // wip/moe-verify-fusions (narrow-2): `enable` marks the MTP draft context's COMPUTE allocations.
    // Default: route them to the slab's pinned second narrow region.  `GGML_CUDA_SLAB_NARROW2=0` is the
    // A/B arm -- the draft bypasses the slab entirely (raw cudaMalloc), the session's quick fix.
    GGML_UNUSED(dev);
    ggml_cuda_slab_set_compute_narrow2(enable);
}

static void ggml_backend_cuda_device_slab_compute_plain(ggml_backend_dev_t dev, bool enable) {
    GGML_UNUSED(dev);
    ggml_cuda_slab_set_compute_plain(enable);
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
    /* .moe_cache_preflight     = */ ggml_backend_cuda_device_moe_cache_preflight,
    /* .moe_cache_set_reserve   = */ ggml_backend_cuda_device_moe_cache_set_reserve,
    /* .moe_cache_stats         = */ ggml_backend_cuda_device_moe_cache_stats,
    /* .moe_cache_rearm         = */ ggml_backend_cuda_device_moe_cache_rearm,
    /* .slab_work_size          = */ ggml_backend_cuda_device_slab_work_size,
    /* .slab_headroom_bytes     = */ ggml_backend_cuda_device_slab_headroom_bytes,
    /* .slab_stage_set           = */ ggml_backend_cuda_device_slab_stage_set,
    /* .slab_narrow_floor       = */ ggml_backend_cuda_device_slab_narrow_floor,
    /* .slab_reserve_wide       = */ ggml_backend_cuda_device_slab_reserve_wide,
    /* .slab_narrow2_floor      = */ ggml_backend_cuda_device_slab_narrow2_floor,
    /* .slab_compute_narrow2    = */ ggml_backend_cuda_device_slab_compute_narrow2,
    /* .moe_cache_set_host_pool   = */ ggml_backend_cuda_device_moe_cache_set_host_pool,
    /* .moe_cache_set_host_source = */ ggml_backend_cuda_device_moe_cache_set_host_source,
    /* .slab_compute_plain        = */ ggml_backend_cuda_device_slab_compute_plain,
    /* .slab_stage_region          = */ ggml_backend_cuda_device_slab_stage_region,
    /* .slab_set_stage_cap         = */ ggml_backend_cuda_device_slab_set_stage_cap,
    /* .slab_set_stage_unit        = */ ggml_backend_cuda_device_slab_set_stage_unit,
    /* .slab_enabled              = */ ggml_backend_cuda_device_slab_enabled,
    /* .slab_stage_slots           = */ ggml_backend_cuda_device_slab_stage_slots,
    /* .moe_host_master_buft      = */ ggml_backend_cuda_device_moe_host_master_buft,
    /* .moe_cache_band            = */ ggml_backend_cuda_device_moe_cache_band,
    /* .moe_cache_forget          = */ ggml_backend_cuda_device_moe_cache_forget,
    /* .moe_cache_set_host_pool_budget = */ ggml_backend_cuda_device_moe_cache_set_host_pool_budget,
    /* .moe_heat_open             = */ ggml_backend_cuda_device_moe_heat_open,
    /* .moe_heat_score            = */ ggml_backend_cuda_device_moe_heat_score,
    /* .moe_cache_set_host_fill_mode = */ ggml_backend_cuda_device_moe_cache_set_host_fill_mode,
    /* .gtt_store_open            = */ ggml_backend_cuda_device_gtt_store_open,
    /* .gtt_store_report          = */ ggml_backend_cuda_device_gtt_store_report,
    /* .gtt_store_lockable        = */ ggml_backend_cuda_device_gtt_store_lockable,
    /* .gtt_store_arena           = */ ggml_backend_cuda_device_gtt_store_arena,
    /* .gtt_store_free_bytes      = */ ggml_backend_cuda_device_gtt_store_free_bytes,
    /* .gtt_store_arena_min       = */ ggml_backend_cuda_device_gtt_store_arena_min,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_cuda_fattn_stage_bound") == 0) {
        return (void *) ggml_backend_cuda_fattn_stage_bound;
    }
    if (strcmp(name, "ggml_backend_cuda_fattn_stage_used") == 0) {
        return (void *) ggml_backend_cuda_fattn_stage_used;
    }
    if (strcmp(name, "ggml_backend_cuda_h2d_stage_bound") == 0) {
        return (void *) ggml_backend_cuda_h2d_stage_bound;
    }
    if (strcmp(name, "ggml_backend_cuda_h2d_stage_used") == 0) {
        return (void *) ggml_backend_cuda_h2d_stage_used;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_comm_reduce_scatter_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_reduce_scatter_tensor;
    }
    if (strcmp(name, "ggml_backend_comm_all_gather_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_all_gather_tensor;
    }
#if defined(_WIN32) && defined(GGML_USE_HIP)
    if (strcmp(name, "ggml_backend_comm_flush") == 0) {
        return (void *)ggml_backend_cuda_comm_flush;
    }
#endif // defined(_WIN32) && defined(GGML_USE_HIP)
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    // block 07 (r290): the verify-band WMMA iu8 floor (`--wmma-verify N`, opt-in, 0 = off).  Reached through
    // the registry so libllama/common need no CUDA symbol and no new cross-backend interface member.
    if (strcmp(name, "ggml_cuda_mmvq_wmma_set_min_cols") == 0) {
        return (void *) ggml_cuda_mmvq_wmma_set_min_cols;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
#if defined(GGML_USE_HIP)
                if (!ggml_cuda_device_served(info.devices[i].cc)) {
                    // this is a per-arch variant library and device i belongs to another architecture
                    GGML_LOG_INFO("%s: device %d (arch 0x%x) is not served by this backend library (arch list: %s)\n",
                                  __func__, i, info.devices[i].cc,
#ifdef GGML_CUDA_DEVICE_ARCHES
                                  GGML_CUDA_DEVICE_ARCHES
#else
                                  "<any>"
#endif
                    );
                    continue;
                }
#endif
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                // Name the device after its PHYSICAL id, never after this library's table position: the
                // per-arch filter above makes a variant library renumber the devices it serves from zero,
                // so two libraries in one process both reported "ROCm0" (issue #413: `ROCm0: ... 760M`
                // beside `ROCm0: ... R9700`).  A name is how a user picks a device (`-dev ROCm1`) and
                // `ggml_backend_dev_by_name()` returns the FIRST match, so the collision pinned every
                // `-dev ROCm0` to the first library's GPU and left the first device of every other
                // library with no name of its own to address.  `physical_device` is the HIP ordinal
                // within the visible set (what HIP_VISIBLE_DEVICES and rocm-smi number) and equals `i`
                // whenever one library serves the whole table, so a plain source build's names do not
                // move.  A virtual device (GGML_CUDA_DEVICES emulation) shares its physical GPU, so it
                // keeps a position-based name to stay distinct from its siblings.
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(virtual_devices ? i : physical_id);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    // wip/moe-expert-cache Phase 1a: parse the env, allocate/report the arena (no-op if disabled).
    moe_cache_init(device);

    // wip/kv-residency (TODO #117): the grow-only VMM region's oracle.  Nothing in the delivery consumes
    // the primitive yet (the KV buffer type that will is the next slice), so this is the only place it can
    // be exercised in-tree.  One-shot, env-gated, and it never changes a run's behaviour or allocation.
    {
        static bool vmm_st_done = false;
        if (!vmm_st_done) {
            vmm_st_done = true;
            const char * e = getenv("GGML_CUDA_VMM_REGION_SELFTEST");
            if (e != nullptr && atoi(e) != 0) {
                (void) ggml_cuda_vmm_region_available(device);
                (void) ggml_cuda_vmm_region_selftest(device);
            }
        }
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

#if defined(GGML_BACKEND_DL) && defined(GGML_USE_HIP)
// how many visible devices can THIS library serve?  0 = the loader must skip it, which is how N per-arch
// variant libraries coexist (ggml_backend_load_all_variants() in ggml-backend-reg.cpp loads every one
// whose score is positive instead of only the best one).
static int ggml_backend_cuda_score_impl() {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    int n = 0;
    for (int i = 0; i < info.device_count; i++) {
        if (ggml_cuda_device_served(info.devices[i].cc)) {
            n++;
        }
    }
    return n;
}
GGML_BACKEND_DL_SCORE_IMPL(ggml_backend_cuda_score_impl)
#endif

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)

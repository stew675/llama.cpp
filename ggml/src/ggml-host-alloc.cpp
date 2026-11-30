// Unified host allocation scope -- backend-agnostic core.  See ggml-host-alloc.h.
//
// POSIX (Linux) DEVICE/LOCKED shape: anonymous mmap + MADV_HUGEPAGE + mlock (+ HostRegister for
// DEVICE), page-aligned (or larger, e.g. 2 MiB), no pre-fault by default.  Free order is
// unregister -> munlock -> munmap.  A growable allocation reserves VA with PROT_NONE and maps/locks/
// registers on demand.
//
// Windows (and the `GGML_HOST_ALLOC_DRIVER=1` diagnostic on any platform) uses the backend's
// driver-pool hooks behind the same API; no POSIX mmap/register shape there.  On POSIX a DEVICE
// allocation whose mlock cannot fit RLIMIT_MEMLOCK also uses the driver pinned pool: a registered
// but unlocked range is NOT a pin on ROCm (rocm-systems #14771), so continuing with it silently
// turns a pinned host buffer into a reclaimable one.
//
// A no-hook build (or a backend that installs no hooks) falls back to PAGEABLE for DEVICE scopes.

#include "ggml-host-alloc.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

struct ggml_host_alloc_extent {
    size_t begin = 0;
    size_t end   = 0;
    bool   locked     = false;
    bool   registered = false;
};

struct ggml_host_alloc {
    ggml_host_alloc_desc desc{};
    std::string tag;

    bool pageable    = false;   // PAGEABLE backing (or DEVICE fallback with no hooks)
    bool driver      = false;   // backend driver pool backing
    bool growable    = false;
    bool posix_map   = false;   // own anonymous mmap (fixed or growable reservation)
    bool device_accessible = false;
    bool readonly    = false;
    bool readonly_actual = false;
    bool pinned      = false;

    void * raw   = nullptr;  // driver raw pointer (over-allocated for alignment)
    void * host  = nullptr;  // caller-visible host pointer (aligned)
    void * dev   = nullptr;  // device alias (host ptr when UVA / not device accessible)
    size_t size  = 0;        // requested size
    size_t cap   = 0;        // mapped/reserved extent

    std::vector<ggml_host_alloc_extent> extents;
};

namespace {

std::mutex g_mutex;
std::vector<ggml_host_alloc *> g_allocs;
std::vector<std::pair<void *, size_t>> g_locked_ranges;   // caller-mapped ranges pinned via lock_range
ggml_host_alloc_hooks g_hooks{};
bool g_hooks_set = false;

bool env_flag(const char * name) {
    const char * e = getenv(name);
    return e != nullptr && atoi(e) != 0;
}

bool driver_forced() {
    static const bool on = env_flag("GGML_HOST_ALLOC_DRIVER");
    return on;
}

size_t host_page_size() {
    static const size_t ps = [] () -> size_t {
#ifdef _WIN32
        return 4096;
#else
        long p = sysconf(_SC_PAGESIZE);
        return p > 0 ? (size_t) p : 4096;
#endif
    }();
    return ps;
}

size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

bool is_pow2(size_t x) {
    return x != 0 && (x & (x - 1)) == 0;
}

size_t norm_alignment(size_t align) {
    if (align == 0) {
        return 64;
    }
    size_t a = 1;
    while (a < align && a < ((size_t) 1 << 30)) {
        a <<= 1;
    }
    return a < 16 ? 16 : a;
}

ggml_host_alloc_hooks get_hooks() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_hooks;
}

void warn_mlock(ggml_host_alloc * a, size_t len, int err) {
    GGML_LOG_WARN("%s: %s: could not mlock %.2f MiB (%s); a registered range alone is not a pin on ROCm\n",
                  __func__, a->tag.c_str(), (double) len / 1048576.0, strerror(err));
}

#ifndef _WIN32
// True when this process's RLIMIT_MEMLOCK cannot cover `bytes` more locked pages.  A normal Linux
// RLIMIT_MEMLOCK is far below the multi-hundred-MiB DEVICE buffers (ROCm_Host, host-expert pool), so
// the mlock in the POSIX shape fails there.  `mmap + HostRegister` alone is NOT a pin on ROCm
// (rocm-systems #14771): the pages stay reclaimable and can be re-faulted on the GPU's prefill reads.
// Detect the finite limit up front and use the driver's real pinned pool instead.
bool posix_mlock_limit_insufficient(size_t bytes) {
    if (bytes == 0) {
        return false;
    }
    struct rlimit rl{};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0 || rl.rlim_cur == RLIM_INFINITY) {
        return false;
    }
    size_t locked = 0;
#if defined(__linux__)
    FILE * f = fopen("/proc/self/status", "r");
    if (f != nullptr) {
        char line[256];
        while (fgets(line, sizeof(line), f) != nullptr) {
            unsigned long long kb = 0;
            if (sscanf(line, "VmLck: %llu kB", &kb) == 1) {
                locked = (size_t) kb * 1024u;
                break;
            }
        }
        fclose(f);
    }
#endif
    if (locked >= (size_t) rl.rlim_cur) {
        return true;
    }
    return bytes > (size_t) rl.rlim_cur - locked;
}
#endif

bool lock_extent(ggml_host_alloc * a, ggml_host_alloc_extent & e) {
    if (a->desc.no_lock || e.locked || e.end <= e.begin) {
        return true;
    }
#ifndef _WIN32
    if (mlock((char *) a->host + e.begin, e.end - e.begin) != 0) {
        warn_mlock(a, e.end - e.begin, errno);
        return false;
    }
#endif
    e.locked = true;
    return true;
}

bool register_extent(ggml_host_alloc * a, ggml_host_alloc_extent & e, const ggml_host_alloc_hooks & h) {
    if (!a->device_accessible || e.registered || e.end <= e.begin) {
        return true;
    }
    if (h.register_mem == nullptr) {
        return false;
    }
    bool actual_ro = a->readonly;
    if (!h.register_mem((char *) a->host + e.begin, e.end - e.begin, a->readonly, a->desc.portable, &actual_ro)) {
        return false;
    }
    a->readonly_actual = actual_ro;
    e.registered = true;
    return true;
}

void resolve_alias(ggml_host_alloc * a, const ggml_host_alloc_hooks & h) {
    if (!a->device_accessible) {
        a->dev = a->host;
        return;
    }
    void * d = nullptr;
    if (h.device_ptr != nullptr) {
        d = h.device_ptr(a->host);
    }
    // UVA: the host pointer IS the device alias when the hook has no different answer.
    a->dev = d != nullptr ? d : a->host;
}

// Materialise [begin, end) (page-aligned) for a new extent and optionally pin/register it.
bool map_new_extent(ggml_host_alloc * a, size_t begin, size_t end, const ggml_host_alloc_hooks & h,
                    bool pin_now) {
    if (end <= begin) {
        return true;
    }
    ggml_host_alloc_extent e{begin, end, false, false};
    if (a->posix_map && a->growable) {
#ifndef _WIN32
        int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED;
        if (a->desc.noreserve) {
            flags |= MAP_NORESERVE;
        }
        void * p = mmap((char *) a->host + begin, end - begin, PROT_READ | PROT_WRITE, flags, -1, 0);
        if (p != (char *) a->host + begin) {
            GGML_LOG_ERROR("%s: %s: mmap of %.2f MiB at offset %.2f MiB failed: %s\n", __func__,
                    a->tag.c_str(), (double) (end - begin) / 1048576.0, (double) begin / 1048576.0, strerror(errno));
            if (p != MAP_FAILED) {
                (void) munmap(p, end - begin);
            }
            return false;
        }
#if defined(__linux__)
        (void) madvise(p, end - begin, MADV_HUGEPAGE);
#endif
#endif
    }

    if (pin_now) {
        if (a->desc.scope == GGML_HOST_ALLOC_SCOPE_LOCKED || a->device_accessible) {
            const bool locked = lock_extent(a, e);
            // Device-accessible fixed mappings cannot continue unlocked: the caller falls back to
            // the driver pinned pool.  A LOCKED (CPU-only) allocation and a growable reservation
            // keep the historical best-effort behaviour (their lock failure is visible in the WARN
            // and `locked_bytes()`); a growable reservation cannot be re-backed mid-life.
            if (!locked && a->device_accessible && !a->growable) {
                return false;
            }
        }
        if (a->device_accessible && !register_extent(a, e, h)) {
            GGML_LOG_WARN("%s: %s: HostRegister of %.2f MiB at offset %.2f MiB failed\n", __func__,
                    a->tag.c_str(), (double) (end - begin) / 1048576.0, (double) begin / 1048576.0);
            if (a->posix_map && a->growable) {
#ifndef _WIN32
                // restore the reservation hole so the rest of the range is still valid VA
                void * r = mmap((char *) a->host + begin, end - begin, PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
                if (r == MAP_FAILED) {
                    (void) munmap((char *) a->host + begin, end - begin);
                }
#endif
            }
            return false;
        }
    }

    a->extents.push_back(e);
    if (pin_now) {
        a->pinned = true;
    }
    return true;
}

bool range_covered(const ggml_host_alloc * a, size_t begin, size_t end) {
    if (begin >= end) {
        return true;
    }
    size_t cur = begin;
    while (cur < end) {
        size_t next = cur;
        for (const auto & e : a->extents) {
            if (e.begin <= cur && cur < e.end && e.end > next) {
                next = e.end;
            }
        }
        if (next == cur) {
            return false;
        }
        cur = next;
    }
    return true;
}

// Map / pin every page of [lo, hi) not already an extent.  For fixed mappings the whole extent is
// already mapped; only the pin bookkeeping is new.
bool map_range(ggml_host_alloc * a, size_t lo, size_t hi, bool pin_now, const ggml_host_alloc_hooks & h) {
    const size_t ps = host_page_size();
    lo = (lo / ps) * ps;
    hi = std::min(a->cap, align_up(hi, ps));
    if (hi <= lo) {
        return true;
    }
    std::vector<std::pair<size_t, size_t>> gaps;
    size_t cur = lo;
    while (cur < hi) {
        size_t next = cur;
        for (const auto & e : a->extents) {
            if (e.begin <= cur && cur < e.end && e.end > next) {
                next = e.end;
            }
        }
        if (next == cur) {
            size_t gap_end = hi;
            for (const auto & e : a->extents) {
                if (e.begin > cur && e.begin < gap_end) {
                    gap_end = e.begin;
                }
            }
            gaps.emplace_back(cur, gap_end);
            cur = gap_end;
        } else {
            cur = next;
        }
    }
    for (const auto & g : gaps) {
        if (!map_new_extent(a, g.first, g.second, h, pin_now)) {
            return false;
        }
    }
    return true;
}

void free_alloc(ggml_host_alloc * a, const ggml_host_alloc_hooks & h) {
    if (a == nullptr) {
        return;
    }
    if (a->posix_map) {
#ifndef _WIN32
        // free order: HostUnregister -> munlock -> munmap
        for (auto it = a->extents.rbegin(); it != a->extents.rend(); ++it) {
            if (it->registered && h.unregister_mem != nullptr) {
                h.unregister_mem((char *) a->host + it->begin, it->end - it->begin);
            }
            if (it->locked) {
                (void) munlock((char *) a->host + it->begin, it->end - it->begin);
            }
        }
        if (a->host != nullptr) {
            (void) munmap(a->host, a->cap);
        }
#endif
    } else if (a->driver) {
        if (h.driver_free != nullptr && a->raw != nullptr) {
            h.driver_free(a->raw);
        }
    } else if (a->pageable) {
#ifdef _WIN32
        if (a->host != nullptr) {
            _aligned_free(a->host);
        }
#else
        free(a->host);
#endif
    }
}

bool alloc_pageable(ggml_host_alloc * a, size_t align) {
    a->pageable = true;
    a->size = a->desc.size;
    a->cap  = align_up(a->desc.size, align);
#ifdef _WIN32
    a->host = _aligned_malloc(a->cap, align);
#else
    void * p = nullptr;
    if (posix_memalign(&p, align, a->cap) != 0) {
        p = nullptr;
    }
    a->host = p;
#endif
    if (a->host == nullptr) {
        return false;
    }
    a->raw = nullptr;
    a->dev = a->host;
    a->pinned = true;
    a->extents.push_back(ggml_host_alloc_extent{0, a->cap, false, false});
    return true;
}

} // namespace

extern "C" {

void ggml_host_alloc_set_hooks(const struct ggml_host_alloc_hooks * hooks) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (hooks != nullptr) {
        g_hooks = *hooks;
        g_hooks_set = true;
    } else {
        g_hooks = ggml_host_alloc_hooks{};
        g_hooks_set = false;
    }
}

ggml_host_alloc_t ggml_host_alloc_new(const struct ggml_host_alloc_desc * desc) {
    if (desc == nullptr || desc->size == 0) {
        return nullptr;
    }
    const ggml_host_alloc_hooks h = get_hooks();

    const size_t ps = host_page_size();
    const ggml_host_alloc_scope scope = desc->scope;
    const bool wants_dev  = (scope == GGML_HOST_ALLOC_SCOPE_DEVICE || scope == GGML_HOST_ALLOC_SCOPE_DEVICE_RO);
    const bool wants_lock = (scope == GGML_HOST_ALLOC_SCOPE_LOCKED || wants_dev);
    if (!wants_lock && scope != GGML_HOST_ALLOC_SCOPE_PAGEABLE) {
        return nullptr;
    }

#ifndef _WIN32
    const bool force_driver = driver_forced() || desc->driver_pool;
#else
    const bool force_driver = true;
#endif
    const bool can_driver = h.driver_alloc != nullptr;

    // Preflight the finite RLIMIT_MEMLOCK for a non-growable DEVICE allocation.  Choosing the
    // driver pool up front avoids an mlock failure that would leave a registered-but-unpinned
    // range behind (the r715 regression on a normal Linux RLIMIT_MEMLOCK).
    bool preflight_driver = false;
#ifndef _WIN32
    if (!force_driver && wants_dev && !desc->growable && !desc->no_lock && can_driver &&
            h.register_mem != nullptr) {
        size_t align_slack = norm_alignment(desc->alignment);
        if (align_slack < ps) {
            align_slack = ps;
        }
        const size_t size_with_slack = desc->size > SIZE_MAX - 2 * align_slack ? desc->size : desc->size + 2 * align_slack;
        preflight_driver = posix_mlock_limit_insufficient(size_with_slack);
    }
#endif

    enum { BK_PAGEABLE, BK_DRIVER, BK_POSIX } bk = BK_PAGEABLE;
    if (scope == GGML_HOST_ALLOC_SCOPE_PAGEABLE) {
        bk = BK_PAGEABLE;
    } else if (force_driver) {
        // Windows always; `GGML_HOST_ALLOC_DRIVER=1` forces the driver-pool arm as a diagnostic
        bk = can_driver ? BK_DRIVER : BK_PAGEABLE;
    } else if (scope == GGML_HOST_ALLOC_SCOPE_LOCKED) {
        bk = BK_POSIX;
    } else if (preflight_driver) {
        bk = BK_DRIVER;
        GGML_LOG_INFO("%s: %s: mlock of %.2f MiB exceeds RLIMIT_MEMLOCK; using the driver pinned pool\n",
                __func__, desc->tag != nullptr ? desc->tag : "host-alloc",
                (double) desc->size / 1048576.0);
    } else {
        // DEVICE / DEVICE_RO: no hooks => no device accessibility, fall back to PAGEABLE
        bk = (can_driver && h.register_mem != nullptr) ? BK_POSIX : BK_PAGEABLE;
    }

    auto * a = new ggml_host_alloc();
    a->desc = *desc;
    a->tag = desc->tag != nullptr ? desc->tag : "host-alloc";
    a->growable = desc->growable;
    a->readonly = desc->readonly || scope == GGML_HOST_ALLOC_SCOPE_DEVICE_RO;
    a->readonly_actual = a->readonly;
    a->device_accessible = wants_dev && bk != BK_PAGEABLE;

    size_t align = norm_alignment(desc->alignment);
    if (wants_lock && align < ps) {
        align = ps;
    }
    if (!is_pow2(align) || desc->size > SIZE_MAX - align) {
        delete a;
        return nullptr;
    }

    if (bk == BK_PAGEABLE) {
        if (!alloc_pageable(a, align)) {
            delete a;
            return nullptr;
        }
    } else if (bk == BK_DRIVER) {
        a->driver = true;
        // Guarantee the requested alignment by over-allocating and trimming the pointer.
        const size_t extra = align > 64 ? align : 0;
        if (desc->size > SIZE_MAX - extra) {
            delete a;
            return nullptr;
        }
        void * raw = h.driver_alloc(desc->size + extra, desc->portable, desc->mapped);
        if (raw == nullptr) {
            delete a;
            return nullptr;
        }
        a->raw  = raw;
        a->host = (void *) align_up((uintptr_t) raw, align);
        a->size = desc->size;
        a->cap  = desc->size;
        resolve_alias(a, h);
        if (desc->one_address && a->dev != a->host) {
            h.driver_free(raw);
            delete a;
            return nullptr;
        }
        a->extents.push_back(ggml_host_alloc_extent{0, a->cap, !desc->no_lock, a->device_accessible});
        a->pinned = true;
    } else { // BK_POSIX
#ifndef _WIN32
        size_t cap = align_up(align_up(desc->size, ps), align);
        const size_t extra = align > ps ? align : 0;
        if (cap > SIZE_MAX - extra) {
            delete a;
            return nullptr;
        }
        const size_t map_len = cap + extra;
        int prot  = PROT_READ | PROT_WRITE;
        int flags = MAP_PRIVATE | MAP_ANONYMOUS;
        if (desc->noreserve) {
            flags |= MAP_NORESERVE;
        }
        if (desc->growable) {
            prot = PROT_NONE;
            flags |= MAP_NORESERVE;
        }
        void * raw = mmap(nullptr, map_len, prot, flags, -1, 0);
        if (raw == MAP_FAILED) {
            GGML_LOG_DEBUG("%s: %s: mmap of %.2f MiB failed: %s\n", __func__,
                    a->tag.c_str(), (double) map_len / 1048576.0, strerror(errno));
            delete a;
            return nullptr;
        }
        const uintptr_t aligned = align_up((uintptr_t) raw, align);
        const size_t head = (size_t) (aligned - (uintptr_t) raw);
        const size_t tail = map_len - head - cap;
        if (head != 0) {
            (void) munmap(raw, head);
        }
        if (tail != 0) {
            (void) munmap((void *) (aligned + cap), tail);
        }
        a->posix_map = true;
        a->host = (void *) aligned;
        a->size = desc->size;
        a->cap  = cap;
        a->dev  = a->host;
#if defined(__linux__)
        if (!desc->growable) {
            (void) madvise(a->host, cap, MADV_HUGEPAGE);
        }
#endif
        if (desc->growable) {
            resolve_alias(a, h);
            if (desc->one_address && a->dev != a->host) {
                free_alloc(a, h);
                delete a;
                return nullptr;
            }
            a->pinned = false;
        } else {
            const bool pin_now = !desc->defer_pin;
            if (!map_new_extent(a, 0, cap, h, pin_now)) {
                free_alloc(a, h);
                delete a;
#ifndef _WIN32
                // An mlock/registration failure on a fixed DEVICE mapping must not degrade to an
                // unlocked userptr range: retry with the driver's pinned pool.
                if (wants_dev && can_driver && !driver_forced() && !desc->driver_pool) {
                    ggml_host_alloc_desc retry = *desc;
                    retry.driver_pool = true;
                    return ggml_host_alloc_new(&retry);
                }
#endif
                return nullptr;
            }
            if (a->device_accessible) {
                resolve_alias(a, h);
                if (desc->one_address && a->dev != a->host) {
                    free_alloc(a, h);
                    delete a;
                    return nullptr;
                }
            } else {
                a->dev = a->host;
            }
            a->pinned = pin_now;
        }
#else
        delete a;
        return nullptr;
#endif
    }

    if (a->host == nullptr) {
        delete a;
        return nullptr;
    }

    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_allocs.push_back(a);
    }
    return a;
}

void * ggml_host_alloc_host_ptr(ggml_host_alloc_t a) {
    return a != nullptr ? a->host : nullptr;
}

void * ggml_host_alloc_dev_ptr(ggml_host_alloc_t a) {
    return a != nullptr ? (a->dev != nullptr ? a->dev : a->host) : nullptr;
}

size_t ggml_host_alloc_size(ggml_host_alloc_t a) {
    return a != nullptr ? a->size : 0;
}

ggml_host_alloc_t ggml_host_alloc_find(const void * ptr) {
    if (ptr == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    for (ggml_host_alloc * a : g_allocs) {
        const uintptr_t p = (uintptr_t) ptr;
        const uintptr_t b = (uintptr_t) a->host;
        if (p >= b && p < b + a->cap) {
            return a;
        }
    }
    return nullptr;
}

bool ggml_host_alloc_pin(ggml_host_alloc_t a) {
    if (a == nullptr) {
        return false;
    }
    if (a->pageable || a->driver) {
        a->pinned = true;
        return true;
    }
    if (!a->posix_map) {
        return false;
    }
    const ggml_host_alloc_hooks h = get_hooks();
    for (auto & e : a->extents) {
        if (a->desc.scope == GGML_HOST_ALLOC_SCOPE_LOCKED || a->device_accessible) {
            if (!lock_extent(a, e) && a->device_accessible) {
                return false;
            }
        }
        if (a->device_accessible && !register_extent(a, e, h)) {
            return false;
        }
    }
    if (a->device_accessible) {
        resolve_alias(a, h);
        if (a->desc.one_address && a->dev != a->host) {
            return false;
        }
    }
    a->pinned = true;
    return true;
}

bool ggml_host_alloc_grow(ggml_host_alloc_t a, size_t to_size) {
    if (a == nullptr) {
        return false;
    }
    if (!a->growable) {
        return to_size <= a->cap;
    }
    if (to_size > a->cap) {
        return false;
    }
    if (a->pageable || a->driver) {
        a->size = std::max(a->size, to_size);
        return true;
    }
    if (!a->posix_map) {
        return false;
    }
    const ggml_host_alloc_hooks h = get_hooks();
    const bool pin_now = !a->desc.defer_pin || a->pinned;
    if (!map_range(a, 0, to_size, pin_now, h)) {
        return false;
    }
    a->size = std::max(a->size, to_size);
    if (pin_now && a->device_accessible) {
        resolve_alias(a, h);
        if (a->desc.one_address && a->dev != a->host) {
            return false;
        }
    }
    return true;
}

bool ggml_host_alloc_pin_range(ggml_host_alloc_t a, size_t off, size_t len) {
    if (a == nullptr) {
        return false;
    }
    if (len == 0) {
        return true;
    }
    if (off > a->cap || len > a->cap - off) {
        return false;
    }
    if (a->pageable || a->driver) {
        return true;
    }
    if (!a->posix_map) {
        return false;
    }
    if (!a->growable) {
        return ggml_host_alloc_pin(a);
    }
    const ggml_host_alloc_hooks h = get_hooks();
    const bool pin_now = !a->desc.defer_pin || a->pinned;
    if (!map_range(a, off, off + len, pin_now, h)) {
        return false;
    }
    if (pin_now && a->device_accessible) {
        resolve_alias(a, h);
        if (a->desc.one_address && a->dev != a->host) {
            return false;
        }
    }
    if (off + len > a->size) {
        a->size = off + len;
    }
    return true;
}

void ggml_host_alloc_free(ggml_host_alloc_t a) {
    if (a == nullptr) {
        return;
    }
    const ggml_host_alloc_hooks h = get_hooks();
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = std::find(g_allocs.begin(), g_allocs.end(), a);
        if (it != g_allocs.end()) {
            g_allocs.erase(it);
        }
    }
    free_alloc(a, h);
    delete a;
}

bool ggml_host_alloc_is_device_accessible(const void * ptr, size_t len) {
    if (ptr == nullptr || len == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    const uintptr_t p = (uintptr_t) ptr;
    for (ggml_host_alloc * a : g_allocs) {
        const uintptr_t b = (uintptr_t) a->host;
        if (p < b || p + len < p || p + len > b + a->cap) {
            continue;
        }
        if (!a->device_accessible) {
            continue;
        }
        if (!a->growable) {
            return true;
        }
        if (range_covered(a, (size_t) (p - b), (size_t) (p - b) + len)) {
            return true;
        }
    }
    return false;
}

bool ggml_host_alloc_readonly(ggml_host_alloc_t a) {
    return a != nullptr && a->readonly_actual;
}

size_t ggml_host_alloc_locked_bytes(ggml_host_alloc_t a) {
    if (a == nullptr) {
        return 0;
    }
    size_t n = 0;
    for (const auto & e : a->extents) {
        if (e.locked) {
            n += e.end - e.begin;
        }
    }
    return n;
}

bool ggml_host_alloc_lock_range(void * ptr, size_t len) {
    if (ptr == nullptr || len == 0) {
        return false;
    }
    const size_t ps = host_page_size();
    const uintptr_t b = (uintptr_t) ptr & ~(uintptr_t) (ps - 1);
    const uintptr_t e = align_up((uintptr_t) ptr + len, ps);
#ifdef _WIN32
    if (VirtualLock((void *) b, (SIZE_T) (e - b)) == 0) {
        GGML_LOG_DEBUG("%s: VirtualLock of %.2f MiB at %p failed\n", __func__, (double) (e - b) / 1048576.0, (void *) b);
        return false;
    }
#else
    if (mlock((void *) b, e - b) != 0) {
        GGML_LOG_DEBUG("%s: mlock of %.2f MiB at %p failed: %s\n", __func__,
                (double) (e - b) / 1048576.0, (void *) b, strerror(errno));
        return false;
    }
#endif
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_locked_ranges.emplace_back(ptr, len);
    }
    return true;
}

void ggml_host_alloc_unlock_range(void * ptr, size_t len) {
    if (ptr == nullptr || len == 0) {
        return;
    }
    const size_t ps = host_page_size();
    const uintptr_t b = (uintptr_t) ptr & ~(uintptr_t) (ps - 1);
    const uintptr_t e = align_up((uintptr_t) ptr + len, ps);
#ifdef _WIN32
    (void) VirtualUnlock((void *) b, (SIZE_T) (e - b));
#else
    if (munlock((void *) b, e - b) != 0) {
        GGML_LOG_DEBUG("%s: munlock of %.2f MiB at %p failed: %s\n", __func__,
                (double) (e - b) / 1048576.0, (void *) b, strerror(errno));
    }
#endif
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        for (auto it = g_locked_ranges.begin(); it != g_locked_ranges.end(); ++it) {
            if (it->first == ptr && (len == 0 || it->second == len)) {
                g_locked_ranges.erase(it);
                break;
            }
        }
    }
}

void ggml_host_alloc_unlock_range_ptr(void * ptr) {
    if (ptr == nullptr) {
        return;
    }
    size_t len = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        for (const auto & r : g_locked_ranges) {
            if (r.first == ptr) {
                len = r.second;
                break;
            }
        }
    }
    if (len == 0) {
        return;
    }
    ggml_host_alloc_unlock_range(ptr, len);
}

} // extern "C"

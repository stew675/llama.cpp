#pragma once

// Unified host-side allocation scope for memory that a device copies to/from (H2D/D2H) or maps.
//
// One narrow API replaces the four shapes the tree grew independently: the driver's pinned pool
// (`hipHostMalloc` / `cudaMallocHost`), a pageable aligned malloc, an anonymous `mmap` + THP
// (+ `mlock` + `HostRegister`) range, and a growable reservation with per-unit mapping.  Backends
// install the device hooks (driver alloc/free, HostRegister/unregister, device alias); the core is
// backend-agnostic and compiles for every backend and OS.
//
// Scopes:
//   PAGEABLE  - malloc/aligned, not device-accessible (reference/fallback)
//   LOCKED    - owned + page-aligned + THP + mlock, NO registration (CPU-only hot buffers)
//   DEVICE    - LOCKED + HostRegister(Portable|Mapped) + UVA device alias
//   DEVICE_RO - DEVICE with a ReadOnly registration where the backend supports it
//
// Windows uses the driver-pool fallback behind the same API (no POSIX mmap/register shape).  On
// POSIX a non-growable DEVICE/DEVICE_RO allocation whose mlock cannot fit RLIMIT_MEMLOCK also uses
// the driver pinned pool: `mmap + HostRegister` without the lock is not a pin on ROCm
// (rocm-systems #14771), so a locked range is never silently left reclaimable.
// The VMM host spill (`cuMemCreate(HOST)`) is deliberately NOT part of this API: it is not CPU
// addressable and is measured ~2x slower under compute.

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ggml_host_alloc * ggml_host_alloc_t;

typedef enum {
    GGML_HOST_ALLOC_SCOPE_PAGEABLE  = 0,
    GGML_HOST_ALLOC_SCOPE_LOCKED    = 1,
    GGML_HOST_ALLOC_SCOPE_DEVICE    = 2,
    GGML_HOST_ALLOC_SCOPE_DEVICE_RO = 3,
} ggml_host_alloc_scope;

struct ggml_host_alloc_desc {
    ggml_host_alloc_scope scope;
    size_t size;           // requested bytes (rounded by the allocator; alignment honoured)
    size_t alignment;      // page / 2 MiB / POOL_PLACE_ALIGN as required (0 = default)
    bool   growable;       // reserve VA, map/lock/register units on demand
    bool   defer_pin;      // allocate VA + pages now; mlock+register after the caller's fill
    bool   readonly;       // RO registration if supported, else writable fallback
    bool   noreserve;      // MAP_NORESERVE on the mapping/reservation
    bool   portable;       // driver flag: Portable
    bool   mapped;         // driver flag: Mapped
    bool   driver_pool;    // per-site A/B arm: force the driver-pool backing
    bool   no_lock;        // per-site A/B arm: skip mlock
    bool   one_address;    // refuse when the device alias differs from the host pointer
    const char * tag;      // census / log name (not owned; may be NULL)
};

// Backend hooks.  All members may be NULL (a backend with no host memory support falls back to
// PAGEABLE for DEVICE scopes).  Hooks are process-wide and installed once at backend init.
typedef struct ggml_host_alloc_hooks {
    void * (*driver_alloc)  (size_t size, bool portable, bool mapped);
    void   (*driver_free)   (void * ptr);
    bool   (*register_mem)  (void * ptr, size_t size, bool readonly, bool portable, bool * out_readonly);
    void   (*unregister_mem)(void * ptr, size_t size);
    void * (*device_ptr)    (const void * ptr);   // NULL = no alias info (UVA: host pointer)
} ggml_host_alloc_hooks;

GGML_API void ggml_host_alloc_set_hooks(const struct ggml_host_alloc_hooks * hooks);

GGML_API ggml_host_alloc_t ggml_host_alloc_new(const struct ggml_host_alloc_desc * desc);
GGML_API void *            ggml_host_alloc_host_ptr(ggml_host_alloc_t a);
GGML_API void *            ggml_host_alloc_dev_ptr (ggml_host_alloc_t a);
GGML_API size_t            ggml_host_alloc_size    (ggml_host_alloc_t a);
GGML_API ggml_host_alloc_t ggml_host_alloc_find    (const void * ptr);
GGML_API bool              ggml_host_alloc_pin     (ggml_host_alloc_t a);
GGML_API bool              ggml_host_alloc_grow    (ggml_host_alloc_t a, size_t to_size);
GGML_API bool              ggml_host_alloc_pin_range(ggml_host_alloc_t a, size_t off, size_t len);
GGML_API void              ggml_host_alloc_free    (ggml_host_alloc_t a);
GGML_API bool              ggml_host_alloc_is_device_accessible(const void * ptr, size_t len);
GGML_API bool              ggml_host_alloc_readonly(ggml_host_alloc_t a);
GGML_API size_t            ggml_host_alloc_locked_bytes(ggml_host_alloc_t a);
// Real pin/unpin of an arbitrary mapped host range (e.g. a file-backed model mapping): mlock on POSIX,
// VirtualLock on Windows.  Used for the mapped-weights pin path instead of a file-backed HostRegister,
// which rocm-systems #14771 measured is NOT a pin (the range is re-read after MADV_PAGEOUT).
GGML_API bool              ggml_host_alloc_lock_range(void * ptr, size_t len);
GGML_API void              ggml_host_alloc_unlock_range(void * ptr, size_t len);
GGML_API void              ggml_host_alloc_unlock_range_ptr(void * ptr);

#ifdef __cplusplus
}
#endif

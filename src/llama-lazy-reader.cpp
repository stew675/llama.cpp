#include "llama-lazy-reader.h"

#include "llama-impl.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <system_error>
#include <unordered_map>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
    #define NOMINMAX
    #endif
    #include <windows.h>
    #include <malloc.h>
    #include <io.h>
#else
    #include <fcntl.h>
    #include <sys/stat.h>
    #include <unistd.h>
    #if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
    #include <sys/mman.h>
    #endif
#endif

namespace {

constexpr uint64_t kNoRow = UINT64_MAX;
constexpr uint32_t kHashTombstone = UINT32_MAX;
constexpr size_t   kPageSize = 4096;

size_t align_up(size_t v, size_t a) {
    return a <= 1 ? v : (v + a - 1) / a * a;
}

size_t round_up_page(size_t v) {
    if (v > SIZE_MAX - (kPageSize - 1)) {
        return SIZE_MAX;
    }
    return (v + kPageSize - 1) & ~(kPageSize - 1);
}

size_t next_pow2(size_t v) {
    size_t p = 1;
    while (p < v) {
        if (p > SIZE_MAX / 2) {
            return SIZE_MAX;
        }
        p <<= 1;
    }
    return p;
}

uint64_t hash_u64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

void * alloc_aligned(size_t size, size_t align) {
#if defined(_WIN32)
    return _aligned_malloc(size, align ? align : 1);
#else
    if (align < sizeof(void *)) {
        align = sizeof(void *);
    }
    void * p = nullptr;
    if (posix_memalign(&p, align, size) != 0) {
        return nullptr;
    }
    return p;
#endif
}

void free_aligned(void * p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) {
        return {};
    }
    const int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (need <= 0) {
        return {};
    }
    std::wstring out((size_t) need, L'\0');
    const int wrote = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), &out[0], need);
    if (wrote != need) {
        return {};
    }
    return out;
}

HANDLE win_open(const std::string & path, bool direct, size_t * sector_out) {
    const std::wstring wpath = utf8_to_wide(path);
    if (wpath.empty()) {
        return INVALID_HANDLE_VALUE;
    }
    DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    if (direct) {
        flags |= FILE_FLAG_NO_BUFFERING;
    }
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return h;
    }
    if (sector_out != nullptr) {
        *sector_out = 4096;
        FILE_STORAGE_INFO si{};
        if (GetFileInformationByHandleEx(h, FileStorageInfo, &si, sizeof(si))) {
            size_t a = std::max<size_t>({(size_t) si.LogicalBytesPerSector,
                                         (size_t) si.PhysicalBytesPerSectorForAtomicity,
                                         (size_t) si.PhysicalBytesPerSectorForPerformance,
                                         (size_t) si.FileSystemEffectivePhysicalBytesPerSectorForAtomicity});
            if (a >= 512 && (a & (a - 1)) == 0) {
                *sector_out = a;
            }
        }
    }
    return h;
}

// Returns false only on a real I/O error; a short read at EOF sets n_read < len and returns true.
// Every call carries its own manual-reset event: handles are opened FILE_FLAG_OVERLAPPED and may be
// shared by more gather threads than there are worker handles, so an OVERLAPPED with hEvent == NULL
// would let concurrent ReadFile/GetOverlappedResult calls wake on another thread's completion.
bool win_read_at(HANDLE h, uint64_t off, void * dst, size_t len, size_t & n_read) {
    n_read = 0;
    if (len == 0) {
        return true;
    }
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    size_t done = 0;
    bool ok = true;
    while (done < len) {
        const size_t chunk = std::min<size_t>(len - done, 1ull << 30);
        OVERLAPPED cur{};
        cur.Offset     = (DWORD) ((off + done) & 0xffffffffull);
        cur.OffsetHigh = (DWORD) ((off + done) >> 32);
        cur.hEvent     = ev;
        if (ev != nullptr) {
            ResetEvent(ev);
        }
        DWORD got = 0;
        BOOL rd = ReadFile(h, (char *) dst + done, (DWORD) chunk, nullptr, &cur);
        if (!rd) {
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(h, &cur, &got, TRUE)) {
                    const DWORD err2 = GetLastError();
                    if (err2 != ERROR_HANDLE_EOF) {
                        ok = false;
                    }
                    break;
                }
            } else if (err == ERROR_HANDLE_EOF) {
                break;
            } else {
                ok = false;
                break;
            }
        } else {
            got = cur.InternalHigh;
        }
        done += got;
        if (got < chunk) {
            break; // short read at EOF (sector-rounded read may cross the file end)
        }
    }
    if (ev != nullptr) {
        CloseHandle(ev);
    }
    n_read = done;
    return ok;
}
#endif

size_t lazy_host_available_bytes() {
#if defined(__linux__)
    FILE * f = fopen("/proc/meminfo", "r");
    if (f == nullptr) {
        return 0;
    }
    char key[64];
    unsigned long long kb = 0;
    size_t avail = 0;
    while (fscanf(f, "%63s %llu kB", key, &kb) == 2) {
        if (strcmp(key, "MemAvailable:") == 0) {
            avail = (size_t) kb * 1024;
            break;
        }
    }
    fclose(f);
    return avail;
#elif defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return (size_t) st.ullAvailPhys;
    }
    return 0;
#else
    return 0;
#endif
}

int gather_thread_count(int max_threads, int fallback_threads, size_t n_rows) {
    static const int n_thr_cfg = [] {
        const char * e = getenv("LLAMA_PLE_THREADS");
        return e != nullptr ? std::max(1, atoi(e)) : 8;
    }();
    static const int n_thr_hw = (int) std::min<size_t>((size_t) n_thr_cfg,
            std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    const int limit = max_threads > 0 ? max_threads : std::max(1, fallback_threads);
    int n_thr = std::min(n_thr_hw, limit);
    n_thr = (int) std::min<size_t>((size_t) std::max(1, n_thr),
                                   std::max<size_t>(1, n_rows / 4096));
    return std::max(1, n_thr);
}

} // namespace

// ---------------------------------------------------------------------------
// budget planning
// ---------------------------------------------------------------------------

int llama_lazy_reader::resolve_n_threads(int cfg_threads) {
    int n = cfg_threads > 0 ? cfg_threads : 1;
    if (const char * env = getenv("LLAMA_LAZY_IO_THREADS")) {
        n = atoi(env);
    }
    return std::max(1, std::min(n, 64));
}

llama_lazy_reader::budget_plan llama_lazy_reader::plan_budget(const config & cfg, bool skip_headroom) {
    budget_plan p;
    if (cfg.budget == 0) {
        p.accepted = true;
        return p;
    }
    if (cfg.row_bytes == 0 || cfg.n_rows == 0 || cfg.row_nelems <= 0) {
        return p;
    }
    const int n_threads = resolve_n_threads(cfg.n_threads);
    // Reserve a page-rounded scratch figure per I/O worker for EVERY transport so
    // the fit pass and the load agree without knowing the file's sector size.
    const size_t scratch = align_up(cfg.row_bytes, kPageSize);
    if (scratch == 0 || scratch > SIZE_MAX - (kPageSize - 1) || (size_t) n_threads > SIZE_MAX / scratch) {
        p.too_small_declined = true;
        return p;
    }
    const size_t worker_bytes = (size_t) n_threads * scratch;
    const size_t avail = lazy_host_available_bytes();
    if (!skip_headroom && avail > 0) {
        const size_t limit = avail - avail / 10;
        if (cfg.budget > limit) {
            p.headroom_declined = true;
            return p;
        }
    }
    const size_t row_stride = align_up(cfg.row_bytes, 8);
    if (row_stride < cfg.row_bytes) {
        p.too_small_declined = true;
        return p;
    }
    const auto total_for = [&](size_t slots, size_t * cap_out) -> size_t {
        if (slots == 0 || slots > SIZE_MAX / 2) {
            return SIZE_MAX;
        }
        const size_t cap = next_pow2(std::max<size_t>(16, slots * 2));
        if (cap == SIZE_MAX) {
            return SIZE_MAX;
        }
        size_t bytes = 0;
        const auto add = [&](size_t v) -> bool {
            if (bytes > SIZE_MAX - v) {
                return false;
            }
            bytes += v;
            return true;
        };
        if (slots > SIZE_MAX / row_stride) {
            return SIZE_MAX;
        }
        if (!add(slots * row_stride) ||
            !add(slots * sizeof(uint64_t)) ||
            !add(slots * sizeof(uint8_t) * 3) ||
            !add(slots * sizeof(uint32_t)) ||
            !add(cap * sizeof(uint64_t)) ||
            !add(cap * sizeof(uint32_t)) ||
            !add(worker_bytes)) {
            return SIZE_MAX;
        }
        if (cap_out != nullptr) {
            *cap_out = cap;
        }
        return round_up_page(bytes);
    };
    size_t first_cap = 0;
    const size_t min_total = total_for(1, &first_cap);
    if (min_total == SIZE_MAX || min_total > cfg.budget) {
        p.too_small_declined = true;
        return p;
    }
    const size_t hi = (size_t) std::min<uint64_t>(cfg.n_rows, cfg.budget / std::max<size_t>(row_stride, 1));
    size_t lo = 1;
    size_t hi_eff = std::max<size_t>(1, hi);
    while (lo < hi_eff) {
        const size_t mid = lo + (hi_eff - lo + 1) / 2;
        if (total_for(mid, nullptr) <= cfg.budget) {
            lo = mid;
        } else {
            hi_eff = mid - 1;
        }
    }
    size_t cap = 0;
    const size_t total = total_for(lo, &cap);
    if (total == SIZE_MAX || total > cfg.budget) {
        p.too_small_declined = true;
        return p;
    }
    p.accepted = true;
    p.budget_bytes = total;
    p.n_slots = lo;
    p.hash_cap = cap;
    return p;
}

// ---------------------------------------------------------------------------
// lifecycle
// ---------------------------------------------------------------------------

llama_lazy_reader::llama_lazy_reader(const config & cfg) :
    cfg(cfg),
    data_offs(cfg.data_offs),
    row_bytes(cfg.row_bytes),
    n_rows(cfg.n_rows),
    to_float(ggml_get_type_traits(cfg.type) ? ggml_get_type_traits(cfg.type)->to_float : nullptr),
    row_nelems(cfg.row_nelems),
    row_stride(align_up(cfg.row_bytes, 8)),
    direct(cfg.tr == transport::direct) {
    if (row_bytes == 0 || n_rows == 0 || row_nelems <= 0) {
        LLAMA_LOG_ERROR("%s: invalid config (row_bytes=%zu, n_rows=%llu, row_nelems=%lld)\n",
                __func__, row_bytes, (unsigned long long) n_rows, (long long) row_nelems);
        init_st = init_status::invalid_config;
        return;
    }
    const int64_t blck = (int64_t) ggml_blck_size(cfg.type);
    if (blck <= 0 || row_nelems % blck != 0) {
        LLAMA_LOG_ERROR("%s: row_nelems %lld not a multiple of block size %lld\n",
                __func__, (long long) row_nelems, (long long) blck);
        init_st = init_status::invalid_config;
        return;
    }

    n_threads = resolve_n_threads(cfg.n_threads);

    const budget_plan plan = plan_budget(cfg, cfg.cap_prechecked);
    if (cfg.budget > 0) {
        if (plan.headroom_declined) {
            const size_t avail = lazy_host_available_bytes();
            LLAMA_LOG_WARN("%s: --lazy-size %zu MiB cannot be reserved from %.1f MiB available memory; "
                    "declining the cap\n", __func__, cfg.budget / (1024 * 1024),
                    (double) avail / (1024.0 * 1024.0));
            init_st = init_status::cap_headroom;
            return;
        }
        if (plan.too_small_declined || !plan.accepted) {
            LLAMA_LOG_WARN("%s: lazy-size budget %zu bytes cannot hold one %zu-byte row plus index/scratch; declining cap\n",
                    __func__, cfg.budget, row_bytes);
            init_st = init_status::cap_too_small;
            return;
        }
        n_slots     = plan.n_slots;
        hash_cap    = plan.hash_cap;
        budget_bytes = plan.budget_bytes;
    }

    // --- open transport handles -------------------------------------------------
    if (!cfg.path.empty()) {
#if defined(_WIN32)
        size_t sec = 4096;
        HANDLE h0 = INVALID_HANDLE_VALUE;
        if (direct) {
            h0 = win_open(cfg.path, true, &sec);
            if (h0 == INVALID_HANDLE_VALUE) {
                if (cfg.require_direct) {
                    LLAMA_LOG_WARN("%s: unbuffered open refused for '%s'\n", __func__, cfg.path.c_str());
                    init_st = init_status::open_failed;
                    return;
                }
                LLAMA_LOG_WARN("%s: unbuffered open failed for '%s'; falling back to buffered I/O\n", __func__, cfg.path.c_str());
                direct = false;
                align_bytes = 1;
                h0 = win_open(cfg.path, false, &sec);
            } else {
                align_bytes = sec;
            }
        } else {
            h0 = win_open(cfg.path, false, &sec);
            align_bytes = 1;
        }
        if (h0 == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_WARN("%s: failed to open '%s'\n", __func__, cfg.path.c_str());
            init_st = init_status::open_failed;
            return;
        }
        win_owns_handles = true;
        win_handles.resize((size_t) n_threads, nullptr);
        win_fallback_handles.resize((size_t) n_threads, nullptr);
        win_handles[0] = (void *) h0;
        for (int i = 1; i < n_threads; ++i) {
            HANDLE h = win_open(cfg.path, direct && align_bytes > 1, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: failed to open worker handle for '%s'\n", __func__, cfg.path.c_str());
                win_close_handles();
                init_st = init_status::open_failed;
                return;
            }
            win_handles[(size_t) i] = (void *) h;
        }
#else
        fd_buf = open(cfg.path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_buf == -1 && !direct) {
            LLAMA_LOG_WARN("%s: failed to open '%s': %s\n", __func__, cfg.path.c_str(), strerror(errno));
            init_st = init_status::open_failed;
            return;
        }
        if (direct) {
            fd_dio = open(cfg.path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (fd_dio == -1) {
                if (cfg.require_direct) {
                    LLAMA_LOG_WARN("%s: unbuffered open refused for '%s': %s\n", __func__, cfg.path.c_str(), strerror(errno));
                    close_fds();
                    init_st = init_status::open_failed;
                    return;
                }
                LLAMA_LOG_WARN("%s: unbuffered open failed for '%s': %s; falling back to buffered I/O\n",
                        __func__, cfg.path.c_str(), strerror(errno));
                direct = false;
            } else {
                struct stat st{};
                if (fstat(fd_dio, &st) == 0 && st.st_blksize > 0) {
                    size_t a = (size_t) st.st_blksize;
                    if (a >= 512 && (a & (a - 1)) == 0) {
                        align_bytes = a;
                    } else {
                        align_bytes = 4096;
                    }
                } else {
                    align_bytes = 4096;
                }
            }
        }
        if (!direct && fd_buf == -1 && fd_dio == -1) {
            LLAMA_LOG_WARN("%s: failed to open '%s': %s\n", __func__, cfg.path.c_str(), strerror(errno));
            close_fds();
            init_st = init_status::open_failed;
            return;
        }
#endif
    } else if (cfg.fd >= 0) {
        if (direct) {
            if (cfg.require_direct) {
                LLAMA_LOG_WARN("%s: unbuffered transport requires a path, not a bare fd\n", __func__);
                init_st = init_status::open_failed;
                return;
            }
            direct = false;
        }
#if defined(_WIN32)
        win_owns_handles = false;
        win_handles.resize((size_t) n_threads, nullptr);
        win_fallback_handles.resize((size_t) n_threads, nullptr);
        HANDLE h = (HANDLE) _get_osfhandle(cfg.fd);
        if (h == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_WARN("%s: invalid Windows file descriptor\n", __func__);
            init_st = init_status::open_failed;
            return;
        }
        fd_buf = cfg.fd; // owned fd, closed by close_fds() on shutdown (POSIX parity)
        for (int i = 0; i < n_threads; ++i) {
            win_handles[(size_t) i] = (void *) h;
        }
#else
        fd_buf = cfg.fd;
        align_bytes = 1;
#endif
    } else {
        LLAMA_LOG_WARN("%s: no path or fd given\n", __func__);
        init_st = init_status::open_failed;
        return;
    }

    if (direct) {
        read_buf_size = align_up(row_bytes + align_bytes - 1, align_bytes);
    } else {
        read_buf_size = row_bytes;
    }

    // --- bounded pool layout ----------------------------------------------------
    if (cfg.budget > 0) {
        try {
            arena.assign(n_slots * row_stride, 0);
            slot_row.assign(n_slots, kNoRow);
            slot_ref.assign(n_slots, 0);
            slot_state.assign(n_slots, 0);
            slot_pin.assign(n_slots, 0);
            hash_row.assign(hash_cap, kNoRow);
            hash_slot.assign(hash_cap, 0);
        } catch (const std::bad_alloc &) {
            LLAMA_LOG_WARN("%s: out of memory allocating the %zu MiB lazy pool; declining the cap\n",
                    __func__, cfg.budget / (1024 * 1024));
            arena.clear();
            slot_row.clear();
            slot_ref.clear();
            slot_state.clear();
            slot_pin.clear();
            hash_row.clear();
            hash_slot.clear();
            n_slots = 0;
            hash_cap = 0;
            budget_bytes = 0;
            shutdown();
            init_st = init_status::alloc_failed;
            return;
        }
        // A best-effort pin of the managed ROW ARENA.  Failure is not fatal: the
        // pool stays pageable (and says so once).  The index vectors and I/O
        // scratch are accounted in the budget but stay pageable; --load-mode mlock
        // does not double-pin this pool because the loader skips lazily served tensors.
        if (!arena.empty()) {
#if defined(_WIN32)
            bool locked = false;
            for (int tries = 1; ; tries++) {
                if (VirtualLock(arena.data(), arena.size())) {
                    locked = true;
                    break;
                }
                if (tries >= 2) {
                    break;
                }
                SIZE_T min_ws_size = 0;
                SIZE_T max_ws_size = 0;
                if (!GetProcessWorkingSetSize(GetCurrentProcess(), &min_ws_size, &max_ws_size)) {
                    break;
                }
                const size_t increment = arena.size() + 1048576;
                min_ws_size += increment;
                max_ws_size += increment;
                if (!SetProcessWorkingSetSize(GetCurrentProcess(), min_ws_size, max_ws_size)) {
                    break;
                }
            }
            if (locked) {
                pool_pinned = true;
            } else {
                LLAMA_LOG_WARN("%s: could not pin the %.2f MiB lazy pool arena; continuing pageable "
                        "(index and I/O scratch are pageable)\n",
                        __func__, (double) arena.size() / (1024.0 * 1024.0));
            }
#elif defined(_POSIX_MEMLOCK_RANGE) || defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
            if (mlock(arena.data(), arena.size()) == 0) {
                pool_pinned = true;
            } else {
                LLAMA_LOG_WARN("%s: could not pin the %.2f MiB lazy pool arena (%s); continuing pageable "
                        "(index and I/O scratch are pageable)\n",
                        __func__, (double) arena.size() / (1024.0 * 1024.0), strerror(errno));
            }
#else
            LLAMA_LOG_WARN("%s: page pinning is not supported on this platform; the lazy pool is pageable\n", __func__);
#endif
        }
    }

    // --- worker pool ------------------------------------------------------------
    if (n_slots > 0) {
        worker_bufs.assign((size_t) n_threads, nullptr);
        for (int i = 0; i < n_threads; ++i) {
            worker_bufs[(size_t) i] = alloc_aligned(read_buf_size, std::max<size_t>(align_bytes, 64));
            if (worker_bufs[(size_t) i] == nullptr) {
                LLAMA_LOG_WARN("%s: failed to allocate %zu-byte I/O scratch\n", __func__, read_buf_size);
                shutdown();
                init_st = init_status::alloc_failed;
                return;
            }
        }
        workers.reserve((size_t) n_threads);
        try {
            for (int i = 0; i < n_threads; ++i) {
                workers.emplace_back([this, i]() { worker_loop(i); });
            }
        } catch (const std::system_error & e) {
            LLAMA_LOG_WARN("%s: failed to start I/O worker: %s\n", __func__, e.what());
            shutdown();
            init_st = init_status::alloc_failed;
            return;
        }
    }

    is_ready = true;
    init_st = init_status::ok;
}

llama_lazy_reader::~llama_lazy_reader() {
    shutdown();
}

void llama_lazy_reader::win_close_handles() {
#if defined(_WIN32)
    if (win_owns_handles) {
        for (void * p : win_handles) {
            HANDLE h = (HANDLE) p;
            if (h != INVALID_HANDLE_VALUE && h != nullptr) {
                CloseHandle(h);
            }
        }
        for (void * p : win_fallback_handles) {
            HANDLE h = (HANDLE) p;
            if (h != INVALID_HANDLE_VALUE && h != nullptr) {
                CloseHandle(h);
            }
        }
    }
    win_handles.clear();
    win_fallback_handles.clear();
#endif
}

void llama_lazy_reader::close_fds() {
#if !defined(_WIN32)
    if (fd_buf != -1) {
        close(fd_buf);
        fd_buf = -1;
    }
    if (fd_dio != -1) {
        close(fd_dio);
        fd_dio = -1;
    }
#else
    if (fd_buf != -1) {
        _close(fd_buf);
        fd_buf = -1;
    }
#endif
}

void llama_lazy_reader::shutdown() {
    {
        std::lock_guard<std::mutex> lk(mtx);
        stop_workers = true;
    }
    cv_work.notify_all();
    cv_done.notify_all();
    for (auto & t : workers) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers.clear();
    if (pool_pinned && !arena.empty()) {
#if defined(_WIN32)
        VirtualUnlock(arena.data(), arena.size());
#else
        munlock(arena.data(), arena.size());
#endif
        pool_pinned = false;
    }
    for (void * p : worker_bufs) {
        if (p != nullptr) {
            free_aligned(p);
        }
    }
    worker_bufs.clear();
    close_fds();
    win_close_handles();
    is_ready = false;
}

// ---------------------------------------------------------------------------
// transport read
// ---------------------------------------------------------------------------

bool llama_lazy_reader::read_row(int worker, uint64_t row, uint8_t * dst, uint8_t * scratch_override) {
    if (row >= n_rows) {
        n_errors++;
        return false;
    }
    const uint64_t off = (uint64_t) data_offs + row * (uint64_t) row_bytes;
    const bool use_direct = direct && !direct_degraded.load(std::memory_order_acquire);
    bool free_scratch = false;
    uint8_t * scratch = scratch_override;
    if (use_direct && scratch == nullptr) {
        if (!worker_bufs.empty() && (size_t) worker < worker_bufs.size()) {
            scratch = (uint8_t *) worker_bufs[(size_t) worker];
        }
        if (scratch == nullptr) {
            scratch = (uint8_t *) alloc_aligned(read_buf_size, std::max<size_t>(align_bytes, 64));
            if (scratch == nullptr) {
                LLAMA_LOG_ERROR("%s: out of memory for %zu-byte read buffer\n", __func__, read_buf_size);
                n_errors++;
                return false;
            }
            free_scratch = true;
        }
    }
    const auto free_scratch_now = [&]() {
        if (free_scratch && scratch != nullptr) {
            free_aligned(scratch);
            scratch = nullptr;
            free_scratch = false;
        }
    };

#if defined(_WIN32)
    if (win_handles.empty()) {
        LLAMA_LOG_ERROR("%s: no Windows file handle available\n", __func__);
        free_scratch_now();
        n_errors++;
        return false;
    }
    const auto handle_for = [&](const std::vector<void *> & hs, int w) -> HANDLE {
        size_t idx = (size_t) std::max(0, w) % hs.size();
        return (HANDLE) hs[idx];
    };
    const auto get_fallback = [&](int w) -> HANDLE {
        size_t idx = (size_t) std::max(0, w) % std::max<size_t>(1, win_handles.size());
        std::lock_guard<std::mutex> lk(mtx);
        if (win_fallback_handles.empty()) {
            win_fallback_handles.resize(std::max<size_t>(1, win_handles.size()), nullptr);
        }
        if (idx >= win_fallback_handles.size()) {
            idx %= win_fallback_handles.size();
        }
        if (win_fallback_handles[idx] == nullptr) {
            win_fallback_handles[idx] = (void *) win_open(cfg.path, false, nullptr);
        }
        return (HANDLE) win_fallback_handles[idx];
    };
    bool ok = false;
    if (use_direct) {
        HANDLE h = handle_for(win_handles, worker);
        if (h == nullptr || h == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_ERROR("%s: no Windows file handle for worker %d\n", __func__, worker);
            free_scratch_now();
            n_errors++;
            return false;
        }
        const size_t sec = align_bytes;
        const uint64_t aligned_off = off & ~((uint64_t) sec - 1);
        const size_t head = (size_t) (off - aligned_off);
        const size_t need = head + row_bytes;
        const size_t aligned_len = align_up(need, sec);
        size_t got = 0;
        const bool rd_ok = win_read_at(h, aligned_off, scratch, aligned_len, got);
        if (rd_ok && got >= need) {
            memcpy(dst, scratch + head, row_bytes);
            ok = true;
        } else {
            if (!direct_degraded.exchange(true)) {
                n_fallbacks++;
                LLAMA_LOG_WARN("%s: unbuffered read failed at offset %llu, falling back to buffered I/O\n",
                        __func__, (unsigned long long) off);
            }
            if (!cfg.path.empty()) {
                HANDLE hb = get_fallback(worker);
                if (hb == nullptr || hb == INVALID_HANDLE_VALUE) {
                    LLAMA_LOG_ERROR("%s: Win32 DirectIO failed and buffered fallback could not open '%s'\n",
                            __func__, cfg.path.c_str());
                } else {
                    size_t got2 = 0;
                    if (win_read_at(hb, off, dst, row_bytes, got2) && got2 == row_bytes) {
                        ok = true;
                    } else {
                        LLAMA_LOG_ERROR("%s: buffered fallback read failed at offset %llu\n",
                                __func__, (unsigned long long) off);
                    }
                }
            } else {
                LLAMA_LOG_ERROR("%s: unbuffered read failed at offset %llu with no fallback handle\n",
                        __func__, (unsigned long long) off);
            }
        }
    } else if (direct) {
        // direct transport latched to buffered after an earlier runtime failure
        if (cfg.path.empty()) {
            LLAMA_LOG_ERROR("%s: no buffered fallback handle for fd transport\n", __func__);
            free_scratch_now();
            n_errors++;
            return false;
        }
        HANDLE hb = get_fallback(worker);
        if (hb != nullptr && hb != INVALID_HANDLE_VALUE) {
            size_t got = 0;
            if (win_read_at(hb, off, dst, row_bytes, got) && got == row_bytes) {
                ok = true;
            } else {
                LLAMA_LOG_ERROR("%s: buffered read failed at offset %llu\n", __func__, (unsigned long long) off);
            }
        } else {
            LLAMA_LOG_ERROR("%s: buffered fallback handle unavailable\n", __func__);
        }
    } else {
        HANDLE h = handle_for(win_handles, worker);
        if (h == nullptr || h == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_ERROR("%s: no Windows file handle for worker %d\n", __func__, worker);
        } else {
            size_t got = 0;
            if (win_read_at(h, off, dst, row_bytes, got) && got == row_bytes) {
                ok = true;
            } else {
                LLAMA_LOG_ERROR("%s: ReadFile failed or short at offset %llu len %zu (err %lu)\n",
                        __func__, (unsigned long long) off, row_bytes, (unsigned long) GetLastError());
            }
        }
    }
    free_scratch_now();
    if (!ok) {
        n_errors++;
    }
    return ok;
#else
    const auto read_buffered = [&](int fd) -> bool {
        if (fd < 0) {
            return false;
        }
        size_t got = 0;
        while (got < row_bytes) {
            const ssize_t r = pread(fd, dst + got, row_bytes - got, (off_t) (off + got));
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (r == 0) {
                return false;
            }
            got += (size_t) r;
        }
        return true;
    };
    const auto read_direct = [&](int fd) -> bool {
        const size_t sec = align_bytes;
        const uint64_t aligned_off = off & ~((uint64_t) sec - 1);
        const size_t head = (size_t) (off - aligned_off);
        const size_t need = head + row_bytes;
        const size_t aligned_len = align_up(need, sec);
        size_t got = 0;
        while (got < aligned_len) {
            const size_t req = aligned_len - got;
            const ssize_t r = pread(fd, scratch + got, req, (off_t) (aligned_off + got));
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (r == 0) {
                break;
            }
            got += (size_t) r;
            if (got >= need || (size_t) r < req) {
                break; // got what we need, or a short read at EOF
            }
        }
        if (got < need) {
            return false;
        }
        memcpy(dst, scratch + head, row_bytes);
        return true;
    };
    bool ok = false;
    if (use_direct) {
        if (fd_dio < 0) {
            LLAMA_LOG_ERROR("%s: direct file descriptor is not open\n", __func__);
        } else if (read_direct(fd_dio)) {
            ok = true;
        } else {
            if (!direct_degraded.exchange(true)) {
                n_fallbacks++;
                LLAMA_LOG_WARN("%s: unbuffered read failed at offset %llu, falling back to buffered I/O\n",
                        __func__, (unsigned long long) off);
            }
            if (fd_buf >= 0 && read_buffered(fd_buf)) {
                ok = true;
            } else {
                LLAMA_LOG_ERROR("%s: buffered fallback read failed at offset %llu\n", __func__, (unsigned long long) off);
            }
        }
    } else if (direct) {
        if (fd_buf >= 0 && read_buffered(fd_buf)) {
            ok = true;
        } else {
            LLAMA_LOG_ERROR("%s: buffered fallback read failed at offset %llu\n", __func__, (unsigned long long) off);
        }
    } else {
        if (fd_buf >= 0 && read_buffered(fd_buf)) {
            ok = true;
        } else {
            LLAMA_LOG_ERROR("%s: pread failed at offset %llu\n", __func__, (unsigned long long) off);
        }
    }
    free_scratch_now();
    if (!ok) {
        n_errors++;
    }
    return ok;
#endif
}

void llama_lazy_reader::worker_loop(int worker) {
    for (;;) {
        job j{};
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_work.wait(lk, [&] {
                return stop_workers || job_head < job_queue.size() || job_head_low < job_queue_low.size();
            });
            const bool have_normal = job_head < job_queue.size();
            const bool have_low    = job_head_low < job_queue_low.size();
            if (!have_normal && !have_low) {
                if (stop_workers) {
                    return;
                }
                continue;
            }
            if (have_normal) {
                j = job_queue[job_head++];
                if (job_head == job_queue.size()) {
                    job_queue.clear();
                    job_head = 0;
                }
            } else {
                j = job_queue_low[job_head_low++];
                if (job_head_low == job_queue_low.size()) {
                    job_queue_low.clear();
                    job_head_low = 0;
                }
            }
        }
        uint8_t * dst = arena.data() + (size_t) j.slot * row_stride;
        const bool ok = read_row(worker, j.row, dst);
        bool notify_done = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (ok) {
                slot_state[j.slot] = 2;
                n_bytes_read += row_bytes;
            } else if (slot_pin[j.slot] > 0) {
                slot_state[j.slot] = 3;
            } else {
                // failed advisory prefetch: drop it so a later gather retries
                const uint64_t old_row = slot_row[j.slot];
                slot_row[j.slot] = kNoRow;
                slot_state[j.slot] = 0;
                slot_ref[j.slot] = 0;
                if (old_row != kNoRow) {
                    erase_slot(old_row, j.slot);
                }
            }
            if (gather_wait_active && slot_pin[j.slot] > 0) {
                if (gather_wait_remaining > 0 && --gather_wait_remaining == 0) {
                    notify_done = true;
                }
            } else {
                notify_done = true;
            }
        }
        if (notify_done) {
            cv_done.notify_all();
        }
    }
}

// ---------------------------------------------------------------------------
// bounded store index / eviction
// ---------------------------------------------------------------------------

int32_t llama_lazy_reader::find_slot(uint64_t row) const {
    if (hash_cap == 0) {
        return -1;
    }
    size_t h = (size_t) (hash_u64(row) & (hash_cap - 1));
    for (size_t probe = 0; probe < hash_cap; ++probe) {
        const uint32_t s1 = hash_slot[h];
        if (s1 == 0) {
            return -1;
        }
        if (s1 != kHashTombstone) {
            const uint32_t s = s1 - 1;
            if (s < n_slots && hash_row[h] == row && slot_row[s] == row) {
                return (int32_t) s;
            }
        }
        h = (h + 1) & (hash_cap - 1);
    }
    return -1;
}

void llama_lazy_reader::rehash_index() {
    if (hash_cap == 0) {
        return;
    }
    std::fill(hash_slot.begin(), hash_slot.end(), 0);
    hash_live = 0;
    hash_tombstones = 0;
    for (size_t s = 0; s < n_slots; ++s) {
        if (slot_row[s] == kNoRow || slot_state[s] == 0 || slot_state[s] == 3) {
            continue;
        }
        size_t h = (size_t) (hash_u64(slot_row[s]) & (hash_cap - 1));
        while (hash_slot[h] != 0) {
            h = (h + 1) & (hash_cap - 1);
        }
        hash_row[h] = slot_row[s];
        hash_slot[h] = (uint32_t) (s + 1);
        hash_live++;
    }
}

void llama_lazy_reader::insert_slot(uint64_t row, uint32_t slot) {
    if (hash_cap == 0) {
        return;
    }
    if (hash_tombstones > hash_cap / 4 || (hash_live + hash_tombstones + 1) * 2 > hash_cap) {
        rehash_index();
    }
    size_t h = (size_t) (hash_u64(row) & (hash_cap - 1));
    size_t first_tomb = SIZE_MAX;
    for (size_t probe = 0; probe < hash_cap; ++probe) {
        const uint32_t s1 = hash_slot[h];
        if (s1 == 0) {
            const size_t target = first_tomb != SIZE_MAX ? first_tomb : h;
            if (first_tomb != SIZE_MAX) {
                hash_tombstones--;
            }
            hash_row[target] = row;
            hash_slot[target] = slot + 1;
            hash_live++;
            return;
        }
        if (s1 == kHashTombstone) {
            if (first_tomb == SIZE_MAX) {
                first_tomb = h;
            }
        } else {
            const uint32_t s = s1 - 1;
            const bool stale = s >= n_slots || slot_row[s] != hash_row[h];
            if (stale) {
                if (first_tomb == SIZE_MAX) {
                    first_tomb = h;
                }
            } else if (hash_row[h] == row) {
                hash_slot[h] = slot + 1;
                return;
            }
        }
        h = (h + 1) & (hash_cap - 1);
    }
    rehash_index();
    // after a rehash the live load factor is <= 50%, so an empty slot exists
    h = (size_t) (hash_u64(row) & (hash_cap - 1));
    while (hash_slot[h] != 0) {
        if (hash_slot[h] != kHashTombstone) {
            const uint32_t s = hash_slot[h] - 1;
            if (s < n_slots && hash_row[h] == row && slot_row[s] == row) {
                hash_slot[h] = slot + 1;
                return;
            }
        }
        h = (h + 1) & (hash_cap - 1);
    }
    hash_row[h] = row;
    hash_slot[h] = slot + 1;
    hash_live++;
}

void llama_lazy_reader::erase_slot(uint64_t row, uint32_t slot) {
    if (hash_cap == 0) {
        return;
    }
    size_t h = (size_t) (hash_u64(row) & (hash_cap - 1));
    for (size_t probe = 0; probe < hash_cap; ++probe) {
        const uint32_t s1 = hash_slot[h];
        if (s1 == 0) {
            return;
        }
        if (s1 != kHashTombstone) {
            const uint32_t s = s1 - 1;
            if (s < n_slots && s == slot && hash_row[h] == row) {
                hash_slot[h] = kHashTombstone;
                if (hash_live > 0) {
                    hash_live--;
                }
                hash_tombstones++;
                if (hash_tombstones > hash_cap / 4 || (hash_live + hash_tombstones) * 2 > hash_cap) {
                    rehash_index();
                }
                return;
            }
        }
        h = (h + 1) & (hash_cap - 1);
    }
}

int32_t llama_lazy_reader::alloc_slot(bool allow_wait, std::unique_lock<std::mutex> * lk) {
    for (;;) {
        size_t scanned = 0;
        bool cleared_ref = false;
        while (scanned < n_slots) {
            const size_t s = clock % n_slots;
            clock++;
            scanned++;
            if (slot_state[s] == 1 || slot_pin[s] > 0) {
                continue;
            }
            if (slot_state[s] == 2) {
                if (slot_ref[s] != 0) {
                    slot_ref[s] = 0;
                    cleared_ref = true;
                    continue;
                }
                const uint64_t old_row = slot_row[s];
                slot_row[s] = kNoRow;
                slot_state[s] = 0;
                if (old_row != kNoRow) {
                    erase_slot(old_row, (uint32_t) s);
                }
                n_evictions++;
                return (int32_t) s;
            }
            if (slot_state[s] == 3) {
                const uint64_t old_row = slot_row[s];
                slot_row[s] = kNoRow;
                slot_state[s] = 0;
                if (old_row != kNoRow) {
                    erase_slot(old_row, (uint32_t) s);
                }
                return (int32_t) s;
            }
            return (int32_t) s;
        }
        // A second chance pass cleared some ref bits: the next scan can evict
        // those slots without waiting for any worker.
        if (cleared_ref) {
            continue;
        }
        if (!allow_wait || lk == nullptr) {
            return -1;
        }
        if (stop_workers) {
            return -1;
        }
        cv_done.wait(*lk);
    }
}

void llama_lazy_reader::enqueue_job(uint64_t row, uint32_t slot, bool low_priority) {
    if (low_priority) {
        job_queue_low.push_back({row, (uint32_t) slot});
    } else {
        job_queue.push_back({row, (uint32_t) slot});
    }
}

// ---------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------

void llama_lazy_reader::prefetch(const int32_t * rows, size_t n, bool low_priority) {
    if (!is_ready || n == 0 || n_slots == 0) {
        return;
    }
    static const bool no_prefetch = [] {
        const char * e = getenv("LLAMA_PLE_NOPREFETCH");
        return e != nullptr && atoi(e) != 0;
    }();
    if (no_prefetch) {
        return;
    }
    const size_t cap = std::max<size_t>(1, n_slots / 2);
    std::unique_lock<std::mutex> lk(mtx);
    size_t queued = 0;
    for (size_t i = 0; i < n; ++i) {
        const int32_t r = rows[i];
        if (r < 0 || (uint64_t) r >= n_rows) {
            continue;
        }
        const uint64_t row = (uint64_t) r;
        if (find_slot(row) >= 0) {
            continue;
        }
        if (queued >= cap) {
            n_prefetch_dropped++;
            continue;
        }
        const int32_t slot = alloc_slot(false, nullptr);
        if (slot < 0) {
            // no free/evictable slot right now; with mtx held nothing can free
            // one before this call returns, so count the rest as dropped
            n_prefetch_dropped += n - i;
            break;
        }
        const uint32_t s = (uint32_t) slot;
        slot_row[s] = row;
        slot_ref[s] = 1;
        slot_state[s] = 1;
        slot_pin[s] = 0;
        insert_slot(row, s);
        enqueue_job(row, s, low_priority);
        queued++;
        n_prefetched++;
    }
    if (queued > 0) {
        cv_work.notify_all();
    }
}

bool llama_lazy_reader::ensure_chunk(const std::vector<int32_t> & req, size_t pos, size_t end, float * dst, int max_threads) {
    // req[pos..end) fits in the pool (unique rows <= n_slots).
    std::unordered_map<int32_t, uint32_t> slot_of;
    try {
        slot_of.reserve((end - pos) * 2);
    } catch (const std::bad_alloc &) {
        n_errors++;
        return false;
    }
    std::vector<uint32_t> pinned;
    try {
        pinned.reserve(end - pos);
    } catch (const std::bad_alloc &) {
        n_errors++;
        return false;
    }
    {
        std::unique_lock<std::mutex> lk(mtx);
        bool failed = false;
        for (size_t i = pos; i < end; ++i) {
            const int32_t r = req[i];
            const uint64_t row = (uint64_t) r;
            if (slot_of.count(r)) {
                continue;
            }
            int32_t s = find_slot(row);
            if (s >= 0 && slot_state[s] == 3) {
                slot_row[s] = kNoRow;
                slot_state[s] = 0;
                erase_slot(row, (uint32_t) s);
                s = -1;
            }
            if (s >= 0) {
                n_hits++;
                slot_ref[s] = 1;
                if (slot_state[s] != 2) {
                    // an in-flight prefetch hit: wait for it below
                }
            } else {
                n_misses++;
                s = alloc_slot(true, &lk);
                if (s < 0) {
                    failed = true;
                    break;
                }
                slot_row[s] = row;
                slot_ref[s] = 1;
                slot_state[s] = 1;
                slot_pin[s] = 0;
                insert_slot(row, (uint32_t) s);
                enqueue_job(row, (uint32_t) s);
            }
            slot_pin[s]++;
            pinned.push_back((uint32_t) s);
            slot_of.emplace(r, (uint32_t) s);
        }
        if (!failed && !pinned.empty()) {
            size_t n_unready = 0;
            for (uint32_t s : pinned) {
                if (slot_state[s] != 2 && slot_state[s] != 3) {
                    n_unready++;
                }
            }
            cv_work.notify_all();
            if (n_unready > 0) {
                gather_wait_active    = true;
                gather_wait_remaining = n_unready;
                cv_done.wait(lk, [&] { return gather_wait_remaining == 0; });
                gather_wait_active = false;
            }
            for (uint32_t s : pinned) {
                if (slot_state[s] == 3) {
                    failed = true;
                    break;
                }
            }
        }
        if (failed) {
            for (uint32_t s : pinned) {
                if (slot_pin[s] > 0) {
                    slot_pin[s]--;
                }
            }
            for (uint32_t s : pinned) {
                if (slot_state[s] == 3 && slot_pin[s] == 0) {
                    const uint64_t row = slot_row[s];
                    slot_row[s] = kNoRow;
                    slot_state[s] = 0;
                    slot_ref[s] = 0;
                    if (row != kNoRow) {
                        erase_slot(row, s);
                    }
                }
            }
            return false;
        }
    }

    {
        const size_t n_rows_req = end - pos;
        const auto dequant_range = [&](size_t k0, size_t k1) {
            for (size_t i = k0; i < k1; ++i) {
                const int32_t r = req[i];
                const uint32_t s = slot_of[r];
                float * out = dst + i * (size_t) row_nelems;
                const uint8_t * src = arena.data() + (size_t) s * row_stride;
                if (to_float != nullptr) {
                    to_float(src, out, row_nelems);
                } else {
                    memcpy(out, src, (size_t) row_nelems * sizeof(float));
                }
            }
        };
        // Dequantization is per-row and bit-independent: fan out a prompt-sized
        // chunk across threads just like the mapped host gather (decode-sized
        // chunks stay on this thread).
        const int n_thr = gather_thread_count(max_threads, n_threads, n_rows_req);
        if (n_thr <= 1) {
            dequant_range(0, n_rows_req);
        } else {
            std::vector<std::thread> dthreads;
            dthreads.reserve((size_t) n_thr - 1);
            const size_t chunk = (n_rows_req + (size_t) n_thr - 1) / (size_t) n_thr;
            try {
                for (int t = 1; t < n_thr; ++t) {
                    const size_t k0 = std::min(n_rows_req, (size_t) t * chunk);
                    const size_t k1 = std::min(n_rows_req, k0 + chunk);
                    dthreads.emplace_back(dequant_range, k0, k1);
                }
            } catch (const std::system_error &) {
                // a worker could not be started: this thread also takes its rows
            }
            dequant_range(0, std::min(n_rows_req, chunk));
            dequant_range(std::min(n_rows_req, ((size_t) dthreads.size() + 1) * chunk), n_rows_req);
            for (auto & w : dthreads) {
                w.join();
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(mtx);
        for (uint32_t s : pinned) {
            if (slot_pin[s] > 0) {
                slot_pin[s]--;
            }
        }
    }
    return true;
}

bool llama_lazy_reader::gather(const int32_t * rows, size_t n, float * dst, int max_threads) {
    if (!is_ready || n == 0) {
        return is_ready;
    }
    for (size_t i = 0; i < n; ++i) {
        if (rows[i] < 0 || (uint64_t) rows[i] >= n_rows) {
            LLAMA_LOG_ERROR("%s: row index %d out of range (%llu rows)\n", __func__, rows[i], (unsigned long long) n_rows);
            n_errors++;
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(gather_mtx);

    if (n_slots == 0) {
        // unbounded: read each row directly through the transport (no arena).
        // One raw-row buffer and (for O_DIRECT) one aligned bounce buffer per
        // gather thread; a prompt-sized gather fans the rows out across the
        // thread budget (decode-sized gathers stay on this thread).
        const int n_thr = gather_thread_count(max_threads, n_threads, n);
        std::atomic<bool> all_ok{true};
        const auto read_dequant_range = [&](size_t k0, size_t k1, int worker) {
            if (!all_ok.load()) {
                return;
            }
            uint8_t * raw = (uint8_t *) alloc_aligned(row_bytes, std::max<size_t>(align_bytes, 64));
            uint8_t * bounce = direct ? (uint8_t *) alloc_aligned(read_buf_size, std::max<size_t>(align_bytes, 64)) : nullptr;
            if (raw == nullptr || (direct && bounce == nullptr)) {
                if (raw) { free_aligned(raw); }
                if (bounce) { free_aligned(bounce); }
                LLAMA_LOG_ERROR("%s: out of memory for row scratch\n", __func__);
                n_errors++;
                all_ok.store(false);
                return;
            }
            for (size_t i = k0; i < k1; ++i) {
                if (!read_row(worker, (uint64_t) rows[i], raw, bounce)) {
                    all_ok.store(false);
                    break;
                }
                n_misses++;
                n_bytes_read += row_bytes;
                float * out = dst + i * (size_t) row_nelems;
                if (to_float != nullptr) {
                    to_float(raw, out, row_nelems);
                } else {
                    memcpy(out, raw, (size_t) row_nelems * sizeof(float));
                }
            }
            free_aligned(raw);
            if (bounce) { free_aligned(bounce); }
        };
        if (n_thr <= 1) {
            read_dequant_range(0, n, 0);
        } else {
            std::vector<std::thread> dthreads;
            dthreads.reserve((size_t) n_thr - 1);
            const size_t chunk = (n + (size_t) n_thr - 1) / (size_t) n_thr;
            for (int t = 1; t < n_thr; ++t) {
                const size_t k0 = std::min(n, (size_t) t * chunk);
                const size_t k1 = std::min(n, k0 + chunk);
                if (k0 >= k1) {
                    break;
                }
                try {
                    dthreads.emplace_back(read_dequant_range, k0, k1, t);
                } catch (const std::system_error &) {
                    break;
                }
            }
            const size_t n_started = dthreads.size();
            read_dequant_range(0, std::min(n, chunk), 0);
            for (int t = (int) n_started + 1; t < n_thr; ++t) {
                const size_t k0 = std::min(n, (size_t) t * chunk);
                const size_t k1 = std::min(n, k0 + chunk);
                if (k0 < k1) {
                    read_dequant_range(k0, k1, t);
                }
            }
            for (auto & w : dthreads) {
                w.join();
            }
        }
        return all_ok.load();
    }

    // bounded: split requests into chunks whose unique row count fits the pool
    size_t pos = 0;
    std::vector<int32_t> req;
    while (pos < n) {
        req.assign(rows + pos, rows + n);
        // find the largest prefix with <= n_slots unique rows
        std::unordered_map<int32_t, bool> seen;
        try {
            seen.reserve(std::min<size_t>(n - pos, n_slots * 2));
        } catch (const std::bad_alloc &) {
            n_errors++;
            return false;
        }
        size_t end = pos;
        while (end < n) {
            const int32_t r = rows[end];
            if (!seen.count(r)) {
                if (seen.size() == n_slots) {
                    break;
                }
                seen.emplace(r, true);
            }
            end++;
        }
        if (end == pos) {
            end = pos + 1;
        }
        if (!ensure_chunk(req, 0, end - pos, dst + pos * (size_t) row_nelems, max_threads)) {
            return false;
        }
        pos = end;
    }
    return true;
}

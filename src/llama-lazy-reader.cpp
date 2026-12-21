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

size_t align_up(size_t v, size_t a) {
    return a <= 1 ? v : (v + a - 1) / a * a;
}

size_t next_pow2(size_t v) {
    size_t p = 1;
    while (p < v) {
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
    DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED;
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

bool win_read_at(HANDLE h, uint64_t off, void * dst, size_t len, bool * eof_short) {
    if (len == 0) {
        return true;
    }
    OVERLAPPED ov{};
    ov.Offset     = (DWORD) (off & 0xffffffffull);
    ov.OffsetHigh = (DWORD) (off >> 32);
    size_t done = 0;
    while (done < len) {
        const size_t chunk = std::min<size_t>(len - done, 1ull << 30);
        OVERLAPPED cur = ov;
        cur.Offset     = (DWORD) ((off + done) & 0xffffffffull);
        cur.OffsetHigh = (DWORD) ((off + done) >> 32);
        DWORD got = 0;
        BOOL ok = ReadFile(h, (char *) dst + done, (DWORD) chunk, nullptr, &cur);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                ok = GetOverlappedResult(h, &cur, &got, TRUE);
            } else if (err == ERROR_HANDLE_EOF) {
                *eof_short = true;
                return done > 0;
            } else {
                return false;
            }
        } else {
            got = cur.InternalHigh;
        }
        if (!ok && GetLastError() != ERROR_HANDLE_EOF) {
            return false;
        }
        if (got == 0) {
            *eof_short = true;
            return done > 0;
        }
        done += got;
    }
    return true;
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

} // namespace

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
        GGML_ABORT("%s: invalid config (row_bytes=%zu, n_rows=%llu, row_nelems=%lld)",
                __func__, row_bytes, (unsigned long long) n_rows, (long long) row_nelems);
    }
    if (row_nelems % ggml_blck_size(cfg.type) != 0) {
        GGML_ABORT("%s: row_nelems %lld not a multiple of block size %lld",
                __func__, (long long) row_nelems, (long long) ggml_blck_size(cfg.type));
    }

    n_threads = cfg.n_threads > 0 ? cfg.n_threads : 1;
    if (const char * env = getenv("LLAMA_LAZY_IO_THREADS")) {
        n_threads = atoi(env);
    }
    n_threads = std::max(1, std::min(n_threads, 64));

    // --- open transport handles -------------------------------------------------
    if (!cfg.path.empty()) {
#if defined(_WIN32)
        size_t sec = 4096;
        HANDLE h0 = INVALID_HANDLE_VALUE;
        if (direct) {
            h0 = win_open(cfg.path, true, &sec);
            if (h0 == INVALID_HANDLE_VALUE && !cfg.require_direct) {
                LLAMA_LOG_WARN("%s: unbuffered open failed for '%s'; falling back to buffered I/O\n", __func__, cfg.path.c_str());
                h0 = win_open(cfg.path, false, &sec);
                align_bytes = 1;
            } else if (h0 == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: unbuffered open refused for '%s'\n", __func__, cfg.path.c_str());
                return;
            } else {
                align_bytes = sec;
            }
        } else {
            h0 = win_open(cfg.path, false, &sec);
            align_bytes = 1;
        }
        if (h0 == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_WARN("%s: failed to open '%s'\n", __func__, cfg.path.c_str());
            return;
        }
        win_handles.resize((size_t) n_threads, nullptr);
        win_fallback_handles.resize((size_t) n_threads, nullptr);
        win_handles[0] = (void *) h0;
        for (int i = 1; i < n_threads; ++i) {
            HANDLE h = win_open(cfg.path, direct && align_bytes > 1, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: failed to open worker handle for '%s'\n", __func__, cfg.path.c_str());
                win_close_handles();
                return;
            }
            win_handles[(size_t) i] = (void *) h;
        }
#else
        fd_buf = open(cfg.path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_buf == -1 && !direct) {
            LLAMA_LOG_WARN("%s: failed to open '%s': %s\n", __func__, cfg.path.c_str(), strerror(errno));
            return;
        }
        if (direct) {
            fd_dio = open(cfg.path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (fd_dio == -1) {
                if (cfg.require_direct) {
                    LLAMA_LOG_WARN("%s: unbuffered open refused for '%s': %s\n", __func__, cfg.path.c_str(), strerror(errno));
                    if (fd_buf != -1) {
                        close(fd_buf);
                        fd_buf = -1;
                    }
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
            return;
        }
#endif
    } else if (cfg.fd >= 0) {
        if (direct) {
            if (cfg.require_direct) {
                LLAMA_LOG_WARN("%s: unbuffered transport requires a path, not a bare fd\n", __func__);
                return;
            }
            direct = false;
        }
#if defined(_WIN32)
        win_handles.resize((size_t) n_threads, nullptr);
        win_fallback_handles.resize((size_t) n_threads, nullptr);
        HANDLE h = (HANDLE) _get_osfhandle(cfg.fd);
        if (h == INVALID_HANDLE_VALUE) {
            return;
        }
        for (int i = 0; i < n_threads; ++i) {
            win_handles[(size_t) i] = (void *) h;
        }
#else
        fd_buf = cfg.fd;
        align_bytes = 1;
#endif
    } else {
        LLAMA_LOG_WARN("%s: no path or fd given\n", __func__);
        return;
    }

    if (direct) {
        // one aligned bounce buffer per worker covers the worst-case row span
        read_buf_size = align_up(row_bytes + align_bytes - 1, align_bytes);
    } else {
        read_buf_size = row_bytes;
    }

    // --- bounded pool layout ----------------------------------------------------
    if (cfg.budget > 0) {
        const size_t avail = lazy_host_available_bytes();
        if (avail > 0 && cfg.budget > avail - avail / 10) {
            LLAMA_LOG_WARN("%s: --lazy-size %zu MiB cannot be reserved from %.1f MiB available memory; "
                    "declining the cap\n", __func__, cfg.budget / (1024 * 1024),
                    (double) avail / (1024.0 * 1024.0));
            if (fd_buf != -1) { close(fd_buf); fd_buf = -1; }
            if (fd_dio != -1) { close(fd_dio); fd_dio = -1; }
            win_close_handles();
            return;
        }
        // Find the largest slot count whose arena + index + worker scratch fits
        // in the requested total managed-pool budget.
        const size_t worker_bytes = (size_t) n_threads * read_buf_size;
        auto total_for = [&](size_t slots) -> size_t {
            if (slots == 0) {
                return worker_bytes;
            }
            const size_t cap = next_pow2(std::max<size_t>(16, slots * 2));
            const size_t bytes = slots * row_stride
                               + slots * sizeof(uint64_t)   // slot_row
                               + slots * sizeof(uint8_t) * 3 // ref/state + padding
                               + slots * sizeof(uint32_t)   // slot_pin
                               + cap * sizeof(uint64_t)     // hash_row
                               + cap * sizeof(uint32_t);    // hash_slot
            if (bytes < slots * row_stride) {
                return SIZE_MAX;
            }
            return bytes + worker_bytes;
        };
        if (total_for(1) > cfg.budget) {
            LLAMA_LOG_WARN("%s: lazy-size budget %zu bytes cannot hold one %zu-byte row plus index/scratch; declining cap\n",
                    __func__, cfg.budget, row_bytes);
            if (fd_buf != -1) { close(fd_buf); fd_buf = -1; }
            if (fd_dio != -1) { close(fd_dio); fd_dio = -1; }
            win_close_handles();
            return;
        }
        size_t lo = 1, hi = std::min<size_t>(n_rows, cfg.budget / std::max<size_t>(row_stride, 1));
        while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1) / 2;
            if (total_for(mid) <= cfg.budget) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        n_slots = lo;
        hash_cap = next_pow2(std::max<size_t>(16, n_slots * 2));
        budget_bytes = total_for(n_slots);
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
            n_slots = 0;
            hash_cap = 0;
            budget_bytes = 0;
            if (fd_buf != -1) { close(fd_buf); fd_buf = -1; }
            if (fd_dio != -1) { close(fd_dio); fd_dio = -1; }
            win_close_handles();
            return;
        }
        // A best-effort pin of the managed row arena.  Failure is not fatal: the
        // pool stays pageable (and says so once).  --load-mode mlock does not
        // double-pin this pool because the loader skips lazily served tensors.
        if (!arena.empty()) {
#if defined(_WIN32)
            if (VirtualLock(arena.data(), arena.size())) {
                pool_pinned = true;
            } else {
                LLAMA_LOG_WARN("%s: could not pin the %zu MiB lazy pool; continuing pageable\n",
                        __func__, arena.size() / (1024 * 1024));
            }
#elif defined(_POSIX_MEMLOCK_RANGE) || defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
            if (mlock(arena.data(), arena.size()) == 0) {
                pool_pinned = true;
            } else {
                LLAMA_LOG_WARN("%s: could not pin the %zu MiB lazy pool (%s); continuing pageable\n",
                        __func__, arena.size() / (1024 * 1024), strerror(errno));
            }
#else
            LLAMA_LOG_WARN("%s: page pinning is not supported on this platform; the lazy pool is pageable\n", __func__);
#endif
        }
        (void) worker_bytes;
    }

    // --- worker pool ------------------------------------------------------------
    if (n_slots > 0) {
        worker_bufs.assign((size_t) n_threads, nullptr);
        for (int i = 0; i < n_threads; ++i) {
            worker_bufs[(size_t) i] = alloc_aligned(read_buf_size, std::max<size_t>(align_bytes, 64));
            if (worker_bufs[(size_t) i] == nullptr) {
                LLAMA_LOG_WARN("%s: failed to allocate %zu-byte I/O scratch\n", __func__, read_buf_size);
                shutdown();
                return;
            }
        }
        workers.reserve((size_t) n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    is_ready = true;
}

llama_lazy_reader::~llama_lazy_reader() {
    shutdown();
}

void llama_lazy_reader::win_close_handles() {
#if defined(_WIN32)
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
    win_handles.clear();
    win_fallback_handles.clear();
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
    win_close_handles();
#endif
    is_ready = false;
}

// ---------------------------------------------------------------------------
// transport read
// ---------------------------------------------------------------------------

void llama_lazy_reader::read_row(int worker, uint64_t row, uint8_t * dst, uint8_t * scratch_override) {
    GGML_ASSERT(row < n_rows);
    const uint64_t off = (uint64_t) data_offs + row * (uint64_t) row_bytes;
    bool free_scratch = false;
    uint8_t * scratch = scratch_override;
    if (direct && scratch == nullptr) {
        if (!worker_bufs.empty() && worker >= 0 && (size_t) worker < worker_bufs.size()) {
            scratch = (uint8_t *) worker_bufs[(size_t) worker];
        }
        if (scratch == nullptr) {
            scratch = (uint8_t *) alloc_aligned(read_buf_size, std::max<size_t>(align_bytes, 64));
            if (scratch == nullptr) {
                GGML_ABORT("%s: out of memory for %zu-byte read buffer", __func__, read_buf_size);
            }
            free_scratch = true;
        }
    }

#if defined(_WIN32)
    HANDLE h = nullptr;
    if (!win_handles.empty()) {
        h = (HANDLE) win_handles[(size_t) std::max(0, worker)];
    }
    if (h == nullptr || h == INVALID_HANDLE_VALUE) {
        GGML_ABORT("%s: no Windows file handle for worker %d", __func__, worker);
    }
    const uint64_t want = row_bytes;
    if (!direct) {
        bool eof_short = false;
        if (!win_read_at(h, off, dst, want, &eof_short)) {
            GGML_ABORT("%s: ReadFile failed at offset %llu len %zu (err %lu)",
                    __func__, (unsigned long long) off, (size_t) want, (unsigned long) GetLastError());
        }
        if (eof_short) {
            GGML_ABORT("%s: unexpected EOF at offset %llu", __func__, (unsigned long long) off);
        }
    } else {
        const size_t sec = align_bytes;
        const uint64_t aligned_off = off & ~((uint64_t) sec - 1);
        const size_t head = (size_t) (off - aligned_off);
        const size_t need = head + want;
        const size_t aligned_len = align_up(need, sec);
        bool eof_short = false;
        bool ok = win_read_at(h, aligned_off, scratch, aligned_len, &eof_short);
        if (!ok || (eof_short && need > want + head)) {
            // Runtime DirectIO failure: fall back to a buffered handle once.
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) {
                LLAMA_LOG_WARN("%s: unbuffered read failed at offset %llu, falling back to buffered I/O\n",
                        __func__, (unsigned long long) off);
            }
            n_fallbacks++;
            HANDLE hb = nullptr;
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (win_fallback_handles.size() <= (size_t) worker) {
                    win_fallback_handles.resize((size_t) worker + 1, nullptr);
                }
                if (win_fallback_handles[(size_t) worker] == nullptr) {
                    win_fallback_handles[(size_t) worker] = (void *) win_open(cfg.path, false, nullptr);
                }
                hb = (HANDLE) win_fallback_handles[(size_t) worker];
            }
            if (hb == nullptr || hb == INVALID_HANDLE_VALUE) {
                GGML_ABORT("%s: Win32 DirectIO failed and buffered fallback could not open '%s'", __func__, cfg.path.c_str());
            }
            bool eof2 = false;
            if (!win_read_at(hb, off, dst, want, &eof2) || eof2) {
                GGML_ABORT("%s: buffered fallback read failed at offset %llu", __func__, (unsigned long long) off);
            }
        } else {
            memcpy(dst, scratch + head, want);
        }
    }
#else
    const int fd = direct ? fd_dio : fd_buf;
    if (fd < 0) {
        GGML_ABORT("%s: file descriptor is not open", __func__);
    }
    if (!direct) {
        size_t got = 0;
        while (got < row_bytes) {
            const ssize_t r = pread(fd, dst + got, row_bytes - got, (off_t) (off + got));
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                GGML_ABORT("%s: pread failed at offset %llu: %s", __func__, (unsigned long long) (off + got), strerror(errno));
            }
            if (r == 0) {
                GGML_ABORT("%s: unexpected EOF at offset %zu", __func__, (size_t) (off + got));
            }
            got += (size_t) r;
        }
    } else {
        const size_t sec = align_bytes;
        const uint64_t aligned_off = off & ~((uint64_t) sec - 1);
        const size_t head = (size_t) (off - aligned_off);
        const size_t need = head + row_bytes;
        const size_t aligned_len = align_up(need, sec);
        size_t got = 0;
        while (got < aligned_len) {
            const ssize_t r = pread(fd, scratch + got, aligned_len - got, (off_t) (aligned_off + got));
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                GGML_ABORT("%s: O_DIRECT pread failed at offset %llu: %s",
                        __func__, (unsigned long long) (aligned_off + got), strerror(errno));
            }
            if (r == 0) {
                if (got >= need) {
                    break;
                }
                GGML_ABORT("%s: unexpected EOF at offset %llu (needed %zu, got %zu)",
                        __func__, (unsigned long long) off, row_bytes, got >= head ? got - head : 0);
            }
            got += (size_t) r;
        }
        memcpy(dst, scratch + head, row_bytes);
    }
#endif
    if (free_scratch) {
        free_aligned(scratch);
    }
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
            if (stop_workers && !have_normal && !have_low) {
                return;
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
        read_row(worker, j.row, dst);
        n_bytes_read += row_bytes;
        bool notify_done = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            slot_state[j.slot] = 2;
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
        const uint32_t s = s1 - 1;
        if (hash_row[h] == row && s < n_slots && slot_row[s] == row) {
            return (int32_t) s;
        }
        h = (h + 1) & (hash_cap - 1);
    }
    return -1;
}

void llama_lazy_reader::insert_slot(uint64_t row, uint32_t slot) {
    size_t h = (size_t) (hash_u64(row) & (hash_cap - 1));
    size_t first_stale = SIZE_MAX;
    for (size_t probe = 0; probe < hash_cap; ++probe) {
        const uint32_t s1 = hash_slot[h];
        if (s1 == 0) {
            if (first_stale != SIZE_MAX) {
                h = first_stale;
            }
            hash_row[h] = row;
            hash_slot[h] = slot + 1;
            return;
        }
        const uint32_t s = s1 - 1;
        const bool stale = s >= n_slots || slot_row[s] != hash_row[h];
        if (stale) {
            if (first_stale == SIZE_MAX) {
                first_stale = h;
            }
        } else if (hash_row[h] == row) {
            hash_slot[h] = slot + 1;
            return;
        }
        h = (h + 1) & (hash_cap - 1);
    }
    if (first_stale == SIZE_MAX) {
        first_stale = (size_t) (hash_u64(row) & (hash_cap - 1));
    }
    hash_row[first_stale] = row;
    hash_slot[first_stale] = slot + 1;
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
                slot_row[s] = kNoRow;
                slot_state[s] = 0;
                n_evictions++;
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
        // Every slot is pinned or loading: wait for an in-flight load to finish
        // (a loading slot becomes ready, but if all are pinned by this same
        // gather we would deadlock -- callers bound the chunk by n_slots).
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
            n_prefetch_dropped++;
            continue;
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

void llama_lazy_reader::ensure_chunk(const std::vector<int32_t> & req, size_t pos, size_t end, float * dst) {
    // req[pos..end) fits in the pool (unique rows <= n_slots).
    std::unordered_map<int32_t, uint32_t> slot_of;
    slot_of.reserve((end - pos) * 2);
    std::vector<uint32_t> pinned;
    {
        std::unique_lock<std::mutex> lk(mtx);
        for (size_t i = pos; i < end; ++i) {
            const int32_t r = req[i];
            const uint64_t row = (uint64_t) r;
            if (slot_of.count(r)) {
                continue;
            }
            int32_t s = find_slot(row);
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
                    GGML_ABORT("%s: no pool slot available", __func__);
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
        if (!pinned.empty()) {
            size_t n_unready = 0;
            for (uint32_t s : pinned) {
                if (slot_state[s] != 2) {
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
        static const int n_thr_cfg = [] {
            const char * e = getenv("LLAMA_PLE_THREADS");
            return e != nullptr ? std::max(1, atoi(e)) : 8;
        }();
        static const int n_thr_hw = (int) std::min<size_t>((size_t) n_thr_cfg,
                std::max<unsigned>(1u, std::thread::hardware_concurrency()));
        const int n_thr = (int) std::min<size_t>((size_t) n_thr_hw,
                std::max<size_t>(1, n_rows_req / 4096));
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
}

void llama_lazy_reader::gather(const int32_t * rows, size_t n, float * dst) {
    if (!is_ready || n == 0) {
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        GGML_ASSERT(rows[i] >= 0 && (uint64_t) rows[i] < n_rows);
    }
    std::lock_guard<std::mutex> lock(gather_mtx);

    if (n_slots == 0) {
        // unbounded: read each row directly through the transport (no arena).
        // One raw-row buffer and (for O_DIRECT) one aligned bounce buffer per
        // worker; a prompt-sized gather fans the rows out across the worker
        // budget (decode-sized gathers stay on this thread).
        static const int n_thr_cfg = [] {
            const char * e = getenv("LLAMA_PLE_THREADS");
            return e != nullptr ? std::max(1, atoi(e)) : 8;
        }();
        static const int n_thr_hw = (int) std::min<size_t>((size_t) n_thr_cfg,
                std::max<unsigned>(1u, std::thread::hardware_concurrency()));
        const int n_thr = (int) std::min<size_t>((size_t) std::min(n_thr_hw, n_threads),
                std::max<size_t>(1, n / 4096));
        const auto read_dequant_range = [&](size_t k0, size_t k1, int worker) {
            uint8_t * raw = (uint8_t *) alloc_aligned(row_bytes, std::max<size_t>(align_bytes, 64));
            uint8_t * bounce = direct ? (uint8_t *) alloc_aligned(read_buf_size, std::max<size_t>(align_bytes, 64)) : nullptr;
            if (raw == nullptr || (direct && bounce == nullptr)) {
                if (raw) { free_aligned(raw); }
                if (bounce) { free_aligned(bounce); }
                GGML_ABORT("%s: out of memory for row scratch", __func__);
            }
            for (size_t i = k0; i < k1; ++i) {
                read_row(worker, (uint64_t) rows[i], raw, bounce);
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
            try {
                for (int t = 1; t < n_thr; ++t) {
                    const size_t k0 = std::min(n, (size_t) t * chunk);
                    const size_t k1 = std::min(n, k0 + chunk);
                    dthreads.emplace_back(read_dequant_range, k0, k1, t);
                }
            } catch (const std::system_error &) {
                // a worker could not be started: this thread also takes its rows
            }
            read_dequant_range(0, std::min(n, chunk), 0);
            read_dequant_range(std::min(n, ((size_t) dthreads.size() + 1) * chunk), n, (int) dthreads.size() + 1);
            for (auto & w : dthreads) {
                w.join();
            }
        }
        return;
    }

    // bounded: split requests into chunks whose unique row count fits the pool
    size_t pos = 0;
    std::vector<int32_t> req;
    while (pos < n) {
        req.assign(rows + pos, rows + n);
        // find the largest prefix with <= n_slots unique rows
        std::unordered_map<int32_t, bool> seen;
        seen.reserve(std::min<size_t>(n - pos, n_slots * 2));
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
        ensure_chunk(req, 0, end - pos, dst + pos * (size_t) row_nelems);
        pos = end;
    }
}

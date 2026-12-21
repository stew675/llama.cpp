#pragma once

#include "ggml.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Unified row-granular PLE manager (wip/load-lazy-mode-unification).
//
// One manager object owns the on-demand rows of a TENSOR_READ_LAZY table.
//  * bounded (budget > 0): a fixed-size row store - open-addressed row index,
//    clock-LRU slots, persistent I/O workers, per-row readiness and a
//    background prefetch queue.  The budget is the total managed host pool
//    (row slots + index + worker scratch), rounded down to what fits.
//  * unbounded (budget == 0): no arena - rows are read through the selected
//    transport on demand.  The mapped/unbounded path is served by the model
//    mapping itself (qwen4exp's host gather), not by this object.
//
// The transport follows --load-mode: buffered pread through the page cache for
// mmap/buffered/none/auto, or unbuffered O_DIRECT / Win32 FILE_FLAG_NO_BUFFERING
// for dio.  The bounded cap limits the managed row pool; a page-cache copy is
// accepted when the chosen load mode uses it (use --load-mode dio for a hard
// read bound).  require_direct is an explicit caller request, not implied by
// a bounded budget.
struct llama_lazy_reader {
    enum class transport {
        buffered,
        direct,
    };

    struct config {
        std::string      path;        // model shard path (preferred: lets the reader open its own handles)
        int              fd = -1;     // optional owned fd (POSIX tests); used when path is empty
        size_t           data_offs = 0;
        size_t           row_bytes = 0;
        uint64_t         n_rows = 0;
        enum ggml_type   type = GGML_TYPE_F32;
        int64_t          row_nelems = 0;
        size_t           budget = 0;  // 0 = unbounded, > 0 = total managed pool bytes
        int              n_threads = 4; // env LLAMA_LAZY_IO_THREADS overrides
        transport        tr = transport::buffered;
        bool             require_direct = false; // bounded store: fail (ready()==false) rather than fall back
    };

    explicit llama_lazy_reader(const config & cfg);
    ~llama_lazy_reader();

    llama_lazy_reader(const llama_lazy_reader &) = delete;
    llama_lazy_reader & operator=(const llama_lazy_reader &) = delete;

    // False when the requested transport could not be opened (e.g. a bounded
    // store whose unbuffered handle was refused).  The caller declines the cap
    // and falls back to unbounded on.
    bool ready() const { return is_ready; }
    bool unbuffered() const { return direct; }
    bool bounded() const { return !arena.empty(); }
    bool pinned() const { return pool_pinned; }
    size_t budget() const { return budget_bytes; }
    size_t sector_align() const { return align_bytes; }
    size_t n_slots_total() const { return n_slots; }

    // Dequantize rows[] (n entries) into dst, laid out as dst[j*row_nelems + d].
    void gather(const int32_t * rows, size_t n, float * dst);

    // Queue cold rows in the background (token order is preserved by the
    // caller; the store does not sort).  low_priority jobs (lookahead/advisory
    // prefetch) are served after normal jobs (the batch about to be gathered)
    // so a next-chunk lookahead cannot stall the current gather behind its
    // own FIFO backlog.  Unbounded stores have no arena and therefore no
    // prefetch.
    void prefetch(const int32_t * rows, size_t n, bool low_priority = false);

    // counters
    uint64_t hits()             const { return n_hits.load(); }
    uint64_t misses()           const { return n_misses.load(); }
    uint64_t bytes_read()       const { return n_bytes_read.load(); }
    uint64_t prefetched()       const { return n_prefetched.load(); }
    uint64_t prefetch_dropped() const { return n_prefetch_dropped.load(); }
    uint64_t evictions()        const { return n_evictions.load(); }
    uint64_t fallbacks()        const { return n_fallbacks.load(); }

private:
    void read_row(int worker, uint64_t row, uint8_t * dst, uint8_t * scratch_override = nullptr);
    void worker_loop(int worker);
    void shutdown();

    // bounded-store helpers (call with mtx held)
    int32_t  find_slot(uint64_t row) const;
    void     insert_slot(uint64_t row, uint32_t slot);
    int32_t  alloc_slot(bool allow_wait, std::unique_lock<std::mutex> * lk);
    void     enqueue_job(uint64_t row, uint32_t slot, bool low_priority = false);
    void     ensure_chunk(const std::vector<int32_t> & rows, size_t pos, size_t end, float * dst);

    const config cfg;
    const size_t data_offs;
    const size_t row_bytes;
    const uint64_t n_rows;
    const ggml_to_float_t to_float;
    const int64_t row_nelems;
    const size_t row_stride;
    bool         direct;

    bool   is_ready = false;
    bool   pool_pinned = false;
    size_t align_bytes = 1;
    size_t read_buf_size = 0;
    size_t budget_bytes = 0;

    // POSIX handles
    int fd_buf = -1;
    int fd_dio = -1;
    // Windows handles (one per worker; worker 0 is also the unbounded reader)
    std::vector<void *> win_handles;
    std::vector<void *> win_fallback_handles;
    void win_close_handles();

    // bounded store state
    size_t   n_slots = 0;
    size_t   hash_cap = 0;
    std::vector<uint8_t> arena;
    std::vector<uint64_t> slot_row;   // UINT64_MAX = free
    std::vector<uint8_t>  slot_ref;
    std::vector<uint8_t>  slot_state; // 0 free, 1 loading, 2 ready
    std::vector<uint32_t> slot_pin;
    std::vector<uint64_t> hash_row;
    std::vector<uint32_t> hash_slot;  // slot + 1, 0 = empty
    size_t clock = 0;

    // I/O worker pool
    struct job { uint64_t row; uint32_t slot; };
    std::vector<std::thread> workers;
    std::vector<job> job_queue;
    std::vector<job> job_queue_low;
    size_t job_head = 0;
    size_t job_head_low = 0;
    bool stop_workers = false;
    // gather wait bookkeeping: wake the gather only when its last pinned slot completes
    bool   gather_wait_active = false;
    size_t gather_wait_remaining = 0;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::mutex mtx;
    std::mutex gather_mtx; // serialises gathers (multi-context safe)
    int n_threads = 1;
    std::vector<void *> worker_bufs;

    // stats
    std::atomic<uint64_t> n_hits{0}, n_misses{0}, n_bytes_read{0};
    std::atomic<uint64_t> n_prefetched{0}, n_prefetch_dropped{0}, n_evictions{0}, n_fallbacks{0};
};

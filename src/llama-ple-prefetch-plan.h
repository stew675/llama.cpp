#pragma once

// Standalone, platform-independent C++17 planner for host-resident PLE table
// page prefetch deduplication and contiguous range coalescing.
//
// Design goals:
//   - Zero OS/platform headers or macros: unit-testable on any host.
//   - 64-bit overflow-safe arithmetic for >4 GiB tensors and high addresses.
//   - Two-phase plan (read-only lookup) -> OS prefetch -> commit (epoch-checked):
//       * Transient OS failures never poison the bitmap; subsequent batches retry.
//       * Full-table resets increment an epoch under std::mutex so plan/reset/commit
//         are serialized with no half-cleared window or stale-epoch commit.
//   - Supports LLAMA_PLE_ADVISE_ONCE=0 fallback (bitmap disabled).
//   - Unified page-unit stats for LLAMA_PLE_DEBUG=1 and LLAMA_PLE_CENSUS=1.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

struct llama_ple_page_range {
    uint64_t offset = 0; // page-aligned byte offset from aligned_base
    uint64_t length = 0; // non-zero multiple of page_size
};

struct llama_ple_prefetch_config {
    uint64_t base_addr     = 0;    // raw tensor data pointer as integer
    uint64_t table_bytes   = 0;    // total byte size of the tensor table
    uint64_t n_table_rows  = 0;    // number of rows in the table (ne[1])
    uint64_t row_bytes     = 0;    // bytes per row (ggml_row_size)
    uint64_t row_stride    = 0;    // byte stride between rows (nb[1]); 0 => row_bytes
    uint64_t page_size     = 4096; // OS page size (must be power of two >= 1)
    size_t   min_rows_once = 4096; // advise-once threshold (aligns with Linux)
    bool     advise_once   = true; // LLAMA_PLE_ADVISE_ONCE != 0 (false = kill-switch)
    bool     force_reset   = false;// reset bitmap before planning (reclaim/pressure)
};

struct llama_ple_prefetch_plan_stats {
    uint64_t input_rows               = 0; // total row indices passed in
    uint64_t valid_rows               = 0; // rows passing bounds & overflow checks
    uint64_t invalid_rows             = 0; // negative, out-of-range, or overflowing rows
    uint64_t pages_touched            = 0; // total (row, page) visits across valid rows
    uint64_t unique_batch_pages       = 0; // distinct pages emitted for this batch (== pages_fresh)
    uint64_t pages_fresh              = 0; // distinct pages not yet marked in bitmap
    uint64_t pages_skipped_bitmap     = 0; // distinct pages suppressed by cross-batch bitmap
    uint64_t pages_deduped_intrabatch = 0; // redundant (row, page) visits within this batch
    uint64_t pages_skipped            = 0; // pages_skipped_bitmap + pages_deduped_intrabatch
    uint64_t merged_ranges            = 0; // coalesced contiguous ranges in out_plan.ranges
    uint64_t plan_epoch               = 0; // bitmap epoch captured while holding state mutex
    bool     bitmap_reset             = false;
    bool     used_bitmap              = false;
};

struct llama_ple_prefetch_plan {
    std::vector<llama_ple_page_range> ranges;        // sorted, disjoint, page-aligned byte ranges
    std::vector<uint64_t>             planned_pages; // sorted distinct fresh page indices to commit on OS success
    uint64_t                          epoch = 0;     // bitmap epoch captured during plan()
    llama_ple_prefetch_plan_stats     stats{};
};

// Result of submitting a batch of memory ranges to the host OS prefetch API.
struct llama_ple_prefetch_submit_result {
    bool     ok              = false; // true if OS accepted (or request was empty)
    uint64_t os_calls        = 0;     // OS prefetch calls that succeeded
    uint64_t submitted_pages = 0;     // distinct OS pages actually submitted and accepted
};

// Unified page-unit census counters matching llama_model_qwen4exp's fields:
//   - advise_calls   : distinct OS pages actually submitted and accepted
//   - advise_skipped : distinct OS pages skipped by cross-batch bitmap (never intra-batch dedup)
//   - advise_resets  : full-table bitmap resets performed
struct llama_ple_census_counters {
    uint64_t advise_calls   = 0;
    uint64_t advise_skipped = 0;
    uint64_t advise_resets  = 0;
    uint64_t os_calls       = 0;
};

// Default safety cap on bitmap allocation: 16M * 8 bytes = 128 MiB bitmap,
// covering up to 1G pages (~4 TiB at 4 KiB pages).
inline constexpr size_t LLAMA_PLE_DEFAULT_MAX_BITMAP_WORDS = 16u * 1024u * 1024u;

inline bool llama_ple_is_pow2(uint64_t v) {
    return v != 0 && (v & (v - 1u)) == 0;
}

inline bool llama_ple_checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool llama_ple_checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (b != 0 && a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

// Compute the page-aligned span [aligned_base, aligned_base + n_pages * page_size)
// covering [base_addr, base_addr + table_bytes). Returns false on invalid config
// or 64-bit overflow.
inline bool llama_ple_compute_page_span(
        const llama_ple_prefetch_config & cfg,
        uint64_t &                        aligned_base,
        uint64_t &                        n_pages) {
    aligned_base = 0;
    n_pages      = 0;
    if (!llama_ple_is_pow2(cfg.page_size) || cfg.table_bytes == 0 || cfg.row_bytes == 0) {
        return false;
    }
    const uint64_t mask = ~(cfg.page_size - 1u);
    aligned_base = cfg.base_addr & mask;
    const uint64_t lead = cfg.base_addr - aligned_base;
    uint64_t total = 0;
    if (!llama_ple_checked_add_u64(lead, cfg.table_bytes, total)) {
        return false;
    }
    // Overflow-safe ceil(total / page_size) for total >= 1.
    const uint64_t pages = (total - 1u) / cfg.page_size + 1u;
    uint64_t span_bytes = 0;
    if (!llama_ple_checked_mul_u64(pages, cfg.page_size, span_bytes)) {
        return false;
    }
    uint64_t span_end = 0;
    if (!llama_ple_checked_add_u64(aligned_base, span_bytes, span_end)) {
        return false;
    }
    n_pages = pages;
    return true;
}

// Pure heuristic for Windows physical memory pressure: returns true when memory
// cannot be determined, load >= 92%, or free physical RAM drops below min(4 GiB, 10%).
inline bool llama_ple_win_memory_pressure(
        uint64_t avail_phys_bytes,
        uint64_t total_phys_bytes,
        uint32_t memory_load_pct) {
    if (total_phys_bytes == 0) {
        return true;
    }
    constexpr uint64_t kFourGiB = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    const uint64_t ten_pct      = total_phys_bytes / 10ULL;
    const uint64_t floor_bytes  = std::min<uint64_t>(kFourGiB, ten_pct);
    return memory_load_pct >= 92u || avail_phys_bytes < floor_bytes;
}

// Compute number of 64-bit atomic words needed for n_pages, respecting max_words.
// Returns 0 if n_pages == 0 or exceeds max_words * 64.
inline size_t llama_ple_bitmap_words_for_pages(
        uint64_t n_pages,
        size_t   max_words = LLAMA_PLE_DEFAULT_MAX_BITMAP_WORDS) {
    if (n_pages == 0 || max_words == 0) {
        return 0;
    }
    const uint64_t words = (n_pages - 1u) / 64u + 1u;
    if (words > static_cast<uint64_t>(max_words)) {
        return 0;
    }
    return static_cast<size_t>(words);
}

// Per-table concurrency coordinator serializing full-table reset, read-only
// plan lookup, and epoch-checked commit. Only touched once per prompt-sized
// ubatch, so lock contention is negligible compared to gather / OS prefetch.
struct llama_ple_bitmap_state {
    std::mutex mtx;
    uint64_t   epoch = 0; // incremented inside mtx on every full-table reset

    uint64_t current_epoch() {
        std::lock_guard<std::mutex> lock(mtx);
        return epoch;
    }
};

// Optional owning wrapper around the page bitmap plus its epoch/mutex state.
class llama_ple_page_bitmap {
public:
    llama_ple_page_bitmap() = default;

    bool init(uint64_t n_pages, size_t max_words = LLAMA_PLE_DEFAULT_MAX_BITMAP_WORDS) {
        std::lock_guard<std::mutex> lock(ple_state_.mtx);
        const size_t need = llama_ple_bitmap_words_for_pages(n_pages, max_words);
        if (need == 0) {
            words_.reset();
            n_words_ = 0;
            n_pages_ = 0;
            return false;
        }
        std::unique_ptr<std::atomic<uint64_t>[]> buf(new (std::nothrow) std::atomic<uint64_t>[need]());
        if (!buf) {
            words_.reset();
            n_words_ = 0;
            n_pages_ = 0;
            return false;
        }
        words_   = std::move(buf);
        n_words_ = need;
        n_pages_ = n_pages;
        ple_state_.epoch = 0;
        return true;
    }

    void reset() {
        std::lock_guard<std::mutex> lock(ple_state_.mtx);
        for (size_t w = 0; w < n_words_; ++w) {
            words_[w].store(0, std::memory_order_relaxed);
        }
        ++ple_state_.epoch;
    }

    bool valid() const { return words_ != nullptr && n_words_ > 0 && n_pages_ > 0; }
    std::atomic<uint64_t> * data() const { return words_.get(); }
    size_t word_count() const { return n_words_; }
    uint64_t page_count() const { return n_pages_; }
    llama_ple_bitmap_state & state() { return ple_state_; }

private:
    std::unique_ptr<std::atomic<uint64_t>[]> words_;
    size_t                 n_words_ = 0;
    uint64_t               n_pages_ = 0;
    llama_ple_bitmap_state ple_state_;
};

// Atomically reset the bitmap table and advance the epoch under state.mtx.
inline bool llama_ple_reset_bitmap(
        llama_ple_bitmap_state & state,
        std::atomic<uint64_t> *  bitmap_words,
        size_t                   bitmap_n_words) {
    std::lock_guard<std::mutex> lock(state.mtx);
    if (bitmap_words == nullptr || bitmap_n_words == 0) {
        return false;
    }
    for (size_t w = 0; w < bitmap_n_words; ++w) {
        bitmap_words[w].store(0, std::memory_order_relaxed);
    }
    ++state.epoch;
    return true;
}

// Phase 1 (read-only lookup): build a sorted, deduplicated, coalesced prefetch
// plan WITHOUT setting any bitmap bits.
//
// When use_bitmap is true:
//   - Acquires state->mtx across optional force_reset, epoch snapshot, and all
//     bitmap reads, eliminating half-cleared reset windows completely.
//   - Call llama_ple_commit_prefetch_plan() ONLY after the OS prefetch succeeds.
//
// Invariants on out_plan.stats:
//   - valid_rows + invalid_rows == input_rows
//   - pages_touched == pages_fresh + pages_skipped
//   - pages_skipped == pages_skipped_bitmap + pages_deduped_intrabatch
//   - pages_fresh == unique_batch_pages == out_plan.planned_pages.size()
//   - merged_ranges == out_plan.ranges.size()
//   - If !used_bitmap: pages_skipped_bitmap == 0
inline void llama_ple_plan_prefetch(
        const llama_ple_prefetch_config & cfg,
        const int32_t *                   rows,
        size_t                            n_rows,
        llama_ple_bitmap_state *          state,
        std::atomic<uint64_t> *           bitmap_words,
        size_t                            bitmap_n_words,
        llama_ple_prefetch_plan &         out_plan,
        std::vector<uint64_t> *           scratch_skipped = nullptr) {
    out_plan.ranges.clear();
    out_plan.planned_pages.clear();
    out_plan.epoch = 0;
    out_plan.stats = {};
    llama_ple_prefetch_plan_stats & stats = out_plan.stats;
    stats.input_rows = static_cast<uint64_t>(n_rows);

    if (rows == nullptr || n_rows == 0) {
        return;
    }

    uint64_t aligned_base = 0;
    uint64_t n_pages      = 0;
    if (!llama_ple_compute_page_span(cfg, aligned_base, n_pages)) {
        stats.invalid_rows = stats.input_rows;
        return;
    }

    const uint64_t lead           = cfg.base_addr - aligned_base;
    const uint64_t stride         = cfg.row_stride != 0 ? cfg.row_stride : cfg.row_bytes;
    const uint64_t need_words_u64 = (n_pages - 1u) / 64u + 1u;
    const bool bitmap_ok =
        state != nullptr &&
        bitmap_words != nullptr &&
        bitmap_n_words > 0 &&
        need_words_u64 <= static_cast<uint64_t>(bitmap_n_words);

    const bool use_bitmap =
        cfg.advise_once &&
        n_rows >= cfg.min_rows_once &&
        bitmap_ok;

    stats.used_bitmap = use_bitmap;

    std::vector<uint64_t> & pages = out_plan.planned_pages;
    std::vector<uint64_t> local_skipped;
    std::vector<uint64_t> & skipped = scratch_skipped != nullptr ? *scratch_skipped : local_skipped;
    skipped.clear();

    // Hold state->mtx across optional full-table reset, epoch capture, and
    // bitmap reads only; sorting and coalescing run lock-free below.
    {
        std::unique_lock<std::mutex> lock;
        if (use_bitmap) {
            lock = std::unique_lock<std::mutex>(state->mtx);
            if (cfg.force_reset) {
                for (size_t w = 0; w < bitmap_n_words; ++w) {
                    bitmap_words[w].store(0, std::memory_order_relaxed);
                }
                ++state->epoch;
                stats.bitmap_reset = true;
            }
            out_plan.epoch   = state->epoch;
            stats.plan_epoch = state->epoch;
        }

        bool has_prev_span = false;
        uint64_t prev_p0 = 0;
        uint64_t prev_p1 = 0;

        for (size_t i = 0; i < n_rows; ++i) {
            const int32_t r = rows[i];
            if (r < 0 || static_cast<uint64_t>(r) >= cfg.n_table_rows) {
                ++stats.invalid_rows;
                continue;
            }
            uint64_t ple_row_off = 0;
            uint64_t row_end = 0;
            uint64_t rel_beg = 0;
            uint64_t rel_end = 0;
            if (!llama_ple_checked_mul_u64(static_cast<uint64_t>(r), stride, ple_row_off) ||
                !llama_ple_checked_add_u64(ple_row_off, cfg.row_bytes, row_end) ||
                row_end > cfg.table_bytes ||
                !llama_ple_checked_add_u64(lead, ple_row_off, rel_beg) ||
                !llama_ple_checked_add_u64(lead, row_end, rel_end)) {
                ++stats.invalid_rows;
                continue;
            }
            const uint64_t p0 = rel_beg / cfg.page_size;
            const uint64_t p1 = (rel_end - 1u) / cfg.page_size;
            if (p1 >= n_pages) {
                ++stats.invalid_rows;
                continue;
            }
            ++stats.valid_rows;

            const uint64_t span_pages = p1 - p0 + 1u;
            stats.pages_touched += span_pages;

            // Fast skip for consecutive rows covering the exact same page span.
            if (has_prev_span && p0 >= prev_p0 && p1 <= prev_p1) {
                stats.pages_deduped_intrabatch += span_pages;
                continue;
            }
            has_prev_span = true;
            prev_p0 = p0;
            prev_p1 = p1;

            for (uint64_t p = p0; p <= p1; ++p) {
                if (use_bitmap) {
                    const size_t w = static_cast<size_t>(p >> 6);
                    const uint64_t bit = 1ULL << (p & 63u);
                    if ((bitmap_words[w].load(std::memory_order_relaxed) & bit) != 0) {
                        skipped.push_back(p);
                        continue;
                    }
                }
                pages.push_back(p);
            }
        }
    }

    if (!skipped.empty()) {
        std::sort(skipped.begin(), skipped.end());
        const size_t before_skip = skipped.size();
        skipped.erase(std::unique(skipped.begin(), skipped.end()), skipped.end());
        const size_t after_skip = skipped.size();
        stats.pages_skipped_bitmap      = static_cast<uint64_t>(after_skip);
        stats.pages_deduped_intrabatch += static_cast<uint64_t>(before_skip - after_skip);
    }

    if (!pages.empty()) {
        std::sort(pages.begin(), pages.end());
        const size_t before_unique = pages.size();
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        const size_t after_unique = pages.size();
        stats.pages_deduped_intrabatch += static_cast<uint64_t>(before_unique - after_unique);

        stats.unique_batch_pages = static_cast<uint64_t>(after_unique);
        stats.pages_fresh        = stats.unique_batch_pages;

        size_t idx = 0;
        while (idx < after_unique) {
            const uint64_t run_start = pages[idx];
            uint64_t run_end = run_start;
            ++idx;
            while (idx < after_unique && pages[idx] == run_end + 1u) {
                run_end = pages[idx];
                ++idx;
            }
            const uint64_t offset = run_start * cfg.page_size;
            const uint64_t length = (run_end - run_start + 1u) * cfg.page_size;
            out_plan.ranges.push_back({ offset, length });
        }
        stats.merged_ranges = static_cast<uint64_t>(out_plan.ranges.size());
    }

    stats.pages_skipped = stats.pages_skipped_bitmap + stats.pages_deduped_intrabatch;
}

// Phase 2 (commit after OS success): mark planned_pages in the bitmap ONLY if
// state.epoch still equals planned_epoch. Returns false if a reset occurred
// between plan() and commit() (or bitmap is invalid).
inline bool llama_ple_commit_prefetch_plan(
        llama_ple_bitmap_state &      state,
        std::atomic<uint64_t> *       bitmap_words,
        size_t                        bitmap_n_words,
        uint64_t                      planned_epoch,
        const std::vector<uint64_t> & planned_pages) {
    std::lock_guard<std::mutex> lock(state.mtx);
    if (bitmap_words == nullptr || bitmap_n_words == 0) {
        return false;
    }
    if (state.epoch != planned_epoch) {
        return false;
    }
    for (const uint64_t p : planned_pages) {
        const size_t w = static_cast<size_t>(p >> 6);
        if (w < bitmap_n_words) {
            const uint64_t bit = 1ULL << (p & 63u);
            bitmap_words[w].fetch_or(bit, std::memory_order_relaxed);
        }
    }
    return true;
}

// Record unified page-unit census deltas for a completed batch.
inline void llama_ple_census_record(
        llama_ple_census_counters &              census,
        const llama_ple_prefetch_plan_stats &    stats,
        const llama_ple_prefetch_submit_result & submit_res) {
    if (submit_res.ok) {
        census.advise_calls += submit_res.submitted_pages;
        census.os_calls     += submit_res.os_calls;
    }
    if (stats.used_bitmap) {
        census.advise_skipped += stats.pages_skipped_bitmap;
        if (stats.bitmap_reset) {
            census.advise_resets += 1;
        }
    }
}

// Full two-phase orchestrator shared by production and offline unit tests:
//   plan (read-only) -> submit_fn(ranges) -> commit iff submit_fn succeeded -> census.
// Returns true iff planned pages were committed (false when skipped/empty/OS failed/stale epoch).
template <typename SubmitFn>
inline bool llama_ple_execute_prefetch_plan(
        const llama_ple_prefetch_config &  cfg,
        const int32_t *                    rows,
        size_t                             n_rows,
        llama_ple_bitmap_state *           state,
        std::atomic<uint64_t> *            bitmap_words,
        size_t                             bitmap_n_words,
        SubmitFn &&                        submit_fn,
        llama_ple_prefetch_plan &          out_plan,
        llama_ple_prefetch_submit_result & out_submit,
        llama_ple_census_counters *        out_census = nullptr,
        std::vector<uint64_t> *            scratch_skipped = nullptr) {
    llama_ple_plan_prefetch(
            cfg, rows, n_rows, state, bitmap_words, bitmap_n_words, out_plan, scratch_skipped);
    out_submit = {};
    out_submit.ok = true;

    bool committed = false;
    if (!out_plan.ranges.empty()) {
        out_submit = submit_fn(out_plan.ranges);
        if (out_submit.ok && out_plan.stats.used_bitmap && state != nullptr && !out_plan.planned_pages.empty()) {
            committed = llama_ple_commit_prefetch_plan(
                    *state, bitmap_words, bitmap_n_words, out_plan.epoch, out_plan.planned_pages);
        }
    }
    if (out_census != nullptr) {
        llama_ple_census_record(*out_census, out_plan.stats, out_submit);
    }
    return committed;
}

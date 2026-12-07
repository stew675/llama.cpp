// Release-active offline unit test suite for llama-ple-prefetch-plan.h.
// Covers page deduplication, multi-page rows, adjacent/overlapping range merging,
// >4 GiB 64-bit offsets & overflow rejection, bitmap reset / cap / memory-pressure
// heuristic, LLAMA_PLE_ADVISE_ONCE=0 kill-switch fallback, bounds checking,
// multi-threaded concurrent safety, two-phase OS-failure retry (P2-1),
// atomic reset epoch boundary & concurrency (P2-2), unified census units across
// OFF / sub-threshold / cold / warm / reset (P2-3), and 8 deterministic
// --falsify-ple-* negative controls.

#include "llama-ple-prefetch-plan.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

static int g_checks = 0;
static int g_fails  = 0;

static void check_impl(bool cond, const char * expr, int line, const char * msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL line %d: %s (%s)\n", line, expr, msg);
    }
}

#define CHECK(cond, msg) check_impl((cond), #cond, __LINE__, (msg))

static void check_stats_invariants(
        const llama_ple_prefetch_plan & plan,
        uint64_t                        page_size,
        const char *                    tag) {
    const auto & s      = plan.stats;
    const auto & ranges = plan.ranges;
    CHECK(s.valid_rows + s.invalid_rows == s.input_rows, tag);
    CHECK(s.pages_touched == s.pages_fresh + s.pages_skipped, tag);
    CHECK(s.pages_skipped == s.pages_skipped_bitmap + s.pages_deduped_intrabatch, tag);
    CHECK(s.pages_fresh == s.unique_batch_pages, tag);
    CHECK(s.pages_fresh == static_cast<uint64_t>(plan.planned_pages.size()), tag);
    CHECK(s.merged_ranges == static_cast<uint64_t>(ranges.size()), tag);
    if (!s.used_bitmap) {
        CHECK(s.pages_skipped_bitmap == 0, tag);
    }
    for (size_t i = 0; i < ranges.size(); ++i) {
        CHECK(ranges[i].length > 0, tag);
        CHECK((ranges[i].offset % page_size) == 0, tag);
        CHECK((ranges[i].length % page_size) == 0, tag);
        if (i > 0) {
            const uint64_t prev_end = ranges[i - 1].offset + ranges[i - 1].length;
            CHECK(ranges[i].offset > prev_end, tag); // strictly separated & sorted
        }
    }
}

static llama_ple_prefetch_submit_result fake_submit_ok(
        const std::vector<llama_ple_page_range> & ranges,
        uint64_t                                  page_size) {
    if (ranges.empty()) {
        return { true, 0, 0 };
    }
    uint64_t pages = 0;
    for (const auto & r : ranges) {
        pages += r.length / page_size;
    }
    return { true, 1, pages };
}

static llama_ple_prefetch_submit_result fake_submit_fail(
        const std::vector<llama_ple_page_range> &) {
    return { false, 0, 0 };
}

static bool plan_and_commit_ok(
        const llama_ple_prefetch_config & cfg,
        const int32_t *                   rows,
        size_t                            n_rows,
        llama_ple_page_bitmap *           bm,
        llama_ple_prefetch_plan &         out_plan,
        std::vector<uint64_t> *           scratch_skipped = nullptr) {
    llama_ple_prefetch_submit_result sr{};
    return llama_ple_execute_prefetch_plan(
            cfg, rows, n_rows,
            bm ? &bm->state() : nullptr,
            bm ? bm->data() : nullptr,
            bm ? bm->word_count() : 0,
            [&](const std::vector<llama_ple_page_range> & ranges) {
                return fake_submit_ok(ranges, cfg.page_size);
            },
            out_plan, sr, nullptr, scratch_skipped);
}

// T1: Page deduplication within a batch and across repeat batches.
static void test_t1_page_dedup(bool falsify_no_dedup) {
    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000000100000000ULL;
    cfg.n_table_rows  = 1024;
    cfg.row_bytes     = 1024; // 4 rows per 4 KiB page
    cfg.row_stride    = 1024;
    cfg.table_bytes   = cfg.n_table_rows * cfg.row_bytes;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 4;
    cfg.advise_once   = true;

    uint64_t aligned_base = 0;
    uint64_t n_pages      = 0;
    CHECK(llama_ple_compute_page_span(cfg, aligned_base, n_pages), "T1 span ok");
    CHECK(aligned_base == cfg.base_addr, "T1 aligned_base exact");
    CHECK(n_pages == 256, "T1 n_pages == 256");

    llama_ple_page_bitmap bm;
    CHECK(bm.init(n_pages), "T1 bitmap init");

    // 8 rows hitting only pages 0 and 2 (with duplicates and consecutive hits).
    const std::vector<int32_t> batch1 = { 0, 1, 2, 3, 8, 9, 0, 8 };
    llama_ple_prefetch_plan p1;
    CHECK(plan_and_commit_ok(cfg, batch1.data(), batch1.size(), &bm, p1), "T1 batch1 committed");
    check_stats_invariants(p1, cfg.page_size, "T1 batch1 invariants");
    CHECK(p1.stats.used_bitmap, "T1 batch1 used bitmap");
    CHECK(p1.stats.pages_fresh == 2, "T1 batch1 emits 2 unique pages");
    CHECK(p1.stats.pages_skipped_bitmap == 0, "T1 batch1 cold bitmap skips 0");
    CHECK(p1.stats.pages_deduped_intrabatch == 6, "T1 batch1 intrabatch dedups 6");
    CHECK(p1.stats.merged_ranges == 2, "T1 batch1 emits 2 non-adjacent ranges (page 0 and page 2)");
    CHECK(p1.ranges[0].offset == 0 && p1.ranges[0].length == 4096, "T1 range0 is page 0");
    CHECK(p1.ranges[1].offset == 8192 && p1.ranges[1].length == 4096, "T1 range1 is page 2");

    // Repeat batch: with bitmap dedup enabled, zero fresh pages & zero ranges.
    llama_ple_prefetch_plan p2;
    (void) plan_and_commit_ok(cfg, batch1.data(), batch1.size(), falsify_no_dedup ? nullptr : &bm, p2);
    check_stats_invariants(p2, cfg.page_size, "T1 batch2 invariants");
    CHECK(p2.stats.pages_fresh == 0, "T1 repeat batch must emit 0 fresh pages");
    CHECK(p2.stats.pages_skipped_bitmap == 2, "T1 repeat batch skips 2 distinct bitmap pages");
    CHECK(p2.stats.pages_skipped == p2.stats.pages_touched, "T1 repeat batch skips all touched visits");
    CHECK(p2.ranges.empty(), "T1 repeat batch must emit 0 ranges");

    // Third batch introducing 1 new page (row 4 -> page 1), plus already-seen pages 0 & 2.
    const std::vector<int32_t> batch3 = { 0, 4, 8, 1 };
    llama_ple_prefetch_plan p3;
    CHECK(plan_and_commit_ok(cfg, batch3.data(), batch3.size(), &bm, p3), "T1 batch3 committed");
    check_stats_invariants(p3, cfg.page_size, "T1 batch3 invariants");
    CHECK(p3.stats.pages_fresh == 1, "T1 batch3 emits only page 1");
    CHECK(p3.stats.pages_skipped_bitmap == 2, "T1 batch3 skips pages 0 and 2");
    CHECK(p3.stats.merged_ranges == 1 && p3.ranges[0].offset == 4096 && p3.ranges[0].length == 4096, "T1 batch3 range is page 1");
}

// T2: Unaligned base address and multi-page rows spanning page boundaries.
static void test_t2_unaligned_and_multipage_rows() {
    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000000200000F00ULL; // +3840 bytes inside first page
    cfg.n_table_rows  = 16;
    cfg.row_bytes     = 5000; // spans 2 or 3 pages depending on offset
    cfg.row_stride    = 5120; // strided
    cfg.table_bytes   = (cfg.n_table_rows - 1) * cfg.row_stride + cfg.row_bytes;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 1;
    cfg.advise_once   = true;

    uint64_t aligned_base = 0;
    uint64_t n_pages      = 0;
    CHECK(llama_ple_compute_page_span(cfg, aligned_base, n_pages), "T2 span ok");
    CHECK(aligned_base == 0x0000000200000000ULL, "T2 aligned_base rounded down");

    // Row 0 covers [3840, 8840) => pages 0, 1, 2 (3 pages, 12288 bytes).
    const std::vector<int32_t> r0 = { 0 };
    llama_ple_prefetch_plan p;
    llama_ple_plan_prefetch(cfg, r0.data(), r0.size(), nullptr, nullptr, 0, p);
    check_stats_invariants(p, cfg.page_size, "T2 invariants");
    CHECK(p.stats.pages_fresh == 3, "T2 row 0 spans 3 pages");
    CHECK(p.stats.merged_ranges == 1, "T2 row 0 coalesces to 1 range");
    CHECK(p.ranges[0].offset == 0 && p.ranges[0].length == 12288, "T2 range covers [0, 12288)");
}

// T3: Adjacent and overlapping range sorting & coalescing.
static void test_t3_sort_and_merge(bool falsify_no_merge) {
    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000000300000000ULL;
    cfg.n_table_rows  = 100;
    cfg.row_bytes     = 4096;
    cfg.row_stride    = 4096;
    cfg.table_bytes   = cfg.n_table_rows * cfg.row_bytes;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 1;
    cfg.advise_once   = false;

    // Deliberately unsorted rows forming two runs: [2..5] and [10..12], plus duplicates.
    const std::vector<int32_t> rows = { 12, 4, 2, 10, 5, 3, 4, 11, 2, 12 };
    llama_ple_prefetch_plan p;
    llama_ple_plan_prefetch(cfg, rows.data(), rows.size(), nullptr, nullptr, 0, p);
    check_stats_invariants(p, cfg.page_size, "T3 invariants");
    if (falsify_no_merge) {
        // Inject unmerged fragmented output to verify the check fails deterministically.
        p.ranges.clear();
        for (uint64_t pg : { 2ULL, 3ULL, 4ULL, 5ULL, 10ULL, 11ULL, 12ULL }) {
            p.ranges.push_back({ pg * 4096ULL, 4096ULL });
        }
        p.stats.merged_ranges = static_cast<uint64_t>(p.ranges.size());
    }
    CHECK(p.stats.unique_batch_pages == 7, "T3 7 unique pages");
    CHECK(p.stats.merged_ranges == 2, "T3 coalesced into 2 sorted ranges");
    if (p.ranges.size() >= 2) {
        CHECK(p.ranges[0].offset == 2 * 4096ULL && p.ranges[0].length == 4 * 4096ULL, "T3 run 0 is [2..5]");
        CHECK(p.ranges[1].offset == 10 * 4096ULL && p.ranges[1].length == 3 * 4096ULL, "T3 run 1 is [10..12]");
    }
}

// T4: Large offsets >4 GiB (64-bit safety) & near-UINT64_MAX overflow rejection.
static void test_t4_large_64bit_offsets_and_overflow(bool falsify_32bit_trunc) {
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000010000000000ULL;
    cfg.row_bytes     = 4096;
    cfg.row_stride    = 4096;
    cfg.n_table_rows  = (12ULL * kGiB) / 4096ULL; // 3,145,728 rows (12 GiB table)
    cfg.table_bytes   = cfg.n_table_rows * cfg.row_bytes;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 1;
    cfg.advise_once   = false;

    const int32_t hi_row = static_cast<int32_t>((9ULL * kGiB) / 4096ULL); // offset = 9 GiB > 4 GiB
    const std::vector<int32_t> rows = { hi_row, hi_row + 1 };
    llama_ple_prefetch_plan p;
    llama_ple_plan_prefetch(cfg, rows.data(), rows.size(), nullptr, nullptr, 0, p);
    check_stats_invariants(p, cfg.page_size, "T4 invariants");
    CHECK(p.stats.merged_ranges == 1, "T4 single merged range at >4 GiB");
    uint64_t observed_offset = p.ranges.empty() ? 0 : p.ranges[0].offset;
    if (falsify_32bit_trunc) {
        observed_offset = static_cast<uint64_t>(static_cast<uint32_t>(observed_offset));
    }
    CHECK(observed_offset == 9ULL * kGiB, "T4 64-bit offset preserved without 32-bit truncation");
    CHECK(p.ranges.size() == 1 && p.ranges[0].length == 8192ULL, "T4 merged length is 8192 bytes");

    // Near-UINT64_MAX base + table_bytes must fail span computation cleanly without wraparound.
    llama_ple_prefetch_config ovf = cfg;
    ovf.base_addr   = std::numeric_limits<uint64_t>::max() - 2048ULL;
    ovf.table_bytes = 8192ULL;
    uint64_t ab = 0, np = 0;
    CHECK(!llama_ple_compute_page_span(ovf, ab, np), "T4 overflow span rejected");
    llama_ple_prefetch_plan p_ovf;
    llama_ple_plan_prefetch(ovf, rows.data(), rows.size(), nullptr, nullptr, 0, p_ovf);
    CHECK(p_ovf.stats.invalid_rows == rows.size() && p_ovf.ranges.empty(), "T4 overflow plan rejects all rows");
}

// T5: Bitmap reset on force_reset=true & Windows memory-pressure heuristic.
static void test_t5_bitmap_reset_and_pressure(bool falsify_no_reset) {
    CHECK(llama_ple_win_memory_pressure(0, 0, 0), "T5 unknown total -> pressure");
    CHECK(llama_ple_win_memory_pressure(30ULL << 30, 64ULL << 30, 92u), "T5 load >= 92% -> pressure");
    CHECK(llama_ple_win_memory_pressure(3ULL << 30, 64ULL << 30, 50u), "T5 avail < 4 GiB -> pressure");
    CHECK(!llama_ple_win_memory_pressure(20ULL << 30, 64ULL << 30, 65u), "T5 20/64 GiB @ 65% -> healthy");
    CHECK(llama_ple_win_memory_pressure(1ULL << 30, 16ULL << 30, 70u), "T5 1/16 GiB (<10%) -> pressure");
    CHECK(!llama_ple_win_memory_pressure(2ULL << 30, 16ULL << 30, 70u), "T5 2/16 GiB (>=10%) -> healthy");

    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000000400000000ULL;
    cfg.n_table_rows  = 128;
    cfg.row_bytes     = 4096;
    cfg.row_stride    = 4096;
    cfg.table_bytes   = cfg.n_table_rows * cfg.row_bytes;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 2;
    cfg.advise_once   = true;

    llama_ple_page_bitmap bm;
    CHECK(bm.init(128), "T5 bitmap init");
    const std::vector<int32_t> rows = { 1, 2, 5 };

    llama_ple_prefetch_plan p1, p2, p3;
    CHECK(plan_and_commit_ok(cfg, rows.data(), rows.size(), &bm, p1), "T5 initial commit");
    CHECK(p1.stats.pages_fresh == 3 && p1.epoch == 0, "T5 initial batch emits 3 pages in epoch 0");

    (void) plan_and_commit_ok(cfg, rows.data(), rows.size(), &bm, p2);
    CHECK(p2.stats.pages_fresh == 0 && p2.stats.pages_skipped_bitmap == 3, "T5 warm batch emits 0 pages");

    cfg.force_reset = !falsify_no_reset;
    CHECK(plan_and_commit_ok(cfg, rows.data(), rows.size(), &bm, p3), "T5 reset commit");
    check_stats_invariants(p3, cfg.page_size, "T5 reset invariants");
    CHECK(p3.stats.bitmap_reset, "T5 bitmap_reset flag set");
    CHECK(p3.epoch == 1, "T5 reset advances epoch to 1");
    CHECK(p3.stats.pages_fresh == 3, "T5 after reset re-emits all 3 pages");
}

// T6: Bitmap allocation cap and undersized external bitmap fallback.
static void test_t6_bitmap_cap_and_fallback() {
    CHECK(llama_ple_bitmap_words_for_pages(0) == 0, "T6 zero pages -> 0 words");
    CHECK(llama_ple_bitmap_words_for_pages(64, 1) == 1, "T6 64 pages fits 1 word");
    CHECK(llama_ple_bitmap_words_for_pages(65, 1) == 0, "T6 65 pages exceeds cap of 1 word");

    llama_ple_page_bitmap tiny;
    CHECK(tiny.init(64, 1), "T6 tiny init ok");
    CHECK(!tiny.init(65, 1), "T6 capped init returns false");
    CHECK(!tiny.valid(), "T6 failed init leaves bitmap invalid");

    // External bitmap too small for 128 pages -> cleanly disables bitmap, still dedups intra-batch.
    llama_ple_bitmap_state ext_state;
    std::atomic<uint64_t> one_word[1]{};
    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000000500000000ULL;
    cfg.n_table_rows  = 128;
    cfg.row_bytes     = 4096;
    cfg.row_stride    = 4096;
    cfg.table_bytes   = cfg.n_table_rows * cfg.row_bytes;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 1;
    cfg.advise_once   = true;

    const std::vector<int32_t> rows = { 10, 10, 11 };
    llama_ple_prefetch_plan p;
    llama_ple_plan_prefetch(cfg, rows.data(), rows.size(), &ext_state, one_word, 1, p);
    check_stats_invariants(p, cfg.page_size, "T6 fallback invariants");
    CHECK(!p.stats.used_bitmap, "T6 undersized bitmap disabled cleanly");
    CHECK(p.stats.pages_fresh == 2 && p.stats.merged_ranges == 1, "T6 still dedups & merges intra-batch");
    CHECK(p.stats.pages_skipped_bitmap == 0 && p.stats.pages_deduped_intrabatch == 1,
          "T6 intra-batch dup not counted as bitmap skip");
}

// T7: LLAMA_PLE_ADVISE_ONCE=0 kill-switch and sub-threshold decode batch.
static void test_t7_killswitch_and_decode_threshold(bool falsify_ignore_killswitch) {
    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000000600000000ULL;
    cfg.n_table_rows  = 64;
    cfg.row_bytes     = 4096;
    cfg.row_stride    = 4096;
    cfg.table_bytes   = cfg.n_table_rows * cfg.row_bytes;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 4;
    cfg.advise_once   = true;

    llama_ple_page_bitmap bm;
    CHECK(bm.init(64), "T7 bitmap init");
    const std::vector<int32_t> rows = { 3, 4, 5, 6 };
    llama_ple_prefetch_plan p1, p2, p3;

    CHECK(plan_and_commit_ok(cfg, rows.data(), rows.size(), &bm, p1), "T7 initial commit");
    CHECK(p1.stats.used_bitmap && p1.stats.pages_fresh == 4, "T7 initial batch marks bitmap");

    // Kill-switch OFF (LLAMA_PLE_ADVISE_ONCE=0): must NOT suppress previously marked pages.
    cfg.advise_once = falsify_ignore_killswitch ? true : false;
    (void) plan_and_commit_ok(cfg, rows.data(), rows.size(), &bm, p2);
    check_stats_invariants(p2, cfg.page_size, "T7 kill-switch invariants");
    CHECK(!p2.stats.used_bitmap, "T7 kill-switch disables bitmap");
    CHECK(p2.stats.pages_fresh == 4 && p2.stats.merged_ranges == 1, "T7 kill-switch re-emits all 4 pages");

    // Re-enable advise_once, but send a decode-sized batch (< min_rows_once): bitmap stays inert.
    cfg.advise_once = true;
    const std::vector<int32_t> dec_rows = { 3, 4 };
    (void) plan_and_commit_ok(cfg, dec_rows.data(), dec_rows.size(), &bm, p3);
    check_stats_invariants(p3, cfg.page_size, "T7 decode invariants");
    CHECK(!p3.stats.used_bitmap && p3.stats.pages_fresh == 2 && p3.stats.pages_skipped_bitmap == 0,
          "T7 decode batch bypasses bitmap");
}

// T8: Invalid bounds, negative row ids, non-pow2 page size, and stride overflow.
static void test_t8_bounds_and_invalid_inputs(bool falsify_bad_bounds) {
    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000000700000000ULL;
    cfg.n_table_rows  = 16;
    cfg.row_bytes     = 4096;
    cfg.row_stride    = 4096;
    cfg.table_bytes   = cfg.n_table_rows * cfg.row_bytes;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 1;
    cfg.advise_once   = false;

    const std::vector<int32_t> rows = { -1, 0, 16, 1000, 15, std::numeric_limits<int32_t>::min() };
    llama_ple_prefetch_plan p;
    llama_ple_plan_prefetch(cfg, rows.data(), rows.size(), nullptr, nullptr, 0, p);
    check_stats_invariants(p, cfg.page_size, "T8 invariants");
    if (falsify_bad_bounds) {
        p.stats.invalid_rows = 0;
    }
    CHECK(p.stats.valid_rows == 2 && p.stats.invalid_rows == 4, "T8 rejects 4 invalid rows");
    CHECK(p.stats.pages_fresh == 2, "T8 emits only rows 0 and 15");

    // Non-power-of-two page size rejected.
    llama_ple_prefetch_config bad_pg = cfg;
    bad_pg.page_size = 3000;
    llama_ple_prefetch_plan p_bad;
    llama_ple_plan_prefetch(bad_pg, rows.data(), rows.size(), nullptr, nullptr, 0, p_bad);
    CHECK(p_bad.stats.valid_rows == 0 && p_bad.stats.invalid_rows == rows.size() && p_bad.ranges.empty(),
          "T8 non-pow2 page size rejected");
}

// T9: Multi-threaded concurrent two-phase plan/commit over shared bitmap.
// Because plan() is read-only (no eager fetch_or before OS call), concurrent
// cold threads may redundantly prefetch the same page (claims >= 1), and once
// all threads commit, a repeat batch must skip every single page.
static void test_t9_multithread_concurrency() {
    constexpr uint64_t kPages = 16384;
    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000000800000000ULL;
    cfg.n_table_rows  = kPages;
    cfg.row_bytes     = 4096;
    cfg.row_stride    = 4096;
    cfg.table_bytes   = kPages * 4096ULL;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 1;
    cfg.advise_once   = true;

    llama_ple_page_bitmap bm;
    CHECK(bm.init(kPages), "T9 bitmap init");

    constexpr int kThreads = 8;
    std::vector<int32_t> all_rows(kPages);
    for (uint64_t i = 0; i < kPages; ++i) {
        all_rows[static_cast<size_t>(i)] = static_cast<int32_t>((i * 40503ULL) % kPages);
    }

    std::atomic<uint64_t> bad_invariants{0};
    std::vector<std::atomic<uint32_t>> claims(kPages);
    for (auto & c : claims) {
        c.store(0, std::memory_order_relaxed);
    }

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            std::vector<int32_t> rows;
            rows.reserve(kPages);
            for (uint64_t i = 0; i < kPages; ++i) {
                rows.push_back(all_rows[(static_cast<size_t>(i) + static_cast<size_t>(t) * 2049u) % kPages]);
            }
            llama_ple_prefetch_plan p;
            std::vector<uint64_t> scratch_skip;
            (void) plan_and_commit_ok(cfg, rows.data(), rows.size(), &bm, p, &scratch_skip);
            const auto & s = p.stats;
            if (s.pages_touched != s.pages_fresh + s.pages_skipped ||
                s.pages_skipped != s.pages_skipped_bitmap + s.pages_deduped_intrabatch ||
                s.pages_fresh != s.unique_batch_pages ||
                s.merged_ranges != static_cast<uint64_t>(p.ranges.size())) {
                bad_invariants.fetch_add(1, std::memory_order_relaxed);
            }
            for (const auto & r : p.ranges) {
                const uint64_t p0 = r.offset / cfg.page_size;
                const uint64_t cnt = r.length / cfg.page_size;
                for (uint64_t pg = p0; pg < p0 + cnt; ++pg) {
                    claims[static_cast<size_t>(pg)].fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto & w : workers) {
        w.join();
    }

    CHECK(bad_invariants.load() == 0, "T9 all thread stats invariants hold");
    uint64_t missed = 0;
    for (uint64_t pg = 0; pg < kPages; ++pg) {
        if (claims[static_cast<size_t>(pg)].load() < 1u) {
            ++missed;
        }
    }
    CHECK(missed == 0, "T9 every page prefetched at least once across 8 concurrent threads");

    // Follow-up batch after all commits must skip every single page.
    llama_ple_prefetch_plan p_warm;
    (void) plan_and_commit_ok(cfg, all_rows.data(), all_rows.size(), &bm, p_warm);
    check_stats_invariants(p_warm, cfg.page_size, "T9 warm invariants");
    CHECK(p_warm.stats.pages_fresh == 0 && p_warm.stats.pages_skipped_bitmap == kPages,
          "T9 post-commit warm batch skips all pages");
}

// T10: Realistic 65k-row ubatch simulation (cold batch coalesced, warm batch zero ranges).
static void test_t10_realistic_65k_ubatch() {
    constexpr uint64_t kRows = 200000;
    constexpr uint64_t kRowBytes = 1024;
    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000020000000000ULL;
    cfg.n_table_rows  = kRows;
    cfg.row_bytes     = kRowBytes;
    cfg.row_stride    = kRowBytes;
    cfg.table_bytes   = kRows * kRowBytes;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 4096;
    cfg.advise_once   = true;

    uint64_t aligned_base = 0, n_pages = 0;
    CHECK(llama_ple_compute_page_span(cfg, aligned_base, n_pages), "T10 span ok");
    llama_ple_page_bitmap bm;
    CHECK(bm.init(n_pages), "T10 bitmap init");

    constexpr size_t kBatch = 65536;
    std::vector<int32_t> batch(kBatch);
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < kBatch; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        batch[i] = static_cast<int32_t>((rng >> 32) % 32768u);
    }

    std::vector<uint64_t> scratch_skip;
    llama_ple_prefetch_plan p1, p2;
    CHECK(plan_and_commit_ok(cfg, batch.data(), batch.size(), &bm, p1, &scratch_skip), "T10 cold commit");
    check_stats_invariants(p1, cfg.page_size, "T10 cold ubatch invariants");
    CHECK(p1.stats.merged_ranges < p1.stats.pages_fresh, "T10 coalescing reduces range count below fresh pages");
    CHECK(p1.stats.pages_fresh <= 8192, "T10 bounded to distinct pages in active row working set");
    CHECK(p1.stats.pages_skipped_bitmap == 0, "T10 cold ubatch skips 0 bitmap pages");

    (void) plan_and_commit_ok(cfg, batch.data(), batch.size(), &bm, p2, &scratch_skip);
    check_stats_invariants(p2, cfg.page_size, "T10 warm ubatch invariants");
    CHECK(p2.stats.pages_fresh == 0 && p2.stats.merged_ranges == 0, "T10 warm ubatch emits 0 fresh pages and 0 ranges");
    CHECK(p2.stats.pages_skipped == kBatch, "T10 warm ubatch skips all 65536 touched page visits");
    CHECK(p2.stats.pages_skipped_bitmap == p1.stats.pages_fresh,
          "T10 warm ubatch bitmap-skipped distinct pages equals cold fresh pages");
}

// T11 (P2-1): Transient OS failure MUST NOT poison bitmap:
//   fail -> retry same batch -> success -> subsequent batch suppressed.
static void test_t11_os_failure_no_poison(bool falsify_poison_on_fail) {
    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000030000000000ULL;
    cfg.n_table_rows  = 128;
    cfg.row_bytes     = 1024;
    cfg.row_stride    = 1024;
    cfg.table_bytes   = cfg.n_table_rows * cfg.row_bytes;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 4;
    cfg.advise_once   = true;

    llama_ple_page_bitmap bm;
    CHECK(bm.init(32), "T11 bitmap init");
    const std::vector<int32_t> batch = { 0, 1, 8, 9 }; // pages 0 and 2

    // Step 1: OS call fails (API unavailable or PrefetchVirtualMemory returns FALSE).
    llama_ple_prefetch_plan p_fail;
    llama_ple_prefetch_submit_result sr_fail{};
    llama_ple_census_counters census{};
    int calls_step1 = 0;
    const bool committed1 = llama_ple_execute_prefetch_plan(
            cfg, batch.data(), batch.size(),
            &bm.state(), bm.data(), bm.word_count(),
            [&](const std::vector<llama_ple_page_range> & ranges) {
                ++calls_step1;
                return fake_submit_fail(ranges);
            },
            p_fail, sr_fail, &census);
    if (falsify_poison_on_fail) {
        // Simulate legacy eager fetch_or poisoning the bitmap despite OS failure.
        (void) llama_ple_commit_prefetch_plan(bm.state(), bm.data(), bm.word_count(), p_fail.epoch, p_fail.planned_pages);
    }
    check_stats_invariants(p_fail, cfg.page_size, "T11 fail invariants");
    CHECK(calls_step1 == 1, "T11 step1 attempted OS submit once");
    CHECK(!sr_fail.ok && !committed1, "T11 step1 failed and did not commit");
    CHECK(census.advise_calls == 0 && census.os_calls == 0 && census.advise_skipped == 0,
          "T11 step1 OS failure does not inflate census");

    // Step 2: Retry exact same batch - OS now succeeds; pages 0 and 2 MUST be retried.
    llama_ple_prefetch_plan p_retry;
    llama_ple_prefetch_submit_result sr_retry{};
    int calls_step2 = 0;
    const bool committed2 = llama_ple_execute_prefetch_plan(
            cfg, batch.data(), batch.size(),
            &bm.state(), bm.data(), bm.word_count(),
            [&](const std::vector<llama_ple_page_range> & ranges) {
                ++calls_step2;
                return fake_submit_ok(ranges, cfg.page_size);
            },
            p_retry, sr_retry, &census);
    check_stats_invariants(p_retry, cfg.page_size, "T11 retry invariants");
    CHECK(p_retry.stats.pages_fresh == 2 && p_retry.stats.pages_skipped_bitmap == 0,
          "T11 retry re-emits both pages after prior OS failure");
    CHECK(calls_step2 == 1 && sr_retry.ok && committed2, "T11 retry succeeds and commits");
    CHECK(census.advise_calls == 2 && census.os_calls == 1 && census.advise_skipped == 0,
          "T11 retry records submitted pages in census");

    // Step 3: Repeat same batch after success - MUST be suppressed (0 OS calls).
    llama_ple_prefetch_plan p_warm;
    llama_ple_prefetch_submit_result sr_warm{};
    int calls_step3 = 0;
    const bool committed3 = llama_ple_execute_prefetch_plan(
            cfg, batch.data(), batch.size(),
            &bm.state(), bm.data(), bm.word_count(),
            [&](const std::vector<llama_ple_page_range> & ranges) {
                ++calls_step3;
                return fake_submit_ok(ranges, cfg.page_size);
            },
            p_warm, sr_warm, &census);
    check_stats_invariants(p_warm, cfg.page_size, "T11 warm invariants");
    CHECK(calls_step3 == 0 && !committed3 && sr_warm.ok, "T11 warm batch makes 0 OS calls");
    CHECK(p_warm.stats.pages_fresh == 0 && p_warm.stats.pages_skipped_bitmap == 2,
          "T11 warm batch suppresses both pages after successful commit");
    CHECK(census.advise_calls == 2 && census.os_calls == 1 && census.advise_skipped == 2,
          "T11 warm batch census records 2 skipped distinct pages");
}

// T12 (P2-2): Atomic force_reset epoch boundary & concurrency tests.
static void test_t12_reset_epoch_and_concurrency(bool falsify_reset_race) {
    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000040000000000ULL;
    cfg.n_table_rows  = 256;
    cfg.row_bytes     = 4096;
    cfg.row_stride    = 4096;
    cfg.table_bytes   = cfg.n_table_rows * cfg.row_bytes;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 2;
    cfg.advise_once   = true;

    // T12a: Fixed interleaving - reset occurs between plan() and commit().
    {
        llama_ple_page_bitmap bm;
        CHECK(bm.init(256), "T12a bitmap init");
        const std::vector<int32_t> batch = { 1, 3, 5 };

        llama_ple_prefetch_plan plan1;
        llama_ple_plan_prefetch(cfg, batch.data(), batch.size(), &bm.state(), bm.data(), bm.word_count(), plan1);
        check_stats_invariants(plan1, cfg.page_size, "T12a plan1 invariants");
        CHECK(plan1.epoch == 0 && plan1.stats.pages_fresh == 3, "T12a plan1 in epoch 0");

        // Concurrent/interleaved reset advances epoch to 1 before plan1 commits.
        CHECK(llama_ple_reset_bitmap(bm.state(), bm.data(), bm.word_count()), "T12a reset ok");
        CHECK(bm.state().current_epoch() == 1, "T12a epoch advanced to 1");

        // Stale commit from epoch 0 MUST be rejected (unless falsify bypasses epoch check).
        const uint64_t commit_epoch = falsify_reset_race ? bm.state().current_epoch() : plan1.epoch;
        const bool stale_committed = llama_ple_commit_prefetch_plan(
                bm.state(), bm.data(), bm.word_count(), commit_epoch, plan1.planned_pages);
        CHECK(!stale_committed, "T12a stale-epoch commit rejected after reset");

        // New plan in epoch 1 MUST NOT see stale marks from epoch 0.
        llama_ple_prefetch_plan plan2;
        llama_ple_plan_prefetch(cfg, batch.data(), batch.size(), &bm.state(), bm.data(), bm.word_count(), plan2);
        check_stats_invariants(plan2, cfg.page_size, "T12a plan2 invariants");
        CHECK(plan2.epoch == 1 && plan2.stats.pages_fresh == 3 && plan2.stats.pages_skipped_bitmap == 0,
              "T12a post-reset plan re-emits all 3 pages (no stale mark)");

        // Valid commit in epoch 1 succeeds and suppresses subsequent batch.
        CHECK(llama_ple_commit_prefetch_plan(
                bm.state(), bm.data(), bm.word_count(), plan2.epoch, plan2.planned_pages),
              "T12a epoch-1 commit succeeds");
        llama_ple_prefetch_plan plan3;
        llama_ple_plan_prefetch(cfg, batch.data(), batch.size(), &bm.state(), bm.data(), bm.word_count(), plan3);
        CHECK(plan3.stats.pages_fresh == 0 && plan3.stats.pages_skipped_bitmap == 3,
              "T12a epoch-1 warm batch skips all 3 pages");
    }

    // T12b: Fixed interleaving - concurrent reset across 3 distinct 64-bit words
    // must never expose a half-cleared snapshot to a concurrent plan().
    {
        llama_ple_page_bitmap bm;
        CHECK(bm.init(256), "T12b bitmap init");
        const std::vector<int32_t> batch = { 0, 64, 128 }; // words 0, 1, 2
        for (int iter = 0; iter < 64; ++iter) {
            // Seed all 3 words in current epoch.
            llama_ple_prefetch_plan seed;
            CHECK(plan_and_commit_ok(cfg, batch.data(), batch.size(), &bm, seed), "T12b seed");
            const uint64_t pre_epoch = seed.epoch;

            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            llama_ple_prefetch_plan obs;

            std::thread t_reset([&]() {
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {}
                (void) llama_ple_reset_bitmap(bm.state(), bm.data(), bm.word_count());
            });
            std::thread t_plan([&]() {
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {}
                llama_ple_plan_prefetch(cfg, batch.data(), batch.size(), &bm.state(), bm.data(), bm.word_count(), obs);
            });
            while (ready.load(std::memory_order_acquire) < 2) {}
            go.store(true, std::memory_order_release);
            t_reset.join();
            t_plan.join();

            // Either plan ran strictly BEFORE reset (epoch==pre_epoch, fresh=0, skip=3)
            // or strictly AFTER reset (epoch==pre_epoch+1, fresh=3, skip=0).
            // Never a partial half-cleared mix!
            const bool saw_before = (obs.epoch == pre_epoch &&
                                     obs.stats.pages_fresh == 0 &&
                                     obs.stats.pages_skipped_bitmap == 3);
            const bool saw_after  = (obs.epoch == pre_epoch + 1 &&
                                     obs.stats.pages_fresh == 3 &&
                                     obs.stats.pages_skipped_bitmap == 0);
            CHECK(saw_before || saw_after, "T12b plan sees atomic all-or-nothing reset boundary");
        }
    }

    // T12c: Multi-threaded concurrent plan/commit + periodic force_reset stress.
    {
        constexpr uint64_t kPages = 1024;
        llama_ple_prefetch_config scfg = cfg;
        scfg.n_table_rows = kPages;
        scfg.table_bytes  = kPages * 4096ULL;

        llama_ple_page_bitmap bm;
        CHECK(bm.init(kPages), "T12c bitmap init");

        std::atomic<uint64_t> bad_inv{0};
        std::atomic<uint64_t> total_resets{0};
        std::vector<std::thread> threads;

        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&, t]() {
                std::vector<int32_t> rows;
                rows.reserve(128);
                for (int r = 0; r < 128; ++r) {
                    rows.push_back(static_cast<int32_t>(static_cast<uint64_t>(t * 173 + r * 7) % kPages));
                }
                std::vector<uint64_t> scratch;
                for (int it = 0; it < 40; ++it) {
                    llama_ple_prefetch_plan p;
                    llama_ple_prefetch_submit_result sr{};
                    (void) llama_ple_execute_prefetch_plan(
                            scfg, rows.data(), rows.size(),
                            &bm.state(), bm.data(), bm.word_count(),
                            [&](const std::vector<llama_ple_page_range> & ranges) {
                                return fake_submit_ok(ranges, scfg.page_size);
                            },
                            p, sr, nullptr, &scratch);
                    const auto & s = p.stats;
                    if (s.pages_touched != s.pages_fresh + s.pages_skipped ||
                        s.pages_skipped != s.pages_skipped_bitmap + s.pages_deduped_intrabatch ||
                        s.pages_fresh != s.unique_batch_pages) {
                        bad_inv.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (int rt = 0; rt < 2; ++rt) {
            threads.emplace_back([&]() {
                const std::vector<int32_t> rows = { 0, 64, 128, 512 };
                llama_ple_prefetch_config rcfg = scfg;
                rcfg.force_reset = true;
                for (int it = 0; it < 20; ++it) {
                    llama_ple_prefetch_plan p;
                    llama_ple_prefetch_submit_result sr{};
                    (void) llama_ple_execute_prefetch_plan(
                            rcfg, rows.data(), rows.size(),
                            &bm.state(), bm.data(), bm.word_count(),
                            [&](const std::vector<llama_ple_page_range> & ranges) {
                                return fake_submit_ok(ranges, rcfg.page_size);
                            },
                            p, sr);
                    if (p.stats.bitmap_reset) {
                        total_resets.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        bad_inv.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto & th : threads) {
            th.join();
        }
        CHECK(bad_inv.load() == 0, "T12c zero invariant violations under concurrent reset+plan+commit");
        CHECK(bm.state().current_epoch() == total_resets.load(),
              "T12c epoch equals exact number of completed resets");
    }
}

// T13 (P2-3): Unified page-unit Windows census across all 5 states:
//   OFF, sub-threshold, cold batch, warm batch, reset batch (+ A/B ratio & OS failure).
static void test_t13_unified_census_five_states() {
    llama_ple_prefetch_config cfg{};
    cfg.base_addr     = 0x0000050000000000ULL;
    cfg.n_table_rows  = 128;
    cfg.row_bytes     = 1024; // 4 rows per 4 KiB page
    cfg.row_stride    = 1024;
    cfg.table_bytes   = cfg.n_table_rows * cfg.row_bytes;
    cfg.page_size     = 4096;
    cfg.min_rows_once = 4;
    cfg.advise_once   = true;

    // 8 row visits touching 2 distinct pages {0, 2} with 6 intra-batch duplicates.
    const std::vector<int32_t> batch = { 0, 1, 2, 3, 8, 9, 0, 8 };
    const std::vector<int32_t> small_batch = { 0, 1, 8 }; // < min_rows_once (2 distinct pages, 1 intra-batch dup)

    auto run_state = [&](const llama_ple_prefetch_config & c,
                         const std::vector<int32_t> &      rows,
                         llama_ple_page_bitmap *           bm,
                         bool                              os_ok,
                         llama_ple_census_counters &       census,
                         llama_ple_prefetch_plan &         plan) {
        llama_ple_prefetch_submit_result sr{};
        (void) llama_ple_execute_prefetch_plan(
                c, rows.data(), rows.size(),
                bm ? &bm->state() : nullptr,
                bm ? bm->data() : nullptr,
                bm ? bm->word_count() : 0,
                [&](const std::vector<llama_ple_page_range> & ranges) {
                    return os_ok ? fake_submit_ok(ranges, c.page_size) : fake_submit_fail(ranges);
                },
                plan, sr, &census);
    };

    // 1. OFF (LLAMA_PLE_ADVISE_ONCE=0): reports submitted distinct pages, 0 skipped, 0 resets.
    {
        llama_ple_prefetch_config off_cfg = cfg;
        off_cfg.advise_once = false;
        llama_ple_census_counters c{};
        llama_ple_prefetch_plan p;
        run_state(off_cfg, batch, nullptr, true, c, p);
        CHECK(c.advise_calls == 2 && c.advise_skipped == 0 && c.advise_resets == 0 && c.os_calls == 1,
              "T13 state1 OFF reports 2 submitted pages, 0 bitmap skipped");
        // Verify legacy OFF arm over 3 identical batches totals 6 submitted pages.
        run_state(off_cfg, batch, nullptr, true, c, p);
        run_state(off_cfg, batch, nullptr, true, c, p);
        CHECK(c.advise_calls == 6 && c.advise_skipped == 0 && c.os_calls == 3,
              "T13 OFF 3x batches = 6 submitted pages, 0 skipped");
    }

    // 2. Sub-threshold (decode): intra-batch dedup MUST NOT count as bitmap skipped.
    {
        llama_ple_page_bitmap bm;
        CHECK(bm.init(32), "T13 bitmap init");
        llama_ple_census_counters c{};
        llama_ple_prefetch_plan p;
        run_state(cfg, small_batch, &bm, true, c, p);
        CHECK(!p.stats.used_bitmap, "T13 state2 sub-threshold bypasses bitmap");
        CHECK(p.stats.pages_deduped_intrabatch == 1, "T13 state2 tracks intra-batch dup separately");
        CHECK(c.advise_calls == 2 && c.advise_skipped == 0 && c.advise_resets == 0 && c.os_calls == 1,
              "T13 state2 sub-threshold reports 2 submitted pages, 0 bitmap skipped");
    }

    // 3, 4, 5: Cold -> Warm -> Warm -> Reset -> OS-fail (same bitmap, unified page unit).
    {
        llama_ple_page_bitmap bm;
        CHECK(bm.init(32), "T13 ref bitmap init");
        llama_ple_census_counters c{};
        llama_ple_prefetch_plan p;

        // 3. Cold batch
        run_state(cfg, batch, &bm, true, c, p);
        CHECK(c.advise_calls == 2 && c.advise_skipped == 0 && c.advise_resets == 0 && c.os_calls == 1,
              "T13 state3 cold batch reports 2 submitted pages, 0 skipped");

        // 4. Warm batch (x2)
        run_state(cfg, batch, &bm, true, c, p);
        CHECK(c.advise_calls == 2 && c.advise_skipped == 2 && c.advise_resets == 0 && c.os_calls == 1,
              "T13 state4 warm batch1 reports 0 new submitted, 2 bitmap skipped");
        run_state(cfg, batch, &bm, true, c, p);
        CHECK(c.advise_calls == 2 && c.advise_skipped == 4 && c.advise_resets == 0 && c.os_calls == 1,
              "T13 state4 warm batch2 accumulates 4 bitmap skipped");

        // A/B consistency: OFF (6 submitted) vs REF (2 submitted) => 3.0x >= 1.25x.
        CHECK(6ULL * 4ULL >= 5ULL * c.advise_calls, "T13 A/B OFF >= 1.25x REF in same distinct-page unit");

        // 5. Reset batch
        llama_ple_prefetch_config rcfg = cfg;
        rcfg.force_reset = true;
        run_state(rcfg, batch, &bm, true, c, p);
        CHECK(c.advise_calls == 4 && c.advise_skipped == 4 && c.advise_resets == 1 && c.os_calls == 2,
              "T13 state5 reset re-submits 2 pages, increments resets to 1, adds 0 skipped");

        // Failed OS batch after another reset must count reset, 0 submitted, 0 skipped.
        run_state(rcfg, batch, &bm, false, c, p);
        CHECK(c.advise_calls == 4 && c.advise_skipped == 4 && c.advise_resets == 2 && c.os_calls == 2,
              "T13 OS-failed reset batch counts reset only (0 submitted, 0 skipped)");
    }
}

int main(int argc, char ** argv) {
    bool falsify_no_dedup       = false;
    bool falsify_no_merge       = false;
    bool falsify_32bit_trunc    = false;
    bool falsify_no_reset       = false;
    bool falsify_ignore_killsw  = false;
    bool falsify_bad_bounds     = false;
    bool falsify_poison_on_fail = false;
    bool falsify_reset_race     = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--falsify-ple-no-dedup") == 0) {
            falsify_no_dedup = true;
        } else if (std::strcmp(argv[i], "--falsify-ple-no-merge") == 0) {
            falsify_no_merge = true;
        } else if (std::strcmp(argv[i], "--falsify-ple-32bit-trunc") == 0) {
            falsify_32bit_trunc = true;
        } else if (std::strcmp(argv[i], "--falsify-ple-no-reset") == 0) {
            falsify_no_reset = true;
        } else if (std::strcmp(argv[i], "--falsify-ple-ignore-killswitch") == 0) {
            falsify_ignore_killsw = true;
        } else if (std::strcmp(argv[i], "--falsify-ple-bad-bounds") == 0) {
            falsify_bad_bounds = true;
        } else if (std::strcmp(argv[i], "--falsify-ple-poison-on-fail") == 0) {
            falsify_poison_on_fail = true;
        } else if (std::strcmp(argv[i], "--falsify-ple-reset-race") == 0) {
            falsify_reset_race = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    test_t1_page_dedup(falsify_no_dedup);
    test_t2_unaligned_and_multipage_rows();
    test_t3_sort_and_merge(falsify_no_merge);
    test_t4_large_64bit_offsets_and_overflow(falsify_32bit_trunc);
    test_t5_bitmap_reset_and_pressure(falsify_no_reset);
    test_t6_bitmap_cap_and_fallback();
    test_t7_killswitch_and_decode_threshold(falsify_ignore_killsw);
    test_t8_bounds_and_invalid_inputs(falsify_bad_bounds);
    test_t9_multithread_concurrency();
    test_t10_realistic_65k_ubatch();
    test_t11_os_failure_no_poison(falsify_poison_on_fail);
    test_t12_reset_epoch_and_concurrency(falsify_reset_race);
    test_t13_unified_census_five_states();

    std::printf("SUMMARY_PLE_PREFETCH_PLAN checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}

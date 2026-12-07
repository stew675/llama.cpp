#include "../src/llama-lazy-reader.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__) || defined(__HAIKU__)
#define TEST_HAS_POSIX 1
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
#endif
#else
#define TEST_HAS_POSIX 0
#endif

// ---------------------------------------------------------------------------
// tiny Q8_0 implementation (block = fp16 scale + 32 x int8), matching
// ggml's quantize_row_q8_0_ref / dequantize_row_q8_0 byte for byte
// ---------------------------------------------------------------------------

struct block_q8_0_t {
    ggml_fp16_t d;
    int8_t      qs[32];
};

static void test_quantize_row_q8_0(const float * x, block_q8_0_t * y, int64_t k) {
    GGML_ASSERT(k % 32 == 0);
    for (int64_t i = 0; i < k / 32; i++) {
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            amax = std::max(amax, std::fabs(x[i*32 + j]));
        }
        const float d = amax / 127.0f;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = ggml_fp32_to_fp16(d);
        for (int j = 0; j < 32; j++) {
            y[i].qs[j] = (int8_t) std::round(x[i*32 + j] * id);
        }
    }
}

static void test_dequantize_row_q8_0(const block_q8_0_t * x, float * y, int64_t k) {
    GGML_ASSERT(k % 32 == 0);
    for (int64_t i = 0; i < k / 32; i++) {
        const float d = ggml_fp16_to_fp32(x[i].d);
        for (int j = 0; j < 32; j++) {
            y[i*32 + j] = x[i].qs[j] * d;
        }
    }
}

static void test_assert(bool cond, const char * msg) {
    if (!cond) {
        throw std::runtime_error(std::string("assertion failed: ") + msg);
    }
}

static float test_row_value(uint64_t row, int64_t d) {
    return 1.0f + 0.5f * std::sin(double(row) * 0.37 + double(d) * 0.11) +
                 0.2f * std::cos(double(row) * 0.13 - double(d) * 0.07);
}

static std::string test_make_file(uint64_t n_rows, int64_t row_nelems, std::vector<uint8_t> & data,
                                  const std::string & tag = "") {
    const size_t row_bytes = (size_t) row_nelems * ggml_type_size(GGML_TYPE_Q8_0) / ggml_blck_size(GGML_TYPE_Q8_0);
    data.resize((size_t) n_rows * row_bytes);
    std::vector<float> row((size_t) row_nelems);
    std::vector<block_q8_0_t> blocks((size_t) row_nelems / 32);
    for (uint64_t i = 0; i < n_rows; i++) {
        for (int64_t d = 0; d < row_nelems; d++) {
            row[(size_t) d] = test_row_value(i, d);
        }
        test_quantize_row_q8_0(row.data(), blocks.data(), row_nelems);
        std::memcpy(data.data() + (size_t) i * row_bytes, blocks.data(), row_bytes);
    }
    static uint64_t seq = 0;
    const auto stamp = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
    std::filesystem::path p = std::filesystem::temp_directory_path() /
        ("test-lazy-reader-" + tag + std::to_string(stamp) + "-" + std::to_string(++seq) + ".bin");
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write((const char *) data.data(), (std::streamsize) data.size());
    out.close();
    test_assert(out.good(), "could not write temporary test file");
    return p.string();
}

static void test_check_gather(llama_lazy_reader & reader, const std::vector<uint8_t> & data,
        const std::vector<int32_t> & rows, int64_t row_nelems, int max_threads = 0) {
    const size_t row_bytes = (size_t) row_nelems * ggml_type_size(GGML_TYPE_Q8_0) / ggml_blck_size(GGML_TYPE_Q8_0);
    std::vector<float> got(rows.size() * (size_t) row_nelems);
    std::vector<float> ref(rows.size() * (size_t) row_nelems);
    test_assert(reader.gather(rows.data(), rows.size(), got.data(), max_threads), "gather failed");
    for (size_t j = 0; j < rows.size(); j++) {
        test_dequantize_row_q8_0((const block_q8_0_t *) (data.data() + (size_t) rows[j] * row_bytes),
                ref.data() + j * row_nelems, row_nelems);
    }
    test_assert(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0, "gather != reference decode");
}

static llama_lazy_reader::config test_cfg(const std::string & path, size_t data_offs, size_t row_bytes,
        uint64_t n_rows, int64_t row_nelems, size_t budget, int n_threads,
        llama_lazy_reader::transport tr = llama_lazy_reader::transport::buffered,
        bool require_direct = false, bool cap_prechecked = false) {
    llama_lazy_reader::config cfg{};
    cfg.path = path;
    cfg.fd = -1;
    cfg.data_offs = data_offs;
    cfg.row_bytes = row_bytes;
    cfg.n_rows = n_rows;
    cfg.type = GGML_TYPE_Q8_0;
    cfg.row_nelems = row_nelems;
    cfg.budget = budget;
    cfg.n_threads = n_threads;
    cfg.tr = tr;
    cfg.require_direct = require_direct;
    cfg.cap_prechecked = cap_prechecked;
    return cfg;
}

int main() {
    try {
        const uint64_t n_rows = 10000;
        const int64_t  row_nelems = 160; // Q8_0: 170 B/row
        const size_t   row_bytes = (size_t) row_nelems * ggml_type_size(GGML_TYPE_Q8_0) / ggml_blck_size(GGML_TYPE_Q8_0);
        test_assert(row_bytes == 170, "row size");

        std::vector<uint8_t> data;
        const std::string path = test_make_file(n_rows, row_nelems, data);

        // case 1: unbounded buffered (path transport, portable)
        {
            llama_lazy_reader reader(test_cfg(path, 0, row_bytes, n_rows, row_nelems, 0, 4));
            test_assert(reader.ready(), "unbounded buffered reader ready");
            test_assert(!reader.bounded(), "unbounded is not bounded");
            const std::vector<int32_t> rows = { 0, 1, 23, 24, 25, 9999, 9984, 5, 23, 24 };
            test_check_gather(reader, data, rows, row_nelems);
            test_assert(reader.misses() == rows.size(), "unbounded miss per request");
            test_assert(reader.bytes_read() == rows.size() * row_bytes, "unbounded bytes read");
        }

#if TEST_HAS_POSIX
        // case 1b: owned fd transport (POSIX)
        {
            const int fd = open(path.c_str(), O_RDONLY);
            test_assert(fd >= 0, "open test file failed");
            int dup_fd = dup(fd);
            test_assert(dup_fd >= 0, "dup failed");
            {
                llama_lazy_reader::config cfg = test_cfg("", 0, row_bytes, n_rows, row_nelems, 0, 4);
                cfg.fd = dup_fd;
                llama_lazy_reader r2(cfg);
                test_assert(r2.ready(), "unbounded fd reader ready");
                test_check_gather(r2, data, { 0, 17, 9999 }, row_nelems);
            }
            test_assert(fcntl(dup_fd, F_GETFD) == -1, "owned fd closed by destructor");
            close(fd);
        }
#endif

        // case 2: bounded buffered -- whole table fits; second pass all hits
        {
            const size_t budget = 3 * 1024 * 1024;
            llama_lazy_reader reader(test_cfg(path, 0, row_bytes, n_rows, row_nelems, budget, 4));
            test_assert(reader.ready(), "bounded buffered reader ready");
            test_assert(reader.bounded(), "bounded flag");
            test_assert(reader.budget() <= budget && reader.budget() > 0, "budget within request");
            test_assert((reader.budget() % 4096) == 0, "budget is page-rounded");
            test_assert(reader.n_slots_total() >= n_rows, "pool holds whole table");

            std::vector<int32_t> all(n_rows);
            for (uint64_t i = 0; i < n_rows; i++) {
                all[(size_t) i] = (int32_t) i;
            }
            test_check_gather(reader, data, all, row_nelems);
            const uint64_t miss1 = reader.misses();
            const uint64_t bytes1 = reader.bytes_read();
            test_assert(miss1 == n_rows, "one miss per row on cold table");
            test_assert(bytes1 == n_rows * row_bytes, "bytes read == table size");
            test_check_gather(reader, data, all, row_nelems);
            test_assert(reader.misses() == miss1, "warm table adds no misses");
            test_assert(reader.hits() == n_rows, "warm table hits every row");
            test_assert(reader.bytes_read() == bytes1, "warm table reads no bytes");
        }

        // case 3: eviction -- budget below the working set, correctness + counters
        {
            const size_t budget = 128 * 1024;
            llama_lazy_reader reader(test_cfg(path, 0, row_bytes, n_rows, row_nelems, budget, 4));
            test_assert(reader.ready(), "eviction reader ready");
            std::vector<int32_t> spread;
            for (uint64_t i = 0; i < n_rows; i += 37) {
                spread.push_back((int32_t) i);
            }
            spread.push_back((int32_t) (n_rows - 1));
            test_check_gather(reader, data, spread, row_nelems);
            test_check_gather(reader, data, spread, row_nelems);
            test_assert(reader.misses() > 0 && reader.hits() > 0, "eviction exercised hits and misses");
            // a sliding window that forces eviction and exercises the tombstone/rehash path
            std::vector<int32_t> win(2048);
            for (uint64_t base = 0; base + win.size() <= n_rows; base += 1500) {
                for (size_t k = 0; k < win.size(); k++) {
                    win[k] = (int32_t) (base + k);
                }
                test_check_gather(reader, data, win, row_nelems);
            }
            test_assert(reader.evictions() > 0, "evictions occurred");
            // after the churn a fresh row must still resolve correctly
            test_check_gather(reader, data, { 4321, 8765, 1234 }, row_nelems);
        }

        // case 4: prefetch (token order), duplicate/in-flight suppression, drop cap, low-priority arm
        {
            const size_t budget = 1024 * 1024;
            llama_lazy_reader reader(test_cfg(path, 0, row_bytes, n_rows, row_nelems, budget, 4));
            test_assert(reader.ready(), "prefetch reader ready");
            const std::vector<int32_t> rows = { 9000, 10, 20, 30, 40, 50, 60, 70, 80, 90 };
            reader.prefetch(rows.data(), rows.size());
            // duplicate/in-flight request must be suppressed, not queued twice
            reader.prefetch(rows.data(), rows.size());
            test_assert(reader.prefetched() == rows.size(), "prefetch queued every cold row once");
            // low priority advisory request on other rows
            const std::vector<int32_t> low = { 7000, 7001, 7002, 7003 };
            reader.prefetch(low.data(), low.size(), true);
            test_assert(reader.prefetched() == rows.size() + low.size(), "low-priority prefetch queued");
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            test_check_gather(reader, data, rows, row_nelems, 1);
            test_assert(reader.bytes_read() >= rows.size() * row_bytes &&
                        reader.bytes_read() <= (rows.size() + low.size()) * row_bytes,
                        "prefetched rows not read twice");
            test_assert(reader.hits() == rows.size(), "prefetched rows are hits at gather");
        }
        {
            const size_t budget = 128 * 1024;
            llama_lazy_reader reader(test_cfg(path, 0, row_bytes, n_rows, row_nelems, budget, 4));
            test_assert(reader.ready(), "drop-cap reader ready");
            std::vector<int32_t> many(2000);
            for (size_t i = 0; i < many.size(); ++i) {
                many[i] = (int32_t) i;
            }
            reader.prefetch(many.data(), many.size());
            test_assert(reader.prefetched() > 0, "drop-cap arm queued at least one row");
            test_assert(reader.prefetch_dropped() > 0, "drop-cap arm dropped overflow rows");
            test_assert(reader.prefetched() <= reader.n_slots_total() / 2 + 1, "drop cap bounded by pool");
        }

        // case 5: direct (O_DIRECT) bounded transport, if the filesystem supports it
        {
            const size_t budget = 1024 * 1024;
            llama_lazy_reader reader(test_cfg(path, 0, row_bytes, n_rows, row_nelems, budget, 4,
                    llama_lazy_reader::transport::direct, true));
            if (reader.ready()) {
                test_assert(reader.unbuffered(), "direct transport selected");
                test_assert(reader.sector_align() >= 512, "sector alignment");
                const std::vector<int32_t> rows = { 0, 17, 4095, 4096, 4097, 9999 };
                test_check_gather(reader, data, rows, row_nelems);
                test_check_gather(reader, data, rows, row_nelems);
                test_assert(reader.hits() == rows.size(), "direct warm hits");
                test_assert(reader.fallbacks() == 0, "direct gather must not fall back to buffered I/O");
                test_assert(reader.unbuffered(), "direct transport stays unbuffered after a near-EOF row");
            } else {
                printf("test-lazy-reader: O_DIRECT unavailable on this filesystem; skipping direct case\n");
            }
        }

        // case 5b: short EOF returns a recoverable failure (buffered + direct when available)
        {
            std::vector<uint8_t> short_data;
            const uint64_t short_rows = n_rows - 1;
            const std::string short_path = test_make_file(short_rows, row_nelems, short_data, "short-");
            {
                llama_lazy_reader reader(test_cfg(short_path, 0, row_bytes, n_rows, row_nelems, 0, 2));
                test_assert(reader.ready(), "short-EOF buffered reader ready");
                const int32_t row = (int32_t) (n_rows - 1);
                std::vector<float> out((size_t) row_nelems);
                test_assert(!reader.gather(&row, 1, out.data()), "short EOF must fail recoverably");
                test_assert(reader.errors() > 0, "short EOF increments errors");
                test_check_gather(reader, data, { 0, 1 }, row_nelems);
            }
            {
                llama_lazy_reader reader(test_cfg(short_path, 0, row_bytes, n_rows, row_nelems, 1024 * 1024, 2,
                        llama_lazy_reader::transport::direct, false));
                if (reader.ready() && reader.unbuffered()) {
                    const int32_t row = (int32_t) (n_rows - 1);
                    std::vector<float> out((size_t) row_nelems);
                    test_assert(!reader.gather(&row, 1, out.data()), "short EOF direct must fail recoverably");
                }
            }
            std::filesystem::remove(short_path);
        }

        // case 6: budget too small for one row declines cleanly
        {
            llama_lazy_reader reader(test_cfg(path, 0, row_bytes, n_rows, row_nelems, 64, 4));
            test_assert(!reader.ready(), "too-small budget declines");
            test_assert(reader.status() == llama_lazy_reader::init_status::cap_too_small, "too-small status");
        }

        // case 7: invalid config returns not-ready instead of aborting
        {
            llama_lazy_reader reader(test_cfg(path, 0, 0, n_rows, row_nelems, 0, 2));
            test_assert(!reader.ready(), "invalid config declines");
            test_assert(reader.status() == llama_lazy_reader::init_status::invalid_config, "invalid config status");
        }

        // case 8: headroom decline reports cap_headroom (on platforms that report available memory)
#if defined(__linux__) || defined(_WIN32)
        {
            const size_t huge = ((size_t) 1 << (sizeof(size_t) * 8 - 2));
            llama_lazy_reader reader(test_cfg(path, 0, row_bytes, n_rows, row_nelems, huge, 2));
            test_assert(!reader.ready(), "huge budget declines");
            test_assert(reader.status() == llama_lazy_reader::init_status::cap_headroom, "headroom decline status");
        }
#endif

#if TEST_HAS_POSIX && defined(__linux__)
        // case 9: pinning failure falls back to a pageable (still working) pool
        {
            struct rlimit old_lim{};
            if (getrlimit(RLIMIT_MEMLOCK, &old_lim) == 0) {
                struct rlimit lim{ 0, old_lim.rlim_max };
                if (setrlimit(RLIMIT_MEMLOCK, &lim) == 0) {
                    {
                        llama_lazy_reader reader(test_cfg(path, 0, row_bytes, n_rows, row_nelems, 256 * 1024, 2));
                        test_assert(reader.ready(), "pageable-fallback reader ready");
                        test_assert(reader.bounded(), "pageable-fallback bounded");
                        test_assert(!reader.pinned(), "mlock failure leaves pool pageable");
                        test_check_gather(reader, data, { 0, 5, 9999 }, row_nelems);
                    }
                    setrlimit(RLIMIT_MEMLOCK, &old_lim);
                }
            }
        }
#endif

        // case 10: threaded gathers are identical to serial (with max_threads clamp)
        {
            llama_lazy_reader reader(test_cfg(path, 0, row_bytes, n_rows, row_nelems, 256 * 1024, 4));
            test_assert(reader.ready(), "threaded reader ready");
            const int n_threads = 4;
            const size_t per_thread = 500;
            std::vector<std::vector<int32_t>> row_sets((size_t) n_threads);
            for (int t = 0; t < n_threads; t++) {
                row_sets[(size_t) t].reserve(per_thread);
                for (size_t k = 0; k < per_thread; k++) {
                    row_sets[(size_t) t].push_back((int32_t) (((size_t) t * 997 + k * 101) % n_rows));
                }
            }
            std::vector<std::vector<float>> got((size_t) n_threads);
            std::vector<std::thread> threads;
            std::atomic<bool> threads_ok{true};
            for (int t = 0; t < n_threads; t++) {
                got[(size_t) t].resize(per_thread * (size_t) row_nelems);
                threads.emplace_back([&reader, &row_sets, &got, &threads_ok, t]() {
                    const bool ok = reader.gather(row_sets[(size_t) t].data(), row_sets[(size_t) t].size(),
                            got[(size_t) t].data(), 2);
                    if (!ok) {
                        threads_ok.store(false);
                    }
                });
            }
            for (auto & th : threads) {
                th.join();
            }
            test_assert(threads_ok.load(), "threaded gather failed");
            for (int t = 0; t < n_threads; t++) {
                std::vector<float> ref(per_thread * (size_t) row_nelems);
                test_assert(reader.gather(row_sets[(size_t) t].data(), row_sets[(size_t) t].size(),
                        ref.data(), 1), "serial reference gather failed");
                test_assert(std::memcmp(got[(size_t) t].data(), ref.data(), ref.size() * sizeof(float)) == 0,
                        "threaded gather != serial gather");
            }
        }

        // case 11: concurrent prefetch pressure while gathering cannot evict a pinned slot
        {
            llama_lazy_reader reader(test_cfg(path, 0, row_bytes, n_rows, row_nelems, 128 * 1024, 2));
            test_assert(reader.ready(), "pin-vs-evict reader ready");
            std::vector<int32_t> win(400);
            for (size_t k = 0; k < win.size(); ++k) {
                win[k] = (int32_t) (1000 + k);
            }
            std::atomic<bool> stop{false};
            std::atomic<bool> ok{true};
            std::thread bg([&]() {
                std::vector<int32_t> rows(256);
                uint64_t seed = 1;
                while (!stop.load()) {
                    for (size_t i = 0; i < rows.size(); ++i) {
                        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                        rows[i] = (int32_t) ((seed >> 33) % n_rows);
                    }
                    reader.prefetch(rows.data(), rows.size(), (seed & 1) != 0);
                    std::this_thread::yield();
                }
            });
            for (int rep = 0; rep < 20 && ok.load(); ++rep) {
                std::vector<float> got(win.size() * (size_t) row_nelems);
                std::vector<float> ref(win.size() * (size_t) row_nelems);
                if (!reader.gather(win.data(), win.size(), got.data())) {
                    ok.store(false);
                    break;
                }
                for (size_t j = 0; j < win.size(); ++j) {
                    test_dequantize_row_q8_0((const block_q8_0_t *) (data.data() +
                            (size_t) win[j] * row_bytes), ref.data() + j * row_nelems, row_nelems);
                }
                if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) {
                    ok.store(false);
                    break;
                }
            }
            stop.store(true);
            bg.join();
            test_assert(ok.load(), "concurrent prefetch corrupted a pinned gather");
        }

        std::filesystem::remove(path);
        printf("test-lazy-reader: all tests passed\n");
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "test-lazy-reader: %s\n", e.what());
        return 1;
    }
}

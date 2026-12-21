#include "../src/llama-lazy-reader.h"

#include "ggml.h"

#include <algorithm>
#include <cinttypes>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__) || defined(__HAIKU__)
#define TEST_HAS_POSIX 1
#include <fcntl.h>
#include <unistd.h>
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

#if TEST_HAS_POSIX

static int test_make_file(uint64_t n_rows, int64_t row_nelems, std::vector<uint8_t> & data, std::string & path) {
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

    char tmpl[] = "test-lazy-reader-XXXXXX";
    const int fd = mkstemp(tmpl);
    test_assert(fd >= 0, "mkstemp failed");
    path = tmpl; // kept on disk until the caller removes it (O_DIRECT needs a path)

    size_t off = 0;
    while (off < data.size()) {
        const ssize_t w = write(fd, data.data() + off, data.size() - off);
        test_assert(w > 0, "write failed");
        off += (size_t) w;
    }
    return fd;
}

static void test_check_gather(llama_lazy_reader & reader, const std::vector<uint8_t> & data,
        const std::vector<int32_t> & rows, int64_t row_nelems) {
    const size_t row_bytes = (size_t) row_nelems * ggml_type_size(GGML_TYPE_Q8_0) / ggml_blck_size(GGML_TYPE_Q8_0);
    std::vector<float> got(rows.size() * (size_t) row_nelems);
    std::vector<float> ref(rows.size() * (size_t) row_nelems);
    reader.gather(rows.data(), rows.size(), got.data());
    for (size_t j = 0; j < rows.size(); j++) {
        test_dequantize_row_q8_0((const block_q8_0_t *) (data.data() + (size_t) rows[j] * row_bytes),
                ref.data() + j * row_nelems, row_nelems);
    }
    test_assert(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0, "gather != reference decode");
}

int main() {
    try {
        const uint64_t n_rows = 10000;
        const int64_t  row_nelems = 160; // Q8_0: 170 B/row
        const size_t   row_bytes = (size_t) row_nelems * ggml_type_size(GGML_TYPE_Q8_0) / ggml_blck_size(GGML_TYPE_Q8_0);
        test_assert(row_bytes == 170, "row size");

        std::vector<uint8_t> data;
        std::string path;
        int fd = test_make_file(n_rows, row_nelems, data, path);

        // case 1: unbounded buffered (fd transport)
        {
            llama_lazy_reader reader(llama_lazy_reader::config{
                /*path*/ "", /*fd*/ dup(fd), /*data_offs*/ 0, /*row_bytes*/ row_bytes,
                /*n_rows*/ n_rows, /*type*/ GGML_TYPE_Q8_0, /*row_nelems*/ row_nelems,
                /*budget*/ 0, /*n_threads*/ 4,
                /*tr*/ llama_lazy_reader::transport::buffered, /*require_direct*/ false});
            test_assert(reader.ready(), "unbounded buffered reader ready");
            test_assert(!reader.bounded(), "unbounded is not bounded");
            const std::vector<int32_t> rows = { 0, 1, 23, 24, 25, 9999, 9984, 5, 23, 24 };
            test_check_gather(reader, data, rows, row_nelems);
            test_assert(reader.misses() == rows.size(), "unbounded miss per request");
            test_assert(reader.bytes_read() == rows.size() * row_bytes, "unbounded bytes read");
        }

        // case 2: bounded buffered -- whole table fits; second pass all hits
        {
            const size_t budget = 3 * 1024 * 1024;
            llama_lazy_reader reader(llama_lazy_reader::config{
                /*path*/ path, /*fd*/ -1, /*data_offs*/ 0, /*row_bytes*/ row_bytes,
                /*n_rows*/ n_rows, /*type*/ GGML_TYPE_Q8_0, /*row_nelems*/ row_nelems,
                /*budget*/ budget, /*n_threads*/ 4,
                /*tr*/ llama_lazy_reader::transport::buffered, /*require_direct*/ false});
            test_assert(reader.ready(), "bounded buffered reader ready");
            test_assert(reader.bounded(), "bounded flag");
            test_assert(reader.budget() <= budget && reader.budget() > 0, "budget within request");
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
            const size_t budget = 128 * 1024; // ~700 slots for 170-byte rows
            llama_lazy_reader reader(llama_lazy_reader::config{
                /*path*/ path, /*fd*/ -1, /*data_offs*/ 0, /*row_bytes*/ row_bytes,
                /*n_rows*/ n_rows, /*type*/ GGML_TYPE_Q8_0, /*row_nelems*/ row_nelems,
                /*budget*/ budget, /*n_threads*/ 4,
                /*tr*/ llama_lazy_reader::transport::buffered, /*require_direct*/ false});
            test_assert(reader.ready(), "eviction reader ready");
            std::vector<int32_t> spread;
            for (uint64_t i = 0; i < n_rows; i += 37) {
                spread.push_back((int32_t) i);
            }
            spread.push_back((int32_t) (n_rows - 1));
            test_check_gather(reader, data, spread, row_nelems);
            test_check_gather(reader, data, spread, row_nelems);
            test_assert(reader.misses() > 0 && reader.hits() > 0, "eviction exercised hits and misses");
            // a sliding window that forces eviction, every row still decodes correctly
            std::vector<int32_t> win(2048);
            for (uint64_t base = 0; base + win.size() <= n_rows; base += 1500) {
                for (size_t k = 0; k < win.size(); k++) {
                    win[k] = (int32_t) (base + k);
                }
                test_check_gather(reader, data, win, row_nelems);
            }
            test_assert(reader.evictions() > 0, "evictions occurred");
        }

        // case 4: prefetch (token order) -- cold rows are loaded ahead of the gather
        {
            const size_t budget = 1024 * 1024;
            llama_lazy_reader reader(llama_lazy_reader::config{
                /*path*/ path, /*fd*/ -1, /*data_offs*/ 0, /*row_bytes*/ row_bytes,
                /*n_rows*/ n_rows, /*type*/ GGML_TYPE_Q8_0, /*row_nelems*/ row_nelems,
                /*budget*/ budget, /*n_threads*/ 4,
                /*tr*/ llama_lazy_reader::transport::buffered, /*require_direct*/ false});
            test_assert(reader.ready(), "prefetch reader ready");
            const std::vector<int32_t> rows = { 9000, 10, 20, 30, 40, 50, 60, 70, 80, 90 };
            reader.prefetch(rows.data(), rows.size());
            test_assert(reader.prefetched() == rows.size(), "prefetch queued every cold row");
            // give the workers a moment; gather must wait for readiness regardless
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            test_check_gather(reader, data, rows, row_nelems);
            test_assert(reader.bytes_read() == rows.size() * row_bytes, "prefetched rows not read twice");
            test_assert(reader.hits() == rows.size(), "prefetched rows are hits at gather");
        }

        // case 5: direct (O_DIRECT) bounded transport, if the filesystem supports it
        {
            const size_t budget = 1024 * 1024;
            llama_lazy_reader reader(llama_lazy_reader::config{
                /*path*/ path, /*fd*/ -1, /*data_offs*/ 0, /*row_bytes*/ row_bytes,
                /*n_rows*/ n_rows, /*type*/ GGML_TYPE_Q8_0, /*row_nelems*/ row_nelems,
                /*budget*/ budget, /*n_threads*/ 4,
                /*tr*/ llama_lazy_reader::transport::direct, /*require_direct*/ true});
            if (reader.ready()) {
                test_assert(reader.unbuffered(), "direct transport selected");
                test_assert(reader.sector_align() >= 512, "sector alignment");
                const std::vector<int32_t> rows = { 0, 17, 4095, 4096, 4097, 9999 };
                test_check_gather(reader, data, rows, row_nelems);
                test_check_gather(reader, data, rows, row_nelems);
                test_assert(reader.hits() == rows.size(), "direct warm hits");
            } else {
                printf("test-lazy-reader: O_DIRECT unavailable on this filesystem; skipping direct case\n");
            }
        }

        // case 6: budget too small for one row declines cleanly
        {
            llama_lazy_reader reader(llama_lazy_reader::config{
                /*path*/ path, /*fd*/ -1, /*data_offs*/ 0, /*row_bytes*/ row_bytes,
                /*n_rows*/ n_rows, /*type*/ GGML_TYPE_Q8_0, /*row_nelems*/ row_nelems,
                /*budget*/ 64, /*n_threads*/ 4,
                /*tr*/ llama_lazy_reader::transport::buffered, /*require_direct*/ false});
            test_assert(!reader.ready(), "too-small budget declines");
        }

        // case 7: threaded gathers are identical to serial
        {
            llama_lazy_reader reader(llama_lazy_reader::config{
                /*path*/ path, /*fd*/ -1, /*data_offs*/ 0, /*row_bytes*/ row_bytes,
                /*n_rows*/ n_rows, /*type*/ GGML_TYPE_Q8_0, /*row_nelems*/ row_nelems,
                /*budget*/ 256 * 1024, /*n_threads*/ 4,
                /*tr*/ llama_lazy_reader::transport::buffered, /*require_direct*/ false});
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
            for (int t = 0; t < n_threads; t++) {
                got[(size_t) t].resize(per_thread * (size_t) row_nelems);
                threads.emplace_back([&reader, &row_sets, &got, t]() {
                    reader.gather(row_sets[(size_t) t].data(), row_sets[(size_t) t].size(), got[(size_t) t].data());
                });
            }
            for (auto & th : threads) {
                th.join();
            }
            for (int t = 0; t < n_threads; t++) {
                std::vector<float> ref(per_thread * (size_t) row_nelems);
                reader.gather(row_sets[(size_t) t].data(), row_sets[(size_t) t].size(), ref.data());
                test_assert(std::memcmp(got[(size_t) t].data(), ref.data(), ref.size() * sizeof(float)) == 0,
                        "threaded gather != serial gather");
            }
        }

        close(fd);
        unlink(path.c_str());
        printf("test-lazy-reader: all tests passed\n");
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "test-lazy-reader: %s\n", e.what());
        return 1;
    }
}

#else // !TEST_HAS_POSIX

int main() {
    printf("test-lazy-reader: skipped (POSIX only)\n");
    return 0;
}

#endif

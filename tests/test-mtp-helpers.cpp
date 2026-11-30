// Deterministic CPU-only unit test for the pure MTP/M4-D/MTP-CHAIN helpers in
// src/llama-mtp-helpers.h and the graph-cache LRU policy in
// ggml/src/ggml-cuda/graph-cache-lru.h.  Exercises slot ping-pong, Meta device
// compatibility, exact greedy argmax merge/tie/poison handling, vocabulary split
// span validation and LRU eviction without a GPU.

#include "../src/llama-mtp-helpers.h"
#include "../ggml/src/ggml-cuda/graph-cache-lru.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                        \
        }                                                                        \
    } while (0)

static void test_draft_pingpong() {
    CHECK(mtp_draft_write_slot(0) == 0);
    CHECK(mtp_draft_write_slot(1) == 1);
    CHECK(mtp_draft_read_slot(0) == 1);
    CHECK(mtp_draft_read_slot(1) == 0);
    CHECK(mtp_draft_row_idx(0, 4, 2) == 2);
    CHECK(mtp_draft_row_idx(1, 4, 2) == 6);
    CHECK(mtp_draft_row_idx(-1, 4, 0) == -1);
    CHECK(mtp_draft_row_idx(2, 4, 0) == -1);
    CHECK(mtp_draft_row_idx(0, 0, 0) == -1);
    CHECK(mtp_draft_row_idx(0, 4, -1) == -1);
    CHECK(mtp_draft_row_idx(0, 4, 4) == -1);

    CHECK(mtp_draft_dev_h_devices_compatible(true, false, 1, false, 1, false));
    CHECK(!mtp_draft_dev_h_devices_compatible(false, false, 1, true, 1, true));
    CHECK(!mtp_draft_dev_h_devices_compatible(false, true, 1, false, 1, true));
    CHECK(!mtp_draft_dev_h_devices_compatible(false, true, 2, true, 3, true));
    CHECK(!mtp_draft_dev_h_devices_compatible(false, true, 0, true, 0, true));
    CHECK(!mtp_draft_dev_h_devices_compatible(false, true, 2, true, 2, false));
    CHECK(mtp_draft_dev_h_devices_compatible(false, true, 2, true, 2, true));

    CHECK(mtp_draft_dev_h_eligible(true, false, false, true, true));
    CHECK(!mtp_draft_dev_h_eligible(false, false, false, true, true));
    CHECK(!mtp_draft_dev_h_eligible(true, true, false, true, true));
    CHECK(!mtp_draft_dev_h_eligible(true, false, true, true, true));
    CHECK(!mtp_draft_dev_h_eligible(true, false, false, false, true));
    CHECK(!mtp_draft_dev_h_eligible(true, false, false, true, false));
}

static void test_greedy_acc() {
    mtp_greedy_acc a = mtp_greedy_acc_init();
    CHECK(a.best_id == -1 && a.any_bad == 0);

    mtp_greedy_acc_update(a, 1.5f, 7);
    mtp_greedy_acc_update(a, 1.5f, 3);   // tie -> lower id
    mtp_greedy_acc_update(a, 1.0f, 1);
    CHECK(a.best_id == 3 && a.max_val == 1.5f && a.any_bad == 0);

    mtp_greedy_acc b = mtp_greedy_acc_init();
    mtp_greedy_acc_update(b, 1.5f, 2);
    const mtp_greedy_acc m = mtp_greedy_acc_merge(a, b);
    CHECK(m.best_id == 2 && m.max_val == 1.5f && m.any_bad == 0);

    mtp_greedy_acc poison = mtp_greedy_acc_init();
    mtp_greedy_acc_update(poison, std::numeric_limits<float>::quiet_NaN(), 4);
    CHECK(poison.any_bad == 1 && poison.best_id == -1);
    const mtp_greedy_acc p = mtp_greedy_acc_merge(a, poison);
    CHECK(p.any_bad == 1);

    int32_t id = 0;
    float p1 = 1.0f;
    mtp_greedy_finalize(a, &id, &p1);
    CHECK(id == 3 && p1 == 1.0f);
    mtp_greedy_finalize(p, &id, &p1);
    CHECK(id == -1 && p1 == 0.0f);

    // Partitioned vocabulary gives the same result as one full pass.
    mtp_greedy_acc lanes[3];
    lanes[0] = mtp_greedy_acc_init();
    lanes[1] = mtp_greedy_acc_init();
    lanes[2] = mtp_greedy_acc_init();
    mtp_greedy_acc_update(lanes[0], 0.5f, 100);
    mtp_greedy_acc_update(lanes[1], 2.0f, 200);
    mtp_greedy_acc_update(lanes[2], 2.0f, 300);
    mtp_greedy_merge_lanes(lanes, 3, &id, &p1);
    CHECK(id == 200 && p1 == 1.0f);

    lanes[1].any_bad = 1;
    mtp_greedy_merge_lanes(lanes, 3, &id, &p1);
    CHECK(id == -1 && p1 == 0.0f);

    CHECK(!mtp_dev_greedy_needs_fallback(5, 1.0f, 0.0f));
    CHECK(mtp_dev_greedy_needs_fallback(-1, 1.0f, 0.0f));
    CHECK(mtp_dev_greedy_needs_fallback(5, 0.25f, 0.5f));
    CHECK(mtp_dev_greedy_needs_fallback(5, std::numeric_limits<float>::quiet_NaN(), 0.0f));

    CHECK(mtp_dev_greedy_eligible(true, false, false, 1, false, 0.0f, 0.0f, false, true));
    CHECK(!mtp_dev_greedy_eligible(true, false, false, 2, false, 0.0f, 0.0f, false, true));
    CHECK(!mtp_dev_greedy_eligible(true, false, false, 1, true, 0.0f, 0.0f, false, true));
    CHECK(!mtp_dev_greedy_eligible(true, false, false, 1, false, 0.1f, 0.0f, false, true));
    CHECK(!mtp_dev_greedy_eligible(true, false, false, 1, false, 0.0f, 0.1f, false, true));
    CHECK(!mtp_dev_greedy_eligible(true, false, false, 1, false, std::numeric_limits<float>::quiet_NaN(), 0.0f, false, true));
    CHECK(!mtp_dev_greedy_eligible(false, false, false, 1, false, 0.0f, 0.0f, false, true));
}

static void test_lane_spans() {
    mtp_greedy_split_piece pieces[3];
    mtp_greedy_lane_span spans[3];
    size_t n = 0;

    // MIRRORED whole row.
    pieces[0] = { 1, 0, 16, 1, true };
    CHECK(mtp_greedy_lane_spans(pieces, 1, 4, 1, spans, 3, &n));
    CHECK(n == 1 && spans[0].device == 1 && spans[0].col_base == 0 && spans[0].ncols == 4);

    // Clean 2-way split.
    pieces[0] = { 0, 0, 8, 1, false };
    pieces[1] = { 1, 8, 8, 1, false };
    CHECK(mtp_greedy_lane_spans(pieces, 2, 4, 1, spans, 3, &n));
    CHECK(n == 2 && spans[0].device == 0 && spans[0].col_base == 0 && spans[0].ncols == 2);
    CHECK(spans[1].device == 1 && spans[1].col_base == 2 && spans[1].ncols == 2);

    // Gap, overlap, wrong rows, unaligned, bad args.
    pieces[0] = { 0, 0, 8, 1, false };
    pieces[1] = { 1, 12, 4, 1, false };
    CHECK(!mtp_greedy_lane_spans(pieces, 2, 4, 1, spans, 3, &n));
    pieces[1] = { 1, 4, 8, 1, false };
    CHECK(!mtp_greedy_lane_spans(pieces, 2, 4, 1, spans, 3, &n));
    pieces[1] = { 1, 8, 8, 2, false };
    CHECK(!mtp_greedy_lane_spans(pieces, 2, 4, 1, spans, 3, &n));
    pieces[1] = { 1, 9, 7, 1, false };
    CHECK(!mtp_greedy_lane_spans(pieces, 2, 4, 1, spans, 3, &n));
    CHECK(!mtp_greedy_lane_spans(pieces, 2, 4, 2, spans, 3, &n));
    CHECK(!mtp_greedy_lane_spans(pieces, 2, 4, 1, spans, 1, &n));
}

static void test_graph_cache_lru() {
    CHECK(ggml_cuda_graph_max_entries(nullptr) == GGML_CUDA_GRAPH_MAX_ENTRIES_DEFAULT);
    CHECK(ggml_cuda_graph_max_entries("0") == GGML_CUDA_GRAPH_MAX_ENTRIES_DEFAULT);
    CHECK(ggml_cuda_graph_max_entries("-5") == GGML_CUDA_GRAPH_MAX_ENTRIES_DEFAULT);
    CHECK(ggml_cuda_graph_max_entries("junk") == GGML_CUDA_GRAPH_MAX_ENTRIES_DEFAULT);
    CHECK(ggml_cuda_graph_max_entries("12") == 12);

    struct entry { int64_t last_used; int id; };
    std::vector<entry> v = { {100, 0}, {50, 1}, {75, 2}, {50, 3} };
    auto victim = ggml_cuda_graph_lru_victim(v.begin(), v.end(),
            [](const entry & e) { return e.last_used; });
    CHECK(victim->last_used == 50 && victim->id == 1);   // first on ties
    auto empty = ggml_cuda_graph_lru_victim(v.begin(), v.begin(),
            [](const entry & e) { return e.last_used; });
    CHECK(empty == v.begin());
}

int main() {
    test_draft_pingpong();
    test_greedy_acc();
    test_lane_spans();
    test_graph_cache_lru();
    std::printf("test-mtp-helpers: PASS\n");
    return 0;
}

// Release-active CPU-only regression for ggml/src/ggml-cuda/moe-event-lifetime.h.
// Models the observed HIP lifetime contract: a recorded event keeps a reference to its
// recording stream, so querying or destroying it after that stream is destroyed is a fault.

#include "../ggml/src/ggml-cuda/moe-event-lifetime.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

struct mock_stream {
    int id = 0;
    int generation = 1;
    bool alive = true;
};

struct mock_event {
    int id = 0;
    mock_stream * record_stream = nullptr;
    int record_generation = 0;
    bool recorded = false;
    bool pending = false;
    bool destroyed = false;
};

struct mock_runtime {
    int next_event_id = 1;
    int create_calls = 0;
    int destroy_calls = 0;
    int sync_calls = 0;
    int record_calls = 0;
    int query_calls = 0;
    int pending_overwrites = 0;
    bool fail_next_record = false;
    int faults = 0;
    std::string last_fault;
    std::vector<mock_event *> events;

    ~mock_runtime() {
        for (mock_event * ev : events) {
            delete ev;
        }
    }

    void fault(const char * what) {
        ++faults;
        last_fault = what;
    }

    mock_event * create() {
        ++create_calls;
        mock_event * ev = new mock_event();
        ev->id = next_event_id++;
        events.push_back(ev);
        return ev;
    }

    bool record(mock_event * ev, mock_stream * stream) {
        if (ev == nullptr || ev->destroyed || (stream != nullptr && !stream->alive)) {
            fault("record_invalid");
            return false;
        }
        if (fail_next_record) {
            fail_next_record = false;
            return false;
        }
        // Mirror ROCm/HIP hip_runtime_api.h: re-recording a pending event overwrites its prior
        // state with undefined ordering between the two outstanding records.
        if (ev->recorded && ev->pending) {
            ++pending_overwrites;
        }
        ev->record_stream = stream;
        ev->record_generation = stream != nullptr ? stream->generation : 0;
        ev->recorded = true;
        ev->pending = true;
        ++record_calls;
        return true;
    }

    bool query(mock_event * ev) {
        if (ev == nullptr || ev->destroyed) {
            fault("query_destroyed");
            return false;
        }
        ++query_calls;
        if (ev->recorded && ev->record_stream != nullptr) {
            if (!ev->record_stream->alive ||
                ev->record_stream->generation != ev->record_generation) {
                fault("stale_query");
                return false;
            }
        }
        return !ev->pending;
    }

    void sync(mock_event * ev) {
        if (ev == nullptr || ev->destroyed) {
            fault("sync_destroyed");
            return;
        }
        if (ev->recorded && ev->record_stream != nullptr &&
            (!ev->record_stream->alive ||
             ev->record_stream->generation != ev->record_generation)) {
            fault("sync_after_stream");
            return;
        }
        ev->pending = false;
        ++sync_calls;
    }

    void destroy(mock_event * ev) {
        if (ev == nullptr) {
            return;
        }
        if (ev->destroyed) {
            fault("double_destroy");
            return;
        }
        if (ev->recorded && ev->record_stream != nullptr &&
            (!ev->record_stream->alive ||
             ev->record_stream->generation != ev->record_generation)) {
            fault("destroy_after_stream");
            return;
        }
        if (ev->pending) {
            fault("destroy_pending");
        }
        ev->destroyed = true;
        ++destroy_calls;
    }

    void complete_all() {
        for (mock_event * ev : events) {
            if (!ev->destroyed) {
                ev->pending = false;
            }
        }
    }

    void complete_stream(mock_stream * s) {
        for (mock_event * ev : events) {
            if (!ev->destroyed && ev->recorded && ev->record_stream == s) {
                ev->pending = false;
            }
        }
    }

    int live_events() const {
        int live = 0;
        for (const mock_event * ev : events) {
            if (!ev->destroyed) {
                ++live;
            }
        }
        return live;
    }

    void destroy_stream(mock_stream * s, bool enforce_no_live_event = true) {
        CHECK(s != nullptr);
        CHECK(s->alive);
        if (enforce_no_live_event) {
            for (mock_event * ev : events) {
                if (!ev->destroyed && ev->recorded && ev->record_stream == s) {
                    fault("stream_destroyed_with_live_event");
                    return;
                }
            }
        }
        s->alive = false;
    }

    // Reuse the same stream address for a new context, like a runtime allocator reusing a freed
    // stream object. The generation distinguishes the new stream from the old one.
    void reuse_stream(mock_stream * s, int id) {
        CHECK(!s->alive);
        s->id = id;
        s->generation++;
        s->alive = true;
    }
};

static mock_runtime * g_mock = nullptr;

struct mock_event_ops {
    static void * create() {
        return g_mock->create();
    }
    static void destroy(void * ev) {
        g_mock->destroy((mock_event *) ev);
    }
    static bool record(void * ev, void * stream) {
        return g_mock->record((mock_event *) ev, (mock_stream *) stream);
    }
    static bool query(void * ev) {
        return g_mock->query((mock_event *) ev);
    }
    static void sync(void * ev) {
        g_mock->sync((mock_event *) ev);
    }
};

using mock_stream_event = moe_stream_event<void *, mock_event_ops>;

static void test_fixed_reuse_after_stream_destroy() {
    mock_runtime rt;
    g_mock = &rt;

    mock_stream stream;
    stream.id = 1;
    mock_stream_event ev;
    CHECK(ev.ensure());
    void * old_event = ev.ev;
    CHECK(ev.record(&stream));
    CHECK(!ev.query());   // in flight
    CHECK(ev.retire(&stream));
    CHECK(ev.ev == nullptr);
    CHECK(!ev.owns(&stream));
    CHECK(rt.sync_calls == 1);
    CHECK(rt.destroy_calls == 1);
    rt.destroy_stream(&stream);

    rt.reuse_stream(&stream, 2);
    CHECK(ev.ensure());
    CHECK(ev.ev != old_event);
    CHECK(ev.record(&stream));
    rt.complete_all();
    CHECK(ev.query());
    CHECK(ev.retire(&stream));
    rt.destroy_stream(&stream);

    CHECK(rt.faults == 0);
    CHECK(rt.create_calls == 2);
    CHECK(rt.destroy_calls == 2);
    CHECK(rt.sync_calls == 2);
}

static void test_fixed_query_success_keeps_stream_owner() {
    mock_runtime rt;
    g_mock = &rt;

    mock_stream stream;
    stream.id = 3;
    mock_stream_event ev;
    CHECK(ev.ensure());
    CHECK(ev.record(&stream));
    rt.complete_all();
    CHECK(ev.query());
    CHECK(ev.owns(&stream));   // completed event still owns the recording stream
    CHECK(ev.retire(&stream));
    CHECK(rt.sync_calls == 1);
    rt.destroy_stream(&stream);
    CHECK(rt.faults == 0);
}

static void test_fixed_active_same_device_contexts() {
    mock_runtime rt;
    g_mock = &rt;

    mock_stream stream_a;
    mock_stream stream_b;
    stream_a.id = 10;
    stream_b.id = 11;

    mock_stream_event ev_a;
    mock_stream_event ev_b;
    CHECK(ev_a.ensure());
    CHECK(ev_b.ensure());
    CHECK(ev_a.record(&stream_a));
    CHECK(ev_b.record(&stream_b));

    CHECK(ev_a.retire(&stream_a));
    rt.destroy_stream(&stream_a);
    CHECK(ev_b.ev != nullptr);
    CHECK(ev_b.owns(&stream_b));
    rt.complete_all();
    CHECK(ev_b.query());
    CHECK(ev_b.retire(&stream_b));
    rt.destroy_stream(&stream_b);

    // A shared per-device event re-recorded by a second context belongs to the latest stream.
    mock_stream stream_c;
    mock_stream stream_d;
    stream_c.id = 12;
    stream_d.id = 13;
    mock_stream_event shared;
    CHECK(shared.ensure());
    CHECK(shared.record(&stream_c));
    CHECK(shared.record(&stream_d));
    CHECK(!shared.retire(&stream_c));
    rt.destroy_stream(&stream_c);
    CHECK(shared.owns(&stream_d));
    CHECK(shared.retire(&stream_d));
    rt.destroy_stream(&stream_d);

    CHECK(rt.faults == 0);
}

static void test_fixed_double_destroy_is_safe() {
    mock_runtime rt;
    g_mock = &rt;

    mock_stream stream;
    stream.id = 20;
    mock_stream_event ev;
    CHECK(ev.ensure());
    CHECK(ev.record(&stream));
    CHECK(ev.retire(&stream));
    CHECK(!ev.retire(&stream));
    CHECK(!ev.destroy_now());
    rt.destroy_stream(&stream);
    CHECK(rt.destroy_calls == 1);
    CHECK(rt.faults == 0);

    mock_stream stream2;
    stream2.id = 21;
    mock_stream_event ev2;
    CHECK(ev2.ensure());
    CHECK(ev2.record(&stream2));
    CHECK(ev2.destroy_now());
    CHECK(!ev2.destroy_now());
    rt.destroy_stream(&stream2);
    CHECK(rt.destroy_calls == 2);
    CHECK(rt.faults == 0);
}

static void test_fixed_many_context_cycles() {
    mock_runtime rt;
    g_mock = &rt;

    mock_stream streams[2];
    streams[0].id = 100;
    streams[1].id = 101;
    mock_stream_event events[2];
    for (int cycle = 0; cycle < 64; ++cycle) {
        const int idx = cycle & 1;
        mock_stream & stream = streams[idx];
        mock_stream_event & ev = events[idx];
        if (!stream.alive) {
            rt.reuse_stream(&stream, 200 + cycle);
        }
        CHECK(ev.ensure());
        CHECK(ev.record(&stream));
        rt.complete_all();
        CHECK(ev.query());
        CHECK(ev.retire(&stream));
        rt.destroy_stream(&stream);
    }
    CHECK(rt.faults == 0);
    CHECK(rt.create_calls == 64);
    CHECK(rt.destroy_calls == 64);
}

static void test_legacy_raw_event_fails() {
    mock_runtime rt;
    g_mock = &rt;

    mock_stream stream;
    stream.id = 30;
    void * raw = mock_event_ops::create();
    CHECK(mock_event_ops::record(raw, &stream));
    rt.complete_all();
    CHECK(mock_event_ops::query(raw));

    // Old code leaves the event alive and does not retire it before stream destruction.
    rt.destroy_stream(&stream, /*enforce_no_live_event=*/false);
    rt.reuse_stream(&stream, 31);
    CHECK(!mock_event_ops::query(raw));
    CHECK(rt.faults == 1);
    CHECK(rt.last_fault == "stale_query");
}

struct mock_bounce_entry {
    int               owner_ctx = -1;
    mock_stream_event ev;
    bool              busy = false;
    bool              reading = false;
};

static bool mock_bounce_record(mock_bounce_entry & e, mock_stream * stream, int ctx_id) {
    if (!e.ev.ensure() || !e.ev.record(stream)) {
        e.busy = false;
        return false;
    }
    e.owner_ctx = ctx_id;
    e.busy = true;
    return true;
}

static bool mock_bounce_acquire_query(mock_bounce_entry & e) {
    if (e.reading) {
        return false;
    }
    if (e.busy) {
        if (e.ev.ev == nullptr || !e.ev.recorded) {
            e.busy = false;
        } else {
            if (!e.ev.query()) {
                return false;
            }
            e.busy = false;
        }
    }
    return true;
}

static void mock_bounce_retire_stream(std::vector<mock_bounce_entry> & ring, mock_stream * stream) {
    for (mock_bounce_entry & e : ring) {
        if (e.ev.retire(stream)) {
            e.busy = false;
        }
    }
}

static void test_fixed_bounce_ring_stream_destroy(bool shared_ring) {
    mock_runtime rt;
    g_mock = &rt;

    // Context A records busy bounce work on S1; surviving context C records busy work on S2.
    // Model stays alive: S1 is destroyed before context B enters bounce acquire.
    mock_stream s1; s1.id = shared_ring ? 301 : 401;
    mock_stream s2; s2.id = shared_ring ? 302 : 402;

    std::vector<mock_bounce_entry> dev_shared(2);
    std::vector<mock_bounce_entry> table0_own(2);
    std::vector<mock_bounce_entry> table1_own(2);

    auto & ring_a = shared_ring ? dev_shared : table0_own;
    auto & ring_c = shared_ring ? dev_shared : table1_own;
    const size_t slot_a = 0;
    const size_t slot_c = 1;

    CHECK(mock_bounce_record(ring_a[slot_a], &s1, /*ctx A*/ 1));
    CHECK(mock_bounce_record(ring_c[slot_c], &s2, /*ctx C*/ 3));

    // Host sync already completed the H2D for S1, yet `busy` remains true and the event still
    // owns S1 until stream destruction retires it.
    rt.complete_all();
    CHECK(ring_a[slot_a].busy);
    CHECK(ring_a[slot_a].ev.owns(&s1));
    CHECK(ring_c[slot_c].busy);
    CHECK(ring_c[slot_c].ev.owns(&s2));

    // Context A teardown retires S1 across both shared and per-table bounce rings.
    mock_bounce_retire_stream(dev_shared, &s1);
    mock_bounce_retire_stream(table0_own, &s1);
    mock_bounce_retire_stream(table1_own, &s1);
    rt.destroy_stream(&s1);

    // Context B acquires from the same ring: slot_a must be reusable with ZERO stale queries.
    const int queries_before = rt.query_calls;
    CHECK(mock_bounce_acquire_query(ring_a[slot_a]));
    CHECK(rt.query_calls == queries_before);
    CHECK(ring_a[slot_a].ev.ev == nullptr);
    CHECK(!ring_a[slot_a].busy);

    // Surviving context C's busy entry on S2 MUST remain intact and queryable.
    CHECK(ring_c[slot_c].ev.ev != nullptr);
    CHECK(ring_c[slot_c].ev.owns(&s2));
    CHECK(ring_c[slot_c].busy);
    CHECK(mock_bounce_acquire_query(ring_c[slot_c]));
    CHECK(rt.query_calls == queries_before + 1);
    CHECK(!ring_c[slot_c].busy);

    // Context B reuses slot_a on a reused stream object (new generation) cleanly.
    rt.reuse_stream(&s1, shared_ring ? 303 : 403);
    CHECK(mock_bounce_record(ring_a[slot_a], &s1, /*ctx B*/ 2));
    CHECK(ring_a[slot_a].ev.owns(&s1));
    CHECK(ring_a[slot_a].busy);

    mock_bounce_retire_stream(dev_shared, &s1);
    mock_bounce_retire_stream(table0_own, &s1);
    mock_bounce_retire_stream(table1_own, &s1);
    rt.destroy_stream(&s1);

    mock_bounce_retire_stream(dev_shared, &s2);
    mock_bounce_retire_stream(table0_own, &s2);
    mock_bounce_retire_stream(table1_own, &s2);
    rt.destroy_stream(&s2);

    CHECK(rt.faults == 0);
}

static void test_legacy_bounce_ring_stale_query_fails(bool shared_ring) {
    mock_runtime rt;
    g_mock = &rt;

    mock_stream s1; s1.id = shared_ring ? 501 : 601;
    std::vector<mock_bounce_entry> dev_shared(1);
    std::vector<mock_bounce_entry> table0_own(1);
    auto & ring = shared_ring ? dev_shared : table0_own;

    CHECK(mock_bounce_record(ring[0], &s1, /*ctx A*/ 1));
    rt.complete_all();
    // Legacy bug: moe_cache_stream_destroyed did NOT retire shared or per-table bounce ring events.
    rt.destroy_stream(&s1, /*enforce_no_live_event=*/false);
    // Next context enters bounce acquire and queries the stale drain event.
    CHECK(!mock_bounce_acquire_query(ring[0]));
    CHECK(rt.faults == 1);
    CHECK(rt.last_fault == "stale_query");
}

static int run_legacy_mode() {
    mock_runtime rt;
    g_mock = &rt;

    mock_stream stream;
    stream.id = 40;
    void * raw = mock_event_ops::create();
    CHECK(mock_event_ops::record(raw, &stream));
    rt.complete_all();
    CHECK(mock_event_ops::query(raw));
    rt.destroy_stream(&stream, /*enforce_no_live_event=*/false);
    const bool query_ok = mock_event_ops::query(raw);
    std::printf("LEGACY PATH: query_ok=%d fault=%s\n", query_ok ? 1 : 0, rt.last_fault.c_str());
    return query_ok ? 0 : 1;
}

static int run_legacy_bounce_mode(bool shared_ring) {
    mock_runtime rt;
    g_mock = &rt;

    mock_stream s1; s1.id = shared_ring ? 701 : 702;
    std::vector<mock_bounce_entry> ring(1);
    CHECK(mock_bounce_record(ring[0], &s1, /*ctx A*/ 1));
    rt.complete_all();
    rt.destroy_stream(&s1, /*enforce_no_live_event=*/false);
    const bool ok = mock_bounce_acquire_query(ring[0]);
    std::printf("LEGACY BOUNCE (%s): query_ok=%d fault=%s\n",
                shared_ring ? "shared" : "per-table", ok ? 1 : 0, rt.last_fault.c_str());
    return ok ? 0 : 1;
}

// -------------------------------------------------------------------------
// Span ring (shared row 0), pool slot_ev, cold_stream_ev, sink post_compute,
// and split_cold lifetime tests (Stage 5 P1 closure).
// -------------------------------------------------------------------------

struct mock_span_buf {
    mock_stream_event ev_dev[4];
    mock_stream *     ev_stream[4] = {};
    uint32_t          ev_mask      = 0;
    int               ev_device    = -1;
    bool              busy         = false;
    bool              reading      = false;
};

static bool mock_span_record(mock_span_buf & b, int phys, mock_stream * stream) {
    if (!b.ev_dev[phys].ensure() || !b.ev_dev[phys].record(stream)) {
        return false;
    }
    b.ev_mask |= (1u << (unsigned) phys);
    b.ev_stream[phys] = stream;
    b.ev_device = phys;
    b.busy = true;
    return true;
}

static bool mock_span_poll_drained(mock_span_buf & b) {
    if (b.reading) {
        return false;
    }
    if (b.ev_mask == 0) {
        b.busy = false;
        return true;
    }
    uint32_t mask = b.ev_mask;
    for (int d = 0; d < 4 && mask != 0; ++d) {
        const uint32_t bit = 1u << (unsigned) d;
        if ((mask & bit) == 0) {
            continue;
        }
        mask &= ~bit;
        if (b.ev_dev[d].ev == nullptr || !b.ev_dev[d].recorded) {
            b.ev_mask &= ~bit;
            b.ev_stream[d] = nullptr;
            continue;
        }
        if (b.ev_dev[d].query()) {
            b.ev_mask &= ~bit;
            b.ev_stream[d] = nullptr;
        }
    }
    if (b.ev_mask == 0) {
        b.busy = false;
        return true;
    }
    return false;
}

static int mock_span_retire_stream(mock_span_buf grid[4][2], const int used[4], int phys, mock_stream * stream) {
    int retired = 0;
    const uint32_t bit = 1u << (unsigned) phys;
    for (int row = 0; row < 4; ++row) {
        for (int i = 0; i < used[row]; ++i) {
            mock_span_buf & b = grid[row][i];
            if (b.ev_dev[phys].retire(stream)) {
                b.ev_stream[phys] = nullptr;
                b.ev_mask &= ~bit;
                if (b.ev_device == phys) {
                    b.ev_device = -1;
                }
                if (b.ev_mask == 0 && !b.reading) {
                    b.busy = false;
                }
                ++retired;
            }
        }
    }
    return retired;
}

static void test_fixed_span_ring_shared_row0() {
    mock_runtime rt;
    g_mock = &rt;

    // Shared span ring places all devices in row 0; dev 1's stream A is destroyed while dev 0's
    // surviving stream C stays active on the same buffer entry (and another entry on dev 1).
    mock_span_buf grid[4][2];
    const int used[4] = { 2, 0, 0, 0 };
    mock_stream s_a; s_a.id = 801;
    mock_stream s_c_dev0; s_c_dev0.id = 802;
    mock_stream s_c_dev1; s_c_dev1.id = 803;

    CHECK(mock_span_record(grid[0][0], /*phys=*/1, &s_a));
    CHECK(mock_span_record(grid[0][0], /*phys=*/0, &s_c_dev0));
    CHECK(mock_span_record(grid[0][1], /*phys=*/1, &s_c_dev1));
    rt.complete_all();

    // Retiring dev 1 / s_a must scan row 0 even though phys==1, retire only s_a, keep s_c_dev0
    // (so grid[0][0].busy remains true) and keep grid[0][1] intact.
    CHECK(mock_span_retire_stream(grid, used, /*phys=*/1, &s_a) == 1);
    rt.destroy_stream(&s_a);
    CHECK(grid[0][0].ev_dev[1].ev == nullptr);
    CHECK(grid[0][0].ev_stream[1] == nullptr);
    CHECK((grid[0][0].ev_mask & (1u << 1)) == 0u);
    CHECK((grid[0][0].ev_mask & (1u << 0)) != 0u);
    CHECK(grid[0][0].busy);
    CHECK(grid[0][1].ev_dev[1].owns(&s_c_dev1));

    // Context B polls both entries: zero stale queries, surviving streams drain cleanly.
    CHECK(mock_span_poll_drained(grid[0][0]));
    CHECK(!grid[0][0].busy);
    CHECK(mock_span_poll_drained(grid[0][1]));
    CHECK(!grid[0][1].busy);

    // Generation reuse on s_a's address works cleanly on grid[0][0].
    rt.reuse_stream(&s_a, 804);
    CHECK(mock_span_record(grid[0][0], /*phys=*/1, &s_a));
    CHECK(mock_span_retire_stream(grid, used, /*phys=*/1, &s_a) == 1);
    rt.destroy_stream(&s_a);
    CHECK(mock_span_retire_stream(grid, used, /*phys=*/0, &s_c_dev0) == 1);
    rt.destroy_stream(&s_c_dev0);
    CHECK(mock_span_retire_stream(grid, used, /*phys=*/1, &s_c_dev1) == 1);
    rt.destroy_stream(&s_c_dev1);
    CHECK(rt.faults == 0);
}

struct mock_host_pool {
    static constexpr int MAX_COLD_DIRTY_STREAMS = 8;
    struct cold_stream_fence {
        mock_stream *     stream = nullptr;
        mock_stream_event ev[2];
        int               next = 0;
    };
    int slots = 2;
    uint32_t sink_dev_mask = 0x3u;
    std::vector<mock_stream_event> slot_ev;
    std::vector<uint32_t> slot_need_cold_drain;
    cold_stream_fence cold_fences[4][MAX_COLD_DIRTY_STREAMS];
    int               cold_fence_count[4]                                  = {};
    bool              cold_stream_dirty[4]                                 = {};
    mock_stream *     cold_stream_dirty_streams[4][MAX_COLD_DIRTY_STREAMS] = {};
    int               cold_stream_dirty_count[4]                           = {};
    bool              cold_stream_dirty_overflow[4]                        = {};

    mock_host_pool() : slot_ev((size_t) slots * 4), slot_need_cold_drain((size_t) slots, 0u) {}

    void clear_all_cold_dirty(int d) {
        for (int i = 0; i < MAX_COLD_DIRTY_STREAMS; ++i) {
            cold_stream_dirty_streams[d][i] = nullptr;
        }
        cold_stream_dirty_count[d]    = 0;
        cold_stream_dirty_overflow[d] = false;
        cold_stream_dirty[d]          = false;
    }

    void mark_cold_dirty(int d, mock_stream * st) {
        if (st == nullptr) {
            cold_stream_dirty_overflow[d] = true;
        } else {
            bool found = false;
            const int n = cold_stream_dirty_count[d];
            for (int i = 0; i < n; ++i) {
                if (cold_stream_dirty_streams[d][i] == st) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (n < MAX_COLD_DIRTY_STREAMS) {
                    cold_stream_dirty_streams[d][n] = st;
                    cold_stream_dirty_count[d]      = n + 1;
                } else {
                    cold_stream_dirty_overflow[d] = true;
                }
            }
        }
        cold_stream_dirty[d] = true;
    }

    bool has_cold_dirty_stream(int d, mock_stream * st) const {
        if (st == nullptr) { return false; }
        const int n = cold_stream_dirty_count[d];
        for (int i = 0; i < n; ++i) {
            if (cold_stream_dirty_streams[d][i] == st) {
                return true;
            }
        }
        return false;
    }

    void clear_cold_dirty_stream(int d, mock_stream * st) {
        if (st == nullptr) { return; }
        int n = cold_stream_dirty_count[d];
        for (int i = 0; i < n; ) {
            if (cold_stream_dirty_streams[d][i] == st) {
                for (int m = i + 1; m < n; ++m) {
                    cold_stream_dirty_streams[d][m - 1] = cold_stream_dirty_streams[d][m];
                }
                --n;
                cold_stream_dirty_streams[d][n] = nullptr;
            } else {
                ++i;
            }
        }
        cold_stream_dirty_count[d] = n;
        cold_stream_dirty[d] = (n > 0 || cold_stream_dirty_overflow[d]);
    }

    bool record_slot(int s, int d, mock_stream * st) {
        const size_t idx = (size_t) s * 4 + (size_t) d;
        return slot_ev[idx].ensure() && slot_ev[idx].record(st);
    }
    bool slot_drained(int s) const {
        for (int d = 0; d < 4; ++d) {
            const size_t idx = (size_t) s * 4 + (size_t) d;
            if (slot_ev[idx].ev == nullptr || !slot_ev[idx].recorded) {
                continue;
            }
            if (!slot_ev[idx].query()) {
                return false;
            }
        }
        if (s >= 0 && (size_t) s < slot_need_cold_drain.size() && slot_need_cold_drain[(size_t) s] != 0u) {
            if (!cold_drained(slot_need_cold_drain[(size_t) s])) {
                return false;
            }
        }
        return true;
    }
    bool fence_cold_streams_on_slot(int s, int skip_dev) {
        for (int d = 0; d < 4; ++d) {
            if (d == skip_dev || (sink_dev_mask & (1u << d)) == 0u) { continue; }
            mock_stream * snap[MAX_COLD_DIRTY_STREAMS] = {};
            int n_snap = 0;
            for (int i = 0; i < cold_fence_count[d]; ++i) {
                mock_stream * st = cold_fences[d][i].stream;
                if (st != nullptr) { snap[n_snap++] = st; }
            }
            if (n_snap == 0) { continue; }
            const size_t ev_idx = (s >= 0) ? ((size_t) s * 4 + (size_t) d) : slot_ev.size();
            const bool ev_idx_ok = (s >= 0 && ev_idx < slot_ev.size());
            if (n_snap == 1 && ev_idx_ok && ev_drained(slot_ev[ev_idx])) {
                if (!record_slot(s, d, snap[0])) {
                    mark_cold_dirty(d, snap[0]);
                    if (s >= 0 && (size_t) s < slot_need_cold_drain.size()) {
                        slot_need_cold_drain[(size_t) s] |= (1u << d);
                    }
                    return false;
                }
                (void) record_cold(d, snap[0]);
            } else {
                for (int i = 0; i < n_snap; ++i) {
                    (void) record_cold(d, snap[i]);
                }
                if (s >= 0 && (size_t) s < slot_need_cold_drain.size()) {
                    slot_need_cold_drain[(size_t) s] |= (1u << d);
                }
            }
        }
        return true;
    }
    static bool ev_drained(const mock_stream_event & e) {
        return e.ev == nullptr || !e.recorded || e.query();
    }
    int find_cold_fence(int d, mock_stream * st) const {
        for (int i = 0; i < cold_fence_count[d]; ++i) {
            if (cold_fences[d][i].stream == st) { return i; }
        }
        return -1;
    }
    bool record_cold(int d, mock_stream * st) {
        if (st == nullptr) {
            mark_cold_dirty(d, st);
            return false;
        }
        int idx = find_cold_fence(d, st);
        if (idx < 0) {
            const int n = cold_fence_count[d];
            if (n < MAX_COLD_DIRTY_STREAMS) {
                idx = n;
                cold_fence_count[d] = n + 1;
                cold_fences[d][idx] = cold_stream_fence{};
                cold_fences[d][idx].stream = st;
            } else {
                int evict_idx = -1;
                for (int i = 0; i < MAX_COLD_DIRTY_STREAMS; ++i) {
                    const auto & cf = cold_fences[d][i];
                    if (!has_cold_dirty_stream(d, cf.stream) &&
                        ev_drained(cf.ev[0]) && ev_drained(cf.ev[1])) {
                        evict_idx = i;
                        break;
                    }
                }
                if (evict_idx < 0) {
                    for (int i = 0; i < MAX_COLD_DIRTY_STREAMS; ++i) {
                        if (!has_cold_dirty_stream(d, cold_fences[d][i].stream)) {
                            evict_idx = i;
                            break;
                        }
                    }
                    if (evict_idx < 0) { evict_idx = 0; }
                    auto & fe = cold_fences[d][evict_idx];
                    for (int k = 0; k < 2; ++k) {
                        if (fe.ev[k].ev != nullptr && fe.ev[k].recorded) {
                            g_mock->sync((mock_event *) fe.ev[k].ev);
                            fe.ev[k].recorded = false;
                        }
                    }
                }
                auto & fe = cold_fences[d][evict_idx];
                (void) fe.ev[0].destroy_now();
                (void) fe.ev[1].destroy_now();
                for (int m = evict_idx + 1; m < MAX_COLD_DIRTY_STREAMS; ++m) {
                    cold_fences[d][m - 1] = cold_fences[d][m];
                }
                idx = MAX_COLD_DIRTY_STREAMS - 1;
                cold_fences[d][idx] = cold_stream_fence{};
                cold_fences[d][idx].stream = st;
            }
        }
        auto & f = cold_fences[d][idx];
        int slot_k = -1;
        if (ev_drained(f.ev[0])) {
            slot_k = 0;
        } else if (ev_drained(f.ev[1])) {
            slot_k = 1;
        } else {
            const int oldest = (f.next & 1);
            g_mock->sync((mock_event *) f.ev[oldest].ev);
            f.ev[oldest].recorded = false;
            slot_k = oldest;
        }
        if (!f.ev[slot_k].ensure() || !f.ev[slot_k].record(st)) {
            mark_cold_dirty(d, st);
            return false;
        }
        f.next = (slot_k + 1) & 1;
        clear_cold_dirty_stream(d, st);
        return true;
    }
    bool cold_drained(uint32_t mask) const {
        for (int d = 0; d < 4; ++d) {
            if ((mask & (1u << d)) == 0u) { continue; }
            if (cold_stream_dirty[d]) { return false; }
            for (int i = 0; i < cold_fence_count[d]; ++i) {
                const auto & f = cold_fences[d][i];
                if (!ev_drained(f.ev[0]) || !ev_drained(f.ev[1])) { return false; }
            }
        }
        return true;
    }
    int retire_stream(int d, mock_stream * st, int * out_cold, bool legacy_clear_any_dirty = false) {
        int slot_ret = 0;
        for (int s = 0; s < slots; ++s) {
            const size_t idx = (size_t) s * 4 + (size_t) d;
            if (slot_ev[idx].retire(st)) {
                ++slot_ret;
            }
        }
        int cold_ret = 0;
        int n_cf = cold_fence_count[d];
        bool cold_stream_match = false;
        for (int i = 0; i < n_cf; ) {
            auto & cf = cold_fences[d][i];
            if (cf.ev[0].retire(st)) { ++cold_ret; }
            if (cf.ev[1].retire(st)) { ++cold_ret; }
            if (cf.stream == st) {
                if (cf.ev[0].ev != nullptr) {
                    (void) cf.ev[0].destroy_now();
                }
                if (cf.ev[1].ev != nullptr) {
                    (void) cf.ev[1].destroy_now();
                }
                cold_stream_match = true;
                for (int m = i + 1; m < n_cf; ++m) {
                    cold_fences[d][m - 1] = cold_fences[d][m];
                }
                --n_cf;
                cold_fences[d][n_cf] = cold_stream_fence{};
            } else {
                ++i;
            }
        }
        cold_fence_count[d] = n_cf;
        const bool was_dirty = has_cold_dirty_stream(d, st);
        if (legacy_clear_any_dirty) {
            if (cold_stream_match && cold_stream_dirty[d]) {
                clear_all_cold_dirty(d);
            }
        } else {
            if (was_dirty) {
                clear_cold_dirty_stream(d, st);
            }
        }
        if (out_cold != nullptr) {
            *out_cold += cold_ret;
        }
        return slot_ret;
    }
};

static void test_fixed_pool_slot_and_cold_stream() {
    mock_runtime rt;
    g_mock = &rt;

    mock_host_pool pool;
    mock_stream s_a; s_a.id = 810;
    mock_stream s_c; s_c.id = 811;

    CHECK(pool.record_slot(0, 0, &s_a));
    CHECK(pool.record_slot(1, 0, &s_c));
    CHECK(pool.record_cold(0, &s_a));
    pool.mark_cold_dirty(0, &s_a); // simulate capturing/failed cold record on s_a
    rt.complete_all();

    int cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_a, &cold_ret) == 1);
    CHECK(cold_ret == 1);
    rt.destroy_stream(&s_a);

    // Slot 0 is now retired (no stale query); slot 1 on surviving s_c stays intact and queryable.
    const int q_before = rt.query_calls;
    CHECK(pool.slot_drained(0));
    CHECK(rt.query_calls == q_before);
    CHECK(pool.slot_ev[1 * 4 + 0].owns(&s_c));
    CHECK(pool.slot_drained(1));
    CHECK(rt.query_calls == q_before + 1);

    // cold_stream_dirty owned by s_a must be cleared and its fence removed so pool is not wedged.
    CHECK(pool.cold_fence_count[0] == 0);
    CHECK(!pool.cold_stream_dirty[0]);
    CHECK(pool.cold_stream_dirty_count[0] == 0);
    CHECK(!pool.cold_stream_dirty_overflow[0]);
    CHECK(pool.cold_drained(1u));

    // Reuse stream address with new generation.
    rt.reuse_stream(&s_a, 812);
    CHECK(pool.record_slot(0, 0, &s_a));
    CHECK(pool.record_cold(0, &s_a));
    cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_a, &cold_ret) == 1);
    CHECK(cold_ret == 1);
    rt.destroy_stream(&s_a);
    CHECK(pool.retire_stream(0, &s_c, &cold_ret) == 1);
    rt.destroy_stream(&s_c);
    CHECK(rt.faults == 0);
}

static void test_fixed_cold_dirty_cross_stream_isolation() {
    mock_runtime rt;
    g_mock = &rt;

    mock_host_pool pool;
    mock_stream s_a; s_a.id = 815;
    mock_stream s_c; s_c.id = 816;

    // Stream A records cold fence so cold_fences[0] holds s_a.
    CHECK(pool.record_cold(0, &s_a));
    // Stream C fails to record a slot fence after submitting work on the same device/pool;
    // cold_fences[0] still holds A, while dirty belongs to surviving stream C.
    pool.mark_cold_dirty(0, &s_c);
    CHECK(pool.find_cold_fence(0, &s_a) >= 0);
    CHECK(pool.cold_stream_dirty[0]);
    CHECK(pool.cold_stream_dirty_count[0] == 1);
    CHECK(!pool.cold_stream_dirty_overflow[0]);
    CHECK(pool.has_cold_dirty_stream(0, &s_c));

    // A later successful cold fence on A must NOT clear C's dirty flag or overwrite pending ev.
    CHECK(pool.record_cold(0, &s_a));
    CHECK(rt.pending_overwrites == 0);
    CHECK(pool.cold_stream_dirty[0]);
    CHECK(pool.cold_stream_dirty_count[0] == 1);
    CHECK(!pool.cold_drained(1u));

    // Destroying A retires A's cold fence events and removes A's slot,
    // but must preserve C's dirty flag so slot reclamation stays blocked.
    int cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_a, &cold_ret) == 0);
    CHECK(cold_ret == 2); // s_a recorded twice while first event was still pending (double-buffered)
    rt.destroy_stream(&s_a);
    CHECK(pool.find_cold_fence(0, &s_a) < 0);
    CHECK(pool.cold_fence_count[0] == 0);
    CHECK(pool.cold_stream_dirty[0]);
    CHECK(pool.cold_stream_dirty_count[0] == 1);
    CHECK(pool.has_cold_dirty_stream(0, &s_c));
    CHECK(!pool.cold_drained(1u));

    // Once C itself completes and is retired, drain opens without inflating retired_cold.
    cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_c, &cold_ret) == 0);
    CHECK(cold_ret == 0); // pure dirty-owner sync/clear must not inflate retired_cold event count
    rt.destroy_stream(&s_c);
    CHECK(!pool.cold_stream_dirty[0]);
    CHECK(pool.cold_stream_dirty_count[0] == 0);
    CHECK(!pool.cold_stream_dirty_overflow[0]);
    CHECK(pool.cold_drained(1u));

    // Multi-stream dirty {C2, D} recovery path 1 (per-stream completion, NO pending overwrite):
    // C2 re-records (pending), then D re-records (pending); dirty clears, drained stays false.
    mock_stream s_c2; s_c2.id = 817;
    mock_stream s_d;  s_d.id  = 818;
    pool.mark_cold_dirty(0, &s_c2);
    pool.mark_cold_dirty(0, &s_d);
    pool.mark_cold_dirty(0, &s_c2); // duplicate mark must not grow set
    CHECK(pool.cold_stream_dirty[0]);
    CHECK(pool.cold_stream_dirty_count[0] == 2);
    CHECK(!pool.cold_stream_dirty_overflow[0]);
    CHECK(pool.record_cold(0, &s_c2)); // C2 pending
    CHECK(pool.cold_stream_dirty[0]);
    CHECK(pool.cold_stream_dirty_count[0] == 1);
    CHECK(!pool.has_cold_dirty_stream(0, &s_c2));
    CHECK(pool.has_cold_dirty_stream(0, &s_d));
    CHECK(!pool.cold_drained(1u));
    CHECK(pool.record_cold(0, &s_d));  // D pending (separate slot, must NOT overwrite C2)
    CHECK(rt.pending_overwrites == 0);
    CHECK(!pool.cold_stream_dirty[0]);
    CHECK(pool.cold_stream_dirty_count[0] == 0);
    CHECK(pool.cold_fence_count[0] == 2);
    CHECK(!pool.cold_drained(1u));
    // Subcase 1: complete D ONLY while C2 is still pending -> drain MUST stay blocked.
    rt.complete_stream(&s_d);
    CHECK(!pool.cold_drained(1u));
    // Now complete C2 -> drain recovers cleanly.
    rt.complete_stream(&s_c2);
    CHECK(pool.cold_drained(1u));

    // Subcase 2: {C2, D} both re-recorded pending, retire & destroy D ONLY while C2 stays pending.
    pool.mark_cold_dirty(0, &s_c2);
    pool.mark_cold_dirty(0, &s_d);
    CHECK(pool.record_cold(0, &s_c2));
    CHECK(pool.record_cold(0, &s_d));
    CHECK(rt.pending_overwrites == 0);
    CHECK(!pool.cold_stream_dirty[0]);
    CHECK(!pool.cold_drained(1u));
    cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_d, &cold_ret) == 0);
    CHECK(cold_ret == 1);
    rt.destroy_stream(&s_d);
    CHECK(pool.find_cold_fence(0, &s_d) < 0);
    CHECK(pool.find_cold_fence(0, &s_c2) >= 0);
    CHECK(!pool.cold_drained(1u)); // C2 still pending!
    rt.complete_stream(&s_c2);
    CHECK(pool.cold_drained(1u));
    cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_c2, &cold_ret) == 0);
    CHECK(cold_ret == 1);
    rt.destroy_stream(&s_c2);
    CHECK(pool.cold_fence_count[0] == 0);
    CHECK(pool.cold_drained(1u));

    // Same-stream double-buffer + 3rd-record oldest-sync fallback (zero pending overwrites).
    rt.reuse_stream(&s_c2, 819);
    CHECK(pool.record_cold(0, &s_c2)); // ev[0] pending
    CHECK(pool.record_cold(0, &s_c2)); // ev[1] pending
    const int syncs_before_3rd = rt.sync_calls;
    CHECK(pool.record_cold(0, &s_c2)); // syncs oldest ev[0], re-records ev[0]
    CHECK(rt.sync_calls == syncs_before_3rd + 1);
    CHECK(rt.pending_overwrites == 0);
    rt.complete_stream(&s_c2);
    CHECK(pool.cold_drained(1u));
    cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_c2, &cold_ret) == 0);
    CHECK(cold_ret == 2);
    rt.destroy_stream(&s_c2);

    // Multi-stream dirty {C3, D3} recovery path 2: retiring C3 then D3 sequentially.
    mock_stream s_c3; s_c3.id = 822;
    mock_stream s_d3; s_d3.id = 823;
    pool.mark_cold_dirty(0, &s_c3);
    pool.mark_cold_dirty(0, &s_d3);
    CHECK(pool.cold_stream_dirty_count[0] == 2);
    cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_c3, &cold_ret) == 0);
    CHECK(cold_ret == 0);
    rt.destroy_stream(&s_c3);
    CHECK(pool.cold_stream_dirty[0]);
    CHECK(pool.cold_stream_dirty_count[0] == 1);
    CHECK(pool.has_cold_dirty_stream(0, &s_d3));
    CHECK(!pool.cold_drained(1u));
    cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_d3, &cold_ret) == 0);
    CHECK(cold_ret == 0);
    rt.destroy_stream(&s_d3);
    CHECK(pool.cold_fence_count[0] == 0);
    CHECK(!pool.cold_stream_dirty[0]);
    CHECK(pool.cold_stream_dirty_count[0] == 0);
    CHECK(!pool.cold_stream_dirty_overflow[0]);
    CHECK(pool.cold_drained(1u));

    // > MAX_COLD_DIRTY_STREAMS distinct active fence streams (FIFO sync fallback, no overwrite).
    mock_stream fence_streams[mock_host_pool::MAX_COLD_DIRTY_STREAMS + 1];
    for (int i = 0; i < mock_host_pool::MAX_COLD_DIRTY_STREAMS; ++i) {
        fence_streams[i].id = 860 + i;
        CHECK(pool.record_cold(0, &fence_streams[i]));
    }
    CHECK(pool.cold_fence_count[0] == mock_host_pool::MAX_COLD_DIRTY_STREAMS);
    const int syncs_before_evict = rt.sync_calls;
    fence_streams[mock_host_pool::MAX_COLD_DIRTY_STREAMS].id = 870;
    CHECK(pool.record_cold(0, &fence_streams[mock_host_pool::MAX_COLD_DIRTY_STREAMS]));
    CHECK(rt.sync_calls >= syncs_before_evict + 1);
    CHECK(rt.pending_overwrites == 0);
    CHECK(pool.cold_fence_count[0] == mock_host_pool::MAX_COLD_DIRTY_STREAMS);
    CHECK(pool.find_cold_fence(0, &fence_streams[0]) < 0);
    CHECK(pool.find_cold_fence(0, &fence_streams[mock_host_pool::MAX_COLD_DIRTY_STREAMS]) >= 0);
    // Clean up all fence streams (stream 0 already had its event destroyed on eviction).
    for (int i = 0; i < mock_host_pool::MAX_COLD_DIRTY_STREAMS + 1; ++i) {
        cold_ret = 0;
        (void) pool.retire_stream(0, &fence_streams[i], &cold_ret);
        rt.destroy_stream(&fence_streams[i]);
    }
    CHECK(pool.cold_fence_count[0] == 0);
    CHECK(pool.cold_drained(1u));

    // Overflow safety: > MAX_COLD_DIRTY_STREAMS keeps dirty=true until full clear.
    mock_stream extra_streams[mock_host_pool::MAX_COLD_DIRTY_STREAMS + 1];
    for (int i = 0; i < mock_host_pool::MAX_COLD_DIRTY_STREAMS + 1; ++i) {
        extra_streams[i].id = 840 + i;
        pool.mark_cold_dirty(0, &extra_streams[i]);
    }
    CHECK(pool.cold_stream_dirty_count[0] == mock_host_pool::MAX_COLD_DIRTY_STREAMS);
    CHECK(pool.cold_stream_dirty_overflow[0]);
    CHECK(pool.cold_stream_dirty[0]);
    for (int i = 0; i < mock_host_pool::MAX_COLD_DIRTY_STREAMS + 1; ++i) {
        pool.clear_cold_dirty_stream(0, &extra_streams[i]);
    }
    CHECK(pool.cold_stream_dirty_count[0] == 0);
    CHECK(pool.cold_stream_dirty_overflow[0]);
    CHECK(pool.cold_stream_dirty[0]);
    CHECK(!pool.cold_drained(1u));
    pool.clear_all_cold_dirty(0);
    CHECK(!pool.cold_stream_dirty_overflow[0]);
    CHECK(!pool.cold_stream_dirty[0]);
    CHECK(pool.cold_drained(1u));

    // Explicit nullptr overflow safety: mark_cold_dirty(0, nullptr) latches overflow and blocks
    // drain even after clearing non-null streams; only clear_all_cold_dirty clears it.
    mock_stream s_nonnull; s_nonnull.id = 880;
    pool.mark_cold_dirty(0, &s_nonnull);
    pool.mark_cold_dirty(0, nullptr);
    CHECK(pool.cold_stream_dirty_overflow[0]);
    CHECK(pool.cold_stream_dirty[0]);
    CHECK(!pool.cold_drained(1u));
    pool.clear_cold_dirty_stream(0, &s_nonnull);
    CHECK(pool.cold_stream_dirty_count[0] == 0);
    CHECK(pool.cold_stream_dirty_overflow[0]);
    CHECK(pool.cold_stream_dirty[0]);
    CHECK(!pool.cold_drained(1u));
    pool.clear_all_cold_dirty(0);
    CHECK(!pool.cold_stream_dirty_overflow[0]);
    CHECK(!pool.cold_stream_dirty[0]);
    CHECK(pool.cold_drained(1u));

    CHECK(rt.pending_overwrites == 0);
    CHECK(rt.faults == 0);
}

static void test_fixed_peer_multistream_slot_fence() {
    mock_runtime rt;
    g_mock = &rt;

    mock_host_pool pool;
    pool.sink_dev_mask = (1u << 0) | (1u << 1);
    mock_stream s_c2; s_c2.id = 885;
    mock_stream s_d;  s_d.id  = 886;

    // Peer device 1 has two active fence streams {C2, D}.
    CHECK(pool.record_cold(1, &s_c2));
    CHECK(pool.record_cold(1, &s_d));
    CHECK(pool.cold_fence_count[1] == 2);

    // Device 0 fences peer cold streams onto slot 0 via production helper logic.
    // Must NOT write slot_ev[0, 1] twice; must record each stream in cold_fences[1] and latch
    // slot_need_cold_drain[0] |= (1u << 1).
    CHECK(pool.fence_cold_streams_on_slot(/*s=*/0, /*skip_dev=*/0));
    CHECK(rt.pending_overwrites == 0);
    CHECK(pool.slot_ev[0 * 4 + 1].ev == nullptr);
    CHECK((pool.slot_need_cold_drain[0] & (1u << 1)) != 0u);
    CHECK(!pool.slot_drained(0));

    // Completing ONLY D while C2 stays pending MUST keep slot_drained(0) == false.
    rt.complete_stream(&s_d);
    CHECK(!pool.slot_drained(0));
    // Completing C2 releases slot_drained(0).
    rt.complete_stream(&s_c2);
    CHECK(pool.slot_drained(0));

    // Subcase 2: both re-fenced pending, retire & destroy ONLY D while C2 stays pending.
    CHECK(pool.fence_cold_streams_on_slot(/*s=*/0, /*skip_dev=*/0));
    CHECK(rt.pending_overwrites == 0);
    CHECK(!pool.slot_drained(0));
    int cold_ret = 0;
    CHECK(pool.retire_stream(1, &s_d, &cold_ret) == 0);
    CHECK(cold_ret == 2); // s_d double-buffered ev[0] & ev[1] both pending
    rt.destroy_stream(&s_d);
    CHECK(!pool.slot_drained(0)); // C2 still pending!
    rt.complete_stream(&s_c2);
    CHECK(pool.slot_drained(0));

    // Subcase 3: single-stream peer fast path when slot_ev[0, 1] is drained -> records slot_ev cleanly.
    pool.slot_need_cold_drain[0] = 0u; // slot recycled to state 0
    CHECK(pool.fence_cold_streams_on_slot(/*s=*/0, /*skip_dev=*/0));
    CHECK(rt.pending_overwrites == 0);
    CHECK(pool.slot_ev[0 * 4 + 1].owns(&s_c2));
    CHECK(pool.slot_need_cold_drain[0] == 0u);
    CHECK(!pool.slot_drained(0));

    // Subcase 4: single-stream peer when slot_ev[0, 1] is ALREADY pending on another stream S_other:
    // must NOT overwrite pending slot_ev[0, 1], must latch slot_need_cold_drain[0] |= (1u << 1).
    mock_stream s_other; s_other.id = 887;
    rt.complete_stream(&s_c2);
    CHECK(pool.record_slot(0, 1, &s_other)); // slot_ev[0, 1] pending on s_other
    CHECK(pool.fence_cold_streams_on_slot(/*s=*/0, /*skip_dev=*/0));
    CHECK(rt.pending_overwrites == 0);
    CHECK(pool.slot_ev[0 * 4 + 1].owns(&s_other));
    CHECK((pool.slot_need_cold_drain[0] & (1u << 1)) != 0u);
    CHECK(!pool.slot_drained(0));
    rt.complete_stream(&s_c2);
    CHECK(!pool.slot_drained(0)); // s_other still pending on slot_ev[0, 1]
    rt.complete_stream(&s_other);
    CHECK(pool.slot_drained(0));

    // Clean up all streams and events.
    cold_ret = 0;
    CHECK(pool.retire_stream(1, &s_other, &cold_ret) == 1);
    rt.destroy_stream(&s_other);
    cold_ret = 0;
    CHECK(pool.retire_stream(1, &s_c2, &cold_ret) == 0);
    rt.destroy_stream(&s_c2);
    CHECK(rt.live_events() == 0);
    CHECK(rt.pending_overwrites == 0);
    CHECK(rt.faults == 0);
}

static void test_fixed_cold_record_fail_no_leak() {
    mock_runtime rt;
    g_mock = &rt;

    mock_host_pool pool;
    mock_stream s_other; s_other.id = 890;
    mock_stream s_dirty; s_dirty.id = 891;
    mock_stream s_fail;  s_fail.id  = 892;

    // Surviving stream holds a live pending cold fence; another stream is dirty; overflow latched.
    CHECK(pool.record_cold(0, &s_other));
    pool.mark_cold_dirty(0, &s_dirty);
    pool.mark_cold_dirty(0, nullptr); // latch overflow too

    // Case 1: first cold record on s_fail allocates handle in ensure() then fails record().
    rt.fail_next_record = true;
    CHECK(!pool.record_cold(0, &s_fail));
    const int fail_idx = pool.find_cold_fence(0, &s_fail);
    CHECK(fail_idx >= 0);
    CHECK(pool.cold_fences[0][fail_idx].ev[0].ev != nullptr);
    CHECK(!pool.cold_fences[0][fail_idx].ev[0].recorded);
    CHECK(pool.has_cold_dirty_stream(0, &s_fail));
    CHECK(rt.live_events() == 2); // s_other ev[0] + orphan s_fail ev[0]

    // Retiring s_fail must destroy the orphan handle without inflating retired_cold,
    // while keeping s_other's fence, s_dirty's dirty mark, and overflow intact.
    int cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_fail, &cold_ret) == 0);
    CHECK(cold_ret == 0);
    rt.destroy_stream(&s_fail);
    CHECK(pool.find_cold_fence(0, &s_fail) < 0);
    CHECK(!pool.has_cold_dirty_stream(0, &s_fail));
    CHECK(pool.find_cold_fence(0, &s_other) >= 0);
    CHECK(pool.has_cold_dirty_stream(0, &s_dirty));
    CHECK(pool.cold_stream_dirty_overflow[0]);
    CHECK(pool.cold_stream_dirty[0]);
    CHECK(rt.live_events() == 1); // only s_other's live event remains

    // Case 2: both slots pending, oldest synced (recorded=false), then record() fails on reuse.
    mock_stream s_fail2; s_fail2.id = 893;
    CHECK(pool.record_cold(0, &s_fail2)); // ev[0] pending
    CHECK(pool.record_cold(0, &s_fail2)); // ev[1] pending
    rt.fail_next_record = true;
    CHECK(!pool.record_cold(0, &s_fail2)); // syncs ev[0] (recorded=false), then record fails
    const int fail2_idx = pool.find_cold_fence(0, &s_fail2);
    CHECK(fail2_idx >= 0);
    CHECK(pool.cold_fences[0][fail2_idx].ev[0].ev != nullptr);
    CHECK(!pool.cold_fences[0][fail2_idx].ev[0].recorded);
    CHECK(pool.cold_fences[0][fail2_idx].ev[1].owns(&s_fail2));
    cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_fail2, &cold_ret) == 0);
    CHECK(cold_ret == 1); // only ev[1] was recorded & retired; orphan ev[0] destroyed silently
    rt.destroy_stream(&s_fail2);
    CHECK(pool.find_cold_fence(0, &s_fail2) < 0);
    CHECK(pool.has_cold_dirty_stream(0, &s_dirty));
    CHECK(pool.cold_stream_dirty_overflow[0]);
    CHECK(rt.live_events() == 1); // only s_other remains

    // Clean up remaining streams.
    cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_dirty, &cold_ret) == 0);
    CHECK(cold_ret == 0);
    rt.destroy_stream(&s_dirty);
    CHECK(pool.cold_stream_dirty_overflow[0]);
    cold_ret = 0;
    CHECK(pool.retire_stream(0, &s_other, &cold_ret) == 0);
    CHECK(cold_ret == 1);
    rt.destroy_stream(&s_other);
    pool.clear_all_cold_dirty(0);
    CHECK(rt.live_events() == 0);
    CHECK(rt.destroy_calls == rt.create_calls);
    CHECK(rt.faults == 0);
}

struct mock_sink_post_slot {
    uint64_t          epoch = 0;
    mock_stream_event ev;
    bool              valid = false;
};

struct mock_sink_stream_state {
    mock_stream *       stream = nullptr;
    bool                dirty  = false;
    mock_sink_post_slot ring[2];
};

struct mock_sink_dev_state {
    uint64_t               epoch           = 0;
    uint64_t               completed_epoch = 0;
    bool                   had_stream_sync = false;
    bool                   dirty           = false;
    int                    n_streams       = 0;
    mock_sink_stream_state streams[4];

    void add_stream(mock_stream * st) {
        streams[n_streams].stream = st;
        streams[n_streams].dirty  = false;
        had_stream_sync = false;
        ++n_streams;
    }

    int retire_stream(mock_stream * st) {
        int retired = 0;
        for (int s = 0; s < n_streams; ) {
            mock_sink_stream_state & ss = streams[s];
            for (int k = 0; k < 2; ++k) {
                if (ss.ring[k].ev.retire(st)) {
                    ss.ring[k].valid = false;
                    ss.ring[k].epoch = 0;
                    ++retired;
                }
            }
            if (ss.stream == st) {
                ss.dirty = false;
                for (int m = s + 1; m < n_streams; ++m) {
                    streams[m - 1] = streams[m];
                }
                --n_streams;
                streams[n_streams] = mock_sink_stream_state{};
                if (n_streams == 0 && !dirty) {
                    if (completed_epoch < epoch) {
                        completed_epoch = epoch;
                    }
                    had_stream_sync = true;
                }
            } else {
                ++s;
            }
        }
        return retired;
    }

    bool drained_past(uint64_t evict_epoch) const {
        if (n_streams == 0 && had_stream_sync && !dirty && completed_epoch >= evict_epoch) {
            return true;
        }
        if (dirty || epoch <= evict_epoch || n_streams <= 0) {
            return false;
        }
        for (int s = 0; s < n_streams; ++s) {
            if (streams[s].dirty) { return false; }
            bool ok = false;
            for (int k = 0; k < 2; ++k) {
                if (streams[s].ring[k].valid && streams[s].ring[k].epoch > evict_epoch &&
                    streams[s].ring[k].ev.ev != nullptr && streams[s].ring[k].ev.recorded &&
                    streams[s].ring[k].ev.query()) {
                    ok = true;
                    break;
                }
            }
            if (!ok) { return false; }
        }
        return true;
    }
};

static void test_fixed_sink_post_compute_ring() {
    mock_runtime rt;
    g_mock = &rt;

    mock_sink_dev_state st;
    mock_stream s_a; s_a.id = 820;
    mock_stream s_c; s_c.id = 821;
    st.add_stream(&s_a);
    st.add_stream(&s_c);

    // Partial evicted at epoch 5; both s_a and s_c record post-compute events at epoch 6.
    st.epoch = 5;
    const uint64_t evict_epoch = st.epoch;
    st.epoch = 6;
    CHECK(st.streams[0].ring[0].ev.ensure() && st.streams[0].ring[0].ev.record(&s_a));
    st.streams[0].ring[0].epoch = 6;
    st.streams[0].ring[0].valid = true;
    CHECK(st.streams[1].ring[0].ev.ensure() && st.streams[1].ring[0].ev.record(&s_c));
    st.streams[1].ring[0].epoch = 6;
    st.streams[1].ring[0].valid = true;
    rt.complete_all();

    // Destroy s_a: only s_a's ring event is retired and removed; s_c stays intact and gates drain.
    CHECK(st.retire_stream(&s_a) == 1);
    rt.destroy_stream(&s_a);
    CHECK(st.n_streams == 1);
    CHECK(!st.had_stream_sync);
    CHECK(st.streams[0].stream == &s_c);
    CHECK(st.streams[0].ring[0].ev.owns(&s_c));
    CHECK(st.drained_past(evict_epoch));

    // Destroy last stream s_c: ring event retired, completed_epoch advances, drained_past stays true.
    CHECK(st.retire_stream(&s_c) == 1);
    rt.destroy_stream(&s_c);
    CHECK(st.n_streams == 0);
    CHECK(st.had_stream_sync);
    CHECK(st.completed_epoch == 6);
    CHECK(st.drained_past(evict_epoch));
    CHECK(rt.faults == 0);
}

struct mock_split_cold_slot {
    mock_stream_event ev[4];
    bool              reading = false;
    bool              held    = false;

    bool drained() const {
        if (reading || held) { return false; }
        for (int d = 0; d < 4; ++d) {
            if (ev[d].ev == nullptr || !ev[d].recorded) { continue; }
            if (!ev[d].query()) { return false; }
        }
        return true;
    }
};

static void test_fixed_default_stream_record_is_valid() {
    mock_runtime rt;
    g_mock = &rt;

    // CUDA/HIP default stream is nullptr (0). Recording a pool slot event on the default stream
    // must succeed (so pool_slot_record_locked never drops the drain guard), while owns/retire
    // must never treat nullptr as a destroyable backend-context stream.
    mock_stream_event ev;
    CHECK(ev.ensure());
    CHECK(ev.record(nullptr));
    CHECK(ev.recorded);
    CHECK(!ev.owns(nullptr));
    CHECK(!ev.retire(nullptr));
    CHECK(ev.ev != nullptr);
    CHECK(rt.record_calls == 1);
    CHECK(rt.destroy_calls == 0);
    rt.complete_all();
    CHECK(ev.query());
    CHECK(ev.destroy_now());
    CHECK(rt.destroy_calls == 1);
    CHECK(rt.faults == 0);
}

static void test_fixed_split_cold_ring() {
    mock_runtime rt;
    g_mock = &rt;

    mock_split_cold_slot sc;
    mock_stream s_a; s_a.id = 830;
    mock_stream s_c; s_c.id = 831;
    CHECK(sc.ev[0].ensure() && sc.ev[0].record(&s_a));
    CHECK(sc.ev[1].ensure() && sc.ev[1].record(&s_c));
    rt.complete_all();

    CHECK(sc.ev[0].retire(&s_a));
    rt.destroy_stream(&s_a);
    CHECK(sc.ev[0].ev == nullptr);
    CHECK(sc.ev[1].owns(&s_c));

    const int q_before = rt.query_calls;
    CHECK(sc.drained());
    CHECK(rt.query_calls == q_before + 1); // only s_c queried, never retired s_a

    rt.reuse_stream(&s_a, 832);
    CHECK(sc.ev[0].ensure() && sc.ev[0].record(&s_a));
    CHECK(sc.ev[0].retire(&s_a));
    rt.destroy_stream(&s_a);
    CHECK(sc.ev[1].retire(&s_c));
    rt.destroy_stream(&s_c);
    CHECK(rt.faults == 0);
}

static int run_legacy_span_mode() {
    mock_runtime rt;
    g_mock = &rt;
    mock_stream s1; s1.id = 901;
    mock_span_buf b;
    CHECK(mock_span_record(b, /*phys=*/1, &s1));
    rt.complete_all();
    rt.destroy_stream(&s1, /*enforce_no_live_event=*/false);
    const bool ok = mock_span_poll_drained(b);
    std::printf("LEGACY SPAN: query_ok=%d fault=%s\n", ok ? 1 : 0, rt.last_fault.c_str());
    return ok ? 0 : 1;
}

static int run_legacy_pool_slot_mode() {
    mock_runtime rt;
    g_mock = &rt;
    mock_stream s1; s1.id = 902;
    mock_host_pool pool;
    CHECK(pool.record_slot(0, 0, &s1));
    rt.complete_all();
    rt.destroy_stream(&s1, /*enforce_no_live_event=*/false);
    const bool ok = pool.slot_drained(0);
    std::printf("LEGACY POOL_SLOT: query_ok=%d fault=%s\n", ok ? 1 : 0, rt.last_fault.c_str());
    return ok ? 0 : 1;
}

static int run_legacy_cold_stream_mode() {
    mock_runtime rt;
    g_mock = &rt;
    mock_stream s1; s1.id = 903;
    mock_host_pool pool;
    CHECK(pool.record_cold(0, &s1));
    rt.complete_all();
    rt.destroy_stream(&s1, /*enforce_no_live_event=*/false);
    const bool ok = pool.cold_drained(1u);
    std::printf("LEGACY COLD_STREAM: query_ok=%d fault=%s\n", ok ? 1 : 0, rt.last_fault.c_str());
    return ok ? 0 : 1;
}

static int run_legacy_sink_post_mode() {
    mock_runtime rt;
    g_mock = &rt;
    mock_stream s1; s1.id = 904;
    mock_sink_dev_state st;
    st.add_stream(&s1);
    st.epoch = 2;
    CHECK(st.streams[0].ring[0].ev.ensure() && st.streams[0].ring[0].ev.record(&s1));
    st.streams[0].ring[0].epoch = 2;
    st.streams[0].ring[0].valid = true;
    rt.complete_all();
    rt.destroy_stream(&s1, /*enforce_no_live_event=*/false);
    const bool ok = st.drained_past(1);
    std::printf("LEGACY SINK_POST: query_ok=%d fault=%s\n", ok ? 1 : 0, rt.last_fault.c_str());
    return ok ? 0 : 1;
}

static int run_legacy_split_cold_mode() {
    mock_runtime rt;
    g_mock = &rt;
    mock_stream s1; s1.id = 905;
    mock_split_cold_slot sc;
    CHECK(sc.ev[0].ensure() && sc.ev[0].record(&s1));
    rt.complete_all();
    rt.destroy_stream(&s1, /*enforce_no_live_event=*/false);
    const bool ok = sc.drained();
    std::printf("LEGACY SPLIT_COLD: query_ok=%d fault=%s\n", ok ? 1 : 0, rt.last_fault.c_str());
    return ok ? 0 : 1;
}

static int run_legacy_cold_dirty_cross_stream_mode() {
    mock_runtime rt;
    g_mock = &rt;
    mock_host_pool pool;
    mock_stream s_a; s_a.id = 906;
    mock_stream s_c; s_c.id = 907;
    CHECK(pool.record_cold(0, &s_a));
    pool.mark_cold_dirty(0, &s_c);
    int cold_ret = 0;
    // Legacy behavior clears cold_stream_dirty[0] whenever cold_stream[0] == s_a is retired.
    (void) pool.retire_stream(0, &s_a, &cold_ret, /*legacy_clear_any_dirty=*/true);
    const bool wrongly_drained = pool.cold_drained(1u);
    std::printf("LEGACY COLD_DIRTY_CROSS_STREAM: wrongly_drained=%d dirty=%d\n",
                wrongly_drained ? 1 : 0, pool.cold_stream_dirty[0] ? 1 : 0);
    return wrongly_drained ? 1 : 0;
}

static int run_legacy_cold_dirty_multi_stuck_mode() {
    // Models Stage 7's single-bool multi-stream dirty tracking: once two streams mark dirty,
    // specific ownership is permanently discarded, so completing BOTH streams via fence record
    // and stream retirement leaves cold_stream_dirty stuck true and wedges drain.
    bool dirty = false;
    mock_stream * dirty_stream = nullptr;
    bool dirty_multi = false;
    auto mark = [&](mock_stream * st) {
        if (!dirty) {
            dirty = true;
            dirty_stream = st;
            dirty_multi = (st == nullptr);
        } else if (dirty_stream != st) {
            dirty_multi = true;
            dirty_stream = nullptr;
        }
    };
    auto clear_if_owned = [&](mock_stream * st) {
        if (!dirty || (!dirty_multi && dirty_stream == st)) {
            dirty = false;
            dirty_stream = nullptr;
            dirty_multi = false;
        }
    };

    mock_stream s_c2; s_c2.id = 908;
    mock_stream s_d;  s_d.id  = 909;
    mark(&s_c2);
    mark(&s_d);
    // Both streams finish via fence record AND retirement.
    clear_if_owned(&s_c2);
    clear_if_owned(&s_d);
    clear_if_owned(&s_c2);
    clear_if_owned(&s_d);
    const bool drained = !dirty;
    std::printf("LEGACY COLD_DIRTY_MULTI_STUCK: stuck_dirty=%d dirty_multi=%d drained=%d\n",
                dirty ? 1 : 0, dirty_multi ? 1 : 0, drained ? 1 : 0);
    return drained ? 0 : 1;
}

static int run_legacy_cold_fence_cross_overwrite_mode() {
    // Models Stage 9's single cold_stream_ev[dev]: when {C2, D} are both dirty, re-recording D
    // overwrites C2's still-pending event, losing C2's completion credential. Once D completes
    // or is retired while C2 is still pending, cold_drained wrongly returns true.
    mock_runtime rt;
    g_mock = &rt;
    mock_stream_event legacy_ev;
    mock_stream s_c2; s_c2.id = 910;
    mock_stream s_d;  s_d.id  = 911;
    CHECK(legacy_ev.ensure());
    CHECK(legacy_ev.record(&s_c2)); // C2 pending
    CHECK(legacy_ev.record(&s_d));  // overwrites C2's pending event!
    const bool overwrote = (rt.pending_overwrites > 0);
    rt.complete_stream(&s_d);       // C2 is NOT completed!
    const bool wrongly_drained_on_complete = (legacy_ev.ev == nullptr || !legacy_ev.recorded || legacy_ev.query());

    mock_stream_event legacy_ev2;
    mock_stream s_c2b; s_c2b.id = 912;
    mock_stream s_db;  s_db.id  = 913;
    CHECK(legacy_ev2.ensure());
    CHECK(legacy_ev2.record(&s_c2b)); // C2b pending
    CHECK(legacy_ev2.record(&s_db));  // overwrites C2b's pending event!
    CHECK(legacy_ev2.retire(&s_db));  // D retired while C2b still pending
    const bool wrongly_drained_on_retire = (legacy_ev2.ev == nullptr || !legacy_ev2.recorded);
    std::printf("LEGACY COLD_FENCE_CROSS_OVERWRITE: pending_overwrites=%d wrongly_drained_complete=%d wrongly_drained_retire=%d\n",
                rt.pending_overwrites, wrongly_drained_on_complete ? 1 : 0, wrongly_drained_on_retire ? 1 : 0);
    return (overwrote && wrongly_drained_on_complete && wrongly_drained_on_retire) ? 1 : 0;
}

static int run_legacy_peer_slot_fence_overwrite_mode() {
    // Models Stage 11's pool_fence_cold_streams_on_slot_locked loop that wrote the same
    // slot_ev[s, d] for both peer streams {C2, D} without slot_need_cold_drain.
    mock_runtime rt;
    g_mock = &rt;
    mock_host_pool pool;
    mock_stream s_c2; s_c2.id = 914;
    mock_stream s_d;  s_d.id  = 915;
    CHECK(pool.record_slot(0, 1, &s_c2)); // C2 pending in slot_ev[0, 1]
    CHECK(pool.record_slot(0, 1, &s_d));  // D overwrites pending slot_ev[0, 1]!
    const bool overwrote = (rt.pending_overwrites > 0);
    rt.complete_stream(&s_d);             // C2 is NOT completed!
    const bool wrongly_drained = pool.slot_drained(0);
    std::printf("LEGACY PEER_SLOT_FENCE_OVERWRITE: pending_overwrites=%d wrongly_drained=%d\n",
                rt.pending_overwrites, wrongly_drained ? 1 : 0);
    return (overwrote && wrongly_drained) ? 1 : 0;
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--legacy") == 0) {
            return run_legacy_mode();
        }
        if (std::strcmp(argv[i], "--legacy-bounce-shared") == 0) {
            return run_legacy_bounce_mode(true);
        }
        if (std::strcmp(argv[i], "--legacy-bounce-table") == 0) {
            return run_legacy_bounce_mode(false);
        }
        if (std::strcmp(argv[i], "--legacy-span") == 0) {
            return run_legacy_span_mode();
        }
        if (std::strcmp(argv[i], "--legacy-pool-slot") == 0) {
            return run_legacy_pool_slot_mode();
        }
        if (std::strcmp(argv[i], "--legacy-cold-stream") == 0) {
            return run_legacy_cold_stream_mode();
        }
        if (std::strcmp(argv[i], "--legacy-cold-dirty-cross-stream") == 0) {
            return run_legacy_cold_dirty_cross_stream_mode();
        }
        if (std::strcmp(argv[i], "--legacy-cold-dirty-multi-stuck") == 0) {
            return run_legacy_cold_dirty_multi_stuck_mode();
        }
        if (std::strcmp(argv[i], "--legacy-cold-fence-cross-overwrite") == 0) {
            return run_legacy_cold_fence_cross_overwrite_mode();
        }
        if (std::strcmp(argv[i], "--legacy-peer-slot-fence-overwrite") == 0) {
            return run_legacy_peer_slot_fence_overwrite_mode();
        }
        if (std::strcmp(argv[i], "--legacy-sink-post") == 0) {
            return run_legacy_sink_post_mode();
        }
        if (std::strcmp(argv[i], "--legacy-split-cold") == 0) {
            return run_legacy_split_cold_mode();
        }
    }
    test_fixed_reuse_after_stream_destroy();
    test_fixed_query_success_keeps_stream_owner();
    test_fixed_active_same_device_contexts();
    test_fixed_double_destroy_is_safe();
    test_fixed_many_context_cycles();
    test_fixed_bounce_ring_stream_destroy(true);
    test_fixed_bounce_ring_stream_destroy(false);
    test_fixed_span_ring_shared_row0();
    test_fixed_pool_slot_and_cold_stream();
    test_fixed_cold_dirty_cross_stream_isolation();
    test_fixed_peer_multistream_slot_fence();
    test_fixed_cold_record_fail_no_leak();
    test_fixed_sink_post_compute_ring();
    test_fixed_default_stream_record_is_valid();
    test_fixed_split_cold_ring();
    test_legacy_raw_event_fails();
    test_legacy_bounce_ring_stale_query_fails(true);
    test_legacy_bounce_ring_stale_query_fails(false);
    std::printf("ALL MOE EVENT LIFETIME TESTS PASSED\n");
    return 0;
}

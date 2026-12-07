// Release-active pure C++17 unit test suite for OPT-WDDM-REMAP (Windows WDDM event kick, AR-dirty epoch skip, and opt-in async bypass).
// Covers M1 (per-domain lock-free AR-dirty epoch registry + Dekker dirty mask +
// Snapshot-Flush-Advance + merged stream flush + kill-switch poll equivalence)
// and M2 (n_tok == 1 async bypass + dr_map_submirror mode_dirty + cross-stream
// map reader overwrite guard).
//
// Positive controls (default no-arg run, must exit RC=0):
//   T1_NoCommZeroLockSkip
//   T2_ActiveArMustFlushAndMerge
//   T3_ConcurrentArDuringFlushNeverLost (deterministic + multi-threaded stress + false-clean window)
//   T4_DeviceStreamIsolation
//   T5_Async1TokAndModeSwitchDirty
//   T6_TimeoutForceFlushAndKillSwitch
//   T7_MultiDomainEpochIsolation
//   T8_CrossStreamMapOverwriteGuard (overwrite + H2D-pending launch-fail reuse + record-fail teardown)
//   T9_Async1TokOffZeroNewEvent
//   T10_EventKickDecoupledKillSwitch
//   T11_PollTelemetryHonestAccounting
//
// Deterministic negative controls (each must fail with RC=1):
//   --falsify-wddm-remap-skip-active-ar
//   --falsify-wddm-remap-lost-concurrent-ar
//   --falsify-wddm-remap-cross-device-merge
//   --falsify-wddm-remap-no-comm-takes-lock
//   --falsify-wddm-remap-stale-map-switch
//   --falsify-wddm-remap-async-without-cold
//   --falsify-wddm-remap-timeout-no-force
//   --falsify-wddm-remap-killswitch-ignored
//   --falsify-wddm-remap-cross-domain-clear
//   --falsify-wddm-remap-cross-stream-map
//   --falsify-wddm-remap-killswitch-poll
//   --falsify-wddm-remap-false-clean-window
//   --falsify-wddm-remap-cross-stream-h2d-reuse
//   --falsify-wddm-remap-a0-upload-fail
//   --falsify-wddm-remap-event-kick-killswitch
//   --falsify-wddm-remap-poll-telemetry-gating

#include "moe-wddm-remap-plan.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check_impl(bool cond, const char * expr, int line, const char * msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL line %d: %s (%s)\n", line, expr, msg);
    }
}

#define CHECK(cond, msg) check_impl((cond), #cond, __LINE__, (msg))

struct falsify_flags {
    bool skip_active_ar      = false;
    bool lost_concurrent_ar  = false;
    bool cross_device_merge  = false;
    bool no_comm_takes_lock  = false;
    bool stale_map_switch    = false;
    bool async_without_cold  = false;
    bool timeout_no_force    = false;
    bool killswitch_ignored  = false;
    bool cross_domain_clear     = false;
    bool cross_stream_map       = false;
    bool killswitch_poll        = false;
    bool false_clean_window     = false;
    bool cross_stream_h2d_reuse = false;
    bool a0_upload_fail         = false;
    bool event_kick_killswitch  = false;
    bool poll_telemetry_gating  = false;
};

struct mock_rank {
    int      device;
    void *   stream;
    uint64_t queries = 0u;
};

struct mock_domain {
    bool                   active = false;
    std::vector<mock_rank> ranks;
};

static constexpr int kMaxDomains = 8;

struct mock_wddm_comm_harness {
    wddm_comm_epoch_registry<kMaxDomains> epochs;
    std::mutex  mtx;
    mock_domain domains[kMaxDomains];
    uint64_t    active_comms       = 0u;
    bool        site_flush_enabled = true;
    bool        graph_capturing    = false;
    bool        epoch_skip_enabled = true;
    bool        event_kick_enabled = true;
    bool        event_kick_fail    = false;

    uint64_t lock_acquires           = 0u;
    uint64_t comm_flushes            = 0u;
    uint64_t skipped_clean           = 0u;
    uint64_t stream_merged           = 0u;
    uint64_t local_stream_kicks      = 0u;
    uint64_t event_kicks             = 0u;
    uint64_t site_comm_flush_calls   = 0u;
    bool     last_kick_before_flush  = false;
    uint64_t poll_ge1ms_waits        = 0u;
    uint64_t poll_force_comm_flushes = 0u;
    uint64_t force_flushes           = 0u;
    std::atomic<bool> sim_false_clean_window{false};

    int register_domain(const std::vector<mock_rank> & ranks) {
        std::lock_guard<std::mutex> guard(mtx);
        for (int i = 0; i < kMaxDomains; ++i) {
            if (!domains[i].active) {
                epochs.register_slot(i);
                domains[i].ranks  = ranks;
                domains[i].active = true;
                ++active_comms;
                return i;
            }
        }
        return -1;
    }

    void unregister_domain(int slot) {
        if (slot < 0 || slot >= kMaxDomains) {
            return;
        }
        std::lock_guard<std::mutex> guard(mtx);
        if (domains[slot].active) {
            domains[slot].active = false;
            domains[slot].ranks.clear();
            epochs.unregister_slot(slot);
            --active_comms;
        }
    }

    void launch_ar(int slot) {
        (void) epochs.mark_ar_launched(slot);
    }

    // Mirrors exported ggml_backend_cuda_comm_flush(comm_ctx).
    void single_domain_flush(int slot, const falsify_flags & f) {
        if (slot < 0 || slot >= kMaxDomains) {
            return;
        }
        const uint64_t snap = epochs.read_flush_snapshot(slot);
        uint64_t other_snaps[kMaxDomains] = {};
        if (f.cross_domain_clear) {
            for (int i = 0; i < kMaxDomains; ++i) {
                if (domains[i].active) {
                    other_snaps[i] = epochs.read_flush_snapshot(i);
                }
            }
        }
        for (size_t r = 0u; r < domains[slot].ranks.size(); ++r) {
            ++domains[slot].ranks[r].queries;
        }
        if (f.cross_domain_clear) {
            for (int i = 0; i < kMaxDomains; ++i) {
                if (domains[i].active) {
                    epochs.advance_flushed(i, other_snaps[i]);
                }
            }
            return;
        }
        if (f.lost_concurrent_ar) {
            epochs.advance_flushed(slot, epochs.read_flush_snapshot(slot));
        } else {
            epochs.advance_flushed(slot, snap);
        }
    }

    // Mirrors ggml_cuda_win32_flush_active_comm_impl + moe_cache_remap_dev stream flush.
    bool flush_blocking_site(
            int caller_device,
            void * caller_stream,
            bool force,
            const falsify_flags & f,
            bool * did_flush_out = nullptr) {
        if (did_flush_out != nullptr) {
            *did_flush_out = false;
        }
        const bool eff_epoch_skip = f.killswitch_ignored ? true : epoch_skip_enabled;

        if (!site_flush_enabled || graph_capturing || active_comms == 0u) {
            if (f.no_comm_takes_lock && active_comms == 0u) {
                std::lock_guard<std::mutex> guard(mtx);
                ++lock_acquires;
            }
            return false;
        }

        if (!force) {
            bool need = epochs.needs_flush(active_comms, site_flush_enabled, graph_capturing, eff_epoch_skip);
            if (f.false_clean_window && sim_false_clean_window.load(std::memory_order_seq_cst)) {
                need = false;
            }
            if (f.skip_active_ar) {
                need = false;
            }
            if (!need) {
                ++skipped_clean;
                return false;
            }
        }

        std::lock_guard<std::mutex> guard(mtx);
        ++lock_acquires;
        const bool flush_all = force || !eff_epoch_skip;
        if (!flush_all && !epochs.any_dirty()) {
            ++skipped_clean;
            return false;
        }

        bool flushed = false;
        bool caller_flushed = false;
        for (int i = 0; i < kMaxDomains; ++i) {
            if (!domains[i].active) {
                continue;
            }
            if (!flush_all && !epochs.is_slot_dirty(i)) {
                continue;
            }
            const uint64_t snap = epochs.read_flush_snapshot(i);
            for (size_t r = 0u; r < domains[i].ranks.size(); ++r) {
                ++domains[i].ranks[r].queries;
                const bool dev_match = (domains[i].ranks[r].device == caller_device);
                const bool str_match = (domains[i].ranks[r].stream == caller_stream);
                if (caller_device >= 0 && caller_stream != nullptr) {
                    if (f.cross_device_merge) {
                        if (dev_match || str_match) {
                            caller_flushed = true;
                        }
                    } else {
                        if (dev_match && str_match) {
                            caller_flushed = true;
                        }
                    }
                }
            }
            if (f.lost_concurrent_ar) {
                epochs.advance_flushed(i, epochs.read_flush_snapshot(i));
            } else {
                epochs.advance_flushed(i, snap);
            }
            flushed = true;
        }

        if (flushed) {
            if (did_flush_out != nullptr) {
                *did_flush_out = true;
            }
            ++comm_flushes;
            if (force) {
                ++force_flushes;
            }
        } else if (!flush_all) {
            ++skipped_clean;
        }

        if (caller_flushed && !wddm_remap_should_stream_flush(caller_flushed, eff_epoch_skip)) {
            ++stream_merged;
            return true;
        }
        return false;
    }

    void record_event_kick(const falsify_flags & f) {
        const bool do_kick = f.event_kick_killswitch
            ? true
            : wddm_remap_should_event_kick(event_kick_enabled);
        if (do_kick) {
            if (event_kick_fail) {
                event_kick_fail = false;
            } else {
                ++event_kicks;
            }
        }
    }

    void local_stream_flush() {
        ++local_stream_kicks;
    }

    void submirror_site_kick(int caller_device, void * caller_stream, const falsify_flags & f) {
        const uint64_t calls_before = site_comm_flush_calls;
        record_event_kick(f);
        last_kick_before_flush = (site_comm_flush_calls == calls_before);
        ++site_comm_flush_calls;
        const bool merged = flush_blocking_site(caller_device, caller_stream, /*force=*/false, f);
        if (!merged) {
            local_stream_flush();
        }
    }

    void submirror_poll_tick(int64_t elapsed_ms, const falsify_flags & f) {
        const bool eff_epoch_skip = f.killswitch_ignored ? true : epoch_skip_enabled;
        const bool count_wait = f.poll_telemetry_gating
            ? (eff_epoch_skip && elapsed_ms >= 1)
            : wddm_remap_should_count_ge1ms_wait(elapsed_ms);
        if (count_wait) {
            ++poll_ge1ms_waits;
        }
        bool do_force = false;
        if (f.timeout_no_force) {
            do_force = false;
        } else if (f.killswitch_poll) {
            do_force = (elapsed_ms >= 1);
        } else {
            do_force = wddm_remap_should_force_comm_flush(elapsed_ms, eff_epoch_skip);
        }
        if (do_force) {
            bool did_work = false;
            (void) flush_blocking_site(-1, nullptr, /*force=*/true, f, &did_work);
            const bool count_force = f.poll_telemetry_gating
                ? true
                : wddm_remap_should_count_force_comm_flush(did_work);
            if (count_force) {
                ++poll_force_comm_flushes;
            }
        }
        local_stream_flush();
    }
};

void test_t1_no_comm_zero_lock_skip(const falsify_flags & f) {
    int dummy_s0 = 0;
    void * s0 = &dummy_s0;

    mock_wddm_comm_harness h;
    h.site_flush_enabled = true;
    h.graph_capturing    = false;
    h.epoch_skip_enabled = true;

    CHECK(!h.epochs.needs_flush(0u, true, false, true), "T1: active_comms==0 must not need flush");
    CHECK(!h.epochs.needs_flush(1u, false, false, true), "T1: site_flush_enabled==false must not need flush");
    CHECK(!h.epochs.needs_flush(1u, true, true, true), "T1: graph_capturing==true must not need flush");

    h.submirror_site_kick(0, s0, f);

    CHECK(h.lock_acquires == 0u, "T1: active_comms==0 must take 0 locks");
    CHECK(h.comm_flushes == 0u, "T1: active_comms==0 must execute 0 comm_flushes");
    CHECK(h.local_stream_kicks == 1u, "T1: sync submirror must still kick local stream once");
}

void test_t2_active_ar_must_flush_and_merge(const falsify_flags & f) {
    int dummy_s0 = 0;
    int dummy_s1 = 0;
    void * s0 = &dummy_s0;
    void * s1 = &dummy_s1;

    mock_wddm_comm_harness h;
    const int d0 = h.register_domain({mock_rank{0, s0, 0u}, mock_rank{1, s1, 0u}});
    CHECK(d0 == 0, "T2: first domain slot must be 0");

    h.launch_ar(d0);
    CHECK(h.epochs.has_pending_ar(d0), "T2: pending AR must be visible before flush");
    CHECK(h.epochs.is_slot_dirty(d0), "T2: domain dirty bit must be set after launch");

    h.submirror_site_kick(0, s0, f);
    CHECK(h.comm_flushes == 1u, "T2: rank 0 must execute comm_flush when AR is pending");
    CHECK(h.domains[d0].ranks[0].queries == 1u && h.domains[d0].ranks[1].queries == 1u,
          "T2: comm_flush must query all ranks");
    CHECK(h.stream_merged == 1u, "T2: rank 0 local stream flush must be merged");
    CHECK(h.local_stream_kicks == 0u, "T2: rank 0 must skip redundant devremap_stream_flush");
    CHECK(!h.epochs.has_pending_ar(d0), "T2: epoch must be clean after full-rank flush");
    CHECK(!h.epochs.any_dirty(), "T2: any_dirty() must be false after full-rank flush");

    const uint64_t locks_before = h.lock_acquires;
    h.submirror_site_kick(1, s1, f);
    CHECK(h.lock_acquires == locks_before, "T2: rank 1 must skip comm_flush without taking lock");
    CHECK(h.comm_flushes == 1u, "T2: rank 1 must not trigger redundant comm_flush");
    CHECK(h.skipped_clean == 1u, "T2: rank 1 skip must increment skipped_clean");
    CHECK(h.local_stream_kicks == 1u, "T2: rank 1 must kick its own stream once");
}

void test_t3_concurrent_ar_during_flush_never_lost(const falsify_flags & f) {
    // Part A: deterministic interleaving of AR launch between snapshot and advance.
    {
        wddm_comm_epoch_registry<kMaxDomains> reg;
        reg.register_slot(0);
        const uint64_t e1 = reg.mark_ar_launched(0);
        CHECK(e1 == 1u, "T3a: first AR epoch must be 1");

        const uint64_t snap = reg.read_flush_snapshot(0);
        CHECK(snap == 1u, "T3a: snapshot must capture epoch 1");

        const uint64_t e2 = reg.mark_ar_launched(0);
        CHECK(e2 == 2u, "T3a: concurrent AR epoch must be 2");

        if (f.lost_concurrent_ar) {
            reg.advance_flushed(0, reg.read_flush_snapshot(0));
        } else {
            reg.advance_flushed(0, snap);
        }

        CHECK(reg.slots[0].flushed_epoch.load(std::memory_order_seq_cst) == 1u,
              "T3a: flushed_epoch must advance only to snapshot (1), not 2");
        CHECK(reg.needs_flush(1u, true, false, true),
              "T3a: concurrent AR (epoch 2) must still require a flush");
        CHECK(reg.is_slot_dirty(0) && reg.any_dirty(),
              "T3a: per-slot epoch scan must keep slot dirty while epoch 2 is pending");

        const uint64_t snap2 = reg.read_flush_snapshot(0);
        reg.advance_flushed(0, snap2);
        CHECK(!reg.needs_flush(1u, true, false, true),
              "T3a: second flush must clear epoch 2");
        CHECK(!reg.any_dirty(),
              "T3a: any_dirty() must return false after epoch 2 is flushed");
    }

    // Part B: multi-threaded window-free Snapshot-Flush-Advance stress test.
    {
        wddm_comm_epoch_registry<kMaxDomains> reg;
        reg.register_slot(0);
        reg.register_slot(1);
        std::atomic<bool> producer_done{false};
        std::atomic<bool> invariant_broken{false};
        constexpr uint64_t kIters = 20000u;

        std::thread producer([&]() {
            for (uint64_t i = 0u; i < kIters; ++i) {
                (void) reg.mark_ar_launched(0);
                (void) reg.mark_ar_launched(1);
            }
            producer_done.store(true, std::memory_order_seq_cst);
        });

        auto flusher_fn = [&](int slot) {
            uint64_t last_seen_flushed = 0u;
            while (!producer_done.load(std::memory_order_seq_cst) || reg.is_slot_dirty(slot)) {
                const uint64_t snap = reg.read_flush_snapshot(slot);
                const uint64_t cur_flushed = reg.slots[slot].flushed_epoch.load(std::memory_order_seq_cst);
                if (cur_flushed < last_seen_flushed) {
                    invariant_broken.store(true, std::memory_order_relaxed);
                }
                last_seen_flushed = cur_flushed;
                reg.advance_flushed(slot, snap);
                const uint64_t after_flushed = reg.slots[slot].flushed_epoch.load(std::memory_order_seq_cst);
                const uint64_t after_pending = reg.slots[slot].pending_epoch.load(std::memory_order_seq_cst);
                if (after_flushed > after_pending) {
                    invariant_broken.store(true, std::memory_order_relaxed);
                }
            }
        };

        std::thread f0a(flusher_fn, 0);
        std::thread f0b(flusher_fn, 0);
        std::thread f1a(flusher_fn, 1);

        producer.join();
        f0a.join();
        f0b.join();
        f1a.join();

        reg.advance_flushed(0, reg.read_flush_snapshot(0));
        reg.advance_flushed(1, reg.read_flush_snapshot(1));

        CHECK(!invariant_broken.load(std::memory_order_seq_cst),
              "T3b: concurrent Snapshot-Flush-Advance must stay monotonic and <= pending");
        CHECK(reg.slots[0].pending_epoch.load(std::memory_order_seq_cst) == kIters &&
              reg.slots[1].pending_epoch.load(std::memory_order_seq_cst) == kIters,
              "T3b: all producer AR launches across both slots must be accounted for");
        CHECK(reg.slots[0].flushed_epoch.load(std::memory_order_seq_cst) == kIters &&
              reg.slots[1].flushed_epoch.load(std::memory_order_seq_cst) == kIters,
              "T3b: final barrier flush must catch up to pending_epoch on both slots");
        CHECK(!reg.any_dirty(),
              "T3b: any_dirty() must be false after both slots are caught up");
    }

    // Part C: exact P1-1 false-clean window interleaving (single-domain and global flush paths).
    {
        int ds0 = 0, ds1 = 0;
        void * s0 = &ds0;
        void * s1 = &ds1;
        mock_wddm_comm_harness h;
        const int d0 = h.register_domain({mock_rank{0, s0, 0u}, mock_rank{1, s1, 0u}});
        CHECK(d0 == 0, "T3c: domain slot must be 0");

        // Single-domain path: F takes snap P, L pushes to P+1, F advances to P (old mask-clear point),
        // L immediately checks lock-free any_dirty() / needs_flush() and enters a blocking site.
        h.launch_ar(d0);
        const uint64_t snap_single = h.epochs.read_flush_snapshot(d0);
        CHECK(snap_single == 1u, "T3c: single-domain snapshot must be P=1");
        h.launch_ar(d0);
        CHECK(h.epochs.slots[d0].pending_epoch.load(std::memory_order_seq_cst) == 2u,
              "T3c: L must advance pending_epoch to P+1=2 before F completes advance");
        h.epochs.advance_flushed(d0, snap_single);
        h.sim_false_clean_window.store(f.false_clean_window, std::memory_order_seq_cst);

        const bool dirty_after_single_adv = h.epochs.any_dirty() &&
            !(f.false_clean_window && h.sim_false_clean_window.load(std::memory_order_seq_cst));
        CHECK(dirty_after_single_adv,
              "T3c: single-domain advance to P while P+1 is pending must never expose false-clean");
        const uint64_t q0_single = h.domains[d0].ranks[0].queries;
        const uint64_t q1_single = h.domains[d0].ranks[1].queries;
        const uint64_t flushes_single = h.comm_flushes;
        h.submirror_site_kick(0, s0, f);
        h.sim_false_clean_window.store(false, std::memory_order_seq_cst);
        CHECK(h.comm_flushes == flushes_single + 1u &&
              h.domains[d0].ranks[0].queries == q0_single + 1u &&
              h.domains[d0].ranks[1].queries == q1_single + 1u,
              "T3c: L blocking site right after F advance(P) must flush P+1");
        CHECK(!h.epochs.any_dirty(), "T3c: epoch 2 must be clean after L flushes");

        // Global path: two-thread rendezvous where F snapshots P=3, L publishes P+1=4,
        // F finishes advancing to 3 and waits while L checks the lock-free gate and flushes.
        h.launch_ar(d0);
        std::atomic<bool> f_snap_ready{false};
        std::atomic<bool> l_published{false};
        std::atomic<bool> f_advanced{false};
        std::atomic<bool> l_checked{false};
        std::atomic<bool> l_saw_dirty{false};

        std::thread flusher([&]() {
            const uint64_t snap_global = h.epochs.read_flush_snapshot(d0);
            f_snap_ready.store(true, std::memory_order_seq_cst);
            while (!l_published.load(std::memory_order_seq_cst)) {
                std::this_thread::yield();
            }
            for (size_t r = 0u; r < h.domains[d0].ranks.size(); ++r) {
                ++h.domains[d0].ranks[r].queries;
            }
            h.epochs.advance_flushed(d0, snap_global);
            h.sim_false_clean_window.store(f.false_clean_window, std::memory_order_seq_cst);
            f_advanced.store(true, std::memory_order_seq_cst);
            while (!l_checked.load(std::memory_order_seq_cst)) {
                std::this_thread::yield();
            }
            h.sim_false_clean_window.store(false, std::memory_order_seq_cst);
        });

        while (!f_snap_ready.load(std::memory_order_seq_cst)) {
            std::this_thread::yield();
        }
        h.launch_ar(d0);
        l_published.store(true, std::memory_order_seq_cst);
        while (!f_advanced.load(std::memory_order_seq_cst)) {
            std::this_thread::yield();
        }

        const uint64_t flushes_before = h.comm_flushes;
        const bool fast_path_dirty = h.epochs.needs_flush(1u, true, false, true) &&
            !(f.false_clean_window && h.sim_false_clean_window.load(std::memory_order_seq_cst));
        l_saw_dirty.store(fast_path_dirty, std::memory_order_seq_cst);
        (void) h.flush_blocking_site(0, s0, /*force=*/false, f);
        l_checked.store(true, std::memory_order_seq_cst);
        flusher.join();

        CHECK(l_saw_dirty.load(std::memory_order_seq_cst),
              "T3c: global flush advance(P) while P+1 is pending must keep needs_flush() true");
        CHECK(h.comm_flushes == flushes_before + 1u,
              "T3c: L blocking site in global path must not skip P+1");
        CHECK(!h.epochs.any_dirty(),
              "T3c: global path must converge clean once P+1 is flushed");
    }
}

void test_t4_device_stream_isolation(const falsify_flags & f) {
    int dummy_s0 = 0;
    int dummy_s1 = 0;
    int dummy_aux = 0;
    void * s0  = &dummy_s0;
    void * s1  = &dummy_s1;
    void * aux = &dummy_aux;

    mock_wddm_comm_harness h;
    const int d0 = h.register_domain({mock_rank{0, s0, 0u}, mock_rank{1, s1, 0u}});

    h.launch_ar(d0);
    h.submirror_site_kick(2, s0, f);
    CHECK(h.comm_flushes == 1u, "T4: different-device caller still flushes pending AR");
    CHECK(h.stream_merged == 0u, "T4: different-device caller must never merge stream flush");
    CHECK(h.local_stream_kicks == 1u, "T4: different-device caller must still kick local stream");

    h.launch_ar(d0);
    h.submirror_site_kick(0, aux, f);
    CHECK(h.comm_flushes == 2u, "T4: auxiliary-stream caller still flushes pending AR");
    CHECK(h.stream_merged == 0u, "T4: auxiliary-stream caller must never merge stream flush");
    CHECK(h.local_stream_kicks == 2u, "T4: auxiliary-stream caller must still kick local stream");

    h.launch_ar(d0);
    const bool merged_unspecified = h.flush_blocking_site(-1, nullptr, /*force=*/false, f);
    CHECK(!merged_unspecified, "T4: unspecified caller must return false (not merged)");
    CHECK(h.stream_merged == 0u, "T4: unspecified caller must not increment stream_merged");
}

void test_t5_async_1tok_and_mode_switch_dirty(const falsify_flags & f) {
    auto eval_submirror = [&](bool pinned, bool pool_ok, bool pool_repair, int slots, int n_exp, int64_t n_tok, bool async_1tok) -> bool {
        const bool cold_ok = pinned || pool_ok;
        if (f.async_without_cold && !cold_ok && n_tok == 1 && async_1tok) {
            return false;
        }
        const bool partial = wddm_remap_should_partial_repair(
                pinned, pool_ok, pool_repair, slots, n_exp, n_tok, async_1tok);
        return !cold_ok || partial;
    };

    auto eval_map_upload = [&](bool slot_dirty, bool dr_map_ok, bool pool_dirty, bool dr_map_submirror, bool submirror) -> bool {
        if (f.stale_map_switch) {
            return slot_dirty || !dr_map_ok || pool_dirty;
        }
        return wddm_remap_map_needs_upload(slot_dirty, dr_map_ok, pool_dirty, dr_map_submirror, submirror);
    };

    const bool sub_1tok_pinned = eval_submirror(true, false, true, 64, 128, 1, true);
    const bool sub_4tok_pinned = eval_submirror(true, false, true, 64, 128, 4, true);
    CHECK(!sub_1tok_pinned, "T5: pinned partial table at n_tok==1 must use async !submirror");
    CHECK(sub_4tok_pinned, "T5: pinned partial table at n_tok==4 must use sync submirror");

    const bool sub_1tok_pool = eval_submirror(false, true, true, 64, 128, 1, true);
    const bool sub_4tok_pool = eval_submirror(false, true, true, 64, 128, 4, true);
    CHECK(!sub_1tok_pool, "T5: covering pool partial table at n_tok==1 must use async !submirror");
    CHECK(sub_4tok_pool, "T5: covering pool partial table at n_tok==4 must use sync submirror");

    CHECK(eval_map_upload(false, true, false, /*dr_map_submirror=*/false, /*submirror=*/true),
          "T5: switching async->submirror must force dr_map_dev re-upload");
    CHECK(eval_map_upload(false, true, false, /*dr_map_submirror=*/true, /*submirror=*/false),
          "T5: switching submirror->async must force dr_map_dev re-upload");
    CHECK(!eval_map_upload(false, true, false, /*dr_map_submirror=*/false, /*submirror=*/false),
          "T5: steady async mode with clean map must not re-upload");

    const bool sub_1tok_nocold = eval_submirror(false, false, true, 64, 128, 1, true);
    CHECK(sub_1tok_nocold, "T5: non-cold table at n_tok==1 must remain sync submirror");
}

void test_t6_timeout_force_flush_and_kill_switch(const falsify_flags & f) {
    int dummy_s0 = 0;
    int dummy_s1 = 0;
    void * s0 = &dummy_s0;
    void * s1 = &dummy_s1;

    // Part A: M1 enabled + clean epoch + elapsed_ms >= 1 must force comm flush.
    {
        mock_wddm_comm_harness h;
        const int d0 = h.register_domain({mock_rank{0, s0, 0u}, mock_rank{1, s1, 0u}});
        CHECK(d0 == 0, "T6a: domain slot must be 0");
        CHECK(!wddm_remap_should_force_comm_flush(0, true), "T6a: elapsed_ms==0 must not force flush");
        CHECK(wddm_remap_should_force_comm_flush(1, true), "T6a: M1 on + elapsed_ms>=1 must force flush");

        h.submirror_poll_tick(1, f);
        CHECK(h.force_flushes == 1u && h.comm_flushes == 1u,
              "T6a: force flush must bypass clean epoch and flush all ranks");
        CHECK(h.domains[d0].ranks[0].queries == 1u && h.domains[d0].ranks[1].queries == 1u,
              "T6a: force flush must query every rank");
    }

    // Part B: Kill-switches off must match r735 A0 exactly (including >= 1 ms poll).
    {
        mock_wddm_comm_harness h;
        h.epoch_skip_enabled = false;   // GGML_CUDA_WIN32_COMM_EPOCH_SKIP=0
        const int d0 = h.register_domain({mock_rank{0, s0, 0u}, mock_rank{1, s1, 0u}});

        h.submirror_site_kick(0, s0, f);
        CHECK(h.comm_flushes == 1u, "T6b: epoch_skip=0 must always comm_flush on active domain");
        CHECK(h.skipped_clean == 0u, "T6b: epoch_skip=0 must never skip clean epoch");
        CHECK(h.stream_merged == 0u, "T6b: epoch_skip=0 must never merge devremap_stream_flush");
        CHECK(h.local_stream_kicks == 1u, "T6b: epoch_skip=0 must always run local devremap_stream_flush");

        // Poll at elapsed_ms >= 1 with epoch_skip=0 must NOT issue extra force comm flush.
        const uint64_t q0_before = h.domains[d0].ranks[0].queries;
        const uint64_t q1_before = h.domains[d0].ranks[1].queries;
        const uint64_t kicks_before = h.local_stream_kicks;
        h.submirror_poll_tick(1, f);
        CHECK(h.force_flushes == 0u, "T6b: epoch_skip=0 poll must not issue force comm flush");
        CHECK(h.domains[d0].ranks[0].queries == q0_before &&
              h.domains[d0].ranks[1].queries == q1_before,
              "T6b: epoch_skip=0 poll must not add any rank queries beyond r735 A0");
        CHECK(h.local_stream_kicks == kicks_before + 1u,
              "T6b: epoch_skip=0 poll must still kick local stream");

        const bool eff_async_1tok = f.killswitch_ignored ? true : false;
        const bool partial_pinned = wddm_remap_should_partial_repair(true, false, true, 64, 128, 1, eff_async_1tok);
        const bool partial_pool   = wddm_remap_should_partial_repair(false, true, true, 64, 128, 1, eff_async_1tok);
        CHECK(partial_pinned, "T6b: async_1tok=0 must restore pinned partial repair at n_tok==1");
        CHECK(partial_pool, "T6b: async_1tok=0 must restore covering-pool partial repair at n_tok==1");
    }
}

void test_t7_multi_domain_epoch_isolation(const falsify_flags & f) {
    int ds0a = 0, ds1a = 0, ds0b = 0, ds1b = 0;
    void * s0a = &ds0a;
    void * s1a = &ds1a;
    void * s0b = &ds0b;
    void * s1b = &ds1b;

    mock_wddm_comm_harness h;
    const int domA = h.register_domain({mock_rank{0, s0a, 0u}, mock_rank{1, s1a, 0u}});
    const int domB = h.register_domain({mock_rank{0, s0b, 0u}, mock_rank{1, s1b, 0u}});
    CHECK(domA == 0 && domB == 1, "T7: domains must receive distinct slots 0 and 1");

    // Forward interleaving: B launches AR, then A runs single-domain comm_flush(A).
    h.launch_ar(domB);
    CHECK(h.epochs.is_slot_dirty(domB) && !h.epochs.is_slot_dirty(domA),
          "T7: only domain B must be dirty after B launches AR");

    h.single_domain_flush(domA, f);
    CHECK(h.epochs.has_pending_ar(domB),
          "T7: single-domain flush(A) must never clear domain B pending epoch");
    CHECK(h.epochs.is_slot_dirty(domB),
          "T7: single-domain flush(A) must never clear domain B dirty state");

    // Blocking site on A's stream must flush B (not skip!), must NOT merge A's stream, and must query all ranks of B.
    const uint64_t a0_before = h.domains[domA].ranks[0].queries;
    const uint64_t a1_before = h.domains[domA].ranks[1].queries;
    h.submirror_site_kick(0, s0a, f);
    CHECK(h.domains[domB].ranks[0].queries == 1u && h.domains[domB].ranks[1].queries == 1u,
          "T7: blocking site must query all ranks of dirty domain B");
    CHECK(h.domains[domA].ranks[0].queries == a0_before && h.domains[domA].ranks[1].queries == a1_before,
          "T7: blocking site must skip clean domain A");
    CHECK(h.stream_merged == 0u && h.local_stream_kicks == 1u,
          "T7: flushing B must not falsely merge A's caller stream");
    CHECK(!h.epochs.any_dirty(), "T7: any_dirty() must return false after B is flushed");

    // Reverse interleaving: A launches AR, then B runs single-domain comm_flush(B).
    h.launch_ar(domA);
    h.single_domain_flush(domB, f);
    CHECK(h.epochs.has_pending_ar(domA),
          "T7: single-domain flush(B) must never clear domain A pending epoch");
    CHECK(h.epochs.is_slot_dirty(domA),
          "T7: single-domain flush(B) must never clear domain A dirty state");

    // Graph pre-drain blocking site must query all ranks of A.
    const uint64_t aq0_before = h.domains[domA].ranks[0].queries;
    const uint64_t aq1_before = h.domains[domA].ranks[1].queries;
    (void) h.flush_blocking_site(-1, nullptr, /*force=*/false, f);
    CHECK(h.domains[domA].ranks[0].queries == aq0_before + 1u &&
          h.domains[domA].ranks[1].queries == aq1_before + 1u,
          "T7: pre-drain blocking site must query all ranks of dirty domain A");

    // Register/unregister boundary: unregistering a dirty slot resets it; re-register starts clean.
    h.launch_ar(domB);
    CHECK(h.epochs.is_slot_dirty(domB),
          "T7: domain B must be dirty before unregister");
    h.unregister_domain(domB);
    CHECK(!h.epochs.is_slot_dirty(domB),
          "T7: unregistering dirty domain B must clear its dirty state");
    CHECK(!h.epochs.has_pending_ar(domB),
          "T7: unregistering domain B must reset its epoch");
    const int domB2 = h.register_domain({mock_rank{0, s0b, 0u}, mock_rank{1, s1b, 0u}});
    CHECK(domB2 == domB, "T7: re-registering should reuse freed slot");
    CHECK(!h.epochs.is_slot_dirty(domB2), "T7: re-registered domain slot must start clean");

    // Out-of-range overflow slot (-1 / >= kMaxDomains) must be safely ignored.
    CHECK(h.epochs.mark_ar_launched(-1) == 0u && h.epochs.mark_ar_launched(kMaxDomains) == 0u,
          "T7: overflow slots must be ignored safely");
}

struct mock_map_table {
    bool   async_1tok_enabled      = true;
    bool   events_ensured          = false;
    bool   dr_map_ok               = false;
    bool   dr_map_submirror        = false;
    bool   slot_dirty              = false;
    bool   pool_dirty              = false;
    bool   dr_map_upload_lost      = false;
    bool   dr_map_reader_lost      = false;
    bool   upload_ev_created       = false;
    bool   upload_ev_recorded      = false;
    bool   upload_ev_done          = true;
    void * upload_ev_owner         = nullptr;
    bool   reader_ev_created       = false;
    bool   reader_ev_recorded      = false;
    bool   reader_ev_done          = true;
    void * reader_ev_owner         = nullptr;
    void * dr_map_stream           = nullptr;
    int    device_map_mode         = -1;   // 0 = async !submirror, 1 = sync submirror

    // Fault injection toggles for negative/boundary cases.
    bool   kernel_launch_fail_next = false;
    bool   upload_record_fail_next = false;
    bool   reader_record_fail_next = false;

    // Runtime API counters (used to verify P2 zero-new-event contract when async_1tok=0).
    uint64_t remap_ev_creates      = 0u;
    uint64_t remap_ev_records      = 0u;
    uint64_t remap_ev_queries      = 0u;
    uint64_t upload_ev_reuse_q     = 0u;
    uint64_t stream_sync_calls     = 0u;

    void ensure_events() {
        if (events_ensured) {
            return;
        }
        upload_ev_created = true;
        if (wddm_remap_should_track_reader_event(async_1tok_enabled)) {
            reader_ev_created = true;
            ++remap_ev_creates;
        }
        events_ensured = true;
    }

    bool query_upload_ev() const {
        return upload_ev_created && upload_ev_done;
    }

    bool query_reader_ev() {
        ++remap_ev_queries;
        return reader_ev_created && reader_ev_done;
    }

    // Mirrors devremap_prep_locked + moe_cache_remap_kernel launch metadata update.
    bool prep_and_launch(void * stream, bool submirror, const falsify_flags & f) {
        ensure_events();
        const bool track_reader = wddm_remap_should_track_reader_event(async_1tok_enabled);
        const bool same_stream  = !track_reader || (dr_map_stream == nullptr || dr_map_stream == stream);

        if (wddm_remap_map_needs_upload(slot_dirty, dr_map_ok, pool_dirty, dr_map_submirror, submirror)) {
            const bool upload_done = !dr_map_upload_lost && (!upload_ev_recorded || query_upload_ev());
            const bool reader_done = (!track_reader || same_stream)
                ? true
                : (!dr_map_reader_lost && query_reader_ev());
            const bool can_write = f.cross_stream_map
                ? upload_done
                : wddm_remap_can_overwrite_map(upload_done, same_stream, reader_done);
            if (!can_write) {
                return false;
            }
            // Enqueue H2D.
            device_map_mode = submirror ? 1 : 0;
            upload_ev_done  = false;
            bool upload_rec_ok = true;
            if (upload_record_fail_next) {
                upload_record_fail_next = false;
                upload_rec_ok           = false;
                const bool handle_fail  = f.a0_upload_fail
                    ? true
                    : wddm_remap_handle_upload_record_fail(async_1tok_enabled);
                if (handle_fail) {
                    dr_map_upload_lost = true;
                    dr_map_ok          = false;
                    dr_map_submirror   = false;
                    dr_map_stream      = stream;
                    return false;
                }
            }
            if (upload_rec_ok) {
                upload_ev_recorded = true;
                upload_ev_owner    = stream;
                dr_map_upload_lost = false;
            }
            dr_map_ok        = true;
            dr_map_submirror = submirror;
            slot_dirty       = false;
            pool_dirty       = false;
            if (track_reader) {
                dr_map_stream = stream;
            }
        } else if (track_reader && !same_stream) {
            ++upload_ev_reuse_q;
            const bool upload_done = !dr_map_upload_lost && query_upload_ev();
            const bool reader_done = !dr_map_reader_lost && query_reader_ev();
            const bool can_reuse = f.cross_stream_h2d_reuse
                ? reader_done
                : wddm_remap_can_reuse_map(upload_done, same_stream, reader_done);
            if (!can_reuse) {
                return false;
            }
        }

        if (kernel_launch_fail_next) {
            kernel_launch_fail_next = false;
            // Launch failed: do not record dr_remap_ev or mutate dr_map_stream beyond what upload set.
            return false;
        }

        if (track_reader) {
            ++remap_ev_records;
            if (reader_record_fail_next) {
                reader_record_fail_next = false;
                dr_map_reader_lost      = true;
            } else {
                dr_map_reader_lost = false;
                reader_ev_recorded = true;
                reader_ev_owner    = stream;
                reader_ev_done     = false;   // kernel launch is now in flight on `stream`
            }
            dr_map_stream = stream;
        }
        return true;
    }

    // Mirrors moe_cache_stream_destroyed for dr_map_ev / dr_remap_ev / dr_map_stream.
    void stream_destroyed(void * stream) {
        if (upload_ev_created && upload_ev_recorded && upload_ev_owner == stream) {
            upload_ev_created  = false;
            upload_ev_recorded = false;
            upload_ev_owner    = nullptr;
            upload_ev_done     = true;
            dr_map_ok          = false;
            dr_map_submirror   = false;
            events_ensured     = false;
        }
        if (wddm_remap_should_track_reader_event(async_1tok_enabled)) {
            if (reader_ev_created && reader_ev_recorded && reader_ev_owner == stream) {
                reader_ev_created  = false;
                reader_ev_recorded = false;
                reader_ev_owner    = nullptr;
                reader_ev_done     = true;
                events_ensured     = false;
            }
            if (dr_map_stream == stream) {
                if (dr_map_reader_lost || dr_map_upload_lost) {
                    ++stream_sync_calls;
                }
                dr_map_stream      = nullptr;
                dr_map_reader_lost = false;
                dr_map_upload_lost = false;
            }
        }
    }
};

void test_t8_cross_stream_map_overwrite_guard(const falsify_flags & f) {
    int dummy_a = 0, dummy_b = 0, dummy_c = 0;
    void * streamA = &dummy_a;
    void * streamB = &dummy_b;
    void * streamC = &dummy_c;

    // Pure planning helper checks for overwrite and reuse.
    CHECK(!wddm_remap_can_overwrite_map(false, true, true),
          "T8: unfinished H2D upload must forbid overwrite");
    CHECK(!wddm_remap_can_overwrite_map(true, false, false),
          "T8: cross-stream overwrite with in-flight reader must be forbidden");
    CHECK(wddm_remap_can_overwrite_map(true, true, false),
          "T8: same-stream FIFO overwrite must be allowed once upload is done");
    CHECK(wddm_remap_can_overwrite_map(true, false, true),
          "T8: cross-stream overwrite after reader drains must be allowed");

    CHECK(wddm_remap_can_reuse_map(false, true, false),
          "T8: same-stream reuse must be allowed by stream FIFO");
    CHECK(!wddm_remap_can_reuse_map(false, false, true),
          "T8: cross-stream reuse with in-flight H2D upload must be forbidden");
    CHECK(!wddm_remap_can_reuse_map(true, false, false),
          "T8: cross-stream reuse with in-flight reader must be forbidden");
    CHECK(wddm_remap_can_reuse_map(true, false, true),
          "T8: cross-stream reuse after upload and reader drain must be allowed");

    // 1 -> 4 interleaving: A uploads async map (H2D done, reader still in flight); B tries sync mode switch.
    {
        mock_map_table tbl;
        CHECK(tbl.prep_and_launch(streamA, /*submirror=*/false, f),
              "T8: stream A initial async launch must succeed");
        CHECK(tbl.device_map_mode == 0 && !tbl.dr_map_submirror && tbl.dr_map_stream == streamA,
              "T8: table must record async mode and stream A");

        tbl.upload_ev_done = true;
        tbl.reader_ev_done = false;

        const bool b_ok = tbl.prep_and_launch(streamB, /*submirror=*/true, f);
        CHECK(!b_ok, "T8: 1->4 cross-stream switch while A reader is active must decline");
        CHECK(tbl.device_map_mode == 0, "T8: declined switch must not overwrite dr_map_dev");
        CHECK(!tbl.dr_map_submirror, "T8: declined switch must not mutate dr_map_submirror");
        CHECK(tbl.dr_map_stream == streamA, "T8: declined switch must preserve dr_map_stream == A");

        tbl.reader_ev_done = true;
        CHECK(tbl.prep_and_launch(streamB, /*submirror=*/true, f),
              "T8: 1->4 cross-stream retry after A drains must succeed");
        CHECK(tbl.device_map_mode == 1 && tbl.dr_map_submirror && tbl.dr_map_stream == streamB,
              "T8: retry must publish sync mode and stream B");
    }

    // 4 -> 1 reverse interleaving: B holds active sync reader; A tries async mode switch.
    {
        mock_map_table tbl;
        CHECK(tbl.prep_and_launch(streamB, /*submirror=*/true, f),
              "T8: stream B initial sync launch must succeed");
        tbl.upload_ev_done = true;
        tbl.reader_ev_done = false;

        const bool a_ok = tbl.prep_and_launch(streamA, /*submirror=*/false, f);
        CHECK(!a_ok, "T8: 4->1 cross-stream switch while B reader is active must decline");
        CHECK(tbl.device_map_mode == 1, "T8: declined 4->1 switch must not overwrite dr_map_dev");
        CHECK(tbl.dr_map_submirror, "T8: declined 4->1 switch must not mutate dr_map_submirror");
        CHECK(tbl.dr_map_stream == streamB, "T8: declined 4->1 switch must preserve dr_map_stream == B");

        tbl.reader_ev_done = true;
        CHECK(tbl.prep_and_launch(streamA, /*submirror=*/false, f),
              "T8: 4->1 cross-stream retry after B drains must succeed");
        CHECK(tbl.device_map_mode == 0 && !tbl.dr_map_submirror && tbl.dr_map_stream == streamA,
              "T8: retry must publish async mode and stream A");
    }

    // Exact P1-2 interleaving: A completes -> B switches mode, H2D pending & kernel launch fails ->
    // C cross-stream same-mode reuse must decline -> B same-stream retry succeeds ->
    // after B H2D completes, C cross-stream retry succeeds.
    {
        mock_map_table tbl;
        CHECK(tbl.prep_and_launch(streamA, /*submirror=*/true, f),
              "T8-P1-2: stream A sync launch must succeed");
        tbl.upload_ev_done = true;
        tbl.reader_ev_done = true;

        tbl.kernel_launch_fail_next = true;
        const bool b_fail = tbl.prep_and_launch(streamB, /*submirror=*/false, f);
        CHECK(!b_fail, "T8-P1-2: stream B must fail when remap kernel launch fails");
        CHECK(tbl.dr_map_ok && !tbl.dr_map_submirror && tbl.dr_map_stream == streamB,
              "T8-P1-2: B upload metadata reflects stream B async H2D");
        CHECK(!tbl.upload_ev_done && tbl.reader_ev_done,
              "T8-P1-2: B H2D is still pending while old reader event (A) is done");

        const bool c_early = tbl.prep_and_launch(streamC, /*submirror=*/false, f);
        CHECK(!c_early,
              "T8-P1-2: stream C cross-stream reuse while B H2D is pending must decline");
        CHECK(tbl.dr_map_stream == streamB,
              "T8-P1-2: declined C must preserve dr_map_stream == B");

        // B same-stream retry is ordered by FIFO even while H2D is pending.
        CHECK(tbl.prep_and_launch(streamB, /*submirror=*/false, f),
              "T8-P1-2: stream B same-stream retry must succeed via FIFO");

        // Once B's H2D and reader complete, stream C cross-stream retry succeeds.
        tbl.upload_ev_done = true;
        tbl.reader_ev_done = true;
        CHECK(tbl.prep_and_launch(streamC, /*submirror=*/false, f),
              "T8-P1-2: stream C retry after B H2D and reader complete must succeed");
    }

    // Upload event record failure + stream destruction safety: retiring A must not clear B's lost flag.
    {
        mock_map_table tbl;
        CHECK(tbl.prep_and_launch(streamA, /*submirror=*/true, f),
              "T8-uprec: stream A initial launch must succeed");
        tbl.upload_ev_done = true;
        tbl.reader_ev_done = true;

        tbl.upload_record_fail_next = true;
        CHECK(!tbl.prep_and_launch(streamB, /*submirror=*/false, f),
              "T8-uprec: stream B must decline when dr_map_ev.record fails");
        CHECK(tbl.dr_map_upload_lost && !tbl.dr_map_ok && tbl.dr_map_stream == streamB,
              "T8-uprec: upload record failure must mark upload lost and owner B");

        tbl.stream_destroyed(streamA);
        CHECK(tbl.dr_map_upload_lost && tbl.dr_map_stream == streamB,
              "T8-uprec: retiring old owner A must not clear B's upload_lost flag");
        CHECK(!tbl.prep_and_launch(streamC, /*submirror=*/false, f),
              "T8-uprec: stream C must decline while B upload is lost");
        CHECK(!tbl.prep_and_launch(streamB, /*submirror=*/false, f),
              "T8-uprec: stream B overwrite must decline while B upload staging is lost");

        const uint64_t sync_before = tbl.stream_sync_calls;
        tbl.stream_destroyed(streamB);
        CHECK(tbl.stream_sync_calls == sync_before + 1u &&
              !tbl.dr_map_upload_lost && tbl.dr_map_stream == nullptr,
              "T8-uprec: destroying B must sync stream B before clearing upload_lost");
        CHECK(tbl.prep_and_launch(streamC, /*submirror=*/false, f),
              "T8-uprec: stream C must succeed after B is drained and destroyed");
    }

    // Reader event record failure + stream destruction safety: retiring A must not clear B's lost flag.
    {
        mock_map_table tbl;
        CHECK(tbl.prep_and_launch(streamA, /*submirror=*/true, f),
              "T8-rdrec: stream A initial launch must succeed");
        tbl.upload_ev_done = true;
        tbl.reader_ev_done = true;

        tbl.reader_record_fail_next = true;
        CHECK(tbl.prep_and_launch(streamB, /*submirror=*/true, f),
              "T8-rdrec: stream B launch itself succeeded despite record failure");
        CHECK(tbl.dr_map_reader_lost && tbl.dr_map_stream == streamB,
              "T8-rdrec: reader record failure must mark reader lost and owner B");

        tbl.stream_destroyed(streamA);
        CHECK(tbl.dr_map_reader_lost && tbl.dr_map_stream == streamB,
              "T8-rdrec: retiring old owner A must not clear B's reader_lost flag");
        CHECK(!tbl.prep_and_launch(streamC, /*submirror=*/true, f),
              "T8-rdrec: stream C must decline while B reader is lost");

        const uint64_t sync_before = tbl.stream_sync_calls;
        tbl.stream_destroyed(streamB);
        CHECK(tbl.stream_sync_calls == sync_before + 1u &&
              !tbl.dr_map_reader_lost && tbl.dr_map_stream == nullptr,
              "T8-rdrec: destroying B must sync stream B before clearing reader_lost");
        CHECK(tbl.prep_and_launch(streamC, /*submirror=*/true, f),
              "T8-rdrec: stream C must succeed after B is drained and destroyed");
    }
}

void test_t9_async_1tok_off_zero_new_event(const falsify_flags & f) {
    int dummy_a = 0, dummy_b = 0;
    void * streamA = &dummy_a;
    void * streamB = &dummy_b;

    CHECK(!wddm_remap_should_track_reader_event(false),
          "T9: async_1tok=0 must disable dr_remap_ev tracking");
    CHECK(wddm_remap_should_track_reader_event(true),
          "T9: async_1tok=1 must enable dr_remap_ev tracking");
    CHECK(!wddm_remap_handle_upload_record_fail(false),
          "T9: async_1tok=0 must preserve r735 A0 upload event record-fail semantics");
    CHECK(wddm_remap_handle_upload_record_fail(true),
          "T9: async_1tok=1 must handle upload event record failure safely");

    // ASYNC_1TOK=0: zero dr_remap_ev creates, records, queries, and zero extra reuse queries.
    {
        mock_map_table tbl;
        tbl.async_1tok_enabled = false;
        CHECK(tbl.prep_and_launch(streamA, /*submirror=*/true, f),
              "T9: async_1tok=0 initial launch must succeed");
        CHECK(tbl.prep_and_launch(streamA, /*submirror=*/true, f),
              "T9: async_1tok=0 same-stream steady reuse must succeed");
        CHECK(tbl.prep_and_launch(streamB, /*submirror=*/true, f),
              "T9: async_1tok=0 cross-stream reuse must not block on absent dr_remap_ev");
        tbl.stream_destroyed(streamA);
        CHECK(tbl.remap_ev_creates == 0u,
              "T9: async_1tok=0 must create 0 new dr_remap_ev handles");
        CHECK(tbl.remap_ev_records == 0u,
              "T9: async_1tok=0 must record 0 new dr_remap_ev events");
        CHECK(tbl.remap_ev_queries == 0u,
              "T9: async_1tok=0 must issue 0 dr_remap_ev queries");
        CHECK(tbl.upload_ev_reuse_q == 0u,
              "T9: async_1tok=0 must issue 0 extra dr_map_ev queries on reuse");
        CHECK(tbl.stream_sync_calls == 0u,
              "T9: async_1tok=0 teardown must issue 0 extra stream syncs");
    }

    // ASYNC_1TOK=0 + legacy dr_map_ev.record(stream) failure: strictly matches r735 A0
    // (no dr_map_upload_lost, no decline, no dr_map_stream owner, no extra stream sync).
    {
        mock_map_table tbl;
        tbl.async_1tok_enabled      = false;
        tbl.upload_record_fail_next = true;
        CHECK(tbl.prep_and_launch(streamA, /*submirror=*/true, f),
              "T9-A0-upfail: async_1tok=0 must ignore legacy dr_map_ev.record failure");
        CHECK(!tbl.dr_map_upload_lost,
              "T9-A0-upfail: async_1tok=0 must not set dr_map_upload_lost");
        CHECK(tbl.dr_map_ok && tbl.dr_map_submirror && tbl.dr_map_stream == nullptr,
              "T9-A0-upfail: async_1tok=0 must publish map without tracking dr_map_stream");
        CHECK(tbl.prep_and_launch(streamA, /*submirror=*/true, f),
              "T9-A0-upfail: subsequent same-stream call must not be blocked");
        CHECK(tbl.prep_and_launch(streamB, /*submirror=*/true, f),
              "T9-A0-upfail: subsequent cross-stream call must not be blocked");
        tbl.slot_dirty     = true;
        tbl.upload_ev_done = true;
        CHECK(tbl.prep_and_launch(streamA, /*submirror=*/true, f),
              "T9-A0-upfail: subsequent upload must not be blocked by upload_lost");
        tbl.stream_destroyed(streamA);
        CHECK(tbl.remap_ev_creates == 0u && tbl.remap_ev_records == 0u &&
              tbl.remap_ev_queries == 0u && tbl.upload_ev_reuse_q == 0u,
              "T9-A0-upfail: async_1tok=0 must issue 0 new reader/reuse event calls");
        CHECK(tbl.stream_sync_calls == 0u,
              "T9-A0-upfail: async_1tok=0 teardown must issue 0 extra stream syncs");
    }

    // ASYNC_1TOK=1: lazily creates and records 1 dr_remap_ev per active table.
    {
        mock_map_table tbl;
        tbl.async_1tok_enabled = true;
        CHECK(tbl.prep_and_launch(streamA, /*submirror=*/false, f),
              "T9: async_1tok=1 initial launch must succeed");
        CHECK(tbl.remap_ev_creates == 1u && tbl.remap_ev_records == 1u,
              "T9: async_1tok=1 must lazily create and record dr_remap_ev");
    }
}

void test_t10_event_kick_decoupled_killswitch(const falsify_flags & f) {
    int dummy_s0 = 0;
    void * s0 = &dummy_s0;

    CHECK(wddm_remap_should_event_kick(true), "T10: event_kick=1 must enable WDDM event kick");
    CHECK(!wddm_remap_should_event_kick(false), "T10: event_kick=0 must disable WDDM event kick");

    // Micro-isolation arm (ASYNC_1TOK=0, EPOCH_SKIP=0, WDDM_EVENT_KICK=1):
    // 1x kick_ev per launch with 0 dr_remap_ev records.
    {
        mock_map_table tbl;
        tbl.async_1tok_enabled = false;
        CHECK(tbl.prep_and_launch(s0, /*submirror=*/true, f),
              "T10: async_1tok=0 submirror launch must succeed");
        CHECK(tbl.remap_ev_creates == 0u && tbl.remap_ev_records == 0u,
              "T10: async_1tok=0 must keep dr_remap_ev disabled while event kick runs independently");

        mock_wddm_comm_harness h;
        h.epoch_skip_enabled = false;
        h.event_kick_enabled = true;
        h.submirror_site_kick(0, s0, f);
        CHECK(h.last_kick_before_flush,
              "T10: event kick must fire before comm_flush_ex");
        CHECK(h.event_kicks == 1u && h.local_stream_kicks == 1u,
              "T10: event_kick=1 with epoch_skip=0 must issue 1 event kick + 1 stream query");

        // Poll tick must issue only hipStreamQuery, never duplicate event kicks.
        h.submirror_poll_tick(1, f);
        CHECK(h.event_kicks == 1u && h.local_stream_kicks == 2u,
              "T10: poll tick must not record redundant kick events");

        // Record failure must degrade cleanly to hipStreamQuery without incrementing event_kicks.
        h.event_kick_fail = true;
        h.submirror_site_kick(0, s0, f);
        CHECK(h.event_kicks == 1u && h.local_stream_kicks == 3u,
              "T10: failed event kick must degrade to stream query without counting kick");
    }

    // Micro-isolation arm (ASYNC_1TOK=1, EPOCH_SKIP=1, WDDM_EVENT_KICK=0):
    // Kill-switch off must issue 0 event kicks even when ASYNC_1TOK=1 and EPOCH_SKIP=1.
    {
        mock_map_table tbl;
        tbl.async_1tok_enabled = true;
        CHECK(tbl.prep_and_launch(s0, /*submirror=*/true, f),
              "T10: async_1tok=1 submirror launch must succeed");
        CHECK(tbl.remap_ev_records == 1u,
              "T10: async_1tok=1 keeps dr_remap_ev tracking independent of event_kick=0");

        mock_wddm_comm_harness h;
        h.epoch_skip_enabled = true;
        h.event_kick_enabled = false;
        h.submirror_site_kick(0, s0, f);
        CHECK(h.event_kicks == 0u,
              "T10: event_kick=0 must issue 0 event kicks even with async_1tok=1 and epoch_skip=1");
        CHECK(h.local_stream_kicks == 1u,
              "T10: event_kick=0 must still issue hipStreamQuery");
    }
}

void test_t11_poll_telemetry_honest_accounting(const falsify_flags & f) {
    int dummy_s0 = 0, dummy_s1 = 0;
    void * s0 = &dummy_s0;
    void * s1 = &dummy_s1;

    CHECK(!wddm_remap_should_count_ge1ms_wait(0), "T11: elapsed_ms==0 must not count ge1ms wait");
    CHECK(wddm_remap_should_count_ge1ms_wait(1), "T11: elapsed_ms==1 must count ge1ms wait");
    CHECK(!wddm_remap_should_count_force_comm_flush(false),
          "T11: force comm flush count must be false when comm_flush_force did no work");
    CHECK(wddm_remap_should_count_force_comm_flush(true),
          "T11: force comm flush count must be true when comm_flush_force flushed a domain");

    // Case 1: epoch_skip=0, active_comms=0 (A0 on M1c_layer): ge1ms wait MUST be counted, force_comm_flushes == 0.
    {
        mock_wddm_comm_harness h;
        h.epoch_skip_enabled = false;
        h.submirror_poll_tick(0, f);
        CHECK(h.poll_ge1ms_waits == 0u && h.poll_force_comm_flushes == 0u,
              "T11: elapsed_ms==0 must not increment either poll telemetry counter");
        h.submirror_poll_tick(1, f);
        CHECK(h.poll_ge1ms_waits == 1u,
              "T11: epoch_skip=0 and active_comms=0 must still count poll_ge1ms_waits");
        CHECK(h.poll_force_comm_flushes == 0u,
              "T11: epoch_skip=0 and active_comms=0 must report 0 poll_force_comm_flushes");
    }

    // Case 2: epoch_skip=1, active_comms=0 (A1/A2 on M1c_layer): ge1ms wait counted, force_comm_flushes MUST stay 0.
    {
        mock_wddm_comm_harness h;
        h.epoch_skip_enabled = true;
        h.submirror_poll_tick(1, f);
        CHECK(h.poll_ge1ms_waits == 1u,
              "T11: epoch_skip=1 and active_comms=0 must count poll_ge1ms_waits");
        CHECK(h.poll_force_comm_flushes == 0u,
              "T11: active_comms==0 must never increment poll_force_comm_flushes");
    }

    // Case 3: epoch_skip=1, active_comms=1, site_flush_enabled=false: comm_flush_force returns false -> 0.
    {
        mock_wddm_comm_harness h;
        h.epoch_skip_enabled = true;
        h.site_flush_enabled = false;
        (void) h.register_domain({mock_rank{0, s0, 0u}, mock_rank{1, s1, 0u}});
        h.submirror_poll_tick(1, f);
        CHECK(h.poll_ge1ms_waits == 1u,
              "T11: site_flush_enabled=false must still count poll_ge1ms_waits");
        CHECK(h.poll_force_comm_flushes == 0u,
              "T11: site_flush_enabled=false must never increment poll_force_comm_flushes");
    }

    // Case 4: epoch_skip=1, active_comms=1, site_flush_enabled=true (M1c_tensor): both counters increment honestly.
    {
        mock_wddm_comm_harness h;
        h.epoch_skip_enabled = true;
        h.site_flush_enabled = true;
        (void) h.register_domain({mock_rank{0, s0, 0u}, mock_rank{1, s1, 0u}});
        h.submirror_poll_tick(1, f);
        CHECK(h.poll_ge1ms_waits == 1u,
              "T11: active comm flush tick must count poll_ge1ms_waits");
        CHECK(h.poll_force_comm_flushes == 1u && h.force_flushes == 1u,
              "T11: active comm flush tick must increment poll_force_comm_flushes once");
    }
}

} // namespace

int main(int argc, char ** argv) {
    falsify_flags f;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--falsify-wddm-remap-skip-active-ar") == 0) {
            f.skip_active_ar = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-lost-concurrent-ar") == 0) {
            f.lost_concurrent_ar = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-cross-device-merge") == 0) {
            f.cross_device_merge = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-no-comm-takes-lock") == 0) {
            f.no_comm_takes_lock = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-stale-map-switch") == 0) {
            f.stale_map_switch = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-async-without-cold") == 0) {
            f.async_without_cold = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-timeout-no-force") == 0) {
            f.timeout_no_force = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-killswitch-ignored") == 0) {
            f.killswitch_ignored = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-cross-domain-clear") == 0) {
            f.cross_domain_clear = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-cross-stream-map") == 0) {
            f.cross_stream_map = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-killswitch-poll") == 0) {
            f.killswitch_poll = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-false-clean-window") == 0) {
            f.false_clean_window = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-cross-stream-h2d-reuse") == 0) {
            f.cross_stream_h2d_reuse = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-a0-upload-fail") == 0) {
            f.a0_upload_fail = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-event-kick-killswitch") == 0) {
            f.event_kick_killswitch = true;
        } else if (std::strcmp(argv[i], "--falsify-wddm-remap-poll-telemetry-gating") == 0) {
            f.poll_telemetry_gating = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    test_t1_no_comm_zero_lock_skip(f);
    test_t2_active_ar_must_flush_and_merge(f);
    test_t3_concurrent_ar_during_flush_never_lost(f);
    test_t4_device_stream_isolation(f);
    test_t5_async_1tok_and_mode_switch_dirty(f);
    test_t6_timeout_force_flush_and_kill_switch(f);
    test_t7_multi_domain_epoch_isolation(f);
    test_t8_cross_stream_map_overwrite_guard(f);
    test_t9_async_1tok_off_zero_new_event(f);
    test_t10_event_kick_decoupled_killswitch(f);
    test_t11_poll_telemetry_honest_accounting(f);

    if (g_fails > 0) {
        std::fprintf(stderr, "test-moe-wddm-remap-plan: FAILED (%d/%d checks failed)\n", g_fails, g_checks);
        return 1;
    }
    std::printf("test-moe-wddm-remap-plan: PASSED (%d checks)\n", g_checks);
    return 0;
}

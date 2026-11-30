#pragma once

// Pure C++17 decision helpers and lock-free AR-dirty epoch state machine for
// Windows WDDM device-remap and comm-flush optimizations (OPT-WDDM-REMAP).
// Kept free of CUDA/HIP/Windows headers so CPU unit tests exercise the exact
// production logic without GPU or OS dependencies.

#include <atomic>
#include <cstdint>

struct wddm_comm_epoch_state {
    std::atomic<uint64_t> pending_epoch{0u};
    std::atomic<uint64_t> flushed_epoch{0u};

    uint64_t mark_ar_launched() {
        return pending_epoch.fetch_add(1u, std::memory_order_seq_cst) + 1u;
    }

    uint64_t read_flush_snapshot() const {
        return pending_epoch.load(std::memory_order_seq_cst);
    }

    void advance_flushed(uint64_t snap) {
        uint64_t cur = flushed_epoch.load(std::memory_order_seq_cst);
        while (cur < snap) {
            if (flushed_epoch.compare_exchange_weak(
                    cur, snap, std::memory_order_seq_cst, std::memory_order_seq_cst)) {
                break;
            }
        }
    }

    bool has_pending_ar() const {
        // Load flushed before pending so a concurrent advance + launch never
        // produces a false-clean (old_pending <= new_flushed) observation.
        const uint64_t flushed = flushed_epoch.load(std::memory_order_seq_cst);
        const uint64_t pending = pending_epoch.load(std::memory_order_seq_cst);
        return flushed < pending;
    }

    bool needs_flush(
            uint64_t active_comms,
            bool site_flush_enabled,
            bool graph_capturing,
            bool epoch_skip_enabled) const {
        if (!site_flush_enabled || graph_capturing || active_comms == 0u) {
            return false;
        }
        if (!epoch_skip_enabled) {
            return true;
        }
        return has_pending_ar();
    }

    void reset() {
        pending_epoch.store(0u, std::memory_order_seq_cst);
        flushed_epoch.store(0u, std::memory_order_seq_cst);
    }
};

// Per-domain epoch registry (window-free: no shared dirty bitmask).
// Each registered comm domain owns an independent monotonic pending/flushed pair
// and an active flag.  The lock-free fast path scans all MaxSlots entries directly
// so a concurrent AR launch can never observe a transient false-clean state between
// a bitmask clear and a post-clear recheck.
template <int MaxSlots = 8>
struct wddm_comm_epoch_registry {
    static_assert(MaxSlots > 0 && MaxSlots <= 64, "MaxSlots must be in [1, 64]");

    wddm_comm_epoch_state slots[MaxSlots];
    std::atomic<bool>     active[MaxSlots];

    wddm_comm_epoch_registry() {
        for (int i = 0; i < MaxSlots; ++i) {
            active[i].store(false, std::memory_order_relaxed);
        }
    }

    void register_slot(int slot) {
        if (slot < 0 || slot >= MaxSlots) {
            return;
        }
        slots[slot].reset();
        active[slot].store(true, std::memory_order_seq_cst);
    }

    void unregister_slot(int slot) {
        if (slot < 0 || slot >= MaxSlots) {
            return;
        }
        active[slot].store(false, std::memory_order_seq_cst);
        slots[slot].reset();
    }

    uint64_t mark_ar_launched(int slot) {
        if (slot < 0 || slot >= MaxSlots) {
            return 0u;
        }
        if (!active[slot].load(std::memory_order_seq_cst)) {
            return 0u;
        }
        return slots[slot].mark_ar_launched();
    }

    uint64_t read_flush_snapshot(int slot) const {
        if (slot < 0 || slot >= MaxSlots) {
            return 0u;
        }
        return slots[slot].read_flush_snapshot();
    }

    void advance_flushed(int slot, uint64_t snap) {
        if (slot < 0 || slot >= MaxSlots) {
            return;
        }
        // Only monotonically advance flushed_epoch up to the pre-flush snapshot.
        // Any AR launched after read_flush_snapshot keeps flushed < pending true
        // at every instant until a subsequent flush covers that snapshot.
        slots[slot].advance_flushed(snap);
    }

    bool has_pending_ar(int slot) const {
        if (slot < 0 || slot >= MaxSlots) {
            return false;
        }
        return slots[slot].has_pending_ar();
    }

    bool is_slot_dirty(int slot) const {
        if (slot < 0 || slot >= MaxSlots) {
            return false;
        }
        return active[slot].load(std::memory_order_seq_cst) && slots[slot].has_pending_ar();
    }

    bool any_dirty() const {
        for (int i = 0; i < MaxSlots; ++i) {
            if (is_slot_dirty(i)) {
                return true;
            }
        }
        return false;
    }

    bool needs_flush(
            uint64_t active_comms,
            bool site_flush_enabled,
            bool graph_capturing,
            bool epoch_skip_enabled) const {
        if (!site_flush_enabled || graph_capturing || active_comms == 0u) {
            return false;
        }
        if (!epoch_skip_enabled) {
            return true;
        }
        return any_dirty();
    }

    void reset() {
        for (int i = 0; i < MaxSlots; ++i) {
            active[i].store(false, std::memory_order_seq_cst);
            slots[i].reset();
        }
    }
};

// Decide whether a partial (overflowing) MoE table must route through the
// synchronous sub-mirror miss/repair path instead of the async !submirror path.
// Under M2 (async_1tok_enabled == true), single-token decode (n_tok == 1) on a
// cold-capable table (pinned master or covering host pool) bypasses the sync
// sub-mirror barrier because there is no multi-token warp PCIe read amplification.
static inline bool wddm_remap_should_partial_repair(
        bool table_cold_ok,
        bool dr_pool_ok,
        bool pool_repair_env,
        int slots,
        int n_experts,
        int64_t n_tok,
        bool async_1tok_enabled) {
    const bool cold_ok = table_cold_ok || dr_pool_ok;
    if (async_1tok_enabled && n_tok == 1 && cold_ok) {
        return false;
    }
    if (table_cold_ok) {
        return slots < n_experts;
    }
    return pool_repair_env && cold_ok && slots < n_experts;
}

// Decide whether dr_map_dev must be rebuilt and re-uploaded before launching
// moe_cache_remap_kernel.  Switching between async !submirror (cold ids) and
// sync submirror (-1 miss sentinel) sets mode_dirty so stale encodings are
// never consumed by a subsequent kernel.
static inline bool wddm_remap_map_needs_upload(
        bool slot_dirty,
        bool dr_map_ok,
        bool pool_dirty,
        bool dr_map_submirror,
        bool submirror) {
    const bool mode_dirty = dr_map_ok && (dr_map_submirror != submirror);
    return slot_dirty || !dr_map_ok || pool_dirty || mode_dirty;
}

// Decide whether per-table reader event tracking (dr_remap_ev) is active.
// Kept strictly under GGML_MOE_DEVREMAP_ASYNC_1TOK (default 0, opt-in M2:
// n_tok == 1 !submirror bypass and cross-stream map reader protection),
// decoupled from WDDM event kick (wddm_remap_should_event_kick).  When
// ASYNC_1TOK=0, no dr_remap_ev is created, recorded, or queried so resource
// usage matches A0.
static inline bool wddm_remap_should_track_reader_event(bool async_1tok_enabled) {
    return async_1tok_enabled;
}

// Decide whether Windows HIP sub-mirror remap should issue a single lightweight
// DisableTiming hipEventRecord(kick_ev, s) right after moe_cache_remap_kernel
// launch and before ggml_cuda_win32_flush_active_comm_ex to push the UMD command
// buffer promptly to KMD regardless of EPOCH_SKIP.
// Controlled solely by GGML_MOE_DEVREMAP_WDDM_EVENT_KICK (default 1; 0 for A/B
// micro-isolation), independent of ASYNC_1TOK and EPOCH_SKIP.
static inline bool wddm_remap_should_event_kick(bool event_kick_enabled) {
    return event_kick_enabled;
}

// Decide whether a failed dr_map_ev.record(stream) should track dr_map_upload_lost,
// clear dr_map_ok, record dr_map_stream, and decline (protecting staging against
// cross-stream reuse/overwrite).  When GGML_MOE_DEVREMAP_ASYNC_1TOK=0 (r735 A0
// baseline), preserve `(void) t.dr_map_ev.record(stream);` semantics with no
// upload_lost tracking, no decline, and no extra stream teardown sync.
static inline bool wddm_remap_handle_upload_record_fail(bool async_1tok_enabled) {
    return async_1tok_enabled;
}

// Decide whether dr_map_dev may safely be overwritten on `stream`.
// In addition to the staging upload event completing, a cross-stream overwrite
// must wait for the previous stream's remap kernel reader event to drain.
static inline bool wddm_remap_can_overwrite_map(
        bool upload_ev_done,
        bool same_stream,
        bool reader_ev_done) {
    if (!upload_ev_done) {
        return false;
    }
    if (!same_stream && !reader_ev_done) {
        return false;
    }
    return true;
}

// Decide whether an existing dr_map_dev mapping may be reused without upload on
// `stream`.  Same-stream reuse is ordered by GPU stream FIFO.  Cross-stream reuse
// must wait for BOTH the previous H2D upload event (which may still be in flight
// if a remap kernel launch failed) AND the previous reader event to complete.
static inline bool wddm_remap_can_reuse_map(
        bool upload_ev_done,
        bool same_stream,
        bool reader_ev_done) {
    if (same_stream) {
        return true;
    }
    return upload_ev_done && reader_ev_done;
}

// Decide whether devremap_stream_flush(s) is still required after the blocking-site
// comm flush.  When epoch_skip_enabled is true and comm_flush already queried the
// exact (caller_device, caller_stream), the duplicate stream query is skipped.
static inline bool wddm_remap_should_stream_flush(
        bool caller_stream_flushed,
        bool epoch_skip_enabled) {
    if (!epoch_skip_enabled) {
        return true;
    }
    return !caller_stream_flushed;
}

// Decide whether the sub-mirror spin-wait poll loop should issue an unconditional
// forced comm flush (bypassing epoch gating) as a WDDM TDR safety net.
// When epoch_skip_enabled is false (r735 A0 baseline), polling only kicks the local stream.
static inline bool wddm_remap_should_force_comm_flush(
        int64_t elapsed_ms,
        bool epoch_skip_enabled) {
    return epoch_skip_enabled && elapsed_ms >= 1;
}

// Decide whether the sub-mirror spin-wait poll loop crossed the >= 1 ms wait
// threshold and should increment poll_ge1ms_waits.  Always unconditional across
// epoch_skip=0/1 and active_comms=0/>0 so there is no telemetry blind spot.
static inline bool wddm_remap_should_count_ge1ms_wait(int64_t elapsed_ms) {
    return elapsed_ms >= 1;
}

// Decide whether poll_force_comm_flushes should increment: strictly true only
// when ggml_cuda_win32_flush_active_comm_force() actually flushed at least one
// active comm domain and returned true.
static inline bool wddm_remap_should_count_force_comm_flush(bool comm_flush_did_work) {
    return comm_flush_did_work;
}

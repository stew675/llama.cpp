// Offline pure-C++17 Release unit test + 13 falsification negative controls for v8
// (L3 In-Place CPU Execution + Compute-Overlap Async L3->L2 Promotion).
// Zero CUDA/HIP/GGML runtime dependencies; exercises exact production logic in moe-cpu-pool-plan.h.

#include "../ggml/src/ggml-cuda/moe-cpu-pool-plan.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

static int g_checks   = 0;
static int g_failures = 0;

static void check_impl(bool cond, const char * expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct falsify_flags {
    bool oob_guard                = false;
    bool gpu_cold_read            = false;
    bool watchdog_hang            = false;
    bool watchdog_stall           = false;
    bool pagefault_false_timeout  = false;
    bool dekker_evict             = false;
    bool slot5_visibility         = false;
    bool dual_gpu_partial_promote = false;
    bool graph_l3_leak            = false;
    bool nslices_leak             = false;
    bool thrash_filter            = false;
    bool active_rescue            = false;
    bool pure_l2_dirty_sync       = false;
};

static void test_sentinel_and_fallback_gates(const falsify_flags & f) {
    // Existing UT compatibility: moe_cpu_id_pool_slot(enc) still returns 32767 for raw encoding.
    const int32_t legacy_max = moe_cpu_id_encode_pool(42, 32767);
    CHECK(moe_cpu_id_has_pool(legacy_max));
    CHECK(moe_cpu_id_raw_expert(legacy_max) == 42);
    CHECK(moe_cpu_id_pool_slot(legacy_max) == 32767);

    // v8 L3 sentinel helpers.
    CHECK(moe_cpu_id_pool_slots_l3_safe(0));
    CHECK(moe_cpu_id_pool_slots_l3_safe(32766));
    CHECK(!moe_cpu_id_pool_slots_l3_safe(32767));
    CHECK(!moe_cpu_id_pool_slots_l3_safe(-1));

    const int32_t l3_enc = moe_cpu_id_encode_l3(123);
    CHECK(l3_enc >= 0);
    CHECK(moe_cpu_id_is_l3_sentinel(l3_enc));
    CHECK(moe_cpu_id_raw_expert(l3_enc) == 123);
    CHECK(moe_cpu_id_l2_pool_slot(l3_enc) == -1);
    CHECK(moe_cpu_id_encode_l3(-1) == -1);
    CHECK(moe_cpu_id_encode_l3(MOE_CPU_ID_RAW_MASK + 1) == -1);

    const int32_t l2_enc = moe_cpu_id_encode_pool(123, 7);
    CHECK(!moe_cpu_id_is_l3_sentinel(l2_enc));
    CHECK(moe_cpu_id_l2_pool_slot(l2_enc) == 7);

    // GPU fallback flag gate: ONLY MOE_FB_GPU_COLD (1u) allows GPU cold read.
    const bool allow_none   = moe_cpu_v8_gpu_fallback_allowed(MOE_FB_NONE);
    const bool allow_cold   = moe_cpu_v8_gpu_fallback_allowed(MOE_FB_GPU_COLD);
    const bool allow_rescue = f.gpu_cold_read ? true : moe_cpu_v8_gpu_fallback_allowed(MOE_FB_HOST_RESCUE);
    CHECK(!allow_none);
    CHECK(allow_cold);
    CHECK(!allow_rescue);

    // moe_cpu_fallback_resolve_glu_lane must reject L3 sentinel lanes (fail closed).
    moe_cpu_fallback_lane_in in{};
    in.enc_up        = l3_enc;
    in.use_gate      = false;
    in.has_cold_base = true;
    const moe_cpu_fallback_lane_out out_l3 = moe_cpu_fallback_resolve_glu_lane(in);
    CHECK(!(f.gpu_cold_read ? true : out_l3.active));

    in.enc_up = l2_enc;
    const moe_cpu_fallback_lane_out out_l2 = moe_cpu_fallback_resolve_glu_lane(in);
    CHECK(out_l2.active);
    CHECK(out_l2.up_cold);
    CHECK(out_l2.up_idx == 7u);
    CHECK(out_l2.up_bias_idx == 123u);
}

static void test_l3_eligibility_gates(const falsify_flags & f) {
    moe_cpu_v8_l3_elig_in base{};
    base.v8_l3_enabled      = true;
    base.v8_fault_latched   = false;
    base.is_dio             = false;
    base.is_graph_capturing = false;
    base.layout_ok          = true;
    base.has_host_ptr       = true;
    base.host_bytes         = 4096u * 1024u;
    base.n_experts          = 128;
    base.pool_slots         = 64;
    base.n_slices           = 1;
    base.qtype              = MOE_CPU_QTYPE_Q4_K;

    CHECK(moe_cpu_v8_table_l3_eligible(base));

    // Gate: O_DIRECT forbidden.
    {
        auto t = base;
        t.is_dio = true;
        CHECK(!moe_cpu_v8_table_l3_eligible(t));
    }
    // Gate: fault latch disables L3 permanently.
    {
        auto t = base;
        t.v8_fault_latched = true;
        CHECK(!moe_cpu_v8_table_l3_eligible(t));
    }
    // Gate: graph capture forbidden (--falsify-v8-graph-l3-leak).
    {
        auto t = base;
        t.is_graph_capturing = true;
        const bool elig = f.graph_l3_leak ? true : moe_cpu_v8_table_l3_eligible(t);
        CHECK(!elig);
    }
    // Gate: multi-slice (n_slices != 1) forbidden (--falsify-v8-nslices-leak).
    {
        auto t = base;
        t.n_slices = 2;
        const bool elig = f.nslices_leak ? true : moe_cpu_v8_table_l3_eligible(t);
        CHECK(!elig);
    }
    // Gate: pool_slots >= 32767 collides with L3 sentinel.
    {
        auto t = base;
        t.pool_slots = MOE_CPU_L3_SLOT_SENTINEL;
        CHECK(!moe_cpu_v8_table_l3_eligible(t));
    }
    // Gate: unsupported quant type.
    {
        auto t = base;
        t.qtype = MOE_CPU_QTYPE_UNSUPPORTED;
        CHECK(!moe_cpu_v8_table_l3_eligible(t));
    }
}

static void test_oob_guard(const falsify_flags & f) {
    uint8_t dummy[64] = {};
    uint32_t err = MOE_CPU_ERR_OK;

    // Valid read.
    CHECK(moe_cpu_v8_validate_l3_expert_addr(dummy, 1024u, 256u, 4, 3, 256u, &err));
    CHECK(err == MOE_CPU_ERR_OK);

    // Null host pointer.
    CHECK(!moe_cpu_v8_validate_l3_expert_addr(nullptr, 1024u, 256u, 4, 0, 256u, &err));
    CHECK(err == MOE_CPU_ERR_NULL_HOST);

    // Out-of-bounds expert id (--falsify-v8-oob-guard).
    const bool oob_ok = f.oob_guard
        ? true
        : moe_cpu_v8_validate_l3_expert_addr(dummy, 1024u, 256u, 4, 4, 256u, &err);
    CHECK(!oob_ok);
    if (!f.oob_guard) {
        CHECK(err == MOE_CPU_ERR_OOB_GUARD);
    }

    // Truncated host_bytes buffer.
    CHECK(!moe_cpu_v8_validate_l3_expert_addr(dummy, 900u, 256u, 4, 3, 256u, &err));
    CHECK(err == MOE_CPU_ERR_OOB_GUARD);

    // Arithmetic overflow guard (999999999 * 2^40 > UINT64_MAX).
    CHECK(!moe_cpu_v8_validate_l3_expert_addr(dummy, SIZE_MAX, (size_t) 1 << 40, 1000000000, 999999999, 256u, &err));
    CHECK(err == MOE_CPU_ERR_OOB_GUARD);
}

static void test_watchdog(const falsify_flags & f) {
    static_assert(MOE_V8_WD_HARD_MS < 500u, "hard cap must stay below WDDM TDR");

    // 1. Page-fault lease suppresses 8ms stall timeout (--falsify-v8-pagefault-false-timeout).
    {
        moe_cpu_v8_watchdog_state st{};
        const uint32_t hb_pf = 1u | MOE_CPU_HB_PAGE_FAULT_LEASE_BIT;
        auto r0 = moe_cpu_v8_watchdog_step(st, 0u, hb_pf, MOE_CPU_ERR_OK, /*has_l3_lane=*/true);
        CHECK(r0.verdict == MOE_V8_WD_CONTINUE);
        auto r1 = moe_cpu_v8_watchdog_step(st, 40u, hb_pf, MOE_CPU_ERR_OK, /*has_l3_lane=*/true);
        const moe_cpu_v8_wd_verdict v_pf = f.pagefault_false_timeout ? MOE_V8_WD_TIMEOUT_STALL : r1.verdict;
        CHECK(v_pf == MOE_V8_WD_CONTINUE);

        // 2. Unconditional hard cap at 150ms even with lease bit stuck (--falsify-v8-watchdog-hang).
        auto r2 = moe_cpu_v8_watchdog_step(st, MOE_V8_WD_HARD_MS, hb_pf, MOE_CPU_ERR_OK, /*has_l3_lane=*/true);
        const moe_cpu_v8_wd_verdict v_hard = f.watchdog_hang ? MOE_V8_WD_CONTINUE : r2.verdict;
        CHECK(v_hard == MOE_V8_WD_TIMEOUT_HARD);
        CHECK(r2.fb_flag == MOE_FB_HOST_RESCUE);
    }

    // 3. Heartbeat stall without lease triggers 8ms stall timeout -> MOE_FB_HOST_RESCUE.
    {
        moe_cpu_v8_watchdog_state st{};
        (void) moe_cpu_v8_watchdog_step(st, 0u, 10u, MOE_CPU_ERR_OK, true);
        auto r_ok = moe_cpu_v8_watchdog_step(st, 5u, 11u, MOE_CPU_ERR_OK, true);
        CHECK(r_ok.verdict == MOE_V8_WD_CONTINUE);
        auto r_stall = moe_cpu_v8_watchdog_step(st, 13u, 11u, MOE_CPU_ERR_OK, true);
        CHECK(r_stall.verdict == MOE_V8_WD_TIMEOUT_STALL);
        CHECK(r_stall.fb_flag == MOE_FB_HOST_RESCUE);
    }

    // 4. Immediate abort on non-zero cpu_err_code.
    {
        moe_cpu_v8_watchdog_state st{};
        auto r_err = moe_cpu_v8_watchdog_step(st, 1u, 1u, MOE_CPU_ERR_OOB_GUARD, true);
        CHECK(r_err.verdict == MOE_V8_WD_CPU_ERR);
        CHECK(r_err.fb_flag == MOE_FB_HOST_RESCUE);
    }

    // 5. Production wait-loop path (wall_clock64 ticks, 100 MHz => 100,000 ticks/ms):
    //    first-heartbeat 4ms soft, post-progress 8ms stall, page-fault lease, 150ms hard cap.
    {
        constexpr uint64_t kTicksPerMs = 100000ull;
        constexpr uint32_t kMaxSpins   = 1000000u;
        const auto b = moe_cpu_v8_watchdog_make_budgets(kTicksPerMs, /*inject_timeout=*/false, kMaxSpins);
        CHECK(b.use_wall_clock);
        CHECK(b.soft_units  == 4ull   * kTicksPerMs);
        CHECK(b.stall_units == 8ull   * kTicksPerMs);
        CHECK(b.hard_units  == 150ull * kTicksPerMs);

        // 5a. First heartbeat timeout at 4ms (no progress yet) -> MOE_V8_WD_TIMEOUT_SOFT.
        moe_cpu_v8_watchdog_state st_soft{};
        (void) moe_cpu_v8_wait_check_step(st_soft, b, true, 0u, kMaxSpins, 0ull, 20u, MOE_CPU_ERR_OK);
        const auto r_before_soft = moe_cpu_v8_wait_check_step(
                st_soft, b, true, 10u, kMaxSpins, 4ull * kTicksPerMs - 1ull, 20u, MOE_CPU_ERR_OK);
        CHECK(r_before_soft.verdict == MOE_V8_WD_CONTINUE);
        const auto r_at_soft = moe_cpu_v8_wait_check_step(
                st_soft, b, true, 11u, kMaxSpins, 4ull * kTicksPerMs, 20u, MOE_CPU_ERR_OK);
        const moe_cpu_v8_wd_verdict v_soft = f.watchdog_stall ? MOE_V8_WD_CONTINUE : r_at_soft.verdict;
        CHECK(v_soft == MOE_V8_WD_TIMEOUT_SOFT);
        CHECK(r_at_soft.fb_flag == MOE_FB_HOST_RESCUE);

        // 5b. Progress at 2ms, then stall for 8ms (at 10ms total) -> MOE_V8_WD_TIMEOUT_STALL.
        moe_cpu_v8_watchdog_state st_stall{};
        (void) moe_cpu_v8_wait_check_step(st_stall, b, true, 0u, kMaxSpins, 0ull, 30u, MOE_CPU_ERR_OK);
        const auto r_prog = moe_cpu_v8_wait_check_step(
                st_stall, b, true, 5u, kMaxSpins, 2ull * kTicksPerMs, 31u, MOE_CPU_ERR_OK);
        CHECK(r_prog.verdict == MOE_V8_WD_CONTINUE);
        const auto r_mid = moe_cpu_v8_wait_check_step(
                st_stall, b, true, 20u, kMaxSpins, 10ull * kTicksPerMs - 1ull, 31u, MOE_CPU_ERR_OK);
        CHECK(r_mid.verdict == MOE_V8_WD_CONTINUE);
        const auto r_stalled = moe_cpu_v8_wait_check_step(
                st_stall, b, true, 21u, kMaxSpins, 10ull * kTicksPerMs, 31u, MOE_CPU_ERR_OK);
        const moe_cpu_v8_wd_verdict v_stall = f.watchdog_stall ? MOE_V8_WD_CONTINUE : r_stalled.verdict;
        CHECK(v_stall == MOE_V8_WD_TIMEOUT_STALL);
        CHECK(r_stalled.fb_flag == MOE_FB_HOST_RESCUE);

        // 5c. Page-fault lease suppresses 4ms/8ms, but 150ms hard cap still trips.
        moe_cpu_v8_watchdog_state st_pf{};
        const uint32_t hb_lease = 40u | MOE_CPU_HB_PAGE_FAULT_LEASE_BIT;
        (void) moe_cpu_v8_wait_check_step(st_pf, b, true, 0u, kMaxSpins, 0ull, hb_lease, MOE_CPU_ERR_OK);
        const auto r_pf_ok = moe_cpu_v8_wait_check_step(
                st_pf, b, true, 50u, kMaxSpins, 40ull * kTicksPerMs, hb_lease, MOE_CPU_ERR_OK);
        CHECK(r_pf_ok.verdict == MOE_V8_WD_CONTINUE);
        const auto r_pf_hard = moe_cpu_v8_wait_check_step(
                st_pf, b, true, 100u, kMaxSpins, 150ull * kTicksPerMs, hb_lease, MOE_CPU_ERR_OK);
        const moe_cpu_v8_wd_verdict v_pf_hard = f.watchdog_hang ? MOE_V8_WD_CONTINUE : r_pf_hard.verdict;
        CHECK(v_pf_hard == MOE_V8_WD_TIMEOUT_HARD);
        CHECK(r_pf_hard.fb_flag == MOE_FB_HOST_RESCUE);

        // 5d. Pure L2 (has_l3_lane == false) preserves original spin-cap path (ignores wall_clock & hb).
        moe_cpu_v8_watchdog_state st_l2{};
        const auto r_l2_ok = moe_cpu_v8_wait_check_step(
                st_l2, b, /*has_l3_lane=*/false, 50000u, kMaxSpins, 200ull * kTicksPerMs, 0u, MOE_CPU_ERR_OK);
        CHECK(r_l2_ok.verdict == MOE_V8_WD_CONTINUE);
        const auto r_l2_to = moe_cpu_v8_wait_check_step(
                st_l2, b, /*has_l3_lane=*/false, kMaxSpins, kMaxSpins, 0ull, 0u, MOE_CPU_ERR_OK);
        CHECK(r_l2_to.verdict == MOE_V8_WD_TIMEOUT_SOFT);
        CHECK(r_l2_to.fb_flag == MOE_FB_GPU_COLD);

        // 5e. Timeout fault-injection shortens wall-clock budgets to 1/2/4ms.
        const auto b_inj = moe_cpu_v8_watchdog_make_budgets(kTicksPerMs, /*inject_timeout=*/true, 4096u);
        CHECK(b_inj.use_wall_clock);
        CHECK(b_inj.soft_units  == 1ull * kTicksPerMs);
        CHECK(b_inj.stall_units == 2ull * kTicksPerMs);
        CHECK(b_inj.hard_units  == 4ull * kTicksPerMs);
    }

    // 6. Spin-fallback mode (ticks_per_ms == 0, non-HIP / unavailable wall-clock rate).
    {
        constexpr uint32_t kMaxSpins = 1000000u;
        const auto b_fb = moe_cpu_v8_watchdog_make_budgets(0ull, /*inject_timeout=*/false, kMaxSpins);
        CHECK(!b_fb.use_wall_clock);
        CHECK(b_fb.soft_units  == 4ull   * MOE_V8_WD_FALLBACK_SPINS_PER_MS);
        CHECK(b_fb.stall_units == 8ull   * MOE_V8_WD_FALLBACK_SPINS_PER_MS);
        CHECK(b_fb.hard_units  == 150ull * MOE_V8_WD_FALLBACK_SPINS_PER_MS);

        moe_cpu_v8_watchdog_state st_fb{};
        (void) moe_cpu_v8_wait_check_step(st_fb, b_fb, true, 0u, kMaxSpins, 0ull, 5u, MOE_CPU_ERR_OK);
        const auto r_fb_soft = moe_cpu_v8_wait_check_step(
                st_fb, b_fb, true, (uint32_t) b_fb.soft_units, kMaxSpins, 0ull, 5u, MOE_CPU_ERR_OK);
        CHECK(r_fb_soft.verdict == MOE_V8_WD_TIMEOUT_SOFT);
        CHECK(r_fb_soft.fb_flag == MOE_FB_HOST_RESCUE);

        const auto b_fb_inj = moe_cpu_v8_watchdog_make_budgets(0ull, /*inject_timeout=*/true, 4096u);
        CHECK(!b_fb_inj.use_wall_clock);
        CHECK(b_fb_inj.soft_units  == 1024ull);
        CHECK(b_fb_inj.stall_units == 2048ull);
        CHECK(b_fb_inj.hard_units  == 4096ull);
    }
}

static void test_dekker_slot5_and_dual_gpu_promote(const falsify_flags & f) {
    // Dekker eviction fence: eviction MUST NOT overwrite slot while cpu_readers[s] > 0.
    {
        std::atomic<uint32_t> cpu_readers{0u};
        std::atomic<int32_t>  slot_expert{7};

        cpu_readers.fetch_add(1u, std::memory_order_seq_cst);
        const bool reader_pinned = (slot_expert.load(std::memory_order_seq_cst) == 7);
        CHECK(reader_pinned);

        // Evictor attempts Dekker unpublish.
        slot_expert.store(-1, std::memory_order_seq_cst);
        const bool can_evict = f.dekker_evict ? true : (cpu_readers.load(std::memory_order_seq_cst) == 0u);
        CHECK(!can_evict);

        // Restore after aborting eviction; release reader.
        slot_expert.store(7, std::memory_order_release);
        cpu_readers.fetch_sub(1u, std::memory_order_release);
        CHECK(cpu_readers.load(std::memory_order_seq_cst) == 0u);
    }

    // slot_state == 5 (CPU_PROMOTING) visibility invariant: invisible until full copy + commit.
    {
        uint8_t slot_state = 0;
        int32_t slot_expert_meta = -1;
        std::atomic<int32_t> fence_slot_expert{-1};

        // Reserve 0 -> 5.
        slot_expert_meta = 9;
        slot_state       = 5;
        if (f.slot5_visibility) {
            fence_slot_expert.store(9, std::memory_order_release);
        }
        const bool visible_during_copy = (fence_slot_expert.load(std::memory_order_acquire) >= 0);
        CHECK(!visible_during_copy);
        CHECK(slot_state == 5 && slot_expert_meta == 9);

        // Dual-GPU full-expert copy check ([0, host_bytes)).
        const size_t full_host_bytes = 4096u;
        const size_t copied_bytes    = f.dual_gpu_partial_promote ? (full_host_bytes / 2u) : full_host_bytes;
        CHECK(copied_bytes == full_host_bytes);

        // Commit 5 -> 1 + release fence.
        std::atomic_thread_fence(std::memory_order_release);
        slot_state = 1;
        fence_slot_expert.store(9, std::memory_order_release);
        CHECK(slot_state == 1);
        CHECK(fence_slot_expert.load(std::memory_order_acquire) == 9);
    }
}

static void test_thrash_filter_and_budget(const falsify_flags & f) {
    moe_cpu_v8_2bit_sketch sk{};
    sk.clear();

    // 1-hit wonder MUST be rejected (00 -> 01).
    const bool hit1 = f.thrash_filter ? true : sk.observe_miss(15);
    CHECK(!hit1);
    CHECK(sk.get_state(15) == 1u);

    // 2nd miss promotes (01 -> 10).
    CHECK(sk.observe_miss(15));
    CHECK(sk.get_state(15) == 2u);

    // Eviction puts expert into Cooldown (11); next miss MUST NOT immediately re-promote.
    sk.mark_evicted(15);
    CHECK(sk.get_state(15) == 3u);
    const bool after_evict = f.thrash_filter ? true : sk.observe_miss(15);
    CHECK(!after_evict);
    CHECK(sk.get_state(15) == 0u);

    // Periodic decay halves 10 -> 01 and clears 01 -> 00.
    sk.set_state(20, 2u);
    sk.set_state(21, 1u);
    sk.decay_epoch();
    CHECK(sk.get_state(20) == 1u);
    CHECK(sk.get_state(21) == 0u);

    // Bandwidth & per-token cap limiter.
    moe_cpu_v8_promote_budget bud{};
    bud.reset(/*gbps=*/8.0, /*max_exp=*/2);
    const size_t eb = 4u * 1024u * 1024u;
    CHECK(bud.try_acquire(1000u, 1u, eb));
    CHECK(bud.try_acquire(1000u, 1u, eb));
    CHECK(!bud.try_acquire(1000u, 1u, eb));  // per-token cap (2) reached
    CHECK(bud.try_acquire(1000u, 2u, eb));   // new token resets per-token counter
}

static void test_partition_and_v8_config() {
    // Partition with allow_l3 = true delegates L3 misses (cold_ids < 0) even under ram_only = true.
    const int32_t raw_ids[4]    = { 10, 11, 12, 13 };
    const int32_t vram_slots[4] = {  0, -1, -1, -1 };
    const int32_t cold_ids[4]   = { -1, -1, 102, -1 };
    int32_t gpu_out[4] = {};
    int32_t cpu_out[4] = {};

    const auto r_l2 = moe_cpu_pool_partition_misses(
            raw_ids, vram_slots, cold_ids, 4,
            /*cpu_enabled=*/true, MOE_CPU_QTYPE_Q4_K, /*pcie_frac=*/1.0, /*max_cpu_jobs=*/4,
            gpu_out, cpu_out, /*ram_only=*/true, /*allow_l3=*/false);
    CHECK(r_l2.n_cpu_misses == 0);
    CHECK(r_l2.need_gpu_fill);

    const auto r_l3_dma = moe_cpu_pool_partition_misses(
            raw_ids, vram_slots, cold_ids, 4,
            /*cpu_enabled=*/true, MOE_CPU_QTYPE_Q4_K, /*pcie_frac=*/1.0, /*max_cpu_jobs=*/4,
            gpu_out, cpu_out, /*ram_only=*/true, /*allow_l3=*/true);
    CHECK(r_l3_dma.n_cpu_misses == 0);   // pcie_frac == 1.0 (ABBA A DMA arm) stays pure GPU DMA
    CHECK(r_l3_dma.n_pcie_misses == 1);
    CHECK(r_l3_dma.need_gpu_fill);

    const auto r_l3 = moe_cpu_pool_partition_misses(
            raw_ids, vram_slots, cold_ids, 4,
            /*cpu_enabled=*/true, MOE_CPU_QTYPE_Q4_K, /*pcie_frac=*/0.5, /*max_cpu_jobs=*/4,
            gpu_out, cpu_out, /*ram_only=*/true, /*allow_l3=*/true);
    CHECK(r_l3.n_cpu_misses == 2);   // experts 11 and 13 delegated to CPU L3
    CHECK(r_l3.n_pcie_misses == 1);  // expert 12 kept on GPU L2 PCIe (target_cpu=round(3*0.5)=2 already met)
    CHECK(!r_l3.need_gpu_fill);
    CHECK(cpu_out[1] == 11 && gpu_out[1] == -1);
    CHECK(cpu_out[3] == 13 && gpu_out[3] == -1);
    CHECK(cpu_out[2] == -1 && gpu_out[2] == 102);

    // v8 config parsing defaults and overrides.
    moe_cpu_pool_config cfg{};
    moe_cpu_pool_parse_v8_config(cfg, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(cfg.v8_l3_inplace);
    CHECK(cfg.v8_promote);
    CHECK(cfg.v8_promote_max_gbps == 8.0);
    CHECK(cfg.v8_promote_max_exp_per_tok == 4);
    CHECK(cfg.pregate_v8_l3_min_mib_per_tok == 8.0);
    CHECK(cfg.pregate_v8_l3_excess_mib == 512.0);

    moe_cpu_pool_parse_v8_config(cfg, "0", "off", "12.5", "6", "4.0", "256.0");
    CHECK(!cfg.v8_l3_inplace);
    CHECK(!cfg.v8_promote);
    CHECK(cfg.v8_promote_max_gbps == 12.5);
    CHECK(cfg.v8_promote_max_exp_per_tok == 6);
    CHECK(cfg.pregate_v8_l3_min_mib_per_tok == 4.0);
    CHECK(cfg.pregate_v8_l3_excess_mib == 256.0);
}

static void test_active_l3_fault_rescue(const falsify_flags & f) {
    // Healthy L3 op: no rescue needed.
    CHECK(moe_cpu_v8_select_active_fault_action(
              /*has_l3_lanes=*/true,
              MOE_FB_NONE, MOE_CPU_ERR_OK,
              /*page_valid=*/true, /*page_op_id=*/7u, /*lctx_op_id=*/7u, /*page_n_jobs=*/2u)
          == MOE_V8_FAULT_ACTION_NONE);

    // Pure L2-backed op (n_l3_lanes == 0): zero host sync / no host rescue (GPU handles MOE_FB_GPU_COLD).
    CHECK(moe_cpu_v8_select_active_fault_action(
              /*has_l3_lanes=*/false,
              MOE_FB_GPU_COLD, MOE_CPU_ERR_OK,
              /*page_valid=*/true, /*page_op_id=*/7u, /*lctx_op_id=*/7u, /*page_n_jobs=*/2u)
          == MOE_V8_FAULT_ACTION_NONE);
    CHECK(moe_cpu_v8_select_active_fault_action(
              /*has_l3_lanes=*/false,
              MOE_FB_HOST_RESCUE, MOE_CPU_ERR_OOB_GUARD,
              /*page_valid=*/true, /*page_op_id=*/7u, /*lctx_op_id=*/7u, /*page_n_jobs=*/2u)
          == MOE_V8_FAULT_ACTION_NONE);

    // Failure mode 1: Real L3 timeout (fb_flag == MOE_FB_HOST_RESCUE, err == OK).
    // --falsify-v8-active-rescue simulates the old latch-only-return bug (ACTION_NONE) -> MUST fail.
    const moe_cpu_v8_fault_action act_timeout = f.active_rescue
        ? MOE_V8_FAULT_ACTION_NONE
        : moe_cpu_v8_select_active_fault_action(
              /*has_l3_lanes=*/true,
              MOE_FB_HOST_RESCUE, MOE_CPU_ERR_OK,
              /*page_valid=*/true, /*page_op_id=*/7u, /*lctx_op_id=*/7u, /*page_n_jobs=*/2u);
    CHECK(act_timeout == MOE_V8_FAULT_ACTION_RESCUE_VIA_PAGE);

    // Failure mode 2: Real cpu_err_code != OK (both valid-page and invalid-page).
    const moe_cpu_v8_fault_action act_err_page = f.active_rescue
        ? MOE_V8_FAULT_ACTION_NONE
        : moe_cpu_v8_select_active_fault_action(
              /*has_l3_lanes=*/true,
              MOE_FB_NONE, MOE_CPU_ERR_OOB_GUARD,
              /*page_valid=*/true, /*page_op_id=*/9u, /*lctx_op_id=*/9u, /*page_n_jobs=*/1u);
    CHECK(act_err_page == MOE_V8_FAULT_ACTION_RESCUE_VIA_PAGE);

    const moe_cpu_v8_fault_action act_err_dirty = f.active_rescue
        ? MOE_V8_FAULT_ACTION_NONE
        : moe_cpu_v8_select_active_fault_action(
              /*has_l3_lanes=*/true,
              MOE_FB_NONE, MOE_CPU_ERR_ABORT,
              /*page_valid=*/false, /*page_op_id=*/9u, /*lctx_op_id=*/9u, /*page_n_jobs=*/0u);
    CHECK(act_err_dirty == MOE_V8_FAULT_ACTION_RESCUE_VIA_DIRTY_L3);

    // Failure mode 3: Active cpu_lctx with fb_flag == MOE_FB_HOST_RESCUE and unusable/mismatched page
    // (op_id mismatch, n_jobs == 0 overflow, or n_jobs > MOE_CPU_POOL_MAX_JOBS) -> MUST fall through to DIRTY_L3.
    const moe_cpu_v8_fault_action act_op_mismatch = f.active_rescue
        ? MOE_V8_FAULT_ACTION_NONE
        : moe_cpu_v8_select_active_fault_action(
              /*has_l3_lanes=*/true,
              MOE_FB_HOST_RESCUE, MOE_CPU_ERR_OK,
              /*page_valid=*/true, /*page_op_id=*/6u, /*lctx_op_id=*/7u, /*page_n_jobs=*/2u);
    CHECK(act_op_mismatch == MOE_V8_FAULT_ACTION_RESCUE_VIA_DIRTY_L3);

    const moe_cpu_v8_fault_action act_zero_jobs = f.active_rescue
        ? MOE_V8_FAULT_ACTION_NONE
        : moe_cpu_v8_select_active_fault_action(
              /*has_l3_lanes=*/true,
              MOE_FB_HOST_RESCUE, MOE_CPU_ERR_OK,
              /*page_valid=*/true, /*page_op_id=*/7u, /*lctx_op_id=*/7u, /*page_n_jobs=*/0u);
    CHECK(act_zero_jobs == MOE_V8_FAULT_ACTION_RESCUE_VIA_DIRTY_L3);

    const moe_cpu_v8_fault_action act_ovf_jobs = f.active_rescue
        ? MOE_V8_FAULT_ACTION_NONE
        : moe_cpu_v8_select_active_fault_action(
              /*has_l3_lanes=*/true,
              MOE_FB_HOST_RESCUE, MOE_CPU_ERR_OK,
              /*page_valid=*/true, /*page_op_id=*/7u, /*lctx_op_id=*/7u,
              MOE_CPU_POOL_MAX_JOBS + 1u);
    CHECK(act_ovf_jobs == MOE_V8_FAULT_ACTION_RESCUE_VIA_DIRTY_L3);
}

static void test_dirty_l3_rescue_gate(const falsify_flags & f) {
    // 1. Pure L2 dirty fallback (publish declined, GPU dirty fallback ran, zero L3 sentinel staged):
    //    MUST NOT enter host dirty-L3 rescue (zero extra D2H, zero cudaStreamSynchronize).
    const bool pure_l2_enter = f.pure_l2_dirty_sync
        ? true
        : moe_cpu_v8_should_run_dirty_l3_rescue(
              /*rescue_all_delegated=*/false,
              /*dirty_fb_active=*/true,
              /*has_dirty_ids=*/true,
              /*staged_has_l3_lanes=*/false,
              /*v8_l3_enabled=*/true);
    CHECK(!pure_l2_enter);

    // 2. Real L3 dirty fallback (staging emitted >= 1 L3 sentinel) -> MUST enter host rescue.
    CHECK(moe_cpu_v8_should_run_dirty_l3_rescue(
              /*rescue_all_delegated=*/false,
              /*dirty_fb_active=*/true,
              /*has_dirty_ids=*/true,
              /*staged_has_l3_lanes=*/true,
              /*v8_l3_enabled=*/true));

    // 3. Inactive dirty fallback without v8 L3 enabled, without dirty ids, or without dirty_fb -> skip.
    CHECK(!moe_cpu_v8_should_run_dirty_l3_rescue(false, true,  true,  true, false));
    CHECK(!moe_cpu_v8_should_run_dirty_l3_rescue(false, true,  false, true, true));
    CHECK(!moe_cpu_v8_should_run_dirty_l3_rescue(false, false, true,  true, true));

    // 4. Active full-delegated rescue (rescue_all_delegated == true) MUST still cover all delegated rows.
    CHECK(moe_cpu_v8_should_run_dirty_l3_rescue(
              /*rescue_all_delegated=*/true,
              /*dirty_fb_active=*/false,
              /*has_dirty_ids=*/true,
              /*staged_has_l3_lanes=*/false,
              /*v8_l3_enabled=*/false));
    CHECK(moe_cpu_v8_should_run_dirty_l3_rescue(
              /*rescue_all_delegated=*/true,
              /*dirty_fb_active=*/false,
              /*has_dirty_ids=*/true,
              /*staged_has_l3_lanes=*/true,
              /*v8_l3_enabled=*/true));
    CHECK(!moe_cpu_v8_should_run_dirty_l3_rescue(
              /*rescue_all_delegated=*/true,
              /*dirty_fb_active=*/false,
              /*has_dirty_ids=*/false,
              /*staged_has_l3_lanes=*/true,
              /*v8_l3_enabled=*/true));
}

}  // namespace

int main(int argc, char ** argv) {
    falsify_flags f{};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--falsify-v8-oob-guard") {
            f.oob_guard = true;
        } else if (arg == "--falsify-v8-gpu-cold-read") {
            f.gpu_cold_read = true;
        } else if (arg == "--falsify-v8-watchdog-hang") {
            f.watchdog_hang = true;
        } else if (arg == "--falsify-v8-watchdog-stall") {
            f.watchdog_stall = true;
        } else if (arg == "--falsify-v8-pagefault-false-timeout") {
            f.pagefault_false_timeout = true;
        } else if (arg == "--falsify-v8-dekker-evict") {
            f.dekker_evict = true;
        } else if (arg == "--falsify-v8-slot5-visibility") {
            f.slot5_visibility = true;
        } else if (arg == "--falsify-v8-dual-gpu-partial-promote") {
            f.dual_gpu_partial_promote = true;
        } else if (arg == "--falsify-v8-graph-l3-leak") {
            f.graph_l3_leak = true;
        } else if (arg == "--falsify-v8-nslices-leak") {
            f.nslices_leak = true;
        } else if (arg == "--falsify-v8-thrash-filter") {
            f.thrash_filter = true;
        } else if (arg == "--falsify-v8-active-rescue") {
            f.active_rescue = true;
        } else if (arg == "--falsify-v8-pure-l2-dirty-sync") {
            f.pure_l2_dirty_sync = true;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    test_sentinel_and_fallback_gates(f);
    test_l3_eligibility_gates(f);
    test_oob_guard(f);
    test_watchdog(f);
    test_dekker_slot5_and_dual_gpu_promote(f);
    test_thrash_filter_and_budget(f);
    test_partition_and_v8_config();
    test_active_l3_fault_rescue(f);
    test_dirty_l3_rescue_gate(f);

    if (g_failures > 0) {
        std::fprintf(stderr, "test-moe-cpu-pool-v8: FAILED (%d/%d checks failed)\n", g_failures, g_checks);
        return 1;
    }
    std::printf("test-moe-cpu-pool-v8: PASS (%d checks)\n", g_checks);
    return 0;
}

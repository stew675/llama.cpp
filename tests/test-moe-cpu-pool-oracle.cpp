// Counterexample & regression test suite for #657 17kperf fixes:
//   T1: fast_skip multi-pass dt_us must NOT corrupt STEADY_DMA_ONLY reprobe baseline (cur_win)
//   T2: high_hit_standdown preserves last_avg_gpu_us() so fast_skip works on high-hit workloads
//   T3: timed refine_steady_pcie_frac() enforces dwell + deadband (eliminating 0.3s chatter)
//       while preserving now_ns==0 legacy UT semantics and genuine regime updates
//   T4: dual-GPU >120s cooldown expiry under fast_skip cleanly emits reprobe_suppressed on high hit
//       and synchronously enters REPROBE_CPU with clean unskipped baseline on low hit
//   T5: adaptive moe_cpu_pool_settled_skip_mask() selects 63u for <=2.5 ms/pass and 15u otherwise
//
// Build with -DTEST_17KPERF_PRE_FIX against unmodified prod_17hj to reproduce pre-fix bugs (RC=1).
// Build without it against work_tree_17kperf (default/avx2/scalar -Wall -Wextra -Werror) -> RC=0.
// Pass --falsify-17kperf for intentional negative control -> RC=1.

#include "moe-cpu-pool-plan.h"
#define MOE_CPU_POOL_TEST_THREAD_FAIL_HOOK 1
#include "moe-cpu-pool-kernels.h"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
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

static constexpr int64_t kMs = 1000000LL;
static constexpr int64_t kSec = 1000000000LL;

// Helper: advance single-GPU oracle through WARMUP -> CLEAN_DMA_BASE -> PROBE_CPU (slow CPU) -> STEADY_DMA_ONLY
static int64_t drive_to_steady_dma(moe_cpu_pool_wallstep_oracle & o, int64_t t_ns,
                                   int64_t gpu_step_ns, int64_t cpu_step_ns, double hit_rate) {
    // WARMUP (500ms) + CLEAN_DMA_BASE (500ms)
    for (int i = 0; i < 800 && o.state() != MOE_CPU_ORACLE_PROBE_CPU; ++i) {
        t_ns += gpu_step_ns;
        (void) o.observe_pass(t_ns, 1, hit_rate);
    }
    // PROBE_CPU (discard 150ms + 500ms) with slower CPU -> STEADY_DMA_ONLY
    for (int i = 0; i < 800 && o.state() == MOE_CPU_ORACLE_PROBE_CPU; ++i) {
        t_ns += cpu_step_ns;
        (void) o.observe_pass(t_ns, 1, hit_rate);
    }
    return t_ns;
}

// T1: Counterexample for fast_skip baseline corruption.
// Under prod_17hj, note_skipped_steady_passes(15) increments steady_passes_ ONLY, while
// push_steady_sample(16 * 2ms = 32ms) adds 32ms as 1 pass into cur_win_wall_us_ / cur_win_passes_!
// If cooldown expires right after skipped batches (or on a skipped jump), capture_steady_baseline()
// captures baseline_avg_us ~= 32,000 us (16x real GPU time!), causing a 10%-slower CPU (2,200 us)
// to FALSELY activate STEADY_ACTIVE!
static void test_t1_fast_skip_reprobe_baseline() {
    moe_cpu_pool_wallstep_oracle o;
    moe_cpu_pool_oracle_params p{};
    p.warmup_min_wall_us       = 100000.0;
    p.block_min_wall_us        = 50000.0;
    p.discard_min_wall_us      = 20000.0;
    p.reprobe_min_wall_us      = 2000000.0;  // 2s base -> 8s after clear loss
    p.baseline_min_wall_us     = 200000.0;   // 200ms baseline window
    p.reprobe_measure_wall_us  = 100000.0;
    p.reprobe_min_passes       = 32;
    o.configure(true, 0.20, 4, 60.0, 16.0, p, 1);

    int64_t t = 1 * kSec;
    // GPU = 2 ms/pass, CPU = 2.4 ms/pass (+20% slower -> clear loss -> STEADY_DMA_ONLY, cooldown = 8s)
    t = drive_to_steady_dma(o, t, 2 * kMs, 2400000LL, 0.40);
    CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY, "T1 entered STEADY_DMA_ONLY");

    // Simulate fast_skip skipping 15 out of 16 passes for 8.5 s (straight across cooldown boundary
    // without waiting 2s unskipped, e.g. if fast_skip stayed active across a tick or regime shift).
    for (int i = 0; i < 270 && o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY; ++i) {
        o.note_skipped_steady_passes(15);
        t += 16 * 2 * kMs;  // 32 ms spanning 16 passes!
        (void) o.observe_pass(t, 1, 0.40);
    }

    // If fixed, oracle should NOT have entered REPROBE_CPU yet with a corrupted 32 ms baseline;
    // once unskipped passes run (~250ms), it collects an exact 2 ms/pass baseline and enters REPROBE_CPU.
    for (int i = 0; i < 200 && o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY; ++i) {
        t += 2 * kMs;
        (void) o.observe_pass(t, 1, 0.40);
    }
    CHECK(o.state() == MOE_CPU_ORACLE_REPROBE_CPU, "T1 entered REPROBE_CPU after clean unskipped baseline");

    // Now run REPROBE_CPU with a STILL-SLOWER CPU (2.2 ms/pass vs real GPU 2.0 ms/pass).
    // If baseline was corrupted to 32 ms/pass (prod_17hj bug!), 2.2 ms looks 14x faster -> FALSE STEADY_ACTIVE!
    moe_cpu_pool_oracle_decision last{};
    for (int i = 0; i < 200 && o.state() == MOE_CPU_ORACLE_REPROBE_CPU; ++i) {
        t += 2200000LL;
        last = o.observe_pass(t, 1, 0.40);
    }
    CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY,
          "T1 slower CPU (2.2ms vs 2.0ms GPU) must stay STEADY_DMA_ONLY (not false STEADY_ACTIVE from 16x corrupted baseline)");
    CHECK(last.decided && last.avg_gpu_us > 1500.0 && last.avg_gpu_us < 2600.0,
          "T1 reprobe baseline avg_gpu_us must reflect real ~2000 us/pass, not 32000 us/pass");
}

// T2: high_hit_standdown preserves last_avg_gpu_us() so fast_skip is eligible on high-hit paths.
static void test_t2_high_hit_standdown_preserves_gpu_us() {
    moe_cpu_pool_wallstep_oracle o;
    moe_cpu_pool_oracle_params p{};
    o.configure(true, 0.20, 4, 60.0, 16.0, p, 1);

    int64_t t = 1 * kSec;
    // Run 30 warmup passes at 2 ms/pass with hit rate below 95%
    for (int i = 0; i < 30; ++i) {
        t += 2 * kMs;
        (void) o.observe_pass(t, 1, 0.60);
    }
    // Now hit rate reaches 96% -> immediate high_hit_standdown
    t += 2 * kMs;
    const auto d = o.observe_pass(t, 1, 0.96);
    CHECK(d.high_hit_standdown, "T2 triggered high_hit_standdown");
    CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY, "T2 entered STEADY_DMA_ONLY");
    CHECK(o.last_avg_gpu_us() > 1500.0 && o.last_avg_gpu_us() < 2500.0,
          "T2 last_avg_gpu_us() must be populated (~2000 us) after high_hit_standdown so fast_skip activates");
}

// T3: Timed refine_steady_pcie_frac() dwell & deadband stop 0.3s chatter.
static void test_t3_steady_refine_anti_chatter() {
    moe_cpu_pool_wallstep_oracle o;
    moe_cpu_pool_oracle_params p{};
    p.warmup_min_wall_us      = 50000.0;
    p.block_min_wall_us       = 50000.0;
    p.discard_min_wall_us     = 20000.0;
    p.confirm_measure_wall_us = 50000.0;
    o.configure(true, 0.15, 4, 60.0, 16.0, p, 1);

    int64_t t = 1 * kSec;
    // Drive to STEADY_ACTIVE: GPU 2.5ms, CPU 1.5ms (+66%)
    for (int i = 0; i < 200 && o.state() != MOE_CPU_ORACLE_PROBE_CPU; ++i) {
        t += 2500000LL;
        (void) o.observe_pass(t, 1, 0.40);
    }
    for (int i = 0; i < 200 && o.state() == MOE_CPU_ORACLE_PROBE_CPU; ++i) {
        t += 1500000LL;
        (void) o.observe_pass(t, 1, 0.40);
    }
    for (int i = 0; i < 200 && o.state() == MOE_CPU_ORACLE_CONFIRM_DMA; ++i) {
        t += 2500000LL;
        (void) o.observe_pass(t, 1, 0.40);
    }
    CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE, "T3 reached STEADY_ACTIVE");
    CHECK(std::fabs(o.cand_pcie_frac() - 0.15) < 1e-6, "T3 initial winning frac is 0.15");

#if defined(TEST_17KPERF_PRE_FIX)
    // Pre-fix: 2-arg refine_steady_pcie_frac has no dwell/deadband, so rapid 0.10 bounces all fire!
    int updates = 0;
    for (int i = 0; i < 10; ++i) {
        const double next_f = (i % 2 == 0) ? 0.25 : 0.15;
        if (o.refine_steady_pcie_frac(next_f, 24.0)) {
            ++updates;
        }
    }
    CHECK(updates <= 1, "T3 pre-fix fails: rapid 0.15<->0.25 chatter fired every step");
#else
    // Small +-0.10 oscillation (0.15 -> 0.25) with now_ns > 0 must be blocked by deadband (0.145)
    t += 300 * kMs;
    CHECK(!o.refine_steady_pcie_frac(0.25, 24.0, t), "T3 deadband blocks +0.10 chatter (0.15 -> 0.25)");
    CHECK(std::fabs(o.cand_pcie_frac() - 0.15) < 1e-6, "T3 frac stays at 0.15 after blocked chatter");

    // Genuine >= 0.15 shift (0.15 -> 0.35) succeeds once
    t += 300 * kMs;
    CHECK(o.refine_steady_pcie_frac(0.35, 24.0, t), "T3 genuine +0.20 shift (0.15 -> 0.35) accepted");
    CHECK(std::fabs(o.cand_pcie_frac() - 0.35) < 1e-6, "T3 frac updated to 0.35");

    // Rapid bounce back 0.3 s later must be blocked by 5.0 s dwell interval
    t += 300 * kMs;
    CHECK(!o.refine_steady_pcie_frac(0.15, 30.0, t), "T3 5s dwell blocks rapid 0.3s bounce back");

    // After 5.5 s dwell, genuine -0.20 shift back to 0.15 succeeds
    t += 5500 * kMs;
    CHECK(o.refine_steady_pcie_frac(0.15, 30.0, t), "T3 genuine shift after 5.5s dwell accepted");
    CHECK(std::fabs(o.cand_pcie_frac() - 0.15) < 1e-6, "T3 frac restored to 0.15");

    // Legacy now_ns == 0 caller remains 100% backward-compatible (no dwell/deadband)
    CHECK(o.refine_steady_pcie_frac(0.25, 24.0), "T3 legacy now_ns==0 call preserved");
#endif
}

// T4: Dual-GPU >120s cooldown expiry under fast_skip (63/64) emits reprobe_suppressed on high hit
// and cleanly enters coordinated REPROBE_CPU on low hit.
static void test_t4_dual_gpu_120s_cooldown_and_mask() {
#if defined(TEST_17KPERF_PRE_FIX)
    CHECK(false, "T4 pre-fix lacks adaptive skip mask and reprobe_suppressed telemetry");
#else
    CHECK(moe_cpu_pool_settled_skip_mask(1600.0) == 63u, "T5 fast pass (1.6ms) uses 63u mask");
    CHECK(moe_cpu_pool_settled_skip_mask(2500.0) == 63u, "T5 boundary (2.5ms) uses 63u mask");
    CHECK(moe_cpu_pool_settled_skip_mask(3000.0) == 15u, "T5 slower pass (3.0ms) keeps 15u mask");
    CHECK(moe_cpu_pool_settled_skip_mask(0.0) == 15u,    "T5 unknown pass (0) keeps 15u mask");

    moe_cpu_pool_cohort_coordinator<16> coord;
    coord.reset();
    int64_t t = 1 * kSec;
    coord.register_dev(0, t);
    coord.register_dev(1, t);
    moe_cpu_pool_wallstep_oracle o0, o1;
    moe_cpu_pool_oracle_params p{};
    p.warmup_min_wall_us      = 50000.0;
    p.block_min_wall_us       = 50000.0;
    p.discard_min_wall_us     = 20000.0;
    p.multi_dev_probe_min_wall_us = 60000.0;
    p.reprobe_min_wall_us     = 30000000.0;  // 30s -> 120s after clear loss
    p.baseline_min_wall_us    = 200000.0;
    p.reprobe_min_passes      = 64;
    o0.configure(true, 0.20, 4, 60.0, 16.0, p, 2);
    o1.configure(true, 0.20, 4, 60.0, 16.0, p, 2);
    auto step_both = [&](int64_t dt_ns, double hit_rate,
                         moe_cpu_pool_oracle_decision & d0, moe_cpu_pool_oracle_decision & d1) {
        t += dt_ns;
        d0 = o0.observe_pass_coordinated(t, 1, hit_rate, 0, &coord);
        if ((d0.cohort_release_mask | d0.cohort_verdict_mask) & 2u) {
            (void) o1.commit_cohort_transition(t, 1, &coord, hit_rate);
        }
        d1 = o1.observe_pass_coordinated(t + 10000LL, 1, hit_rate, 1, &coord);
        if ((d1.cohort_release_mask | d1.cohort_verdict_mask) & 1u) {
            (void) o0.commit_cohort_transition(t + 10000LL, 0, &coord, hit_rate);
        }
    };

    moe_cpu_pool_oracle_decision d0{}, d1{};
    // Drive both GPUs through initial probe (GPU 1.6ms, CPU 1.85ms = -13.5% clear loss -> 120s cooldown)
    for (int i = 0; i < 400 && o0.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY; ++i) {
        const int64_t dt = (o0.state() == MOE_CPU_ORACLE_PROBE_CPU) ? 1850000LL : 1600000LL;
        step_both(dt, 0.55, d0, d1);
    }
    CHECK(o0.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && o1.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY,
          "T4 both GPUs settled in STEADY_DMA_ONLY");
    CHECK(o0.dma_reprobe_cooldown_us() >= 119000000.0, "T4 cooldown is 120s after clear loss");

    // Advance past 120 seconds: ~1153 skipped iterations (118s) + ~1250 unskipped iterations (2s)
    bool saw_suppress = false;
    for (int i = 0; i < 3000; ++i) {
        if (o0.steady_wall_us() + 2000000.0 < o0.dma_reprobe_cooldown_us()) {
            o0.note_skipped_steady_passes(63);
            o1.note_skipped_steady_passes(63);
            step_both(64 * 1600000LL, 0.87, d0, d1);
        } else {
            step_both(1600000LL, 0.87, d0, d1);
        }
        if (d0.reprobe_suppressed || d1.reprobe_suppressed) {
            saw_suppress = true;
            break;
        }
    }
    CHECK(saw_suppress, "T4 crossing 120s cooldown at 87% hit emits reprobe_suppressed");
    CHECK(o0.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && o1.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY,
          "T4 both GPUs stay STEADY_DMA_ONLY when reprobe suppressed");

    // T4b: Now drop hit_rate to 0.35 (regime shift >= 15pp resets cooldown to 30s) and advance past 30s ->
    // both GPUs must cleanly enter REPROBE_CPU synchronously with an uncorrupted ~1600 us baseline!
    bool entered_reprobe = false;
    for (int i = 0; i < 2000; ++i) {
        if (o0.steady_wall_us() + 2000000.0 < o0.dma_reprobe_cooldown_us()) {
            o0.note_skipped_steady_passes(63);
            o1.note_skipped_steady_passes(63);
            step_both(64 * 1600000LL, 0.35, d0, d1);
        } else {
            step_both(1600000LL, 0.35, d0, d1);
        }
        if (o0.state() == MOE_CPU_ORACLE_REPROBE_CPU && o1.state() == MOE_CPU_ORACLE_REPROBE_CPU) {
            entered_reprobe = true;
            break;
        }
    }
    CHECK(entered_reprobe, "T4b regime-shift low-hit dual-GPU synchronously enters REPROBE_CPU");
    CHECK(o0.baseline_avg_us() > 1400.0 && o0.baseline_avg_us() < 1800.0,
          "T4b dev0 reprobe baseline is exact ~1600 us/pass (unpolluted by 63/64 fast_skip)");
    CHECK(o1.baseline_avg_us() > 1400.0 && o1.baseline_avg_us() < 1800.0,
          "T4b dev1 reprobe baseline is exact ~1600 us/pass (unpolluted by 63/64 fast_skip)");
#endif
}

// T5: Cross-attempt post-prefill cache-warming ramp convergence in CLEAN_DMA_BASE.
// Reproduces dual-GPU tensor_n2048 post-pp512 ramp: attempt 0 drops 2.95->2.10 ms/pass
// (intra-attempt drift), then attempt 1 drops smoothly 1.72->1.52 ms/pass (intra ratio 1.13 < 1.15
// so pre-fix exits prematurely at recent_hit=58% into a futile PROBE_CPU), even though 2.10->1.52
// is still a 1.38x cross-attempt ramp toward steady 0.90 ms/pass & 86% hit rate.
static void test_t5_cross_attempt_warmup_ramp_suppress() {
    moe_cpu_pool_cohort_coordinator<4> coord;
    coord.reset();
    int64_t t = 1 * kSec;
    coord.register_dev(0, t);
    coord.register_dev(1, t);
    moe_cpu_pool_wallstep_oracle o0, o1;
    moe_cpu_pool_oracle_params p{};
    p.warmup_min_wall_us          = 500000.0;
    p.block_min_wall_us           = 250000.0;
    p.discard_min_wall_us         = 150000.0;
    p.multi_dev_probe_min_wall_us = 300000.0;
    o0.configure(true, 0.20, 4, 65.0, 15.0, p, 2);
    o1.configure(true, 0.20, 4, 65.0, 15.0, p, 2);

    bool ever_entered_probe = false;
    bool suppressed_clean   = false;
    int  drift_retries_0    = 0;

    // Simulate post-prefill smooth exponential cache warming over 2.6 s:
    // t=0..0.5s: 3.1ms (hit=40%)
    // t=0.5..0.75s: 2.95ms (hit=45%), t=0.75..1.0s: 2.10ms (hit=54%) -> intra_drift #1
    // t=1.0..1.25s: 1.72ms (hit=58%), t=1.25..1.5s: 1.52ms (hit=64%) -> intra 1.13<1.15, cross 2.10/1.52=1.38>1.15!
    // t=1.5..1.75s: 1.28ms (hit=72%), t=1.75..2.0s: 1.12ms (hit=78%) -> cross 1.52/1.12=1.36>1.15!
    // t=2.0..2.5s:  0.92ms (hit=85%) -> pre_probe_high_hit_suppress with 0 PROBE_CPU entries!
    const int64_t t_start = t;
    for (int step = 0; step < 3000; ++step) {
        const double elap_s = (double) (t - t_start) * 1e-9;
        double dt_ms = 0.92;
        double hit   = 0.85;
        if (elap_s < 0.50)      { dt_ms = 3.10; hit = 0.40; }
        else if (elap_s < 0.75) { dt_ms = 2.95; hit = 0.45; }
        else if (elap_s < 1.00) { dt_ms = 2.10; hit = 0.54; }
        else if (elap_s < 1.25) { dt_ms = 1.72; hit = 0.58; }
        else if (elap_s < 1.50) { dt_ms = 1.52; hit = 0.64; }
        else if (elap_s < 1.75) { dt_ms = 1.28; hit = 0.72; }
        else if (elap_s < 2.00) { dt_ms = 1.12; hit = 0.78; }
        else                    { dt_ms = 0.92; hit = 0.85; }

        t += (int64_t) (dt_ms * 1e6);
        const auto d0 = o0.observe_pass_coordinated(t, 1, hit, 0, &coord);
        if (d0.drift_retry) { ++drift_retries_0; }
        if ((d0.cohort_release_mask | d0.cohort_verdict_mask) & 2u) {
            (void) o1.commit_cohort_transition(t, 1, &coord, hit);
        }
        const auto d1 = o1.observe_pass_coordinated(t + 10000LL, 1, hit, 1, &coord);
        if ((d1.cohort_release_mask | d1.cohort_verdict_mask) & 1u) {
            (void) o0.commit_cohort_transition(t + 10000LL, 0, &coord, hit);
        }
        if (o0.state() == MOE_CPU_ORACLE_PROBE_CPU || o1.state() == MOE_CPU_ORACLE_PROBE_CPU) {
            ever_entered_probe = true;
            break;
        }
        if (o0.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && o1.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY) {
            suppressed_clean = true;
            break;
        }
    }
    CHECK(!ever_entered_probe, "T5 cross-attempt ramp convergence avoids premature futile PROBE_CPU");
    CHECK(suppressed_clean, "T5 both GPUs suppress cleanly to STEADY_DMA_ONLY once cache warms to 85%");
    CHECK(drift_retries_0 >= 2 && drift_retries_0 <= 3, "T5 bounded cross-attempt drift retries fired (2..3)");
    CHECK(o0.last_avg_gpu_us() > 800.0 && o0.last_avg_gpu_us() < 1200.0,
          "T5 clean_base_avg_us preserved for 63/64 fast_skip after pre-probe suppression");
}

// T6: Verify frozen STEADY_ACTIVE allocation still runs periodic wall-step REPROBE_DMA and stands down
// cleanly if a genuine regime shift makes CPU slower than DMA.
static void test_t6_frozen_steady_still_reprobes_and_stands_down() {
    moe_cpu_pool_wallstep_oracle o;
    moe_cpu_pool_oracle_params p{};
    p.warmup_min_wall_us     = 50000.0;
    p.block_min_wall_us      = 50000.0;
    p.discard_min_wall_us    = 20000.0;
    p.confirm_measure_wall_us = 50000.0;
    p.reprobe_min_wall_us    = 30000000.0;
    p.baseline_min_wall_us   = 200000.0;
    p.reprobe_measure_wall_us = 100000.0;
    p.reprobe_min_passes     = 64;
    o.configure(true, 0.15, 4, 45.0, 12.0, p, 1);

    int64_t t = 1 * kSec;
    (void) o.observe_pass(t, 1, 0.50);
    for (int i = 0; i < 400 && o.state() != MOE_CPU_ORACLE_STEADY_ACTIVE; ++i) {
        const int64_t dt = (o.state() == MOE_CPU_ORACLE_PROBE_CPU) ? 1500000LL : 2200000LL;
        t += dt;
        (void) o.observe_pass(t, 1, 0.50);
    }
    CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE, "T6 reaches STEADY_ACTIVE at winning frac=0.15");
    CHECK(o.cand_pcie_frac() >= 0.14 && o.cand_pcie_frac() <= 0.16, "T6 winning frac stays at 0.15");

    // Advance 31s while CPU genuinely degrades (2.5ms) vs clean DMA (2.0ms): periodic reprobe must stand down.
    bool saw_reprobe = false;
    bool saw_standdown  = false;
    for (int i = 0; i < 20000; ++i) {
        const bool in_dma_reprobe = (o.state() == MOE_CPU_ORACLE_REPROBE_DMA);
        t += in_dma_reprobe ? 2000000LL : 2500000LL;
        const auto d = o.observe_pass(t, 1, 0.50);
        if (o.state() == MOE_CPU_ORACLE_REPROBE_DMA) {
            saw_reprobe = true;
        }
        if (d.decided && o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY) {
            saw_standdown = true;
            break;
        }
    }
    CHECK(saw_reprobe, "T6 periodic REPROBE_DMA still triggers with frozen steady pcie_frac");
    CHECK(saw_standdown, "T6 periodic REPROBE_DMA stands down cleanly when CPU genuinely degrades");
}

// T7: No permanent startup dormancy on lockstep multi-GPU + hit-rate-aware is_slow_cpu_for_hit().
// Verifies:
//  (a) moe_cpu_pool_plan_activation() keeps lockstep multi-GPU ARMED (no startup dormancy);
//  (b) Marginal CPU (eff_cpu = 0.80 * link) suppresses futile probing at moderate/high hit (>=45%)
//      while staying armed in STEADY_DMA_ONLY;
//  (c) Same marginal CPU at heavy-miss low hit (<45%, e.g. tensor_lowcache64) is NOT suppressed:
//      real ABBA PROBE_CPU runs and activates STEADY_ACTIVE when CPU wins;
//  (d) Dynamic regime-shift recovery: starts at 85% hit (STEADY_DMA_ONLY), drops to 25% hit ->
//      crosses cooldown -> real REPROBE_CPU runs and activates STEADY_ACTIVE;
//  (e) Very slow CPU (<0.50 * link) remains suppressed even at low hit.
static void test_t7_lockstep_armed_and_hit_aware_slow_cpu() {
#ifdef TEST_17KPERF_PRE_FIX
    CHECK(false, "T7 pre-fix lacks hit-rate-aware slow-CPU suppression and regime-shift recovery");
#else
    moe_cpu_pool_activation_input in{};
    in.cfg.mode            = MOE_CPU_POOL_AUTO;
    in.cfg.threads         = 12;
    in.n_overflow_tables   = 120;
    in.vram_residency_frac = 0.23;
    in.link_gbs            = 15.5;
    in.cpu_bench_gbs       = 24.8;  // eff_cpu = 12.4 GB/s (0.80 * 15.5)
    in.discrete_gpu        = true;
    in.gtt_arena           = false;
    in.qtype               = MOE_CPU_QTYPE_Q4_K;
    in.active_devices      = 2;
    in.lockstep_devs       = 2;

    // (a) Must NOT go permanently dormant at startup!
    const auto p_arm = moe_cpu_pool_plan_activation(in);
    CHECK(!p_arm.dormant && p_arm.enabled,
          "T7a lockstep multi-GPU stays ARMED at startup (zero permanent dormancy)");

    moe_cpu_pool_oracle_params p{};
    p.warmup_min_wall_us          = 50000.0;
    p.block_min_wall_us           = 50000.0;
    p.discard_min_wall_us         = 20000.0;
    p.confirm_measure_wall_us     = 50000.0;
    p.multi_dev_probe_min_wall_us = 60000.0;
    p.reprobe_min_wall_us         = 2000000.0;
    p.baseline_min_wall_us        = 200000.0;
    p.reprobe_measure_wall_us     = 100000.0;
    p.reprobe_min_passes          = 32;

    // (b) Marginal CPU (12.4 vs 15.5 = 0.80x) at moderate hit (60% >= 45%) suppresses futile probe
    //     and settles in STEADY_DMA_ONLY, THEN dynamically recovers when hit drops to 25%!
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.20, 4, 24.8, 15.5, p, 2);
        CHECK(o.is_slow_cpu_for_hit(0.60), "T7b marginal CPU (0.80x) suppressed at 60% hit");
        CHECK(!o.is_slow_cpu_for_hit(0.25), "T7b marginal CPU (0.80x) NOT suppressed at 25% hit");

        int64_t t = 1 * kSec;
        bool saw_probe_high = false;
        for (int i = 0; i < 400 && o.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY; ++i) {
            t += 1600000LL;
            (void) o.observe_pass(t, 1, 0.60);
            if (o.state() == MOE_CPU_ORACLE_PROBE_CPU) { saw_probe_high = true; }
        }
        CHECK(!saw_probe_high && o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY,
              "T7b 60% hit settles directly into STEADY_DMA_ONLY without futile PROBE_CPU");

        // (d) Dynamic workload shift: hit rate drops to 25% -> crosses cooldown -> REPROBE_CPU -> STEADY_ACTIVE!
        bool entered_reprobe = false;
        for (int i = 0; i < 3000; ++i) {
            const bool in_rp = (o.state() == MOE_CPU_ORACLE_REPROBE_CPU);
            t += in_rp ? 1500000LL : 2200000LL;  // CPU wins clearly (+46%) at 25% hit
            (void) o.observe_pass(t, 1, 0.25);
            if (o.state() == MOE_CPU_ORACLE_REPROBE_CPU) { entered_reprobe = true; }
            if (o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE) { break; }
        }
        CHECK(entered_reprobe && o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T7d dynamic hit-rate drop (60%->25%) recovers via REPROBE_CPU to STEADY_ACTIVE");
    }

    // (c) Heavy-miss startup (20% hit, e.g. tensor_lowcache64): real ABBA PROBE_CPU runs and activates!
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.20, 4, 24.8, 15.5, p, 2);
        int64_t t = 1 * kSec;
        bool saw_probe_low = false;
        for (int i = 0; i < 500 && o.state() != MOE_CPU_ORACLE_STEADY_ACTIVE; ++i) {
            const bool in_pr = (o.state() == MOE_CPU_ORACLE_PROBE_CPU);
            t += in_pr ? 1500000LL : 2300000LL;
            (void) o.observe_pass(t, 1, 0.20);
            if (o.state() == MOE_CPU_ORACLE_PROBE_CPU) { saw_probe_low = true; }
        }
        CHECK(saw_probe_low && o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T7c heavy-miss (20% hit) probes and activates STEADY_ACTIVE even at 0.80x eff_cpu/link");
    }

    // (e) Very slow CPU (0.35x < 0.50x) stays suppressed even at 20% hit.
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.20, 4, 10.8, 15.5, p, 2);  // eff_cpu = 5.4 = 0.35x
        CHECK(o.is_slow_cpu_for_hit(0.20), "T7e very slow CPU (0.35x < 0.50x) suppressed even at 20% hit");
    }
#endif
}

// T8: REPROBE_DMA 2-strike confirm-before-standdown protects STEADY_ACTIVE against transient
// 1-window (~4-token) MoE routing dips while still standing down on sustained or >=15% losses.
static void test_t8_reprobe_dma_confirm_before_standdown() {
#ifdef TEST_17KPERF_PRE_FIX
    CHECK(false, "T8 pre-fix immediately stands down on a single mild 300ms REPROBE_DMA noise dip");
#else
    auto make_active = [](moe_cpu_pool_wallstep_oracle & o, int64_t & t) {
        moe_cpu_pool_oracle_params p{};
        p.warmup_min_wall_us      = 50000.0;
        p.block_min_wall_us       = 50000.0;
        p.discard_min_wall_us     = 20000.0;
        p.confirm_measure_wall_us = 50000.0;
        p.reprobe_min_wall_us     = 30000000.0;
        p.reprobe_confirm_delay_us = 3000000.0;
        p.baseline_min_wall_us    = 200000.0;
        p.reprobe_measure_wall_us = 100000.0;
        p.reprobe_min_passes      = 64;
        o.configure(true, 0.10, 4, 60.0, 15.0, p, 1);
        (void) o.observe_pass(t, 1, 0.50);
        for (int i = 0; i < 400 && o.state() != MOE_CPU_ORACLE_STEADY_ACTIVE; ++i) {
            t += (o.state() == MOE_CPU_ORACLE_PROBE_CPU) ? 1300000LL : 2100000LL;
            (void) o.observe_pass(t, 1, 0.50);
        }
    };

    // Subtest A: 1-window transient mild dip (-6%: gpu=1.70ms vs cpu=1.80ms) -> confirm_retry ->
    // 3s later real advantage (+25%: gpu=2.10ms vs cpu=1.65ms) recovers to STEADY_ACTIVE.
    {
        moe_cpu_pool_wallstep_oracle o;
        int64_t t = 1 * kSec;
        make_active(o, t);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE, "T8a reached STEADY_ACTIVE");

        int reprobe_decisions = 0;
        bool saw_confirm_retry = false;
        bool saw_keep_active   = false;
        for (int i = 0; i < 30000; ++i) {
            const bool in_rp = (o.state() == MOE_CPU_ORACLE_REPROBE_DMA);
            int64_t dt = 1800000LL;
            if (reprobe_decisions == 0) {
                dt = in_rp ? 1700000LL : 1800000LL;  // transient -5.5% dip on strike 1
            } else {
                dt = in_rp ? 2100000LL : 1650000LL;  // real +27% advantage on recheck 3s later
            }
            t += dt;
            const auto d = o.observe_pass(t, 1, 0.55);
            if (d.decided && d.is_reprobe) {
                ++reprobe_decisions;
                if (d.decision_reason != nullptr && std::strcmp(d.decision_reason, "reprobe_dma_confirm_retry") == 0) {
                    saw_confirm_retry = true;
                }
                if (d.decision_reason != nullptr && std::strcmp(d.decision_reason, "reprobe_dma_keep_active") == 0) {
                    saw_keep_active = true;
                    break;
                }
            }
        }
        CHECK(saw_confirm_retry, "T8a mild 1-window dip triggers reprobe_dma_confirm_retry");
        CHECK(saw_keep_active && o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T8a recovers to STEADY_ACTIVE when 3s recheck confirms CPU advantage");
    }

    // Subtest B: sustained mild loss (-6% on BOTH strike 1 and 3s recheck) -> stands down on strike 2.
    {
        moe_cpu_pool_wallstep_oracle o;
        int64_t t = 1 * kSec;
        make_active(o, t);
        int reprobe_decisions = 0;
        bool saw_standdown = false;
        for (int i = 0; i < 30000; ++i) {
            const bool in_rp = (o.state() == MOE_CPU_ORACLE_REPROBE_DMA);
            t += in_rp ? 1700000LL : 1800000LL;
            const auto d = o.observe_pass(t, 1, 0.55);
            if (d.decided && d.is_reprobe) {
                ++reprobe_decisions;
                if (o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY) {
                    saw_standdown = true;
                    break;
                }
            }
        }
        CHECK(saw_standdown && reprobe_decisions == 2,
              "T8b sustained mild loss stands down cleanly on strike 2 after 3s recheck");
    }

    // Subtest C: catastrophic symmetric loss (>=25% avg, both A1/A2 >=18%: gpu=1.70ms vs cpu=2.20ms = +29.4% slower)
    // -> immediate strike-1 stand-down after symmetric REPROBE_DMA_RETURN verification (17kperf v6).
    {
        moe_cpu_pool_wallstep_oracle o;
        int64_t t = 1 * kSec;
        make_active(o, t);
        int reprobe_decisions = 0;
        bool saw_standdown = false;
        for (int i = 0; i < 25000; ++i) {
            const bool in_rp = (o.state() == MOE_CPU_ORACLE_REPROBE_DMA);
            t += in_rp ? 1700000LL : 2200000LL;
            const auto d = o.observe_pass(t, 1, 0.55);
            if (d.decided && d.is_reprobe) {
                ++reprobe_decisions;
                if (o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY) {
                    saw_standdown = true;
                    break;
                }
            }
        }
        CHECK(saw_standdown && reprobe_decisions == 1,
              "T8c catastrophic symmetric >=25% slowdown stands down immediately on strike 1");
    }
#endif
}

// T9: Same-process moe_cpu_worker_pool concurrency, scoped micro-bench isolation,
// lock-free-join idle release, in-flight protection, and clean restart with exact bit parity.
static void test_t9_worker_pool_concurrent_release_restart() {
#ifdef TEST_17KPERF_PRE_FIX
    CHECK(false, "T9 pre-fix lacks generation-tagged lock-free-join release_idle_workers()");
#else
    constexpr int kCols = 256;
    constexpr int kRows = 256;  // 4 tiles of 64 rows -> exercises multi-thread worker pool
    const size_t row_b = moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_Q4_K, kCols);
    const size_t x_b   = (size_t) (kCols / (int) MOE_CPU_POOL_QK8_1) * (size_t) MOE_CPU_POOL_Q8_1_BYTES;
    std::vector<uint8_t> w_buf((size_t) kRows * row_b, 0x24u);
    std::vector<uint8_t> x_buf(x_b, 0x18u);
    for (size_t i = 0; i < w_buf.size(); i += 17) {
        w_buf[i] = (uint8_t) ((i * 31u + 7u) & 0xFFu);
    }
    std::vector<float> ref_out(kRows, 0.0f);
    moe_cpu_gemv_rows(MOE_CPU_QTYPE_Q4_K, w_buf.data(), row_b, x_buf.data(), kCols,
                      ref_out.data(), 0, kRows, /*use_avx2=*/false);

    moe_cpu_gemv_task task{};
    task.qtype         = MOE_CPU_QTYPE_Q4_K;
    task.up_base       = w_buf.data();
    task.up_row_stride = row_b;
    task.x_q8_1        = x_buf.data();
    task.ncols_x       = kCols;
    task.nrows_x       = kRows;

    // 9a: Local scoped micro-bench pool destructs cleanly without touching shared pool.
    moe_cpu_worker_pool shared;
    shared.configure_threads(4);
    CHECK(!shared.is_started(), "T9a shared pool starts with 0 threads before first real batch");
    {
        moe_cpu_worker_pool local_bench;
        local_bench.configure_threads(4);
        const double gbs = moe_cpu_pool_micro_bench_geometry_gbs<moe_cpu_gemv_task>(
                local_bench, MOE_CPU_QTYPE_Q4_K, kCols, 128, row_b, false,
                moe_cpu_row_bytes_for_qtype, 2, 4, 1);
        CHECK(gbs > 0.0, "T9a local scoped geometry micro-bench succeeds");
    }
    CHECK(!shared.is_started(), "T9a local scoped bench destruction leaves shared pool untouched (0 threads)");

    // 9b: Shared pool runs -> releases when idle -> restarts cleanly on next batch with exact bit parity.
    std::vector<float> out1(kRows, 0.0f);
    task.out = out1.data();
    shared.run_batch(&task, 1, false);
    CHECK(shared.is_started(), "T9b shared pool lazily spawned helpers on first real batch");
    CHECK(std::memcmp(out1.data(), ref_out.data(), kRows * sizeof(float)) == 0,
          "T9b first batch bit-exact vs reference");

    // Predicate false must refuse release
    CHECK(!shared.release_idle_workers([]() { return false; }),
          "T9b release_idle_workers respects predicate=false (active device protection)");
    CHECK(shared.is_started(), "T9b pool stays started when predicate is false");

    // Predicate true releases idle helpers cleanly
    CHECK(shared.release_idle_workers([]() { return true; }),
          "T9b release_idle_workers succeeds when idle & predicate=true");
    CHECK(!shared.is_started(), "T9b pool is stopped (0 helper threads) after idle release");

    // Re-configure thread count after release and restart seamlessly
    shared.configure_threads(6);
    std::vector<float> out2(kRows, 0.0f);
    task.out = out2.data();
    shared.run_batch(&task, 1, false);
    CHECK(shared.is_started() && shared.configured_threads() == 6,
          "T9b pool re-arms with updated thread count after idle release");
    CHECK(std::memcmp(out2.data(), ref_out.data(), kRows * sizeof(float)) == 0,
          "T9b post-restart batch bit-exact vs reference");

    // 9c: Concurrent hammer stress: 4 batch callers + 2 releasers + 1 reconfigurer simultaneously.
    std::atomic<bool> stop_stress{false};
    std::atomic<int>  mismatches{0};
    std::atomic<int>  batches_done{0};
    std::atomic<int>  releases_done{0};

    std::vector<std::thread> threads;
    for (int tid = 0; tid < 4; ++tid) {
        threads.emplace_back([&, tid]() {
            std::vector<float> local_out(kRows, 0.0f);
            moe_cpu_gemv_task lt = task;
            lt.out = local_out.data();
            for (int it = 0; it < 60; ++it) {
                std::fill(local_out.begin(), local_out.end(), -1.0f);
                shared.run_batch(&lt, 1, false);
                if (std::memcmp(local_out.data(), ref_out.data(), kRows * sizeof(float)) != 0) {
                    mismatches.fetch_add(1, std::memory_order_relaxed);
                }
                batches_done.fetch_add(1, std::memory_order_relaxed);
                if ((it + tid) % 7 == 0) {
                    std::this_thread::yield();
                }
            }
        });
    }
    for (int r = 0; r < 2; ++r) {
        threads.emplace_back([&, r]() {
            int k = 0;
            while (!stop_stress.load(std::memory_order_acquire)) {
                const bool allow = (((k++ + r) & 1) == 0);
                if (shared.release_idle_workers([allow]() { return allow; })) {
                    releases_done.fetch_add(1, std::memory_order_relaxed);
                }
                std::this_thread::yield();
            }
        });
    }
    std::thread cfg_th([&]() {
        int c = 0;
        while (!stop_stress.load(std::memory_order_acquire)) {
            shared.configure_threads((c++ & 1) ? 4 : 6);
            std::this_thread::yield();
        }
    });

    for (size_t i = 0; i < 4; ++i) {
        threads[i].join();
    }
    stop_stress.store(true, std::memory_order_release);
    for (size_t i = 4; i < threads.size(); ++i) {
        threads[i].join();
    }
    cfg_th.join();
    shared.shutdown();

    CHECK(batches_done.load() == 240, "T9c all 240 concurrent batches completed without deadlock");
    CHECK(mismatches.load() == 0, "T9c zero numerical mismatches under concurrent release/restart hammer");
    CHECK(!shared.is_started(), "T9c final shutdown leaves pool cleanly stopped");
#endif
}

// T10: Multi-GPU cohort REPROBE_DMA confirm-retry (zero split-brain) + fault/re-enable contract.
static void test_t10_cohort_reprobe_confirm_and_fault_reenable() {
#ifdef TEST_17KPERF_PRE_FIX
    CHECK(false, "T10 pre-fix lacks cohort REPROBE_DMA confirm-retry");
#else
    moe_cpu_pool_cohort_coordinator<4> coord;
    coord.reset();
    int64_t t = 1 * kSec;
    coord.register_dev(0, t);
    coord.register_dev(1, t);

    moe_cpu_pool_wallstep_oracle o0, o1;
    moe_cpu_pool_oracle_params p{};
    p.warmup_min_wall_us          = 50000.0;
    p.block_min_wall_us           = 50000.0;
    p.discard_min_wall_us         = 20000.0;
    p.confirm_measure_wall_us     = 50000.0;
    p.multi_dev_probe_min_wall_us = 60000.0;
    p.reprobe_min_wall_us         = 10000000.0;
    p.reprobe_confirm_delay_us    = 2000000.0;
    p.baseline_min_wall_us        = 200000.0;
    p.reprobe_measure_wall_us     = 100000.0;
    p.reprobe_min_passes          = 32;
    o0.configure(true, 0.20, 4, 60.0, 15.0, p, 2);
    o1.configure(true, 0.20, 4, 60.0, 15.0, p, 2);

    auto step_both = [&](int64_t dt_ns, double hit,
                         moe_cpu_pool_oracle_decision & d0, moe_cpu_pool_oracle_decision & d1) {
        t += dt_ns;
        d0 = o0.observe_pass_coordinated(t, 1, hit, 0, &coord);
        if ((d0.cohort_release_mask | d0.cohort_verdict_mask) & 2u) {
            (void) o1.commit_cohort_transition(t, 1, &coord, hit);
        }
        d1 = o1.observe_pass_coordinated(t + 10000LL, 1, hit, 1, &coord);
        if ((d1.cohort_release_mask | d1.cohort_verdict_mask) & 1u) {
            (void) o0.commit_cohort_transition(t + 10000LL, 0, &coord, hit);
        }
    };

    moe_cpu_pool_oracle_decision d0{}, d1{};
    for (int i = 0; i < 600 && (o0.state() != MOE_CPU_ORACLE_STEADY_ACTIVE || o1.state() != MOE_CPU_ORACLE_STEADY_ACTIVE); ++i) {
        const bool in_pr = (o0.state() == MOE_CPU_ORACLE_PROBE_CPU);
        step_both(in_pr ? 1400000LL : 2200000LL, 0.40, d0, d1);
    }
    CHECK(o0.state() == MOE_CPU_ORACLE_STEADY_ACTIVE && o1.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
          "T10 both GPUs reach STEADY_ACTIVE together");

    // Trigger REPROBE_DMA with a mild 1-window dip (-6%), then real win on 2s recheck
    int rounds = 0;
    bool both_confirm_retry = false;
    bool both_recovered     = false;
    for (int i = 0; i < 15000; ++i) {
        const bool in_rp = (o0.state() == MOE_CPU_ORACLE_REPROBE_DMA || o1.state() == MOE_CPU_ORACLE_REPROBE_DMA);
        const int64_t dt = (rounds == 0)
            ? (in_rp ? 1700000LL : 1800000LL)
            : (in_rp ? 2200000LL : 1500000LL);
        step_both(dt, 0.45, d0, d1);
        if ((d0.decided && d0.is_reprobe) || (d1.decided && d1.is_reprobe)) {
            ++rounds;
            if (rounds == 1) {
                both_confirm_retry = (o0.state() == MOE_CPU_ORACLE_STEADY_ACTIVE &&
                                      o1.state() == MOE_CPU_ORACLE_STEADY_ACTIVE);
            } else if (rounds >= 2) {
                both_recovered = (o0.state() == MOE_CPU_ORACLE_STEADY_ACTIVE &&
                                  o1.state() == MOE_CPU_ORACLE_STEADY_ACTIVE);
                break;
            }
        }
    }
    CHECK(both_confirm_retry && both_recovered,
          "T10 dual-GPU cohort takes REPROBE_DMA confirm_retry and recovers synchronously (0 split-brain)");

    // Fault/unregister dev 0 -> dev 1 continues solo -> dev 0 re-registers cleanly
    coord.unregister_dev(0);
    t += 1500000LL;
    (void) o1.observe_pass_coordinated(t, 1, 0.45, 1, &coord);
    CHECK(o1.state() == MOE_CPU_ORACLE_STEADY_ACTIVE, "T10 dev 1 stays healthy after dev 0 fault/unregister");
    coord.register_dev(0, t);
    o0.configure(true, 0.20, 4, 60.0, 15.0, p, 2);
    t += 1500000LL;
    (void) o0.observe_pass_coordinated(t, 1, 0.45, 0, &coord);
    CHECK(o0.enabled() && o0.state() == MOE_CPU_ORACLE_WARMUP, "T10 dev 0 cleanly re-enables in same process");
#endif
}

// T11 (17kperf v6): REPROBE_DMA step phase drift (1024MiB_2048 r1 0:49) -> symmetric A1-B-A2
// detects |A1-A2|/min > 12% -> reprobe_dma_drift_inconclusive, stays STEADY_ACTIVE, no strike increment.
static void test_t11_reprobe_dma_step_phase_drift_no_standdown() {
#ifdef TEST_17KPERF_PRE_FIX
    CHECK(false, "T11 pre-fix lacks symmetric REPROBE_DMA_RETURN drift guard");
#else
    moe_cpu_pool_wallstep_oracle o;
    moe_cpu_pool_oracle_params p{};
    p.reprobe_min_wall_us = 10000000.0;
    p.reprobe_min_passes  = 64;
    o.configure(true, 0.25, 4, 65.0, 15.0, p, 1);

    int64_t t = 1 * kSec;
    for (int i = 0; i < 4000 && o.state() != MOE_CPU_ORACLE_STEADY_ACTIVE; ++i) {
        const bool in_probe = (o.state() == MOE_CPU_ORACLE_PROBE_CPU);
        t += in_probe ? 1250000LL : 1500000LL;
        (void) o.observe_pass(t, 1, 0.50);
    }
    CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE, "T11 reaches STEADY_ACTIVE");

    bool saw_return_state   = false;
    bool saw_drift_inconcl  = false;
    bool saw_standdown_any     = false;
    int  reprobe_decisions  = 0;
    // Inject A1=1.80ms right before REPROBE_DMA, B=1.56ms during REPROBE_DMA, A2=1.38ms during RETURN.
    for (int i = 0; i < 15000; ++i) {
        const auto st = o.state();
        if (st == MOE_CPU_ORACLE_REPROBE_DMA_RETURN) {
            saw_return_state = true;
        }
        int64_t dt = 1800000LL;
        if (st == MOE_CPU_ORACLE_REPROBE_DMA) {
            dt = 1560000LL;
        } else if (st == MOE_CPU_ORACLE_REPROBE_DMA_RETURN) {
            dt = 1380000LL;
        }
        t += dt;
        const auto d = o.observe_pass(t, 1, 0.50);
        if (d.decided && d.is_reprobe) {
            ++reprobe_decisions;
            if (d.decision_reason != nullptr &&
                std::strcmp(d.decision_reason, "reprobe_dma_drift_inconclusive") == 0) {
                saw_drift_inconcl = true;
            }
            if (o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY) {
                saw_standdown_any = true;
            }
            break;
        }
    }
    CHECK(saw_return_state && saw_drift_inconcl && !saw_standdown_any && reprobe_decisions == 1,
          "T11 A1-B-A2 phase drift emits reprobe_dma_drift_inconclusive and stays STEADY_ACTIVE");
    CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE, "T11 remains STEADY_ACTIVE after phase drift");

    // Verify strike was NOT incremented: a subsequent single mild symmetric dip still gets confirm_retry.
    bool saw_confirm_retry = false;
    for (int i = 0; i < 15000; ++i) {
        const auto st = o.state();
        t += (st == MOE_CPU_ORACLE_REPROBE_DMA) ? 1600000LL : 1680000LL;
        const auto d = o.observe_pass(t, 1, 0.50);
        if (d.decided && d.is_reprobe) {
            if (d.decision_reason != nullptr &&
                std::strcmp(d.decision_reason, "reprobe_dma_confirm_retry") == 0) {
                saw_confirm_retry = true;
            }
            break;
        }
    }
    CHECK(saw_confirm_retry && o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
          "T11 drift_inconclusive did not increment slow strike");
#endif
}

// T12 (17kperf v6): 1024MiB_2048 r2 0:49.970 transient +15.8% spike (A1=1.820, B=1.571, A2=1.350)
// and symmetric +15.8% mild-severe dip (<25% catastrophic floor) must NOT one-shot kill CPU.
static void test_t12_reprobe_dma_r2_transient_13p7_no_oneshot_kill() {
#ifdef TEST_17KPERF_PRE_FIX
    CHECK(false, "T12 pre-fix one-shot kills CPU on single-sided >=15% REPROBE_DMA jitter");
#else
    auto make_active = [](moe_cpu_pool_wallstep_oracle & o, int64_t & t) {
        moe_cpu_pool_oracle_params p{};
        p.reprobe_min_wall_us = 10000000.0;
        p.reprobe_min_passes  = 64;
        o.configure(true, 0.25, 4, 65.0, 15.0, p, 1);
        for (int i = 0; i < 4000 && o.state() != MOE_CPU_ORACLE_STEADY_ACTIVE; ++i) {
            const bool in_probe = (o.state() == MOE_CPU_ORACLE_PROBE_CPU);
            t += in_probe ? 1250000LL : 1550000LL;
            (void) o.observe_pass(t, 1, 0.50);
        }
    };

    // Subtest A: exact r2 numbers A1=1.820ms, B=1.571ms, A2=1.350ms -> drift_inconclusive, stays active.
    {
        moe_cpu_pool_wallstep_oracle o;
        int64_t t = 1 * kSec;
        make_active(o, t);
        bool saw_inconclusive = false;
        for (int i = 0; i < 15000; ++i) {
            const auto st = o.state();
            int64_t dt = 1820000LL;
            if (st == MOE_CPU_ORACLE_REPROBE_DMA) {
                dt = 1571000LL;
            } else if (st == MOE_CPU_ORACLE_REPROBE_DMA_RETURN) {
                dt = 1350000LL;
            }
            t += dt;
            const auto d = o.observe_pass(t, 1, 0.50);
            if (d.decided && d.is_reprobe) {
                saw_inconclusive = (d.decision_reason != nullptr &&
                                    std::strcmp(d.decision_reason, "reprobe_dma_drift_inconclusive") == 0);
                break;
            }
        }
        CHECK(saw_inconclusive && o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T12a r2 transient A1=1.820/B=1.571/A2=1.350 stays STEADY_ACTIVE without one-shot kill");
    }

    // Subtest B: symmetric +15.8% dip (<25% catastrophic floor) -> confirm_retry (5s), then recovers.
    {
        moe_cpu_pool_wallstep_oracle o;
        int64_t t = 1 * kSec;
        make_active(o, t);
        int  rounds            = 0;
        bool strike1_confirm   = false;
        bool strike2_recovered = false;
        for (int i = 0; i < 25000; ++i) {
            const auto st = o.state();
            int64_t dt = (rounds == 0)
                ? ((st == MOE_CPU_ORACLE_REPROBE_DMA) ? 1571000LL : 1820000LL)
                : ((st == MOE_CPU_ORACLE_REPROBE_DMA) ? 1600000LL : 1400000LL);
            t += dt;
            const auto d = o.observe_pass(t, 1, 0.50);
            if (d.decided && d.is_reprobe) {
                ++rounds;
                if (rounds == 1) {
                    strike1_confirm = (o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE &&
                                       d.decision_reason != nullptr &&
                                       std::strcmp(d.decision_reason, "reprobe_dma_confirm_retry") == 0);
                } else if (rounds == 2) {
                    strike2_recovered = (o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE &&
                                         d.decision_reason != nullptr &&
                                         std::strcmp(d.decision_reason, "reprobe_dma_keep_active") == 0);
                    break;
                }
            }
        }
        CHECK(strike1_confirm && strike2_recovered,
              "T12b symmetric +15.8% dip (<25%) takes 5s confirm_retry and recovers on strike 2");
    }
#endif
}

// T13 (17kperf v6): genuine severe symmetric degradation (A1=2.10, B=1.65, A2=2.08 -> +26.7% >= 25%,
// both sides >= 18%, drift < 1%) still stands down immediately on strike 1 with 30s clear cooldown.
static void test_t13_reprobe_dma_true_degradation_still_stands_down() {
#ifdef TEST_17KPERF_PRE_FIX
    CHECK(false, "T13 pre-fix lacks symmetric A1-B-A2 catastrophic standdown verification");
#else
    moe_cpu_pool_wallstep_oracle o;
    moe_cpu_pool_oracle_params p{};
    p.reprobe_min_wall_us = 10000000.0;
    p.reprobe_min_passes  = 64;
    o.configure(true, 0.25, 4, 65.0, 15.0, p, 1);

    int64_t t = 1 * kSec;
    for (int i = 0; i < 4000 && o.state() != MOE_CPU_ORACLE_STEADY_ACTIVE; ++i) {
        const bool in_probe = (o.state() == MOE_CPU_ORACLE_PROBE_CPU);
        t += in_probe ? 1250000LL : 1550000LL;
        (void) o.observe_pass(t, 1, 0.50);
    }
    CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE, "T13 reaches STEADY_ACTIVE");

    bool saw_return = false;
    bool saw_standdown = false;
    int  decisions  = 0;
    for (int i = 0; i < 15000; ++i) {
        const auto st = o.state();
        if (st == MOE_CPU_ORACLE_REPROBE_DMA_RETURN) {
            saw_return = true;
        }
        int64_t dt = 2100000LL;
        if (st == MOE_CPU_ORACLE_REPROBE_DMA) {
            dt = 1650000LL;
        } else if (st == MOE_CPU_ORACLE_REPROBE_DMA_RETURN) {
            dt = 2080000LL;
        }
        t += dt;
        const auto d = o.observe_pass(t, 1, 0.50);
        if (d.decided && d.is_reprobe) {
            ++decisions;
            saw_standdown = (o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
                          d.decision_reason != nullptr &&
                          std::strcmp(d.decision_reason, "reprobe_dma_standdown") == 0);
            break;
        }
    }
    CHECK(saw_return && saw_standdown && decisions == 1,
          "T13 true severe degradation (A1=2.10/B=1.65/A2=2.08) stands down on strike 1");
    CHECK(o.dma_reprobe_cooldown_us() >= 9900000.0 && o.dma_reprobe_cooldown_us() <= 10100000.0,
          "T13 clear REPROBE_DMA standdown starts at reprobe_min_wall_us (30s default / 10s test param)");
#endif
}

// T14 (17kperf v6): tiered mild REPROBE_DMA cooldown (15s -> 30s) and regime-shift wakeup
// after mild standdown (hit drop >= 12pp shortens remaining cooldown to <= 10s).
static void test_t14_reprobe_cooldown_regime_shift_after_mild_loss() {
#ifdef TEST_17KPERF_PRE_FIX
    CHECK(false, "T14 pre-fix traps mild standdown in 60s cooldown with regime_shift blind spot");
#else
    moe_cpu_pool_wallstep_oracle o;
    moe_cpu_pool_oracle_params p{};
    p.reprobe_min_wall_us    = 30000000.0;
    p.reprobe_mild_cooldown_us = 15000000.0;
    p.reprobe_min_passes     = 64;
    o.configure(true, 0.25, 4, 65.0, 15.0, p, 1);

    int64_t t = 1 * kSec;
    for (int i = 0; i < 4000 && o.state() != MOE_CPU_ORACLE_STEADY_ACTIVE; ++i) {
        const bool in_probe = (o.state() == MOE_CPU_ORACLE_PROBE_CPU);
        t += in_probe ? 1250000LL : 1550000LL;
        (void) o.observe_pass(t, 1, 0.60);
    }
    CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE, "T14 reaches STEADY_ACTIVE");

    // Sustained mild degradation (+4.0%: 1.664ms vs 1.600ms, in [1.015, 1.08)) -> stands down on strike 2.
    bool saw_standdown = false;
    for (int i = 0; i < 35000; ++i) {
        const auto st = o.state();
        t += (st == MOE_CPU_ORACLE_REPROBE_DMA) ? 1600000LL : 1664000LL;
        const auto d = o.observe_pass(t, 1, 0.60);
        if (d.decided && d.is_reprobe && o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY) {
            saw_standdown = true;
            break;
        }
    }
    CHECK(saw_standdown, "T14 mild +4% sustained loss stands down cleanly on strike 2");
    CHECK(o.dma_reprobe_cooldown_us() >= 14900000.0 && o.dma_reprobe_cooldown_us() <= 15100000.0,
          "T14 first mild REPROBE_DMA standdown starts at 15s tiered cooldown (not 30s/60s)");
    CHECK(o.consecutive_clear_losses() == 0 && o.consecutive_dma_wins() == 1,
          "T14 mild loss does not increment consecutive_clear_losses");

    // Advance 2s into the 15s cooldown (13s remaining), then trigger hit_rate drop 0.60 -> 0.45 (-15pp >= 12pp).
    for (int i = 0; i < 1250; ++i) {
        t += 1600000LL;
        (void) o.observe_pass(t, 1, 0.60);
    }
    const double wall_before = o.steady_wall_us();
    t += 1600000LL;
    (void) o.observe_pass(t, 1, 0.45);
    const double remaining_us = o.dma_reprobe_cooldown_us() - o.steady_wall_us();
    CHECK(wall_before >= 1800000.0 && remaining_us <= 10050000.0,
          "T14 regime-shift (>=12pp hit drop) after mild standdown shortens remaining cooldown to <=10s");
#endif
}

// T15 (17kperf v6): Dual-GPU CONFIRM_DMA latency-weighted cohort ratio (a2_cohort_on_r2 boundary:
// dev0 2.585/2.541 + dev1 3.085/2.837 -> unweighted 0.9513 > 0.95, weighted 0.9485 <= 0.95 -> ACTIVATE)
// plus gray-zone single retry when all GPUs are positive and weighted_a2 in (0.95, 0.97].
static void test_t15_dual_gpu_confirm_weighted_mean_r2_boundary() {
#ifdef TEST_17KPERF_PRE_FIX
    CHECK(false, "T15 pre-fix uses unweighted confirm ratio and stands down on a2_cohort_on_r2 boundary");
#else
    // Subtest A: exact a2_cohort_on_r2 boundary -> latency-weighted <= 0.95 activates both GPUs.
    {
        moe_cpu_pool_cohort_coordinator<4> coord;
        coord.reset();
        int64_t t = 1 * kSec;
        coord.register_dev(0, t);
        coord.register_dev(1, t);

        moe_cpu_pool_wallstep_oracle o0, o1;
        moe_cpu_pool_oracle_params p{};
        p.warmup_min_wall_us          = 50000.0;
        p.block_min_wall_us           = 50000.0;
        p.discard_min_wall_us         = 20000.0;
        p.confirm_measure_wall_us     = 80000.0;
        p.multi_dev_probe_min_wall_us = 80000.0;
        o0.configure(true, 0.25, 4, 65.0, 15.0, p, 2);
        o1.configure(true, 0.25, 4, 65.0, 15.0, p, 2);

        int64_t t0 = t, t1 = t;
        for (int i = 0; i < 600 && (o0.state() != MOE_CPU_ORACLE_STEADY_ACTIVE && o0.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY); ++i) {
            const bool p0 = (o0.state() == MOE_CPU_ORACLE_PROBE_CPU);
            const bool p1 = (o1.state() == MOE_CPU_ORACLE_PROBE_CPU);
            t0 += p0 ? 2541000LL : 2585000LL;
            t1 += p1 ? 2837000LL : 3085000LL;
            const int64_t now_ns = (t0 > t1) ? t0 : t1;
            const auto d0 = o0.observe_pass_coordinated(t0, 1, 0.45, 0, &coord);
            if ((d0.cohort_release_mask | d0.cohort_verdict_mask) & 2u) {
                (void) o1.commit_cohort_transition(now_ns, 1, &coord, 0.45);
            }
            const auto d1 = o1.observe_pass_coordinated(t1, 1, 0.45, 1, &coord);
            if ((d1.cohort_release_mask | d1.cohort_verdict_mask) & 1u) {
                (void) o0.commit_cohort_transition(now_ns, 0, &coord, 0.45);
            }
        }
        CHECK(o0.state() == MOE_CPU_ORACLE_STEADY_ACTIVE && o1.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T15a a2_cohort_on_r2 boundary (weighted 0.9485 <= 0.95) activates both GPUs synchronously");
    }

    // Subtest B: gray-zone single retry (weighted_a2 = 0.9643 in (0.95, 0.97], both GPUs positive).
    {
        moe_cpu_pool_cohort_coordinator<4> coord;
        coord.reset();
        int64_t t = 1 * kSec;
        coord.register_dev(0, t);
        coord.register_dev(1, t);

        moe_cpu_pool_wallstep_oracle o0, o1;
        moe_cpu_pool_oracle_params p{};
        p.warmup_min_wall_us          = 50000.0;
        p.block_min_wall_us           = 50000.0;
        p.discard_min_wall_us         = 20000.0;
        p.confirm_measure_wall_us     = 80000.0;
        p.multi_dev_probe_min_wall_us = 80000.0;
        o0.configure(true, 0.25, 4, 65.0, 15.0, p, 2);
        o1.configure(true, 0.25, 4, 65.0, 15.0, p, 2);

        int64_t t0 = t, t1 = t;
        bool saw_gray_retry = false;
        for (int i = 0; i < 800 && (o0.state() != MOE_CPU_ORACLE_STEADY_ACTIVE && o0.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY); ++i) {
            const auto s0 = o0.state();
            const auto s1 = o1.state();
            // Clean base: 2.75 / 3.15 -> PROBE_CPU: 2.55 / 2.85 (wins probe 0.927 / 0.905).
            // First CONFIRM_DMA: 2.60 / 3.00 (weighted_a2 = 5.40/5.60 = 0.9643 in gray zone -> retry).
            // Retry CONFIRM_DMA: 2.72 / 3.12 (weighted_a2 = 5.40/5.84 = 0.9247 <= 0.95 -> ACTIVATE).
            int64_t dt0 = 2750000LL;
            int64_t dt1 = 3150000LL;
            if (s0 == MOE_CPU_ORACLE_PROBE_CPU) { dt0 = 2550000LL; }
            else if (s0 == MOE_CPU_ORACLE_CONFIRM_DMA) { dt0 = saw_gray_retry ? 2720000LL : 2600000LL; }
            if (s1 == MOE_CPU_ORACLE_PROBE_CPU) { dt1 = 2850000LL; }
            else if (s1 == MOE_CPU_ORACLE_CONFIRM_DMA) { dt1 = saw_gray_retry ? 3120000LL : 3000000LL; }
            t0 += dt0;
            t1 += dt1;
            const int64_t now_ns = (t0 > t1) ? t0 : t1;
            const auto d0 = o0.observe_pass_coordinated(t0, 1, 0.45, 0, &coord);
            if (d0.decision_reason != nullptr && std::strcmp(d0.decision_reason, "confirm_gray_retry") == 0) {
                saw_gray_retry = true;
            }
            if ((d0.cohort_release_mask | d0.cohort_verdict_mask) & 2u) {
                const auto p1 = o1.commit_cohort_transition(now_ns, 1, &coord, 0.45);
                if (p1.decision_reason != nullptr && std::strcmp(p1.decision_reason, "confirm_gray_retry") == 0) {
                    saw_gray_retry = true;
                }
            }
            const auto d1 = o1.observe_pass_coordinated(t1, 1, 0.45, 1, &coord);
            if (d1.decision_reason != nullptr && std::strcmp(d1.decision_reason, "confirm_gray_retry") == 0) {
                saw_gray_retry = true;
            }
            if ((d1.cohort_release_mask | d1.cohort_verdict_mask) & 1u) {
                const auto p0 = o0.commit_cohort_transition(now_ns, 0, &coord, 0.45);
                if (p0.decision_reason != nullptr && std::strcmp(p0.decision_reason, "confirm_gray_retry") == 0) {
                    saw_gray_retry = true;
                }
            }
        }
        CHECK(saw_gray_retry && o0.state() == MOE_CPU_ORACLE_STEADY_ACTIVE && o1.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T15b dual-GPU CONFIRM_DMA gray-zone triggers single retry and activates cleanly");
    }
#endif
}

// T16 (17kperf v6): Dual-GPU lowcache64 negative regression (-3.8% / -5.0%) still stands down
// immediately with zero gray-zone retry and zero split-brain.
static void test_t16_dual_gpu_lowcache64_regression_still_blocked() {
    moe_cpu_pool_cohort_coordinator<4> coord;
    coord.reset();
    int64_t t = 1 * kSec;
    coord.register_dev(0, t);
    coord.register_dev(1, t);

    moe_cpu_pool_wallstep_oracle o0, o1;
    moe_cpu_pool_oracle_params p{};
    p.warmup_min_wall_us          = 50000.0;
    p.block_min_wall_us           = 50000.0;
    p.discard_min_wall_us         = 20000.0;
    p.confirm_measure_wall_us     = 80000.0;
    p.multi_dev_probe_min_wall_us = 80000.0;
    o0.configure(true, 0.25, 4, 65.0, 15.0, p, 2);
    o1.configure(true, 0.25, 4, 65.0, 15.0, p, 2);

    int64_t t0 = t, t1 = t;
    bool saw_gray_retry = false;
    for (int i = 0; i < 600 && (o0.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY || o1.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY); ++i) {
        const bool p0 = (o0.state() == MOE_CPU_ORACLE_PROBE_CPU);
        const bool p1 = (o1.state() == MOE_CPU_ORACLE_PROBE_CPU);
        t0 += p0 ? 2700000LL : 2600000LL;
        t1 += p1 ? 3150000LL : 3000000LL;
        const int64_t now_ns = (t0 > t1) ? t0 : t1;
        const auto d0 = o0.observe_pass_coordinated(t0, 1, 0.30, 0, &coord);
        if (d0.decision_reason != nullptr && std::strcmp(d0.decision_reason, "confirm_gray_retry") == 0) {
            saw_gray_retry = true;
        }
        if ((d0.cohort_release_mask | d0.cohort_verdict_mask) & 2u) {
            (void) o1.commit_cohort_transition(now_ns, 1, &coord, 0.30);
        }
        const auto d1 = o1.observe_pass_coordinated(t1, 1, 0.30, 1, &coord);
        if (d1.decision_reason != nullptr && std::strcmp(d1.decision_reason, "confirm_gray_retry") == 0) {
            saw_gray_retry = true;
        }
        if ((d1.cohort_release_mask | d1.cohort_verdict_mask) & 1u) {
            (void) o0.commit_cohort_transition(now_ns, 0, &coord, 0.30);
        }
    }
    CHECK(!saw_gray_retry && o0.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && o1.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY,
          "T16 dual-GPU lowcache64 negative regression stands down cleanly without gray-zone retry");
}

// T17 (17kperf v6): Dual-GPU tensor_n2048 zero-task steady-state fast path:
// (1) pre-suppressed CLEAN_DMA_BASE skips futile warmup_ramp_drift_retry (0 drift retries, 0 CPU probes),
// (2) settled_fast_skip_eligible stays true across the 2s cooldown tail while suppressed (hit=86%),
// (3) dropping hit rate to 25% (4096-tok miss surge) exits fast-skip and cleanly enters REPROBE_CPU.
static void test_t17_tensor_n2048_zero_task_fast_skip_and_reprobe_recovery() {
#ifdef TEST_17KPERF_PRE_FIX
    CHECK(false, "T17 pre-fix burns warmup_ramp_drift_retry and 2s cooldown tail on suppressed tensor_n2048");
#else
    moe_cpu_pool_wallstep_oracle o;
    moe_cpu_pool_oracle_params p{};
    p.warmup_min_wall_us  = 50000.0;
    p.block_min_wall_us   = 50000.0;
    p.reprobe_min_wall_us = 10000000.0;
    p.reprobe_min_passes  = 64;
    // Dual-GPU tensor_n2048 profile: cpu_bench=24.0 GB/s (eff=12.0 < 0.85*14.7), hit=0.86 >= 0.80.
    o.configure(true, 0.25, 4, 24.0, 14.7, p, 2);

    int64_t t = 1 * kSec;
    bool entered_settled = false;
    for (int i = 0; i < 400 && !entered_settled; ++i) {
        // Inject >15% warmup ramp (2.4ms -> 1.8ms) at i == 42 (the CLEAN_DMA_BASE c1->c2
        // boundary; WARMUP finishes ~i=21 and c1 finishes ~i=42, so c2 measures 1.8ms vs
        // c1 ~2.35ms -> ratio ~1.30 > 1.15). On v5 this deterministically triggers
        // warmup_ramp_drift_retry (drift_retries >= 1); v6 pre-suppression skips it (= 0).
        const int64_t dt = (i < 42) ? 2400000LL : 1800000LL;
        t += dt;
        const auto d = o.observe_pass(t, 1, 0.86);
        if (d.decided && o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY) {
            entered_settled = true;
        }
    }
    CHECK(entered_settled && o.drift_retries() == 0 && o.reprobes() == 0,
          "T17a pre-suppressed tensor_n2048 skips warmup_ramp_drift_retry and enters STEADY_DMA_ONLY with 0 probes");

    // Advance into the final 2s cooldown tail (8.5s of 10s cooldown): fast-skip stays eligible while suppressed.
    for (int i = 0; i < 4800; ++i) {
        t += 1800000LL;
        (void) o.observe_pass(t, 1, 0.86);
    }
    CHECK(o.steady_wall_us() + 2000000.0 >= o.dma_reprobe_cooldown_us(),
          "T17b reached final 2s cooldown tail");
    CHECK(o.settled_fast_skip_eligible(0.86),
          "T17b settled_fast_skip_eligible stays true across 2s cooldown tail when hit=86% is suppressed");
    CHECK(!o.settled_fast_skip_eligible(0.25),
          "T17b settled_fast_skip_eligible immediately drops to false when hit drops to 25% at cooldown tail");

    // Cross cooldown at hit=86% -> emits reprobe_suppressed and stays STEADY_DMA_ONLY.
    bool saw_suppressed = false;
    for (int i = 0; i < 2000; ++i) {
        t += 1800000LL;
        const auto d = o.observe_pass(t, 1, 0.86);
        if (d.reprobe_suppressed) {
            saw_suppressed = true;
            break;
        }
    }
    CHECK(saw_suppressed && o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && o.reprobes() == 0,
          "T17c suppressed cooldown tick emits reprobe_suppressed with 0 CPU probes");

    // Now simulate 4096-token miss surge (hit=0.25 < 0.45): fast-skip exits at cooldown and enters REPROBE_CPU.
    bool entered_reprobe_cpu = false;
    for (int i = 0; i < 8000; ++i) {
        t += 1800000LL;
        (void) o.observe_pass(t, 1, 0.25);
        if (o.state() == MOE_CPU_ORACLE_REPROBE_CPU) {
            entered_reprobe_cpu = true;
            break;
        }
    }
    CHECK(entered_reprobe_cpu && o.reprobes() == 1,
          "T17d 4096-tok miss surge (hit=25%) cleanly exits fast-skip and enters REPROBE_CPU");
#endif
}

// T18 (17kperf v6-r3, P2-1): Dual-GPU REPROBE_DMA_RETURN drift round on dev 0 must NOT
// increment reprobe_dma_slow_streak on clean/winning peer dev 1.
// Round 1: dev 0 drifts 20% (1.80/1.55/1.50), dev 1 wins cleanly (1.50/1.55/1.50) -> both STEADY_ACTIVE, dev 1 streak==0.
// Round 2: dev 0 wins cleanly, dev 1 first mild slowdown (1.70/1.60/1.70, +6.25%) -> both MUST stay STEADY_ACTIVE
//          (v6-r2 falsely stood down to STEADY_DMA_ONLY here due to leaked strike from round 1).
// Round 3: dev 1 second consecutive mild slowdown (1.70/1.60/1.70) -> cohort stands down to STEADY_DMA_ONLY.
// Positive control: genuine catastrophic symmetric degradation (>=1.25x sym, >=1.18x both sides) still stands down on strike 1.
static void test_t18_dual_gpu_drift_no_peer_strike_leak() {
#ifdef TEST_17KPERF_PRE_FIX
    CHECK(false, "T18 pre-fix leaks REPROBE_DMA slow strike onto clean peer on drift round");
#else
    auto make_dual_active = [](moe_cpu_pool_cohort_coordinator<4> & coord,
                               moe_cpu_pool_wallstep_oracle & o0,
                               moe_cpu_pool_wallstep_oracle & o1,
                               int64_t & t0,
                               int64_t & t1) {
        coord.reset();
        coord.register_dev(0, t0);
        coord.register_dev(1, t1);

        moe_cpu_pool_oracle_params p{};
        p.warmup_min_wall_us          = 50000.0;
        p.block_min_wall_us           = 50000.0;
        p.discard_min_wall_us         = 20000.0;
        p.confirm_measure_wall_us     = 50000.0;
        p.multi_dev_probe_min_wall_us = 60000.0;
        p.reprobe_min_wall_us         = 2000000.0;
        p.reprobe_confirm_delay_us    = 500000.0;
        p.baseline_min_wall_us        = 200000.0;
        p.reprobe_measure_wall_us     = 100000.0;
        p.reprobe_min_passes          = 32;
        o0.configure(true, 0.25, 4, 65.0, 15.0, p, 2);
        o1.configure(true, 0.25, 4, 65.0, 15.0, p, 2);

        for (int i = 0; i < 800 && (o0.state() != MOE_CPU_ORACLE_STEADY_ACTIVE ||
                                    o1.state() != MOE_CPU_ORACLE_STEADY_ACTIVE); ++i) {
            const bool p0 = (o0.state() == MOE_CPU_ORACLE_PROBE_CPU);
            const bool p1 = (o1.state() == MOE_CPU_ORACLE_PROBE_CPU);
            t0 += p0 ? 1300000LL : 1650000LL;
            t1 += p1 ? 1300000LL : 1650000LL;
            const int64_t now_ns = (t0 > t1) ? t0 : t1;
            const auto d0 = o0.observe_pass_coordinated(t0, 1, 0.45, 0, &coord);
            if ((d0.cohort_release_mask | d0.cohort_verdict_mask) & 2u) {
                (void) o1.commit_cohort_transition(now_ns, 1, &coord, 0.45);
            }
            const auto d1 = o1.observe_pass_coordinated(t1, 1, 0.45, 1, &coord);
            if ((d1.cohort_release_mask | d1.cohort_verdict_mask) & 1u) {
                (void) o0.commit_cohort_transition(now_ns, 0, &coord, 0.45);
            }
        }
    };

    // Subtest A: Round 1 drift on dev 0 + clean win on dev 1 -> Round 2 first mild slowdown on dev 1 stays ACTIVE
    // -> Round 3 second consecutive mild slowdown on dev 1 stands down cleanly.
    {
        moe_cpu_pool_cohort_coordinator<4> coord;
        moe_cpu_pool_wallstep_oracle o0, o1;
        int64_t t0 = 1 * kSec;
        int64_t t1 = 1 * kSec;
        make_dual_active(coord, o0, o1, t0, t1);
        CHECK(o0.state() == MOE_CPU_ORACLE_STEADY_ACTIVE && o1.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T18a both GPUs reach STEADY_ACTIVE");

        int  rounds           = 0;
        bool dev0_decided_rnd = false;
        bool dev1_decided_rnd = false;
        bool round1_ok        = false;
        bool round2_ok        = false;
        bool round3_ok        = false;
        bool saw_return_r1    = false;

        for (int i = 0; i < 15000 && rounds < 3; ++i) {
            const auto s0 = o0.state();
            const auto s1 = o1.state();
            if (rounds == 0 && (s0 == MOE_CPU_ORACLE_REPROBE_DMA_RETURN || s1 == MOE_CPU_ORACLE_REPROBE_DMA_RETURN)) {
                saw_return_r1 = true;
            }
            int64_t dt0 = 1500000LL;
            int64_t dt1 = 1500000LL;
            if (rounds == 0) {
                // Round 1: dev 0 A1/B/A2 = 1.80/1.55/1.50 (20% drift), dev 1 = 1.50/1.55/1.50 (clean win).
                if (s0 == MOE_CPU_ORACLE_REPROBE_DMA) {
                    dt0 = 1550000LL;
                } else if (s0 == MOE_CPU_ORACLE_REPROBE_DMA_RETURN) {
                    dt0 = 1500000LL;
                } else {
                    dt0 = 1800000LL;
                }
                dt1 = (s1 == MOE_CPU_ORACLE_REPROBE_DMA) ? 1550000LL : 1500000LL;
            } else {
                // Round 2 & Round 3: dev 0 clean win (1.50/1.55/1.50), dev 1 mild slowdown (1.70/1.60/1.70, +6.25%).
                dt0 = (s0 == MOE_CPU_ORACLE_REPROBE_DMA) ? 1550000LL : 1500000LL;
                dt1 = (s1 == MOE_CPU_ORACLE_REPROBE_DMA) ? 1600000LL : 1700000LL;
            }
            t0 += dt0;
            t1 += dt1;
            const int64_t now_ns = (t0 > t1) ? t0 : t1;
            const auto d0 = o0.observe_pass_coordinated(t0, 1, 0.45, 0, &coord);
            if (d0.decided && d0.is_reprobe) { dev0_decided_rnd = true; }
            if ((d0.cohort_release_mask | d0.cohort_verdict_mask) & 2u) {
                const auto p1 = o1.commit_cohort_transition(now_ns, 1, &coord, 0.45);
                if (p1.decided && p1.is_reprobe) { dev1_decided_rnd = true; }
            }
            const auto d1 = o1.observe_pass_coordinated(t1, 1, 0.45, 1, &coord);
            if (d1.decided && d1.is_reprobe) { dev1_decided_rnd = true; }
            if ((d1.cohort_release_mask | d1.cohort_verdict_mask) & 1u) {
                const auto p0 = o0.commit_cohort_transition(now_ns, 0, &coord, 0.45);
                if (p0.decided && p0.is_reprobe) { dev0_decided_rnd = true; }
            }
            if (dev0_decided_rnd && dev1_decided_rnd) {
                ++rounds;
                dev0_decided_rnd = false;
                dev1_decided_rnd = false;
                if (rounds == 1) {
                    round1_ok = (o0.state() == MOE_CPU_ORACLE_STEADY_ACTIVE &&
                                 o1.state() == MOE_CPU_ORACLE_STEADY_ACTIVE &&
                                 o0.reprobe_dma_slow_streak() == 0 &&
                                 o1.reprobe_dma_slow_streak() == 0);
                } else if (rounds == 2) {
                    round2_ok = (o0.state() == MOE_CPU_ORACLE_STEADY_ACTIVE &&
                                 o1.state() == MOE_CPU_ORACLE_STEADY_ACTIVE &&
                                 o0.reprobe_dma_slow_streak() == 0 &&
                                 o1.reprobe_dma_slow_streak() == 1);
                } else if (rounds == 3) {
                    round3_ok = (o0.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
                                 o1.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
                }
            }
        }
        CHECK(saw_return_r1 && round1_ok,
              "T18a round 1 dev0 20% drift keeps both STEADY_ACTIVE with dev1 reprobe_dma_slow_streak == 0");
        CHECK(round2_ok,
              "T18b round 2 dev1 first mild slowdown (+6.25%) keeps both STEADY_ACTIVE (confirm_retry, no premature standdown)");
        CHECK(round3_ok,
              "T18c round 3 dev1 second consecutive mild slowdown stands down cohort to STEADY_DMA_ONLY");
    }

    // Subtest B (positive control): genuine severe catastrophic degradation on dev 1
    // (A1=2.10, B=1.65, A2=2.08 -> +26.7% sym >= 25%, both sides >= 18%, drift < 1%) still stands down on strike 1.
    {
        moe_cpu_pool_cohort_coordinator<4> coord;
        moe_cpu_pool_wallstep_oracle o0, o1;
        int64_t t0 = 1 * kSec;
        int64_t t1 = 1 * kSec;
        make_dual_active(coord, o0, o1, t0, t1);

        int  rounds           = 0;
        bool dev0_decided_rnd = false;
        bool dev1_decided_rnd = false;
        bool saw_standdown_r1    = false;
        for (int i = 0; i < 8000 && rounds < 1; ++i) {
            const auto s0 = o0.state();
            const auto s1 = o1.state();
            const int64_t dt0 = (s0 == MOE_CPU_ORACLE_REPROBE_DMA) ? 1550000LL : 1500000LL;
            int64_t dt1 = 2100000LL;
            if (s1 == MOE_CPU_ORACLE_REPROBE_DMA) {
                dt1 = 1650000LL;
            } else if (s1 == MOE_CPU_ORACLE_REPROBE_DMA_RETURN) {
                dt1 = 2080000LL;
            }
            t0 += dt0;
            t1 += dt1;
            const int64_t now_ns = (t0 > t1) ? t0 : t1;
            const auto d0 = o0.observe_pass_coordinated(t0, 1, 0.45, 0, &coord);
            if (d0.decided && d0.is_reprobe) { dev0_decided_rnd = true; }
            if ((d0.cohort_release_mask | d0.cohort_verdict_mask) & 2u) {
                const auto p1 = o1.commit_cohort_transition(now_ns, 1, &coord, 0.45);
                if (p1.decided && p1.is_reprobe) { dev1_decided_rnd = true; }
            }
            const auto d1 = o1.observe_pass_coordinated(t1, 1, 0.45, 1, &coord);
            if (d1.decided && d1.is_reprobe) { dev1_decided_rnd = true; }
            if ((d1.cohort_release_mask | d1.cohort_verdict_mask) & 1u) {
                const auto p0 = o0.commit_cohort_transition(now_ns, 0, &coord, 0.45);
                if (p0.decided && p0.is_reprobe) { dev0_decided_rnd = true; }
            }
            if (dev0_decided_rnd && dev1_decided_rnd) {
                ++rounds;
                saw_standdown_r1 = (o0.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
                                 o1.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
            }
        }
        CHECK(rounds == 1 && saw_standdown_r1,
              "T18d positive control: genuine catastrophic symmetric degradation (>=25%, both sides >=18%) stands down on strike 1");
    }
#endif
}

// T19 (17kperf v6-r3, P2-2): Clear standdown regime_shift must shorten remaining cooldown to <=10s
// and NEVER extend it (late stage 20s -> <=30s not 50s; early stage 5s -> <=15s not 35s; control stays 30s),
// and fast-skip periodic sampling in suppressed STEADY_DMA_ONLY cleanly wakes on 86% -> 25% hit drop.
static void test_t19_clear_standdown_regime_shift_and_fast_skip_chain() {
#ifdef TEST_17KPERF_PRE_FIX
    CHECK(false, "T19 pre-fix resets steady_wall_us and extends clear standdown cooldown on regime_shift");
#else
    auto make_clear_standdown = [](moe_cpu_pool_wallstep_oracle & o,
                                   int64_t & t,
                                   double init_hit,
                                   double standdown_hit,
                                   int active_devs) {
        moe_cpu_pool_oracle_params p{};
        p.reprobe_min_wall_us           = 30000000.0;
        p.reprobe_min_passes            = 64;
        p.regime_shift_mild_cooldown_us = 10000000.0;
        o.configure(true, 0.25, 4, 65.0, 15.0, p, active_devs);

        for (int i = 0; i < 4000 && o.state() != MOE_CPU_ORACLE_STEADY_ACTIVE; ++i) {
            const bool in_probe = (o.state() == MOE_CPU_ORACLE_PROBE_CPU);
            t += in_probe ? 1200000LL : 1550000LL;
            (void) o.observe_pass(t, 1, init_hit);
        }
        for (int i = 0; i < 30000 && o.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY; ++i) {
            const auto st = o.state();
            int64_t dt = 2100000LL;
            if (st == MOE_CPU_ORACLE_REPROBE_DMA) {
                dt = 1650000LL;
            } else if (st == MOE_CPU_ORACLE_REPROBE_DMA_RETURN) {
                dt = 2080000LL;
            }
            t += dt;
            (void) o.observe_pass(t, 1, standdown_hit);
        }
    };

    // Subtest A: Late-stage regime_shift at 20s of 30s clear cooldown (hit 70% -> 55%) -> earliest entry <= 30s (never 50s).
    {
        moe_cpu_pool_wallstep_oracle o;
        int64_t t = 1 * kSec;
        make_clear_standdown(o, t, 0.70, 0.70, 1);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              o.consecutive_clear_losses() == 1 &&
              o.dma_reprobe_cooldown_us() >= 29900000.0 && o.dma_reprobe_cooldown_us() <= 30100000.0,
              "T19a clear standdown starts with 30s cooldown and consecutive_clear_losses == 1");

        const int64_t t_standdown = t;
        while (o.steady_wall_us() < 20000000.0) {
            t += 1600000LL;
            (void) o.observe_pass(t, 1, 0.70);
        }
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY, "T19a still in STEADY_DMA_ONLY at 20s before hit drop");

        // Trigger regime_shift (70% -> 55%, -15pp >= 12pp) at 20s.
        t += 1600000LL;
        (void) o.observe_pass(t, 1, 0.55);
        const double rem_after = o.dma_reprobe_cooldown_us() - o.steady_wall_us();
        CHECK(o.consecutive_clear_losses() == 0 && o.consecutive_dma_wins() == 0 &&
              o.steady_wall_us() >= 20000000.0 && rem_after <= 10050000.0,
              "T19a late-stage regime_shift preserves steady_wall_us and keeps remaining cooldown <= 10s");

        bool entered = false;
        for (int i = 0; i < 15000; ++i) {
            t += 1600000LL;
            (void) o.observe_pass(t, 1, 0.55);
            if (o.state() == MOE_CPU_ORACLE_REPROBE_CPU) {
                entered = true;
                break;
            }
        }
        const double elapsed_s = (double) (t - t_standdown) / 1e9;
        CHECK(entered && elapsed_s <= 30.5,
              "T19a late-stage clear regime_shift admits REPROBE_CPU by <=30s (never extended to 50s)");
    }

    // Subtest B: Early-stage regime_shift at 5s of 30s clear cooldown (hit 70% -> 55%) -> earliest entry <= 15s.
    {
        moe_cpu_pool_wallstep_oracle o;
        int64_t t = 1 * kSec;
        make_clear_standdown(o, t, 0.70, 0.70, 1);
        const int64_t t_standdown = t;
        while (o.steady_wall_us() < 5000000.0) {
            t += 1600000LL;
            (void) o.observe_pass(t, 1, 0.70);
        }
        t += 1600000LL;
        (void) o.observe_pass(t, 1, 0.55);
        const double rem_after = o.dma_reprobe_cooldown_us() - o.steady_wall_us();
        CHECK(rem_after <= 10050000.0 && o.steady_wall_us() >= 5000000.0,
              "T19b early-stage clear regime_shift shortens remaining cooldown to <= 10s");

        bool entered = false;
        for (int i = 0; i < 15000; ++i) {
            t += 1600000LL;
            (void) o.observe_pass(t, 1, 0.55);
            if (o.state() == MOE_CPU_ORACLE_REPROBE_CPU) {
                entered = true;
                break;
            }
        }
        const double elapsed_s = (double) (t - t_standdown) / 1e9;
        CHECK(entered && elapsed_s <= 15.5,
              "T19b early-stage clear regime_shift admits REPROBE_CPU by <=15s (remaining <=10s)");
    }

    // Subtest C: Control group (clear standdown, hit stays 70%) -> still suppressed at 20s & 29s, admits at 30s.
    {
        moe_cpu_pool_wallstep_oracle o;
        int64_t t = 1 * kSec;
        make_clear_standdown(o, t, 0.70, 0.70, 1);
        const int64_t t_standdown = t;
        bool dma_at_20s = false;
        bool dma_at_29s = false;
        bool entered    = false;
        for (int i = 0; i < 25000; ++i) {
            t += 1600000LL;
            (void) o.observe_pass(t, 1, 0.70);
            const double el = (double) (t - t_standdown) / 1e9;
            if (!dma_at_20s && el >= 20.0) {
                dma_at_20s = (o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
            }
            if (!dma_at_29s && el >= 29.0) {
                dma_at_29s = (o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
            }
            if (o.state() == MOE_CPU_ORACLE_REPROBE_CPU) {
                entered = true;
                break;
            }
        }
        const double elapsed_s = (double) (t - t_standdown) / 1e9;
        CHECK(dma_at_20s && dma_at_29s && entered && elapsed_s >= 29.9 && elapsed_s <= 30.6,
              "T19c control group stays STEADY_DMA_ONLY at 20s/29s and admits REPROBE_CPU at 30s");
    }

    // Subtest D: Fast-skip periodic sampling chain in suppressed STEADY_DMA_ONLY (86% -> 25% hit drop)
    // does not deadlock regime_shift or baseline collection and admits REPROBE_CPU cleanly.
    {
        moe_cpu_pool_wallstep_oracle o;
        int64_t t = 1 * kSec;
        // Dual-GPU profile (effective_high_hit_reactivate_rate = 0.80): clear standdown at hit=0.86
        // enters suppressed STEADY_DMA_ONLY with 30s cooldown and settled_fast_skip_eligible(0.86) == true.
        make_clear_standdown(o, t, 0.50, 0.86, 2);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              o.would_suppress_reprobe_cpu(0.86) &&
              o.settled_fast_skip_eligible(0.86),
              "T19d enters suppressed STEADY_DMA_ONLY with fast-skip eligible at hit=86%");

        const int64_t  t_standdown   = t;
        const uint32_t skip_mask     = moe_cpu_pool_settled_skip_mask(o.last_avg_gpu_us());
        uint32_t       skip_ctr      = 0u;
        int64_t        pending_skip  = 0;
        int64_t        total_skipped = 0;
        bool           entered       = false;

        for (int i = 0; i < 20000; ++i) {
            t += 1650000LL;
            const double el  = (double) (t - t_standdown) / 1e9;
            const double hit = (el < 5.0) ? 0.86 : 0.25;
            if (o.settled_fast_skip_eligible(hit)) {
                const uint32_t c = skip_ctr++;
                if ((c & skip_mask) != 0u) {
                    ++pending_skip;
                    ++total_skipped;
                    continue;
                }
            }
            if (pending_skip > 0) {
                o.note_skipped_steady_passes(pending_skip);
                pending_skip = 0;
            }
            (void) o.observe_pass(t, 1, hit);
            if (o.state() == MOE_CPU_ORACLE_REPROBE_CPU) {
                entered = true;
                break;
            }
        }
        const double elapsed_s = (double) (t - t_standdown) / 1e9;
        CHECK(total_skipped > 1000 && entered && elapsed_s <= 15.6,
              "T19d fast-skip periodic sampling wakes on 86%->25% hit drop and admits REPROBE_CPU by <=15.6s");
    }
#endif
}

// ============================================================================
// v7-pregate Release-active deterministic unit tests (T20-T26)
// ============================================================================

static moe_cpu_pool_oracle_params make_pregate_params() {
    moe_cpu_pool_oracle_params p{};
    p.pregate.enabled            = true;
    p.pregate.reserve_cores      = 1;
    p.pregate.min_idle_cores     = 2;
    p.pregate.l3_min_mib_per_tok = 16.0;
    p.pregate.l3_min_cum_mib     = 2048.0;
    p.pregate.l3_min_gain        = 0.03;
    p.pregate.l2_min_mib_per_tok = 64.0;
    p.pregate.l2_min_cum_mib     = 24576.0;
    p.pregate.l2_min_gain        = 0.05;
    p.pregate.contention_streak     = 2;
    p.pregate.sample_interval_ms    = 500;
    p.pregate.l3_excess_trigger_mib = 1024.0;
    p.pregate.l2_excess_trigger_mib = 4096.0;
    return p;
}

// Helper: advance an oracle from WARMUP -> CLEAN_DMA_BASE -> PROBE_CPU -> CONFIRM_DMA -> terminal state.
static int64_t drive_pregate_probe_to_decision(
        moe_cpu_pool_wallstep_oracle &         o,
        int64_t                                t_ns,
        int64_t                                gpu_step_ns,
        int64_t                                cpu_step_ns,
        double                                 hit_rate,
        const moe_cpu_pool_pregate_telemetry & telem,
        moe_cpu_pool_oracle_decision &         dec_out) {
    dec_out = {};
    for (int i = 0; i < 2500 && o.state() != MOE_CPU_ORACLE_PROBE_CPU &&
                    o.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY; ++i) {
        t_ns += gpu_step_ns;
        const auto d = o.observe_pass(t_ns, 1, hit_rate, &telem);
        if (d.decided) {
            dec_out = d;
            return t_ns;
        }
    }
    for (int i = 0; i < 2500 && o.state() == MOE_CPU_ORACLE_PROBE_CPU; ++i) {
        t_ns += cpu_step_ns;
        const auto d = o.observe_pass(t_ns, 1, hit_rate, &telem);
        if (d.decided && !d.is_backoff) {
            dec_out = d;
            return t_ns;
        }
    }
    for (int i = 0; i < 2500 && o.state() == MOE_CPU_ORACLE_CONFIRM_DMA; ++i) {
        t_ns += gpu_step_ns;
        const auto d = o.observe_pass(t_ns, 1, hit_rate, &telem);
        if (d.decided) {
            dec_out = d;
            return t_ns;
        }
    }
    return t_ns;
}

// T20: Short generation zero-tax: 35B@1024 (~390 MiB/tok) for 48 tok (18.7 GiB < 24 GiB)
// stays PREGATE_DORMANT with zero cpu_bench calls, zero probe entries, and pcie_frac == 1.0.
static void test_t20_pregate_short_gen_zero_tax() {
    moe_cpu_pool_wallstep_oracle o;
    o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
    o.set_pregate_host_budget(16, 12);
    CHECK(o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT, "T20 starts in PREGATE_DORMANT");
    CHECK(o.live_pcie_q16() == 65536u, "T20 starts with live_pcie_q16=65536");
    CHECK(std::fabs(o.current_pcie_frac() - 1.0) < 1e-9, "T20 starts with pcie_frac=1.0");

    int64_t t = 1 * kSec;
    bool saw_probe = false;
    for (int tok = 1; tok <= 48; ++tok) {
        t += 10 * kMs;
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 390.0;
        tm.cum_l2_cold_mib         = 390.0 * (double) tok; // 18720 MiB at tok=48 < 24576 MiB
        tm.est_decode_tokens       = tok;
        tm.ext_cpu_busy            = 0.05;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = (tok % 50 == 1);
        const auto d = o.observe_pass(t, 1, 0.20, &tm);
        if (d.probe_entered) {
            saw_probe = true;
        }
    }
    CHECK(o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT, "T20 48-tok 35B@1024 stays PREGATE_DORMANT");
    CHECK(o.pregate_cpu_bench_calls() == 0, "T20 zero cpu_bench calls on short generation");
    CHECK(o.pregate_admits() == 0, "T20 zero admits on short generation");
    CHECK(!saw_probe, "T20 zero probe entries on short generation");
    CHECK(o.live_pcie_q16() == 65536u && std::fabs(o.current_pcie_frac() - 1.0) < 1e-9,
          "T20 pcie_frac remains 1.0");
}

// T21: High VRAM hit / low cold traffic zero-tax: 35B h5_8192 (~39 MiB/tok < 64 MiB/tok)
// even after 2000 tokens (78 GiB cumulative) stays PREGATE_DORMANT with zero cpu_bench calls.
static void test_t21_pregate_high_hit_low_traffic_zero_tax() {
    moe_cpu_pool_wallstep_oracle o;
    o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
    o.set_pregate_host_budget(16, 12);

    int64_t t = 1 * kSec;
    for (int tok = 1; tok <= 2000; ++tok) {
        t += 5 * kMs;
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 39.0;  // below 64 MiB/tok L2 hurdle
        tm.cum_l2_cold_mib         = 39.0 * (double) tok;
        tm.l3_mib_per_tok          = 0.0;
        tm.cum_l3_cold_mib         = 0.0;
        tm.est_decode_tokens       = tok;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = (tok % 100 == 1);
        (void) o.observe_pass(t, 1, 0.90, &tm);
    }
    CHECK(o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT, "T21 35B h5_8192 2000 tok stays PREGATE_DORMANT");
    CHECK(o.pregate_cpu_bench_calls() == 0, "T21 zero cpu_bench calls on low cold traffic");
    CHECK(o.pregate_admits() == 0, "T21 zero admits on low cold traffic");
}

// T21b: Large-VRAM huge-MoE scale-invariant admission (96 GB VRAM running 125B MoE):
//   - 90% hit rate (only 10% L2 overflow) but large experts -> 200 MiB/tok >= 64 MiB/tok:
//     admits TIER_L2 cleanly at ~24 GiB cumulative (~123 tok).
//   - 5% L3 non-GPU-readable overflow -> 100 MiB/tok >= 16 MiB/tok:
//     admits TIER_L3 cleanly at ~2 GiB cumulative (~21 tok).
static void test_t21b_pregate_125b_96gb_low_pct_high_traffic() {
    // T21b-L2: 90% VRAM hit, 10% L2 overflow, 200 MiB/tok.
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        int admit_tok = -1;
        moe_cpu_pool_oracle_decision admit_dec{};
        for (int tok = 1; tok <= 200; ++tok) {
            t += 20 * kMs;
            moe_cpu_pool_pregate_telemetry tm{};
            tm.l2_mib_per_tok          = 200.0;
            tm.cum_l2_cold_mib         = 200.0 * (double) tok;
            tm.est_decode_tokens       = tok;
            tm.ext_cpu_busy            = 0.0;
            tm.total_cores             = 16;
            tm.configured_pool_threads = 12;
            tm.ext_cpu_sampled         = (tok == 1);
            const auto d = o.observe_pass(t, 1, 0.90, &tm);
            if (d.pregate_admitted) {
                admit_tok = tok;
                admit_dec = d;
                break;
            }
        }
        CHECK(admit_tok == 123, "T21b-L2 admits at tok=123 (24600 MiB >= 24576 MiB) even at 90% hit rate");
        CHECK(admit_dec.pregate_tier == MOE_CPU_PREGATE_TIER_L2, "T21b-L2 tier is L2");
        CHECK(std::fabs(admit_dec.pregate_min_gain - 0.05) < 1e-9, "T21b-L2 min_gain is 0.05");
        CHECK(o.pregate_cpu_bench_calls() == 1 && o.pregate_admits() == 1,
              "T21b-L2 calls lazy cpu_bench exactly once on admission");
        CHECK(o.state() == MOE_CPU_ORACLE_WARMUP, "T21b-L2 transitions to clean-DMA WARMUP");
    }

    // T21b-L3: 5% L3 non-GPU-readable overflow, 100 MiB/tok.
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        int admit_tok = -1;
        moe_cpu_pool_oracle_decision admit_dec{};
        for (int tok = 1; tok <= 50; ++tok) {
            t += 20 * kMs;
            moe_cpu_pool_pregate_telemetry tm{};
            tm.l3_mib_per_tok          = 100.0;
            tm.cum_l3_cold_mib         = 100.0 * (double) tok;
            tm.est_decode_tokens       = tok;
            tm.ext_cpu_busy            = 0.0;
            tm.total_cores             = 16;
            tm.configured_pool_threads = 12;
            tm.ext_cpu_sampled         = (tok == 1);
            const auto d = o.observe_pass(t, 1, 0.90, &tm);
            if (d.pregate_admitted) {
                admit_tok = tok;
                admit_dec = d;
                break;
            }
        }
        CHECK(admit_tok == 21, "T21b-L3 admits at tok=21 (2100 MiB >= 2048 MiB) on 5% L3 overflow");
        CHECK(admit_dec.pregate_tier == MOE_CPU_PREGATE_TIER_L3, "T21b-L3 tier is L3");
        CHECK(std::fabs(admit_dec.pregate_min_gain - 0.03) < 1e-9, "T21b-L3 min_gain is 0.03");
        CHECK(o.pregate_cpu_bench_calls() == 1 && o.pregate_admits() == 1,
              "T21b-L3 calls lazy cpu_bench exactly once on admission");
    }
}

// T22: Dynamic idle-core budget admission (supersedes 25% binary cutoff):
//   - 16-core host, 4 cores busy (25% busy -> 11 idle >= min_idle=2): STILL ADMITS with active_threads=11!
//   - 16-core host, 15 cores busy (0 idle < 2): BLOCKS admission (cpu_bench_calls==0)!
//   - Recovering to 4 idle cores admits cleanly with active_threads=4!
// Also checks Windows GetSystemTimes math (kernel includes idle), clamping, and env parser.
static void test_t22_pregate_idle_core_budget_admission() {
    // Pure helper checks: Win32 kernel includes idle; env parsing defaults & overrides.
    {
        // d_idle=75, d_kernel=85 (includes 75 idle -> 10 kernel busy), d_user=15, proc=0 -> 25/100 = 0.25
        const double ext_w = moe_cpu_pool_compute_win32_ext_cpu(75u, 85u, 15u, 0u, 0u);
        CHECK(std::fabs(ext_w - 0.25) < 1e-9, "T22 Win32 kernel-includes-idle formula exact");
        // Subtract own process busy (10) -> (25 - 10) / 100 = 0.15
        const double ext_wp = moe_cpu_pool_compute_win32_ext_cpu(75u, 85u, 15u, 4u, 6u);
        CHECK(std::fabs(ext_wp - 0.15) < 1e-9, "T22 Win32 subtracts process CPU accurately");
        // Clamp negative (proc > sys) -> 0.0
        CHECK(moe_cpu_pool_compute_ext_cpu_busy(10u, 100u, 20u) == 0.0, "T22 ext_cpu clamps negative to 0");
        // Idle core budget checks
        CHECK(moe_cpu_pool_compute_avail_idle_cores(16, 0.25, 1, 12) == 11, "T22 16c@25% -> 11 idle");
        CHECK(moe_cpu_pool_compute_avail_idle_cores(16, 15.0 / 16.0, 1, 12) == 0, "T22 16c@15busy -> 0 idle");
        CHECK(moe_cpu_pool_compute_avail_idle_cores(8, 3.0 / 8.0, 1, 7) == 4, "T22 8c@3busy -> 4 idle");
        CHECK(moe_cpu_pool_compute_avail_idle_cores(16, 0.0, 1, 12) == 12, "T22 16c@0% clamped to pool_threads=12");
        const auto pc = moe_cpu_pool_parse_pregate_config(
                "0", "2", "3", "24.0", "4096.0", "0.04", "80.0", "32768.0", "0.10");
        CHECK(pc.enabled && pc.reserve_cores == 2 && pc.min_idle_cores == 3 &&
              std::fabs(pc.l3_min_mib_per_tok - 24.0) < 1e-9 &&
              std::fabs(pc.l3_min_cum_mib - 4096.0) < 1e-9 &&
              std::fabs(pc.l3_min_gain - 0.04) < 1e-9 &&
              std::fabs(pc.l2_min_mib_per_tok - 80.0) < 1e-9 &&
              std::fabs(pc.l2_min_cum_mib - 32768.0) < 1e-9 &&
              std::fabs(pc.l2_min_gain - 0.10) < 1e-9,
              "T22 env parser applies all v7-pregate overrides");
    }

    // T22a: 16-core host with 4 cores externally busy (25%) -> 11 idle cores >= 2 -> STILL ADMITS!
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = 0.25; // 4 cores busy on 16-core host -> 11 idle
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        const auto d = o.observe_pass(1 * kSec, 1, 0.50, &tm);
        CHECK(d.pregate_admitted && d.pregate_tier == MOE_CPU_PREGATE_TIER_L2,
              "T22a 16c@25% busy still admits TIER_L2");
        CHECK(d.avail_idle_cores == 11 && d.active_threads == 11,
              "T22a caps active_threads to avail_idle_cores=11");
        CHECK(o.pregate_cpu_bench_calls() == 1, "T22a calls cpu_bench once on admission");
    }

    // T22b: 16-core host with 15 cores busy (0 idle < 2) -> BLOCKS; recovering to 4 idle -> ADMITS!
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = 15.0 / 16.0; // 15 busy -> 0 idle
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        const auto d_block = o.observe_pass(1 * kSec, 1, 0.50, &tm);
        CHECK(o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT && d_block.pregate_busy_blocked,
              "T22b 0 idle cores blocks admission");
        CHECK(std::strcmp(d_block.decision_reason, "pregate_no_idle_cores") == 0,
              "T22b emits pregate_no_idle_cores reason");
        CHECK(o.pregate_cpu_bench_calls() == 0, "T22b zero cpu_bench while blocked");

        // Recover to 4 idle cores (11 busy, 5 free - 1 reserve = 4 idle).
        tm.ext_cpu_busy    = 11.0 / 16.0;
        tm.ext_cpu_sampled = true;
        const auto d_admit = o.observe_pass(1500 * kMs, 1, 0.50, &tm);
        CHECK(d_admit.pregate_admitted && o.state() == MOE_CPU_ORACLE_WARMUP,
              "T22b recovering to 4 idle cores admits cleanly");
        CHECK(d_admit.avail_idle_cores == 4 && d_admit.active_threads == 4,
              "T22b admitted active_threads dynamically limited to 4");
        CHECK(o.pregate_cpu_bench_calls() == 1 && o.pregate_admits() == 1,
              "T22b runs cpu_bench strictly once after recovery");
    }
}

// T23: Dynamic core scaling & 2-sample debounced no_idle_cores_yield (single-GPU & dual-GPU cohort).
static void test_t23_pregate_dynamic_scaling_and_no_idle_yield() {
    // T23a: Single GPU on 8-core host (pool_threads=7, reserve=1, min_idle=2).
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 25.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(8, 7);
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 8;
        tm.configured_pool_threads = 7;
        tm.ext_cpu_sampled         = true;
        int64_t t = 1 * kSec;
        const auto da = o.observe_pass(t, 1, 0.20, &tm);
        CHECK(da.pregate_admitted && da.active_threads == 7, "T23a admitted at 7 threads");

        moe_cpu_pool_oracle_decision dec{};
        tm.ext_cpu_sampled = false;
        t = drive_pregate_probe_to_decision(o, t, 1000 * 1000LL, 800 * 1000LL, 0.20, tm, dec);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE, "T23a reached STEADY_ACTIVE");

        // Partial host load: 8 cores with 3 busy -> 4 idle cores -> scale down to 4, DO NOT yield!
        tm.ext_cpu_busy    = 3.0 / 8.0;
        tm.ext_cpu_sampled = true;
        t += 500 * kMs;
        const auto d_scale = o.observe_pass(t, 1, 0.20, &tm);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE, "T23a partial busy keeps STEADY_ACTIVE");
        CHECK(d_scale.active_threads_changed && d_scale.active_threads == 4 && o.active_threads() == 4,
              "T23a dynamically scales active_threads down to 4");
        CHECK(o.no_idle_cores_yields() == 0, "T23a zero yields on partial busy");

        // Single 500 ms full-load spike + repeated cached reads -> MUST NOT false-yield!
        tm.ext_cpu_busy    = 0.95;
        tm.ext_cpu_sampled = true;
        t += 500 * kMs;
        const auto d_spike1 = o.observe_pass(t, 1, 0.20, &tm);
        CHECK(!d_spike1.no_idle_cores_yield && o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T23a single 500ms spike does not yield");
        tm.ext_cpu_sampled = false;
        t += 5 * kMs;
        const auto d_cached = o.observe_pass(t, 1, 0.20, &tm);
        CHECK(!d_cached.no_idle_cores_yield && o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T23a repeated cached 0.95 sample does not yield");

        // Recovery clears streak; two consecutive fresh samples < 2 idle cores -> no_idle_cores_yield!
        tm.ext_cpu_busy    = 0.0;
        tm.ext_cpu_sampled = true;
        t += 500 * kMs;
        (void) o.observe_pass(t, 1, 0.20, &tm);
        tm.ext_cpu_busy    = 0.95;
        tm.ext_cpu_sampled = true;
        t += 500 * kMs;
        const auto d_r1 = o.observe_pass(t, 1, 0.20, &tm);
        CHECK(!d_r1.no_idle_cores_yield && o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T23a first sample after recovery does not yield");
        t += 500 * kMs;
        const auto d_yield = o.observe_pass(t, 1, 0.20, &tm);
        CHECK(d_yield.no_idle_cores_yield &&
              std::strcmp(d_yield.decision_reason, "no_idle_cores_yield") == 0 &&
              o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              o.live_pcie_q16() == 65536u &&
              o.active_threads() == 0 &&
              o.no_idle_cores_yields() == 1,
              "T23a 2 consecutive no-idle samples yield cleanly to STEADY_DMA_ONLY");

        // Hysteresis: avail_idle_cores == 2 (min_idle_cores, < min_idle+1=3) stays blocked!
        tm.ext_cpu_busy    = 5.0 / 8.0; // 3 free - 1 reserve = 2 idle
        tm.ext_cpu_sampled = true;
        t += 500 * kMs;
        (void) o.observe_pass(t, 1, 0.20, &tm);
        CHECK(o.no_idle_yield_blocked() && o.would_suppress_reprobe_cpu(0.20),
              "T23a hysteresis blocks reprobe at avail_idle_cores=2 (<3)");

        // Recovery to avail_idle_cores == 3 (min_idle+1) clears hysteresis block!
        tm.ext_cpu_busy    = 4.0 / 8.0; // 4 free - 1 reserve = 3 idle
        tm.ext_cpu_sampled = true;
        t += 500 * kMs;
        (void) o.observe_pass(t, 1, 0.20, &tm);
        CHECK(!o.no_idle_yield_blocked() && !o.would_suppress_reprobe_cpu(0.20),
              "T23a recovery to avail_idle_cores=3 clears hysteresis block");
    }

    // T23b: Dual-GPU cohort synchronized no_idle_cores_yield.
    {
        moe_cpu_pool_cohort_coordinator<16> coord;
        coord.reset();
        coord.set_liveness_timeout_ns(2 * kSec);
        int64_t t = 1 * kSec;
        coord.register_dev(0, t);
        coord.register_dev(1, t);
        coord.set_pregate_dormant(0, true);
        coord.set_pregate_dormant(1, true);

        const auto p = make_pregate_params();
        moe_cpu_pool_wallstep_oracle o0, o1;
        o0.configure(true, 0.25, 4, 25.0, 24.0, p, 2);
        o1.configure(true, 0.25, 4, 25.0, 24.0, p, 2);
        o0.set_pregate_host_budget(8, 7);
        o1.set_pregate_host_budget(8, 7);

        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 8;
        tm.configured_pool_threads = 7;
        tm.ext_cpu_sampled         = true;

        const auto a0 = o0.observe_pass_coordinated(t, 1, 0.20, 0, &coord, &tm);
        const auto a1 = o1.commit_cohort_transition(t, 1, &coord, 0.20, &tm);
        CHECK(a0.pregate_admitted && a1.pregate_admitted &&
              o0.state() == MOE_CPU_ORACLE_WARMUP && o1.state() == MOE_CPU_ORACLE_WARMUP,
              "T23b dual-GPU cohort pregate_admit synchronizes both GPUs");

        // Drive both GPUs through WARMUP -> CLEAN_DMA_BASE -> PROBE_CPU -> CONFIRM_DMA -> STEADY_ACTIVE.
        tm.ext_cpu_sampled = false;
        for (int i = 0; i < 3000; ++i) {
            if (o0.state() == MOE_CPU_ORACLE_STEADY_ACTIVE && o1.state() == MOE_CPU_ORACLE_STEADY_ACTIVE) {
                break;
            }
            const bool cpu_phase = (o0.state() == MOE_CPU_ORACLE_PROBE_CPU || o1.state() == MOE_CPU_ORACLE_PROBE_CPU);
            t += cpu_phase ? 800 * 1000LL : 1000 * 1000LL;
            const auto d0 = o0.observe_pass_coordinated(t, 1, 0.20, 0, &coord, &tm);
            if ((d0.cohort_release_mask | d0.cohort_verdict_mask) & (1u << 1)) {
                (void) o1.commit_cohort_transition(t, 1, &coord, 0.20);
            }
            const auto d1 = o1.observe_pass_coordinated(t, 1, 0.20, 1, &coord, &tm);
            if ((d1.cohort_release_mask | d1.cohort_verdict_mask) & (1u << 0)) {
                (void) o0.commit_cohort_transition(t, 1, &coord, 0.20);
            }
        }
        CHECK(o0.state() == MOE_CPU_ORACLE_STEADY_ACTIVE && o1.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T23b dual-GPU cohort reached STEADY_ACTIVE");

        // Two consecutive full-load samples on dev0 -> cohort-synchronized yield on BOTH GPUs!
        tm.ext_cpu_busy    = 0.95;
        tm.ext_cpu_sampled = true;
        t += 500 * kMs;
        (void) o0.observe_pass_coordinated(t, 1, 0.20, 0, &coord, &tm);
        CHECK(o0.state() == MOE_CPU_ORACLE_STEADY_ACTIVE && o1.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T23b single spike does not yield either GPU");
        t += 500 * kMs;
        const auto y0 = o0.observe_pass_coordinated(t, 1, 0.20, 0, &coord, &tm);
        moe_cpu_pool_oracle_decision y1{};
        if (y0.cohort_verdict_mask & (1u << 1)) {
            y1 = o1.commit_cohort_transition(t, 1, &coord, 0.20);
        }
        CHECK(y0.no_idle_cores_yield && y1.no_idle_cores_yield &&
              std::strcmp(y0.decision_reason, "no_idle_cores_yield") == 0 &&
              std::strcmp(y1.decision_reason, "peer_no_idle_cores_yield") == 0 &&
              o0.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              o1.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              o0.no_idle_cores_yields() == 1 && o1.no_idle_cores_yields() == 1 &&
              o0.active_threads() == 0 && o1.active_threads() == 0,
              "T23b 2-sample exhaustion yields dual-GPU cohort synchronously");
    }
}

// T24: Gain-per-core hurdle:
//   - TIER_L2 (min_gain=0.05): +3% gain stands down (insufficient_gain_for_cpu_tax), +18% activates!
//   - TIER_L3 (min_gain=0.03): admits at 2 GiB (100 MiB/tok x 21 tok), +5% activates, +1% stands down!
static void test_t24_pregate_gain_per_core_hurdle() {
    auto run_arm = [](bool is_l3, int64_t cpu_step_ns, moe_cpu_pool_oracle_state & end_st,
                      moe_cpu_pool_oracle_decision & dec_out) {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 25.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        moe_cpu_pool_pregate_telemetry tm{};
        if (is_l3) {
            tm.l3_mib_per_tok  = 100.0;
            tm.cum_l3_cold_mib = 2100.0;
        } else {
            tm.l2_mib_per_tok  = 200.0;
            tm.cum_l2_cold_mib = 26000.0;
        }
        tm.est_decode_tokens       = is_l3 ? 21 : 130;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        int64_t t = 1 * kSec;
        const auto da = o.observe_pass(t, 1, 0.20, &tm);
        CHECK(da.pregate_admitted &&
              da.pregate_tier == (is_l3 ? MOE_CPU_PREGATE_TIER_L3 : MOE_CPU_PREGATE_TIER_L2),
              is_l3 ? "T24 L3 arm admitted" : "T24 L2 arm admitted");
        tm.ext_cpu_sampled = false;
        (void) drive_pregate_probe_to_decision(o, t, 1000 * 1000LL, cpu_step_ns, 0.20, tm, dec_out);
        end_st = o.state();
    };

    moe_cpu_pool_oracle_state st{};
    moe_cpu_pool_oracle_decision dec{};

    // L2 +3% (970 us vs 1000 us -> ratio 0.97 > 0.95) -> stands down with insufficient_gain_for_cpu_tax.
    run_arm(false, 970 * 1000LL, st, dec);
    CHECK(st == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
          dec.insufficient_gain_standdown &&
          std::strcmp(dec.decision_reason, "insufficient_gain_for_cpu_tax") == 0,
          "T24 L2 +3% gain stands down with insufficient_gain_for_cpu_tax");

    // L2 +18% (820 us vs 1000 us -> ratio 0.82 <= 0.95) -> activates STEADY_ACTIVE.
    run_arm(false, 820 * 1000LL, st, dec);
    CHECK(st == MOE_CPU_ORACLE_STEADY_ACTIVE, "T24 L2 +18% gain activates STEADY_ACTIVE");

    // L3 +5% (950 us vs 1000 us -> ratio 0.95 <= 0.97) -> activates STEADY_ACTIVE.
    run_arm(true, 950 * 1000LL, st, dec);
    CHECK(st == MOE_CPU_ORACLE_STEADY_ACTIVE, "T24 L3 +5% gain activates STEADY_ACTIVE");

    // L3 +1% (990 us vs 1000 us -> ratio 0.99 > 0.97) -> stands down with insufficient_gain_for_cpu_tax.
    run_arm(true, 990 * 1000LL, st, dec);
    CHECK(st == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
          dec.insufficient_gain_standdown &&
          std::strcmp(dec.decision_reason, "insufficient_gain_for_cpu_tax") == 0,
          "T24 L3 +1% gain stands down with insufficient_gain_for_cpu_tax");
}

// T25: MOE_CPU_PREGATE_DISABLE=1 (pregate.enabled == false) preserves exact immediate v6-r3 behavior.
static void test_t25_pregate_disable_preserves_v6_r3() {
    const auto pc = moe_cpu_pool_parse_pregate_config(
            "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(!pc.enabled, "T25 MOE_CPU_PREGATE_DISABLE=1 sets pregate.enabled=false");

    moe_cpu_pool_oracle_params p{};
    p.pregate = pc;
    moe_cpu_pool_wallstep_oracle o;
    o.configure(true, 0.25, 4, 25.0, 24.0, p, 1);
    CHECK(o.state() == MOE_CPU_ORACLE_WARMUP, "T25 disabled pregate starts immediately in WARMUP");

    // Single-GPU v6-r3 activates at 965 us vs 1000 us (+3.5% >= +3.0% v6 win_ratio=0.97) without L2 5% hurdle.
    int64_t t = 1 * kSec;
    moe_cpu_pool_pregate_telemetry tm{};
    moe_cpu_pool_oracle_decision dec{};
    (void) drive_pregate_probe_to_decision(o, t, 1000 * 1000LL, 965 * 1000LL, 0.20, tm, dec);
    CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE, "T25 v6-r3 single-GPU +3.5% activates when pregate disabled");
}

// T26: Negative-control verification for --falsify (RC=1 under -DNDEBUG).
static void test_t26_pregate_falsify_invariant(bool falsify) {
    moe_cpu_pool_wallstep_oracle o;
    o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
    o.set_pregate_host_budget(16, 12);
    moe_cpu_pool_pregate_telemetry tm{};
    tm.l2_mib_per_tok          = 200.0;
    tm.cum_l2_cold_mib         = 26000.0;
    tm.est_decode_tokens       = 130;
    tm.ext_cpu_busy            = 15.0 / 16.0; // 0 idle cores -> must block
    tm.total_cores             = 16;
    tm.configured_pool_threads = 12;
    tm.ext_cpu_sampled         = true;
    const auto d = o.observe_pass(1 * kSec, 1, 0.50, &tm);
    CHECK(!d.pregate_admitted && o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT,
          "T26 pregate blocks admission when 0 idle cores remain");
    if (falsify) {
        CHECK(d.pregate_admitted, "T26 intentional --falsify pregate bypass negative control");
    }
}

// T27: Fix A - Marginal positive gain allows VERDICT_BACKOFF (0.10 -> 0.55) and uses graduated
// cooldowns (10 s -> 30 s -> 60 s), while true regressions (ratio >= 1.0) keep 60 s / 120 s.
static void test_t27_pregate_marginal_backoff_and_cooldown(bool falsify_t27) {
    auto admit_l2 = [](moe_cpu_pool_wallstep_oracle & o, int64_t t_ns,
                       moe_cpu_pool_pregate_telemetry & tm, double hit_rate = 0.20) {
        o.configure(true, 0.10, 4, 25.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        tm = {};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        const auto d = o.observe_pass(t_ns, 1, hit_rate, &tm);
        CHECK(d.pregate_admitted && d.pregate_tier == MOE_CPU_PREGATE_TIER_L2, "T27 admits TIER_L2");
        tm.ext_cpu_sampled = false;
    };

    // T27a: First marginal probe (970 us vs 1000 us -> ratio 0.97 in (0.95, 1.0)) triggers
    // probe_backoff_retry (0.10 -> 0.55); winning backoff (930 us) activates STEADY_ACTIVE!
    {
        moe_cpu_pool_wallstep_oracle o;
        moe_cpu_pool_pregate_telemetry tm{};
        int64_t t = 1 * kSec;
        admit_l2(o, t, tm);
        bool saw_backoff = false;
        double bo_frac = 0.0;
        for (int i = 0; i < 2500 && o.state() != MOE_CPU_ORACLE_PROBE_CPU; ++i) {
            t += 1000 * 1000LL;
            (void) o.observe_pass(t, 1, 0.20, &tm);
        }
        CHECK(o.state() == MOE_CPU_ORACLE_PROBE_CPU, "T27a reached PROBE_CPU");
        for (int i = 0; i < 2500 && o.state() == MOE_CPU_ORACLE_PROBE_CPU; ++i) {
            t += (saw_backoff ? 930 : 970) * 1000LL;
            const auto d = o.observe_pass(t, 1, 0.20, &tm);
            if (d.is_backoff && std::strcmp(d.decision_reason, "probe_backoff_retry") == 0) {
                saw_backoff = true;
                bo_frac = o.cand_pcie_frac();
            }
        }
        for (int i = 0; i < 2500 && o.state() == MOE_CPU_ORACLE_CONFIRM_DMA; ++i) {
            t += 1000 * 1000LL;
            (void) o.observe_pass(t, 1, 0.20, &tm);
        }
        CHECK(saw_backoff && std::fabs(bo_frac - 0.55) < 1e-6,
              "T27a marginal positive gain emits probe_backoff_retry (0.10 -> 0.55)");
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE,
              "T27a winning backoff retry activates STEADY_ACTIVE");
        if (falsify_t27) {
            CHECK(!saw_backoff, "T27 intentional --falsify-t27 negative control");
        }
    }

    // Helper: advance STEADY_DMA_ONLY by target_us with 1 ms passes and return whether it entered REPROBE_CPU.
    auto advance_dma_only = [](moe_cpu_pool_wallstep_oracle & o, int64_t & t_ns, int64_t dur_us,
                               const moe_cpu_pool_pregate_telemetry & tm) -> bool {
        const int64_t step_ns = 1000 * 1000LL;
        const int64_t n = dur_us / 1000LL;
        for (int64_t i = 0; i < n; ++i) {
            t_ns += step_ns;
            (void) o.observe_pass(t_ns, 1, 0.20, &tm);
            if (o.state() == MOE_CPU_ORACLE_REPROBE_CPU) {
                return true;
            }
        }
        return false;
    };

    // T27b: Persistent marginal gain (970 us) -> 1st cd=10 s, 2nd cd=30 s, 3rd cd=60 s.
    {
        moe_cpu_pool_wallstep_oracle o;
        moe_cpu_pool_pregate_telemetry tm{};
        int64_t t = 1 * kSec;
        admit_l2(o, t, tm);
        moe_cpu_pool_oracle_decision dec{};
        t = drive_pregate_probe_to_decision(o, t, 1000 * 1000LL, 970 * 1000LL, 0.20, tm, dec);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              dec.insufficient_gain_standdown &&
              dec.active_threads == 0 && o.active_threads() == 0,
              "T27b 1st marginal standdown zeroes active_threads");

        // 1st cooldown: 10 s (must NOT enter before 9 s, MUST enter by 11 s).
        CHECK(!advance_dma_only(o, t, 9 * 1000000LL, tm), "T27b 1st marginal cooldown holds at 9s");
        CHECK(advance_dma_only(o, t, 2 * 1000000LL, tm), "T27b 1st marginal cooldown reprobes by 11s (10s cd)");
        CHECK(o.active_threads() == 12, "T27b reprobe restores active_threads=12");

        // Complete 2nd marginal reprobe -> 30 s cooldown.
        for (int i = 0; i < 2500 && o.state() == MOE_CPU_ORACLE_REPROBE_CPU; ++i) {
            t += 970 * 1000LL;
            dec = o.observe_pass(t, 1, 0.20, &tm);
        }
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && dec.insufficient_gain_standdown &&
              o.active_threads() == 0, "T27b 2nd marginal standdown returns to STEADY_DMA_ONLY");
        CHECK(!advance_dma_only(o, t, 28 * 1000000LL, tm), "T27b 2nd marginal cooldown holds at 28s");
        CHECK(advance_dma_only(o, t, 3 * 1000000LL, tm), "T27b 2nd marginal cooldown reprobes by 31s (30s cd)");

        // Complete 3rd marginal reprobe -> 60 s cooldown.
        for (int i = 0; i < 2500 && o.state() == MOE_CPU_ORACLE_REPROBE_CPU; ++i) {
            t += 970 * 1000LL;
            dec = o.observe_pass(t, 1, 0.20, &tm);
        }
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && dec.insufficient_gain_standdown,
              "T27b 3rd marginal standdown returns to STEADY_DMA_ONLY");
        CHECK(!advance_dma_only(o, t, 55 * 1000000LL, tm), "T27b 3rd marginal cooldown holds at 55s");
        CHECK(advance_dma_only(o, t, 6 * 1000000LL, tm), "T27b 3rd marginal cooldown reprobes by 61s (60s cd)");
    }

    // T27c: True regressions (ratio >= 1.0) keep 60 s (mild loss) / 120 s (clear loss) cooldowns.
    {
        moe_cpu_pool_wallstep_oracle o;
        moe_cpu_pool_pregate_telemetry tm{};
        int64_t t = 1 * kSec;
        admit_l2(o, t, tm);
        moe_cpu_pool_oracle_decision dec{};
        t = drive_pregate_probe_to_decision(o, t, 1000 * 1000LL, 1025 * 1000LL, 0.20, tm, dec);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && !dec.insufficient_gain_standdown,
              "T27c mild regression (1.025) stands down as probe_dma_win");
        CHECK(!advance_dma_only(o, t, 55 * 1000000LL, tm), "T27c mild regression keeps 60s cooldown (holds at 55s)");
        CHECK(advance_dma_only(o, t, 6 * 1000000LL, tm), "T27c mild regression reprobes by 61s");
    }
    {
        moe_cpu_pool_wallstep_oracle o;
        moe_cpu_pool_pregate_telemetry tm{};
        int64_t t = 1 * kSec;
        admit_l2(o, t, tm);
        moe_cpu_pool_oracle_decision dec{};
        t = drive_pregate_probe_to_decision(o, t, 1000 * 1000LL, 1150 * 1000LL, 0.20, tm, dec);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && !dec.insufficient_gain_standdown,
              "T27c clear regression (1.15) stands down as probe_dma_win");
        CHECK(!advance_dma_only(o, t, 115 * 1000000LL, tm), "T27c clear regression keeps 120s cooldown (holds at 115s)");
        CHECK(advance_dma_only(o, t, 6 * 1000000LL, tm), "T27c clear regression reprobes by 121s");
    }
}

// T28: Fix B & D - recent_hit_rate >= 95% blocks L2 admission while allowing L3 admission;
// stand_down_high_hit zeroes active_threads and subsequent reprobe restores it.
static void test_t28_pregate_high_hit_l2_guard_and_thread_telemetry(bool falsify_t28) {
    // T28a: L2 traffic above hurdle at 95.02% hit rate -> blocked (stays PREGATE_DORMANT, 0 bench).
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 80.0;
        tm.cum_l2_cold_mib         = 32000.0;
        tm.est_decode_tokens       = 400;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        const auto d = o.observe_pass(1 * kSec, 1, 0.9502, &tm);
        CHECK(!d.pregate_admitted &&
              o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT &&
              o.pregate_cpu_bench_calls() == 0 &&
              o.active_threads() == 0,
              "T28a high-hit (>=95%) blocks TIER_L2 pregate admission");
        if (falsify_t28) {
            CHECK(d.pregate_admitted, "T28 intentional --falsify-t28 negative control");
        }
    }

    // T28b: Same 95.02% hit rate with L3 overflow -> STILL admits TIER_L3!
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l3_mib_per_tok          = 100.0;
        tm.cum_l3_cold_mib         = 3000.0;
        tm.est_decode_tokens       = 30;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        const auto d = o.observe_pass(1 * kSec, 1, 0.9502, &tm);
        CHECK(d.pregate_admitted && d.pregate_tier == MOE_CPU_PREGATE_TIER_L3,
              "T28b high-hit (>=95%) still allows TIER_L3 admission");
    }

    // T28c: stand_down_high_hit zeroes active_threads; reprobe restores to avail_idle_cores (10).
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 25.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        int64_t t = 1 * kSec;
        const auto da = o.observe_pass(t, 1, 0.20, &tm);
        CHECK(da.pregate_admitted && da.active_threads == 12, "T28c admitted with active_threads=12");
        tm.ext_cpu_sampled = false;
        moe_cpu_pool_oracle_decision dec{};
        t = drive_pregate_probe_to_decision(o, t, 1000 * 1000LL, 800 * 1000LL, 0.20, tm, dec);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE && o.active_threads() == 12,
              "T28c reached STEADY_ACTIVE with active_threads=12");

        // Trigger high_hit_standdown -> active_threads must become 0!
        t += 1000 * 1000LL;
        const auto d_sd = o.observe_pass(t, 1, 0.96, &tm);
        CHECK(d_sd.high_hit_standdown &&
              o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              d_sd.active_threads == 0 && o.active_threads() == 0 &&
              d_sd.active_threads_changed,
              "T28c stand_down_high_hit zeroes active_threads and signals change");

        // Drop hit rate to 0.20 and report 5/16 busy (10 idle cores) -> reprobe restores active_threads=10!
        tm.ext_cpu_busy    = 5.0 / 16.0;
        tm.ext_cpu_sampled = true;
        t += 1000 * 1000LL;
        (void) o.observe_pass(t, 1, 0.20, &tm);
        tm.ext_cpu_sampled = false;
        bool entered_reprobe = false;
        moe_cpu_pool_oracle_decision d_rp{};
        for (int i = 0; i < 32000; ++i) {
            t += 1000 * 1000LL;
            d_rp = o.observe_pass(t, 1, 0.20, &tm);
            if (o.state() == MOE_CPU_ORACLE_REPROBE_CPU) {
                entered_reprobe = true;
                break;
            }
        }
        CHECK(entered_reprobe &&
              d_rp.active_threads == 10 && o.active_threads() == 10 &&
              d_rp.active_threads_changed,
              "T28c REPROBE_CPU restores active_threads to avail_idle_cores=10");
    }
}

// T29: Elastic window (Page CUSUM excess energy integrator) properties:
//   (1) Spike immunity: 64 tok @ 65 MiB/tok and 32 tok @ 90 MiB/tok inside 40 MiB/tok background
//       never admit and drain cleanly back to 0.0.
//   (2) Heavy-overflow fast shrink: 234 MiB/tok L2 and 250 MiB/tok L3 admit with zero extra lag.
//   (3) Zero-debt lower clamp: after 1000 tok @ 20 MiB/tok, jumping to 200 MiB/tok admits in 31 tok.
//   (4) Upper clamp 2*H finite drain: busy-core clamped excess drains to 0.0 within 128 cool tok.
//   Also verifies env parsing for l3/l2 excess trigger MiB overrides.
static void test_t29_pregate_elastic_cusum_window(bool falsify_t29) {
    // Env parser check
    {
        const auto pc = moe_cpu_pool_parse_pregate_config(
                "0", "1", "2", "16.0", "2048.0", "0.03", "64.0", "24576.0", "0.05", "1536.0", "6144.0");
        CHECK(std::fabs(pc.l3_excess_trigger_mib - 1536.0) < 1e-9 &&
              std::fabs(pc.l2_excess_trigger_mib - 6144.0) < 1e-9,
              "T29 env parser applies l3/l2 excess trigger overrides");
    }

    // (1) Spike immunity
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        int64_t tok = 0;
        double cum_l2 = 0.0;
        auto step_rate = [&](int n, double rate_mib) {
            for (int i = 0; i < n; ++i) {
                ++tok;
                cum_l2 += rate_mib;
                t += 5 * kMs;
                moe_cpu_pool_pregate_telemetry tm{};
                tm.l2_mib_per_tok          = rate_mib;
                tm.cum_l2_cold_mib         = cum_l2;
                tm.est_decode_tokens       = tok;
                tm.ext_cpu_busy            = 0.0;
                tm.total_cores             = 16;
                tm.configured_pool_threads = 12;
                tm.ext_cpu_sampled         = (tok == 1);
                (void) o.observe_pass(t, 1, 0.90, &tm);
            }
        };
        step_rate(200, 40.0);
        step_rate(64, 65.0);
        CHECK(std::fabs(o.pregate_l2_excess_mib() - 64.0) < 1e-6,
              "T29(1) 64-tok @ 65 MiB/tok accumulates only 64 MiB excess");
        step_rate(10, 40.0);
        CHECK(o.pregate_l2_excess_mib() == 0.0,
              "T29(1) 65 MiB/tok spike drains back to 0.0 after 10 background tok");
        step_rate(400, 40.0); // cum_l2 = 28160 > 24576
        step_rate(32, 90.0);
        CHECK(std::fabs(o.pregate_l2_excess_mib() - 832.0) < 1e-6,
              "T29(1) 32-tok @ 90 MiB/tok accumulates only 832 MiB excess");
        step_rate(40, 40.0);
        CHECK(o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT &&
              o.pregate_admits() == 0 &&
              o.pregate_l2_excess_mib() == 0.0,
              "T29(1) both transient spikes never admit and drain back to 0.0");
        if (falsify_t29) {
            CHECK(o.pregate_admits() > 0, "T29 intentional --falsify-t29 negative control");
        }
    }

    // (2) Heavy-overflow fast shrink (L2 234 MiB/tok and L3 250 MiB/tok)
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        int admit_tok = -1;
        for (int tok = 1; tok <= 200; ++tok) {
            t += 10 * kMs;
            moe_cpu_pool_pregate_telemetry tm{};
            tm.l2_mib_per_tok          = 234.0;
            tm.cum_l2_cold_mib         = 234.0 * (double) tok;
            tm.est_decode_tokens       = tok;
            tm.ext_cpu_busy            = 0.0;
            tm.total_cores             = 16;
            tm.configured_pool_threads = 12;
            tm.ext_cpu_sampled         = (tok == 1);
            const auto d = o.observe_pass(t, 1, 0.20, &tm);
            if (d.pregate_admitted) {
                admit_tok = tok;
                break;
            }
        }
        CHECK(admit_tok == 106, "T29(2) L2 234 MiB/tok admits immediately at tok=106 (cum>=24576)");
    }
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        int admit_tok = -1;
        for (int tok = 1; tok <= 50; ++tok) {
            t += 10 * kMs;
            moe_cpu_pool_pregate_telemetry tm{};
            tm.l3_mib_per_tok          = 250.0;
            tm.cum_l3_cold_mib         = 250.0 * (double) tok;
            tm.est_decode_tokens       = tok;
            tm.ext_cpu_busy            = 0.0;
            tm.total_cores             = 16;
            tm.configured_pool_threads = 12;
            tm.ext_cpu_sampled         = (tok == 1);
            const auto d = o.observe_pass(t, 1, 0.20, &tm);
            if (d.pregate_admitted) {
                admit_tok = tok;
                break;
            }
        }
        CHECK(admit_tok == 9, "T29(2) L3 250 MiB/tok admits immediately at tok=9 (cum>=2048)");
    }

    // (3) Zero-debt lower clamp: 1000 tok @ 20 MiB/tok -> jump to 200 MiB/tok admits at burst tok=31.
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        int64_t tok = 0;
        double cum_l2 = 0.0;
        for (int i = 0; i < 1000; ++i) {
            ++tok;
            cum_l2 += 20.0;
            t += 5 * kMs;
            moe_cpu_pool_pregate_telemetry tm{};
            tm.l2_mib_per_tok          = 20.0;
            tm.cum_l2_cold_mib         = cum_l2;
            tm.est_decode_tokens       = tok;
            tm.ext_cpu_busy            = 0.0;
            tm.total_cores             = 16;
            tm.configured_pool_threads = 12;
            tm.ext_cpu_sampled         = (tok == 1);
            (void) o.observe_pass(t, 1, 0.85, &tm);
        }
        CHECK(o.pregate_l2_excess_mib() == 0.0 && o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT,
              "T29(3) 1000 quiet tok leave zero negative debt");
        int burst_tok = -1;
        for (int i = 1; i <= 60; ++i) {
            ++tok;
            cum_l2 += 200.0;
            t += 5 * kMs;
            moe_cpu_pool_pregate_telemetry tm{};
            tm.l2_mib_per_tok          = 200.0;
            tm.cum_l2_cold_mib         = cum_l2;
            tm.est_decode_tokens       = tok;
            tm.ext_cpu_busy            = 0.0;
            tm.total_cores             = 16;
            tm.configured_pool_threads = 12;
            const auto d = o.observe_pass(t, 1, 0.50, &tm);
            if (d.pregate_admitted) {
                burst_tok = i;
                break;
            }
        }
        CHECK(burst_tok == 31, "T29(3) regime shift to 200 MiB/tok admits in exactly 31 tok");
    }

    // (4) Upper clamp 2*H finite drain after busy-core block.
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        int64_t tok = 0;
        double cum_l2 = 0.0;
        for (int i = 0; i < 200; ++i) {
            ++tok;
            cum_l2 += 200.0;
            t += 5 * kMs;
            moe_cpu_pool_pregate_telemetry tm{};
            tm.l2_mib_per_tok          = 200.0;
            tm.cum_l2_cold_mib         = cum_l2;
            tm.est_decode_tokens       = tok;
            tm.ext_cpu_busy            = 15.0 / 16.0; // 0 idle -> blocked
            tm.total_cores             = 16;
            tm.configured_pool_threads = 12;
            tm.ext_cpu_sampled         = (i == 0);
            (void) o.observe_pass(t, 1, 0.50, &tm);
        }
        CHECK(std::fabs(o.pregate_l2_excess_mib() - 8192.0) < 1e-6 &&
              o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT,
              "T29(4) excess clamps at 2*H=8192 MiB while blocked by busy cores");
        for (int i = 0; i < 128; ++i) {
            ++tok;
            t += 5 * kMs;
            moe_cpu_pool_pregate_telemetry tm{};
            tm.l2_mib_per_tok          = 0.0;
            tm.cum_l2_cold_mib         = cum_l2;
            tm.est_decode_tokens       = tok;
            tm.ext_cpu_busy            = 15.0 / 16.0;
            tm.total_cores             = 16;
            tm.configured_pool_threads = 12;
            (void) o.observe_pass(t, 1, 0.50, &tm);
        }
        CHECK(o.pregate_l2_excess_mib() == 0.0,
              "T29(4) 2*H=8192 MiB drains completely to 0.0 within 128 cool tok");
        // Release busy cores now -> must NOT admit stale debt!
        ++tok;
        t += 5 * kMs;
        moe_cpu_pool_pregate_telemetry tm_rel{};
        tm_rel.l2_mib_per_tok          = 0.0;
        tm_rel.cum_l2_cold_mib         = cum_l2;
        tm_rel.est_decode_tokens       = tok;
        tm_rel.ext_cpu_busy            = 0.0;
        tm_rel.total_cores             = 16;
        tm_rel.configured_pool_threads = 12;
        tm_rel.ext_cpu_sampled         = true;
        const auto d_rel = o.observe_pass(t, 1, 0.50, &tm_rel);
        CHECK(!d_rel.pregate_admitted && o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT,
              "T29(4) releasing busy cores after drain does not admit stale debt");
    }
}

// T30: P2-1 - Multi-token routing accounts real `n_tok`, isolates short prefill batches,
// and closes the `est_decode_tokens == 0` rate-fallback bypass.
static void test_t30_p2_1_multitoken_and_prefill_isolation(bool falsify_p2_1) {
    constexpr int64_t kMiB = 1024LL * 1024LL;
    auto run_seq = [&](int64_t n_tok, int64_t n_ovf, int64_t total_real_tok,
                       int64_t l2_mib_per_real_tok, int64_t l3_mib_per_real_tok,
                       bool simulate_old_plus1_bug,
                       int64_t * admit_real_tok_out,
                       int64_t * admit_batch_out,
                       double *  final_l2_exc_out,
                       double *  final_l3_exc_out,
                       double *  cum_l2_mib_out,
                       double *  cum_l3_mib_out) -> bool {
        moe_cpu_pool_pregate_traffic_state ts{};
        ts.n_ovf_tables    = n_ovf;
        ts.max_decode_rows = 4;
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        int64_t real_tok_done = 0;
        int64_t batch_idx = 0;
        bool admitted = false;
        const int64_t obs_tok_step = simulate_old_plus1_bug ? 1 : n_tok;
        const int64_t l2_per_table_batch = (l2_mib_per_real_tok * n_tok * kMiB) / n_ovf;
        const int64_t l3_per_table_batch = (l3_mib_per_real_tok * n_tok * kMiB) / n_ovf;
        while (real_tok_done < total_real_tok) {
            ++batch_idx;
            real_tok_done += n_tok;
            for (int64_t tb = 0; tb < n_ovf; ++tb) {
                (void) moe_cpu_pool_pregate_observe_batch(
                        ts, obs_tok_step, 0, l2_per_table_batch, l3_per_table_batch);
            }
            moe_cpu_pool_pregate_telemetry tm{};
            moe_cpu_pool_pregate_snapshot(
                    ts, tm.l2_mib_per_tok, tm.l3_mib_per_tok,
                    tm.cum_l2_cold_mib, tm.cum_l3_cold_mib, tm.est_decode_tokens);
            tm.ext_cpu_busy            = 0.0;
            tm.total_cores             = 16;
            tm.configured_pool_threads = 12;
            tm.ext_cpu_sampled         = (batch_idx == 1);
            t += 5 * kMs;
            const auto d = o.observe_pass(t, (int) n_tok, 0.20, &tm);
            if (d.pregate_admitted && !admitted) {
                admitted = true;
                if (admit_real_tok_out) { *admit_real_tok_out = real_tok_done; }
                if (admit_batch_out)    { *admit_batch_out = batch_idx; }
                if (final_l2_exc_out)   { *final_l2_exc_out = o.pregate_l2_excess_mib(); }
                if (final_l3_exc_out)   { *final_l3_exc_out = o.pregate_l3_excess_mib(); }
                if (cum_l2_mib_out)     { *cum_l2_mib_out = tm.cum_l2_cold_mib; }
                if (cum_l3_mib_out)     { *cum_l3_mib_out = tm.cum_l3_cold_mib; }
                return true;
            }
        }
        double dl2 = 0.0, dl3 = 0.0, cl2 = 0.0, cl3 = 0.0;
        int64_t et = 0;
        moe_cpu_pool_pregate_snapshot(ts, dl2, dl3, cl2, cl3, et);
        if (final_l2_exc_out) { *final_l2_exc_out = o.pregate_l2_excess_mib(); }
        if (final_l3_exc_out) { *final_l3_exc_out = o.pregate_l3_excess_mib(); }
        if (cum_l2_mib_out)   { *cum_l2_mib_out = cl2; }
        if (cum_l3_mib_out)   { *cum_l3_mib_out = cl3; }
        return false;
    };

    // (1) Same low-traffic L3 sequence (14 MiB/real-tok < 16 MiB/tok hurdle) across 1, 2, 4-token batches.
    for (int64_t nt : { (int64_t) 1, (int64_t) 2, (int64_t) 4 }) {
        double exc2 = -1.0, exc3 = -1.0, cl2 = 0.0, cl3 = 0.0;
        const bool adm = run_seq(nt, 1, 256, 0, 14, false, nullptr, nullptr, &exc2, &exc3, &cl2, &cl3);
        CHECK(!adm && exc3 == 0.0 && exc2 == 0.0 && std::fabs(cl3 - 14.0 * 256.0) < 1e-6,
              "T30(1) low L3 (14 MiB/tok) stays dormant with 0 excess across 1/2/4-tok batches");
    }

    // (2) Same low-traffic L2 sequence (60 MiB/real-tok < 64 MiB/tok hurdle) across 1, 2, 4-token batches.
    for (int64_t nt : { (int64_t) 1, (int64_t) 2, (int64_t) 4 }) {
        double exc2 = -1.0, exc3 = -1.0, cl2 = 0.0, cl3 = 0.0;
        const bool adm = run_seq(nt, 1, 512, 60, 0, false, nullptr, nullptr, &exc2, &exc3, &cl2, &cl3);
        CHECK(!adm && exc2 == 0.0 && exc3 == 0.0 && std::fabs(cl2 - 60.0 * 512.0) < 1e-6,
              "T30(2) low L2 (60 MiB/tok) stays dormant with 0 excess across 1/2/4-tok batches");
    }

    // (3) Short prefill (n_tok=8 and 16 with huge cold bytes) leaves zero residue for next decode.
    {
        moe_cpu_pool_pregate_traffic_state ts{};
        ts.n_ovf_tables    = 1;
        ts.max_decode_rows = 4;
        const bool ok8  = moe_cpu_pool_pregate_observe_batch(ts, 8,  100, 5000 * kMiB, 5000 * kMiB);
        const bool ok16 = moe_cpu_pool_pregate_observe_batch(ts, 16, 200, 8000 * kMiB, 8000 * kMiB);
        CHECK(!ok8 && !ok16 && ts.obs_calls == 0 && ts.l2_miss_bytes == 0 && ts.l3_miss_bytes == 0 && ts.l3_misses == 0,
              "T30(3) short prefill n_tok=8/16 rejected cleanly with zero residual bytes");
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        bool adm = false;
        for (int i = 1; i <= 200; ++i) {
            (void) moe_cpu_pool_pregate_observe_batch(ts, 1, 0, 40 * kMiB, 14 * kMiB);
            moe_cpu_pool_pregate_telemetry tm{};
            moe_cpu_pool_pregate_snapshot(
                    ts, tm.l2_mib_per_tok, tm.l3_mib_per_tok,
                    tm.cum_l2_cold_mib, tm.cum_l3_cold_mib, tm.est_decode_tokens);
            tm.ext_cpu_busy            = 0.0;
            tm.total_cores             = 16;
            tm.configured_pool_threads = 12;
            tm.ext_cpu_sampled         = (i == 1);
            t += 5 * kMs;
            if (o.observe_pass(t, 1, 0.20, &tm).pregate_admitted) {
                adm = true;
                break;
            }
        }
        CHECK(!adm && o.pregate_l2_excess_mib() == 0.0 && o.pregate_l3_excess_mib() == 0.0 &&
              ts.obs_calls == 200 && ts.l3_miss_bytes == 200LL * 14LL * kMiB,
              "T30(3) decode following short prefill stays dormant with exact decode-only byte counts");
    }

    // (4) Sustained high-pressure positive controls: 1-tok and 2-tok admit at consistent real-token volume.
    {
        int64_t rt1 = 0, rt2 = 0, b1 = 0, b2 = 0;
        const bool a1 = run_seq(1, 1, 64, 0, 256, false, &rt1, &b1, nullptr, nullptr, nullptr, nullptr);
        const bool a2 = run_seq(2, 1, 64, 0, 256, false, &rt2, &b2, nullptr, nullptr, nullptr, nullptr);
        CHECK(a1 && a2 && rt1 == 8 && rt2 == 8 && b1 == 8 && b2 == 4,
              "T30(4) high-pressure L3 (256 MiB/tok) admits 1-tok & 2-tok at identical 8 real tokens");

        int64_t lr1 = 0, lr2 = 0, lb1 = 0, lb2 = 0;
        const bool la1 = run_seq(1, 1, 200, 200, 0, false, &lr1, &lb1, nullptr, nullptr, nullptr, nullptr);
        const bool la2 = run_seq(2, 1, 200, 200, 0, false, &lr2, &lb2, nullptr, nullptr, nullptr, nullptr);
        CHECK(la1 && la2 && lr1 == 123 && lr2 == 124 && lb1 == 123 && lb2 == 62,
              "T30(4) high-pressure L2 (200 MiB/tok) admits 1-tok & 2-tok at consistent real tokens (123 vs 124)");
    }

    // (5) obs < ovf (est_decode_tokens == 0) cannot bypass CUSUM via rate fallback.
    {
        moe_cpu_pool_pregate_traffic_state ts{};
        ts.n_ovf_tables    = 180;
        ts.max_decode_rows = 4;
        for (int i = 0; i < 40; ++i) {
            (void) moe_cpu_pool_pregate_observe_batch(ts, 4, 0, 0, 56 * kMiB); // 160 obs < 180, cum=2240 >= 2048
        }
        moe_cpu_pool_pregate_telemetry tm{};
        moe_cpu_pool_pregate_snapshot(
                ts, tm.l2_mib_per_tok, tm.l3_mib_per_tok,
                tm.cum_l2_cold_mib, tm.cum_l3_cold_mib, tm.est_decode_tokens);
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        const auto d = o.observe_pass(1 * kSec, 4, 0.20, &tm);
        CHECK(tm.est_decode_tokens == 0 && tm.cum_l3_cold_mib >= 2048.0 &&
              !d.pregate_admitted && o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT,
              "T30(5) est_decode_tokens==0 cannot bypass CUSUM even when cum_l3 >= 2048 MiB");
    }

    if (falsify_p2_1) {
        int64_t bad_batch = 0;
        double bad_exc3 = 0.0, bad_cl3 = 0.0;
        const bool bad_adm = run_seq(2, 1, 256, 0, 14, /*simulate_old_plus1_bug=*/true,
                                     nullptr, &bad_batch, nullptr, &bad_exc3, nullptr, &bad_cl3);
        CHECK(!bad_adm, "T30 intentional --falsify-p2-1: old +1 obs mis-admits 2-tok 14 MiB/tok at batch 86");
        std::fprintf(stderr, "FALSIFY_P2_1 bad_adm=%d batch=%lld l3_exc=%.1f cum_l3=%.1f\n",
                     (int) bad_adm, (long long) bad_batch, bad_exc3, bad_cl3);
    }
}

// T31: P2-2 - Cold-start seq=0, zero/1 idle core, peer commit budget gate, and partial-busy bench threads.
static void test_t31_p2_2_cold_start_and_peer_budget(bool falsify_p2_2) {
    // (1) Cold start (ext_cpu_sampled == false, seq=0): local MUST stay dormant.
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = false;
        const auto d = o.observe_pass(1 * kSec, 1, 0.20, &tm);
        CHECK(!d.pregate_admitted &&
              o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT &&
              o.pregate_cpu_bench_calls() == 0 &&
              o.active_threads() == 0 &&
              std::strcmp(d.decision_reason, "pregate_awaiting_cpu_sample") == 0,
              "T31(1) cold-start seq=0 (ext_cpu_sampled=false) blocks local admission");
        if (falsify_p2_2) {
            CHECK(d.pregate_admitted, "T31 intentional --falsify-p2-2 negative control (old seq=0 admitted)");
        }
    }

    // (2) Valid budget 0 and 1 core (< min_idle=2): both local and peer MUST stay dormant.
    for (int busy_cores : { 15, 14 }) { // avail_idle_cores = 16 - 1 - busy = 0 or 1
        moe_cpu_pool_cohort_coordinator<16> coord;
        moe_cpu_pool_wallstep_oracle o0, o1;
        o0.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 2);
        o1.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 2);
        o0.set_pregate_host_budget(16, 12);
        o1.set_pregate_host_budget(16, 12);
        coord.register_dev(0, 1 * kSec);
        coord.register_dev(1, 1 * kSec);
        coord.set_pregate_dormant(0, true);
        coord.set_pregate_dormant(1, true);

        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = (double) busy_cores / 16.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        const auto d0 = o0.observe_pass_coordinated(1 * kSec, 1, 0.20, 0, &coord, &tm);
        CHECK(!d0.pregate_admitted && d0.pregate_busy_blocked &&
              o0.state() == MOE_CPU_ORACLE_PREGATE_DORMANT && o0.pregate_cpu_bench_calls() == 0,
              "T31(2) local blocked at avail_idle_cores=0/1");

        // Force a pending admit onto peer 1 and verify peer refuses with 0/1 idle cores AND without a sample.
        uint32_t rel = 0u;
        (void) coord.request_pregate_admit(0, 1 * kSec, MOE_CPU_PREGATE_TIER_L2, 0.05, &rel);
        const auto p1_nosamp = o1.commit_cohort_transition(1 * kSec, 1, &coord, 0.20, nullptr);
        CHECK(!p1_nosamp.pregate_admitted &&
              o1.state() == MOE_CPU_ORACLE_PREGATE_DORMANT &&
              coord.has_pregate_admit(1) &&
              std::strcmp(p1_nosamp.decision_reason, "pregate_awaiting_cpu_sample") == 0,
              "T31(2) peer without valid OS sample holds pending admit and stays dormant");

        const auto p1_busy = o1.commit_cohort_transition(1 * kSec, 1, &coord, 0.20, &tm);
        CHECK(!p1_busy.pregate_admitted && p1_busy.pregate_busy_blocked &&
              o1.state() == MOE_CPU_ORACLE_PREGATE_DORMANT &&
              !coord.has_pregate_admit(1) &&
              o1.pregate_cpu_bench_calls() == 0,
              "T31(2) peer with avail_idle_cores=0/1 rejects admit and stays dormant");
    }

    // (3) Partial-busy valid admission (cfg_t=12, avail_idle_cores=2 or 3) -> active_threads == 2/3, never 12.
    for (int want_idle : { 2, 3 }) {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        const int busy_cores = 16 - 1 - want_idle;
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = (double) busy_cores / 16.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        const auto d = o.observe_pass(1 * kSec, 1, 0.20, &tm);
        CHECK(d.pregate_admitted && d.avail_idle_cores == want_idle &&
              d.active_threads == want_idle && o.active_threads() == want_idle,
              "T31(3) partial-busy valid admission clamps active_threads to avail_idle_cores (2/3, not 12)");
    }

    // (4) Dual-GPU same-geometry, same-budget cohort reuse positive control.
    {
        moe_cpu_pool_cohort_coordinator<16> coord;
        moe_cpu_pool_wallstep_oracle o0, o1;
        o0.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 2);
        o1.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 2);
        o0.set_pregate_host_budget(24, 12);
        o1.set_pregate_host_budget(24, 12);
        coord.register_dev(0, 1 * kSec);
        coord.register_dev(1, 1 * kSec);
        coord.set_pregate_dormant(0, true);
        coord.set_pregate_dormant(1, true);

        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = 0.20;
        tm.total_cores             = 24;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        const auto d0 = o0.observe_pass_coordinated(1 * kSec, 1, 0.20, 0, &coord, &tm);
        CHECK(d0.pregate_admitted && (d0.cohort_release_mask & (1u << 1)) != 0u && d0.active_threads == 12,
              "T31(4) dev0 admits with valid sample and releases peer dev1");
        const auto p1 = o1.commit_cohort_transition(1 * kSec, 1, &coord, 0.20, &tm);
        CHECK(p1.pregate_admitted && p1.probe_peer_commit &&
              p1.active_threads == d0.active_threads &&
              std::fabs(p1.ext_cpu_busy - 0.20) < 1e-6,
              "T31(4) peer dev1 admits using verified OS sample with matching thread budget");
    }
}

// T32: P3-1 - Every STEADY_DMA_ONLY transition zeroes active_threads and recovery restores it.
static void test_t32_p3_1_all_dma_only_clear_active_threads(bool falsify_p3_1) {
    auto admit_to_clean_base = [](moe_cpu_pool_wallstep_oracle & o, int dev_id,
                                  moe_cpu_pool_cohort_coordinator<16> * coord, int64_t & t) {
        o.configure(true, 0.25, 4, 25.0, 24.0, make_pregate_params(), coord ? 2 : 1);
        o.set_pregate_host_budget(16, 12);
        if (coord) {
            coord->register_dev(dev_id, t);
            coord->set_pregate_dormant(dev_id, true);
        }
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        const auto da = coord ? o.observe_pass_coordinated(t, 1, 0.20, dev_id, coord, &tm)
                              : o.observe_pass(t, 1, 0.20, &tm);
        CHECK(da.pregate_admitted && da.active_threads == 12, "T32 admitted active_threads=12");
        tm.ext_cpu_sampled = false;
        // Advance through WARMUP into CLEAN_DMA_BASE (stop before clean_base_ready_).
        for (int i = 0; i < 600 && o.state() != MOE_CPU_ORACLE_CLEAN_DMA_BASE; ++i) {
            t += 1000 * 1000LL;
            (void) (coord ? o.observe_pass_coordinated(t, 1, 0.20, dev_id, coord, &tm)
                          : o.observe_pass(t, 1, 0.20, &tm));
        }
        CHECK(o.state() == MOE_CPU_ORACLE_CLEAN_DMA_BASE && o.active_threads() == 12,
              "T32 reached CLEAN_DMA_BASE with active_threads=12");
        return tm;
    };

    // (1) Local pre_probe_high_hit_suppress (:5409)
    {
        moe_cpu_pool_wallstep_oracle o;
        int64_t t = 1 * kSec;
        auto tm = admit_to_clean_base(o, 0, nullptr, t);
        moe_cpu_pool_oracle_decision d{};
        for (int i = 0; i < 2000 && o.state() == MOE_CPU_ORACLE_CLEAN_DMA_BASE; ++i) {
            t += 1000 * 1000LL;
            d = o.observe_pass(t, 1, 0.93, &tm); // >= reactivate 0.92, < standdown 0.95
        }
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              d.decision_reason != nullptr &&
              std::strcmp(d.decision_reason, "pre_probe_high_hit_suppress") == 0 &&
              d.active_threads == 0 && o.active_threads() == 0 && d.active_threads_changed,
              "T32(1) pre_probe_high_hit_suppress zeroes active_threads");
        if (falsify_p3_1) {
            CHECK(o.active_threads() != 0, "T32 intentional --falsify-p3-1 negative control");
        }
    }

    // (2) Local pre_probe_slow_cpu_suppress (:5409)
    {
        moe_cpu_pool_wallstep_oracle o;
        int64_t t = 1 * kSec;
        o.configure(true, 0.25, 4, 1.0, 40.0, make_pregate_params(), 1); // very slow CPU -> slow_cpu_suppress
        o.set_pregate_host_budget(16, 12);
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        (void) o.observe_pass(t, 1, 0.20, &tm);
        tm.ext_cpu_sampled = false;
        moe_cpu_pool_oracle_decision d{};
        for (int i = 0; i < 2500 && o.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY; ++i) {
            t += 1000 * 1000LL;
            d = o.observe_pass(t, 1, 0.20, &tm);
        }
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              d.decision_reason != nullptr &&
              std::strcmp(d.decision_reason, "pre_probe_slow_cpu_suppress") == 0 &&
              d.active_threads == 0 && o.active_threads() == 0 && d.active_threads_changed,
              "T32(2) pre_probe_slow_cpu_suppress zeroes active_threads");
    }

    // (3) cohort_pre_probe_suppress (:5444) and peer_pre_probe_suppress (:5059)
    {
        moe_cpu_pool_cohort_coordinator<16> coord;
        moe_cpu_pool_wallstep_oracle o0, o1;
        int64_t t = 1 * kSec;
        auto tm = admit_to_clean_base(o0, 0, &coord, t);
        int64_t t1 = 1 * kSec;
        o1.configure(true, 0.25, 4, 25.0, 24.0, make_pregate_params(), 2);
        o1.set_pregate_host_budget(16, 12);
        coord.register_dev(1, t1);
        coord.set_pregate_dormant(1, true);
        // Simulate peer 1 already suppressed before dev0 finishes clean base.
        uint32_t smask = 0u;
        coord.submit_pre_probe_suppress(1, t, /*is_reprobe=*/false, &smask);
        moe_cpu_pool_oracle_decision d0{};
        for (int i = 0; i < 2000 && o0.state() == MOE_CPU_ORACLE_CLEAN_DMA_BASE; ++i) {
            t += 1000 * 1000LL;
            d0 = o0.observe_pass_coordinated(t, 1, 0.20, 0, &coord, &tm);
        }
        CHECK(o0.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              d0.active_threads == 0 && o0.active_threads() == 0 && d0.active_threads_changed,
              "T32(3) cohort/peer pre_probe_suppress zeroes active_threads");
    }

    // (4) REPROBE_CPU 4x shape mismatch (single-dev :6171) + recovery back to REPROBE_CPU with idle=10.
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 25.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        (void) o.observe_pass(t, 1, 0.20, &tm);
        tm.ext_cpu_sampled = false;
        moe_cpu_pool_oracle_decision dec{};
        t = drive_pregate_probe_to_decision(o, t, 1000 * 1000LL, 1025 * 1000LL, 0.20, tm, dec);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && o.active_threads() == 0,
              "T32(4) entered STEADY_DMA_ONLY after mild regression");
        // Advance into REPROBE_CPU with idle=10 cores.
        tm.ext_cpu_busy    = 5.0 / 16.0;
        tm.ext_cpu_sampled = true;
        t += 1000 * 1000LL;
        (void) o.observe_pass(t, 1, 0.20, &tm);
        tm.ext_cpu_sampled = false;
        for (int i = 0; i < 65000 && o.state() != MOE_CPU_ORACLE_REPROBE_CPU; ++i) {
            t += 1000 * 1000LL;
            dec = o.observe_pass(t, 1, 0.20, &tm);
        }
        CHECK(o.state() == MOE_CPU_ORACLE_REPROBE_CPU &&
              o.active_threads() == 10 && dec.active_threads == 10,
              "T32(4) recovery into REPROBE_CPU restores active_threads=10");
        // Trigger 4 consecutive ntok mismatches (ntok=2 != probe_ntok_=1; allow re-anchor passes).
        for (int m = 0; m < 12 && o.state() == MOE_CPU_ORACLE_REPROBE_CPU; ++m) {
            t += 1000 * 1000LL;
            dec = o.observe_pass(t, 2, 0.20, &tm);
        }
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              std::strcmp(dec.decision_reason, "reprobe_mismatch_abort") == 0 &&
              dec.active_threads == 0 && o.active_threads() == 0 && dec.active_threads_changed,
              "T32(4) single-dev REPROBE_CPU 4x mismatch abort zeroes active_threads");
    }

    // (5) Cohort REPROBE_CPU 4x mismatch (:6158) + peer_reprobe_mismatch_abort (:4603).
    {
        moe_cpu_pool_cohort_coordinator<16> coord;
        moe_cpu_pool_wallstep_oracle o0, o1;
        o0.configure(true, 0.25, 4, 25.0, 24.0, make_pregate_params(), 2);
        o1.configure(true, 0.25, 4, 25.0, 24.0, make_pregate_params(), 2);
        o0.set_pregate_host_budget(16, 12);
        o1.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        coord.register_dev(0, t);
        coord.register_dev(1, t);
        coord.set_pregate_dormant(0, true);
        coord.set_pregate_dormant(1, true);
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = true;
        (void) o0.observe_pass_coordinated(t, 1, 0.20, 0, &coord, &tm);
        (void) o1.commit_cohort_transition(t, 1, &coord, 0.20, &tm);
        tm.ext_cpu_sampled = false;
        // Drive both through initial probe -> STEADY_DMA_ONLY (mild regression 1.025 -> 60 s cooldown).
        for (int i = 0; i < 6000; ++i) {
            t += (o0.state() == MOE_CPU_ORACLE_PROBE_CPU ? 1025 : 1000) * 1000LL;
            const auto d0 = o0.observe_pass_coordinated(t, 1, 0.20, 0, &coord, &tm);
            if (d0.cohort_release_mask | d0.cohort_verdict_mask) {
                (void) o1.commit_cohort_transition(t, 1, &coord, 0.20, &tm);
            }
            const auto d1 = o1.observe_pass_coordinated(t, 1, 0.20, 1, &coord, &tm);
            if (d1.cohort_release_mask | d1.cohort_verdict_mask) {
                (void) o0.commit_cohort_transition(t, 0, &coord, 0.20, &tm);
            }
            if (o0.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && o1.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY) {
                break;
            }
        }
        CHECK(o0.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && o1.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              o0.active_threads() == 0 && o1.active_threads() == 0,
              "T32(5) both cohort devs reached STEADY_DMA_ONLY with active_threads=0");
        // Drive both into REPROBE_CPU (60 s mild regression cooldown; cap generously at 130 s).
        for (int i = 0; i < 130000; ++i) {
            t += 1000 * 1000LL;
            const auto d0 = o0.observe_pass_coordinated(t, 1, 0.20, 0, &coord, &tm);
            if (d0.cohort_release_mask | d0.cohort_verdict_mask) {
                (void) o1.commit_cohort_transition(t, 1, &coord, 0.20, &tm);
            }
            const auto d1 = o1.observe_pass_coordinated(t, 1, 0.20, 1, &coord, &tm);
            if (d1.cohort_release_mask | d1.cohort_verdict_mask) {
                (void) o0.commit_cohort_transition(t, 0, &coord, 0.20, &tm);
            }
            if (o0.state() == MOE_CPU_ORACLE_REPROBE_CPU && o1.state() == MOE_CPU_ORACLE_REPROBE_CPU) {
                break;
            }
        }
        CHECK(o0.state() == MOE_CPU_ORACLE_REPROBE_CPU && o1.state() == MOE_CPU_ORACLE_REPROBE_CPU &&
              o0.active_threads() == 12 && o1.active_threads() == 12,
              "T32(5) both cohort devs recovered into REPROBE_CPU with active_threads=12");
        moe_cpu_pool_oracle_decision dm0{}, dm1{};
        for (int m = 0; m < 12 && o0.state() == MOE_CPU_ORACLE_REPROBE_CPU; ++m) {
            t += 1000 * 1000LL;
            dm0 = o0.observe_pass_coordinated(t, 2, 0.20, 0, &coord, &tm);
            if (dm0.cohort_verdict_mask & (1u << 1)) {
                dm1 = o1.commit_cohort_transition(t, 1, &coord, 0.20, &tm);
            }
        }
        CHECK(o0.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && dm0.active_threads == 0 && o0.active_threads() == 0,
              "T32(5) cohort REPROBE_CPU 4x mismatch zeroes dev0 active_threads");
        CHECK(o1.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY && dm1.active_threads == 0 && o1.active_threads() == 0,
              "T32(5) peer_reprobe_mismatch_abort zeroes dev1 active_threads");
    }
}

// T33: P2-2 - Barrier-synchronized out-of-order peer sample seq N (idle=12) vs local N+1 (idle=0).
// Verifies strict monotonic sequence dedup under device lock + oracle defense-in-depth:
//   (1) Stale N cannot regress last_seen_seq or overwrite N+1 budget (idle=0 stays 0).
//   (2) Even if a caller mistakenly passes ext_cpu_sampled=true with stale N, oracle rejects it.
//   (3) Stale/duplicate seq cannot double-advance no_idle_streak_.
//   (4) Subsequent fresh N+2 (idle=12) admits normally.
//   (5) --falsify-p2-2-seq reproduces old lock-outside `!=` dedup regression and exits RC=1.
static void test_t33_p2_2_barrier_out_of_order_seq(bool falsify_p2_2_seq) {
    auto apply_seq_locked = [](uint64_t & last_seen_seq, uint64_t seq, double busy,
                               moe_cpu_pool_pregate_telemetry & tm) {
        const bool is_new = (seq != 0u && seq > last_seen_seq);
        if (is_new) {
            last_seen_seq = seq;
        }
        tm.ext_cpu_busy       = busy;
        tm.ext_cpu_sample_seq = seq;
        tm.ext_cpu_sampled    = is_new;
    };

    // (1) Barrier interleaving: peer thread A captures seq=10 (idle=12) and waits before dev_mu;
    //     local thread B captures seq=11 (idle=0), enters dev_mu, commits seq=11 first;
    //     then thread A enters dev_mu with stale seq=10.
    {
        moe_cpu_pool_cohort_coordinator<16> coord;
        moe_cpu_pool_wallstep_oracle o1;
        o1.configure(true, 0.25, 4, 25.0, 24.0, make_pregate_params(), 2);
        o1.set_pregate_host_budget(16, 12);
        coord.register_dev(0, 1 * kSec);
        coord.register_dev(1, 1 * kSec);
        coord.set_pregate_dormant(0, true);
        coord.set_pregate_dormant(1, true);
        uint32_t rel = 0u;
        (void) coord.request_pregate_admit(0, 1 * kSec, MOE_CPU_PREGATE_TIER_L2, 0.05, &rel);

        std::mutex dev_mu;
        uint64_t last_seen_seq = 0u;

        std::mutex bar_mu;
        std::condition_variable bar_cv;
        bool a_captured = false;
        bool b_committed = false;

        moe_cpu_pool_oracle_decision dec_b{};
        moe_cpu_pool_oracle_decision dec_a{};

        // Thread A: late peer commit with stale seq=10 (ext_cpu_busy=0.0 => idle=12).
        std::thread th_a([&]() {
            const uint64_t seq_a = 10u;
            const double busy_a  = 0.0;
            uint64_t old_seen_outside = 0u;
            bool old_is_new_outside = false;
            if (falsify_p2_2_seq) {
                // Reproduce pre-fix bug: lock-outside `!=` check before barrier.
                std::lock_guard<std::mutex> blk(bar_mu);
                old_seen_outside = last_seen_seq;
                old_is_new_outside = (seq_a != 0u && seq_a != old_seen_outside);
                a_captured = true;
                bar_cv.notify_all();
            } else {
                std::lock_guard<std::mutex> blk(bar_mu);
                a_captured = true;
                bar_cv.notify_all();
            }
            {
                std::unique_lock<std::mutex> blk(bar_mu);
                bar_cv.wait(blk, [&]() { return b_committed; });
            }
            moe_cpu_pool_pregate_telemetry tm_a{};
            tm_a.total_cores             = 16;
            tm_a.configured_pool_threads = 12;
            std::lock_guard<std::mutex> dlk(dev_mu);
            if (falsify_p2_2_seq) {
                // Pre-fix: unconditionally stores seq_a outside monotonic guard and omits seq field.
                if (old_is_new_outside) {
                    last_seen_seq = seq_a;
                }
                tm_a.ext_cpu_busy       = busy_a;
                tm_a.ext_cpu_sample_seq = 0u;
                tm_a.ext_cpu_sampled    = old_is_new_outside;
            } else {
                apply_seq_locked(last_seen_seq, seq_a, busy_a, tm_a);
            }
            dec_a = o1.commit_cohort_transition(1 * kSec + 2000LL, 1, &coord, 0.20, &tm_a);
        });

        // Thread B: local pass on dev 1 commits newer seq=11 (ext_cpu_busy=0.95 => idle=0) first.
        std::thread th_b([&]() {
            {
                std::unique_lock<std::mutex> blk(bar_mu);
                bar_cv.wait(blk, [&]() { return a_captured; });
            }
            moe_cpu_pool_pregate_telemetry tm_b{};
            tm_b.l2_mib_per_tok          = 200.0;
            tm_b.cum_l2_cold_mib         = 26000.0;
            tm_b.est_decode_tokens       = 130;
            tm_b.total_cores             = 16;
            tm_b.configured_pool_threads = 12;
            {
                std::lock_guard<std::mutex> dlk(dev_mu);
                apply_seq_locked(last_seen_seq, 11u, 0.95, tm_b);
                dec_b = o1.observe_pass_coordinated(1 * kSec + 1000LL, 1, 0.20, 1, &coord, &tm_b);
            }
            {
                std::lock_guard<std::mutex> blk(bar_mu);
                b_committed = true;
                bar_cv.notify_all();
            }
        });

        th_a.join();
        th_b.join();

        CHECK(!dec_b.pregate_admitted && dec_b.pregate_busy_blocked && dec_b.avail_idle_cores == 0,
              "T33(1) seq=11 (idle=0) blocks local admit");
        CHECK(last_seen_seq == 11u && o1.avail_idle_cores() == 0 && dec_a.avail_idle_cores == 0,
              "T33(1) late peer seq=10 must NOT regress seq or overwrite idle=0 budget back to 12");
        CHECK(o1.state() == MOE_CPU_ORACLE_PREGATE_DORMANT &&
              o1.pregate_admits() == 0 && o1.pregate_cpu_bench_calls() == 0 && o1.active_threads() == 0,
              "T33(1) stale seq=10 triggers zero admits, bench calls, or helper threads");

        if (!falsify_p2_2_seq) {
            // (2) Oracle defense-in-depth: even if a caller passes ext_cpu_sampled=true with stale seq=10,
            //     oracle itself must reject it and preserve seq=11 (idle=0).
            coord.heartbeat_pass(1, 2 * kSec, false, 1, true);
            (void) coord.request_pregate_admit(0, 2 * kSec, MOE_CPU_PREGATE_TIER_L2, 0.05, &rel);
            CHECK(coord.has_pregate_admit(1), "T33(2) pending admit queued for dev 1");
            moe_cpu_pool_pregate_telemetry tm_stale{};
            tm_stale.total_cores             = 16;
            tm_stale.configured_pool_threads = 12;
            tm_stale.ext_cpu_busy            = 0.0;
            tm_stale.ext_cpu_sample_seq      = 10u;
            tm_stale.ext_cpu_sampled         = true;
            const auto d_stale = o1.commit_cohort_transition(2 * kSec, 1, &coord, 0.20, &tm_stale);
            CHECK(!d_stale.pregate_admitted && d_stale.avail_idle_cores == 0 &&
                  o1.avail_idle_cores() == 0 && o1.pregate_admits() == 0 &&
                  o1.pregate_cpu_bench_calls() == 0,
                  "T33(2) oracle rejects stale seq=10 even when caller sets ext_cpu_sampled=true");

            // (4) Subsequent fresh seq=12 (idle=12) admits normally.
            coord.heartbeat_pass(1, 3 * kSec, false, 1, true);
            (void) coord.request_pregate_admit(0, 3 * kSec, MOE_CPU_PREGATE_TIER_L2, 0.05, &rel);
            CHECK(coord.has_pregate_admit(1), "T33(4) pending admit queued for dev 1");
            moe_cpu_pool_pregate_telemetry tm_12{};
            tm_12.total_cores             = 16;
            tm_12.configured_pool_threads = 12;
            {
                std::lock_guard<std::mutex> dlk(dev_mu);
                apply_seq_locked(last_seen_seq, 12u, 0.0, tm_12);
            }
            const auto d_12 = o1.commit_cohort_transition(3 * kSec, 1, &coord, 0.20, &tm_12);
            CHECK(last_seen_seq == 12u && d_12.pregate_admitted &&
                  d_12.avail_idle_cores == 12 && d_12.active_threads == 12,
                  "T33(4) fresh seq=12 (idle=12) admits normally after stale seq=10 rejection");
        }
    }

    // (3) Duplicate and stale seq must NOT double-advance no_idle_streak_.
    if (!falsify_p2_2_seq) {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 25.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        moe_cpu_pool_pregate_telemetry tm{};
        tm.l2_mib_per_tok          = 200.0;
        tm.cum_l2_cold_mib         = 26000.0;
        tm.est_decode_tokens       = 130;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_busy            = 0.0;
        tm.ext_cpu_sample_seq      = 20u;
        tm.ext_cpu_sampled         = true;
        const auto da = o.observe_pass(1 * kSec, 1, 0.20, &tm);
        CHECK(da.pregate_admitted && o.state() == MOE_CPU_ORACLE_WARMUP, "T33(3) admitted at seq=20");

        // First busy sample (seq=21) -> streak = 1 (contention_streak = 2 => must NOT yield yet).
        tm.ext_cpu_busy       = 0.95;
        tm.ext_cpu_sample_seq = 21u;
        tm.ext_cpu_sampled    = true;
        const auto d21 = o.observe_pass(1 * kSec + 500 * kMs, 1, 0.20, &tm);
        CHECK(!d21.no_idle_cores_yield && o.state() == MOE_CPU_ORACLE_WARMUP,
              "T33(3) single busy sample seq=21 increments streak to 1 without yielding");

        // Duplicate seq=21 and stale seq=20 (even with ext_cpu_sampled=true) must NOT advance streak to 2.
        tm.ext_cpu_sample_seq = 21u;
        tm.ext_cpu_sampled    = true;
        const auto d21_dup = o.observe_pass(1 * kSec + 600 * kMs, 1, 0.20, &tm);
        CHECK(!d21_dup.no_idle_cores_yield && o.state() == MOE_CPU_ORACLE_WARMUP,
              "T33(3) duplicate seq=21 does NOT double-advance no_idle_streak_");

        tm.ext_cpu_sample_seq = 20u;
        tm.ext_cpu_sampled    = true;
        const auto d20_stale = o.observe_pass(1 * kSec + 700 * kMs, 1, 0.20, &tm);
        CHECK(!d20_stale.no_idle_cores_yield && o.state() == MOE_CPU_ORACLE_WARMUP,
              "T33(3) stale seq=20 does NOT double-advance no_idle_streak_");

        // Genuine second busy sample (seq=22) -> streak = 2 => yields cleanly!
        tm.ext_cpu_sample_seq = 22u;
        tm.ext_cpu_sampled    = true;
        const auto d22 = o.observe_pass(1 * kSec + 1000 * kMs, 1, 0.20, &tm);
        CHECK(d22.no_idle_cores_yield && o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
              o.active_threads() == 0,
              "T33(3) fresh seq=22 advances streak to 2 and yields no_idle_cores_yield");
    }
}

// T34: v7.1/v7.1b Bounded-Influence / Winsorized Page CUSUM (K_min = 4) unit tests.
//   T34a: Single-step isolated spikes rejected and drained in 16 zero-cold steps (L3 & L2).
//   T34b: 3H+1L oscillating sustained pressure admits with zero regression and no livelock.
//   T34c: P2-1 batch invariance via real observe_batch + snapshot + oracle wiring (n_tok=1/2/4, L3 & L2).
//   T34d: H == 0.0 legal zero-threshold boundary admits immediately once cumulative threshold is met.
//   T34e: Subnormal positive H underflow guard via production config parser + real oracle wiring.
static void test_t34_v71_winsorized_cusum(bool falsify_v71, bool falsify_v71_subnormal) {
    constexpr int64_t kMiB = 1024LL * 1024LL;

    auto make_base_tm = [](int64_t tok, double cl2, double cl3, bool sampled) {
        moe_cpu_pool_pregate_telemetry tm{};
        tm.est_decode_tokens       = tok;
        tm.cum_l2_cold_mib         = cl2;
        tm.cum_l3_cold_mib         = cl3;
        tm.ext_cpu_busy            = 0.0;
        tm.total_cores             = 16;
        tm.configured_pool_threads = 12;
        tm.ext_cpu_sampled         = sampled;
        return tm;
    };

    // T34a: Single-step isolated spike rejection (L3: 1080/1100/2000 MiB, L2: 4300/5000 MiB).
    for (double spike : { 1080.0, 1100.0, 2000.0 }) {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        int64_t tok = 0;
        double cum_l3 = 0.0;
        bool admitted = false;
        // Pre-warm to cum_l3 = 1024.0 MiB at exact baseline rate (16.0 MiB/tok) so E == 0.0.
        for (int i = 0; i < 64; ++i) {
            ++tok;
            cum_l3 += 16.0;
            t += 5 * kMs;
            auto tm = make_base_tm(tok, 0.0, cum_l3, i == 0);
            if (o.observe_pass(t, 1, 0.20, &tm).pregate_admitted) {
                admitted = true;
            }
        }
        CHECK(!admitted && std::fabs(cum_l3 - 1024.0) < 1e-9 && o.pregate_l3_excess_mib() == 0.0,
              "T34a L3 pre-warm reaches cum_l3=1024 MiB with E=0.0");

        // Inject single-token isolated spike.
        ++tok;
        cum_l3 += spike;
        t += 5 * kMs;
        auto tm_sp = make_base_tm(tok, 0.0, cum_l3, false);
        const auto d_sp = o.observe_pass(t, 1, 0.20, &tm_sp);
        if (d_sp.pregate_admitted) {
            admitted = true;
        }
        CHECK(!d_sp.pregate_admitted &&
              o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT &&
              o.pregate_admits() == 0 &&
              std::fabs(o.pregate_l3_excess_mib() - 256.0) < 1e-9,
              "T34a L3 single-token spike capped at 256.0 MiB and stays dormant");

        // Follow with 300 zero-cold tokens; excess must drain to exactly 0.0 after 16 steps.
        double exc_at_16 = -1.0;
        for (int s = 1; s <= 300; ++s) {
            ++tok;
            t += 5 * kMs;
            auto tm_z = make_base_tm(tok, 0.0, cum_l3, false);
            if (o.observe_pass(t, 1, 0.20, &tm_z).pregate_admitted) {
                admitted = true;
            }
            if (s == 16) {
                exc_at_16 = o.pregate_l3_excess_mib();
            }
        }
        CHECK(!admitted &&
              o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT &&
              o.pregate_admits() == 0 &&
              exc_at_16 == 0.0 &&
              o.pregate_l3_excess_mib() == 0.0,
              "T34a L3 spike drains to 0.0 in 16 zero-cold steps and stays dormant for 300 steps");
    }

    for (double spike : { 4300.0, 5000.0 }) {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        int64_t tok = 0;
        double cum_l2 = 0.0;
        bool admitted = false;
        // Pre-warm to cum_l2 = 24576.0 MiB at exact baseline rate (64.0 MiB/tok) so E == 0.0.
        for (int i = 0; i < 384; ++i) {
            ++tok;
            cum_l2 += 64.0;
            t += 5 * kMs;
            auto tm = make_base_tm(tok, cum_l2, 0.0, i == 0);
            if (o.observe_pass(t, 1, 0.20, &tm).pregate_admitted) {
                admitted = true;
            }
        }
        CHECK(!admitted && std::fabs(cum_l2 - 24576.0) < 1e-9 && o.pregate_l2_excess_mib() == 0.0,
              "T34a L2 pre-warm reaches cum_l2=24576 MiB with E=0.0");

        // Inject single-token isolated spike.
        ++tok;
        cum_l2 += spike;
        t += 5 * kMs;
        auto tm_sp = make_base_tm(tok, cum_l2, 0.0, false);
        const auto d_sp = o.observe_pass(t, 1, 0.20, &tm_sp);
        if (d_sp.pregate_admitted) {
            admitted = true;
        }
        CHECK(!d_sp.pregate_admitted &&
              o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT &&
              o.pregate_admits() == 0 &&
              std::fabs(o.pregate_l2_excess_mib() - 1024.0) < 1e-9,
              "T34a L2 single-token spike capped at 1024.0 MiB and stays dormant");

        // Follow with 300 zero-cold tokens; excess must drain to exactly 0.0 after 16 steps.
        double exc_at_16 = -1.0;
        for (int s = 1; s <= 300; ++s) {
            ++tok;
            t += 5 * kMs;
            auto tm_z = make_base_tm(tok, cum_l2, 0.0, false);
            if (o.observe_pass(t, 1, 0.20, &tm_z).pregate_admitted) {
                admitted = true;
            }
            if (s == 16) {
                exc_at_16 = o.pregate_l2_excess_mib();
            }
        }
        CHECK(!admitted &&
              o.state() == MOE_CPU_ORACLE_PREGATE_DORMANT &&
              o.pregate_admits() == 0 &&
              exc_at_16 == 0.0 &&
              o.pregate_l2_excess_mib() == 0.0,
              "T34a L2 spike drains to 0.0 in 16 zero-cold steps and stays dormant for 300 steps");
    }

    // T34b: 3H+1L oscillating sustained high pressure (no livelock, zero regression on moderate rates).
    auto run_3h1l = [&](bool is_l3, double b_h, double b_l, int max_tok) -> int {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        double cum2 = 0.0, cum3 = 0.0;
        for (int tok = 1; tok <= max_tok; ++tok) {
            const double step_b = ((tok - 1) % 4 < 3) ? b_h : b_l;
            if (is_l3) {
                cum3 += step_b;
            } else {
                cum2 += step_b;
            }
            t += 5 * kMs;
            auto tm = make_base_tm(tok, cum2, cum3, tok == 1);
            const auto d = o.observe_pass(t, 1, 0.20, &tm);
            if (d.pregate_admitted) {
                const auto expect_tier = is_l3 ? MOE_CPU_PREGATE_TIER_L3 : MOE_CPU_PREGATE_TIER_L2;
                if (d.pregate_tier != expect_tier) {
                    return -1;
                }
                return tok;
            }
        }
        return -1;
    };
    CHECK(run_3h1l(true,  400.0,  0.0, 200) == 7,  "T34b L3 3H+1L (400/0) admits at exact token 7");
    CHECK(run_3h1l(true,  1000.0, 0.0, 200) == 6,  "T34b L3 3H+1L (1000/0) admits at exact token 6 (no livelock)");
    CHECK(run_3h1l(false, 400.0,  0.0, 200) == 82, "T34b L2 3H+1L (400/0) admits at exact token 82");
    CHECK(run_3h1l(false, 3000.0, 0.0, 200) == 11, "T34b L2 3H+1L (3000/0) admits at exact token 11 (no livelock)");

    // T34c: P2-1 batch invariance via real observe_batch + snapshot + oracle wiring.
    auto run_batch_wired = [&](int64_t n_tok, int64_t total_real_tok, int64_t l2_per_tok, int64_t l3_per_tok,
                               int64_t * real_tok_out, int64_t * batch_out) -> bool {
        moe_cpu_pool_pregate_traffic_state ts{};
        ts.n_ovf_tables    = 1;
        ts.max_decode_rows = 4;
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, make_pregate_params(), 1);
        o.set_pregate_host_budget(16, 12);
        int64_t t = 1 * kSec;
        int64_t real_done = 0;
        int64_t batch_idx = 0;
        while (real_done < total_real_tok) {
            ++batch_idx;
            real_done += n_tok;
            (void) moe_cpu_pool_pregate_observe_batch(
                    ts, n_tok, 0, l2_per_tok * n_tok * kMiB, l3_per_tok * n_tok * kMiB);
            moe_cpu_pool_pregate_telemetry tm{};
            moe_cpu_pool_pregate_snapshot(
                    ts, tm.l2_mib_per_tok, tm.l3_mib_per_tok,
                    tm.cum_l2_cold_mib, tm.cum_l3_cold_mib, tm.est_decode_tokens);
            tm.ext_cpu_busy            = 0.0;
            tm.total_cores             = 16;
            tm.configured_pool_threads = 12;
            tm.ext_cpu_sampled         = (batch_idx == 1);
            t += 5 * kMs;
            if (o.observe_pass(t, (int) n_tok, 0.20, &tm).pregate_admitted) {
                if (real_tok_out) { *real_tok_out = real_done; }
                if (batch_out)    { *batch_out = batch_idx; }
                return true;
            }
        }
        return false;
    };
    {
        int64_t rt1 = 0, rt2 = 0, rt4 = 0, b1 = 0, b2 = 0, b4 = 0;
        const bool a1 = run_batch_wired(1, 32, 0, 1000, &rt1, &b1);
        const bool a2 = run_batch_wired(2, 32, 0, 1000, &rt2, &b2);
        const bool a4 = run_batch_wired(4, 32, 0, 1000, &rt4, &b4);
        CHECK(a1 && a2 && a4 &&
              rt1 == 4 && b1 == 4 &&
              rt2 == 4 && b2 == 2 &&
              rt4 == 4 && b4 == 1,
              "T34c extreme L3 1000 MiB/tok admits at exact real token 4 across n_tok=1/2/4");

        int64_t lrt1 = 0, lrt2 = 0, lrt4 = 0, lb1 = 0, lb2 = 0, lb4 = 0;
        const bool la1 = run_batch_wired(1, 200, 200, 0, &lrt1, &lb1);
        const bool la2 = run_batch_wired(2, 200, 200, 0, &lrt2, &lb2);
        const bool la4 = run_batch_wired(4, 200, 200, 0, &lrt4, &lb4);
        CHECK(la1 && la2 && la4 &&
              lrt1 == 123 && lb1 == 123 &&
              lrt2 == 124 && lb2 == 62 &&
              lrt4 == 124 && lb4 == 31,
              "T34c L2 200 MiB/tok preserves exact 123/124/124 real-token admission across n_tok=1/2/4");
    }

    // T34d: H == 0.0 legal zero-threshold boundary still admits immediately once cum >= min_cum.
    {
        auto p = make_pregate_params();
        p.pregate.l3_excess_trigger_mib = 0.0;
        moe_cpu_pool_wallstep_oracle o;
        o.configure(true, 0.25, 4, 0.0, 24.0, p, 1);
        o.set_pregate_host_budget(16, 12);
        auto tm = make_base_tm(1, 0.0, 2048.0, true);
        const auto d = o.observe_pass(1 * kSec, 1, 0.20, &tm);
        CHECK(d.pregate_admitted &&
              d.pregate_tier == MOE_CPU_PREGATE_TIER_L3 &&
              o.pregate_l3_excess_mib() == 0.0,
              "T34d legal zero threshold H==0.0 keeps E==0.0 and admits immediately when cum_l3 >= 2048");
    }

    // T34e: v7.1b subnormal positive H underflow guard via production config parser + real oracle wiring.
    {
        const double parsed_5e = moe_cpu_pool_parse_env_double_nonneg("5e-324", 1024.0);
        const double parsed_1e = moe_cpu_pool_parse_env_double_nonneg("1e-323", 1024.0);
        CHECK(parsed_5e > 0.0 && (parsed_5e / 4.0) == 0.0 &&
              parsed_1e > 0.0 && (parsed_1e / 4.0) == 0.0,
              "T34e subnormal env values parse > 0.0 and underflow H/4.0 to 0.0 without guard");

        const char * subnormal_strs[] = { "5e-324", "1e-323" };
        for (const char * h_str : subnormal_strs) {
            // L3 subnormal H parsed through moe_cpu_pool_parse_pregate_config.
            const moe_cpu_pool_pregate_config cfg_l3 = moe_cpu_pool_parse_pregate_config(
                    nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr,
                    h_str, nullptr);
            CHECK(cfg_l3.l3_excess_trigger_mib > 0.0 && (cfg_l3.l3_excess_trigger_mib / 4.0) == 0.0,
                  "T34e L3 parse_pregate_config accepts positive subnormal H where H/4.0==0.0");
            auto p3 = make_pregate_params();
            p3.pregate.l3_excess_trigger_mib = cfg_l3.l3_excess_trigger_mib;
            moe_cpu_pool_wallstep_oracle o3;
            o3.configure(true, 0.25, 4, 0.0, 24.0, p3, 1);
            o3.set_pregate_host_budget(16, 12);
            int64_t t = 1 * kSec;
            double cum_l3 = 0.0;
            bool admitted_l3 = false;
            int admit_tok_l3 = -1;
            double exc_at_admit_l3 = -1.0;
            for (int tok = 1; tok <= 16; ++tok) {
                cum_l3 += 1000.0;
                t += 5 * kMs;
                auto tm = make_base_tm(tok, 0.0, cum_l3, tok == 1);
                const auto d = o3.observe_pass(t, 1, 0.20, &tm);
                if (d.pregate_admitted && d.pregate_tier == MOE_CPU_PREGATE_TIER_L3) {
                    admitted_l3 = true;
                    admit_tok_l3 = tok;
                    exc_at_admit_l3 = o3.pregate_l3_excess_mib();
                    break;
                }
            }
            CHECK(admitted_l3 && admit_tok_l3 == 3 && exc_at_admit_l3 >= cfg_l3.l3_excess_trigger_mib,
                  "T34e L3 subnormal positive H admits sustained 1000 MiB/tok pressure at token 3");

            // L2 subnormal H parsed through moe_cpu_pool_parse_pregate_config.
            const moe_cpu_pool_pregate_config cfg_l2 = moe_cpu_pool_parse_pregate_config(
                    nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr,
                    nullptr, h_str);
            CHECK(cfg_l2.l2_excess_trigger_mib > 0.0 && (cfg_l2.l2_excess_trigger_mib / 4.0) == 0.0,
                  "T34e L2 parse_pregate_config accepts positive subnormal H where H/4.0==0.0");
            auto p2 = make_pregate_params();
            p2.pregate.l2_excess_trigger_mib = cfg_l2.l2_excess_trigger_mib;
            moe_cpu_pool_wallstep_oracle o2;
            o2.configure(true, 0.25, 4, 0.0, 24.0, p2, 1);
            o2.set_pregate_host_budget(16, 12);
            t = 1 * kSec;
            double cum_l2 = 0.0;
            bool admitted_l2 = false;
            int admit_tok_l2 = -1;
            double exc_at_admit_l2 = -1.0;
            for (int tok = 1; tok <= 200; ++tok) {
                cum_l2 += 200.0;
                t += 5 * kMs;
                auto tm = make_base_tm(tok, cum_l2, 0.0, tok == 1);
                const auto d = o2.observe_pass(t, 1, 0.20, &tm);
                if (d.pregate_admitted && d.pregate_tier == MOE_CPU_PREGATE_TIER_L2) {
                    admitted_l2 = true;
                    admit_tok_l2 = tok;
                    exc_at_admit_l2 = o2.pregate_l2_excess_mib();
                    break;
                }
            }
            CHECK(admitted_l2 && admit_tok_l2 == 123 && exc_at_admit_l2 >= cfg_l2.l2_excess_trigger_mib,
                  "T34e L2 subnormal positive H admits sustained 200 MiB/tok pressure at token 123");
        }

        // Also check smallest subnormal where H/4.0 > 0.0 (1.5e-323 -> 5e-324): 3 steps reach H.
        {
            const moe_cpu_pool_pregate_config cfg_3step = moe_cpu_pool_parse_pregate_config(
                    nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr,
                    "1.5e-323", "1.5e-323");
            CHECK(cfg_3step.l3_excess_trigger_mib > 0.0 && (cfg_3step.l3_excess_trigger_mib / 4.0) > 0.0,
                  "T34e 1.5e-323 parses > 0.0 with H/4.0 > 0.0");
            auto p3 = make_pregate_params();
            p3.pregate.l3_excess_trigger_mib = cfg_3step.l3_excess_trigger_mib;
            moe_cpu_pool_wallstep_oracle o3;
            o3.configure(true, 0.25, 4, 0.0, 24.0, p3, 1);
            o3.set_pregate_host_budget(16, 12);
            int64_t t = 1 * kSec;
            double cum_l3 = 0.0;
            bool admitted = false;
            int admit_tok = -1;
            for (int tok = 1; tok <= 16; ++tok) {
                cum_l3 += 1000.0;
                t += 5 * kMs;
                auto tm = make_base_tm(tok, 0.0, cum_l3, tok == 1);
                const auto d = o3.observe_pass(t, 1, 0.20, &tm);
                if (d.pregate_admitted && d.pregate_tier == MOE_CPU_PREGATE_TIER_L3) {
                    admitted = true;
                    admit_tok = tok;
                    break;
                }
            }
            CHECK(admitted && admit_tok == 3 && o3.pregate_l3_excess_mib() >= cfg_3step.l3_excess_trigger_mib,
                  "T34e L3 H=1.5e-323 reaches E>=H in 3 steps and admits at token 3");
        }

        // Confirm H == 0.0 parsed through production config keeps immediate admission semantics.
        {
            const moe_cpu_pool_pregate_config cfg_zero = moe_cpu_pool_parse_pregate_config(
                    nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr,
                    "0.0", "0.0");
            CHECK(cfg_zero.l3_excess_trigger_mib == 0.0 && cfg_zero.l2_excess_trigger_mib == 0.0,
                  "T34e parse_pregate_config preserves literal 0.0 thresholds");
            auto pz = make_pregate_params();
            pz.pregate.l3_excess_trigger_mib = cfg_zero.l3_excess_trigger_mib;
            pz.pregate.l2_excess_trigger_mib = cfg_zero.l2_excess_trigger_mib;
            moe_cpu_pool_wallstep_oracle oz3;
            oz3.configure(true, 0.25, 4, 0.0, 24.0, pz, 1);
            oz3.set_pregate_host_budget(16, 12);
            auto tm3 = make_base_tm(1, 0.0, 2048.0, true);
            const auto d3 = oz3.observe_pass(1 * kSec, 1, 0.20, &tm3);
            CHECK(d3.pregate_admitted &&
                  d3.pregate_tier == MOE_CPU_PREGATE_TIER_L3 &&
                  oz3.pregate_l3_excess_mib() == 0.0,
                  "T34e parsed L3 H==0.0 admits immediately with E==0.0");

            moe_cpu_pool_wallstep_oracle oz2;
            oz2.configure(true, 0.25, 4, 0.0, 24.0, pz, 1);
            oz2.set_pregate_host_budget(16, 12);
            auto tm2 = make_base_tm(1, 24576.0, 0.0, true);
            const auto d2 = oz2.observe_pass(1 * kSec, 1, 0.20, &tm2);
            CHECK(d2.pregate_admitted &&
                  d2.pregate_tier == MOE_CPU_PREGATE_TIER_L2 &&
                  oz2.pregate_l2_excess_mib() == 0.0,
                  "T34e parsed L2 H==0.0 admits immediately with E==0.0");
        }
    }

    // --falsify-v71: simulate uncapped pure Page CUSUM at cum_l3=1024, E=0 meeting 1080 MiB spike.
    if (falsify_v71) {
        const auto p = make_pregate_params();
        const double l3_cap = 2.0 * p.pregate.l3_excess_trigger_mib;
        const double cum_l3 = 1024.0 + 1080.0;
        const double uncapped_exc = std::clamp(0.0 + (1080.0 - p.pregate.l3_min_mib_per_tok * 1.0), 0.0, l3_cap);
        const bool uncapped_admitted =
                (uncapped_exc >= p.pregate.l3_excess_trigger_mib) && (cum_l3 >= p.pregate.l3_min_cum_mib);
        std::fprintf(stderr, "FALSIFY_V71 uncapped_exc=%.1f cum_l3=%.1f uncapped_admitted=%d\n",
                     uncapped_exc, cum_l3, (int) uncapped_admitted);
        CHECK(!uncapped_admitted,
              "T34 intentional --falsify-v71 negative control: uncapped Page CUSUM mis-admits 1080 MiB spike on step 1");
    }

    // --falsify-v71-subnormal: simulate unguarded v7.1 H/4.0 underflow on parsed "5e-324" over 10 high-pressure steps.
    if (falsify_v71_subnormal) {
        const auto p = make_pregate_params();
        const double h = moe_cpu_pool_parse_env_double_nonneg("5e-324", p.pregate.l3_excess_trigger_mib);
        const double l3_cap = 2.0 * h;
        const double unguarded_step_cap = (h / 4.0) * 1.0;
        double e = 0.0;
        double cum_l3 = 0.0;
        bool admitted = false;
        for (int tok = 1; tok <= 10; ++tok) {
            cum_l3 += 1000.0;
            const double d_exc = std::min(1000.0 - p.pregate.l3_min_mib_per_tok, unguarded_step_cap);
            e = std::clamp(e + d_exc, 0.0, l3_cap);
            if (e >= h && cum_l3 >= p.pregate.l3_min_cum_mib) {
                admitted = true;
                break;
            }
        }
        std::fprintf(stderr, "FALSIFY_V71_SUBNORMAL h=%.17e unguarded_step_cap=%.17e e=%.17e cum_l3=%.1f admitted=%d\n",
                     h, unguarded_step_cap, e, cum_l3, (int) admitted);
        CHECK(admitted,
              "T34 intentional --falsify-v71-subnormal negative control: unguarded H/4.0 underflows 5e-324 to 0.0 and blocks admission forever");
    }
}


// T35: worker-pool helper creation failure fail-soft (partial spawn E1, zero spawn E2).
static void test_t35_worker_pool_helper_fail_soft() {
    constexpr int kCols = 256;
    constexpr int kRows = 256;
    const size_t row_b = moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_Q4_K, kCols);
    const size_t x_b   = (size_t) (kCols / (int) MOE_CPU_POOL_QK8_1) * (size_t) MOE_CPU_POOL_Q8_1_BYTES;
    std::vector<uint8_t> w_buf((size_t) kRows * row_b, 0x24u);
    std::vector<uint8_t> x_buf(x_b, 0x18u);
    for (size_t i = 0; i < w_buf.size(); i += 17) {
        w_buf[i] = (uint8_t) ((i * 31u + 7u) & 0xFFu);
    }
    std::vector<float> ref_out(kRows, 0.0f);
    moe_cpu_gemv_rows(MOE_CPU_QTYPE_Q4_K, w_buf.data(), row_b, x_buf.data(), kCols,
                      ref_out.data(), 0, kRows, /*use_avx2=*/false);
    moe_cpu_gemv_task task{};
    task.qtype         = MOE_CPU_QTYPE_Q4_K;
    task.up_base       = w_buf.data();
    task.up_row_stride = row_b;
    task.x_q8_1        = x_buf.data();
    task.ncols_x       = kCols;
    task.nrows_x       = kRows;

    // E1: 2 of 4 helpers spawn, then thread creation throws -> capacity clamped to 3, output exact.
    moe_cpu_worker_pool::set_test_thread_fail_after(2);
    {
        moe_cpu_worker_pool pool;
        pool.configure_threads(5);
        std::vector<float> out(kRows, 0.0f);
        task.out = out.data();
        pool.run_batch(&task, 1, false);
        CHECK(pool.spawned_helper_count() == 2, "T35 E1 partial helper spawn keeps the 2 created helpers");
        CHECK(pool.configured_threads() == 3, "T35 E1 capacity clamped to actual spawned + caller");
        CHECK(pool.active_limit() <= 3, "T35 E1 active limit clamped with capacity");
        CHECK(std::memcmp(out.data(), ref_out.data(), kRows * sizeof(float)) == 0,
              "T35 E1 partial-spawn batch bit-exact vs reference");
        pool.shutdown();
        CHECK(!pool.is_started(), "T35 E1 shutdown joins all created helpers cleanly");
    }
    // E2: zero helpers spawn -> capacity clamped to 1 (inline caller), output exact.
    moe_cpu_worker_pool::set_test_thread_fail_after(0);
    {
        moe_cpu_worker_pool pool;
        pool.configure_threads(5);
        std::vector<float> out(kRows, 0.0f);
        task.out = out.data();
        pool.run_batch(&task, 1, false);
        CHECK(pool.spawned_helper_count() == 0, "T35 E2 zero helper spawn keeps 0 helpers");
        CHECK(pool.configured_threads() == 1, "T35 E2 capacity clamped to 1");
        CHECK(pool.active_limit() == 1, "T35 E2 active limit clamped to 1");
        CHECK(std::memcmp(out.data(), ref_out.data(), kRows * sizeof(float)) == 0,
              "T35 E2 zero-spawn inline batch bit-exact vs reference");
        pool.shutdown();
    }
    moe_cpu_worker_pool::set_test_thread_fail_after(-1);
}

int main(int argc, char ** argv) {
    bool falsify = false;
    bool falsify_pregate = false;
    bool falsify_t27 = false;
    bool falsify_t28 = false;
    bool falsify_t29 = false;
    bool falsify_p2_1 = false;
    bool falsify_p2_2 = false;
    bool falsify_p2_2_seq = false;
    bool falsify_p3_1 = false;
    bool falsify_v71 = false;
    bool falsify_v71_subnormal = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--falsify-17kperf") == 0) {
            falsify = true;
        } else if (std::strcmp(argv[i], "--falsify") == 0) {
            falsify_pregate = true;
        } else if (std::strcmp(argv[i], "--falsify-t27") == 0) {
            falsify_t27 = true;
        } else if (std::strcmp(argv[i], "--falsify-t28") == 0) {
            falsify_t28 = true;
        } else if (std::strcmp(argv[i], "--falsify-t29") == 0) {
            falsify_t29 = true;
        } else if (std::strcmp(argv[i], "--falsify-p2-1") == 0) {
            falsify_p2_1 = true;
        } else if (std::strcmp(argv[i], "--falsify-p2-2") == 0) {
            falsify_p2_2 = true;
        } else if (std::strcmp(argv[i], "--falsify-p2-2-seq") == 0) {
            falsify_p2_2_seq = true;
        } else if (std::strcmp(argv[i], "--falsify-p3-1") == 0) {
            falsify_p3_1 = true;
        } else if (std::strcmp(argv[i], "--falsify-v71") == 0) {
            falsify_v71 = true;
        } else if (std::strcmp(argv[i], "--falsify-v71-subnormal") == 0) {
            falsify_v71_subnormal = true;
        }
    }
    test_t1_fast_skip_reprobe_baseline();
    test_t2_high_hit_standdown_preserves_gpu_us();
    test_t3_steady_refine_anti_chatter();
    test_t4_dual_gpu_120s_cooldown_and_mask();
    test_t5_cross_attempt_warmup_ramp_suppress();
    test_t6_frozen_steady_still_reprobes_and_stands_down();
    test_t7_lockstep_armed_and_hit_aware_slow_cpu();
    test_t8_reprobe_dma_confirm_before_standdown();
    test_t9_worker_pool_concurrent_release_restart();
    test_t10_cohort_reprobe_confirm_and_fault_reenable();
    test_t11_reprobe_dma_step_phase_drift_no_standdown();
    test_t12_reprobe_dma_r2_transient_13p7_no_oneshot_kill();
    test_t13_reprobe_dma_true_degradation_still_stands_down();
    test_t14_reprobe_cooldown_regime_shift_after_mild_loss();
    test_t15_dual_gpu_confirm_weighted_mean_r2_boundary();
    test_t16_dual_gpu_lowcache64_regression_still_blocked();
    test_t17_tensor_n2048_zero_task_fast_skip_and_reprobe_recovery();
    test_t18_dual_gpu_drift_no_peer_strike_leak();
    test_t19_clear_standdown_regime_shift_and_fast_skip_chain();
    test_t20_pregate_short_gen_zero_tax();
    test_t21_pregate_high_hit_low_traffic_zero_tax();
    test_t21b_pregate_125b_96gb_low_pct_high_traffic();
    test_t22_pregate_idle_core_budget_admission();
    test_t23_pregate_dynamic_scaling_and_no_idle_yield();
    test_t24_pregate_gain_per_core_hurdle();
    test_t25_pregate_disable_preserves_v6_r3();
    test_t26_pregate_falsify_invariant(falsify_pregate);
    test_t27_pregate_marginal_backoff_and_cooldown(falsify_t27);
    test_t28_pregate_high_hit_l2_guard_and_thread_telemetry(falsify_t28);
    test_t29_pregate_elastic_cusum_window(falsify_t29);
    test_t30_p2_1_multitoken_and_prefill_isolation(falsify_p2_1);
    test_t31_p2_2_cold_start_and_peer_budget(falsify_p2_2);
    test_t32_p3_1_all_dma_only_clear_active_threads(falsify_p3_1);
    test_t33_p2_2_barrier_out_of_order_seq(falsify_p2_2_seq);
    test_t34_v71_winsorized_cusum(falsify_v71, falsify_v71_subnormal);
    test_t35_worker_pool_helper_fail_soft();

    if (falsify) {
        CHECK(false, "intentional --falsify-17kperf negative control");
    }
    std::printf("SUMMARY_MOE_CPU_POOL_ORACLE checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}

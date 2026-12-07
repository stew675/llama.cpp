// Deterministic CPU-only unit & randomized property test suite for
// ggml/src/ggml-cuda/moe-expert-cache-plan.h.
// Exercises initial marginal planning, cross-token dedup, the shadow-legacy
// re-arm/settle state machine (against a STANDALONE legacy SIZING=0 reference
// simulator, never reusing Pass 1 of moe_cache_plan_rearm_step), and the
// shadow shortfall / per-table settle accounting paths, with zero GPU calls.

#include "../ggml/src/ggml-cuda/moe-expert-cache-plan.h"
#include "../ggml/src/ggml-cuda/moe-arena-fit-plan.h"
#include "../ggml/src/ggml-cuda/moe-split-prefill-plan.h"
#include "../ggml/src/ggml-cuda/moe-split-cold-plan.h"
#include "../ggml/src/ggml-cuda/moe-split-sink-plan.h"
#include "../ggml/src/ggml-cuda/moe-host-pool-overflow-plan.h"
#include "../ggml/src/ggml-cuda/moe-span-ring-plan.h"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

// Release-active check: CHECK() compiles out under -DNDEBUG, so this test must never rely on it.
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                        \
        }                                                                        \
    } while (0)

static std::vector<uint64_t> make_zipf_heat(int n_experts, double alpha, uint64_t scale) {
    std::vector<uint64_t> h((size_t) n_experts, 0);
    for (int i = 0; i < n_experts; ++i) {
        const double w = 1.0 / std::pow((double) (i + 1), alpha);
        uint64_t v = (uint64_t) std::llround(w * (double) scale);
        if (v == 0) {
            v = 1;
        }
        h[(size_t) i] = v;
    }
    return h;
}

static void check_invariants(
        const std::vector<moe_cache_layer_plan_input> & layers,
        const std::vector<int64_t> &                    budget,
        const moe_cache_layer_plan_result &             res,
        bool                                            check_mass_vs_uniform = true) {
    CHECK(res.applied);
    CHECK(res.slots.size() == layers.size());
    std::vector<int64_t> used(budget.size(), 0);
    int n_ident = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & L = layers[i];
        const int    s = res.slots[i];
        if (L.uniform_s >= L.n_experts) {
            CHECK(s == L.n_experts);
        } else if (L.n_experts > 1) {
            CHECK(s <= L.n_experts - 1);
            CHECK(s >= L.min_s);
        }
        CHECK(s >= 1 && s <= L.n_experts);
        if (s == L.n_experts) {
            n_ident++;
        }
        for (size_t d = 0; d < budget.size(); ++d) {
            used[d] += (int64_t) s * L.dev_bytes[d];
        }
    }
    for (size_t d = 0; d < budget.size(); ++d) {
        CHECK(used[d] <= budget[d]);
    }
    CHECK(n_ident == res.n_identity);
    if (check_mass_vs_uniform) {
        CHECK(res.planned_mass_pct + 1e-9 >= res.uniform_mass_pct);
    }
}

// Standalone legacy SIZING=0 step directly mirroring moe-expert-cache.cu:9738-9791 (`settle_slots_locked`)
// and 9817-10105 (`moe_cache_rearm`).  Intentionally independent of `moe_cache_plan_rearm_step` Pass 1
// so any shadow-state drift is caught automatically.
struct legacy_rearm_state {
    std::vector<int>    rearm_slots;   // g_rearm_slots[L]
    std::vector<int>    cur_slots;     // live t.slots[L]
    std::vector<int>    settle_slots;  // g_settle_slots[L]
    std::vector<size_t> settle_avail;  // g_settle_avail[L]
};

static void run_standalone_legacy_rearm_step(
        legacy_rearm_state &       st,
        int                        n_exp,
        const std::vector<bool> &  stood,
        const std::vector<size_t> &lay_avail_now,
        const std::vector<size_t> &lay_ref_sizing,
        const std::vector<bool> &  lay_asked_less,
        bool                       steady_rearm,
        bool                       settle_allow) {
    const size_t n_layers = st.cur_slots.size();
    // Mirror `settle_slots_locked`: when `!steady_rearm || !settle_allow`, returns `base` EARLY
    // BEFORE updating `probe_avail`, so `g_settle_avail[L]` is NOT overwritten by `avail_now`!
    auto legacy_settle_slots = [&](size_t l, int base, size_t & probe_avail_out) -> int {
        if (!steady_rearm || base <= 0 || !settle_allow) {
            return base;  // early return: probe_avail_out unchanged!
        }
        const size_t avail_now = lay_avail_now[l];
        const size_t ref       = st.settle_avail[l] > 0 ? st.settle_avail[l] : lay_ref_sizing[l];
        probe_avail_out        = avail_now;
        if (ref == 0 || avail_now <= ref || lay_asked_less[l]) {
            return base;
        }
        int want = (int) ((double) base * ((double) avail_now / (double) ref));
        if (want > n_exp) {
            want = n_exp;
        }
        return want > base ? want : base;
    };

    for (size_t l = 0; l < n_layers; ++l) {
        const int cur_eff = stood[l] ? 0 : st.cur_slots[l];
        bool in_by_layer  = stood[l];
        if (!in_by_layer && steady_rearm && cur_eff > 0 && cur_eff < n_exp && st.rearm_slots[l] > 0) {
            const int base = st.settle_slots[l] > 0 ? st.settle_slots[l] : std::max(st.rearm_slots[l], cur_eff);
            size_t dummy = st.settle_avail[l];
            if (legacy_settle_slots(l, base, dummy) > base) {
                in_by_layer = true;
            }
        }
        if (in_by_layer && st.rearm_slots[l] > 0) {
            const int base = st.settle_slots[l] > 0 ? st.settle_slots[l] : st.rearm_slots[l];
            size_t probe_avail = st.settle_avail[l];
            const int want = legacy_settle_slots(l, base, probe_avail);
            st.cur_slots[l]    = want;
            st.settle_slots[l] = want;
            st.settle_avail[l] = probe_avail;
        } else {
            st.cur_slots[l] = cur_eff;
        }
    }
}

static void test_cold_start() {
    std::vector<moe_cache_layer_plan_input> layers(4);
    for (int i = 0; i < 4; ++i) {
        layers[i].layer     = i;
        layers[i].n_experts = 64;
        layers[i].uniform_s = 32;
        layers[i].min_s     = 16;
        layers[i].dev_bytes = { 1024 };
        layers[i].heat.assign(64, 0);
    }
    const auto res = moe_cache_plan_marginal_slots(layers, { 4 * 32 * 1024 });
    CHECK(!res.applied);
    std::printf("[PASS] test_cold_start\n");
}

static void test_single_gpu_48_layers_skewed_and_determinism() {
    const int n_layers  = 48;
    const int n_experts = 512;
    const int uni_s     = 240;
    const int min_s     = 80;
    const int64_t eb    = 1500 * 1024;

    std::vector<moe_cache_layer_plan_input> layers((size_t) n_layers);
    for (int l = 0; l < n_layers; ++l) {
        layers[l].layer     = l;
        layers[l].n_experts = n_experts;
        layers[l].uniform_s = uni_s;
        layers[l].min_s     = min_s;
        layers[l].dev_bytes = { eb };
        const double alpha = (l % 3 == 0) ? 1.8 : ((l % 3 == 1) ? 1.0 : 0.3);
        layers[l].heat = make_zipf_heat(n_experts, alpha, 100000);
    }
    const std::vector<int64_t> budget = { (int64_t) n_layers * uni_s * eb };
    const auto res = moe_cache_plan_marginal_slots(layers, budget);
    check_invariants(layers, budget, res);
    CHECK(res.planned_mass_pct > res.uniform_mass_pct + 0.5);
    CHECK(res.min_slots >= min_s);
    CHECK(res.max_slots > uni_s && res.max_slots <= n_experts - 1);
    CHECK(res.n_identity == 0);

    std::vector<moe_cache_layer_plan_input> rev(layers.rbegin(), layers.rend());
    const auto res_rev = moe_cache_plan_marginal_slots(rev, budget);
    check_invariants(rev, budget, res_rev);
    for (int l = 0; l < n_layers; ++l) {
        CHECK(res.slots[(size_t) l] == res_rev.slots[(size_t) (n_layers - 1 - l)]);
    }
    std::printf("[PASS] test_single_gpu_48_layers: min/med/max=%d/%d/%d identity=%d prior %.2f%% -> %.2f%% (+%.2f pp)\n",
                res.min_slots, res.med_slots, res.max_slots, res.n_identity,
                res.uniform_mass_pct, res.planned_mass_pct, res.planned_mass_pct - res.uniform_mass_pct);
}

static void test_p0_identity_state_preservation() {
    {
        std::vector<moe_cache_layer_plan_input> layers(4);
        for (int l = 0; l < 4; ++l) {
            layers[l].layer     = l;
            layers[l].n_experts = 64;
            layers[l].uniform_s = 44;
            layers[l].min_s     = 16;
            layers[l].dev_bytes = { 4096 };
            layers[l].heat.assign(64, 0);
            if (l < 2) {
                for (int e = 0; e < 64; ++e) layers[l].heat[e] = 1000;
            } else {
                for (int e = 0; e < 16; ++e) layers[l].heat[e] = 100000;
                for (int e = 16; e < 64; ++e) layers[l].heat[e] = 1;
            }
        }
        const std::vector<int64_t> budget = { 4 * 44 * 4096 };
        const auto res = moe_cache_plan_marginal_slots(layers, budget);
        check_invariants(layers, budget, res);
        CHECK(res.slots[0] == 63 && res.slots[1] == 63);
        CHECK(res.n_identity == 0);
        CHECK(res.slots[2] == 25 && res.slots[3] == 25);
        std::printf("[PASS] test_p0_no_promotion: slots=[%d,%d,%d,%d] identity=%d\n",
                    res.slots[0], res.slots[1], res.slots[2], res.slots[3], res.n_identity);
    }

    {
        std::vector<moe_cache_layer_plan_input> layers(4);
        for (int l = 0; l < 4; ++l) {
            layers[l].layer     = l;
            layers[l].n_experts = 64;
            layers[l].uniform_s = (l < 2) ? 64 : 44;
            layers[l].min_s     = 16;
            layers[l].dev_bytes = (l < 2) ? std::vector<int64_t>{ 4096, 0 } : std::vector<int64_t>{ 0, 4096 };
            layers[l].heat.assign(64, 0);
            if (l == 0 || l == 3) {
                for (int e = 0; e < 16; ++e) layers[l].heat[e] = 100000;
                for (int e = 16; e < 64; ++e) layers[l].heat[e] = 1;
            } else {
                for (int e = 0; e < 64; ++e) layers[l].heat[e] = 1000;
            }
        }
        const std::vector<int64_t> budget = { 2 * 64 * 4096, 2 * 44 * 4096 };
        const auto res = moe_cache_plan_marginal_slots(layers, budget);
        check_invariants(layers, budget, res);
        CHECK(res.slots[0] == 64 && res.slots[1] == 64);
        CHECK(res.slots[2] == 63 && res.slots[3] == 25);
        CHECK(res.n_identity == 2);
        std::printf("[PASS] test_p0_no_demotion_mixed_dev: slots=[%d,%d,%d,%d] identity=%d\n",
                    res.slots[0], res.slots[1], res.slots[2], res.slots[3], res.n_identity);
    }
}

static void test_heterogeneous_dev_bytes_kills_mutation_c() {
    std::vector<moe_cache_layer_plan_input> layers(2);
    for (int l = 0; l < 2; ++l) {
        layers[l].layer     = l;
        layers[l].n_experts = 64;
        layers[l].uniform_s = 32;
        layers[l].min_s     = 16;
        layers[l].dev_bytes = { (l == 0) ? 1024 : 4096 };
        layers[l].heat      = make_zipf_heat(64, 0.5, 10000);
    }
    const std::vector<int64_t> budget = { 32 * 1024 + 32 * 4096 };
    const auto res = moe_cache_plan_marginal_slots(layers, budget);
    check_invariants(layers, budget, res);
    CHECK(res.slots[0] > res.slots[1]);
    CHECK(res.slots[0] > 32 && res.slots[1] < 32);
    std::printf("[PASS] test_heterogeneous_dev_bytes: slots=[%d,%d]\n", res.slots[0], res.slots[1]);
}

static void test_indivisible_remainder_determinism_kills_mutation_d() {
    std::vector<moe_cache_layer_plan_input> fwd(4);
    for (int l = 0; l < 4; ++l) {
        fwd[l].layer     = l;
        fwd[l].n_experts = 64;
        fwd[l].uniform_s = 32;
        fwd[l].min_s     = 16;
        fwd[l].dev_bytes = { 1024 };
        fwd[l].heat      = make_zipf_heat(64, 1.0, 10000);
    }
    std::vector<moe_cache_layer_plan_input> rev(fwd.rbegin(), fwd.rend());
    const std::vector<int64_t> budget = { (4 * 32 + 1) * 1024 };

    const auto res_fwd = moe_cache_plan_marginal_slots(fwd, budget);
    const auto res_rev = moe_cache_plan_marginal_slots(rev, budget);
    check_invariants(fwd, budget, res_fwd);
    check_invariants(rev, budget, res_rev);

    CHECK(res_fwd.slots[0] == 33 && res_fwd.slots[1] == 32 && res_fwd.slots[2] == 32 && res_fwd.slots[3] == 32);
    CHECK(res_rev.slots[3] == 33 && res_rev.slots[2] == 32 && res_rev.slots[1] == 32 && res_rev.slots[0] == 32);
    std::printf("[PASS] test_indivisible_remainder_determinism\n");
}

static void test_mixed_heated_and_unheated_partial_prior() {
    std::vector<moe_cache_layer_plan_input> layers(4);
    for (int l = 0; l < 4; ++l) {
        layers[l].layer     = l;
        layers[l].n_experts = 64;
        layers[l].uniform_s = 32;
        layers[l].min_s     = 16;
        layers[l].dev_bytes = { 1024 };
        if (l < 2) {
            layers[l].heat = make_zipf_heat(64, 1.8, 100000);
        } else {
            layers[l].heat.assign(64, 0);
        }
    }
    const std::vector<int64_t> budget = { 4 * 32 * 1024 };
    const auto res = moe_cache_plan_marginal_slots(layers, budget);
    check_invariants(layers, budget, res, false);
    int total = 0;
    for (int s : res.slots) total += s;
    CHECK(total == 128);
    CHECK(res.slots[2] <= 63 && res.slots[3] <= 63 && res.n_identity == 0);
    std::printf("[PASS] test_mixed_heated_and_unheated\n");
}

static void test_edge_cases_fallback() {
    {
        std::vector<moe_cache_layer_plan_input> one(1);
        one[0].layer = 0; one[0].n_experts = 64; one[0].uniform_s = 32; one[0].min_s = 16;
        one[0].dev_bytes = { 1024 }; one[0].heat = make_zipf_heat(64, 1.0, 1000);
        CHECK(!moe_cache_plan_marginal_slots(one, { 32 * 1024 }).applied);
    }
    {
        std::vector<moe_cache_layer_plan_input> full(2);
        for (int l = 0; l < 2; ++l) {
            full[l].layer = l; full[l].n_experts = 64; full[l].uniform_s = 64; full[l].min_s = 16;
            full[l].dev_bytes = { 1024 }; full[l].heat = make_zipf_heat(64, 1.0, 1000);
        }
        CHECK(!moe_cache_plan_marginal_slots(full, { 2 * 64 * 1024 }).applied);
    }
    {
        std::vector<moe_cache_layer_plan_input> layers(2);
        for (int l = 0; l < 2; ++l) {
            layers[l].layer = l; layers[l].n_experts = 64; layers[l].uniform_s = 32; layers[l].min_s = 40;
            layers[l].dev_bytes = { 1024 }; layers[l].heat = make_zipf_heat(64, 1.0, 1000);
        }
        CHECK(!moe_cache_plan_marginal_slots(layers, { 2 * 32 * 1024 }).applied);
    }
    std::printf("[PASS] test_edge_cases_fallback\n");
}

static void test_steady_rearm_sticky_floor_and_p0_cap() {
    std::vector<moe_cache_layer_plan_input> init_in(4);
    for (int l = 0; l < 4; ++l) {
        init_in[l].layer     = l;
        init_in[l].n_experts = 64;
        init_in[l].uniform_s = 40;
        init_in[l].min_s     = 16;
        init_in[l].dev_bytes = { 4096 };
        init_in[l].heat      = make_zipf_heat(64, (l == 0) ? 0.2 : ((l == 1) ? 0.5 : ((l == 2) ? 1.0 : 2.0)), 100000);
    }
    const std::vector<int64_t> init_budget = { 4 * 40 * 4096 };
    const auto r1 = moe_cache_plan_marginal_slots(init_in, init_budget);
    check_invariants(init_in, init_budget, r1);

    std::vector<moe_cache_layer_plan_input> rearm_in = init_in;
    for (int l = 0; l < 4; ++l) {
        rearm_in[l].uniform_s = 52;
        rearm_in[l].min_s     = r1.slots[(size_t) l];
    }
    const std::vector<int64_t> rearm_budget = { 4 * 52 * 4096 };
    const auto r2 = moe_cache_plan_marginal_slots(rearm_in, rearm_budget);
    check_invariants(rearm_in, rearm_budget, r2, false);
    int sum2 = 0;
    for (int l = 0; l < 4; ++l) {
        CHECK(r2.slots[(size_t) l] >= r1.slots[(size_t) l]);
        CHECK(r2.slots[(size_t) l] <= 63);
        sum2 += r2.slots[(size_t) l];
    }
    CHECK(sum2 == 208 && r2.n_identity == 0);
    std::printf("[PASS] test_steady_rearm_sticky_floor\n");
}

static void test_multi_gpu_layer_and_tensor_splits() {
    {
        std::vector<moe_cache_layer_plan_input> layers(8);
        for (int l = 0; l < 8; ++l) {
            layers[l].layer     = l;
            layers[l].n_experts = 128;
            layers[l].uniform_s = (l < 4) ? 40 : 96;
            layers[l].min_s     = 16;
            layers[l].dev_bytes = (l < 4) ? std::vector<int64_t>{ 1024, 0 } : std::vector<int64_t>{ 0, 1024 };
            layers[l].heat      = make_zipf_heat(128, (l % 2 == 0) ? 1.6 : 0.4, 50000);
        }
        const std::vector<int64_t> budget = { 4 * 40 * 1024, 4 * 96 * 1024 };
        const auto res = moe_cache_plan_marginal_slots(layers, budget);
        check_invariants(layers, budget, res);
        int sum0 = res.slots[0] + res.slots[1] + res.slots[2] + res.slots[3];
        int sum1 = res.slots[4] + res.slots[5] + res.slots[6] + res.slots[7];
        CHECK(sum0 == 160 && sum1 == 384 && res.n_identity == 0);
    }
    {
        std::vector<moe_cache_layer_plan_input> layers(6);
        for (int l = 0; l < 6; ++l) {
            layers[l].layer     = l;
            layers[l].n_experts = 128;
            layers[l].uniform_s = 60;
            layers[l].min_s     = 20;
            layers[l].dev_bytes = { 512, 512 };
            layers[l].heat      = make_zipf_heat(128, (l < 3) ? 1.7 : 0.35, 50000);
        }
        const std::vector<int64_t> budget = { 6 * 60 * 512, 6 * 90 * 512 };
        const auto res = moe_cache_plan_marginal_slots(layers, budget);
        check_invariants(layers, budget, res);
        int total_s = 0;
        for (int s : res.slots) total_s += s;
        CHECK(total_s == 360 && res.n_identity == 0);
    }
    std::printf("[PASS] test_multi_gpu_layer_and_tensor_splits\n");
}

static void test_infeasible_floor_fails_soft() {
    std::vector<moe_cache_layer_plan_input> layers(2);
    for (int l = 0; l < 2; ++l) {
        layers[l].layer     = l;
        layers[l].n_experts = 64;
        layers[l].uniform_s = 32;
        layers[l].min_s     = 16;
        layers[l].dev_bytes = { 1000 };
        layers[l].heat      = make_zipf_heat(64, 1.0, 1000);
    }
    CHECK(!moe_cache_plan_marginal_slots(layers, { 10 * 1000 }).applied);
    std::printf("[PASS] test_infeasible_floor_fails_soft\n");
}

static void test_dedup_ids_and_wraparound() {
    std::vector<uint32_t> seen;
    uint32_t              gen = 0;
    std::vector<int32_t>  out;

    const std::vector<int32_t> raw = { 5, 12, 3, 5, 12, 99, -1, 512, 3, 7, 99, 0 };
    moe_cache_dedup_ids(raw, 512, seen, gen, out);
    CHECK((out == std::vector<int32_t>{ 5, 12, 3, 99, 7, 0 }));

    gen = std::numeric_limits<uint32_t>::max() - 1;
    moe_cache_dedup_ids({ 5, 5, 1 }, 512, seen, gen, out);
    CHECK(gen == std::numeric_limits<uint32_t>::max() && (out == std::vector<int32_t>{ 5, 1 }));

    moe_cache_dedup_ids({ 5, 1, 5, 2 }, 512, seen, gen, out);
    CHECK(gen == 1 && (out == std::vector<int32_t>{ 5, 1, 2 }));

    moe_cache_dedup_ids({ 2, 2, 0 }, 512, seen, gen, out);
    CHECK(gen == 2 && (out == std::vector<int32_t>{ 2, 0 }));

    std::printf("[PASS] test_dedup_ids_and_wraparound\n");
}

// Targeted Cycle-2 P0 (Modes A, B, C) + Cycle-3 P1-1 (!settle_allow stood-down -> re-opened full drop) tests.
static void test_rearm_modes_a_b_c_and_stood_down_drift() {
    // Mode A: post-drop ratio=1.40 brings legacy_uni=512 on ALL layers -> PR-1 MUST promote all 4/4 to 512!
    {
        const int64_t eb = 4096;
        const size_t  a0 = (size_t) (4 * 380 * eb);
        const size_t  a1 = (size_t) (4 * 532 * eb);
        std::vector<moe_cache_rearm_layer_input> in(4);
        for (int l = 0; l < 4; ++l) {
            in[l].layer              = l;
            in[l].n_experts          = 512;
            in[l].cur_slots          = (l < 2) ? 511 : 249;
            in[l].sizing_slots       = in[l].cur_slots;
            in[l].shadow_rearm_slots = 380;
            in[l].shadow_cur_slots   = 380;
            in[l].avail_now          = a1;
            in[l].ref_sizing         = a0;
            in[l].all_slab           = true;
            in[l].dev_bytes          = { eb };
            in[l].heat               = make_zipf_heat(512, (l < 2) ? 0.2 : 1.8, 100000);
        }
        const auto rr1 = moe_cache_plan_rearm_step(in, { (int64_t) a1 }, true, true, true, true);
        CHECK(rr1.all_shadow_full);
        for (int l = 0; l < 4; ++l) {
            CHECK(rr1.layers[(size_t) l].want_slots == 512);
            CHECK(rr1.layers[(size_t) l].touch);
            CHECK(rr1.layers[(size_t) l].shadow_is_identity);
        }
    }

    // Mode B: 2-GPU -sm layer; dev0 grows +10% (380->418), dev1 shrinks -5% -> fallback MUST clamp 511 -> 511!
    {
        const int64_t eb = 4096;
        const size_t  a0_d0 = (size_t) (2 * 380 * eb);
        const size_t  a1_d0 = (size_t) (2 * 418 * eb);
        const size_t  a0_d1 = (size_t) (2 * 380 * eb);
        const size_t  a1_d1 = (size_t) (2 * 360 * eb);
        std::vector<moe_cache_rearm_layer_input> in(4);
        for (int l = 0; l < 4; ++l) {
            const bool d0 = (l < 2);
            in[l].layer              = l;
            in[l].n_experts          = 512;
            in[l].cur_slots          = (l % 2 == 0) ? 511 : 249;
            in[l].sizing_slots       = in[l].cur_slots;
            in[l].shadow_rearm_slots = 380;
            in[l].shadow_cur_slots   = 380;
            in[l].avail_now          = d0 ? a1_d0 : a1_d1;
            in[l].ref_sizing         = d0 ? a0_d0 : a0_d1;
            in[l].all_slab           = true;
            in[l].dev_bytes          = d0 ? std::vector<int64_t>{ eb, 0 } : std::vector<int64_t>{ 0, eb };
            in[l].heat               = make_zipf_heat(512, (l % 2 == 0) ? 0.2 : 1.8, 100000);
        }
        const auto rr1 = moe_cache_plan_rearm_step(in, { (int64_t) a1_d0, (int64_t) a1_d1 }, true, true, true, true);
        CHECK(!rr1.marginal_applied);
        for (int l = 0; l < 4; ++l) {
            const int s1 = rr1.layers[(size_t) l].touch ? rr1.layers[(size_t) l].want_slots : in[(size_t) l].cur_slots;
            CHECK(!rr1.layers[(size_t) l].shadow_is_identity && s1 <= 511);
        }
    }

    // Mode C: shadow-driven settle_decide agrees with SIZING=0 where skewed live slots would disagree.
    {
        std::vector<std::vector<uint64_t>> heats(4, std::vector<uint64_t>(512, 100));
        std::vector<int> ne(4, 512);
        std::vector<int> s_legacy = { 380, 380, 380, 380 };
        std::vector<int> s_skewed = { 511, 511, 249, 249 };
        double g_leg = 0.0, g_skew = 0.0;
        const bool a_leg  = moe_cache_shadow_settle_decide_gain(heats, ne, s_legacy, 1.40, 20.0, &g_leg);
        const bool a_skew = moe_cache_shadow_settle_decide_gain(heats, ne, s_skewed, 1.40, 20.0, &g_skew);
        CHECK(a_leg && !a_skew && g_leg > 20.0 && g_skew < 20.0);
    }

    // Cycle-3 P1-1 regression: 2-drop sequence with stood-down layer under `!settle_allow` on Drop 1,
    // followed by re-opened `settle_allow == true` at 1.40x capacity on Drop 2.
    // Real legacy SIZING=0 keeps `g_settle_avail = 0` on Drop 1 -> Drop 2 computes 380 * 1.40 = 512 (identity!).
    // Old buggy shadow code set `next_shadow_avail = 1.05 * a0` on Drop 1 -> Drop 2 computed 380 * (1.40/1.05) = 506 < 512!
    {
        const int64_t eb = 4096;
        const size_t  a0 = (size_t) (4 * 380 * eb);
        const size_t  a1 = (size_t) ((double) a0 * 1.05);  // Drop 1: small growth, settle_allow == false
        const size_t  a2 = (size_t) ((double) a0 * 1.40);  // Drop 2: re-opened growth, settle_allow == true

        legacy_rearm_state leg;
        leg.rearm_slots  = { 380, 380, 380, 380 };
        leg.cur_slots    = { 380, 380, 380, 380 };
        leg.settle_slots = { -1, -1, -1, -1 };
        leg.settle_avail = { 0, 0, 0, 0 };

        std::vector<moe_cache_rearm_layer_input> d1_in(4);
        for (int l = 0; l < 4; ++l) {
            d1_in[l].layer              = l;
            d1_in[l].n_experts          = 512;
            d1_in[l].stood_down         = (l == 3);  // layer 3 stood down during prefill!
            d1_in[l].cur_slots          = (l == 3) ? 0 : ((l < 2) ? 511 : 249);
            d1_in[l].sizing_slots       = (l < 2) ? 511 : 249;
            d1_in[l].shadow_rearm_slots = 380;
            d1_in[l].shadow_cur_slots   = 380;
            d1_in[l].avail_now          = a1;
            d1_in[l].ref_sizing         = a0;
            d1_in[l].all_slab           = true;
            d1_in[l].dev_bytes          = { eb };
            d1_in[l].heat               = make_zipf_heat(512, (l < 2) ? 0.2 : 1.8, 100000);
        }

        // Drop 1: settle_allow = false
        run_standalone_legacy_rearm_step(
                leg, 512, { false, false, false, true },
                { a1, a1, a1, a1 }, { a0, a0, a0, a0 }, { false, false, false, false },
                /*steady_rearm=*/true, /*settle_allow=*/false);
        const auto rr1 = moe_cache_plan_rearm_step(d1_in, { (int64_t) a1 }, true, false, true, true);
        CHECK(leg.settle_avail[3] == 0);
        CHECK(rr1.layers[3].next_shadow_avail == 0);  // FAILS on old code (was a1)!

        // Drop 2: settle_allow = true at 1.40x capacity
        run_standalone_legacy_rearm_step(
                leg, 512, { false, false, false, false },
                { a2, a2, a2, a2 }, { a0, a0, a0, a0 }, { false, false, false, false },
                /*steady_rearm=*/true, /*settle_allow=*/true);

        std::vector<moe_cache_rearm_layer_input> d2_in = d1_in;
        for (int l = 0; l < 4; ++l) {
            d2_in[l].stood_down          = false;
            d2_in[l].cur_slots           = rr1.layers[(size_t) l].touch ? rr1.layers[(size_t) l].want_slots : d1_in[(size_t) l].cur_slots;
            d2_in[l].settle_slots        = rr1.layers[(size_t) l].touch ? rr1.layers[(size_t) l].want_slots : -1;
            d2_in[l].settle_avail        = 0;
            d2_in[l].shadow_cur_slots    = rr1.layers[(size_t) l].next_shadow_cur;
            d2_in[l].shadow_settle_slots = rr1.layers[(size_t) l].next_shadow_settle;
            d2_in[l].shadow_settle_avail = rr1.layers[(size_t) l].next_shadow_avail;
            d2_in[l].avail_now           = a2;
        }
        const auto rr2 = moe_cache_plan_rearm_step(d2_in, { (int64_t) a2 }, true, true, true, true);
        for (int l = 0; l < 4; ++l) {
            CHECK(leg.cur_slots[(size_t) l] == 512);
            CHECK(rr2.layers[(size_t) l].shadow_is_identity);
            CHECK(rr2.layers[(size_t) l].want_slots == 512);  // layer 3 FAILS on old code (was 506 -> capped <= 511)!
        }
    }

    std::printf("[PASS] test_rearm_modes_a_b_c_and_stood_down_drift\n");
}

// Randomized multi-step CPU property test using a STANDALONE legacy SIZING=0 reference simulator
// (never reusing Pass 1 of `moe_cache_plan_rearm_step`), covering 300 random multi-device topologies
// x 8 random drop/growth/shrink/stand-down steps (including stood-down layers when !settle_allow).
static void test_randomized_shadow_identity_property() {
    std::mt19937_64 rng(0xC0FFEE559ULL);
    auto rand_int = [&](int lo, int hi) -> int {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    auto rand_dbl = [&](double lo, double hi) -> double {
        return std::uniform_real_distribution<double>(lo, hi)(rng);
    };

    const int n_scenarios = 300;
    const int n_steps     = 8;
    int total_steps       = 0;
    int mode_a_hits       = 0;
    int mode_b_hits       = 0;
    int marginal_hits     = 0;
    int stood_disallow    = 0;

    for (int sc = 0; sc < n_scenarios; ++sc) {
        const int  n_dev    = rand_int(1, 4);
        const bool is_tens  = (n_dev > 1) && (rand_int(0, 1) == 1);
        const int  n_layers = rand_int(2, 24);
        const int  ne_choices[4] = { 32, 64, 128, 512 };
        const int  n_exp    = ne_choices[rand_int(0, 3)];
        const bool steady_on = (rand_int(0, 9) != 0);
        const bool heat_on   = (rand_int(0, 9) != 0);
        const double min_gain_pp = rand_dbl(0.5, 12.0);  // wider range exercises !settle_allow frequently

        std::vector<std::vector<int64_t>> dev_bytes((size_t) n_layers, std::vector<int64_t>((size_t) n_dev, 0));
        std::vector<std::vector<uint64_t>> heats((size_t) n_layers);
        std::vector<int> layer_ne((size_t) n_layers, n_exp);
        std::vector<int64_t> dev_one_bytes((size_t) n_dev, 0);

        for (int l = 0; l < n_layers; ++l) {
            const int64_t base_eb = 1024 * (int64_t) rand_int(1, 4);
            if (is_tens) {
                for (int d = 0; d < n_dev; ++d) {
                    dev_bytes[(size_t) l][(size_t) d] = base_eb;
                    dev_one_bytes[(size_t) d] += base_eb;
                }
            } else {
                const int d = l % n_dev;
                dev_bytes[(size_t) l][(size_t) d] = base_eb;
                dev_one_bytes[(size_t) d] += base_eb;
            }
            const int hkind = rand_int(0, 4);
            if (!heat_on || hkind == 0) {
                heats[(size_t) l].assign((size_t) n_exp, 0);
            } else if (hkind == 1) {
                heats[(size_t) l].assign((size_t) n_exp, 1000);
            } else {
                heats[(size_t) l] = make_zipf_heat(n_exp, rand_dbl(0.2, 2.2), 100000);
            }
        }

        std::vector<size_t> init_avail((size_t) n_dev, 0);
        std::vector<bool>   asked_less_d((size_t) n_dev, false);
        std::vector<int>    slots_d((size_t) n_dev, 0);
        std::vector<int64_t> init_budget((size_t) n_dev, 0);
        for (int d = 0; d < n_dev; ++d) {
            if (dev_one_bytes[(size_t) d] == 0) {
                continue;
            }
            const double frac = (rand_int(0, 4) == 0) ? rand_dbl(1.0, 1.15) : rand_dbl(0.25, 0.95);
            int s = (int) std::floor((double) n_exp * frac);
            if (s < 4) s = 4;
            if (s > n_exp) s = n_exp;
            slots_d[(size_t) d] = s;
            init_avail[(size_t) d] = (size_t) ((int64_t) s * dev_one_bytes[(size_t) d]);
            init_budget[(size_t) d] = (int64_t) init_avail[(size_t) d];
            asked_less_d[(size_t) d] = (rand_int(0, 7) == 0);
        }

        std::vector<int> leg_init((size_t) n_layers, n_exp);
        for (int l = 0; l < n_layers; ++l) {
            int mn = n_exp;
            for (int d = 0; d < n_dev; ++d) {
                if (dev_bytes[(size_t) l][(size_t) d] > 0 && slots_d[(size_t) d] < mn) {
                    mn = slots_d[(size_t) d];
                }
            }
            leg_init[(size_t) l] = mn;
        }

        // Independent legacy SIZING=0 state
        legacy_rearm_state leg;
        leg.rearm_slots  = leg_init;
        leg.cur_slots    = leg_init;
        leg.settle_slots.assign((size_t) n_layers, -1);
        leg.settle_avail.assign((size_t) n_layers, 0);

        // PR-1 SIZING=1 + shadow state
        std::vector<int> pr1_rearm = leg_init;
        if (heat_on) {
            std::vector<moe_cache_layer_plan_input> p0((size_t) n_layers);
            for (int l = 0; l < n_layers; ++l) {
                p0[(size_t) l].layer     = l;
                p0[(size_t) l].n_experts = n_exp;
                p0[(size_t) l].uniform_s = leg_init[(size_t) l];
                p0[(size_t) l].min_s     = std::max(1, leg_init[(size_t) l] / 3);
                p0[(size_t) l].dev_bytes = dev_bytes[(size_t) l];
                p0[(size_t) l].heat      = heats[(size_t) l];
            }
            const auto r0 = moe_cache_plan_marginal_slots(p0, init_budget);
            if (r0.applied) {
                pr1_rearm = r0.slots;
            }
        }
        std::vector<int>    pr1_cur    = pr1_rearm;
        std::vector<int>    pr1_settle((size_t) n_layers, -1);
        std::vector<size_t> pr1_avail((size_t) n_layers, 0);
        std::vector<int>    sh_rearm   = leg_init;
        std::vector<int>    sh_cur     = leg_init;
        std::vector<int>    sh_settle((size_t) n_layers, -1);
        std::vector<size_t> sh_avail((size_t) n_layers, 0);

        for (int l = 0; l < n_layers; ++l) {
            CHECK((pr1_cur[(size_t) l] >= n_exp) == (leg.cur_slots[(size_t) l] >= n_exp));
        }

        bool   ref_decided = false, ref_allow = false;
        size_t ref_decided_at = 0;
        bool   pr1_decided = false, pr1_allow = false;
        size_t pr1_decided_at = 0;

        auto eval_decide = [&](const std::vector<size_t> & live_avail,
                               const std::vector<int> &    eff_slots,
                               bool &                      decided,
                               bool &                      allow,
                               size_t &                    decided_at) -> bool {
            size_t cap_now = 0;
            bool   any_d   = false;
            double ratio   = 1e9;
            for (int d = 0; d < n_dev; ++d) {
                if (init_avail[(size_t) d] == 0) continue;
                const size_t a = live_avail[(size_t) d];
                if (!any_d || a < cap_now) { cap_now = a; any_d = true; }
                double r = asked_less_d[(size_t) d] ? 1.0 : ((double) a / (double) init_avail[(size_t) d]);
                if (r < ratio) ratio = r;
            }
            if (!any_d || ratio >= 1e9) { decided = true; allow = false; return false; }
            if (decided) {
                const size_t grew = cap_now > decided_at ? cap_now - decided_at : 0;
                if (decided_at > 0 && grew >= decided_at / 20) {
                    decided = false;
                } else {
                    return allow;
                }
            }
            if (ratio <= 1.0) { return false; }
            decided    = true;
            decided_at = cap_now;
            allow = moe_cache_shadow_settle_decide_gain(heats, layer_ne, eff_slots, ratio, min_gain_pp);
            return allow;
        };

        for (int st = 0; st < n_steps; ++st) {
            total_steps++;
            std::vector<size_t>  live_avail((size_t) n_dev, 0);
            std::vector<int64_t> live_budget((size_t) n_dev, 0);
            const int ev = rand_int(0, 5);
            for (int d = 0; d < n_dev; ++d) {
                if (init_avail[(size_t) d] == 0) continue;
                double mult = 1.0;
                if (ev == 0)      mult = rand_dbl(1.02, 1.15);  // small growth (often !settle_allow)
                else if (ev == 1) mult = rand_dbl(1.35, 3.00);  // big growth (Mode A + re-open)
                else if (ev == 2) mult = (d % 2 == 0) ? rand_dbl(1.05, 1.50) : rand_dbl(0.80, 0.98);  // Mode B
                else if (ev == 3) mult = rand_dbl(0.85, 1.00);  // shrink / no-op
                else if (ev == 4) mult = 1.005;                 // tiny +0.5% growth
                else              mult = rand_dbl(0.95, 2.20);
                live_avail[(size_t) d] = (size_t) std::max<double>(1.0, (double) init_avail[(size_t) d] * mult);
                const size_t eff_a = asked_less_d[(size_t) d] ? init_avail[(size_t) d] : live_avail[(size_t) d];
                live_budget[(size_t) d] = (int64_t) eff_a;
            }

            std::vector<bool> stood((size_t) n_layers, false);
            bool any_stood = false;
            for (int l = 0; l < n_layers; ++l) {
                stood[(size_t) l] = (rand_int(0, 3) == 0);
                if (stood[(size_t) l]) any_stood = true;
            }

            std::vector<int> ref_eff((size_t) n_layers, 0);
            std::vector<int> pr1_eff((size_t) n_layers, 0);
            for (int l = 0; l < n_layers; ++l) {
                ref_eff[(size_t) l] = stood[(size_t) l] ? 0 : leg.cur_slots[(size_t) l];
                pr1_eff[(size_t) l] = stood[(size_t) l] ? 0 : sh_cur[(size_t) l];
            }
            const bool a0 = steady_on ? eval_decide(live_avail, ref_eff, ref_decided, ref_allow, ref_decided_at) : false;
            const bool a1 = steady_on ? eval_decide(live_avail, pr1_eff, pr1_decided, pr1_allow, pr1_decided_at) : false;
            CHECK(a0 == a1);
            if (any_stood && !a0) stood_disallow++;

            std::vector<size_t> lay_avail((size_t) n_layers, 0);
            std::vector<size_t> lay_ref((size_t) n_layers, 0);
            std::vector<bool>   lay_ask((size_t) n_layers, false);
            std::vector<moe_cache_rearm_layer_input> in1((size_t) n_layers);
            for (int l = 0; l < n_layers; ++l) {
                size_t av_l = (size_t) -1, ref_l = (size_t) -1;
                bool ask_l = false;
                for (int d = 0; d < n_dev; ++d) {
                    if (dev_bytes[(size_t) l][(size_t) d] > 0) {
                        if (live_avail[(size_t) d] < av_l) av_l = live_avail[(size_t) d];
                        if (init_avail[(size_t) d] < ref_l) ref_l = init_avail[(size_t) d];
                        if (asked_less_d[(size_t) d]) ask_l = true;
                    }
                }
                lay_avail[(size_t) l] = av_l;
                lay_ref[(size_t) l]   = ref_l;
                lay_ask[(size_t) l]   = ask_l;

                in1[(size_t) l].layer               = l;
                in1[(size_t) l].n_experts           = n_exp;
                in1[(size_t) l].stood_down          = stood[(size_t) l];
                in1[(size_t) l].cur_slots           = stood[(size_t) l] ? 0 : pr1_cur[(size_t) l];
                in1[(size_t) l].sizing_slots        = pr1_rearm[(size_t) l];
                in1[(size_t) l].settle_slots        = pr1_settle[(size_t) l];
                in1[(size_t) l].settle_avail        = pr1_avail[(size_t) l];
                in1[(size_t) l].shadow_rearm_slots  = sh_rearm[(size_t) l];
                in1[(size_t) l].shadow_settle_slots = sh_settle[(size_t) l];
                in1[(size_t) l].shadow_cur_slots    = sh_cur[(size_t) l];
                in1[(size_t) l].shadow_settle_avail = sh_avail[(size_t) l];
                in1[(size_t) l].avail_now           = av_l;
                in1[(size_t) l].ref_sizing          = ref_l;
                in1[(size_t) l].asked_less          = ask_l;
                in1[(size_t) l].all_slab            = true;
                in1[(size_t) l].dev_bytes           = dev_bytes[(size_t) l];
                in1[(size_t) l].heat                = heats[(size_t) l];
            }

            // Advance INDEPENDENT legacy SIZING=0 simulator and PR-1 production re-arm step
            run_standalone_legacy_rearm_step(leg, n_exp, stood, lay_avail, lay_ref, lay_ask, steady_on, a0);
            const auto rr1 = moe_cache_plan_rearm_step(in1, live_budget, steady_on, a1, true, heat_on);

            if (rr1.all_shadow_full) mode_a_hits++;
            if (rr1.marginal_applied) marginal_hits++;
            if (!rr1.marginal_applied && !rr1.all_shadow_full && a1) mode_b_hits++;

            std::vector<int64_t> used_bytes((size_t) n_dev, 0);
            for (int l = 0; l < n_layers; ++l) {
                const auto & d1 = rr1.layers[(size_t) l];
                const int prev_pr1 = stood[(size_t) l] ? 0 : pr1_cur[(size_t) l];

                if (d1.touch) {
                    pr1_cur[(size_t) l]    = d1.want_slots;
                    pr1_settle[(size_t) l] = d1.want_slots;
                    if (steady_on && a1) {
                        pr1_avail[(size_t) l] = lay_avail[(size_t) l];
                    }
                } else if (rr1.marginal_applied) {
                    if (pr1_settle[(size_t) l] <= 0) pr1_settle[(size_t) l] = prev_pr1;
                    pr1_avail[(size_t) l] = lay_avail[(size_t) l];
                }
                sh_cur[(size_t) l]    = d1.next_shadow_cur;
                sh_settle[(size_t) l] = d1.next_shadow_settle;
                sh_avail[(size_t) l]  = d1.next_shadow_avail;

                // Assert exact shadow-state & identity-bitmap equality against STANDALONE legacy SIZING=0!
                CHECK(sh_cur[(size_t) l]    == leg.cur_slots[(size_t) l]);
                CHECK(sh_settle[(size_t) l] == leg.settle_slots[(size_t) l]);
                CHECK(sh_avail[(size_t) l]  == leg.settle_avail[(size_t) l]);

                const bool id0 = (leg.cur_slots[(size_t) l] >= n_exp);
                const bool id1 = (pr1_cur[(size_t) l] >= n_exp);
                CHECK(id0 == id1);
                CHECK(id1 == d1.shadow_is_identity);
                if (!stood[(size_t) l]) {
                    CHECK(pr1_cur[(size_t) l] >= prev_pr1);
                }
                for (int d = 0; d < n_dev; ++d) {
                    used_bytes[(size_t) d] += (int64_t) pr1_cur[(size_t) l] * dev_bytes[(size_t) l][(size_t) d];
                }
            }
            if (rr1.marginal_applied) {
                for (int d = 0; d < n_dev; ++d) {
                    CHECK(used_bytes[(size_t) d] <= live_budget[(size_t) d]);
                }
            }
        }
    }
    std::printf("[PASS] test_randomized_shadow_identity_property: %d scenarios x %d steps (%d transitions; "
                "marginal=%d modeA_full=%d modeB_fallback=%d stood_disallow=%d), 100%% shadow+identity parity\n",
                n_scenarios, n_steps, total_steps, marginal_hits, mode_a_hits, mode_b_hits, stood_disallow);
}

static void test_baseline_switches_and_labels() {
    CHECK(moe_cache_sizing_default == true);
    CHECK(moe_cache_dedup_default == false);
    CHECK(std::string(moe_cache_sizing_label(false)) == "uniform");
    CHECK(std::string(moe_cache_sizing_label(true)) == "marginal");

    // DEDUP=0 baseline: the legacy access loop walks the raw used vector (duplicates included,
    // first-appearance order preserved); the opt-in helper collapses it to unique ids.
    const std::vector<int32_t> raw = { 4, 9, 4, 1, 9, 9, 7 };
    const std::vector<int32_t> legacy_access_seq = raw;
    CHECK((legacy_access_seq == std::vector<int32_t>{ 4, 9, 4, 1, 9, 9, 7 }));
    std::vector<uint32_t> seen;
    uint32_t              gen = 0;
    std::vector<int32_t>  uniq;
    moe_cache_dedup_ids(raw, 16, seen, gen, uniq);
    CHECK((uniq == std::vector<int32_t>{ 4, 9, 1, 7 }));

    // SIZING=0 baseline: the arena_sizing=false path must execute the legacy re-arm arithmetic
    // (and preserve identity promotion) with no marginal partitioning.
    const int64_t eb = 4096;
    const size_t  a0 = (size_t) (4 * 380 * eb);
    const size_t  a1 = (size_t) (4 * 532 * eb);
    std::vector<moe_cache_rearm_layer_input> in(4);
    for (int l = 0; l < 4; ++l) {
        in[l].layer              = l;
        in[l].n_experts          = 512;
        in[l].cur_slots          = 380;
        in[l].sizing_slots       = 380;
        in[l].shadow_rearm_slots = 380;
        in[l].shadow_cur_slots   = 380;
        in[l].avail_now          = a1;
        in[l].ref_sizing         = a0;
        in[l].all_slab           = true;
        in[l].dev_bytes          = { eb };
        in[l].heat               = make_zipf_heat(512, (l < 2) ? 0.2 : 1.8, 100000);
    }

    legacy_rearm_state leg;
    leg.rearm_slots  = { 380, 380, 380, 380 };
    leg.cur_slots    = { 380, 380, 380, 380 };
    leg.settle_slots = { -1, -1, -1, -1 };
    leg.settle_avail = { 0, 0, 0, 0 };
    run_standalone_legacy_rearm_step(leg, 512, { false, false, false, false },
            { a1, a1, a1, a1 }, { a0, a0, a0, a0 }, { false, false, false, false },
            /*steady_rearm=*/true, /*settle_allow=*/true);
    const auto rr = moe_cache_plan_rearm_step(in, { (int64_t) a1 }, true, true, /*arena_sizing=*/false, true);
    CHECK(!rr.marginal_applied);
    for (int l = 0; l < 4; ++l) {
        CHECK(rr.layers[(size_t) l].touch == true);
        CHECK(rr.layers[(size_t) l].want_slots == leg.cur_slots[(size_t) l]);
        CHECK(rr.layers[(size_t) l].next_shadow_cur == leg.cur_slots[(size_t) l]);
        CHECK(rr.layers[(size_t) l].next_shadow_settle == leg.settle_slots[(size_t) l]);
        CHECK(rr.layers[(size_t) l].next_shadow_avail == leg.settle_avail[(size_t) l]);
        CHECK(rr.layers[(size_t) l].shadow_is_identity == (leg.cur_slots[(size_t) l] >= 512));
    }
    std::printf("[PASS] test_baseline_switches_and_labels\n");
}

static void test_rearm_shortfall_shadow() {
    // Unit cases for the shortfall clamp helper.
    int sh_cur = 257;
    int sh_settle = 257;
    CHECK(moe_cache_shadow_apply_rearm_shortfall(true, 387, 95, sh_cur, sh_settle));
    CHECK(sh_cur == 95 && sh_settle == 95);

    // A shadow target already below the achieved count stays untouched (min(target, got)).
    sh_cur = 60;
    sh_settle = 60;
    CHECK(moe_cache_shadow_apply_rearm_shortfall(true, 387, 95, sh_cur, sh_settle));
    CHECK(sh_cur == 60 && sh_settle == 60);

    // An untouched shadow state must not be rewritten by a PR-1-only shortfall.
    sh_cur = 257;
    sh_settle = 257;
    CHECK(!moe_cache_shadow_apply_rearm_shortfall(false, 387, 95, sh_cur, sh_settle));
    CHECK(sh_cur == 257 && sh_settle == 257);

    // got == 0 collapses the shadow; got == want / want <= 0 are no-ops.
    sh_cur = 257;
    sh_settle = 257;
    CHECK(moe_cache_shadow_apply_rearm_shortfall(true, 387, 0, sh_cur, sh_settle));
    CHECK(sh_cur == 0 && sh_settle == 0);
    sh_cur = 257;
    sh_settle = 257;
    CHECK(!moe_cache_shadow_apply_rearm_shortfall(true, 387, 387, sh_cur, sh_settle));
    CHECK(sh_cur == 257 && sh_settle == 257);
    CHECK(!moe_cache_shadow_apply_rearm_shortfall(true, 0, 0, sh_cur, sh_settle));
    CHECK(sh_cur == 257 && sh_settle == 257);

    // End-to-end planner case: a stood-down layer (sizing 387, shadow 257) asks for 387 in the
    // no-growth fallback; an allocation returning 95 must land the shadow at 95, not 257.
    const int64_t eb = 4096;
    const size_t  a  = (size_t) (2 * 257 * eb);
    std::vector<moe_cache_rearm_layer_input> in(2);
    in[0].layer              = 0;
    in[0].n_experts          = 512;
    in[0].stood_down         = true;
    in[0].cur_slots          = 0;
    in[0].sizing_slots       = 387;
    in[0].settle_slots       = -1;
    in[0].settle_avail       = 0;
    in[0].shadow_rearm_slots = 257;
    in[0].shadow_cur_slots   = 257;
    in[0].shadow_settle_slots = -1;
    in[0].shadow_settle_avail = 0;
    in[0].avail_now          = a;
    in[0].ref_sizing         = a;
    in[0].all_slab           = true;
    in[0].dev_bytes          = { eb };
    in[0].heat               = make_zipf_heat(512, 1.0, 100000);
    in[1] = in[0];
    in[1].layer              = 1;
    in[1].stood_down         = false;
    in[1].cur_slots          = 257;
    in[1].sizing_slots       = 257;
    in[1].shadow_rearm_slots = 257;
    in[1].shadow_cur_slots   = 257;

    const auto rr = moe_cache_plan_rearm_step(in, { (int64_t) a }, true, /*settle_allow=*/false,
                                              /*arena_sizing=*/true, true);
    CHECK(!rr.marginal_applied);
    CHECK(rr.layers[0].touch && rr.layers[0].shadow_touch);
    CHECK(rr.layers[0].want_slots == 387);
    CHECK(rr.layers[0].next_shadow_cur == 257 && rr.layers[0].next_shadow_settle == 257);
    CHECK(!rr.layers[1].touch && !rr.layers[1].shadow_touch);
    CHECK(rr.layers[1].next_shadow_cur == 257);

    int shadow_cur    = rr.layers[0].next_shadow_cur;
    int shadow_settle = rr.layers[0].next_shadow_settle;
    CHECK(moe_cache_shadow_apply_rearm_shortfall(rr.layers[0].shadow_touch,
                                                  rr.layers[0].want_slots, 95, shadow_cur, shadow_settle));
    CHECK(shadow_cur == 95 && shadow_settle == 95);
    std::printf("[PASS] test_rearm_shortfall_shadow (387 -> 95 clamp; untouched layer preserved)\n");
}

static void test_alloc_initial_shortfall_shadow_sync() {
    // No marginal plan: shadow is the achieved uniform count (shortfall included).
    CHECK(moe_cache_shadow_alloc_slots(256, 200, 256, false) == 200);
    CHECK(moe_cache_shadow_alloc_slots(256, 256, 256, false) == 256);
    // Marginal plan applied and the layer met its plan request: keep the pre-plan uniform shadow
    // (even when the plan deliberately gives this layer fewer or more slots than uniform).
    CHECK(moe_cache_shadow_alloc_slots(257, 385, 385, true) == 257);
    CHECK(moe_cache_shadow_alloc_slots(257, 184, 184, true) == 257);
    // Marginal plan request fell short: clamp the shadow to the achieved count.
    CHECK(moe_cache_shadow_alloc_slots(257, 95, 387, true) == 95);
    CHECK(moe_cache_shadow_alloc_slots(257, 200, 387, true) == 200);
    CHECK(moe_cache_shadow_alloc_slots(257, 0, 387, true) == 0);
    CHECK(moe_cache_shadow_alloc_slots(100, 90, 95, true) == 90);
    CHECK(moe_cache_shadow_alloc_slots(100, 120, 95, true) == 100);
    CHECK(moe_cache_shadow_alloc_slots(257, -1, 387, true) == 0);
    std::printf("[PASS] test_alloc_initial_shortfall_shadow_sync\n");
}

static void test_shadow_settle_evict_per_table_and_bytes() {
    // Heterogeneous expert_bytes: a large-table surplus must not evict a small-table row, and
    // devices keep independent byte credits.
    {
        std::vector<moe_cache_shadow_evict_entry> e(4);
        e[0] = { 0, 921600, 400, 300, true };   // covered by its own class (400 >= 300)
        e[1] = { 0, 524800, 100, 300, true };   // 100 < 300 in its own class -> stays resident
        e[2] = { 0, 921600, 400, 300, false };  // intact -> shadow_cur regardless of credit
        e[3] = { 1, 524800, 300, 300, true };   // device 1 credit covers it
        const auto eff = moe_cache_shadow_eff_slots(e);
        CHECK(eff[0] == 0);
        CHECK(eff[1] == 300);
        CHECK(eff[2] == 300);
        CHECK(eff[3] == 0);
    }
    // Insufficient remainder is discarded rather than partially credited or carried forward.
    {
        // total credit = (150 + 150 + 150 + 10) * 1000 = 460 slots of bytes
        std::vector<moe_cache_shadow_evict_entry> e(4);
        e[0] = { 0, 1000, 150, 200, true };
        e[1] = { 0, 1000, 150, 200, true };
        e[2] = { 0, 1000, 150, 200, true };
        e[3] = { 0, 1000, 10,  40,  true };
        const auto eff = moe_cache_shadow_eff_slots(e);
        CHECK(eff[0] == 0 && eff[1] == 0);  // 460 -> 260 -> 60
        CHECK(eff[2] == 200);               // 60 < 200: keep, discard the 60 remainder
        CHECK(eff[3] == 40);                // must not consume the discarded 60
    }
    // Same-size tables share their class credit in order; the old device-wide pool would have
    // mis-matched the mixed sizes above and over-evicted the small table.
    {
        std::vector<moe_cache_shadow_evict_entry> e(2);
        e[0] = { 0, 921600, 300, 250, true };
        e[1] = { 0, 524800, 300, 250, true };
        const auto eff = moe_cache_shadow_eff_slots(e);
        CHECK(eff[0] == 0 && eff[1] == 0);
    }
    // Untracked / zero-shadow entries.
    {
        std::vector<moe_cache_shadow_evict_entry> e(2);
        e[0] = { 0, 1000, 300, 0, true };
        e[1] = { 0, 1000, 300, 100, false };
        const auto eff = moe_cache_shadow_eff_slots(e);
        CHECK(eff[0] == 0 && eff[1] == 100);
    }
    std::printf("[PASS] test_shadow_settle_evict_per_table_and_bytes\n");
}


static void test_noop_plan_not_applied() {
    // Floors already consume the whole budget, so the greedy pass cannot move a slot: the planner
    // must return applied=false instead of labelling an unchanged uniform placement as marginal.
    std::vector<moe_cache_layer_plan_input> layers(2);
    for (int l = 0; l < 2; ++l) {
        layers[l].layer     = l;
        layers[l].n_experts = 64;
        layers[l].uniform_s = 32;
        layers[l].min_s     = 32;
        layers[l].dev_bytes = { 1024 };
        layers[l].heat      = make_zipf_heat(64, 1.0, 10000);
    }
    const auto res = moe_cache_plan_marginal_slots(layers, { 2 * 32 * 1024 });
    CHECK(!res.applied);
    std::printf("[PASS] test_noop_plan_not_applied\n");
}


static void test_split_prefill_plan() {
    // Unified split/unsplit geometry classifier.
    {
        const auto g = moe_split_slice_geom_plan(0, -1, 4096, 4096, 0, 0, true);
        CHECK(g.ok && g.unsplit && !g.do2d);
        CHECK(!moe_split_slice_geom_plan(1, -1, 4096, 4096, 0, 0, true).ok);   // fused slice list
        CHECK(!moe_split_slice_geom_plan(0, -1, 4096, 2048, 0, 0, true).ok);   // unsplit mismatch
        const auto c = moe_split_slice_geom_plan(0, 1, 4096, 2048, 2048, 0, true);
        CHECK(c.ok && !c.unsplit && !c.do2d);
        CHECK(!moe_split_slice_geom_plan(0, 1, 4096, 2048, 2048, 0, false).ok); // kill switch declines sliced
        const auto d = moe_split_slice_geom_plan(0, 0, 4096, 2048, 32, 64, true);
        CHECK(d.ok && !d.unsplit && d.do2d && d.batch_2d && d.rows == 64 && d.row_bytes == 32);
        CHECK(!moe_split_slice_geom_plan(0, 0, 4096, 2048, 32, 96, true).ok);  // host_bytes % pitch
        CHECK(!moe_split_slice_geom_plan(0, 0, 4096, 2048, 64, 64, true).ok);  // src_off == pitch, zero room
        CHECK(moe_split_slice_geom_plan(0, 0, 4096, 2048, 2048, 0, true).ok);  // contiguous axis-0 slice
        CHECK(!moe_split_slice_geom_plan(0, 0, 4096, 2048, 2049, 0, true).ok); // overruns expert
        CHECK(!moe_split_slice_geom_plan(0, 2, 4096, 2048, 0, 0, true).ok);    // unknown axis
    }
    // Hardware SDMA 2D height cap and step planning.
    CHECK(moe_sdma_2d_batch_step_plan(64) == 256);
    CHECK(moe_sdma_2d_batch_step_plan(16384) == 1);
    CHECK(moe_sdma_2d_batch_step_plan(16385) == 0);
    CHECK(moe_sdma_2d_batch_step_plan(0) == 0);
    // Overflow-safe 2D span arithmetic.
    {
        bool ov = false;
        CHECK(moe_set_tensor_2d_span_bytes_plan(0x1000, 16, 4, 3, 100, &ov) == 204 && !ov);
        CHECK(moe_set_tensor_2d_span_bytes_plan(0x1000, 0, 0, 3, 100, &ov) == 0 && !ov);
        CHECK(moe_set_tensor_2d_span_bytes_plan(0x1000, 0, 4, 0, 100, &ov) == 0 && !ov);
        CHECK(moe_set_tensor_2d_span_bytes_plan(std::numeric_limits<uintptr_t>::max() - 10u, 20, 4, 1, 100, &ov) ==
                      std::numeric_limits<size_t>::max() && ov);
        ov = false;
        CHECK(moe_set_tensor_2d_span_bytes_plan(0, 0, 4, 2, std::numeric_limits<size_t>::max(), &ov) ==
                      std::numeric_limits<size_t>::max() && ov);
    }
    // Overflow-safe saturating overlap test.
    CHECK(!moe_prefill_l1_range_overlaps_plan(0, 100, 10, 1, 100, 10));
    CHECK(moe_prefill_l1_range_overlaps_plan(0, 100, 10, 0, 109, 1));
    CHECK(!moe_prefill_l1_range_overlaps_plan(0, 100, 10, 0, 110, 1));
    CHECK(!moe_prefill_l1_range_overlaps_plan(0, 100, 10, 0, 89, 1));
    CHECK(moe_prefill_l1_range_overlaps_plan(0, 100, 0, 0, 100, 0));  // zero lengths saturate to 1 byte
    CHECK(moe_prefill_l1_range_overlaps_plan(0, 100, 10, 0, 0, std::numeric_limits<size_t>::max()));
    CHECK(moe_prefill_l1_range_overlaps_plan(0, std::numeric_limits<uintptr_t>::max() - 5u, 10, 0,
                                             std::numeric_limits<uintptr_t>::max() - 1u, 1));
    CHECK(moe_prefill_should_reset_global_plan(0) && !moe_prefill_should_reset_global_plan(1));
    std::printf("[PASS] test_split_prefill_plan\n");
}

static void test_split_cold_plan() {
    // Geometry validity, including uneven slices and the kill/edge guards.
    CHECK(moe_split_cold_geom_ok_plan(1, 0, true, 4096, 2048, 2048, 0, 0, 3));
    CHECK(moe_split_cold_geom_ok_plan(0, 0, true, 4096, 2048, 32, 64, 0, 3));
    CHECK(!moe_split_cold_geom_ok_plan(-1, 0, true, 4096, 4096, 0, 0, 0, 3));
    CHECK(!moe_split_cold_geom_ok_plan(1, 1, true, 4096, 2048, 2048, 0, 0, 3));
    CHECK(!moe_split_cold_geom_ok_plan(1, 0, false, 4096, 2048, 2048, 0, 0, 3));
    CHECK(!moe_split_cold_geom_ok_plan(1, 0, true, 4096, 4096, 0, 0, 0, 3));  // expert == host
    CHECK(!moe_split_cold_geom_ok_plan(1, 0, true, 4096, 2048, 2048, 0, 3, 3)); // device range
    CHECK(!moe_split_cold_geom_ok_plan(0, 0, true, 4096, 2048, 64, 64, 0, 3));  // no row room
    CHECK(!moe_split_cold_geom_ok_plan(0, 0, true, 4096, 2047, 32, 64, 0, 3));  // expert % rows
    CHECK(moe_split_cold_use_h2d_plan(true, false));
    CHECK(moe_split_cold_use_h2d_plan(false, true));
    CHECK(!moe_split_cold_use_h2d_plan(false, false));
    // Pinned-memory byte cap: 128 MiB or ram/8, whichever is smaller.
    CHECK(moe_split_cold_byte_cap_plan(0) == MOE_SPLIT_COLD_MAX_BYTES);
    CHECK(moe_split_cold_byte_cap_plan(-1) == MOE_SPLIT_COLD_MAX_BYTES);
    CHECK(moe_split_cold_byte_cap_plan(1LL << 30) == MOE_SPLIT_COLD_MAX_BYTES);
    CHECK(moe_split_cold_byte_cap_plan(512LL << 20) == (64u << 20));
    // Size-aware growth guard.
    CHECK(!moe_split_cold_can_grow_plan(0, 0, 0, 0, 1024));
    CHECK(!moe_split_cold_can_grow_plan(100, 100, 0, 0, 1024));
    CHECK(moe_split_cold_can_grow_plan(99, 100, 0, 0, 1024));
    CHECK(!moe_split_cold_can_grow_plan(100, 0, 0, 0, 99));
    CHECK(moe_split_cold_can_grow_plan(100, 0, 924, 0, 1024));
    CHECK(!moe_split_cold_can_grow_plan(101, 0, 924, 0, 1024));
    CHECK(moe_split_cold_can_grow_plan(100, 0, 200, 200, 1024));   // replace_old frees its bytes
    CHECK(moe_split_cold_can_grow_plan(100, 0, 50, 200, 1024));    // replace_old > live clamps to 0
    CHECK(moe_split_cold_record_alloc_fail_plan(0, 0) == 0);
    CHECK(moe_split_cold_record_alloc_fail_plan(0, 100) == 100);
    CHECK(moe_split_cold_record_alloc_fail_plan(100, 200) == 100);
    CHECK(moe_split_cold_record_alloc_fail_plan(100, 50) == 50);
    CHECK(moe_split_cold_popcount32_plan(0) == 0);
    CHECK(moe_split_cold_popcount32_plan(1) == 1);
    CHECK(moe_split_cold_popcount32_plan(0x80000001u) == 2);
    CHECK(moe_split_cold_popcount32_plan(0xffffffffu) == 32);
    // Victim selection: drained only, priority idle_fit -> idle_small -> live_done -> live_pending.
    {
        moe_split_cold_slot_meta s[5] = {};
        s[0] = { true, true, true, 512, 0x3u, 0x1u, 5 };   // live_pending, 1 unserved, newer
        s[1] = { true, true, true, 512, 0x3u, 0x3u, 9 };   // live_done
        s[2] = { true, false, true, 256, 0, 0, 1 };        // idle_small (too small)
        s[3] = { true, false, true, 512, 0, 0, 7 };        // idle_fit
        s[4] = { false, true, true, 512, 0x3u, 0x3u, 0 };  // not drained
        const auto vp = moe_split_cold_pick_victim_plan(s, 5, 512);
        CHECK(vp.idle_fit == 3 && vp.idle_small == 2 && vp.live_done == 1 && vp.live_pending == 0);
        s[3].seq = 0; s[3].drained = false;
        const auto vp2 = moe_split_cold_pick_victim_plan(s, 5, 512);
        CHECK(vp2.idle_fit == -1 && vp2.idle_small == 2 && vp2.live_done == 1);
        // Fewest unserved wins, then oldest seq.
        s[0] = { true, true, true, 512, 0x7u, 0x1u, 10 };  // 2 unserved
        s[1] = { true, true, true, 512, 0x7u, 0x3u, 20 };  // 1 unserved
        s[2] = { true, true, true, 512, 0x7u, 0x1u, 5 };   // 2 unserved, older
        const auto vp3 = moe_split_cold_pick_victim_plan(s, 3, 512);
        CHECK(vp3.live_pending == 1 && vp3.live_done == -1);
        s[1].seq = 30; s[2].want_mask = 0x7u; s[2].done_mask = 0x3u; // s[2] also 1 unserved, older
        const auto vp4 = moe_split_cold_pick_victim_plan(s, 3, 512);
        CHECK(vp4.live_pending == 2);
        const auto vp5 = moe_split_cold_pick_victim_plan(nullptr, 0, 1024);
        CHECK(vp5.idle_fit == -1 && vp5.live_pending == -1);
    }
    CHECK(moe_split_cold_should_reset_global_plan(0) && !moe_split_cold_should_reset_global_plan(1));
    std::printf("[PASS] test_split_cold_plan\n");
}

static void test_split_sink_plan() {
    // Slice geometry accepts the two representable split shapes and refuses everything else.
    {
        size_t rows = 0, row = 0;
        CHECK(moe_sink_slice_geom_ok_plan(0, 4096, 4096, 2048, 0, 3, 2048, 1, 0, &rows, &row));
        CHECK(moe_sink_slice_geom_ok_plan(0, 4096, 4096, 2048, 0, 3, 32, 0, 64, &rows, &row));
        CHECK(rows == 64 && row == 32);
        CHECK(!moe_sink_slice_geom_ok_plan(1, 4096, 4096, 2048, 0, 3, 2048, 1, 0, &rows, &row));
        CHECK(!moe_sink_slice_geom_ok_plan(0, 4096, 2048, 2048, 0, 3, 0, 1, 0, &rows, &row));
        CHECK(!moe_sink_slice_geom_ok_plan(0, 4096, 4096, 4096, 0, 3, 0, 1, 0, &rows, &row));
        CHECK(!moe_sink_slice_geom_ok_plan(0, 4096, 4096, 2048, 3, 3, 2048, 1, 0, &rows, &row));
        CHECK(!moe_sink_slice_geom_ok_plan(0, 4096, 4096, 2048, 0, 3, 2048, 1, 64, &rows, &row));
        CHECK(!moe_sink_slice_geom_ok_plan(0, 4096, 4096, 2048, 0, 3, 0, 0, 0, &rows, &row));
        CHECK(!moe_sink_slice_geom_ok_plan(0, 4096, 4096, 2048, 0, 3, 2048, -1, 0, &rows, &row));
    }
    // Coverage: complete/uneven/axis-0/gap/overlap/mismatch.
    {
        moe_sink_slice_meta s[3] = {};
        s[0] = { 0, 1, 0,    2048, 0, 0, 0 };
        s[1] = { 1, 1, 2048, 2048, 0, 0, 0 };
        auto c = moe_sink_evaluate_coverage_plan(s, 2, 1, 0, 4096);
        CHECK(c.valid && c.complete);
        s[1] = { 1, 1, 2048, 1024, 0, 0, 0 };
        s[2] = { 2, 1, 3072, 1024, 0, 0, 0 };
        c = moe_sink_evaluate_coverage_plan(s, 3, 1, 0, 4096);
        CHECK(c.valid && c.complete);
        s[1] = { 1, 1, 2048, 512, 0, 0, 0 };    // gap before s[2]
        c = moe_sink_evaluate_coverage_plan(s, 3, 1, 0, 4096);
        CHECK(c.valid && !c.complete);
        s[1] = { 1, 1, 0, 2048, 0, 0, 0 };      // overlap with s[0]
        c = moe_sink_evaluate_coverage_plan(s, 2, 1, 0, 4096);
        CHECK(!c.valid);
        s[1] = { 1, 0, 2048, 2048, 0, 0, 0 };   // axis/pitch mismatch
        c = moe_sink_evaluate_coverage_plan(s, 2, 1, 0, 4096);
        CHECK(!c.valid);
        c = moe_sink_evaluate_coverage_plan(s, 0, 1, 0, 4096);
        CHECK(!c.valid);
        // Axis-0 (row-strided) coverage: column slices tile host_pitch.
        moe_sink_slice_meta r[2] = {};
        r[0] = { 0, 0, 0,  2048, 64, 64, 32 };
        r[1] = { 1, 0, 32, 2048, 64, 64, 32 };
        c = moe_sink_evaluate_coverage_plan(r, 2, 0, 64, 4096);
        CHECK(c.valid && c.complete);
        c = moe_sink_evaluate_coverage_plan(r, 1, 0, 64, 4096);
        CHECK(c.valid && !c.complete);
    }
    CHECK(moe_sink_partial_cap_plan(0, 24) == 0);
    CHECK(moe_sink_partial_cap_plan(1, 24) == 0);
    CHECK(moe_sink_partial_cap_plan(2, 24) == 1);
    CHECK(moe_sink_partial_cap_plan(4, 24) == 1);
    CHECK(moe_sink_partial_cap_plan(8, 24) == 2);
    CHECK(moe_sink_partial_cap_plan(100, 24) == 24);
    CHECK(moe_sink_partial_cap_plan(100, 0) == 0);
    CHECK(moe_sink_stale_age_plan(0, 0) == 64);
    CHECK(moe_sink_stale_age_plan(4, 3) == 96);
    CHECK(moe_sink_stale_age_plan(20, 3) == 120);
    CHECK(!moe_sink_retire_blocks_lru_plan(0, 10, 11, 5, true));
    CHECK(moe_sink_retire_blocks_lru_plan(1, 10, 11, 5, true));
    CHECK(!moe_sink_retire_blocks_lru_plan(1, 10, 15, 5, true));  // stale
    CHECK(!moe_sink_retire_blocks_lru_plan(1, 10, 11, 5, false)); // no active waiting peer
    // Event-ring picker never overwrites an unsignaled event.
    {
        moe_sink_ring_entry_meta r[3] = {};
        r[0] = { 1, true, false };
        r[1] = { 2, true, true };
        r[2] = { 3, false, false };
        CHECK(moe_sink_ring_pick_slot_plan(r, 3) == 2);
        r[2] = { 3, true, false };
        CHECK(moe_sink_ring_pick_slot_plan(r, 3) == 1);
        r[1].ready = false;
        CHECK(moe_sink_ring_pick_slot_plan(r, 3) == -1);
    }
    // Post-compute drain gates are conservative: dirty / overflow / null stream / old epoch all refuse.
    {
        moe_sink_ring_entry_meta r[2] = {};
        r[0] = { 5, true, true };
        moe_sink_dev_stream_meta ss = { false, { r[0], r[1] } };
        CHECK(moe_sink_stream_ring_drained_plan(4, ss));
        CHECK(!moe_sink_stream_ring_drained_plan(5, ss));
        ss.dirty = true;
        CHECK(!moe_sink_stream_ring_drained_plan(4, ss));
        ss.dirty = false;
        CHECK(moe_sink_dev_post_compute_drained_plan(4, 5, false, 0, 1, &ss));
        CHECK(!moe_sink_dev_post_compute_drained_plan(4, 5, true, 0, 1, &ss));
        CHECK(!moe_sink_dev_post_compute_drained_plan(4, 5, false, 1, 1, &ss));
        CHECK(!moe_sink_dev_post_compute_drained_plan(4, 5, false, 0, 0, &ss));
        CHECK(!moe_sink_dev_post_compute_drained_plan(4, 5, false, 0, 1, nullptr));
        CHECK(!moe_sink_dev_post_compute_drained_plan(5, 5, false, 0, 1, &ss));
        r[1] = { 1, true, true };
        moe_sink_dev_stream_meta bad = { false, { r[1], r[1] } };
        CHECK(!moe_sink_dev_post_compute_drained_plan(4, 5, false, 0, 2, &bad));
        uint64_t ev[2] = { 4, 4 }, ep[2] = { 5, 5 };
        bool dirty[2] = { false, false };
        int ovf[2] = { 0, 0 }, ns[2] = { 1, 1 };
        const moe_sink_dev_stream_meta * ptrs[2] = { &ss, &ss };
        CHECK(moe_sink_post_compute_drained_plan(0x3u, 2, ev, ep, dirty, ovf, ns, ptrs));
        dirty[1] = true;
        CHECK(!moe_sink_post_compute_drained_plan(0x3u, 2, ev, ep, dirty, ovf, ns, ptrs));
        CHECK(moe_sink_post_compute_drained_plan(0x1u, 2, ev, ep, dirty, ovf, ns, ptrs));
    }
    CHECK(moe_sink_can_release_on_copy_fail_plan(false, 0u, true, true, true));
    CHECK(!moe_sink_can_release_on_copy_fail_plan(true, 0u, true, true, true));
    CHECK(!moe_sink_can_release_on_copy_fail_plan(false, 1u, true, true, true));
    CHECK(!moe_sink_can_release_on_copy_fail_plan(false, 0u, false, true, true));
    CHECK(!moe_sink_can_release_on_copy_fail_plan(false, 0u, true, false, true));
    CHECK(!moe_sink_can_release_on_copy_fail_plan(false, 0u, true, true, false));
    CHECK(moe_sink_should_reset_global_plan(0) && !moe_sink_should_reset_global_plan(1));
    std::printf("[PASS] test_split_sink_plan\n");
}


static void test_host_pool_overflow_plan() {
    // Full-VRAM tensors need no L2 slots; an overflowing tensor may use up to a full mirror.
    CHECK(moe_pool_overflow_max_useful_plan(512, 0) == 0);
    CHECK(moe_pool_overflow_max_useful_plan(512, -3) == 0);
    CHECK(moe_pool_overflow_max_useful_plan(0, 1) == 0);
    CHECK(moe_pool_overflow_max_useful_plan(512, 1) == 512);
    CHECK(moe_pool_overflow_max_useful_plan(512, 512) == 512);

    // Late budget cap: explicit, derived and ram-cap paths.
    CHECK(moe_pool_overflow_late_cap_plan(100, 1024, false, 0, 0, 0, 0, 0) == 100);
    CHECK(moe_pool_overflow_late_cap_plan(100, 1024, true, 10 * 1024, 0, 0, 0, 0) == 10);
    CHECK(moe_pool_overflow_late_cap_plan(100, 1024, true, 0, 0, 0, 0, 0) == 0);
    CHECK(moe_pool_overflow_late_cap_plan(100, 1024, true, -1, 0, 0, 0, 0) == 0);
    CHECK(moe_pool_overflow_late_cap_plan(100, 1024, false, 0, 5 * 1024, 0, 2048, 0) == 3);
    CHECK(moe_pool_overflow_late_cap_plan(100, 1024, false, 0, 100 * 1024, 4 * 1024, 0, 0) == 4);
    CHECK(moe_pool_overflow_late_cap_plan(100, 1024, true, 10 * 1024, 0, 0, 2048, 5 * 1024) == 5);
    CHECK(moe_pool_overflow_late_cap_plan(100, 1024, true, 4 * 1024, 0, 0, 4 * 1024, 0) == 0);
    CHECK(moe_pool_overflow_late_cap_plan(0, 1024, false, 0, 10 * 1024, 0, 0, 0) == 0);
    CHECK(moe_pool_overflow_late_cap_plan(100, 0, false, 0, 10 * 1024, 0, 0, 0) == 0);

    // Water-fill: full mirror when budget allows, proportional otherwise, cap redistribution, budget bound.
    {
        moe_pool_overflow_item_t items[2] = { { 1024, 512, 1.0 }, { 1024, 512, 1.0 } };
        int slots[2] = { 0, 0 };
        moe_pool_overflow_waterfill_plan(items, 2, 100 * 1024, slots);
        CHECK(slots[0] == 50 && slots[1] == 50);
        moe_pool_overflow_waterfill_plan(items, 2, 2000 * 1024, slots);
        CHECK(slots[0] == 512 && slots[1] == 512);
        moe_pool_overflow_waterfill_plan(items, 2, 1024, slots);
        CHECK(slots[0] == 1 && slots[1] == 1);
    }
    {
        moe_pool_overflow_item_t items[2] = { { 1024, 2, 1.0 }, { 1024, 10, 1.0 } };
        int slots[2] = { 0, 0 };
        moe_pool_overflow_waterfill_plan(items, 2, 8 * 1024, slots);
        CHECK(slots[0] == 2 && slots[1] == 6);
        int64_t used = (int64_t) slots[0] * items[0].host_bytes + (int64_t) slots[1] * items[1].host_bytes;
        CHECK(used <= 8 * 1024);
    }
    {
        // Unequal host bytes: every slot allocation stays within the byte budget and its cap.
        moe_pool_overflow_item_t items[3] = { { 4096, 100, 3.0 }, { 1024, 50, 1.0 }, { 2048, 20, 2.0 } };
        int slots[3] = { 0, 0, 0 };
        const int64_t budget = 300 * 1024;
        moe_pool_overflow_waterfill_plan(items, 3, budget, slots);
        int64_t used = 0;
        for (int i = 0; i < 3; ++i) {
            CHECK(slots[i] >= 1 && slots[i] <= items[i].max_useful);
            used += (int64_t) slots[i] * (int64_t) items[i].host_bytes;
        }
        CHECK(used <= budget);
    }
    CHECK(moe_pool_overflow_should_reset_global_plan(0));
    CHECK(!moe_pool_overflow_should_reset_global_plan(1));
    CHECK(!moe_pool_overflow_should_reset_global_plan(5));
    std::printf("[PASS] test_host_pool_overflow_plan\n");
}

static void test_span_ring_plan() {
    CHECK(MOE_SPAN_RING_MAX == 32);
    CHECK(MOE_SPAN_RING_SPLIT_LARGE == 16 && MOE_SPAN_RING_SPLIT_COMPACT == 64);
    CHECK(MOE_SPAN_RING_UNSPLIT_LARGE == 16 && MOE_SPAN_RING_UNSPLIT_COMPACT == 64);
    CHECK(MOE_SPAN_RING_CAP == 80);
    CHECK(MOE_SPAN_RING_SPLIT_LARGE * 4 + MOE_SPAN_RING_SPLIT_COMPACT == 128);

    // Pinned-byte budget ceiling: 32 * full_alloc, saturating on overflow.
    CHECK(moe_span_ring_budget_bytes_plan(0) == 0);
    CHECK(moe_span_ring_budget_bytes_plan(1024) == 32 * 1024);
    CHECK(moe_span_ring_budget_bytes_plan(std::numeric_limits<size_t>::max() / 2) ==
          std::numeric_limits<size_t>::max());

    // Tier classification is strictly raw_bytes <= compact_alloc under two-tier mode.
    CHECK(!moe_span_ring_reclassify_compact_plan(4096, 8192, false));
    CHECK(!moe_span_ring_reclassify_compact_plan(4096, 0, true));
    CHECK(!moe_span_ring_reclassify_compact_plan(0, 8192, true));
    CHECK(moe_span_ring_reclassify_compact_plan(8192, 8192, true));
    CHECK(moe_span_ring_reclassify_compact_plan(4096, 8192, true));
    CHECK(!moe_span_ring_reclassify_compact_plan(8193, 8192, true));

    // Budget guard: shrinking/same-size is free; growth must stay within 32 * full_alloc.
    const size_t full = 1024 * 1024;
    CHECK(moe_span_ring_budget_allows_plan(32 * full, full, full, full));
    CHECK(moe_span_ring_budget_allows_plan(0, full, full / 2, full));
    CHECK(!moe_span_ring_budget_allows_plan(0, 0, 32 * full + 1, full));
    CHECK(!moe_span_ring_budget_allows_plan(32 * full, 0, full, full));
    CHECK(moe_span_ring_budget_allows_plan(29 * full, 0, 3 * full, full));
    CHECK(moe_span_ring_budget_allows_plan(0, 0, full, 0) == false);

    // Two-tier growth: 16L + 64c = 128 units, per-tier caps, byte ceiling, CAP.
    CHECK(!moe_span_ring_can_grow_tier_plan(MOE_SPAN_RING_CAP, 0, 0, 40, 80, true, 0, full, full));
    CHECK(!moe_span_ring_can_grow_tier_plan(-1, 0, 0, 16, 64, true, 0, full, full));
    CHECK(!moe_span_ring_can_grow_tier_plan(80, 16, 64, 16, 64, false, 0, full, full));
    CHECK(!moe_span_ring_can_grow_tier_plan(80, 16, 64, 16, 64, true, 0, full, full));
    // Unit ceiling: 32 large = 128 units; another large would be 132.
    CHECK(!moe_span_ring_can_grow_tier_plan(32, 32, 0, 40, 64, false, 0, full, full));
    CHECK(!moe_span_ring_can_grow_tier_plan(32, 31, 4, 40, 64, true, 0, full, full));
    CHECK(moe_span_ring_can_grow_tier_plan(31, 30, 4, 40, 64, true, 0, full, full));
    CHECK(moe_span_ring_can_grow_tier_plan(31, 30, 4, 40, 64, false, 0, full, full));
    // Byte budget: full ring already at the ceiling cannot grow; empty ring can.
    CHECK(!moe_span_ring_can_grow_tier_plan(1, 0, 1, 16, 64, true, 32 * full, full / 4, full));
    CHECK(moe_span_ring_can_grow_tier_plan(1, 0, 1, 16, 64, true, 0, full / 4, full));
    CHECK(moe_span_ring_can_grow_tier_plan(0, 0, 0, 16, 64, false, 0, full, full));

    // Promote-compact guard: only below the large cap and only inside the byte ceiling.
    CHECK(!moe_span_ring_can_promote_compact_plan(16, 16, 0, 0, full, full));
    CHECK(!moe_span_ring_can_promote_compact_plan(-1, 16, 0, 0, full, full));
    CHECK(moe_span_ring_can_promote_compact_plan(9, 16, full, full / 4, full, full));
    CHECK(!moe_span_ring_can_promote_compact_plan(9, 16, 32 * full, full / 4, full, full));
    CHECK(moe_span_ring_can_promote_compact_plan(9, 16, 32 * full, full, full / 2, full));
    std::printf("[PASS] test_span_ring_plan\n");
}


static void test_moe_arena_fit_noncliff_plan() {
    // Full fit is reported unchanged.
    {
        moe_arena_fit_layer l0; l0.layer = 0; l0.n_experts = 4; l0.min_slots = 1;
        l0.tables.push_back({0, 100});
        moe_arena_fit_layer l1 = l0; l1.layer = 1;
        const moe_arena_fit_result r = moe_arena_fit_plan_noncliff({l0, l1}, {1000});
        CHECK(r.all_full && !r.applied && r.zero_drop);
        CHECK(r.slots.size() == 2 && r.slots[0] == 4 && r.slots[1] == 4);
        CHECK(r.n_zero == 0);
    }
    // Shortfall: proportional fill, no layer dropped to zero when a 1-slot floor fits.
    {
        moe_arena_fit_layer l0; l0.layer = 0; l0.n_experts = 4; l0.min_slots = 1; l0.weight = 10;
        l0.tables.push_back({0, 100});
        moe_arena_fit_layer l1 = l0; l1.layer = 1; l1.weight = 5;
        const moe_arena_fit_result r = moe_arena_fit_plan_noncliff({l0, l1}, {700});
        CHECK(r.applied && !r.all_full && r.zero_drop && r.n_zero == 0);
        CHECK(r.slots[0] >= 1 && r.slots[1] >= 1);
        CHECK(r.slots[0] <= 4 && r.slots[1] <= 4);
        CHECK(r.used_bytes[0] <= 700);
        CHECK(r.slots[0] + r.slots[1] == 7);
    }
    // Connected components are independent: a shortfall on device 0 never shrinks device 1.
    {
        moe_arena_fit_layer l0; l0.layer = 0; l0.n_experts = 4; l0.min_slots = 1;
        l0.tables.push_back({0, 100});
        moe_arena_fit_layer l1 = l0; l1.layer = 1;
        l1.tables[0].device = 1;
        const moe_arena_fit_result r = moe_arena_fit_plan_noncliff({l0, l1}, {200, 800});
        CHECK(r.applied && r.slots[0] == 2 && r.slots[1] == 4);
        CHECK(r.used_bytes[0] <= 200 && r.used_bytes[1] <= 800);
    }
    // Slab head_pad / alignment accounting: 100 B expert + 64 B head_pad aligned to 64 = 192 B.
    CHECK(moe_arena_fit_table_bytes(1, 100, 64) == 256);
    CHECK(moe_arena_fit_table_bytes(2, 100, 64) == 320);
    CHECK(moe_arena_fit_table_bytes(1, 100, 0) == 100);
    {
        moe_arena_fit_layer l0; l0.layer = 0; l0.n_experts = 2; l0.min_slots = 1;
        l0.tables.push_back({0, 100});
        const moe_arena_fit_result a = moe_arena_fit_plan_noncliff({l0}, {256}, {64});
        CHECK(a.applied && a.slots[0] == 1 && a.zero_drop);
        const moe_arena_fit_result b = moe_arena_fit_plan_noncliff({l0}, {255}, {64});
        CHECK(b.applied && b.n_zero == 1 && !b.zero_drop);
    }
    // Zero budget drops to zero rather than over-committing.
    {
        moe_arena_fit_layer l0; l0.layer = 0; l0.n_experts = 4; l0.min_slots = 1;
        l0.tables.push_back({0, 100});
        const moe_arena_fit_result r = moe_arena_fit_plan_noncliff({l0}, {0});
        CHECK(r.slots[0] == 0 && r.n_zero == 1 && !r.zero_drop);
    }
    std::printf("[PASS] test_moe_arena_fit_noncliff_plan\n");
}

static void test_identity_graduation_pass() {
    // Leftover budget: promote=off keeps the legacy n_experts-1 cap; promote=on reaches full identity.
    auto make_layers = [](int n_layers, int n_experts, int uniform_s, int min_s) {
        std::vector<moe_cache_layer_plan_input> v;
        for (int i = 0; i < n_layers; ++i) {
            moe_cache_layer_plan_input in;
            in.layer = i;
            in.n_experts = n_experts;
            in.uniform_s = uniform_s;
            in.min_s = min_s;
            in.dev_bytes = {100};
            in.heat.assign((size_t) n_experts, 100);
            v.push_back(std::move(in));
        }
        return v;
    };
    {
        auto layers = make_layers(3, 8, 7, 1);
        const auto legacy = moe_cache_plan_marginal_slots(layers, {1400}, false, 0.15);
        CHECK(legacy.applied);
        CHECK(legacy.n_identity == 0 && legacy.n_promoted == 0);
        int legacy_sum = 0;
        for (int s : legacy.slots) { CHECK(s >= 1 && s <= 7); legacy_sum += s; }
        CHECK(legacy_sum == 14);
        const auto promo = moe_cache_plan_marginal_slots(layers, {2400}, true, 0.15);
        CHECK(promo.applied);
        CHECK(promo.n_identity == 3 && promo.n_promoted == 3);
        for (int s : promo.slots) CHECK(s == 8);
        CHECK(promo.promote_enabled);
    }
    // Loss budget: a promotion that costs prior mass is refused at 0 pp and accepted with a wide cap.
    {
        auto layers = make_layers(2, 8, 7, 1);
        // Make layer 0's tail cheap and layer 1's tail expensive so donating from 1 to finish 0 loses mass.
        layers[0].heat = {1000, 1000, 100, 1, 1, 1, 1, 1};
        layers[1].heat = {100, 100, 100, 100, 100, 100, 100, 100};
        // Budget holds 14 slots: floors consume 2, heap fills 12; check loss bound is respected.
        const auto strict = moe_cache_plan_marginal_slots(layers, {1400}, true, 0.0);
        CHECK(strict.promote_loss_pp <= 1e-9);
        const auto loose = moe_cache_plan_marginal_slots(layers, {1400}, true, 100.0);
        CHECK(loose.promote_loss_pp <= 100.0 + 1e-9);
        for (size_t i = 0; i < loose.slots.size(); ++i) {
            CHECK(loose.slots[i] >= 1 && loose.slots[i] <= 8);
        }
    }
    std::printf("[PASS] test_identity_graduation_pass\n");
}

int main() {
    test_cold_start();
    test_single_gpu_48_layers_skewed_and_determinism();
    test_p0_identity_state_preservation();
    test_heterogeneous_dev_bytes_kills_mutation_c();
    test_indivisible_remainder_determinism_kills_mutation_d();
    test_mixed_heated_and_unheated_partial_prior();
    test_edge_cases_fallback();
    test_steady_rearm_sticky_floor_and_p0_cap();
    test_multi_gpu_layer_and_tensor_splits();
    test_infeasible_floor_fails_soft();
    test_dedup_ids_and_wraparound();
    test_rearm_modes_a_b_c_and_stood_down_drift();
    test_randomized_shadow_identity_property();
    test_baseline_switches_and_labels();
    test_rearm_shortfall_shadow();
    test_alloc_initial_shortfall_shadow_sync();
    test_shadow_settle_evict_per_table_and_bytes();
    test_noop_plan_not_applied();
    test_split_prefill_plan();
    test_split_cold_plan();
    test_split_sink_plan();
    test_host_pool_overflow_plan();
    test_span_ring_plan();
    test_moe_arena_fit_noncliff_plan();
    test_identity_graduation_pass();
    std::printf("ALL CPU UNIT + STANDALONE-LEGACY RANDOMIZED PROPERTY TESTS PASSED\n");
    return 0;
}

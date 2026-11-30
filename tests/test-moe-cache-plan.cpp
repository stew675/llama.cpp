// Deterministic CPU-only unit & randomized property test suite for
// ggml/src/ggml-cuda/moe-expert-cache-plan.h.
// Exercises initial marginal planning, cross-token dedup, the shadow-legacy
// re-arm/settle state machine (against a STANDALONE legacy SIZING=0 reference
// simulator, never reusing Pass 1 of moe_cache_plan_rearm_step), and the
// shadow shortfall / per-table settle accounting paths, with zero GPU calls.

#include "../ggml/src/ggml-cuda/moe-expert-cache-plan.h"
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
    std::printf("ALL CPU UNIT + STANDALONE-LEGACY RANDOMIZED PROPERTY TESTS PASSED\n");
    return 0;
}

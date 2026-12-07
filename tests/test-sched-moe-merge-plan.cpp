// Deterministic CPU-only unit test for ggml/src/ggml-sched-moe-merge-plan.h.
// The planner is the pure decision table behind the scheduler's prefill MoE up+gate
// split merge (`GGML_SCHED_PREFILL_MOE_MERGE`, default ON; `=0` restores the
// legacy per-op splitting).  Exercises every branch without a GPU.

#include "../ggml/src/ggml-sched-moe-merge-plan.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                        \
        }                                                                        \
    } while (0)

static ggml_sched_moe_split_input base_input() {
    ggml_sched_moe_split_input in = {};
    in.is_mul_mat_id         = true;
    in.offload_ok            = true;
    in.prefill_merge_enabled = true;
    in.dup_split_enabled     = true;
    in.staged_here           = false;
    in.ids_computed_in_split = false;
    in.n_tokens              = 1024;
    in.cache_band            = 16;
    in.node_layer            = 7;
    in.cur_moe_layer         = 7;
    in.node_src1             = reinterpret_cast<const void *>(0x1000);
    in.node_src2             = reinterpret_cast<const void *>(0x2000);
    in.cur_moe_src1          = reinterpret_cast<const void *>(0x1000);
    in.cur_moe_src2          = reinterpret_cast<const void *>(0x2000);
    return in;
}

static void expect_split(const ggml_sched_moe_split_decision & d, bool need, int layer) {
    CHECK(d.need_new_split == need);
    CHECK(d.next_moe_layer == layer);
}

int main() {
    // Non-MUL_MAT_ID / non-offloadable host weight: always a new split, layer cleared.
    {
        ggml_sched_moe_split_input in = base_input();
        in.is_mul_mat_id = false;
        in.offload_ok    = false;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, -1);
    }
    {
        ggml_sched_moe_split_input in = base_input();
        in.offload_ok = false;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, -1);
    }

    // Prefill band, kill switch off: exact legacy per-op decision in every state.
    {
        ggml_sched_moe_split_input in = base_input();
        in.prefill_merge_enabled = false;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, -1);
    }
    {
        ggml_sched_moe_split_input in = base_input();
        in.prefill_merge_enabled = false;
        in.ids_computed_in_split = true;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, -1);
    }
    {
        ggml_sched_moe_split_input in = base_input();
        in.prefill_merge_enabled = false;
        in.n_tokens = 1;   // decode band: switch is prefill-only
        expect_split(ggml_sched_decide_moe_host_weight_split(in), false, -1);
    }

    // Issue #129: routing ids computed inside this split still start a new split.
    {
        ggml_sched_moe_split_input in = base_input();
        in.ids_computed_in_split = true;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 7);
    }
    {
        ggml_sched_moe_split_input in = base_input();
        in.n_tokens = 1;
        in.ids_computed_in_split = true;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 7);
    }

    // Decode/verify band: keep one layer's routed ops together, split on layer change or re-stage.
    {
        ggml_sched_moe_split_input in = base_input();
        in.n_tokens = 1;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), false, -1);
    }
    {
        ggml_sched_moe_split_input in = base_input();
        in.n_tokens = 8;
        in.node_layer = 8;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 8);
    }
    {
        ggml_sched_moe_split_input in = base_input();
        in.n_tokens = 1;
        in.cur_moe_layer = -1;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 7);
    }
    {
        ggml_sched_moe_split_input in = base_input();
        in.n_tokens = 1;
        in.staged_here = true;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 7);
    }
    {
        ggml_sched_moe_split_input in = base_input();
        in.n_tokens = 1;
        in.dup_split_enabled = false;
        in.staged_here = true;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), false, -1);
    }

    // Prefill up+gate pair: same layer, distinct weight, same activation + routing ids.
    {
        ggml_sched_moe_split_input in = base_input();
        expect_split(ggml_sched_decide_moe_host_weight_split(in), false, -1);
    }

    // Down (different src1 = SwiGLU output) stays in its own split.
    {
        ggml_sched_moe_split_input in = base_input();
        in.node_src1 = reinterpret_cast<const void *>(0x3000);
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 7);
    }
    // Different routing ids stays in its own split.
    {
        ggml_sched_moe_split_input in = base_input();
        in.node_src2 = reinterpret_cast<const void *>(0x4000);
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 7);
    }
    // Different layer stays in its own split.
    {
        ggml_sched_moe_split_input in = base_input();
        in.node_layer = 8;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 8);
    }
    // No first routed op recorded yet: a new split, never a merge.
    {
        ggml_sched_moe_split_input in = base_input();
        in.cur_moe_layer = -1;
        in.cur_moe_src1  = nullptr;
        in.cur_moe_src2  = nullptr;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 7);
    }
    {
        ggml_sched_moe_split_input in = base_input();
        in.cur_moe_src1 = nullptr;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 7);
    }
    // A NULL source never merges.
    {
        ggml_sched_moe_split_input in = base_input();
        in.node_src1 = nullptr;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 7);
    }
    // A second consumer of the same weight tensor (PR #186) never merges.
    {
        ggml_sched_moe_split_input in = base_input();
        in.staged_here = true;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 7);
    }
    {
        ggml_sched_moe_split_input in = base_input();
        in.staged_here = true;
        in.dup_split_enabled = false;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), false, -1);
    }
    // Unnamed layer never merges.
    {
        ggml_sched_moe_split_input in = base_input();
        in.node_layer = -1;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, -1);
    }
    // The first op of a prefill split (no recorded cur layer) starts a new split and records its layer.
    {
        ggml_sched_moe_split_input in = base_input();
        in.cur_moe_layer = -1;
        in.cur_moe_src1  = nullptr;
        in.cur_moe_src2  = nullptr;
        expect_split(ggml_sched_decide_moe_host_weight_split(in), true, 7);
    }

    std::printf("test-sched-moe-merge-plan: all checks passed (%s)\n", __FILE__);
    return 0;
}

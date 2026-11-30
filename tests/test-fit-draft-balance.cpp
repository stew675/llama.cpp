// CPU-only tests for the pure draft-aware -sm layer fit balance helper (common/fit-draft-balance.h).
#include "../common/fit-draft-balance.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                        \
        }                                                                        \
    } while (0)

int main() {
    const int64_t MiB = 1024LL * 1024LL;
    // MTP draft compute cap follows MTP_DRAFT_N_UBATCH (default 512), with a 256 MiB floor.
    CHECK(common_fit_draft_compute_cap_bytes(1024 * MiB, 6144, nullptr) == 256 * MiB);
    CHECK(common_fit_draft_compute_cap_bytes(6144 * MiB, 6144, nullptr) == 512 * MiB);
    CHECK(common_fit_draft_compute_cap_bytes(1024 * MiB, 512, nullptr) == 0);
    CHECK(common_fit_draft_compute_cap_bytes(1024 * MiB, 6144, "0") == 0);
    CHECK(common_fit_draft_compute_cap_bytes(1024 * MiB, 6144, "128") == 256 * MiB);

    // External 1-layer draft: its output unit stays on device 1 across [3,2] -> [2,3], so the shift is
    // allowed even though the target output layer is on device 1 (a separate draft need not match it).
    {
        common_fit_draft_balance_input in;
        in.enabled = true;
        in.is_layer_split = true;
        in.has_draft = true;
        in.has_host_experts = true;
        in.require_draft_locality = true; // separate draft (shares_model = false)
        in.n_layer_place = 4;
        in.draft_n_layer_place = 1;
        in.free_bytes = {900, 1200};
        in.target_dense_bytes = {100, 100};
        in.host_expert_bytes = {200, 200};
        in.draft_model_bytes = {10, 10};
        in.draft_context_bytes = {0, 0};
        in.draft_compute_bytes = {0, 0};
        const auto r = common_fit_draft_balance_plan(in);
        CHECK(r.applied);
        CHECK(r.n_shifts == 1);
        CHECK(r.init_counts.size() == 2 && r.init_counts[0] == 3 && r.init_counts[1] == 2);
        CHECK(r.counts[0] == 2 && r.counts[1] == 3);
        CHECK(r.min_hr_after > r.min_hr_before);
    }
    // Balanced free memory: nothing to shift.
    {
        common_fit_draft_balance_input in;
        in.enabled = true;
        in.is_layer_split = true;
        in.has_draft = true;
        in.has_host_experts = true;
        in.require_draft_locality = true;
        in.n_layer_place = 4;
        in.draft_n_layer_place = 1;
        in.free_bytes = {1000, 1000};
        in.target_dense_bytes = {100, 100};
        in.host_expert_bytes = {200, 200};
        in.draft_model_bytes = {10, 10};
        in.draft_context_bytes = {0, 0};
        in.draft_compute_bytes = {0, 0};
        const auto r = common_fit_draft_balance_plan(in);
        CHECK(!r.applied);
        CHECK(r.n_shifts == 0);
    }
    // An explicit user tensor_split disables the pass.
    {
        common_fit_draft_balance_input in;
        in.enabled = true;
        in.is_layer_split = true;
        in.has_draft = true;
        in.has_host_experts = true;
        in.explicit_tensor_split = true;
        in.n_layer_place = 4;
        in.draft_n_layer_place = 1;
        in.free_bytes = {900, 1200};
        in.target_dense_bytes = {100, 100};
        in.host_expert_bytes = {200, 200};
        in.draft_model_bytes = {10, 10};
        in.draft_context_bytes = {0, 0};
        in.draft_compute_bytes = {0, 0};
        CHECK(!common_fit_draft_balance_plan(in).applied);
    }
    std::printf("[PASS] test_fit_draft_balance\n");
    return 0;
}

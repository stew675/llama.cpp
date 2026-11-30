// The speculative types that share ONE draft context are rejected in combination, never merged.
//
// `draft-mtp` and `draft-mtp-adaptive` are one implementation class
// (`common_speculative_impl_draft_mtp`) over one `ctx_dft`, so enabling both builds two impls that
// each run process() on every batch and advance the same draft context twice.  The check that
// rejected the pair arrived with block 02 (adaptive MTP) and was LOST in the r328 re-base: it was a
// `throw` inside a hunk the re-expression no longer carried, and it is not a file, a define, an env
// var or an option, so nothing in the release flow failed for twelve releases (issue #348).  This is
// the instrument that would have: the combination is a behaviour, so it is tested, not grepped.
//
// It needs no model and no draft context -- the rejection happens while the enabled-type bitmask is
// inspected, before any context is touched, so every arm runs with `ctx_dft == nullptr` (which also
// means the accepted arms build no implementation at all).

#include "speculative.h"

#undef NDEBUG

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <vector>

static bool init_throws(std::vector<enum common_speculative_type> types) {
    common_params_speculative params;
    params.types = std::move(types);
    try {
        common_speculative * spec = common_speculative_init(params, /*n_seq=*/ 1);
        common_speculative_free(spec);
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

int main(void) {
    // the MTP pair shares the draft context: rejected
    assert(init_throws({ COMMON_SPECULATIVE_TYPE_DRAFT_MTP, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE }));
    // each MTP type alone is a valid run
    assert(!init_throws({ COMMON_SPECULATIVE_TYPE_DRAFT_MTP }));
    assert(!init_throws({ COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE }));
    // the DFlash family is the same rule on the same shared context: the control that the pair check
    // itself is still there (a fix to one pair that drops the other would fail here)
    assert(init_throws({ COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK }));
    assert(!init_throws({ COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH }));

    // need_n_rs_seq(): the model drafter's depth, plus the ngram-mod share (capped at 15) even without a
    // model drafter.  common_init_result caps that share at the MoE verify band - 1 and below the ubatch.
    {
        common_params_speculative p;
        p.types = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD };
        assert(p.n_rs_seq_model() == 0);
        assert(p.need_n_rs_seq() == 15); // default n_max 64 -> clamped to the rollback depth bound 15

        p.ngram_mod.n_max = 7;
        assert(p.need_n_rs_seq() == 7);
        p.ngram_mod.n_max = 30;
        assert(p.need_n_rs_seq() == 15);
        p.ngram_mod.n_max = 0;
        assert(p.need_n_rs_seq() == 0);

        // an external model drafter (a -md model) answers its own n_max, and ngram-mod takes the larger share
        p.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
        p.draft.n_max = 7;
        assert(p.n_rs_seq_model() == 0); // no -md model: has_aux() is false
        assert(p.need_n_rs_seq() == 0);
        p.draft.mparams.path = "draft.gguf";
        assert(p.n_rs_seq_model() == 7);
        assert(p.need_n_rs_seq() == 7);
        p.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        p.ngram_mod.n_max = 64;
        assert(p.n_rs_seq_model() == 7);
        assert(p.need_n_rs_seq() == 15);

        // an embedded MTP drafter needs no -md
        p.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        p.draft.mparams.path.clear();
        p.draft.n_max = 3;
        assert(p.n_rs_seq_model() == 3);
        assert(p.need_n_rs_seq() == 3);
    }

    printf("OK: the shared-draft-context type pairs are rejected, single types are accepted, and "
           "need_n_rs_seq() covers the ngram-mod share\n");
    return 0;
}

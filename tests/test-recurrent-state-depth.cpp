// Deterministic sweep of the recurrent rollback snapshot machinery for the
// speculative verify band.  For every (n_rs_seq, batch shape, rollback) it:
//   ctx_roll: decode the full batch, partial-rollback r tokens through the
//             snapshot path, then replay the removed tokens one at a time;
//   ctx_ref : decode only the accepted prefix and then the same replay tokens.
// A correct snapshot restore makes the replayed logits match bit-for-bit
// (eps allows backend scheduling noise).
//
// This is the Phase 0 gate for the issue-#30 clamp policy: it must be green for
// every allowed depth (n_rs_seq up to 15) before purity above 7 can be traded.
//
// The deep replay depth of the n-gram drafters (LLAMA_NGRAM_V2_REPLAY=1, up to 63-64) is swept on request,
// so the default run stays the 1..15 gate:
//   LLAMA_TEST_RS_DEPTHS=63           Phase A at these depths instead of 1..15 (a list: "16,31,63" or
//                                     ranges "16-63"), Phase B and Phase E at the listed depths above 15
//                                     as well, and Phase D (below) at every listed depth
//   LLAMA_TEST_RS_ROLLBACKS=1,2,62,63 only these rollbacks (default: every one, 1..n_rs_seq; one case is
//                                     two contexts, so a full depth-63 sweep is 126 of them)
// Phase D: a saved and restored sequence state with pending tokens (the server's checkpoint and slot
// save/restore path) continues like the context that was never saved.  Above depth 15 the state carries the
// live ranges of the replay rows only, and the case prints the state size.
// The ubatch of a case is widened to hold the rollback tail (n_rs_seq + 2 tokens) and the whole batch, which
// leaves every default case at 32.
//
// The reference decodes the accepted prefix in a narrower batch than the verify batch, so it is exact only while
// the backend computes both widths with the same kernels.  ggml-cuda switches kernel at two widths:
// - 8 columns: quantized weights take MMVQ up to MMVQ_MAX_BATCH_SIZE = 8 and MMQ above, dense weights MMVF up to
//   MMVF_MAX_BATCH_SIZE = 8 (mmvq.cuh, mmvf.cuh); the two sides sum in a different order.  On a real quantized
//   model (Qwen3.8 27B IQ3_S) this alone fails the narrow-reference gate in 64 cases, exactly those with a prefix of 8
//   tokens or fewer behind a verify batch of 9 or more (n_rs_seq 8..15); the small generated CI models do not show it.
// - 32 columns: a dense BF16 weight (qwen35 ssm_alpha and ssm_beta) takes MMVF up to MMVF_MAX_BATCH_SIZE_FLAT = 32
//   (mm.cu, ne11_mmvf) and from 33 the BF16 GEMM of the BLAS path, or MMB with ROCBLAS_USE_HIPBLASLT=0
//   (mmb.cu, mmb_bf16_min_t), both of which read the activations as BF16 where MMVF reads them as F32.
// A case whose prefix and verify batch fall on two sides of one of these widths therefore checks against a
// reference of the verify batch's width instead: the accepted prefix followed by a different tail of the same
// length, rolled back by the same amount.  The same kernels compute the prefix rows in both (every row is causal
// and the matmuls are per column), so the replay must match bit for bit, and a removed token that leaks into the
// kept state shows as a diff since the two removed tails differ.
//   LLAMA_TEST_RS_EXACT_BAND=all      (default) the same-width reference for every rollback case: it needs no
//                                     switch point, so it holds on every arch and model.  A list such as 8,32
//                                     names the widths at which the backend switches kernel and keeps the narrow
//                                     reference inside one band (8,32 are measured on gfx1201 with Qwen3.8 27B;
//                                     the MMVQ limits are per arch and per weight type, mmvq.cu, and gfx1151
//                                     switches between widths 1 and 2 as well).  0 = always the narrow reference
//                                     (the old check, which also tests batch-width parity)

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

// "63", "16,31,63", "16-63": the listed values in [lo, hi], in order; empty when the variable is unset
static std::vector<uint32_t> env_list(const char * name, uint32_t lo, uint32_t hi) {
    std::vector<uint32_t> out;
    const char * env = getenv(name);
    if (env == nullptr || *env == '\0') {
        return out;
    }
    std::string item;
    const std::string text = std::string(env) + ",";
    for (const char c : text) {
        if (c != ',') {
            item += c;
            continue;
        }
        if (!item.empty()) {
            const size_t dash = item.find('-');
            const long a = std::atol(item.substr(0, dash).c_str());
            const long b = dash == std::string::npos ? a : std::atol(item.substr(dash + 1).c_str());
            for (long v = a; v <= b; ++v) {
                if (v >= (long) lo && v <= (long) hi) {
                    out.push_back((uint32_t) v);
                }
            }
        }
        item.clear();
    }
    return out;
}

// the rollbacks of a depth: LLAMA_TEST_RS_ROLLBACKS where set, else every one
static std::vector<uint32_t> rollbacks_of(uint32_t n_rs_seq) {
    std::vector<uint32_t> out = env_list("LLAMA_TEST_RS_ROLLBACKS", 1, n_rs_seq);
    if (out.empty()) {
        for (uint32_t r = 1; r <= n_rs_seq; ++r) {
            out.push_back(r);
        }
    }
    return out;
}

// The default, "all", gives every rollback case the same-width reference, which needs no switch point at all.  The
// switch points are per arch and per weight type (mmvq.cu's get_mmvq_*_max_batch_* tables): Qwen3.8 27B (IQ3_S,
// BF16 ssm_alpha/ssm_beta) reaches 8 and 32 on gfx1201, and gfx1151 also switches between widths 1 and 2, so a fixed
// list holds only where it was measured.  A list (ggml-cuda: MMVQ/MMVF_MAX_BATCH_SIZE, MMVF_MAX_BATCH_SIZE_FLAT)
// keeps the narrow reference inside one band.
static bool exact_all() {
    static const bool all = [] {
        const char * env = getenv("LLAMA_TEST_RS_EXACT_BAND");
        return env == nullptr || *env == '\0' || strcmp(env, "all") == 0;
    }();
    return all;
}

static const std::vector<uint32_t> & exact_bands() {
    static const std::vector<uint32_t> bands = [] {
        if (exact_all()) {
            return std::vector<uint32_t> {};
        }
        return env_list("LLAMA_TEST_RS_EXACT_BAND", 1, 255); // "0" gives an empty list: the old check
    }();
    return bands;
}

// true when the narrow reference (the prefix alone) and the verify batch fall on two sides of a kernel switch, so
// that the reference takes the verify batch's width (see the top of this file).  Only for a batch that can be rolled
// back (n_tokens <= n_rs_seq + 1): Phase B's longer batches are refused, and so would the reference's be.
static bool same_width_ref(uint32_t n_rs_seq, uint32_t p0, uint32_t n_tokens) {
    if (n_tokens > n_rs_seq + 1) {
        return false;
    }
    if (exact_all()) {
        return p0 < n_tokens;
    }
    for (const uint32_t band : exact_bands()) {
        if (p0 <= band && n_tokens > band) {
            return true;
        }
    }
    return false;
}

// a ubatch that holds the rollback tail (split_equal asserts n_ubatch > n_rs_seq + 1) and the whole batch
static uint32_t case_ubatch(uint32_t n_ubatch, uint32_t n_rs_seq, uint32_t n_tokens) {
    return std::max(n_ubatch, std::max(n_tokens, n_rs_seq + 2));
}

static llama_context * make_ctx(
        const common_params & params, llama_model * model,
        uint32_t n_rs_seq, uint32_t n_ubatch,
        uint32_t n_seq_max, uint32_t n_ctx) {
    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max  = n_seq_max;
    cparams.n_rs_seq   = n_rs_seq;
    cparams.n_ctx      = n_ctx;
    cparams.n_batch    = n_ctx;
    cparams.n_ubatch   = n_ubatch;
    cparams.kv_unified = false;
    return llama_init_from_model(model, cparams);
}

// all_logits: the batch is a verify (every token wants its logits), the only kind of batch the deep replay form
// (n_rs_seq > LLAMA_RS_REPLAY_DEEP_ABOVE) keeps for a rollback; below that depth it changes nothing but the outputs
static bool decode_batch(llama_context * ctx, const std::vector<llama_token> & toks,
                         llama_pos pos0, uint32_t n, llama_seq_id seq, bool last_logits, bool all_logits = false) {
    common_batch batch(ctx);
    for (uint32_t i = 0; i < n; ++i) {
        batch.add(toks[pos0 + i], pos0 + i, seq, all_logits || (last_logits && i + 1 == n));
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

static bool decode_one(llama_context * ctx, llama_token tok, llama_pos pos, llama_seq_id seq) {
    common_batch batch(ctx);
    batch.add(tok, pos, seq, true);
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

// The reference state of the accepted prefix toks[0, p0): the prefix alone, or (same_width) the prefix followed
// by a tail other than toks[p0, n_tokens) in one batch of n_tokens, rolled back to p0
static bool decode_reference(llama_context * ctx, const std::vector<llama_token> & toks, uint32_t p0,
                             uint32_t n_tokens, int n_vocab, bool same_width) {
    if (!same_width) {
        // a verify-shaped batch (all logits), as the rolled-back one: in the deep replay form only a verify is kept,
        // and a kept batch runs on the sequential GDN kernel, a prefill-shaped one of 17+ rows on the chunked one,
        // so a last-logit-only prefix would differ from the rollback by that alone (rollbacks 1..31 at depth 63)
        return decode_batch(ctx, toks, 0, p0, 0, true, /*all_logits=*/true);
    }
    std::vector<llama_token> alt(toks.begin(), toks.begin() + n_tokens);
    for (uint32_t i = p0; i < n_tokens; ++i) {
        alt[i] = (llama_token) ((toks[i] + 1 + (llama_token) (i % 3)) % n_vocab);
    }
    if (!decode_batch(ctx, alt, 0, n_tokens, 0, true, /*all_logits=*/true)) {
        return false;
    }
    if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) p0, -1)) {
        fprintf(stderr, "  [reference] seq_rm refused (n_tokens=%u p0=%u)\n", n_tokens, p0);
        return false;
    }
    return true;
}

static std::vector<llama_token> make_tokens(
        llama_context * ctx, const llama_vocab * vocab, uint32_t n_tokens, uint32_t n_vocab) {
    std::vector<llama_token> toks;
    if (llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE) {
        for (uint32_t i = 0; i < n_tokens; ++i) {
            toks.push_back((llama_token) ((7*i + 3) % n_vocab));
        }
    } else {
        auto toks0 = common_tokenize(ctx, "The quick brown fox jumps over the lazy dog", true);
        if (toks0.empty()) {
            toks0 = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        }
        for (uint32_t i = 0; i < n_tokens; ++i) {
            toks.push_back(toks0[i % toks0.size()] + (llama_token) ((i / toks0.size()) % 3));
        }
    }
    return toks;
}

// returns max logit diff, or -1 on hard error
static double run_case(
        const common_params & params, llama_model * model, llama_context * ctx_tok,
        const llama_vocab * vocab,
        uint32_t n_rs_seq, uint32_t n_ubatch,
        uint32_t n_tokens, uint32_t n_rollback, bool verbose, bool * refused_out = nullptr, bool verify = true) {
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks = make_tokens(ctx_tok, vocab, n_tokens, (uint32_t) n_vocab);

    n_ubatch = case_ubatch(n_ubatch, n_rs_seq, n_tokens);

    llama_context * ctx_roll = make_ctx(params, model, n_rs_seq, n_ubatch, 1, 512);
    llama_context * ctx_ref  = make_ctx(params, model, n_rs_seq, n_ubatch, 1, 512);
    if (ctx_roll == nullptr || ctx_ref == nullptr) {
        fprintf(stderr, "  [%s] failed to init contexts\n", __func__);
        if (ctx_roll) llama_free(ctx_roll);
        if (ctx_ref)  llama_free(ctx_ref);
        return -1;
    }

    const uint32_t p0 = n_tokens - n_rollback;

    bool ok = true;
    ok = ok && decode_batch(ctx_roll, toks, 0, n_tokens, 0, true, /*all_logits=*/verify);
    ok = ok && decode_reference(ctx_ref, toks, p0, n_tokens, n_vocab, same_width_ref(n_rs_seq, p0, n_tokens));
    if (!ok) {
        fprintf(stderr, "  [prefill] decode failed\n");
        llama_free(ctx_roll); llama_free(ctx_ref);
        return -1;
    }

    const bool rm = llama_memory_seq_rm(llama_get_memory(ctx_roll), 0, (llama_pos) p0, -1);
    if (!rm) {
        if (refused_out) {
            *refused_out = true;
        } else {
            fprintf(stderr, "  [rollback] seq_rm refused (n_tokens=%u rollback=%u)\n", n_tokens, n_rollback);
        }
        llama_free(ctx_roll); llama_free(ctx_ref);
        return -1;
    }

    double diff_max = 0.0;
    for (uint32_t i = p0; i < n_tokens; ++i) {
        if (!decode_one(ctx_roll, toks[i], (llama_pos) i, 0) ||
            !decode_one(ctx_ref,  toks[i], (llama_pos) i, 0)) {
            fprintf(stderr, "  [replay] decode failed at pos %u\n", i);
            llama_free(ctx_roll); llama_free(ctx_ref);
            return -1;
        }
        const float * l_roll = llama_get_logits_ith(ctx_roll, 0);
        const float * l_ref  = llama_get_logits_ith(ctx_ref,  0);
        if (l_roll == nullptr || l_ref == nullptr) {
            fprintf(stderr, "  [replay] missing logits at pos %u\n", i);
            llama_free(ctx_roll); llama_free(ctx_ref);
            return -1;
        }
        for (int t = 0; t < n_vocab; ++t) {
            const double d = std::fabs((double) l_roll[t] - (double) l_ref[t]);
            if (d > diff_max) diff_max = d;
        }
    }

    if (verbose) {
        fprintf(stderr, "  n_rs_seq=%2u n_ub=%4u n_tokens=%3u rollback=%2u ref=%s -> max diff %g\n",
                n_rs_seq, n_ubatch, n_tokens, n_rollback, same_width_ref(n_rs_seq, p0, n_tokens) ? "same-width" : "prefix",
                diff_max);
    }

    llama_free(ctx_roll);
    llama_free(ctx_ref);
    return diff_max;
}


// ---------------------------------------------------------------------------
// Phase D: a verify batch of K = n_rs_seq + 1 tokens, a rollback of r of them (K - r stay pending), then the
// sequence state is saved, loaded into a fresh context and the removed tokens are replayed there one at a
// time; the reference decodes only the accepted prefix (or, across the band, a batch of the same width, see the
// top of this file).  The restored pending tokens must replay exactly.
// Returns the max logit diff, or -1 on a hard error; *state_size = the size of the saved state.
static double run_restore_case(
        const common_params & params, llama_model * model, llama_context * ctx_tok,
        const llama_vocab * vocab, uint32_t n_rs_seq, uint32_t n_rollback, size_t * state_size) {
    const int      n_vocab  = llama_vocab_n_tokens(vocab);
    const uint32_t n_tokens = n_rs_seq + 1;
    const uint32_t n_ubatch = case_ubatch(32, n_rs_seq, n_tokens);
    const uint32_t p0       = n_tokens - n_rollback;

    std::vector<llama_token> toks = make_tokens(ctx_tok, vocab, n_tokens, (uint32_t) n_vocab);

    llama_context * ctx_roll = make_ctx(params, model, n_rs_seq, n_ubatch, 1, 512);
    llama_context * ctx_ref  = make_ctx(params, model, n_rs_seq, n_ubatch, 1, 512);
    llama_context * ctx_load = make_ctx(params, model, n_rs_seq, n_ubatch, 1, 512);
    const auto done = [&](double ret) {
        if (ctx_roll) llama_free(ctx_roll);
        if (ctx_ref)  llama_free(ctx_ref);
        if (ctx_load) llama_free(ctx_load);
        return ret;
    };
    if (ctx_roll == nullptr || ctx_ref == nullptr || ctx_load == nullptr) {
        fprintf(stderr, "  [%s] failed to init contexts\n", __func__);
        return done(-1);
    }

    if (!decode_batch(ctx_roll, toks, 0, n_tokens, 0, true, /*all_logits=*/true) ||
        !decode_reference(ctx_ref, toks, p0, n_tokens, n_vocab, same_width_ref(n_rs_seq, p0, n_tokens))) {
        fprintf(stderr, "  [restore] decode failed\n");
        return done(-1);
    }
    if (!llama_memory_seq_rm(llama_get_memory(ctx_roll), 0, (llama_pos) p0, -1)) {
        fprintf(stderr, "  [restore] seq_rm refused (n_rs_seq=%u rollback=%u)\n", n_rs_seq, n_rollback);
        return done(-1);
    }

    const size_t n_state = llama_state_seq_get_size(ctx_roll, 0);
    std::vector<uint8_t> state(n_state);
    if (n_state == 0 || llama_state_seq_get_data(ctx_roll, state.data(), state.size(), 0) != n_state) {
        fprintf(stderr, "  [restore] state save failed\n");
        return done(-1);
    }
    *state_size = n_state;
    if (llama_state_seq_set_data(ctx_load, state.data(), state.size(), 0) == 0) {
        fprintf(stderr, "  [restore] state load failed\n");
        return done(-1);
    }

    double diff_max = 0.0;
    for (uint32_t i = p0; i < n_tokens; ++i) {
        if (!decode_one(ctx_load, toks[i], (llama_pos) i, 0) || !decode_one(ctx_ref, toks[i], (llama_pos) i, 0)) {
            fprintf(stderr, "  [restore] replay decode failed at pos %u\n", i);
            return done(-1);
        }
        const float * l_load = llama_get_logits_ith(ctx_load, 0);
        const float * l_ref  = llama_get_logits_ith(ctx_ref,  0);
        if (l_load == nullptr || l_ref == nullptr) {
            fprintf(stderr, "  [restore] missing logits at pos %u\n", i);
            return done(-1);
        }
        for (int t = 0; t < n_vocab; ++t) {
            diff_max = std::max(diff_max, std::fabs((double) l_load[t] - (double) l_ref[t]));
        }
    }
    return done(diff_max);
}

// ---------------------------------------------------------------------------
// Phase C: a cell that find_slot MOVES between a verify batch and that
// sequence's rollback must keep its snapshot planes.  build_rs relocates the
// extra states (the cells inside [head, head+n_rs) that no sequence of this
// ubatch uses) by copying plane 0 only, so a moved cell's planes 1..n_rs_seq
// stay at the old index and are overwritten by the cells that take their
// place.  With n_seq_max = 3 and 3 resident sequences, a batch of
// [seq 0, seq 2] spans cells 0..2, and find_slot swaps seq 1 (cell 1) with
// seq 2 (cell 2): seq 1 becomes the extra state, its snapshots are read from
// its OLD cell, and its new cell keeps whatever the old cell 2 held.
//
//   moved = false : the two tokens are decoded one at a time, so no cell moves
//   moved = true  : the two tokens are decoded in ONE batch of [seq 0, seq 2]
//
// Both arms must produce identical logits for the rolled-back sequence.
static llama_context * make_ctx_seq( const common_params & params, llama_model * model,
        uint32_t n_rs_seq, uint32_t n_ubatch) {
    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max  = 3;
    cparams.n_rs_seq   = n_rs_seq;
    cparams.n_ctx      = 512;
    cparams.n_batch    = 512;
    cparams.n_ubatch   = n_ubatch;
    cparams.kv_unified = true; // a non-sequential split is what puts two seqs in one ubatch
    return llama_init_from_model(model, cparams);
}

static bool decode_pair(llama_context * ctx, llama_token t0, llama_token t1,
                        llama_pos pos, llama_seq_id s0, llama_seq_id s1, bool separate,
                        bool last_logits) {
    if (separate) {
        common_batch b0(ctx);
        b0.add(t0, pos, s0, last_logits);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b0.get()) != 0) {
            return false;
        }
        common_batch b1(ctx);
        b1.add(t1, pos, s1, last_logits);
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b1.get()) == 0;
    }
    common_batch b(ctx);
    b.add(t0, pos, s0, last_logits);
    b.add(t1, pos, s1, last_logits);
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0;
}

static std::vector<float> run_moved_cell(
        const common_params & params, llama_model * model, llama_context * ctx_tok,
        const llama_vocab * vocab, uint32_t n_rs_seq, uint32_t n_rollback,
        bool moved, bool verbose, bool * ok_out) {
    const int      n_vocab = llama_vocab_n_tokens(vocab);
    const uint32_t n_pre   = 6;
    const uint32_t K       = n_rs_seq + 1;

    *ok_out = false;
    std::vector<float> none;

    // distinct token streams per sequence, drawn from the shared pool
    std::vector<llama_token> pool = make_tokens(ctx_tok, vocab, 64, (uint32_t) n_vocab);
    auto tok = [&](uint32_t i, uint32_t s) { return pool[(i + 7u*s) % pool.size()]; };

    llama_context * ctx = make_ctx_seq(params, model, n_rs_seq, 32);
    if (ctx == nullptr) {
        return none;
    }

    bool ok = true;
    // 3 prefills -> cells 0, 1, 2 in sequence-id order
    for (llama_seq_id s = 0; s < 3; ++s) {
        common_batch b(ctx);
        for (uint32_t i = 0; i < n_pre; ++i) {
            b.add(tok(i, (uint32_t) s), (llama_pos) i, s, i + 1 == n_pre);
        }
        ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0;
    }
    // verify batch for seq 1: K tokens, so K-1 = n_rs_seq snapshot planes
    {
        common_batch b(ctx);
        for (uint32_t i = 0; i < K; ++i) {
            b.add(tok(n_pre + i, 1), (llama_pos) (n_pre + i), 1, i + 1 == K);
        }
        ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0;
    }
    // the move: seq 0 and seq 2 decode one token each
    ok = ok && decode_pair(ctx, tok(n_pre, 0), tok(n_pre, 2), (llama_pos) n_pre, 0, 2, !moved, false);
    if (!ok) {
        llama_free(ctx);
        return none;
    }
    // partial rollback of seq 1 into its verify batch, then replay
    const uint32_t p0 = n_pre + K - n_rollback;
    if (!llama_memory_seq_rm(llama_get_memory(ctx), 1, (llama_pos) p0, -1)) {
        if (verbose) {
            fprintf(stderr, "  [moved-cell] seq_rm refused (n_rs_seq=%u rollback=%u)\n", n_rs_seq, n_rollback);
        }
        llama_free(ctx);
        return none;
    }
    std::vector<float> last;
    for (uint32_t i = p0; i < n_pre + K; ++i) {
        if (!decode_one(ctx, tok(i, 1), (llama_pos) i, 1)) {
            llama_free(ctx);
            return none;
        }
        const float * l = llama_get_logits_ith(ctx, 0);
        if (l == nullptr) {
            llama_free(ctx);
            return none;
        }
        last.assign(l, l + n_vocab);
    }
    llama_free(ctx);
    *ok_out = true;
    return last;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.sampling.seed = 1234;
    params.n_predict     = 1;

    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    ggml_backend_load_all();

    common_init_result_ptr llama_init = common_init_from_params(params);
    llama_model * model = llama_init->model();
    if (model == nullptr) {
        fprintf(stderr, "failed to init model\n");
        return 1;
    }
    if (!llama_model_is_recurrent(model) && !llama_model_is_hybrid(model)) {
        fprintf(stderr, "skipping for non-recurrent model\n");
        return 0;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    constexpr double eps = 1e-5;
    int n_fail = 0;

    // Phase A: verify-batch shape.  n_tokens = K = n_rs_seq + 1, rollback the
    // whole allowed range.  This is exactly the speculative verify + partial
    // accept path for depth n_max = n_rs_seq.  A prefix on the narrow side of a kernel
    // switch (LLAMA_TEST_RS_EXACT_BAND) behind a wider verify batch gets the same-width reference.
    // LLAMA_TEST_RS_DEPTHS: the deep sweep (see the top of this file); unset, the 1..15 gate as always
    const std::vector<uint32_t> depths_env = env_list("LLAMA_TEST_RS_DEPTHS", 1, 255);
    std::vector<uint32_t> depths_a = depths_env;
    if (depths_a.empty()) {
        for (uint32_t n_rs_seq = 1; n_rs_seq <= 15; ++n_rs_seq) {
            depths_a.push_back(n_rs_seq);
        }
    }

    fprintf(stderr, "=== Phase A: verify-batch shape (n_tokens = n_rs_seq+1) ===\n");
    for (const uint32_t n_rs_seq : depths_a) {
        const uint32_t n_tokens   = n_rs_seq + 1;
        int fail_a = 0;
        for (const uint32_t r : rollbacks_of(n_rs_seq)) {
            const double d = run_case(params, model, llama_init->context(), vocab, n_rs_seq, 32, n_tokens, r, false);
            if (d < 0 || d > eps) {
                fprintf(stderr, "FAIL A: n_rs_seq=%u rollback=%u max diff=%g\n", n_rs_seq, r, d);
                ++fail_a;
            }
        }
        n_fail += fail_a;
        fprintf(stderr, "  n_rs_seq=%2u verify shape: %s\n", n_rs_seq, fail_a ? "FAIL" : "PASS");
    }

    // Phase B: a batch deeper than the pending capacity, n_tokens > n_rs_seq + 1.  The replay engine
    // keeps no pending columns for such a batch (find_slot(): rs_pend is only set for 2..n_rs_seq + 1
    // tokens), so a batch that long cannot be rolled back into at all and every rollback into it must be
    // REFUSED.  (The deleted snapshot engine carried a separate, wider `n_rs_batch` bound here; TODO #401.)
    fprintf(stderr, "=== Phase B: deeper than K (n_tokens > n_rs_seq+1) refuses every rollback ===\n");
    std::vector<uint32_t> depths_b = { 7, 11, 15 };
    for (const uint32_t n_rs_seq : depths_env) {
        if (n_rs_seq > 15) {
            depths_b.push_back(n_rs_seq);
        }
    }
    for (const uint32_t n_rs_seq : depths_b) {
        const uint32_t K = n_rs_seq + 1;
        for (uint32_t extra = 1; extra <= 16; extra += 5) {
            const uint32_t n_tokens = K + extra;
            int fail_b = 0;
            for (const uint32_t r : rollbacks_of(n_rs_seq)) {
                bool refused = false;
                const double d = run_case(params, model, llama_init->context(), vocab, n_rs_seq, 32,
                                          n_tokens, r, false, &refused);
                if (d >= 0 || !refused) {
                    fprintf(stderr, "FAIL B: n_rs_seq=%u n_tokens=%u rollback=%u was NOT refused (d=%g)\n",
                            n_rs_seq, n_tokens, r, d);
                    ++fail_b;
                }
            }
            n_fail += fail_b;
            fprintf(stderr, "  n_rs_seq=%2u n_tokens=%2u: %s\n",
                    n_rs_seq, n_tokens, fail_b ? "FAIL" : "PASS");
        }
    }

    // Phase E: in the deep form (n_rs_seq > LLAMA_RS_REPLAY_DEEP_ABOVE) only a verify batch (every token wants its
    // logits) stays pending: a prefill-shaped batch of the same 2..n_rs_seq + 1 tokens (logits on the last token
    // only, the server's prompt chunks) keeps the plain kernels, so arming the deep depth moves no arithmetic until
    // a draft is verified, and a rollback into such a batch is refused like Phase B's.  Listed depths above 15 only.
    {
        bool header = false;
        for (const uint32_t n_rs_seq : depths_env) {
            if (n_rs_seq <= 15) {
                continue;
            }
            if (!header) {
                fprintf(stderr, "=== Phase E: deep form, a prefill-shaped batch (last logits only) is not kept ===\n");
                header = true;
            }
            int fail_e = 0;
            for (const uint32_t n_tokens : { 2u, (n_rs_seq + 1)/2, n_rs_seq + 1 }) {
                bool refused = false;
                const double d = run_case(params, model, llama_init->context(), vocab, n_rs_seq, 32,
                                          n_tokens, 1, false, &refused, /*verify=*/false);
                if (d >= 0 || !refused) {
                    fprintf(stderr, "FAIL E: n_rs_seq=%u n_tokens=%u: a prefill-shaped batch was kept (d=%g)\n",
                            n_rs_seq, n_tokens, d);
                    ++fail_e;
                }
            }
            n_fail += fail_e;
            fprintf(stderr, "  n_rs_seq=%2u prefill-shaped: %s\n", n_rs_seq, fail_e ? "FAIL" : "PASS");
        }
    }

    // Phase C: a find_slot-moved cell keeps its pending columns.  The two arms
    // differ only in whether seq 1's cell is relocated between its verify batch and
    // the rollback (one batch of [seq 0, seq 2] vs the same two tokens decoded one
    // at a time), so their logits must match.
    {
        fprintf(stderr, "=== Phase C: a moved cell keeps its pending columns (3 sequences) ===\n");
        for (uint32_t n_rs_seq = 1; n_rs_seq <= 8; n_rs_seq *= 2) {
            int fail_c = 0;
            for (uint32_t r = 1; r <= n_rs_seq; ++r) {
                bool ok_a = false, ok_b = false;
                std::vector<float> a = run_moved_cell(params, model, llama_init->context(), vocab, n_rs_seq, r, false, false, &ok_a);
                std::vector<float> b = run_moved_cell(params, model, llama_init->context(), vocab, n_rs_seq, r, true,  false, &ok_b);
                if (!ok_a || !ok_b || a.empty() || a.size() != b.size()) {
                    fprintf(stderr, "FAIL C: n_rs_seq=%u rollback=%u: arm did not run (ok_plain=%d ok_moved=%d)\n",
                            n_rs_seq, r, (int) ok_a, (int) ok_b);
                    ++fail_c;
                    continue;
                }
                double d = 0.0;
                for (size_t t = 0; t < a.size(); ++t) {
                    d = std::max(d, std::fabs((double) a[t] - (double) b[t]));
                }
                if (d > eps) {
                    fprintf(stderr, "FAIL C: n_rs_seq=%u rollback=%u max diff=%g\n", n_rs_seq, r, d);
                    ++fail_c;
                }
            }
            n_fail += fail_c;
            fprintf(stderr, "  n_rs_seq=%2u moved cell: %s\n", n_rs_seq, fail_c ? "FAIL" : "PASS");
        }
    }

    // Phase D: only on request (LLAMA_TEST_RS_DEPTHS), so the default gate keeps its cases and its time
    if (!depths_env.empty()) {
        fprintf(stderr, "=== Phase D: a saved and restored state with pending tokens replays exactly ===\n");
        for (const uint32_t n_rs_seq : depths_env) {
            int fail_d = 0;
            size_t size_min = SIZE_MAX, size_max = 0;
            for (const uint32_t r : rollbacks_of(n_rs_seq)) {
                size_t n_state = 0;
                const double d = run_restore_case(params, model, llama_init->context(), vocab, n_rs_seq, r, &n_state);
                if (d < 0 || d > eps) {
                    fprintf(stderr, "FAIL D: n_rs_seq=%u rollback=%u max diff=%g\n", n_rs_seq, r, d);
                    ++fail_d;
                }
                if (n_state > 0) {
                    size_min = std::min(size_min, n_state);
                    size_max = std::max(size_max, n_state);
                }
            }
            n_fail += fail_d;
            fprintf(stderr, "  n_rs_seq=%2u restore: %s (state %.2f..%.2f MiB)\n", n_rs_seq, fail_d ? "FAIL" : "PASS",
                    size_max ? size_min/1048576.0 : 0.0, size_max/1048576.0);
        }
    }

    fprintf(stderr, "\n%s: total failures = %d\n", n_fail ? "FAIL" : "PASS", n_fail);
    return n_fail ? 2 : 0;
}

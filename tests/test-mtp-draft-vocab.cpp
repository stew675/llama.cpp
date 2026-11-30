// Regression test for llama_context_params::mtp_draft_vocab.
//
// The draft vocabulary subset belongs to the MTP context that asked for it. Contexts over the same model with a
// different setting (0 = full vocabulary, or another N) must each draft over their own vocabulary, whatever order
// they were created in and while they are alive at the same time.
//
// Needs a qwen35 or qwen35moe model with an MTP head whose MTP block uses the model LM head, e.g.:
//
//   test-mtp-draft-vocab -m Qwen3.8-27B-UD-IQ4_XS.gguf -ngl 99
//
// A context with N > 0 must produce -inf exactly at the token ids outside the planned subset
// (script-balanced by default via llama-mtp-vocab-plan.h, or legacy {id < N} + control + user-defined
// when LLAMA_MTP_VOCAB_BALANCED=0), and its finite logits must match those of a full-vocabulary context
// fed the same inputs. A context with N = 0 must produce finite logits everywhere.

#include "arg.h"
#include "common.h"
#include "llama.h"

#include "../src/llama-ext.h"
#include "llama-mtp-vocab-plan.h"

#include <algorithm>
#include <atomic>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

struct scoped_env_override {
    std::string name;
    bool        had_prev = false;
    std::string prev;

    scoped_env_override(const char * key, const char * value) : name(key) {
        if (const char * old = std::getenv(key)) {
            had_prev = true;
            prev     = old;
        }
        set(value);
    }

    ~scoped_env_override() {
        set(had_prev ? prev.c_str() : nullptr);
    }

    scoped_env_override(const scoped_env_override &) = delete;
    scoped_env_override & operator=(const scoped_env_override &) = delete;

private:
    void set(const char * value) const {
#ifdef _WIN32
        _putenv_s(name.c_str(), value ? value : "");
#else
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }
};

struct mtp_ctx {
    int32_t        n_vocab_draft; // requested mtp_draft_vocab
    llama_context_ptr ctx;
};

static llama_context_ptr make_ctx(llama_model * model, int32_t n_vocab_draft) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 256;
    cparams.n_batch         = 16;
    cparams.n_ubatch        = 16;
    cparams.n_seq_max       = 1;
    cparams.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
    cparams.mtp_draft_vocab = n_vocab_draft;
    cparams.n_rs_seq        = 0;
    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    if (ctx) {
        llama_set_embeddings_nextn(ctx.get(), true, /*masked*/ true);
    }
    return ctx;
}

// true for the token ids a context with mtp_draft_vocab = n may draft
static std::vector<uint8_t> draft_mask(const llama_vocab * vocab, int32_t n, bool balanced = true) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<uint8_t> mask((size_t) n_vocab, 1);
    if (n <= 0 || n >= n_vocab) {
        return mask;
    }
    llama_mtp_vocab_plan_params plan_params;
    plan_params.balanced = balanced;
    char stack_buf[256];
    std::string tmp_piece;
    const std::vector<int64_t> ids = llama_mtp_vocab_build_plan(
        n_vocab,
        n,
        [&](int32_t t) -> llama_mtp_vocab_token_info {
            const int attr = (int) llama_vocab_get_attr(vocab, t);
            llama_mtp_vocab_token_info info;
            info.is_special = (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) != 0;
            info.is_byte    = (attr & LLAMA_TOKEN_ATTR_BYTE) != 0;
            info.is_unused  = (attr & LLAMA_TOKEN_ATTR_UNUSED) != 0;
            if (!info.is_special && !info.is_unused) {
                int32_t len = llama_token_to_piece(vocab, t, stack_buf, (int32_t) sizeof(stack_buf), 0, /*special=*/ true);
                if (len < 0) {
                    tmp_piece.resize((size_t) (-len));
                    len = llama_token_to_piece(vocab, t, tmp_piece.data(), (int32_t) tmp_piece.size(), 0, /*special=*/ true);
                    if (len > 0) {
                        info.piece = std::string_view(tmp_piece.data(), (size_t) len);
                    }
                } else if (len > 0) {
                    info.piece = std::string_view(stack_buf, (size_t) len);
                }
            }
            return info;
        },
        plan_params);
    mask.assign((size_t) n_vocab, 0);
    for (int64_t id : ids) {
        if (id >= 0 && id < n_vocab) {
            mask[(size_t) id] = 1;
        }
    }
    return mask;
}

// decode one token with a pseudo-random hidden state at position pos; return the draft logits
static bool decode_step(llama_model * model, llama_context * ctx, llama_pos pos, std::vector<float> & out) {
    const int32_t n_embd  = llama_model_n_embd_out(model);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const int32_t idx = llama_batch_ext_add_token(batch, 0, (llama_token) ((pos * 7919 + 13) % 30000));
    if (idx < 0) {
        llama_batch_ext_free(batch);
        fprintf(stderr, "llama_batch_ext_add_token failed: %d\n", idx);
        return false;
    }

    std::mt19937 rng(1000 + pos);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> state((size_t) n_embd);
    for (int32_t i = 0; i < n_embd; ++i) {
        state[(size_t) i] = dist(rng);
    }
    if (!llama_batch_ext_set_embd_state(batch, idx, { state.data(), 1, (size_t) n_embd }) ||
        !llama_batch_ext_set_pos(batch, idx, &pos) ||
        !llama_batch_ext_set_output_logits(batch, idx, true)) {
        llama_batch_ext_free(batch);
        fprintf(stderr, "failed to populate the draft batch\n");
        return false;
    }

    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    if (rc != 0) {
        fprintf(stderr, "llama_process failed: %d\n", rc);
        return false;
    }
    const float * logits = llama_get_logits_ith(ctx, -1);
    out.assign(logits, logits + n_vocab);
    return true;
}

// check the draft logits of a context against its own mask, and against full-vocabulary logits for the same inputs
static bool check_logits(const std::string & label, const std::vector<float> & logits, const std::vector<uint8_t> & mask,
        const std::vector<float> & ref) {
    size_t n_cmp     = 0;    // finite logits compared with the reference
    size_t n_bad_inf = 0;    // -inf (or non-finite) where the context may draft
    size_t n_bad_fin = 0;    // finite where the context must not draft
    size_t n_bad_val = 0;    // finite, but different from the full-vocabulary reference
    double max_diff  = 0.0;
    for (size_t t = 0; t < logits.size(); ++t) {
        const float v = logits[t];
        if (mask[t]) {
            if (!std::isfinite(v)) {
                n_bad_inf++;
            } else if (!ref.empty()) {
                n_cmp++;
                const double d = std::fabs((double) v - (double) ref[t]);
                max_diff = std::max(max_diff, d);
                if (d > 1e-2 * std::max(1.0, std::fabs((double) ref[t]))) {
                    n_bad_val++;
                }
            }
        } else if (!(std::isinf(v) && v < 0)) {
            n_bad_fin++;
        }
    }
    size_t n_keep = 0;
    for (uint8_t m : mask) {
        n_keep += m;
    }
    const size_t i_max = std::max_element(logits.begin(), logits.end()) - logits.begin();
    const bool ok = n_bad_inf == 0 && n_bad_fin == 0 && n_bad_val == 0;
    fprintf(stderr, "  %-44s %s draftable %zu/%zu, non-finite inside %zu, finite outside %zu, argmax %zu (%.3f), "
            "vs full vocab: %zu compared, %zu mismatches, max |diff| %.3g\n",
            label.c_str(), ok ? "OK  " : "FAIL", n_keep, mask.size(), n_bad_inf, n_bad_fin, i_max, logits[i_max],
            n_cmp, n_bad_val, max_diff);
    return ok;
}

// decode the same inputs, interleaved, in every context plus a full-vocabulary reference context, and check each
static bool run_interleaved(llama_model * model, const std::string & name, std::vector<mtp_ctx> & ctxs, int n_steps,
        bool balanced = true) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    bool ok = true;
    for (int step = 0; step < n_steps; ++step) {
        std::vector<std::vector<float>> logits(ctxs.size());
        for (size_t i = 0; i < ctxs.size(); ++i) {
            if (!decode_step(model, ctxs[i].ctx.get(), step, logits[i])) {
                return false;
            }
        }
        const std::vector<float> * ref = nullptr;
        for (size_t i = 0; i < ctxs.size(); ++i) {
            if (ctxs[i].n_vocab_draft == 0) {
                ref = &logits[i];
            }
        }
        for (size_t i = 0; i < ctxs.size(); ++i) {
            const std::string label = name + " step " + std::to_string(step) + " ctx " + std::string(1, char('A' + i)) +
                                      " (N=" + std::to_string(ctxs[i].n_vocab_draft) +
                                      (balanced ? ", bal" : ", leg") + ")";
            ok &= check_logits(label, logits[i], draft_mask(vocab, ctxs[i].n_vocab_draft, balanced),
                               ref && ctxs[i].n_vocab_draft != 0 ? *ref : std::vector<float>());
        }
    }
    return ok;
}

// create contexts one after the other, in the given order, then decode them interleaved
static bool test_sequential(llama_model * model, const std::vector<int32_t> & ns, bool add_ref, bool balanced = true) {
    std::string name;
    std::vector<mtp_ctx> ctxs;
    for (int32_t n : ns) {
        name += (name.empty() ? "" : ",") + std::to_string(n);
        ctxs.push_back({ n, make_ctx(model, n) });
        if (!ctxs.back().ctx) {
            fprintf(stderr, "failed to create context N=%d\n", n);
            return false;
        }
    }
    name = (balanced ? "create " : "create [legacy] ") + name;
    if (add_ref) {
        ctxs.push_back({ 0, make_ctx(model, 0) });
    }
    fprintf(stderr, "%s:\n", name.c_str());
    return run_interleaved(model, name, ctxs, 3, balanced);
}

// create two contexts from two threads at the same time, then decode them interleaved
static bool test_concurrent(llama_model * model, int32_t n1, int32_t n2) {
    const std::string name = "concurrent " + std::to_string(n1) + "," + std::to_string(n2);
    fprintf(stderr, "%s:\n", name.c_str());
    std::vector<mtp_ctx> ctxs(2);
    ctxs[0].n_vocab_draft = n1;
    ctxs[1].n_vocab_draft = n2;
    std::atomic<bool> go(false);
    std::thread t0([&] { while (!go) { std::this_thread::yield(); } ctxs[0].ctx = make_ctx(model, n1); });
    std::thread t1([&] { while (!go) { std::this_thread::yield(); } ctxs[1].ctx = make_ctx(model, n2); });
    go = true;
    t0.join();
    t1.join();
    if (!ctxs[0].ctx || !ctxs[1].ctx) {
        fprintf(stderr, "failed to create contexts\n");
        return false;
    }
    ctxs.push_back({ 0, make_ctx(model, 0) });
    return run_interleaved(model, name, ctxs, 2);
}

// The membership API and the full-head switch are what the MTP drafter's per-request fallback rides on: membership
// must be the ids the subset's rows really scatter to, and the switch must score the full head and then restore the
// subset's logits exactly.
static bool test_membership_and_full(llama_model * model, int32_t n1, bool balanced = true) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const std::vector<uint8_t> mask = draft_mask(vocab, n1, balanced);
    fprintf(stderr, "membership + full-head switch (%s), N = %d\n", balanced ? "balanced" : "legacy", n1);

    llama_context_ptr ctx_full = make_ctx(model, 0);
    llama_context_ptr ctx_sub  = make_ctx(model, n1);
    llama_context_ptr ctx_flip = make_ctx(model, n1);
    if (!ctx_full || !ctx_sub || !ctx_flip) {
        fprintf(stderr, "  context creation failed\n");
        return false;
    }

    size_t n_bad_member = 0;
    for (int32_t t = 0; t < n_vocab; ++t) {
        n_bad_member += llama_mtp_draft_vocab_contains(ctx_sub.get(), t) != (mask[(size_t) t] != 0) ? 1 : 0;
    }
    size_t n_bad_none = 0;
    for (int32_t t = 0; t < n_vocab; t += 97) {
        n_bad_none += llama_mtp_draft_vocab_contains(ctx_full.get(), t) ? 1 : 0;
    }
    // a context with no subset has no members, and the switch is a no-op on it
    const bool rc_none   = llama_set_mtp_draft_full(ctx_full.get(), true) == 0;
    const bool rc_subset = llama_set_mtp_draft_full(ctx_sub.get(), true) != 0;
    llama_set_mtp_draft_full(ctx_sub.get(), false);

    std::vector<float> ref, sub_a, sub_b, flip_a, flip_b, flip_c;
    bool ok = n_bad_member == 0 && n_bad_none == 0 && rc_none && rc_subset;
    ok = ok && decode_step(model, ctx_full.get(), 0, ref) && decode_step(model, ctx_sub.get(), 0, sub_a);
    ok = ok && check_logits("subset context (p0)", sub_a, mask, ref);
    ok = ok && decode_step(model, ctx_full.get(), 1, ref) && decode_step(model, ctx_sub.get(), 1, sub_b);
    ok = ok && check_logits("subset context (p1)", sub_b, mask, ref);

    // the same two steps with the full head on in the middle: finite everywhere, equal to the reference arm
    ok = ok && decode_step(model, ctx_flip.get(), 0, flip_a);
    ok = ok && check_logits("subset context before the flip (p0)", flip_a, mask, sub_a);
    ok = ok && llama_set_mtp_draft_full(ctx_flip.get(), true) != 0;
    ok = ok && decode_step(model, ctx_flip.get(), 1, flip_b);
    ok = ok && check_logits("full-head arm (p1)", flip_b, std::vector<uint8_t>((size_t) n_vocab, 1), ref);
    ok = ok && llama_set_mtp_draft_full(ctx_flip.get(), false) != 0;
    ok = ok && decode_step(model, ctx_flip.get(), 2, flip_c);
    std::vector<float> sub_c;
    ok = ok && decode_step(model, ctx_sub.get(), 2, sub_c);
    ok = ok && check_logits("subset restored (p2)", flip_c, mask, sub_c);

    fprintf(stderr, "  membership: %zu mismatches, %zu set without a subset, switch rc %d/%d\n",
            n_bad_member, n_bad_none, (int) rc_subset, (int) rc_none);
    return ok;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    llama_backend_init();
    ggml_backend_load_all();

    llama_model_params mparams = common_model_params_to_llama(params);
    mparams.load_mtp = true;
    llama_model_ptr model(llama_model_load_from_file(params.model.path.c_str(), mparams));
    if (!model) {
        fprintf(stderr, "failed to load model\n");
        return 1;
    }
    if (llama_model_n_layer_nextn(model.get()) == 0) {
        fprintf(stderr, "model has no MTP layers, skipping\n");
        return 0;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const int32_t n1 = std::min(65536, n_vocab / 2);
    const int32_t n2 = std::min(32768, n_vocab / 4);

    bool ok = true;
    {
        // default balanced mode (explicitly set so ambient env cannot skew the arm)
        scoped_env_override env_bal("LLAMA_MTP_VOCAB_BALANCED", "1");
        ok &= test_sequential(model.get(), { n1, 0 },  false, true); // A = N then B = 0
        ok &= test_sequential(model.get(), { 0, n1 },  false, true); // A = 0 then B = N
        ok &= test_sequential(model.get(), { n1, n2 }, true,  true); // A = N1 then B = N2
        ok &= test_sequential(model.get(), { n2, n2 }, true,  true); // two contexts with the same N
        ok &= test_concurrent(model.get(), n1, n2);                  // simultaneous creation
        ok &= test_membership_and_full(model.get(), n1, true);       // membership + the full-head switch
        // a subset freed with its last context and requested again
        ok &= test_sequential(model.get(), { n2 }, true, true);
    }
    {
        // explicit legacy prefix arm (LLAMA_MTP_VOCAB_BALANCED=0)
        scoped_env_override env_leg("LLAMA_MTP_VOCAB_BALANCED", "0");
        ok &= test_sequential(model.get(), { n1, 0 }, false, false);
        ok &= test_membership_and_full(model.get(), n1, false);
    }

    fprintf(stderr, "%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"
#include "speculative-adaptive.h"

#include "../src/llama-ext.h" // staging API: llama_set_embeddings_nextn_from (used by the MTP prompt-tail ingest)
#include "../src/llama-mtp-helpers.h" // pure C++ MTP ping-pong helpers (M4-D)

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <cinttypes>
#include <unordered_map>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// The cumulative-probability cut of the DFlash and DFlash2 drafts (LLAMA_DFLASH_P_CUM / LLAMA_DFLASH2_P_CUM):
// unset = the default 0.3 (off under a Meta tensor split, where a variable verify width re-plans the graph every
// step), "0" turns the cut off, any other value in (0, 1] is the threshold.
static float common_dflash_p_cum(const char * name, const llama_model * model) {
    static constexpr float def = 0.3f;
    const char * v = getenv(name);
    if (v == nullptr || *v == '\0') {
        for (int32_t i = 0; model != nullptr && i < llama_model_n_devices(model); ++i) {
            const ggml_backend_dev_t dev = llama_model_get_device(model, i);
            if (dev != nullptr && ggml_backend_dev_is_meta(dev)) {
                return 0.0f;
            }
        }
        return def;
    }
    const float p = (float) atof(v);
    return p <= 0.0f ? 0.0f : std::min(p, 1.0f);
}

// DFlash2 adaptive draft depth (LLAMA_DFLASH2_ADAPTIVE): unset = on, "0" = kill switch, any other value =
// on; default off under a Meta tensor split, where a variable draft/verify width re-plans the graph (the
// same reason LLAMA_DFLASH2_P_CUM defaults off there), and an explicit value in the environment overrides.
static bool common_dflash2_adaptive_enabled(const llama_model * model) {
    const char * v = getenv("LLAMA_DFLASH2_ADAPTIVE");
    if (v != nullptr && *v != '\0') {
        return atoi(v) != 0;
    }
    for (int32_t i = 0; model != nullptr && i < llama_model_n_devices(model); ++i) {
        const ggml_backend_dev_t dev = llama_model_get_device(model, i);
        if (dev != nullptr && ggml_backend_dev_is_meta(dev)) {
            return false;
        }
    }
    return true;
}

// A draft context's KV cache has to stay contiguous with the rows a process() call ingests into it: the batch
// check requires the first ingested position to be the cache's seq_pos_max + 1.  It does not stay contiguous on
// its own, because a prompt is routinely only partially reused - the slot keeps a prefix from an earlier task, so
// the draft's rows end below the first row the new task ingests.  Two causes, one shape:
//   - the ingest tail (LLAMA_DFLASH_INGEST_TAIL / LLAMA_MTP_INGEST_TAIL): the draft ingests only the last n_swa rows
//     of the prompt, so a prefix kept from a shorter earlier prompt is entirely below the new prompt's window;
//   - a restored context checkpoint, which can skip the task (and only the task) forward.
// The stale prefix carries nothing - every row is older than the window of the prompt's end, so no later row can
// attend to it - and dropping it makes the draft start a fresh run at the first ingested row, exactly as it does
// for a first-ever prompt.  Only a strict (non-M-RoPE) draft needs that: the batch check lets an M-RoPE draft jump
// forward, and those rows are attended while they are still inside the window, so nothing changes there.
// The other direction (the draft ahead of the target, e.g. after a restore) is rejected by both rules, so the
// overlapping tail is always trimmed - this call re-ingests those positions.
static void spec_draft_align_cache(llama_context * ctx_dft, llama_seq_id seq_id, llama_pos pos_first, bool strict_pos) {
    auto * mem = llama_get_memory(ctx_dft);
    if (mem == nullptr || pos_first < 0) {
        return;
    }

    const llama_pos pos_max = llama_memory_seq_pos_max(mem, seq_id);

    if (pos_max < 0 || pos_max + 1 == pos_first) {
        return;
    }

    if (pos_max + 1 > pos_first) {
        const bool ok = llama_memory_seq_rm(mem, seq_id, pos_first, -1);
        COM_DBG("%s: draft cache of sequence %d trimmed to %d (the batch starts at %d) - %s\n",
                __func__, (int) seq_id, (int) pos_first, (int) pos_first, ok ? "ok" : "failed");
        return;
    }

    if (!strict_pos) {
        return;
    }

    const bool ok = llama_memory_seq_rm(mem, seq_id, -1, -1);
    COM_DBG("%s: draft cache of sequence %d dropped its stale prefix (pos_max = %d, the batch starts at %d) - %s\n",
            __func__, (int) seq_id, (int) pos_max, (int) pos_first, ok ? "ok" : "failed");
}

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",               COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",       COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",       COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",          COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-mtp-adaptive", COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE},
    {"draft-dfly",         COMMON_SPECULATIVE_TYPE_DRAFT_DFLY},
    {"draft-dflash",       COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",       COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",      COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr",     COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",       COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",        COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",      COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",          COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-v2",           COMMON_SPECULATIVE_TYPE_NGRAM_V2},
    {"ngram-cache",        COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// TODO #234: verify-batch alignment across the sequences drafted in one call (see align_draft_caps()).
//
// `llama_memory_hybrid::init_batch()` splits a decode batch with `llama_batch_allocr::split_equal()`, which
// takes one token per sequence set per round and STOPS when the shortest set runs out.  Every sequence that
// verifies in the same step must therefore present the SAME row count (its sampled token plus its draft);
// otherwise the longer sequence's drafted tail becomes a SECOND ubatch and the target model runs a full
// extra pass for that one step.  Nothing in the fixed-depth path produced a difference (every slot drafted
// `n_max`), but the adaptive controller holds a per-sequence depth, so two verifying slots routinely
// disagree and one decode becomes two passes.  Measured on the r152 tree (Qwen3.8-27B UD-Q4_K_XL, 2x R9700
// on the x8 root ports, `-sm tensor --parallel 2 --kv-unified -c 32768 -fa on`, greedy, `n_predict 400`):
// two slots at DIVERGING adaptive depths aggregate 108.1 t/s against 145.6 t/s for two slots whose drafts are
// the same length (73.5/57.5 vs 98.5/78.5 per slot), and at 3 GPUs 86.9 vs 132.2 t/s.  Same two prompts, so
// the whole difference is the split.  Padding the shorter sequence to the same length is NOT an option: a
// padded row advances the recurrent state in `mem_recr->prepare()`.
//
// So: a drafter that chooses its own length per sequence (`draft-mtp-adaptive`) aligns its sequences' caps to
// one width in the call, which is `align_draft_caps()`.  It is deliberately NOT a cut of the finished drafts
// to the shortest one: that was measured and it is a LOSS wherever the lengths differ because of CONTENT
// rather than a cap.  On the reporter's own chain (`--spec-type ngram-mod,draft-dflash` with a DFlash2 draft,
// 27B, 2 GPU, recall + prose, `-n 200`) the `min` cut fires on every step whose n-gram match is shorter than
// the DFlash block, truncates the OTHER slot's good draft, and the pair aggregates 65.6 -> 61.7 t/s (-6 %)
// while the prose slot's acceptance falls 74 % -> 50 %: splits 12 -> 1, and the lost proposals cost far more
// than the removed pass.  The cut is right only for a mismatch a CAP caused (the band bound, or a slot that is
// running out of tokens), which `align_draft_caps()` handles inside the one drafter whose caps those are.
// Every part of it is inert with a single drafting sequence, which is every `llama-cli` / MTP gate run.
static bool spec_align_enabled() {
    static const bool enabled = []() {
        const char * env = getenv("LLAMA_SPEC_ALIGN");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// the verify width the decode kernels serve from their small-batch families (MMVQ/MMVF, and the FA decode
// tile); the aligned draft depth is bounded by it so a multi-slot verify batch does not leave them
//
// `LLAMA_SPEC_ALIGN_WIDTH_BAND` (default 16, 0/1 = off) applies only where there is no MoE expert-cache
// arena: on a host-expert config the arena's own band replaces it (`band`, which answers a different
// question -- how many rows the arena serves from VRAM -- and is 0 without one).  Measured on r184 (4
// concurrent slots, `draft-mtp-adaptive`, `--spec-draft-n-max 7`, one binary): an unbounded depth of 7 per
// slot (28-32 rows) costs 31.8 % on 35B-A3B 3 GPU, 27.5 % on qwen4exp 2 GPU and 9.5 % on dense 27B 3 GPU
// against the same arms bounded at 16 rows; width 16 also beats width 8 on 3 of 4 fixed-depth shapes, so
// 16 is the bound and not 8.  Inert with fewer than 3 drafting sequences (16 / 2 - 1 = 7 = a single
// sequence's own cap).
static int spec_align_width_band() {
    static const int band = []() {
        const char * env = getenv("LLAMA_SPEC_ALIGN_WIDTH_BAND");
        const int v = env != nullptr ? atoi(env) : 16;
        return v > 1 ? v : 0;
    }();
    return band;
}

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    // optional: the prompt of `seq_id` about to be processed ends at position `n_prompt` (exclusive)
    virtual void set_prompt_end(llama_seq_id /*seq_id*/, llama_pos /*n_prompt*/) {}

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // optional: report a partial acceptance that the context could not apply
    // (checkpoint-restore path); accept() will not be called for that round
    virtual void accept_partial(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/) {}

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}
};

struct common_speculative_impl_draft_dfly final : public common_speculative_impl {
    common_params_speculative_draft params;

    common_speculative_impl_draft_dfly(const common_params_speculative & config, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_DFLY, n_seq, config.draft.n_max)
        , params(config.draft) {
        if (!params.ctx_dft || !params.ctx_tgt || params.probabilistic) {
            throw std::runtime_error("draft-dfly requires an HY4 Flash DFly2 sidecar and greedy drafting");
        }
        char buf[32];
        const auto * model = llama_get_model(params.ctx_dft);
        if (llama_model_meta_val_str(model, "hy_v4_next_dfly.block_size", buf, sizeof(buf)) < 0) {
            throw std::runtime_error("missing DFly2 block size");
        }
        const int32_t limit = std::atoi(buf) - 1;
        if (n_max > limit) {
            LOG_WRN("%s: limiting DFly2 to %d proposals for this sidecar\n", __func__, limit);
            n_max = limit;
            params.n_min = std::min(params.n_min, n_max);
        }
    }

    void begin(llama_seq_id, const llama_tokens &) override {}
    void accept(llama_seq_id, uint16_t, bool) override {}
    bool process(const common_batch &) override { return true; }

    void draft(common_speculative_draft_params_vec & dparams) override {
        std::vector<llama_dfly_request> requests;
        int32_t width = 0;
        for (llama_seq_id seq = 0; seq < (llama_seq_id) dparams.size(); ++seq) {
            const auto & dp = dparams[seq];
            if (dp.drafting && dp.n_max != 0 && n_max > 0) {
                requests.push_back({seq, dp.id_last, dp.pos0, {}, {}});
                width = std::max(width, dp.n_max < 0 ? n_max : std::min(dp.n_max, n_max));
            }
        }
        if (requests.empty()) {
            return;
        }
        if (!llama_dfly_draft(params.ctx_dft, requests, width)) {
            LOG_ERR("%s: DFly2 draft failed\n", __func__);
            return;
        }
        for (const auto & r : requests) {
            auto & result = *dparams[r.seq_id].result;
            for (size_t i = 0; i < r.tokens.size() && r.confidence[i] >= params.p_min; ++i) {
                result.push_back(r.tokens[i]);
            }
            if ((int) result.size() < params.n_min) {
                result.clear();
            }
        }
    }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                if (same_width && t.source) {
                    batch.add_embd(*t.source, t.source_row, n_embd, t.pos.data(), t.seq_id, output);
                    continue;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    bool    is_mrope   = false;
    bool    strict_pos = true;  // the draft's batch check requires consecutive positions (no M-RoPE jump)

    // block-internal attention
    bool causal_attn = false;

    // every layer of the draft attends over a sliding window of n_swa positions: a prompt row older than the last n_swa
    // positions of the prompt never reaches a draft, so it is not ingested (LLAMA_DFLASH_INGEST_TAIL=0: every row).
    // Exact because DFlash sets LLAMA_SWA_TYPE_STANDARD unconditionally (src/models/dflash.cpp): the mask is
    // p1 - p0 >= n_swa, so a prompt's last n_swa positions are exactly the rows a first generation row can attend to.
    // (A LLAMA_SWA_TYPE_CHUNKED window reaches back to the chunk start -- up to 2*n_swa-1 -- and would need a wider tail.)
    int32_t                ingest_window = 0;
    std::vector<llama_pos> ingest_from;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    // when positive, use SWA Bounded Replay
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
    int32_t swa_bound = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        // LLAMA_DFLASH_INGEST_TAIL=0: ingest every prompt row.  DFlash's mask is a strict window, so only the
        // prompt's last n_swa rows can reach a draft (see the field's comment above).
        {
            const char *  e     = getenv("LLAMA_DFLASH_INGEST_TAIL");
            const int32_t n_swa = llama_model_n_swa(model_dft);
            if ((e == nullptr || atoi(e) != 0) && n_swa > 0 && llama_model_n_layer_swa(model_dft) == llama_model_n_layer(model_dft)) {
                ingest_window = n_swa;
            }
            ingest_from.assign(n_seq, 0);
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
        if (ingest_window > 0) {
            LOG_INF("%s: - every layer has a %d-position window: a prompt is ingested from its last %d positions\n", __func__,
                    ingest_window, ingest_window);
        }
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_swa_dft = llama_model_n_swa(model_dft);

        {
            const bool is_swa_bounded = n_swa_dft > 1 && llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", nullptr, 0) >= 0;
            if (is_swa_bounded) {
                GGML_ASSERT(llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft));
                swa_bound = n_swa_dft - 1 + (int32_t) llama_n_rs_seq(ctx_tgt);
            }
        }

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        // embd batches on an M-RoPE draft carry 4 position rows per token
        is_mrope = llama_model_rope_type(model_dft) == LLAMA_ROPE_TYPE_MROPE;
        // an M-RoPE draft is the one context the batch check lets jump forward (see spec_draft_align_cache())
        {
            const llama_rope_type rope_type = llama_model_rope_type(model_dft);
            strict_pos = rope_type != LLAMA_ROPE_TYPE_MROPE && rope_type != LLAMA_ROPE_TYPE_IMROPE;
        }

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the hidden state the draft was trained on: the layer input (default) or the attention input
        {
            char tap[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.target_feature_tap", tap, sizeof(tap)) >= 0 &&
                std::strcmp(tap, "layer_input") != 0) {
                if (std::strcmp(tap, "attn_input") != 0) {
                    throw std::runtime_error(std::string("DFlash: unknown target_feature_tap: ") + tap);
                }
                if (!llama_set_embeddings_layer_inp_attn(ctx_tgt, true)) {
                    throw std::runtime_error("DFlash: the draft reads the attention input, which this target does not expose");
                }
            }
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            // The delivery's F1 forced the host path here when the target had host-resident MoE experts (-ncmoe)
            // and more than one sequence: r163 measured the armed slab breaking the draft's device reads (draft
            // acceptance near 0, one sequence or GGML_CUDA_SLAB=0 fine).  Re-measured on the re-based slab at R13
            // (Flash-Next GSQ and 35B-A3B, -ncmoe 10 and 24, 2 slots, -sm layer): the device buffer and the host
            // copies give identical acceptance (same accepted/generated counts, same mean block length) and the
            // same wall time, so the guard is gone.  LLAMA_DFLASH_DEV=0 still forces the host path anywhere.
            // LiliCorr passes dev_features = false in its options (it reads h_nextn back) and DFlash2/plain DFlash
            // pass true, so the option alone carries the per-type rule.
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    void set_prompt_end(llama_seq_id seq_id, llama_pos n_prompt) override {
        if (ingest_window > 0 && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            ingest_from[seq_id] = std::max<llama_pos>(0, n_prompt - ingest_window);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        // prompt rows before the draft's window of the prompt's end are never attended to; a batch left with none (a
        // long prompt's leading ubatches) returns before the wait on the target, so the target's ubatches stay queued
        if (ingest_window > 0) {
            bool any = false;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                while (i_batch_beg[seq_id] >= 0 && i_batch_beg[seq_id] <= i_batch_end[seq_id] &&
                       batch_in.tokens[i_batch_beg[seq_id]].pos[0] < ingest_from[seq_id]) {
                    i_batch_beg[seq_id]++;
                }
                if (i_batch_beg[seq_id] > i_batch_end[seq_id]) {
                    i_batch_beg[seq_id] = -1;
                }
                // generation reached (a row at the prompt end or later): later position shifts never skip rows
                if (i_batch_end[seq_id] >= 0 && batch_in.tokens[i_batch_end[seq_id]].pos[0] >= ingest_from[seq_id] + ingest_window) {
                    ingest_from[seq_id] = 0;
                }
                any = any || i_batch_beg[seq_id] >= 0;
            }
            if (!any) {
                return true;
            }
        }

        // an M-RoPE image pins all its rows to one position (n_rows > 1 with first == last), so a
        // windowed draft cache cannot free cells for it - skip it, the draft can jump over the gap.
        // A single embedding row is not a pinned image (first == last trivially), and a vision model
        // whose image rows get consecutive positions (an ordinary non-M-RoPE model) is ingested normally.
        std::vector<bool> skip_pinned(n_seq, false);
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            skip_pinned[seq_id] = has_embeddings && n_rows > 1 && pos_pinned;
        }

        // The draft's cache must stay contiguous with the rows this call ingests: the batch check requires the first
        // injected position to be the cache's seq_pos_max + 1.  It does NOT stay contiguous on its own, because a
        // prompt is routinely only partially reused (see spec_draft_align_cache()).  Align every batch that will be
        // ingested, including an embedding batch: only the pinned M-RoPE image above may legitimately jump.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] >= 0 && !skip_pinned[seq_id]) {
                spec_draft_align_cache(this->params.ctx_dft, seq_id,
                        batch_in.tokens[i_batch_beg[seq_id]].pos[0], strict_pos);
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0 || skip_pinned[seq_id]) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            int32_t start_offset = 0;
            if (swa_bound > 0) {
                const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < swa_bound) {
                    --start_offset;
                }
                if (start_offset > 0) {
                    const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                    const llama_pos p_last  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                    if (p_last >= 0 && p_first != p_last + 1) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
            }
            for (int32_t offset = start_offset; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // LLAMA_DFLASH_P_CUM=<p> (default 0.3, 0 turns it off): stop the draft where the running product of the
            // drafted tokens' probabilities falls below p, so a long block (n_max 15) drafts deep only while the chain
            // stays likely, and the verify batch skips rows the target would most likely reject.
            // The probability is the draft sampler's, the same one p_min reads: cur_p->data[0].p after the draft
            // sampler's top-k (10), so it is renormalized over those 10 candidates, not over the vocabulary. The
            // product is therefore a top-k-conditioned estimate that overstates the chance the whole chain is
            // accepted (it is a heuristic cut, tuned by measurement, not a probability the target guarantees).
            static const float p_cum = common_dflash_p_cum("LLAMA_DFLASH_P_CUM", llama_get_model(params.ctx_tgt));
            float cum = 1.0f;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                cum *= cur_p->data[0].p;
                if (p_cum > 0.0f && cum < p_cum) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        // the markov context head returns its draft tokens in h_nextn, so its block logits are not sampled
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ !has_markov_context,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f && std::isfinite(dp.temp);
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, !has_markov_context);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            } else if (has_markov_context) {
                // greedy drafts: the tokens the graph drew (argmax), read from h_nextn
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    result.push_back((llama_token) draws[(size_t) (beg + i) * n_embd_dec]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;
    // Depth is chosen before sampling the next block, never from that block's draws.  All sequences drafted in
    // one call share one width: the DFlash2 graph reshapes the batch into equal blocks (`tokens_per_block =
    // n_tokens / n_blocks`), and a mixed-width verify batch would also make split_equal() split the longer
    // sequence's tail into a second ubatch (TODO #234).  A sequence's score is still its own; the shared width
    // is the short one only when every drafting sequence is at the short score.  Adapted only at n_max 7 (the
    // tested depth): n_max 15 with the same thresholds read -9 % on code and -3 % on prose against fixed 15, so
    // other depths keep the fixed width until a controller for them is measured.
    static constexpr int n_draft_short      = 3;
    static constexpr int n_draft_max_adapt  = 7;
    std::vector<int> depth_score;
    const bool dynamic_depth = common_dflash2_adaptive_enabled(llama_get_model(params.ctx_tgt));
    bool logged_depth[2] = {};

    void accept(llama_seq_id id, uint16_t n, bool other) override {
        if (!dynamic_depth || other || id < 0 || (size_t) id >= depth_score.size()) {
            return;
        }
        int & score = depth_score[id];
        score = std::clamp(score + (n >= n_draft_short ? 2 : n <= n_draft_short - 2 ? -1 : 0), 0, 6);
    }

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);
        depth_score.resize(n_seq);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
            depth_score[seq_id] = 0;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // Choose one draft width for the whole call before sampling any block, from the accumulated per-sequence
        // scores only (never the current block's draws).  The short width is used only when every drafting
        // sequence is adapt-eligible and none has promoted; otherwise the configured n_max is kept.
        const bool adapt_n_max = dynamic_depth && params.probabilistic && params.n_max == n_draft_max_adapt;
        bool shorten_all = adapt_n_max;
        bool any_drafting = false;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            any_drafting = true;
            const bool eligible = dp.result_q && dp.temp > 0.0f && std::isfinite(dp.temp) &&
                                  depth_score[seq_id] < n_draft_short;
            shorten_all = shorten_all && eligible;
        }
        const int32_t n_draft = shorten_all ? n_draft_short : params.n_max;
        if (any_drafting && adapt_n_max && !logged_depth[shorten_all]) {
            LOG_INF("DFlash2 adaptive: using draft depth %d\n", n_draft);
            logged_depth[shorten_all] = true;
        }

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            // LLAMA_DFLASH2_P_CUM=<p> (default 0.3, 0 turns it off; greedy drafting only): stop the draft where the
            // running product of the argmax probabilities along the chain falls below p, so the verify batch skips rows
            // that are unlikely to be accepted.  Each factor is the selector's softmax at the argmax over its
            // selector_top_k (16) candidates for that predecessor, 1 / sum_k exp(s_k - s_max): renormalized over those
            // candidates, not over the vocabulary, so the product overstates the chain's acceptance (a heuristic cut,
            // tuned by measurement).  With probabilistic drafting (sample) the cut does not apply: the draft is then
            // sampled and the verifier's rejection sampling reads q, and a notice says so once.
            static const float p_cum = common_dflash_p_cum("LLAMA_DFLASH2_P_CUM", llama_get_model(params.ctx_tgt));
            if (sample && p_cum > 0.0f) {
                static bool noted = false;
                if (!noted) {
                    LOG_INF("%s: LLAMA_DFLASH2_P_CUM (%.2f) applies to greedy drafting only; this request samples its "
                            "draft, so the draft is not cut\n", __func__, p_cum);
                    noted = true;
                }
            }
            float cum = 1.0f;

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (p_cum > 0.0f && !sample) {
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    cum /= sum;
                    if (cum < p_cum) {
                        break;
                    }
                }
                if (params.p_min > 0.0f || sample) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

// LLAMA_MTP_DEV_ROWS=1: keep the target's MTP hidden rows in a device buffer and let the drafter read them in place,
// i.e. upstream #31927's path.  THE DEFAULT since r473: it is neutral on the delivery's own arms (dense Qwen3.8-27B
// Q5_K_XL, one R9700, q8_0 KV: 47.9/48.0/47.9 t/s against 47.9/47.9/48.0 at a 61.5k-token prompt, 49.2 against 49.2
// on a 5.2k one with -n 512) although a Windows/HIP user measured it as a -1.3 to -1.6 % decode LOSS at every depth
// from 63k to 161k with identical text and identical draft acceptance (GitHub issue #318) -- and it is the only arm
// that was reproducible under host-expert offload before the host path got its ingest barrier (see
// `mtp_ingest_sync_enabled()`).  `LLAMA_MTP_DEV_ROWS=0` restores the host readback (the pre-#31927 behaviour) for an
// A/B on a platform where it is cheaper.  See ENVIRONMENT.md.
static bool mtp_dev_rows_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_MTP_DEV_ROWS");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return enabled;
}

// M4-D: device-resident 2-slot ping-pong h_nextn buffer across consecutive MTP draft steps.
// LLAMA_MTP_DRAFT_DEV_H=0 restores the host D2H+H2D h_row round-trip per draft step.
static bool mtp_draft_dev_h_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_MTP_DRAFT_DEV_H");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return enabled;
}

// MTP-CHAIN Phase 1: single-pass exact 0-ULP greedy device argmax + WDDM-flushed mapped-memory poll.
// Bypassed cleanly when p_min > 0.0f so stock GPU top_k(10) handles confidence gating with zero regression.
// LLAMA_MTP_DEV_GREEDY=0 restores the top_k(10) backend sampler path.
static bool mtp_dev_greedy_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_MTP_DEV_GREEDY");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return enabled;
}

// The target and the drafter share ONE process-wide expert cache (ggml/src/ggml-cuda/moe-expert-cache.cu: the
// arena, the host pool and the per-table remap buffer are global, and a table is keyed by (layer, role, device) --
// no context identity, because the in-model MTP head is the same model).  On the DEVICE h-rows path the two
// contexts are ordered against each other by that path's own events (`ev_h_nextn_written` / `ev_h_nextn_read`,
// see llama_context::get_h_nextn_rows / set_h_nextn_rows).  The HOST h-rows path has no such hand-over, so
// nothing stops the target's next ubatch from being issued while the drafter's catch-up ingest is still in
// flight, both churning the same cache: a slot the ingest refills can then be read by the target's own MoE, which
// returns the WRONG expert's bytes -- a wrong-result magnitude (measured: mean per-row cosine 0.17 on the target's
// h against the device-rows arm), varying from run to run, and only with the expert cache on (cache off 4/4
// stable, a drafter on a second GPU 2/2 stable, and a delay of the same length spent BEFORE the ingest instead
// leaves the defect in place).
//
// Draining the drafter once per catch-up ingest closes that window.  The ingest is ONE call per prompt ubatch, so
// this costs a few ms per ubatch of prompt processing and nothing per generated token.  `LLAMA_MTP_INGEST_SYNC=0`
// restores the unsynchronized behaviour (A/B and bisection only).  Host path only, so the shipped default (the
// device ingest, r473) never reaches this call.
static bool mtp_ingest_sync_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_MTP_INGEST_SYNC");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return enabled;
}

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared
    bool    strict_pos    = true;    // the draft's batch check requires consecutive positions (no M-RoPE jump)

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows          = false;
    bool    draft_dev_h       = false;
    bool    dev_greedy_ready  = false;
    int32_t draft_dev_h_n_seq = 0;
    int32_t n_batch_tgt       = 0;
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows
    // per-sequence "do not draft" latch, set when the drafter could not place a batch even into an empty
    // cache (issue #297).  Sticky for the request so one poison chunk cannot make every later chunk pay the
    // drop-and-retry; `begin()` clears it.  Drafting is optional, so skipping it never changes the text.
    std::vector<bool> dft_skip;

    // Adaptive draft depth (draft-mtp-adaptive), see common_speculative_adaptive
    bool adaptive = false;
    std::vector<int> n_cap;   // [n_seq] effective draft cap for the current draft() call
    std::vector<int> n_last;  // [n_seq] drafts attempted in the most recent draft() call; reset once fed back
    std::vector<common_speculative_adaptive> adaptive_ctrl; // [n_seq] per-seq adaptive depth controller

    // --spec-draft-mtp-vocab fallback: the subset carries the head rows of the ids its context built it from
    // (llama_mtp_draft_vocab_contains -- on a d2t-trimmed head that is the file's MAPPED id set, not `id < N`).
    // Most other scripts leave it, and there almost every draft misses while the verify does the work, which is
    // slower than the full head.  A request with 1/8 or more of its last 64 tokens outside the subset drafts with
    // the full head from then on: a flip rebuilds the draft graph once, so it is latched for the request.  Decide
    // at begin() from the request's own prompt, and re-check per draft so a request that drifts into another
    // script still switches.  The text cannot change (the target verifies every draft), only the acceptance.
    // LLAMA_MTP_VOCAB_FALLBACK=0: off (always the subset).
    static constexpr int VOC_WINDOW = 64;
    bool voc_has_subset = false; // a subset exists on the draft context and the fallback is on
    std::vector<bool> voc_full;  // [n_seq] drafting with the full head, latched for the request

    static bool voc_outside(const llama_context * ctx_dft, llama_token id) {
        return id >= 0 && !llama_mtp_draft_vocab_contains(ctx_dft, id);
    }

    void voc_update(llama_seq_id seq_id, const llama_tokens * tokens, llama_token id_last) {
        if (!voc_has_subset || (size_t) seq_id >= voc_full.size() || voc_full[seq_id]) {
            return;
        }
        int n_out = 0;
        int n_win = 0;
        if (tokens != nullptr) {
            const size_t n = tokens->size();
            const size_t n_keep = std::min<size_t>(n, id_last >= 0 ? VOC_WINDOW - 1 : VOC_WINDOW);
            for (size_t k = n - n_keep; k < n; ++k) {
                n_out += voc_outside(this->params.ctx_dft, (*tokens)[k]) ? 1 : 0;
                n_win++;
            }
        }
        if (id_last >= 0) {
            n_out += voc_outside(this->params.ctx_dft, id_last) ? 1 : 0;
            n_win++;
        }
        // the same 1/8-of-VOC_WINDOW ratio at any window length, so a short prompt decides on its own composition
        if (n_win > 0 && n_out * 8 >= n_win) {
            SPC_TRC("mtp draft vocab seq %d: subset -> full (%d of %d recent tokens outside the subset)\n",
                    (int) seq_id, n_out, n_win);
            voc_full[seq_id] = true;
        }
    }

    // issue #234: align the drafting sequences' caps so one verify ubatch covers them all, and the
    // MoE expert-cache verify band (`band`, 0 when no arena is active) that bounds how wide that ubatch
    // may get before the cache stops serving the routed experts from VRAM.  `band` is set by the
    // expert-cache integration once the arena's real state is known (`llama_model_moe_cache_band()`).
    bool    align = true;
    int32_t band  = 0;
    std::vector<int> n_hard;  // [n_seq] the hard cap of this call: --spec-draft-n-max and the caller's n_max

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq, bool adaptive = false, bool align = true)
        : common_speculative_impl(adaptive ? COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE : COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_nextn(llama_get_model(ctx_dft));

        {
            const char * e = getenv("LLAMA_MTP_VOCAB_FALLBACK");
            const bool fallback = e == nullptr || atoi(e) != 0;
            voc_has_subset = fallback && llama_set_mtp_draft_full(ctx_dft, false) != 0;
            voc_full.assign(n_seq, false);
            if (voc_has_subset) {
                SPC_TRC("- mtp draft vocab fallback: on (1/8 of the last %d tokens outside the subset -> full head, "
                        "latched for the request; LLAMA_MTP_VOCAB_FALLBACK=0: off)\n", VOC_WINDOW);
            }
        }
        GGML_ASSERT(n_embd == llama_model_n_embd_nextn(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        this->adaptive = adaptive;
        // n_cap/n_last are written by the shared draft loop in both modes
        n_cap.assign(n_seq, 0);
        n_hard.assign(n_seq, 0);
        n_last.assign(n_seq, 0);

        // issue #234: the verify-band bound of the aligned depth is read once here, after the target context
        // exists, because `llama_model_moe_cache_band()` answers from the arena's real state (0 = the slab
        // declined or there is no host-expert cache, in which case the aligned depth is unbounded)
        this->align = align;
        this->band  = llama_model_moe_cache_band(llama_get_model(ctx_tgt));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // ctx_other is set for two different reasons: gemma4 assistants share the target KV, while
        // shared-NextN MTP heads (nextn_shared_target_tensors, e.g. the qwen4exp shared sidecar,
        // eagle3, dflash) only borrow the target's token_embd/output and keep their own KV.  Only
        // the former may reuse the target position for every draft token and skip the catch-up
        // decode; without the arch guard a shared-NextN head takes that arm and every draft round
        // past the first dies on the M-RoPE X < Y check.  Upstream bug (04eb4c446, #23398).
        char arch[64] = {0};
        llama_model_meta_val_str(llama_get_model(ctx_dft), "general.architecture", arch, sizeof(arch));
        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt && std::strcmp(arch, "gemma4-assistant") == 0;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;
        // the target's own rope decides whether a forward position jump is legal for the draft batch (a shared
        // cache is the target's, so it is never realigned either - see spec_draft_align_cache())
        {
            const llama_rope_type rope_type = llama_model_rope_type(llama_get_model(ctx_dft));
            strict_pos = rope_type != LLAMA_ROPE_TYPE_MROPE && rope_type != LLAMA_ROPE_TYPE_IMROPE;
        }

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        // remember the user n_max: chain_heads caps it at the model MTP layer
        // count, and the adaptive range abort below must explain the cap
        const int32_t n_max_user = this->params.n_max;
        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        if (adaptive) {
            // a floor above the ceiling would pin the depth below the floor, so the
            // configuration is invalid
            if (this->params.n_min_adaptive < 1 || this->params.n_min_adaptive > this->params.n_max) {
                if (n_max_user > this->params.n_max) {
                    // n_max was capped by the MTP layer count, not by the user
                    throw std::runtime_error(string_format(
                            "invalid adaptive draft range: n_min_adaptive=%d, n_max=%d (n_max is capped by the model MTP layer count %d; set --spec-draft-n-min-adaptive to at most %d)",
                            this->params.n_min_adaptive, this->params.n_max, n_mtp_layers, n_mtp_layers));
                }
                throw std::runtime_error(string_format(
                        "invalid adaptive draft range: n_min_adaptive=%d, n_max=%d (n_min_adaptive must be in [1, n_max])",
                        this->params.n_min_adaptive, this->params.n_max));
            }

            adaptive_ctrl.assign(n_seq, common_speculative_adaptive());
            for (uint32_t s = 0; s < n_seq; ++s) {
                // start at --spec-draft-n-start when set, otherwise the default cold
                // start (cap - 3, bounded by the floor); the controller settles from
                // there once acceptance feedback arrives
                adaptive_ctrl[s].reset(this->params.n_max, this->params.n_min_adaptive, this->params.n_start);
            }
            if (this->params.n_min > 0) {
                SPC_WRN("%s", "--spec-draft-n-min is not used in adaptive mode; use --spec-draft-n-min-adaptive for the floor\n");
            }
            SPC_TRC("%s", "adaptive draft depth enabled (draft-mtp-adaptive)\n");
        }

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads && mtp_dev_rows_enabled()) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        SPC_TRC("- target h rows on the device: %s\n", dev_rows ? "yes" : "no");

        // M4-D: device-resident 2-slot ping-pong h_nextn chain inside ctx_dft draft steps
        {
            const bool env_on   = mtp_draft_dev_h_enabled();
            const bool same_dev = llama_mtp_draft_dev_h_same_device(ctx_dft, ctx_tgt);
            const int32_t n_seq_dft = (int32_t) llama_n_seq_max(ctx_dft);
            const bool seq_ok   = n_seq_dft >= (int32_t) n_seq;
            const bool buf_ok   = env_on && !chain_heads && !is_mem_shared && same_dev && seq_ok &&
                                  llama_mtp_draft_dev_h_init(ctx_dft, true);
            draft_dev_h = mtp_draft_dev_h_eligible(env_on, chain_heads, is_mem_shared, same_dev && seq_ok, buf_ok);
            if (draft_dev_h) {
                draft_dev_h_n_seq = n_seq_dft;
            }
        }
        SPC_TRC("- draft h ping-pong on device (M4-D): %s\n", draft_dev_h ? "yes" : "no");

        // MTP-CHAIN Ph1: single-pass exact 0-ULP greedy device argmax + WDDM-flushed mapped-memory poll
        if (mtp_dev_greedy_enabled() && !chain_heads && !is_mem_shared) {
            int32_t n_suppress = 0;
            (void) llama_vocab_get_suppress_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)), &n_suppress);
            if (!(this->params.p_min <= 0.0f)) {
                SPC_TRC("- draft greedy fast path disabled: p_min=%.3f not <= 0\n", this->params.p_min);
            } else if (n_suppress > 0) {
                SPC_TRC("- draft greedy fast path disabled: vocab has %d suppress_tokens (P2-3)\n", (int) n_suppress);
            } else {
                dev_greedy_ready = llama_mtp_dev_greedy_init(ctx_dft, true);
            }
        }
        SPC_TRC("- draft exact greedy argmax mapped poll (MTP-CHAIN Ph1): %s\n", dev_greedy_ready ? "yes" : "no");
        dft_skip.assign(n_seq, false);
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_greedy_ready) {
            llama_mtp_dev_greedy_set_mode(ctx_dft, false);
            llama_mtp_dev_greedy_init(ctx_dft, false);
        }
        if (draft_dev_h) {
            llama_mtp_draft_dev_h_set_mode(ctx_dft, false, 0);
            llama_mtp_draft_dev_h_init(ctx_dft, false);
        }
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());

        // a new request retries drafting even if the previous one disabled it (issue #297)
        if ((size_t) seq_id < dft_skip.size()) {
            dft_skip[seq_id] = false;
        }

        // new generation: the depth learned for the previous content is stale,
        // so the controller starts over from --spec-draft-n-start (or the default
        // cold start), even for an empty prompt
        if (adaptive) {
            adaptive_ctrl[seq_id].reset(this->params.n_max, this->params.n_min_adaptive, this->params.n_start);
        }

        // a new request starts on the subset, and its own prompt decides whether that head can draft it
        if ((size_t) seq_id < voc_full.size()) {
            voc_full[seq_id] = false;
            voc_update(seq_id, &prompt, LLAMA_TOKEN_NULL);
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    // LLAMA_MTP_INGEST_TAIL=<tokens>: feed the draft only the last <tokens> positions of each prompt.  The draft
    // attends over its own KV, so the skipped prefix only narrows what it can look back on when drafting; the target
    // verifies every drafted token, so output is unchanged.  Generation positions are always fed.  0/unset: every row.
    std::vector<llama_pos> ingest_from;
    std::vector<llama_pos> ingest_prompt_end;   // prompt phase of each seq: -1 once its first generation row is seen

    void set_prompt_end(llama_seq_id seq_id, llama_pos n_prompt) override {
        static const int32_t tail = [] {
            const char * e = getenv("LLAMA_MTP_INGEST_TAIL");
            return e != nullptr ? atoi(e) : 0;
        }();
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (ingest_from.size() < (size_t) n_seq) {
            ingest_from.assign(n_seq, 0);
            ingest_prompt_end.assign(n_seq, -1);
        }
        ingest_from[seq_id]       = tail > 0 ? std::max<llama_pos>(0, n_prompt - tail) : 0;
        ingest_prompt_end[seq_id] = n_prompt;
        // the target's nextn rows below ingest_from - 1 are never read: neither ingested, nor (as a batch's last row,
        // pending_h) the h(p - 1) of an ingested row p.  Kept equal to max(0, ingest_from - 1) at every reset below.
        llama_set_embeddings_nextn_from(this->params.ctx_tgt, seq_id, ingest_from[seq_id] - 1);
    }

    // a prompt batch whose every row is below ingest_from - 1 (prompt phase): nothing to ingest, and its last row
    // cannot be the h(p - 1) of an ingested row, so return before the getters synchronize the target.  Vision rows
    // never qualify (M-RoPE: the text after an image resumes at a jumped position; same rule as the target side).
    bool prompt_batch_unneeded(const common_batch & batch_in) const {
        if (ingest_prompt_end.empty()) {
            return false;
        }
        for (int k = 0; k < batch_in.size(); ++k) {
            const auto & t = batch_in.tokens[k];
            if (t.id == LLAMA_TOKEN_NULL || (size_t) t.seq_id >= ingest_prompt_end.size() ||
                ingest_prompt_end[t.seq_id] < 0 || t.pos[0] >= ingest_from[t.seq_id] - 1) {
                return false;
            }
        }
        return true;
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        // LLAMA_MTP_TAIL_READBACK=0 disables both halves of the prompt-tail readback skip: this early return (which is
        // what stops llama_get_embeddings_nextn()'s ctx->synchronize() from draining both backends after every prompt
        // ubatch) and the target's set_embeddings_nextn_from threshold.  That is the pre-r118 behaviour.
        static const bool tail_readback_skip = [] {
            const char * e = getenv("LLAMA_MTP_TAIL_READBACK");
            return e == nullptr || atoi(e) != 0;
        }();
        if (tail_readback_skip && prompt_batch_unneeded(batch_in)) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            // the first position of each sequence that this call actually ingests (a row below the tail is skipped)
            std::vector<llama_pos> ingest_first(n_seq, -1);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                if ((size_t) seq_id < ingest_prompt_end.size() && ingest_prompt_end[seq_id] >= 0) {
                    if (t.pos[0] >= ingest_prompt_end[seq_id]) {
                        // generation reached: the prompt phase is over, so later position shifts never skip rows
                        ingest_from[seq_id]       = 0;
                        ingest_prompt_end[seq_id] = -1;
                        llama_set_embeddings_nextn_from(ctx_tgt, seq_id, 0);
                    } else if (t.pos[0] < ingest_from[seq_id]) {
                        continue;   // LLAMA_MTP_INGEST_TAIL: a prompt row before the ingested tail
                    }
                }

                if (ingest_first[seq_id] < 0) {
                    ingest_first[seq_id] = t.pos[0];
                }

                // vision tokens carry an embedding instead of an id
                int32_t idx;
                if (t.id != LLAMA_TOKEN_NULL) {
                    idx = batch.add(t.id, t.pos[0], seq_id, false);
                } else if (t.source) {
                    idx = batch.add_embd(*t.source, t.source_row, t.embd.n_embd, t.pos.data(), seq_id, false);
                } else {
                    idx = batch.add_embd(t.embd, t.pos.data(), seq_id, false);
                }

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            // a partially reused prompt leaves the cache ending below the first row ingested here (see
            // spec_draft_align_cache()); a shared cache is the target's, so it is never touched
            if (!is_mem_shared) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    spec_draft_align_cache(ctx_dft, seq_id, ingest_first[seq_id], strict_pos);
                }
            }

            // The drafter's KV is LOSSY by design (a window, or a ring that evicted its oldest cells), so a
            // batch it cannot place must cost ACCEPTANCE, never the request: a draft-only failure used to
            // return false, and the server turned that into HTTP 500 "failed to process speculative batch" /
            // "failed to process mtmd chunk" (issue #297).  Run the heads, and on a failure drop the draft KV
            // of the batch's sequences -- a batch is always placeable in an empty draft cache -- then retry
            // once.  A retry that still fails only disables drafting for those sequences until the next
            // request (`begin()`); the target decodes the tokens itself and the output is unchanged.
            auto run_heads = [&]() -> int32_t {
                for (int head = 0; head < n_mtp_layers && batch.size() > 0; ++head) {
                    if (chain_heads) {
                        // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                            if (i_batch_beg[seq_id] < 0) {
                                continue;
                            }
                            llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                        }
                        llama_set_nextn_layer_offset(ctx_dft, head);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (rc != 0) {
                        SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                                head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                        return rc;
                    }
                }
                return 0;
            };

            int32_t rc = run_heads();

            if (rc != 0) {
                SPC_WRN("draft decode failed (rc=%d, pos=%d): dropping the draft KV and retrying once\n",
                        (int) rc, (int) batch_in.tokens[0].pos[0]);

                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_memory_seq_rm(mem_dft, seq_id, 0, -1);
                    }
                }

                rc = run_heads();

                if (rc != 0) {
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] >= 0) {
                            dft_skip[seq_id] = true;
                        }
                    }
                    SPC_ERR("the drafter cannot place this batch even in an empty cache (rc=%d): drafting is "
                            "disabled for the rest of this request\n", (int) rc);
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }

            if (rc != 0) {
                // never fail the request for a drafter-only failure (issue #297)
                return true;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            int32_t h_rows   = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            int32_t h_offset = i_batch_beg[seq_id];

            // a shared-KV target (gemma4 assistant) reuses the target position for every draft token, so a
            // batch whose last token is not an output needs no row at all
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            // A prompt batch (still inside the prompt reported by set_prompt_end): accept() only ever follows a verify
            // batch, whose own process() refills verify_h, so only the last row (the next pending_h) is needed (a
            // 2048-row prompt ubatch copied ~84 MB here).  Verify batches, of any length, keep every row.  The prompt
            // phase also ends here, so the shared-memory path (which skips the ingest loop above) ends it too.
            const llama_pos pos_end  = batch_in.tokens[i_batch_end[seq_id]].pos[0];
            const bool      have_end = (size_t) seq_id < ingest_prompt_end.size() && ingest_prompt_end[seq_id] >= 0;
            if (have_end && pos_end >= ingest_prompt_end[seq_id]) {
                ingest_from[seq_id]       = 0;   // generation reached
                ingest_prompt_end[seq_id] = -1;
                llama_set_embeddings_nextn_from(ctx_tgt, seq_id, 0);
            } else if (h_rows > 1 && have_end) {
                h_offset += h_rows - 1;
                h_rows    = 1;
            }

            // a shared-KV target whose batch mixes output and non-output rows only needs the last one
            if (is_mem_shared) {
                const bool all_rows_output = std::all_of(
                        batch_in.tokens.begin() + i_batch_beg[seq_id],
                        batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                        [](const common_batch::token & token) { return token.output; });
                if (!all_rows_output) {
                    h_offset = i_batch_end[seq_id];
                    h_rows   = 1;
                }
            }
            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                if (h_rows <= 16) {
                    // small verify batch (1..16 rows): read all rows in one transfer so accept() needs no second D2H sync
                    verify_row0[seq_id] = -1;
                    verify_h[seq_id].resize((size_t) h_rows * n_embd);
                    llama_get_embeddings_nextn_rows(ctx_tgt, h_offset, h_rows, verify_h[seq_id].data());
                    std::memcpy(pending_h[seq_id].data(),
                            verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
                } else {
                    // large batch: keep rows on device until the next target decode, only fetch the pending row
                    verify_row0[seq_id] = h_offset;
                    llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                }
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        // Drain the drafter before control returns to the target: see `mtp_ingest_sync_enabled()` for why the
        // host h-rows path needs it and the device path does not.
        if (!dev_rows && mtp_ingest_sync_enabled()) {
            llama_synchronize(ctx_dft);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            if ((size_t) seq_id < dft_skip.size() && dft_skip[seq_id]) {
                // the drafter could not place a batch for this sequence (issue #297): decode without drafts
                // for the rest of the request rather than retrying a poison chunk on every step
                dp.drafting = false;
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;

            // effective draft cap for this step: adaptive depth (or the user n_max),
            // then clamped by the per-call context bound from the server
            n_cap[seq_id] = adaptive ? adaptive_ctrl[seq_id].n_cur : params.n_max;
            n_hard[seq_id] = params.n_max;
            if (dp.n_max > 0 && dp.n_max < n_cap[seq_id]) {
                n_cap[seq_id] = dp.n_max;
            }
            if (dp.n_max > 0 && dp.n_max < n_hard[seq_id]) {
                n_hard[seq_id] = dp.n_max;
            }

            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            if (voc_has_subset) {
                voc_update(seq_id, dp.prompt, dp.id_last);
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            if (!draft_dev_h) {
                batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });
            }

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        // M4-D: upload step-0 pending_h into ping-pong read slot uniformly for all active seqs
        // (never mix set_embd_state and set_embd_state_row in the same batch).
        bool use_draft_dev_h_round = false;
        if (draft_dev_h && n_drafting > 0) {
            const int32_t init_read_slot = mtp_draft_read_slot(0); // slot 1; step 0 writes slot 0
            bool all_ok = true;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }
                const int32_t row = mtp_draft_row_idx(init_read_slot, draft_dev_h_n_seq, seq_id);
                if (row < 0 || !llama_mtp_draft_dev_h_set_rows(ctx_dft, row, 1, pending_h[seq_id].data())) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                use_draft_dev_h_round = true;
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (!drafting[seq_id]) {
                        continue;
                    }
                    const int32_t row = mtp_draft_row_idx(init_read_slot, draft_dev_h_n_seq, seq_id);
                    batch.set_embd_state_row(i_last[seq_id], row);
                }
            } else {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (!drafting[seq_id]) {
                        continue;
                    }
                    batch.set_embd_state(i_last[seq_id], { pending_h[seq_id].data(), 1, (size_t) n_embd });
                }
            }
        }

        struct draft_dev_h_guard {
            llama_context * ctx;
            bool active;
            ~draft_dev_h_guard() {
                if (active) {
                    llama_mtp_draft_dev_h_set_mode(ctx, false, 0);
                }
            }
        } dev_h_guard { ctx_dft, use_draft_dev_h_round };

        if (align && n_drafting > 1) {
            align_draft_caps(drafting, n_drafting);
        }

        // one head per call (a subset graph takes one output row anyway): full when any drafting sequence wants it.
        // Set on every call, so another drafter sharing ctx_dft cannot leave it in the wrong state.
        if (voc_has_subset) {
            bool want_full = false;
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                want_full = want_full || (drafting[s] && voc_full[s]);
            }
            llama_set_mtp_draft_full(this->params.ctx_dft, want_full);
        }

        struct dev_greedy_guard {
            llama_context * ctx;
            bool active = false;
            ~dev_greedy_guard() {
                if (active) {
                    llama_mtp_dev_greedy_set_mode(ctx, false);
                }
            }
        } greedy_guard { ctx_dft, false };

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            // MTP-CHAIN Ph1: check strict eligibility for single-row greedy draft step.
            llama_seq_id single_seq = -1;
            if (n_drafting == 1) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        single_seq = seq_id;
                        break;
                    }
                }
            }
            const bool use_dev_greedy_step = single_seq >= 0 && mtp_dev_greedy_eligible(
                    mtp_dev_greedy_enabled(),
                    chain_heads,
                    is_mem_shared,
                    n_drafting,
                    dparams[single_seq].result_q != nullptr,
                    dparams[single_seq].temp,
                    params.p_min,
                    /*has_sampler_constraints*/ false,
                    dev_greedy_ready);
            greedy_guard.active = use_dev_greedy_step && llama_mtp_dev_greedy_set_mode(ctx_dft, true);
            if (!greedy_guard.active && dev_greedy_ready) {
                llama_mtp_dev_greedy_set_mode(ctx_dft, false);
            }

            if (use_draft_dev_h_round) {
                if (!llama_mtp_draft_dev_h_set_mode(ctx_dft, true, mtp_draft_write_slot(i))) {
                    SPC_ERR("llama_mtp_draft_dev_h_set_mode[%d] failed\n", i);
                    break;
                }
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();
                const float * h_row = use_draft_dev_h_round ? nullptr : llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                llama_token id = LLAMA_TOKEN_NULL;
                float p_top1   = 0.0f;
                bool used_fast_greedy = false;

                if (greedy_guard.active && seq_id == single_seq) {
                    int32_t g_id = -1;
                    float   g_p1 = 0.0f;
                    const bool poll_ok = llama_mtp_dev_greedy_poll(ctx_dft, &g_id, &g_p1);
                    if (poll_ok && !mtp_dev_greedy_needs_fallback(g_id, g_p1, params.p_min)) {
                        id     = g_id;
                        p_top1 = g_p1;
                        used_fast_greedy = true;
                        SPC_DBG(" - seq_id %d, draft fast-greedy pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, i, id, p_top1, common_token_to_piece(ctx_dft, id).c_str());
                    } else if (llama_mtp_dev_greedy_fallback_topk(ctx_dft, i_last[seq_id], 1, &id, &p_top1)) {
                        used_fast_greedy = true;
                        SPC_DBG(" - seq_id %d, draft fast-greedy fallback pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, i, id, p_top1, common_token_to_piece(ctx_dft, id).c_str());
                    } else {
                        SPC_WRN("draft fast-greedy poll/fallback failed for seq_id=%d; stopping draft round\n", (int) seq_id);
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                }

                if (!used_fast_greedy) {
                    const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    // add drafted token for each sequence
                    id     = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;
                    p_top1 = cur_p->data[0].p;
                }

                // only collect very high-confidence draft tokens
                if (p_top1 < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q && !used_fast_greedy) {
                    const auto * cur_p = common_sampler_get_candidates(smpl, true);
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (n_cap[seq_id] <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else if (use_draft_dev_h_round) {
                    const int32_t next_read_slot = mtp_draft_write_slot(i); // step i wrote this slot; step i+1 reads it
                    const int32_t row = mtp_draft_row_idx(next_read_slot, draft_dev_h_n_seq, seq_id);
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state_row(idx, row);
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            n_last[seq_id] = (int) dp.result->size();

            // the adaptive controller decides its own depth, so the generic n_min
            // draft cutoff does not apply to it
            if (!adaptive && dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    // issue #234: give every drafting sequence the same draft cap for this call, so all of them present the
    // same number of rows to the verify batch (see spec_align_enabled() for the why and the numbers).
    //
    // The aligned width is
    //   max over the drafting sequences of their cap        (raise a shallow sequence to the deepest one; the
    //                                                        adaptive depth is worth more than a fixed one)
    //   bounded by the smallest HARD cap in the call        (--spec-draft-n-max, the MTP layer cap and the
    //                                                        caller's per-slot n_max, which the server lowers as a
    //                                                        response runs out of tokens)
    //   bounded by the verify width                         (the width applies to the WHOLE verify batch, so
    //                                                        n_drafting sequences may use width / n_drafting - 1
    //                                                        rows each: the expert cache's band when an arena
    //                                                        is active, otherwise the decode kernels'
    //                                                        small-batch width -- spec_align_width_band())
    // so no sequence is ever asked for more than it would draft when it runs alone.  Lowering a sequence to
    // the smallest hard cap (the second bound) is deliberate and is the only case where the width shrinks: it
    // is transient (a response nearing its end) and it keeps the pair in one ubatch.  This is the ONE place a
    // verify width is equalized: it never touches another implementation's draft, which is why the generic
    // "cut the drafts to the shortest" is not here (spec_align_enabled() records what it measured).
    void align_draft_caps(const std::vector<bool> & drafting, int n_drafting) {
        int n_align   = 0;
        int n_hard_lo = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (!drafting[seq_id]) {
                continue;
            }

            n_align   = std::max(n_align, n_cap[seq_id]);
            n_hard_lo = n_hard_lo == 0 ? n_hard[seq_id] : std::min(n_hard_lo, n_hard[seq_id]);
        }

        if (n_hard_lo > 0) {
            n_align = std::min(n_align, n_hard_lo);
        }

        // the arena band where there is one, the kernels' small-batch width where there is not
        const int width_band = band > 1 ? band : spec_align_width_band();

        if (width_band > 1) {
            n_align = std::min(n_align, std::max(0, width_band / n_drafting - 1));
        }

        if (n_align <= 0) {
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (drafting[seq_id] && n_cap[seq_id] != n_align) {
                SPC_DBG("aligned draft depth seq %d: %d -> %d (width band %d, drafting %d, hard %d)\n",
                        (int) seq_id, n_cap[seq_id], n_align, width_band, n_drafting, n_hard_lo);
                n_cap[seq_id] = n_align;
            }
        }
    }

    // feed one acceptance result to the adaptive controller; n_last[seq_id] is the
    // draft length of this round and is reset so a replayed round is not counted.
    // The bucketed controller compares the accepted count to the depth it holds,
    // so a draft that came up short is a miss rather than a truncated accept.
    void adaptive_feedback(llama_seq_id seq_id, uint16_t n_accepted) {
        if (!adaptive || n_last[seq_id] <= 0) {
            return;
        }

        const int depth_before = adaptive_ctrl[seq_id].n_cur;
        adaptive_ctrl[seq_id].update(n_accepted, params.n_max, params.n_min_adaptive);
        if (adaptive_ctrl[seq_id].n_cur != depth_before) {
            // the depth transitions are the user-visible part of the adaptive
            // behaviour -- they explain the decode throughput a run reports --
            // so they are reported at TRC rather than DBG
            SPC_TRC("adaptive draft depth seq %d: %d -> %d (n_draft=%d, n_accepted=%d, n_bucket=%d)\n",
                    (int) seq_id, depth_before, adaptive_ctrl[seq_id].n_cur, n_last[seq_id], n_accepted,
                    adaptive_ctrl[seq_id].n_bucket);
        }

        n_last[seq_id] = 0;
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        // update the adaptive controller only when this implementation produced the
        // accepted draft; on is_other the stats belong to a different speculator.
        // a replay round (cached draft restored from a checkpoint) has n_last == 0
        // and is skipped here
        if (!is_other) {
            adaptive_feedback(seq_id, n_accepted);
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (dev_rows && verify_row0[seq_id] >= 0) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
    }

    // partial acceptance on a context that cannot roll back: the rejected draft
    // suffix is checkpoint-restored and replayed next round, so the acceptance
    // feedback is delivered here instead of in accept()
    void accept_partial(llama_seq_id seq_id, uint16_t n_accepted) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        adaptive_feedback(seq_id, n_accepted);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

// ngram-v2 (port of rdna-lab D169 ngram v2, rdna-lab commit f7013ff7, common/speculative.cpp lines 1993-2336,
// MIT): exact suffix matcher over the tokens of one sequence (its prompt and everything accepted so far).
// The last n_match tokens, the sampled one included, are looked up in a hash index of every earlier n_match-gram of
// the sequence. Each candidate is compared token by token, so a hash collision never gives a draft. The longest
// match among the most recent candidates wins and its continuation is drafted, up to n_max tokens (63 by default:
// with the sampled token a 64-row verify, the width of one matmul tile; a 65th row costs a whole extra tile). A
// continuation that runs into the end of the history goes on from the draft itself (repeated lines, table rows).
// Nothing is shared between sequences and nothing is reset on low acceptance: a match is either exact or absent.
struct common_speculative_impl_ngram_v2 : public common_speculative_impl {
    common_params_speculative_ngram_v2 params;

    static constexpr int32_t MAX_CAND  = 64;  // most recent candidates compared per lookup
    static constexpr int32_t MAX_MATCH = 256; // a match is measured up to this length

    // D169 v2.3: re-anchoring. A copy of the input with local edits (fix the typos, rename, add comments) breaks
    // at every edit, and the n_match-gram search finds the input again only n_match tokens after it: a Russian
    // word is 3-5 tokens, so those were 3-5 words drafted by MTP or decoded one by one. After a draft rejected at
    // a token copied from the input, the next RE_GIVE tokens look for their last RE_K tokens within RE_WIN input
    // tokens after the rejected one and draft RE_LEN tokens from there (32 rows: with the 3-row MTP verify and the
    // 64-row draft three graphs, the parked TG graphs of the target). Only the input: a list the model writes
    // itself (weeks of a plan) repeats with other numbers, and re-anchoring there drafted the wrong ones.
    // Simulated on S1 Qwen4 (sim24.py): ru_edit 191 -> 273 t/s next to MTP, 142 -> 251 alone, prose unchanged.
    // LLAMA_NGRAM_V2_REANCHOR=0 disables it
    static constexpr int32_t RE_K    = 2;
    static constexpr int32_t RE_WIN  = 16;
    static constexpr int32_t RE_LEN  = 31;
    static constexpr int32_t RE_GIVE = 48;

    struct seq_info {
        llama_tokens h;                              // committed tokens of the sequence
        std::unordered_map<uint64_t, uint32_t> head; // hash of an n_match-gram -> its latest end position (exclusive)
        std::vector<uint32_t> prev;                  // prev[e]: previous end position with the same hash, 0 = none
        int64_t n_prompt  = 0;  // tokens of the input (begin), the only source re-anchoring copies from
        int64_t last_src  = -1; // source position of the last own draft, -1 = none pending
        int64_t last_base = 0;  // committed tokens when it was drafted
        int32_t last_n    = 0;  // its length
        int64_t ptr       = -1; // input position of the first rejected draft token, -1 = not re-anchoring
        int64_t rej_at    = 0;  // sequence position of the token the target emitted in its place
    };

    std::vector<seq_info> sinfos;
    bool reanchor = true;
    // D169: LLAMA_NGRAM_V2_TRACE=1 prints how often re-anchoring was armed and how often it drafted
    bool     re_trace   = false;
    uint64_t n_re_arm   = 0;  // accept() marked a draft rejected at a token copied from the input
    uint64_t n_re_try   = 0;  // draft_reanchor ran (the ordinary match found nothing)
    uint64_t n_re_hit   = 0;  // it found the input again and drafted from there
    uint64_t n_re_blind = 0;  // the ordinary match found nothing and re-anchoring was not armed

    common_speculative_impl_ngram_v2(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_V2, n_seq, params.ngram_v2.n_max)
        , params(params.ngram_v2) {
        this->params.n_match = std::max(1, this->params.n_match);
        SPC_TRC("adding speculative implementation 'ngram-v2' (n_match=%d, n_max=%d)\n",
                this->params.n_match, this->params.n_max);
        sinfos.resize(n_seq);
        for (auto & s : sinfos) {
            reset(s);
        }
        const char * env = std::getenv("LLAMA_NGRAM_V2_REANCHOR");
        reanchor = env == nullptr || std::atoi(env) != 0;
        const char * tr = std::getenv("LLAMA_NGRAM_V2_TRACE");
        re_trace = tr != nullptr && std::atoi(tr) != 0;
    }

    ~common_speculative_impl_ngram_v2() override {
        if (re_trace) {
            fprintf(stderr, "ngram-v2 re-anchoring: armed %llu, tried %llu, drafted %llu, not armed %llu\n",
                    (unsigned long long) n_re_arm, (unsigned long long) n_re_try,
                    (unsigned long long) n_re_hit, (unsigned long long) n_re_blind);
        }
    }

    static uint64_t hash(const llama_token * p, int32_t n) {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        for (int32_t i = 0; i < n; ++i) {
            h = (h ^ (uint32_t) p[i]) * 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 29;
        }
        return h;
    }

    static void reset(seq_info & s) {
        s.h.clear();
        s.head.clear();
        s.prev.assign(1, 0);
        s.n_prompt = 0;
        s.last_src = -1;
        s.ptr      = -1;
    }

    void push(seq_info & s, llama_token tok) const {
        const int32_t m = params.n_match;
        s.h.push_back(tok);
        s.prev.push_back(0);
        const size_t e = s.h.size();
        if ((int32_t) e < m) {
            return;
        }
        // media chunks appear as LLAMA_TOKEN_NULL in the text tokens: never index or draft them
        for (size_t i = e - m; i < e; ++i) {
            if (s.h[i] < 0) {
                return;
            }
        }
        const uint64_t key = hash(s.h.data() + e - m, m);
        auto it = s.head.find(key);
        if (it != s.head.end()) {
            s.prev[e] = it->second;
            it->second = (uint32_t) e;
        } else {
            s.head.emplace(key, (uint32_t) e);
        }
    }

    // bring the index in line with the committed tokens; within a request they only grow, a context shift or a
    // different prompt rebuilds it (full_check compares everything, otherwise the last 64 shared tokens)
    void sync(seq_info & s, const llama_tokens & p, bool full_check) const {
        bool ok = p.size() >= s.h.size();
        if (ok) {
            const size_t n_chk = full_check ? s.h.size() : std::min<size_t>(s.h.size(), 64);
            for (size_t i = s.h.size() - n_chk; i < s.h.size(); ++i) {
                if (s.h[i] != p[i]) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) {
            reset(s);
        }
        if (s.h.empty()) {
            s.h.reserve(p.size() + 1024);
            s.prev.reserve(p.size() + 1025);
            s.head.reserve(p.size());
        }
        for (size_t i = s.h.size(); i < p.size(); ++i) {
            push(s, p[i]);
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & s = sinfos[seq_id];
        sync(s, prompt, true);
        s.n_prompt = (int64_t) prompt.size();
        s.last_src = -1;
        s.ptr      = -1;
    }

    void draft_one(llama_seq_id seq_id, common_speculative_draft_params & dp) {
        auto & s = sinfos[seq_id];
        auto & result = *dp.result;

        sync(s, *dp.prompt, false);
        s.last_src = -1;

        if (params.n_max <= 0 || dp.id_last < 0) {
            return;
        }
        const int32_t n_max = dp.n_max > 0 ? std::min(params.n_max, dp.n_max) : params.n_max;
        const int64_t n     = (int64_t) s.h.size();

        int64_t src = draft_match(s, dp, n_max);
        if (result.empty() && reanchor) {
            if (s.ptr >= 0) {
                ++n_re_try;
            } else {
                ++n_re_blind;
            }
            src = draft_reanchor(s, dp, n_max);
            if (src >= 0) {
                ++n_re_hit;
            }
        }
        if (!result.empty() && src >= 0) {
            s.last_src  = src;
            s.last_n    = (int32_t) result.size();
            s.last_base = n;
        }
    }

    // continuation of the longest match of the last n_match tokens; returns its source position, -1 = none
    int64_t draft_match(seq_info & s, common_speculative_draft_params & dp, int32_t n_max) {
        auto & result = *dp.result;

        const int32_t m = params.n_match;
        const int64_t n = (int64_t) s.h.size();
        if (n + 1 < m) {
            return -1;
        }

        // the sequence as the target will see it: committed tokens, the sampled token, then the draft so far
        auto tok = [&](int64_t i) -> llama_token {
            return i < n ? s.h[i] : (i == n ? dp.id_last : result[i - n - 1]);
        };

        llama_tokens q(m);
        for (int32_t j = 0; j < m; ++j) {
            q[j] = tok(n + 1 - m + j);
            if (q[j] < 0) {
                return -1;
            }
        }

        auto it = s.head.find(hash(q.data(), m));
        if (it == s.head.end()) {
            return -1;
        }

        int64_t best_e = -1;
        int32_t best_l = 0;
        int32_t n_cand = 0;
        ties.clear(); // the other candidates as long as the best one
        for (uint32_t e = it->second; e != 0 && n_cand < MAX_CAND; e = s.prev[e], ++n_cand) {
            if ((int64_t) e > n) {
                continue;
            }
            bool same = true;
            for (int32_t j = 0; j < m && same; ++j) {
                same = s.h[e - m + j] == q[j];
            }
            if (!same) {
                continue; // hash collision
            }
            int32_t l = m;
            while (l < MAX_MATCH && (int64_t) e - l - 1 >= 0 && s.h[e - l - 1] == tok(n - l)) {
                ++l;
            }
            if (l > best_l) {
                best_l = l;
                best_e = e;
                ties.clear();
            } else if (l == best_l) {
                ties.push_back(e);
            }
        }
        if (best_e < 0) {
            return -1;
        }

        result.clear();
        for (int32_t i = 0; i < n_max; ++i) {
            const llama_token t = tok(best_e + i);
            if (t < 0) {
                break;
            }
            result.push_back(t);
        }

        // D169 v2.4: equally long matches that continue differently (a numbered list, table rows, code with indices)
        // make the history ambiguous from their first difference on. The draft stops there: past it, next to MTP,
        // a 64-row verify bought the few tokens before it (Qwen4, ten numbered lines: 152 t/s, MTP alone 196).
        // A candidate's continuation that runs into the draft reads the draft itself, as the target would
        size_t n_keep = result.size();
        for (const int64_t e : ties) {
            size_t i = 0;
            while (i < n_keep && tok(e + (int64_t) i) == result[i]) {
                ++i;
            }
            n_keep = i;
        }
        result.resize(n_keep);
        return best_e;
    }

    // v2.3: the last RE_K tokens found again within RE_WIN input tokens after the rejected one; returns the source
    // position of the draft, -1 = none
    int64_t draft_reanchor(seq_info & s, common_speculative_draft_params & dp, int32_t n_max) {
        auto & result = *dp.result;

        const int64_t n = (int64_t) s.h.size();
        if (s.ptr < 0 || n + 1 - s.rej_at > RE_GIVE || n + 1 < RE_K) {
            return -1;
        }
        llama_token tail[RE_K];
        for (int32_t j = 0; j < RE_K; ++j) {
            const int64_t i = n + 1 - RE_K + j;
            tail[j] = i < n ? s.h[i] : dp.id_last;
            if (tail[j] < 0) {
                return -1;
            }
        }
        const int64_t hi = std::min<int64_t>(s.ptr + RE_WIN, std::min<int64_t>(s.n_prompt, n));
        for (int64_t q = s.ptr + RE_K; q <= hi; ++q) {
            bool same = true;
            for (int32_t j = 0; j < RE_K && same; ++j) {
                same = s.h[q - RE_K + j] == tail[j];
            }
            if (!same) {
                continue;
            }
            result.clear();
            const int64_t end = std::min<int64_t>(q + std::min(RE_LEN, n_max), n);
            for (int64_t i = q; i < end && s.h[i] >= 0; ++i) {
                result.push_back(s.h[i]);
            }
            return result.empty() ? -1 : q;
        }
        return -1;
    }

    std::vector<int64_t> ties;

    bool process(const common_batch & /*batch*/) override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    // v2.3: a draft rejected at a token copied from the input starts re-anchoring at that token
    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other || seq_id < 0 || (size_t) seq_id >= sinfos.size()) {
            return;
        }
        auto & s = sinfos[seq_id];
        if (s.last_src < 0) {
            return;
        }
        if ((int32_t) n_accepted < s.last_n && s.last_src + n_accepted < s.n_prompt) {
            s.ptr    = s.last_src + n_accepted;
            s.rej_at = s.last_base + 1 + n_accepted;
            ++n_re_arm;
        } else {
            s.ptr = -1;
        }
        s.last_src = -1;
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

static bool spec_type_is_ngram(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
        case COMMON_SPECULATIVE_TYPE_NGRAM_V2:
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
            return true;
        default:
            return false;
    }
}

static bool spec_type_is_mtp(common_speculative_type type) {
    return type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
}

// Default-on when both an n-gram speculator and draft-mtp* are enabled together.
// Set LLAMA_SPEC_HYBRID_ARBITER=0 to disable and restore legacy unconditional priority order.
static bool spec_hybrid_arbiter_enabled() {
    const char * env = std::getenv("LLAMA_SPEC_HYBRID_ARBITER");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return std::atoi(env) != 0;
}

// Cost-aware EMA arbiter for hybrid n-gram + draft-mtp* chains.
// Compares expected accepted tokens from a candidate n-gram draft (bucketed by draft length,
// with a small cost-advantage bonus for skipping the MTP draft pass) against draft-mtp's
// per-position acceptance EMA. Only activates when both drafter families are present.
struct common_speculative_hybrid_arbiter {
    // Covers the default n-gram draft widths (ngram-v2 63, ngram-mod 64) and every MTP depth.
    static constexpr int    MAX_POS           = 64;
    static constexpr int    NUM_BUCKETS       = 4;
    static constexpr int    PROBE_INTERVAL    = 16;
    static constexpr double EMA_ALPHA         = 0.15;
    static constexpr double MTP_PRIOR         = 0.82;
    static constexpr double NGRAM_COST_BONUS  = 1.05;
    static constexpr double EMA_MIN           = 0.05;
    static constexpr double EMA_MAX           = 0.99;

    enum source_kind {
        SRC_NONE  = 0,
        SRC_NGRAM = 1,
        SRC_MTP   = 2,
    };

    struct seq_state {
        std::array<double, MAX_POS>     mtp_pos_ema;
        std::array<double, NUM_BUCKETS> ngram_bucket_ema;

        int         mtp_eff_k      = 4;
        int         skipped_streak = 0;
        source_kind last_source    = SRC_NONE;
        int         last_draft_len = 0;
        int         last_bucket    = 0;

        void reset(int mtp_k_init) {
            mtp_pos_ema.fill(MTP_PRIOR);
            ngram_bucket_ema = { 0.45, 0.62, 0.78, 0.88 };
            mtp_eff_k        = std::clamp(mtp_k_init, 1, MAX_POS);
            skipped_streak   = 0;
            last_source      = SRC_NONE;
            last_draft_len   = 0;
            last_bucket      = 0;
        }
    };

    struct decision {
        bool use_ngram = true;
        bool is_probe  = false;
        int  bucket    = 0;
    };

    bool active      = false;
    int  mtp_k_init  = 4;

    std::vector<seq_state> seqs;

    // cumulative counters across all sequences
    size_t n_ngram_wins            = 0;
    size_t n_mtp_wins              = 0;
    size_t n_ngram_preempt_skipped = 0;
    size_t n_ngram_probes          = 0;
    size_t n_ngram_fallbacks       = 0;

    static int bucket_for_len(int draft_len) {
        if (draft_len <= 2) {
            return 0;
        }
        if (draft_len <= 4) {
            return 1;
        }
        if (draft_len <= 7) {
            return 2;
        }
        return 3;
    }

    static double expected_tokens_uniform(double p, int k) {
        const int n = std::clamp(k, 0, MAX_POS);
        double total = 1.0;
        double run   = 1.0;
        for (int i = 0; i < n; ++i) {
            run *= p;
            total += run;
        }
        return total;
    }

    static double expected_tokens_mtp(const std::array<double, MAX_POS> & p, int k) {
        const int n = std::clamp(k, 0, MAX_POS);
        double total = 1.0;
        double run   = 1.0;
        for (int i = 0; i < n; ++i) {
            run *= p[i];
            total += run;
        }
        return total;
    }

    void init(uint32_t n_seq, int mtp_n_max) {
        active     = true;
        mtp_k_init = std::clamp(mtp_n_max > 0 ? mtp_n_max : 4, 1, MAX_POS);
        seqs.resize(n_seq);
        for (auto & s : seqs) {
            s.reset(mtp_k_init);
        }
    }

    void reset_seq(llama_seq_id seq_id) {
        if (!active || seq_id < 0 || (size_t) seq_id >= seqs.size()) {
            return;
        }
        seqs[seq_id].reset(mtp_k_init);
    }

    decision evaluate_ngram(llama_seq_id seq_id, int ngram_len, int dp_n_max) const {
        decision d;
        d.bucket = bucket_for_len(ngram_len);
        if (!active || seq_id < 0 || (size_t) seq_id >= seqs.size()) {
            d.use_ngram = true;
            return d;
        }

        const auto & s = seqs[seq_id];
        const int k_ng = std::clamp(ngram_len, 1, MAX_POS);
        int k_mtp = s.mtp_eff_k;
        if (dp_n_max > 0) {
            k_mtp = std::min(k_mtp, dp_n_max);
        }
        k_mtp = std::clamp(k_mtp, 1, MAX_POS);

        const double e_ng  = expected_tokens_uniform(s.ngram_bucket_ema[d.bucket], k_ng);
        const double e_mtp = expected_tokens_mtp(s.mtp_pos_ema, k_mtp);

        if (e_ng * NGRAM_COST_BONUS >= e_mtp) {
            d.use_ngram = true;
            return d;
        }

        // Periodic exploration probe so a phase transition (e.g. reasoning -> code/quoting)
        // can recover quickly without letting noisy n-gram hits preempt MTP every step.
        if (s.skipped_streak + 1 >= PROBE_INTERVAL) {
            d.use_ngram = true;
            d.is_probe  = true;
            return d;
        }

        d.use_ngram = false;
        return d;
    }

    void record_ngram_win(llama_seq_id seq_id, int draft_len, int bucket, bool is_probe) {
        if (!active || seq_id < 0 || (size_t) seq_id >= seqs.size()) {
            return;
        }
        auto & s = seqs[seq_id];
        s.last_source    = SRC_NGRAM;
        s.last_draft_len = draft_len;
        s.last_bucket    = bucket;
        s.skipped_streak = 0;
        n_ngram_wins++;
        if (is_probe) {
            n_ngram_probes++;
        }
    }

    void record_ngram_skip(llama_seq_id seq_id) {
        if (!active || seq_id < 0 || (size_t) seq_id >= seqs.size()) {
            return;
        }
        seqs[seq_id].skipped_streak++;
        n_ngram_preempt_skipped++;
    }

    void record_ngram_fallback(llama_seq_id seq_id, int draft_len, int bucket) {
        if (!active || seq_id < 0 || (size_t) seq_id >= seqs.size()) {
            return;
        }
        auto & s = seqs[seq_id];
        s.last_source    = SRC_NGRAM;
        s.last_draft_len = draft_len;
        s.last_bucket    = bucket;
        s.skipped_streak = 0;
        n_ngram_fallbacks++;
    }

    void record_mtp_win(llama_seq_id seq_id, int draft_len, int dp_n_max) {
        if (!active || seq_id < 0 || (size_t) seq_id >= seqs.size()) {
            return;
        }
        auto & s = seqs[seq_id];
        s.last_source    = SRC_MTP;
        s.last_draft_len = draft_len;
        // When draft-mtp* hits an external dp.n_max cap (e.g. near context/n_predict limit),
        // avoid lowering mtp_eff_k so a transient cap does not bias subsequent steps toward n-gram.
        if (draft_len > 0) {
            const int k = std::clamp(draft_len, 1, MAX_POS);
            const bool cap_limited = (dp_n_max > 0 && draft_len >= dp_n_max);
            if (!cap_limited || k > s.mtp_eff_k) {
                s.mtp_eff_k = k;
            }
        }
        n_mtp_wins++;
    }

    void clear_last(llama_seq_id seq_id) {
        if (!active || seq_id < 0 || (size_t) seq_id >= seqs.size()) {
            return;
        }
        seqs[seq_id].last_source    = SRC_NONE;
        seqs[seq_id].last_draft_len = 0;
    }

    void observe(llama_seq_id seq_id, uint16_t n_accepted) {
        if (!active || seq_id < 0 || (size_t) seq_id >= seqs.size()) {
            return;
        }
        auto & s = seqs[seq_id];
        if (s.last_source == SRC_NONE || s.last_draft_len <= 0) {
            return;
        }

        const int k   = std::clamp(s.last_draft_len, 1, MAX_POS);
        const int acc = std::clamp<int>(n_accepted, 0, k);
        const int seen = std::min(k, acc + 1);

        if (s.last_source == SRC_MTP) {
            for (int i = 0; i < seen; ++i) {
                const double hit = i < acc ? 1.0 : 0.0;
                s.mtp_pos_ema[i] = std::clamp(
                    s.mtp_pos_ema[i] + EMA_ALPHA * (hit - s.mtp_pos_ema[i]),
                    EMA_MIN, EMA_MAX);
            }
        } else if (s.last_source == SRC_NGRAM) {
            double & q = s.ngram_bucket_ema[s.last_bucket];
            for (int i = 0; i < seen; ++i) {
                const double hit = i < acc ? 1.0 : 0.0;
                q = std::clamp(q + EMA_ALPHA * (hit - q), EMA_MIN, EMA_MAX);
            }
        }

        s.last_source    = SRC_NONE;
        s.last_draft_len = 0;
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;

    common_speculative_hybrid_arbiter arbiter;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:               return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:       return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:       return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:          return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE: return "draft-mtp-adaptive";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY:         return "draft-dfly";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:       return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:       return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:      return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:     return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:       return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:        return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:      return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:          return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_V2:           return "ngram-v2";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:        return "ngram-cache";
        default:                                         return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch == "hy_v4_next_dfly") {
        return { COMMON_SPECULATIVE_TYPE_DRAFT_DFLY };
    }

    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_V2:
                n_max = std::max(n_max, std::max(0, spec->ngram_v2.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

uint32_t common_speculative_draft_n_ubatch(uint32_t n_ubatch_tgt) {
    const char * e = getenv("MTP_DRAFT_N_UBATCH");
    const int64_t draft_ub = e != nullptr ? atoll(e) : 512;   // 0 = no cap (use the target's -ub)
    if (draft_ub > 0) {
        return (uint32_t) std::max<int64_t>(1, std::min<int64_t>(draft_ub, (int64_t) n_ubatch_tgt));
    }
    return n_ubatch_tgt;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    // issue #238: the draft context only ever sees the target's text positions, never an image/audio chunk,
    // so it must not inherit --mmproj and reserve the packed KQ mask for 2-D positions it cannot receive
    result.mmproj.path.clear();

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;
        // the mapped K/V file is for the target model (and its MTP head)
        result.kv_offload_dir.clear();

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    // r125 (issue #216): the draft context follows the main KV cache type unless the draft's own type
    // was set explicitly (-ctkd / -ctvd / their env vars).  Upstream defaults the draft to f16 whatever
    // -ctk / -ctv says, which is invisible and costs VRAM: on a dense 27B MTP run (-c 131072) the draft
    // context's single attention layer held 512 MiB of f16 KV against 144 MiB at q4_0, i.e. 368 MiB that
    // a 16 GiB card cannot spare.  It costs ~2 % decode (the draft's own attention over a quantized
    // cache) and NOTHING in the output: the draft only proposes, the target verifies, and the greedy
    // text is byte-identical across the two draft KV types.  So the cheap type follows the main one by
    // default and an explicit -ctkd / -ctvd still pins whatever the user asked for.
    result.cache_type_k  = params_spec.cache_type_k_set ? params_spec.cache_type_k : params.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v_set ? params_spec.cache_type_v : params.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size      = 0;
    result.moe_cache_host_size = 0;
    result.moe_cache_fit       = false;

    // the ATTENDANCE POOL is the trunk cache's placement (its decode read is the sparse QSA arm); a draft
    // context reads densely, so it never takes one -- and its layers are nextn/indexer geometry, which the
    // cache's own eligibility check would decline anyway
    result.kv_region_pool = 0;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

llama_model_ptr common_speculative_load_model(common_params & params) {
    if (!params.speculative.has_dft()) {
        return nullptr;   // MTP runs on the target model's weights
    }
    auto mparams = common_model_params_to_llama(params);
    // The draft model's own host-expert placement (`--spec-draft-n-cpu-moe`), not the target's `-ncmoe`.
    mparams.n_cpu_moe_from_end = params.speculative.draft.n_cpu_moe;
    mparams.allow_nextn_cpu_offload = true;

    const std::string model_path = params.speculative.draft.mparams.path;
    LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());
    return llama_model_ptr(llama_model_load_from_file(model_path.c_str(), mparams));
}

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt,
    llama_model * model_dft_pre) :
    pimpl(new impl{}) {
    // `has_dft()` only means `-md` was given: a type that never drafts with a model
    // (`--spec-type none`, the n-gram types) must not create a context for it -- its warm-up needs the
    // target's hidden state (gemma4-assistant) and aborts.
    const bool has_draft = params.speculative.has_dft() && params.speculative.uses_dft();
    const bool spec_mtp = params.speculative.has_mtp();

    auto mparams = common_model_params_to_llama(params);
    // The draft model's own host-expert placement (`--spec-draft-n-cpu-moe`), not the target's `-ncmoe`.
    mparams.n_cpu_moe_from_end = params.speculative.draft.n_cpu_moe;
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
        // --spec-draft-mtp-vocab: the MTP DRAFT context is the only consumer, so the request is copied here and
        // nowhere else (the target's own context never sees it).  0 = the full LM head, i.e. the default path.
        cparams.mtp_draft_vocab = params.speculative.draft.mtp_vocab;

        // LLAMA_MTP_DRAFT_OP_OFFLOAD=0: keep the draft context's host-resident ops (e.g. the MTP
        // layer's experts under -otd exps=CPU) on the host instead of offloading them to the device
        // for prefill-sized batches.  With the expert cache armed (MOE_EXPERT_CACHE_MIB) the offload
        // stages full-size copies of those weights in the draft context's compute buffer; disabling
        // it frees them (measured 610 MiB on a qwen4exp shared Q8_0 head, no throughput cost).
        // Opt-in: unset keeps the previous behaviour.  See wip/mtp-draft-op-offload/.
        const char * env = getenv("LLAMA_MTP_DRAFT_OP_OFFLOAD");
        if (env != nullptr && atoi(env) == 0) {
            cparams.op_offload = false;
        }
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // MTP draft compute-buffer cap (TODO #42 / OPEN 1): the draft's encoder injection is fed in
    // `n_ubatch` chunks, so its compute buffer during the target's first prefill is sized for that
    // chunk (~1.6-1.7 GiB/device at the target's full `-ub`).  The draft only drafts `n_max+1` tokens
    // and the injection is fast in small chunks, so cap it at 512 by default; the freed VRAM goes to
    // the MoE expert arena (the `-ub 8192` decode DoD).  `MTP_DRAFT_N_UBATCH=0` restores the target's
    // `-ub`; a positive value overrides the 512 default.
    //
    // The cap is the DRAFT CACHE's `n_ubatch`, so it also decides how many spare cells its KV window keeps
    // (`win + one batch`).  Anything that sizes that KV must ask `common_speculative_draft_n_ubatch()` and
    // not read the target's `-ub` -- the two disagreed by 512 cells until issue #297.
    if (spec_mtp) {
        cparams.n_ubatch = common_speculative_draft_n_ubatch(cparams.n_ubatch);
    }

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.n_rs_seq_replay = 0; // the n-gram replay depth is the target's alone
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;

        // wip/slab-transient-absorption (step 4): `common_init_result` normally loads the draft model
        // before the target context, so the slab is sized from the free VRAM measured with it resident.
        // The fallback load below keeps other callers working unchanged.
        llama_model * model_dft = model_dft_pre;
        if (model_dft == nullptr) {
            LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

            // The separate draft model's own `--spec-draft-n-cpu-moe` / `--spec-draft-cpu-moe` must be
            // honoured: allow its CPU overrides to match its nextn/MTP head layer.  (The main model's
            // `-ncmoe` never lands here -- `common_base_params_to_speculative` replaced the overrides with
            // the draft's -- but this makes the intent explicit.)
            mparams.allow_nextn_cpu_offload = true;

            model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        }
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        const auto & types = params.speculative.types;
        const bool dfly = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLY) != types.end();
        char arch[64];
        const bool dfly_model = llama_model_meta_val_str(model_dft, "general.architecture", arch, sizeof(arch)) >= 0 &&
                                std::string(arch) == "hy_v4_next_dfly";
        if (dfly != dfly_model) {
            LOG_ERR("%s: draft-dfly and a hy_v4_next_dfly sidecar must be used together\n", __func__);
            return;
        }

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create draft context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }

    // WIP r42 / stage 2 (TODO #42): the MTP draft context reserves its compute buffers at construction,
    // sized for the target's full -ub (~1.7 GiB per device).  That resident dead weight is what makes
    // the target's first-prefill compute growth (a contiguous ~11.8 GiB allocation) run out of VRAM on
    // 2 GPUs.  Release the draft buffers here (before the target's first prefill); the draft is not used
    // during the target's prefill and re-reserves lazily on its first real (n_max+1-token) graph.
    if (spec_mtp && pimpl->context) {
        llama_context_drop_compute_buffers(pimpl->context.get());
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt,
                                                                       llama_model * model_dft) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt, model_dft);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        // the same rule for the MTP pair: `draft-mtp` and `draft-mtp-adaptive` are one implementation class
        // (`common_speculative_impl_draft_mtp`) over ONE ctx_dft, so enabling both builds two impls that each
        // run process() on every batch and advance the same draft context twice.  Rejected, not merged.
        // (Restored at r342: the r328 re-base dropped this check with block 02's old hunk, issue #348.)
        if ((enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_MTP)) &&
            (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE))) {
            throw std::runtime_error("draft-mtp and draft-mtp-adaptive cannot be enabled together");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 16);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_V2); // before ngram-mod, as in rdna-lab
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,       params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,          params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLY,         params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,       params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,       params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR,     params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    // issue #234: read once, handed to the implementations that choose a per-sequence draft length
    const bool align = spec_align_enabled();

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dfly>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq, /*adaptive=*/ false, align));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq, /*adaptive=*/ true, align));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_V2: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_v2>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_V2:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
        /* .arbiter     = */ {},
    });

    {
        bool has_ngram = false;
        const common_speculative_impl * mtp_impl = nullptr;
        for (const auto & impl : result->impls) {
            if (spec_type_is_ngram(impl->type)) {
                has_ngram = true;
            } else if (spec_type_is_mtp(impl->type)) {
                mtp_impl = impl.get();
            }
        }
        if (has_ngram && mtp_impl != nullptr) {
            if (spec_hybrid_arbiter_enabled()) {
                result->arbiter.init(n_seq, mtp_impl->n_max);
                SPC_INF("hybrid_arbiter: enabled (ngram + %s, mtp_n_max=%d, LLAMA_SPEC_HYBRID_ARBITER=0 to disable)\n",
                        common_speculative_type_to_str(mtp_impl->type).c_str(), mtp_impl->n_max);
            } else {
                SPC_INF("%s", "hybrid_arbiter: disabled via LLAMA_SPEC_HYBRID_ARBITER=0 (legacy priority order)\n");
            }
        }
    }

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    spec->arbiter.reset_seq(seq_id);

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

void common_speculative_set_prompt_end(common_speculative * spec, llama_seq_id seq_id, llama_pos n_prompt) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->set_prompt_end(seq_id, n_prompt);
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    const bool use_arbiter = spec->arbiter.active;

    // Deferred n-gram fallback candidates per sequence when the arbiter defers to draft-mtp*.
    // Only allocated when the hybrid arbiter is active.
    std::vector<llama_tokens>              fallback_drafts;
    std::vector<common_speculative_impl *> fallback_impls;
    std::vector<int>                       fallback_buckets;
    if (use_arbiter) {
        fallback_drafts.resize(dparams.size());
        fallback_impls.assign(dparams.size(), nullptr);
        fallback_buckets.assign(dparams.size(), 0);
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        const bool is_ngram = use_arbiter && spec_type_is_ngram(impl->type);
        const bool is_mtp   = use_arbiter && spec_type_is_mtp(impl->type);

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (is_ngram && !result.empty()) {
                    const auto dec = spec->arbiter.evaluate_ngram(seq_id, (int) result.size(), dp.n_max);
                    if (!dec.use_ngram) {
                        // Keep the best n-gram candidate as fallback in case draft-mtp* yields nothing.
                        if (fallback_impls[seq_id] == nullptr || result.size() > fallback_drafts[seq_id].size()) {
                            fallback_drafts[seq_id]  = std::move(result);
                            fallback_impls[seq_id]   = impl.get();
                            fallback_buckets[seq_id] = dec.bucket;
                        }
                        result.clear();
                        if (dp.result_q) {
                            dp.result_q->clear();
                        }
                        spec->arbiter.record_ngram_skip(seq_id);
                        n_drafting++;
                        continue;
                    }

                    spec->arbiter.record_ngram_win(seq_id, (int) result.size(), dec.bucket, dec.is_probe);
                }

                dp.drafting = false;

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();

                    if (is_mtp) {
                        spec->arbiter.record_mtp_win(seq_id, (int) result.size(), dp.n_max);
                        fallback_impls[seq_id] = nullptr;
                        fallback_drafts[seq_id].clear();
                    }
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // Restore deferred n-gram fallback if draft-mtp* did not produce a draft;
    // otherwise clear drafting flags for sequences that failed to generate a draft.
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            if (use_arbiter && fallback_impls[seq_id] != nullptr && !fallback_drafts[seq_id].empty()) {
                *dp.result = std::move(fallback_drafts[seq_id]);
                common_speculative_impl * fb = fallback_impls[seq_id];
                spec->impl_last[seq_id] = fb;
                fb->n_gen_drafts++;
                fb->n_gen_tokens += dp.result->size();
                spec->arbiter.record_ngram_fallback(seq_id, (int) dp.result->size(), fallback_buckets[seq_id]);
            } else if (use_arbiter) {
                spec->arbiter.clear_last(seq_id);
            }
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    spec->arbiter.observe(seq_id, n_accepted);

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

void common_speculative_accept_partial(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    spec->arbiter.observe(seq_id, n_accepted);

    impl->accept_partial(seq_id, n_accepted);
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }

    if (spec->arbiter.active &&
            (spec->arbiter.n_ngram_wins + spec->arbiter.n_mtp_wins + spec->arbiter.n_ngram_fallbacks) > 0) {
        double ema_mtp_p0 = common_speculative_hybrid_arbiter::MTP_PRIOR;
        std::array<double, common_speculative_hybrid_arbiter::NUM_BUCKETS> ema_ng = { 0.0, 0.0, 0.0, 0.0 };
        if (!spec->arbiter.seqs.empty()) {
            double sum_mtp = 0.0;
            for (const auto & s : spec->arbiter.seqs) {
                sum_mtp += s.mtp_pos_ema[0];
                for (int b = 0; b < common_speculative_hybrid_arbiter::NUM_BUCKETS; ++b) {
                    ema_ng[b] += s.ngram_bucket_ema[b];
                }
            }
            const double inv_n = 1.0 / (double) spec->arbiter.seqs.size();
            ema_mtp_p0 = sum_mtp * inv_n;
            for (int b = 0; b < common_speculative_hybrid_arbiter::NUM_BUCKETS; ++b) {
                ema_ng[b] *= inv_n;
            }
        }
        SPC_INF("hybrid_arbiter: ngram_wins=%zu mtp_wins=%zu ngram_preempt_skipped=%zu ngram_probes=%zu ngram_fallbacks=%zu ema_mtp_p0=%.3f ema_ngram=(%.2f,%.2f,%.2f,%.2f)\n",
                spec->arbiter.n_ngram_wins,
                spec->arbiter.n_mtp_wins,
                spec->arbiter.n_ngram_preempt_skipped,
                spec->arbiter.n_ngram_probes,
                spec->arbiter.n_ngram_fallbacks,
                ema_mtp_p0,
                ema_ng[0], ema_ng[1], ema_ng[2], ema_ng[3]);
    }
}

int32_t common_speculative_ngram_n_max(const common_params_speculative * spec) {
    if (spec == nullptr) {
        return 0;
    }

    // Only an enabled speculator's width matters: an unused type's `n_max`/`size_m` is inert (the same
    // rule `common_speculative_clamp_ngram_n_max` uses).
    const auto enabled = [spec](common_speculative_type type) {
        return std::find(spec->types.begin(), spec->types.end(), type) != spec->types.end();
    };

    int32_t n_max = 0;
    if (enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD)) {
        n_max = std::max(n_max, spec->ngram_mod.n_max);
    }
    if (enabled(COMMON_SPECULATIVE_TYPE_NGRAM_V2)) {
        n_max = std::max(n_max, spec->ngram_v2.n_max);
    }
    // `ngram-cache` has a fixed 8-token draft and no knob, so it cannot exceed the band.
    if (enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE)) {
        n_max = std::max<int32_t>(n_max, spec->ngram_simple.size_m);
    }
    if (enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K)) {
        n_max = std::max<int32_t>(n_max, spec->ngram_map_k.size_m);
    }
    if (enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V)) {
        n_max = std::max<int32_t>(n_max, spec->ngram_map_k4v.size_m);
    }
    return n_max;
}

bool common_speculative_clamp_ngram_n_max(common_params_speculative * spec, int32_t cap) {
    if (spec == nullptr || cap <= 0) {
        return false;
    }

    // Only touch a speculator that is actually enabled: an unused type's draft length is inert, and
    // clamping it would emit a notice for a config that never drafts with it.
    const auto enabled = [spec](common_speculative_type type) {
        return std::find(spec->types.begin(), spec->types.end(), type) != spec->types.end();
    };

    bool clamped = false;

    // ngram-mod: `n_max` is the draft length; `n_min` is the floor below which a draft is discarded
    // (see `common_speculative_impl_ngram_mod::draft_one`), so clamping only `n_max` would leave the
    // default `n_min 48` and silently turn the speculator off.
    if (enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD) && spec->ngram_mod.n_max > cap) {
        SPC_WRN("ngram-mod: draft length %d -> %d (the MoE expert cache serves a verify batch of at most %d "
                "tokens from its arena; a wider one streams the routed experts from host memory every step). "
                "Set LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0 to keep %d, or raise the band with "
                "GGML_MOE_CACHE_MAX_TOK if the device supports it.\n",
                spec->ngram_mod.n_max, cap, cap + 1, spec->ngram_mod.n_max);
        spec->ngram_mod.n_max = cap;
        if (spec->ngram_mod.n_min > spec->ngram_mod.n_max) {
            spec->ngram_mod.n_min = spec->ngram_mod.n_max;
        }
        clamped = true;
    }

    // ngram-v2: `n_max` is the draft length (no floor; a shorter match drafts what it has).
    if (enabled(COMMON_SPECULATIVE_TYPE_NGRAM_V2) && spec->ngram_v2.n_max > cap) {
        SPC_WRN("ngram-v2: draft length %d -> %d (MoE expert-cache verify band, see the ngram-mod note). "
                "Set LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0 to keep %d.\n",
                spec->ngram_v2.n_max, cap, spec->ngram_v2.n_max);
        spec->ngram_v2.n_max = cap;
        clamped = true;
    }

    // The ngram-map family's draft length is `size_m` (uint16_t, 48 by default).
    const auto clamp_map = [cap, &clamped, &enabled](common_speculative_type type, const char * name,
                                                     common_params_speculative_ngram_map & m) {
        if (enabled(type) && (int32_t) m.size_m > cap) {
            SPC_WRN("%s: draft length %u -> %d (MoE expert-cache verify band, see the ngram-mod note).\n",
                    name, (unsigned) m.size_m, cap);
            m.size_m = (uint16_t) cap;
            clamped = true;
        }
    };
    clamp_map(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,  "ngram-simple",  spec->ngram_simple);
    clamp_map(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,   "ngram-map-k",   spec->ngram_map_k);
    clamp_map(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, "ngram-map-k4v", spec->ngram_map_k4v);

    return clamped;
}

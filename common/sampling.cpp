#include "sampling.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"

#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

// S2 block prefilter, 64 logits: the block max (only a filter: any logit above the threshold makes it exceed the
// threshold too) and whether the block holds a NaN (the caller then takes the full path).  The scalar loop is not
// vectorized by the compiler (a float max reduction without fast-math), and it runs over the whole vocabulary for
// every sampled position.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
__attribute__((target("avx2")))
static void topk_block_scan_avx2(const float * p, float & bm, bool & bn) {
    __m256 m   = _mm256_set1_ps(-INFINITY);
    __m256 nan = _mm256_setzero_ps();
    for (int j = 0; j < 64; j += 8) {
        const __m256 x = _mm256_loadu_ps(p + j);
        m   = _mm256_max_ps(m, x);
        nan = _mm256_or_ps(nan, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
    }
    alignas(32) float v[8];
    _mm256_store_ps(v, m);
    float r = v[0];
    for (int j = 1; j < 8; ++j) {
        r = v[j] > r ? v[j] : r;
    }
    bm = r;
    bn = _mm256_movemask_ps(nan) != 0;
}
#ifdef _WIN32
// clang with the MSVC ABI does not link compiler-rt, so __builtin_cpu_supports leaves __cpu_model undefined.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
static bool topk_block_scan_avx2_ok() {
    static const bool ok = IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) != 0;
    return ok;
}
#else
static bool topk_block_scan_avx2_ok() {
    static const bool ok = __builtin_cpu_supports("avx2");
    return ok;
}
#endif
#else
static void topk_block_scan_avx2(const float *, float &, bool &) {}
static bool topk_block_scan_avx2_ok() { return false; }
#endif

// S2: the most tokens the exact top-k fast path reproduces (the logit-bias set and the penalties window together, and
// the raw values it has to keep around them).  Beyond it the full vocabulary path runs.
static constexpr int S2_MAX_AFFECTED = 256;

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    // k of the chain's top-k when every sampler before it is a no-op, else 0
    int32_t k_first = 0;

    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
    }

    // S2: a token whose logit the chain changes before top-k, and how.  `count` is the penalties sampler's count for it
    // (0 = not in its window -- the token_count map never holds a zero), `bias`/`has_bias` the chain's logit bias.
    struct fast_affected_t {
        llama_token id       = 0;
        int32_t     count    = 0;
        float       bias     = 0.0f;
        bool        has_bias = false;
    };

    // S2: read the penalties sampler's window (it moves as tokens are accepted, so once per sample).  False when it
    // holds more distinct tokens than the fast path reproduces (a large --repeat-last-n): the full path then runs.
    bool read_penalty_window() {
        fast_pen_n = 0;
        if (fast_pen == nullptr) {
            return true;
        }
        const int32_t n = llama_sampler_penalties_get_window(fast_pen,
                fast_pen_ids.data(), fast_pen_cnt.data(), S2_MAX_AFFECTED);
        if (n > S2_MAX_AFFECTED) {
            return false;
        }
        fast_pen_n = n;
        return true;
    }

    // S2: the affected set -- the penalties window plus the biased tokens -- sorted by id, one entry per token (a token
    // can be both: the chain applies the bias first and the penalties to the biased value).
    void build_affected() {
        fast_aff.clear();
        for (int32_t i = 0; i < fast_pen_n; ++i) {
            fast_aff.push_back({ fast_pen_ids[i], fast_pen_cnt[i], 0.0f, false });
        }
        for (const auto & b : fast_bias) {
            // fast_bias_ids is unique, so a token carries at most one bias here
            fast_aff.push_back({ b.token, 0, b.bias, true });
        }
        std::sort(fast_aff.begin(), fast_aff.end(), [](const fast_affected_t & a, const fast_affected_t & b) {
            return a.id < b.id;
        });
        for (size_t i = 1; i < fast_aff.size(); ) {
            if (fast_aff[i - 1].id != fast_aff[i].id) {
                ++i;
                continue;
            }
            fast_aff[i - 1].count    = std::max(fast_aff[i - 1].count, fast_aff[i].count);
            fast_aff[i - 1].has_bias = fast_aff[i - 1].has_bias || fast_aff[i].has_bias;
            if (fast_aff[i].has_bias) {
                fast_aff[i - 1].bias = fast_aff[i].bias;
            }
            fast_aff.erase(fast_aff.begin() + i);
        }
    }

    // S2: the token's logit as the chain would leave it -- the logit-bias sampler, then the penalties sampler, in the
    // order common_sampler_init adds them and with llama_sampler_penalties_apply's exact arithmetic.
    float affected_logit(const fast_affected_t & a, const float * logits) const {
        float x = logits[a.id];
        if (a.has_bias) {
            x += a.bias;
        }
        if (a.count > 0) {
            // the repeat penalty only divides, which would raise a negative logit, so that half is multiplied instead
            if (x <= 0) {
                x *= fast_pen_repeat;
            } else {
                x /= fast_pen_repeat;
            }
            x -= float(a.count) * fast_pen_freq + float(a.count > 0) * fast_pen_present;
        }
        return x;
    }

    bool affected_has(llama_token id) const {
        const auto it = std::lower_bound(fast_aff.begin(), fast_aff.end(), id,
                [](const fast_affected_t & a, llama_token t) { return a.id < t; });
        return it != fast_aff.end() && it->id == id;
    }

    // S2: bind the chain's penalties sampler (if any) -- exactly one enabled one, and only when it runs before top-k,
    // because a penalty applied after top-k changes a set the fast path never saw.
    void bind_penalties(bool ahead) {
        fast_pen = nullptr;
        int n_pen = 0;
        for (int i = 0; i < llama_sampler_chain_n(chain); ++i) {
            struct llama_sampler * s = llama_sampler_chain_get(chain, i);
            if (llama_sampler_penalties_get_params(s, nullptr, nullptr, nullptr, nullptr)) {
                fast_pen = s;
                ++n_pen;
            }
        }
        if (!ahead) {
            fast_pen = nullptr; // nothing to reproduce: any penalties sampler here runs after top-k
            return;
        }
        if (n_pen != 1) {
            fast_k = 0; // two penalties samplers in one chain: the composition is not reproduced here
            fast_pen = nullptr;
            return;
        }
        llama_sampler_penalties_get_params(fast_pen, nullptr, &fast_pen_repeat, &fast_pen_freq, &fast_pen_present);
    }

    // Llama-Frankenstein S2: exact top-k fast path.  When the samplers ahead of top-k only change the logits of a small,
    // known set of tokens (the logit-bias set, and the last-n window of a penalties sampler, whose adjusted value is
    // computable from the raw logit and the count -- see affected_logit()) and the k largest adjusted logits are
    // distinct and strictly above the (k+1)-th, the chain's top-k keeps exactly those k tokens in one order, whatever
    // else is in the array; so only they are handed to the chain (with their RAW logits: the chain still applies the
    // bias and the penalties, in its own order and with its own arithmetic) instead of the whole vocabulary.
    // Otherwise the full array.
    bool set_logits_topk(const float * logits, int n_vocab) {
        const int k = fast_k;
        if (!read_penalty_window()) {
            return false;
        }
        build_affected();
        for (const auto & a : fast_aff) {
            if (a.id >= n_vocab) {
                return false;
            }
        }
        dbg_aff = std::max(dbg_aff, (int) fast_aff.size());
        // the raw top (k + 1 + affected) holds the top k + 1 of the tokens the chain leaves alone
        const int m  = k + 1 + (int) fast_aff.size();
        auto & top = fast_top; // descending by value
        top.clear();
        float thr = -INFINITY;
        bool  bad = false;
        constexpr int B = 64;
        for (int i0 = 0; i0 < n_vocab; i0 += B) {
            const int i1 = std::min(i0 + B, n_vocab);
            float bm = -INFINITY;
            bool  bn = false;
            if (i1 - i0 == B && topk_block_scan_avx2_ok()) {
                topk_block_scan_avx2(logits + i0, bm, bn);
            } else {
                for (int i = i0; i < i1; ++i) {
                    const float x = logits[i];
                    bm = x > bm ? x : bm;
                    bn |= x != x;
                }
            }
            bad |= bn;
            if (!(bm > thr)) {
                continue;
            }
            for (int i = i0; i < i1; ++i) {
                const float x = logits[i];
                if (!(x > thr)) {
                    continue;
                }
                if ((int) top.size() == m) {
                    top.pop_back();
                }
                int j = (int) top.size();
                top.emplace_back(x, i);
                for (; j > 0 && top[j - 1].first < x; --j) {
                    top[j] = top[j - 1];
                }
                top[j] = { x, i };
                if ((int) top.size() == m) {
                    thr = top.back().first;
                }
            }
        }
        if (bad || (int) top.size() < m) {
            return false;
        }
        if (!fast_aff.empty()) {
            // drop the raw values of the affected tokens and add each one's adjusted value -- what the chain would make
            // of it, so the k largest are the chain's own k largest whatever the penalties did to the order
            top.erase(std::remove_if(top.begin(), top.end(), [&](const std::pair<float, llama_token> & e) {
                return affected_has(e.second);
            }), top.end());
            for (const auto & a : fast_aff) {
                const float x = affected_logit(a, logits);
                if (x != x) {
                    return false;
                }
                if (x > -INFINITY) {
                    top.emplace_back(x, a.id);
                }
            }
            std::sort(top.begin(), top.end(), [](const std::pair<float, llama_token> & a, const std::pair<float, llama_token> & b) {
                return a.first > b.first;
            });
            if ((int) top.size() < k + 1) {
                return false;
            }
        }
        for (int j = 1; j <= k; ++j) {
            if (!(top[j - 1].first > top[j].first)) {
                return false; // a tie among the k + 1 largest: leave the order to the full path
            }
        }
        cur.resize(k);
        for (int j = 0; j < k; ++j) {
            const llama_token id = top[j].second;
            cur[j] = llama_token_data{id, logits[id], 0.0f};
        }
        self_check(logits, n_vocab);
        return true;
    }

    // S2: the fast path's own oracle (GGML_LF_FAST_TOPK_SELFCHECK=1).  It scores the whole vocabulary the way the chain
    // would and compares the k tokens it selects with the fast path's, so a fast path that quietly stops reproducing the
    // chain is a logged mismatch instead of a slow text drift nobody attributes to the sampler.  =2 is the CONTROL arm:
    // it keeps the check and swaps the two best-ranked tokens the fast path picked, so the check must fire and the text
    // must move -- which is what makes "the text is identical" in the gate a sensitive claim rather than an inert one.
    void self_check(const float * logits, int n_vocab) {
        static const int level = [] { const char * e = getenv("GGML_LF_FAST_TOPK_SELFCHECK"); return e ? atoi(e) : 0; }();
        if (level <= 0 || fast_k < 2) {
            return;
        }
        const int k = fast_k;
        if (level >= 2) {
            std::swap(cur[0], cur[1]);
        }
        std::vector<std::pair<float, llama_token>> ref;
        ref.reserve(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            fast_affected_t a;
            a.id = i;
            const auto it = std::lower_bound(fast_aff.begin(), fast_aff.end(), (llama_token) i,
                    [](const fast_affected_t & x, llama_token t) { return x.id < t; });
            if (it != fast_aff.end() && it->id == i) {
                a = *it;
            }
            ref.emplace_back(affected_logit(a, logits), (llama_token) i);
        }
        std::partial_sort(ref.begin(), ref.begin() + k + 1, ref.end(),
                [](const std::pair<float, llama_token> & a, const std::pair<float, llama_token> & b) { return a.first > b.first; });
        for (int j = 0; j < k; ++j) {
            if (ref[j].second == cur[j].id) {
                continue;
            }
            LOG_ERR("%s: SELF-CHECK FAILED at rank %d: the fast path picked %d (raw %.6f, adjusted %.6f), the full "
                    "vocabulary picks %d (raw %.6f, adjusted %.6f)\n", __func__, j, cur[j].id, logits[cur[j].id],
                    affected_logit_of(cur[j].id, logits), ref[j].second, logits[ref[j].second], ref[j].first);
            ++dbg_bad;
            return;
        }
    }

    float affected_logit_of(llama_token id, const float * logits) const {
        const auto it = std::lower_bound(fast_aff.begin(), fast_aff.end(), id,
                [](const fast_affected_t & a, llama_token t) { return a.id < t; });
        fast_affected_t a;
        a.id = id;
        if (it != fast_aff.end() && it->id == id) {
            a = *it;
        }
        return affected_logit(a, logits);
    }

    // S2/upstream union: `allow_fast` gates the delivery exact top-k fast path; `top_k > 0`
    // enables upstream's candidate path when the first candidate-changing sampler is top-k.
    void set_logits(struct llama_context * ctx, int idx, bool allow_fast = false, int32_t top_k = 0) {
        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            const bool fast = allow_fast && fast_k > 0 && fast_k < n_vocab && set_logits_topk(logits, n_vocab);
            // upstream candidate path only when the delivery exact path did not take the sample
            const bool top_k_logits = !fast && fast_k > 0 && common_sampler_top_k_logits(logits, n_vocab, top_k, cur);
            if (!fast && !top_k_logits) {
                cur.resize(n_vocab);
                for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                    cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
                }
            }
            dbg_fast += fast;
            dbg_full += !fast;
            dbg_pen  += fast && fast_pen_n > 0;
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;

    int fast_k = 0;                           // S2: k of the exact top-k fast path, 0 = off
    std::vector<llama_logit_bias> fast_bias = {};                // S2: the chain's logit biases, in the chain's order
    std::vector<llama_token> fast_bias_ids = {};                 // S2: the biased tokens, sorted, unique
    std::vector<std::pair<float, llama_token>> fast_top = {};    // S2: scratch

    struct llama_sampler * fast_pen = nullptr;   // S2: the chain's penalties sampler when the fast path reproduces it
    float fast_pen_repeat  = 1.0f;               // S2: its parameters, read once at init
    float fast_pen_freq    = 0.0f;
    float fast_pen_present = 0.0f;
    int32_t fast_pen_n     = 0;                  // S2: entries of its window in the scratch below, 0 = none
    std::vector<llama_token>     fast_pen_ids = {};   // S2: scratch, S2_MAX_AFFECTED entries
    std::vector<int32_t>         fast_pen_cnt = {};   // S2: scratch, parallel to fast_pen_ids
    std::vector<fast_affected_t> fast_aff     = {};   // S2: the affected set, sorted by id, unique

    int64_t dbg_fast    = 0;                     // S2 census: samples that took the fast path
    int64_t dbg_full    = 0;                     // S2 census: samples that fell back to the full vocabulary
    int64_t dbg_pen     = 0;                     // S2 census: fast-path samples whose penalty window was not empty
    int64_t dbg_bad     = 0;                     // S2 census: self-check mismatches (GGML_LF_FAST_TOPK_SELFCHECK=1)
    int     dbg_aff     = 0;                     // S2 census: the largest affected set seen
};

// S2: the fast path's k when every sampler ahead of top-k only moves the logits of a small, known set of tokens (the
// logit-bias set, which the fast path evaluates itself, and a penalties sampler, whose window it evaluates too), else 0.
// `pen_ahead` reports whether an enabled penalties sampler runs before top-k.  GGML_LF_FAST_TOPK=0 turns it off.
static int common_sampler_fast_topk_k(const common_params_sampling & p, bool * pen_ahead) {
    static const bool off = [] { const char * e = getenv("GGML_LF_FAST_TOPK"); return e && atoi(e) == 0; }();
    if (off || p.mirostat != 0 || p.top_k <= 0) {
        return 0;
    }
    *pen_ahead = false;
    for (const auto s : p.samplers) {
        switch (s) {
            case COMMON_SAMPLER_TYPE_TOP_K:
                return p.top_k;
            case COMMON_SAMPLER_TYPE_PENALTIES:
                if (!(p.penalty_last_n == 0 || (p.penalty_repeat == 1.0f && p.penalty_freq == 0.0f && p.penalty_present == 0.0f))) {
                    if (*pen_ahead) {
                        return 0; // two penalties samplers: the composition is not reproduced
                    }
                    *pen_ahead = true;
                }
                break;
            case COMMON_SAMPLER_TYPE_DRY:
                if (!(p.dry_multiplier == 0.0f || p.dry_base < 1.0f || p.dry_penalty_last_n == 0)) {
                    return 0;
                }
                break;
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                if (p.top_n_sigma > 0.0f) {
                    return 0;
                }
                break;
            default:
                return 0;
        }
    }
    return 0;
}

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!common_grammar_value(params.grammar).empty()) {
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;
    llama_sampler * smpl_top_k = nullptr;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    throw std::runtime_error(
                        "unknown grammar trigger type: " + std::to_string(trigger.type));
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    std::vector<llama_logit_bias> merged = params.logit_bias;
    {
        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
        }
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    smpl_top_k = samplers.back();
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // Keep distribution sampling when callers request probabilities.
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
                 (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            samplers.push_back(greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    // "?"-named samplers come from llama_sampler_init_empty and do not change the candidates
    int32_t k_first = 0;
    if (smpl_top_k && params.top_k > 0 && !params.backend_sampling) {
        for (const auto * smpl : samplers) {
            if (smpl == smpl_top_k) {
                k_first = params.top_k;
                break;
            }
            if (llama_sampler_name(smpl)[0] != '?') {
                break;
            }
        }
    }

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng     = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
        /* .k_first = */ k_first,
    };

    bool pen_ahead = false;
    result->fast_k = common_sampler_fast_topk_k(params, &pen_ahead);
    if (result->fast_k > 0) {
        result->fast_bias = merged;
        for (const auto & b : merged) {
            result->fast_bias_ids.push_back(b.token);
        }
        std::sort(result->fast_bias_ids.begin(), result->fast_bias_ids.end());
        result->fast_bias_ids.erase(std::unique(result->fast_bias_ids.begin(), result->fast_bias_ids.end()), result->fast_bias_ids.end());
        // many biases, a token biased twice (the chain may add them in another order) or a negative id: the full path
        if (result->fast_bias_ids.size() > S2_MAX_AFFECTED || result->fast_bias_ids.size() != merged.size() ||
                (!result->fast_bias_ids.empty() && result->fast_bias_ids.front() < 0)) {
            result->fast_k = 0;
        }
        // S2: the penalties sampler's window is scored by the fast path itself, so bind the sampler it reproduces
        result->fast_pen_ids.assign(S2_MAX_AFFECTED, 0);
        result->fast_pen_cnt.assign(S2_MAX_AFFECTED, 0);
        result->bind_penalties(pen_ahead);
    }

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    // S2: the exact-top-k census -- it says which path each sample took, which is the only way to tell a fast arm from a
    // fast path that quietly fell back (a tie, a window that grew past the cap, a sampler the fast path does not model)
    static const bool census = [] { const char * e = getenv("GGML_LF_FAST_TOPK_CENSUS"); return e && atoi(e) != 0; }();
    if (census) {
        LOG_TRC("%s: exact top-k fast path: k = %d, samples fast = %lld, full = %lld, fast with a penalty window = %lld, "
                "affected tokens max = %d, self-check mismatches = %lld\n", __func__, gsmpl->fast_k,
                (long long) gsmpl->dbg_fast, (long long) gsmpl->dbg_full, (long long) gsmpl->dbg_pen, gsmpl->dbg_aff,
                (long long) gsmpl->dbg_bad);
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    auto * result = new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ {},   // S2: scratch, rebuilt by the next sample (was a full-vocabulary copy)
        /* .cur_p   = */ {},
        /* .rng     = */ gsmpl->rng,
        /* .k_first = */ gsmpl->k_first,
        /* .t_total_us */ gsmpl->t_total_us,
        /* .fast_k  */ gsmpl->fast_k,
        /* .fast_bias */ gsmpl->fast_bias,
        /* .fast_bias_ids */ gsmpl->fast_bias_ids,
    };

    // S2: the clone's chain is a deep copy, so the penalties sampler is a different object than the source's
    result->fast_pen_repeat  = gsmpl->fast_pen_repeat;
    result->fast_pen_freq    = gsmpl->fast_pen_freq;
    result->fast_pen_present = gsmpl->fast_pen_present;
    result->fast_pen_ids.assign(S2_MAX_AFFECTED, 0);
    result->fast_pen_cnt.assign(S2_MAX_AFFECTED, 0);
    if (gsmpl->fast_pen != nullptr) {
        result->bind_penalties(true);
    }

    return result;
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->rng        = src->rng;
    dst->k_first    = src->k_first;
    dst->t_total_us = src->t_total_us;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);
        LOG_INF("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    {
        // S2/upstream union: the delivery exact top-k fast path runs only where the chain is the
        // first thing to touch the logits; upstream's candidate path also requires the top-k to
        // be the first candidate-changing sampler (`k_first`).  Reasoning-budget forcing and a
        // grammar applied first change logits, so both paths stand down there.
        const bool reasoning_ok = !gsmpl->rbudget ||
            common_reasoning_budget_get_state(gsmpl->rbudget) != REASONING_BUDGET_FORCING;
        const bool grammar_ok = !(grammar_first && grammar_should_apply(gsmpl));
        const bool allow_fast = grammar_ok && reasoning_ok;
        gsmpl->set_logits(ctx, idx, allow_fast, allow_fast ? gsmpl->k_first : 0);
    }

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly.
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }

            return id;
        }
    }

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    // the grammar changes the logits before the chain, so it needs all of them
    gsmpl->set_logits(ctx, idx, false, 0);

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const auto & q     = draft_q[i];

        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // q_x is never 0 for a token the draft produced, but guard the divide
        const float q_x = prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

bool common_sampler_top_k_logits(const float * logits, int32_t n_vocab, int32_t k, std::vector<llama_token_data> & out) {
    constexpr int32_t k_max = 128;

    // an insertion moves up to k values, so a large k is left to llama_sampler_top_k
    if (k < 1 || k > k_max || k >= n_vocab) {
        return false;
    }

    // the k largest logits so far, in descending order
    float top[k_max];

    out.clear();

    // insert into the sorted top[0, n), top[n] is overwritten
    const auto insert = [&](int32_t n, int32_t id, float v) {
        int32_t j = n;
        for (; j > 0 && top[j - 1] < v; --j) {
            top[j] = top[j - 1];
        }
        top[j] = v;
        out.push_back({ id, v, 0.0f });
    };

    for (int32_t i = 0; i < k; ++i) {
        if (std::isnan(logits[i])) {
            return false;
        }
        insert(i, i, logits[i]);
    }

    // std::partial_sort in llama_sampler_top_k skips each logit that is not above the k-th largest before it, so leave those out
    float thr = top[k - 1];

    // most blocks have no logit above thr: check a whole block before the per-element loop
    constexpr int32_t nb = 64;

    for (int32_t i = k; i < n_vocab; i += nb) {
        const int32_t ie = std::min(i + nb, n_vocab);

        int hit = 0;
        for (int32_t j = i; j < ie; ++j) {
            hit |= !(logits[j] <= thr);
        }
        if (!hit) {
            continue;
        }

        for (int32_t j = i; j < ie; ++j) {
            const float v = logits[j];
            if (std::isnan(v)) {
                return false;
            }
            if (v > thr) {
                insert(k - 1, j, v);
                thr = top[k - 1];
            }
        }
    }

    return true;
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}

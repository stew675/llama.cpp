// Deterministic CPU-only unit test for src/llama-mtp-vocab-plan.h.
// The planner is the pure selector behind `--spec-draft-mtp-vocab N` on an untrimmed head:
// script-balanced by default (ASCII/Latin 50 %, CJK 45 %, other 5 % after fixed special and
// byte tokens), legacy `id < N` plus special tokens when LLAMA_MTP_VOCAB_BALANCED=0 or the
// vocabulary carries no CJK tokens.  Exercises every branch with synthetic token info.

#include "../src/llama-mtp-vocab-plan.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <string_view>
#include <vector>

static int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            g_fail++;                                                            \
        }                                                                        \
    } while (0)

struct synth_token {
    const char * piece;
    bool special = false;
    bool byte    = false;
    bool unused  = false;
};

static llama_mtp_vocab_token_info info_of(const synth_token & t) {
    llama_mtp_vocab_token_info info;
    info.piece      = t.piece ? std::string_view(t.piece) : std::string_view();
    info.is_special = t.special;
    info.is_byte    = t.byte;
    info.is_unused  = t.unused;
    return info;
}

static std::vector<int64_t> build(
        const std::vector<synth_token> & toks, int32_t n_keep,
        const llama_mtp_vocab_plan_params & params = {},
        llama_mtp_vocab_plan_stats * stats = nullptr) {
    return llama_mtp_vocab_build_plan(
        (int32_t) toks.size(), n_keep,
        [&](int32_t t) { return info_of(toks[(size_t) t]); },
        params, stats);
}

// The legacy rule, written independently of the planner.
static std::vector<int64_t> legacy_oracle(const std::vector<synth_token> & toks, int32_t n_keep) {
    std::vector<int64_t> ids;
    if (n_keep <= 0) {
        return ids;
    }
    for (int32_t t = 0; t < (int32_t) toks.size(); ++t) {
        if (t < n_keep || toks[(size_t) t].special) {
            ids.push_back(t);
        }
    }
    return ids;
}

static bool sorted_unique(const std::vector<int64_t> & v) {
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] <= v[i - 1]) {
            return false;
        }
    }
    return true;
}

// 200 ASCII, 50 CJK, 30 other, 10 special, 4 byte, 6 unused (one special+unused).
static std::vector<synth_token> synthetic_vocab(bool with_cjk = true) {
    std::vector<synth_token> toks;
    for (int i = 0; i < 200; ++i) {
        toks.push_back({ "ab" });                       // length >= 2 -> ASCII bucket
    }
    for (int i = 0; i < 50; ++i) {
        toks.push_back({ with_cjk ? "\xE4\xB8\xAD" : "cd" }); // CJK or ASCII
    }
    for (int i = 0; i < 30; ++i) {
        toks.push_back({ "\xD0\x9F" });                 // Cyrillic -> Other
    }
    for (int i = 0; i < 10; ++i) {
        toks.push_back({ "<|s|>", /*special*/ true });
    }
    for (int i = 0; i < 4; ++i) {
        toks.push_back({ "\x80", /*special*/ false, /*byte*/ true });
    }
    for (int i = 0; i < 6; ++i) {
        synth_token t{ "<|u|>", /*special*/ false, /*byte*/ false, /*unused*/ true };
        if (i == 5) {
            t.special = true;                           // special takes precedence over unused
        }
        toks.push_back(t);
    }
    return toks;
}

static void test_utf8_classifier() {
    CHECK(llama_mtp_vocab_classify_utf8("abc") == LLAMA_MTP_SCRIPT_ASCII);
    CHECK(llama_mtp_vocab_classify_utf8("\xC3\xA9") == LLAMA_MTP_SCRIPT_ASCII);       // é Latin-1
    CHECK(llama_mtp_vocab_classify_utf8("\xE4\xB8\xAD") == LLAMA_MTP_SCRIPT_CJK);     // 中
    CHECK(llama_mtp_vocab_classify_utf8("\xEF\xBC\x8C") == LLAMA_MTP_SCRIPT_CJK);     // fullwidth comma
    CHECK(llama_mtp_vocab_classify_utf8("\xD0\x9F") == LLAMA_MTP_SCRIPT_OTHER);       // П
    CHECK(llama_mtp_vocab_classify_utf8("") == LLAMA_MTP_SCRIPT_OTHER);
    CHECK(llama_mtp_vocab_classify_utf8("\xFF") == LLAMA_MTP_SCRIPT_OTHER);           // invalid UTF-8
    CHECK(llama_mtp_vocab_classify_utf8("ab\xE4\xB8\xAD") == LLAMA_MTP_SCRIPT_CJK);   // CJK wins over Latin
    CHECK(llama_mtp_vocab_classify_utf8("ab\xD0\x9F") == LLAMA_MTP_SCRIPT_OTHER);
}

static void test_legacy_and_edges(const std::vector<synth_token> & toks) {
    const int32_t n_vocab = (int32_t) toks.size();

    CHECK(build(toks, 0).empty());
    CHECK(build(toks, -5).empty());

    // n_keep >= n_vocab: every id, ascending
    {
        auto ids = build(toks, n_vocab);
        CHECK((int32_t) ids.size() == n_vocab);
        CHECK(sorted_unique(ids));
        CHECK(ids.front() == 0 && ids.back() == n_vocab - 1);
    }

    // Legacy (`balanced = false`) matches the independent oracle exactly.
    for (int32_t n : { 1, 5, 14, 100, 250 }) {
        llama_mtp_vocab_plan_params pp;
        pp.balanced = false;
        llama_mtp_vocab_plan_stats st;
        const auto ids = build(toks, n, pp, &st);
        CHECK(ids == legacy_oracle(toks, n));
        CHECK(!st.used_balanced);
        CHECK(sorted_unique(ids));
    }

    // Balanced with all weights zero degrades to legacy.
    {
        llama_mtp_vocab_plan_params pp;
        pp.w_ascii = pp.w_cjk = pp.w_other = 0;
        const auto ids = build(toks, 100, pp);
        CHECK(ids == legacy_oracle(toks, 100));
    }

    // Small budget: specials take precedence up to n_keep, never over budget.
    {
        auto ids = build(toks, 5);
        CHECK((int32_t) ids.size() <= 5);
        CHECK(sorted_unique(ids));
        for (int64_t id : ids) {
            CHECK(id >= 280 && id <= 289); // only specials fit
        }
    }
}

static void test_balanced(const std::vector<synth_token> & toks) {
    const llama_mtp_vocab_plan_params pp;

    for (int32_t n : { 50, 100, 150, 250 }) {
        llama_mtp_vocab_plan_stats st;
        const auto a = build(toks, n, pp, &st);
        const auto b = build(toks, n, pp);
        CHECK(a == b);                                  // deterministic
        CHECK((int32_t) a.size() <= n);                 // hard cap
        CHECK(sorted_unique(a));                        // sorted, unique
        CHECK(st.used_balanced);

        std::set<int64_t> sel(a.begin(), a.end());
        // control/user-defined tokens (incl. special+unused) and byte tokens are fixed and included
        // whenever the budget is large enough (n >= 50 > 14 fixed tokens)
        for (int64_t id = 280; id <= 293; ++id) {
            CHECK(sel.count(id) == 1);
        }
        CHECK(sel.count(299) == 1);                     // special beats unused
        // ordinary non-special unused tokens are never selected in balanced mode
        for (int64_t id = 294; id <= 298; ++id) {
            CHECK(sel.count(id) == 0);
        }
        // no CJK starvation: the high-id CJK bucket is represented
        int n_cjk = 0;
        for (int64_t id = 200; id < 250; ++id) {
            n_cjk += sel.count(id) ? 1 : 0;
        }
        CHECK(n_cjk > 0);
        CHECK(st.n_cjk == n_cjk);
        CHECK(st.n_ascii + st.n_cjk + st.n_other + st.n_fixed == (int32_t) a.size());
        CHECK(st.total_ascii == 200 && st.total_cjk == 50 && st.total_other == 30);
    }

    // At n_keep = 100 the 50/45/5 water-fill gives CJK the 45 % share and ASCII the slack
    // (15 fixed incl. the special+unused token, 85 left -> ascii 43, cjk 38, other 4).
    {
        llama_mtp_vocab_plan_stats st;
        build(toks, 100, pp, &st);
        CHECK(st.n_fixed == 15);
        CHECK(st.n_cjk == 38);
        CHECK(st.n_ascii == 43);
        CHECK(st.n_other == 4);
    }
}

static void test_auto_choose() {
    // Qwen 248320-token shape: 140071 ASCII, 55571 CJK, 52146 other, 33 special, 256 byte, 243 unused.
    // Auto must resolve 98304 at 1 and 2 devices and no subset at 3 (width cap + coverage floors).
    auto qwen_info = [](int32_t t) -> llama_mtp_vocab_token_info {
        llama_mtp_vocab_token_info info;
        if (t < 140071) {
            info.piece = "abc";
        } else if (t < 140071 + 55571) {
            info.piece = "\xE4\xB8\xAD";
        } else if (t < 140071 + 55571 + 52146) {
            info.piece = "\xD0\x9F";
        } else if (t < 140071 + 55571 + 52146 + 33) {
            info.is_special = true;
        } else if (t < 140071 + 55571 + 52146 + 33 + 256) {
            info.is_byte = true;
            info.piece = "x";
        } else {
            info.is_unused = true;
        }
        return info;
    };
    const int32_t n_vocab = 140071 + 55571 + 52146 + 33 + 256 + 243;
    CHECK(n_vocab == 248320);
    llama_mtp_vocab_auto_stats st;
    CHECK(llama_mtp_vocab_auto_choose(n_vocab, n_vocab, 1, qwen_info, {}, &st) == 98304);
    CHECK(st.n_sel == 98304);
    CHECK(st.total_ascii == 140071 && st.total_cjk == 55571 && st.total_other == 52146);
    CHECK(st.n_ascii == 49009 && st.n_cjk == 44106 && st.n_other == 4900);
    CHECK(st.used_balanced);
    CHECK(llama_mtp_vocab_auto_choose(n_vocab, n_vocab, 2, qwen_info, {}, &st) == 98304);
    CHECK(llama_mtp_vocab_auto_choose(n_vocab, n_vocab, 3, qwen_info, {}, &st) == 0);
    CHECK(st.rejected_coverage);
    // Legacy arm (LLAMA_MTP_VOCAB_BALANCED=0): prefix cannot reach the high-id CJK bucket, so only
    // the ASCII floor applies; the first grid candidate covering 30 % of ASCII is 49152.
    llama_mtp_vocab_plan_params legacy;
    legacy.balanced = false;
    CHECK(llama_mtp_vocab_auto_choose(n_vocab, n_vocab, 1, qwen_info, legacy, &st) == 49152);
    CHECK(!st.used_balanced);
    // A tiny head has no candidate clearing the floors.
    CHECK(llama_mtp_vocab_auto_choose(n_vocab, 256, 1, qwen_info, {}, &st) == 0);
    // The counter helper agrees with the planner counts for an explicit N.
    const llama_mtp_vocab_token_stats tst = llama_mtp_vocab_build_token_stats(n_vocab, qwen_info);
    const llama_mtp_vocab_plan_counts c = llama_mtp_vocab_counts_for_n_keep(tst, 98304);
    CHECK(c.n_sel == 98304 && c.n_ascii == 49009 && c.n_cjk == 44106 && c.n_other == 4900);
}

static void test_no_cjk_degrades(const std::vector<synth_token> & toks) {
    // No-CJK vocabulary: balanced must equal the legacy oracle exactly, with used_balanced = false.
    llama_mtp_vocab_plan_stats st;
    const auto ids = build(toks, 100, {}, &st);
    CHECK(ids == legacy_oracle(toks, 100));
    CHECK(!st.used_balanced);
}

int main() {
    test_utf8_classifier();

    const auto toks     = synthetic_vocab(true);
    const auto toks_asc = synthetic_vocab(false);

    test_legacy_and_edges(toks);
    test_balanced(toks);
    test_auto_choose();
    test_no_cjk_degrades(toks_asc);

    if (g_fail == 0) {
        std::printf("OK: test-mtp-vocab-plan\n");
    }
    return g_fail == 0 ? 0 : 1;
}

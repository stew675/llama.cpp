#pragma once

// Standalone, dependency-free planner for `--spec-draft-mtp-vocab N`.
//
// Multilingual BPE vocabularies (such as Qwen3/Qwen3.8) place ASCII/Latin merges
// at low token IDs and CJK/other scripts at much higher token IDs. A naive
// `id < N` prefix cutoff starves CJK almost completely and forces the drafter's
// 1/8 out-of-subset fallback latch to fire on every Chinese request.
//
// This header classifies each decoded UTF-8 token piece into script buckets
// (ASCII/Latin, CJK, Other) and allocates the budget across them in BPE/ID
// order with slack redistribution. If a vocabulary has no CJK tokens (or when
// balanced mode is disabled), it degrades identically to the legacy prefix rule
// (`id < N` plus control/user-defined tokens).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

enum llama_mtp_vocab_script : uint8_t {
    LLAMA_MTP_SCRIPT_ASCII = 0,
    LLAMA_MTP_SCRIPT_CJK   = 1,
    LLAMA_MTP_SCRIPT_OTHER = 2,
};

struct llama_mtp_vocab_token_info {
    std::string_view piece;
    bool is_special = false; // LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED
    bool is_byte    = false; // LLAMA_TOKEN_ATTR_BYTE
    bool is_unused  = false; // LLAMA_TOKEN_ATTR_UNUSED
};

struct llama_mtp_vocab_plan_params {
    int32_t w_ascii  = 50;
    int32_t w_cjk    = 45;
    int32_t w_other  = 5;
    bool    balanced = true;
};

struct llama_mtp_vocab_plan_stats {
    bool    used_balanced = false;
    int32_t n_fixed       = 0;
    int32_t n_ascii       = 0;
    int32_t n_cjk         = 0;
    int32_t n_other       = 0;
    int32_t total_ascii   = 0;
    int32_t total_cjk     = 0;
    int32_t total_other   = 0;
};

inline bool llama_mtp_vocab_is_cjk(uint32_t cp) {
    return (cp >= 0x3000u  && cp <= 0x303Fu)  || // CJK Symbols and Punctuation
           (cp >= 0x3400u  && cp <= 0x4DBFu)  || // CJK Unified Ideographs Extension A
           (cp >= 0x4E00u  && cp <= 0x9FFFu)  || // CJK Unified Ideographs
           (cp >= 0xF900u  && cp <= 0xFAFFu)  || // CJK Compatibility Ideographs
           (cp >= 0xFF00u  && cp <= 0xFFEFu)  || // Halfwidth and Fullwidth Forms
           (cp >= 0x20000u && cp <= 0x2CEAFu) || // CJK Unified Ideographs Extensions B-E
           (cp >= 0x2CEB0u && cp <= 0x2EBEFu) || // CJK Unified Ideographs Extension F
           (cp >= 0x30000u && cp <= 0x3134Fu);   // CJK Unified Ideographs Extension G
}

inline bool llama_mtp_vocab_is_latin_or_ascii(uint32_t cp) {
    return cp <= 0x024Fu ||                      // ASCII + Latin-1 Supplement + Latin Extended-A/B
           (cp >= 0x2000u && cp <= 0x206Fu);     // General Punctuation
}

// Strict UTF-8 decoder: advances pos and writes decoded codepoint.
// Returns false on truncated, overlong, surrogate, or invalid byte sequences.
inline bool llama_mtp_vocab_utf8_next(std::string_view s, size_t & pos, uint32_t & cp) {
    if (pos >= s.size()) {
        return false;
    }
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        cp = b0;
        pos += 1;
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u) {
        if (pos + 2 > s.size()) {
            return false;
        }
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0u) != 0x80u) {
            return false;
        }
        const uint32_t v = ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6) |
                           static_cast<uint32_t>(b1 & 0x3Fu);
        if (v < 0x80u) {
            return false;
        }
        cp = v;
        pos += 2;
        return true;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (pos + 3 > s.size()) {
            return false;
        }
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) {
            return false;
        }
        const uint32_t v = ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) |
                           ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6)  |
                           static_cast<uint32_t>(b2 & 0x3Fu);
        if (v < 0x800u || (v >= 0xD800u && v <= 0xDFFFu)) {
            return false;
        }
        cp = v;
        pos += 3;
        return true;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (pos + 4 > s.size()) {
            return false;
        }
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
            return false;
        }
        const uint32_t v = ((static_cast<uint32_t>(b0 & 0x07u)) << 18) |
                           ((static_cast<uint32_t>(b1 & 0x3Fu)) << 12) |
                           ((static_cast<uint32_t>(b2 & 0x3Fu)) << 6)  |
                           static_cast<uint32_t>(b3 & 0x3Fu);
        if (v < 0x10000u || v > 0x10FFFFu) {
            return false;
        }
        cp = v;
        pos += 4;
        return true;
    }
    return false;
}

inline llama_mtp_vocab_script llama_mtp_vocab_classify_utf8(std::string_view piece) {
    if (piece.empty()) {
        return LLAMA_MTP_SCRIPT_OTHER;
    }
    bool has_cjk   = false;
    bool has_other = false;
    size_t pos = 0;
    while (pos < piece.size()) {
        uint32_t cp = 0;
        if (!llama_mtp_vocab_utf8_next(piece, pos, cp)) {
            return LLAMA_MTP_SCRIPT_OTHER;
        }
        if (llama_mtp_vocab_is_cjk(cp)) {
            has_cjk = true;
        } else if (!llama_mtp_vocab_is_latin_or_ascii(cp)) {
            has_other = true;
        }
    }
    if (has_cjk) {
        return LLAMA_MTP_SCRIPT_CJK;
    }
    if (has_other) {
        return LLAMA_MTP_SCRIPT_OTHER;
    }
    return LLAMA_MTP_SCRIPT_ASCII;
}

// Select a deterministic, sorted, deduplicated list of token IDs.
//
// `get_info(int32_t token_id)` must return a `llama_mtp_vocab_token_info` whose
// `piece` is valid for the duration of the call (used immediately for script
// classification, never stored).
//
// Behavior:
//   - If `!params.balanced`, all weights <= 0, or the vocabulary contains zero
//     non-fixed CJK tokens: returns the legacy prefix `{id < n_keep} U special`.
//   - Otherwise: reserves special tokens (CONTROL|USER_DEFINED; takes precedence
//     over UNUSED so control tokens are never dropped), then byte/single-byte
//     tokens, skips ordinary non-special UNUSED tokens, and water-fills the
//     remaining budget across ASCII, CJK, and Other buckets in ascending
//     token-ID (BPE merge) order.
//     In balanced mode, the returned vector strictly satisfies size() <= n_keep.
template <typename TokenInfoFn>
inline std::vector<int64_t> llama_mtp_vocab_build_plan(
        int32_t n_vocab,
        int32_t n_keep,
        TokenInfoFn && get_info,
        const llama_mtp_vocab_plan_params & params = {},
        llama_mtp_vocab_plan_stats * stats_out = nullptr) {
    llama_mtp_vocab_plan_stats stats;
    std::vector<int64_t> ids;

    if (n_vocab <= 0 || n_keep <= 0) {
        if (stats_out) {
            *stats_out = stats;
        }
        return ids;
    }
    if (n_keep >= n_vocab) {
        ids.reserve(static_cast<size_t>(n_vocab));
        for (int32_t t = 0; t < n_vocab; ++t) {
            ids.push_back(t);
        }
        if (stats_out) {
            *stats_out = stats;
        }
        return ids;
    }

    const int32_t weights[3] = {
        params.w_ascii > 0 ? params.w_ascii : 0,
        params.w_cjk   > 0 ? params.w_cjk   : 0,
        params.w_other > 0 ? params.w_other : 0,
    };
    const bool have_weights = (weights[0] + weights[1] + weights[2]) > 0;

    if (!params.balanced || !have_weights) {
        ids.reserve(static_cast<size_t>(n_keep) + 64);
        for (int32_t t = 0; t < n_keep; ++t) {
            ids.push_back(t);
        }
        for (int32_t t = n_keep; t < n_vocab; ++t) {
            const llama_mtp_vocab_token_info info = get_info(t);
            if (info.is_special) {
                ids.push_back(t);
            }
        }
        if (stats_out) {
            *stats_out = stats;
        }
        return ids;
    }

    std::vector<int64_t> special_ids;
    std::vector<int64_t> byte_ids;
    std::vector<int64_t> buckets[3];

    special_ids.reserve(64);
    byte_ids.reserve(256);
    for (int b = 0; b < 3; ++b) {
        buckets[b].reserve(static_cast<size_t>(n_vocab) / 3);
    }

    for (int32_t t = 0; t < n_vocab; ++t) {
        const llama_mtp_vocab_token_info info = get_info(t);
        // Explicit precedence: is_special (CONTROL | USER_DEFINED) takes priority over
        // is_unused so control/user-defined tokens are never dropped even if a
        // tokenizer auto-tags them as CONTROL | UNUSED (e.g. text containing "unused").
        // Ordinary non-special UNUSED tokens are skipped in balanced mode.
        if (info.is_special) {
            special_ids.push_back(t);
            continue;
        }
        if (info.is_unused) {
            continue;
        }
        if (info.is_byte || info.piece.size() == 1) {
            byte_ids.push_back(t);
            continue;
        }
        const llama_mtp_vocab_script sc = llama_mtp_vocab_classify_utf8(info.piece);
        buckets[static_cast<size_t>(sc)].push_back(t);
    }

    stats.total_ascii = static_cast<int32_t>(buckets[LLAMA_MTP_SCRIPT_ASCII].size());
    stats.total_cjk   = static_cast<int32_t>(buckets[LLAMA_MTP_SCRIPT_CJK].size());
    stats.total_other = static_cast<int32_t>(buckets[LLAMA_MTP_SCRIPT_OTHER].size());

    // Degrade identically to the legacy prefix rule when the vocab has no CJK tokens:
    // {id < n_keep} U special, ascending.  special_ids is already ascending, so appending only the
    // ones past the prefix preserves the exact order without a vocabulary-sized bitmap / second pass.
    if (buckets[LLAMA_MTP_SCRIPT_CJK].empty()) {
        ids.reserve(static_cast<size_t>(n_keep) + special_ids.size());
        for (int32_t t = 0; t < n_keep; ++t) {
            ids.push_back(t);
        }
        for (int64_t id : special_ids) {
            if (id >= n_keep) {
                ids.push_back(id);
            }
        }
        stats.used_balanced = false;
        if (stats_out) {
            *stats_out = stats;
        }
        return ids;
    }

    stats.used_balanced = true;
    ids.reserve(static_cast<size_t>(n_keep));

    // Fixed tokens: prioritize control/user-defined, then byte/single-byte tokens.
    int32_t budget = n_keep;
    const size_t n_take_special = std::min(special_ids.size(), static_cast<size_t>(budget));
    ids.insert(ids.end(), special_ids.begin(), special_ids.begin() + static_cast<ptrdiff_t>(n_take_special));
    budget -= static_cast<int32_t>(n_take_special);

    const size_t n_take_byte = std::min(byte_ids.size(), static_cast<size_t>(budget));
    ids.insert(ids.end(), byte_ids.begin(), byte_ids.begin() + static_cast<ptrdiff_t>(n_take_byte));
    budget -= static_cast<int32_t>(n_take_byte);

    stats.n_fixed = static_cast<int32_t>(n_take_special + n_take_byte);

    // Water-filling quota allocation across active script buckets.
    size_t alloc[3] = { 0, 0, 0 };
    while (budget > 0) {
        int64_t w_sum = 0;
        for (int b = 0; b < 3; ++b) {
            if (weights[b] > 0 && alloc[b] < buckets[b].size()) {
                w_sum += weights[b];
            }
        }
        if (w_sum <= 0) {
            break;
        }
        int32_t given = 0;
        for (int b = 0; b < 3; ++b) {
            if (weights[b] <= 0 || alloc[b] >= buckets[b].size()) {
                continue;
            }
            const int64_t share = (static_cast<int64_t>(budget) * weights[b]) / w_sum;
            const size_t avail = buckets[b].size() - alloc[b];
            const size_t take = std::min(avail, static_cast<size_t>(share));
            alloc[b] += take;
            given += static_cast<int32_t>(take);
        }
        if (given == 0) {
            // Rounding residual: hand out one slot per active bucket in deterministic order.
            for (int b = 0; b < 3 && budget > 0; ++b) {
                if (weights[b] > 0 && alloc[b] < buckets[b].size()) {
                    alloc[b] += 1;
                    budget -= 1;
                    given += 1;
                }
            }
            continue;
        }
        budget -= given;
    }

    for (int b = 0; b < 3; ++b) {
        ids.insert(ids.end(), buckets[b].begin(), buckets[b].begin() + static_cast<ptrdiff_t>(alloc[b]));
    }
    stats.n_ascii = static_cast<int32_t>(alloc[LLAMA_MTP_SCRIPT_ASCII]);
    stats.n_cjk   = static_cast<int32_t>(alloc[LLAMA_MTP_SCRIPT_CJK]);
    stats.n_other = static_cast<int32_t>(alloc[LLAMA_MTP_SCRIPT_OTHER]);

    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());

    if (stats_out) {
        *stats_out = stats;
    }
    return ids;
}

// ------------------------------------------------------------------------------------------------
// `--spec-draft-mtp-vocab auto`: model-derived resolution over the same planner.
//
// The policy mirrors utilities/mtp-vocab-oracle (the read-only analyser validated on the campaign
// models): candidate grid, the r623 script-bucket counts and 50/45/5 water-fill (or the legacy
// prefix rule when balanced=false / LLAMA_MTP_VOCAB_BALANCED=0), calibrated coverage floors
// (ASCII/Latin 30 %, CJK 75 % in balanced mode -- see r623/r464), and the width rule
// N * n_devices < head_rows plus the runtime row limits (n_sel < head_rows and n_sel * n_devices
// < head_rows).  It returns the smallest feasible N clearing the floors, or 0 for "no subset"
// (the caller then leaves the file's d2t trim / full vocabulary in charge).
// ------------------------------------------------------------------------------------------------

inline constexpr int32_t LLAMA_MTP_VOCAB_AUTO = -1;

inline constexpr int32_t LLAMA_MTP_VOCAB_AUTO_ASCII_PCT = 30;
inline constexpr int32_t LLAMA_MTP_VOCAB_AUTO_CJK_PCT   = 75;
inline constexpr int32_t LLAMA_MTP_VOCAB_AUTO_OTHER_PCT = 75;

enum llama_mtp_vocab_cat : uint8_t {
    LLAMA_MTP_CAT_SPECIAL = 0,
    LLAMA_MTP_CAT_BYTE    = 1,
    LLAMA_MTP_CAT_UNUSED  = 2,
    LLAMA_MTP_CAT_ASCII   = 3,
    LLAMA_MTP_CAT_CJK     = 4,
    LLAMA_MTP_CAT_OTHER   = 5,
};

struct llama_mtp_vocab_token_stats {
    int32_t n_vocab  = 0;
    int32_t n_special = 0;
    int32_t n_byte    = 0;
    int32_t n_unused  = 0;
    int32_t n_ascii   = 0;
    int32_t n_cjk     = 0;
    int32_t n_other   = 0;
    std::vector<int32_t> ids_special;
    std::vector<int32_t> ids_byte;
    std::vector<int32_t> ids_unused;
    std::vector<int32_t> ids_ascii;
    std::vector<int32_t> ids_cjk;
    std::vector<int32_t> ids_other;
    std::vector<uint8_t> cat;
};

struct llama_mtp_vocab_plan_counts {
    int32_t n_sel   = 0;
    int32_t n_fixed = 0;
    int32_t n_special = 0;
    int32_t n_byte    = 0;
    int32_t n_ascii   = 0;
    int32_t n_cjk     = 0;
    int32_t n_other   = 0;
    bool    used_balanced = false;
};

struct llama_mtp_vocab_auto_stats {
    int32_t n_keep = 0;
    int32_t n_sel  = 0;
    int32_t n_ascii = 0;
    int32_t n_cjk   = 0;
    int32_t n_other = 0;
    int32_t total_ascii = 0;
    int32_t total_cjk   = 0;
    int32_t total_other = 0;
    bool    used_balanced = false;
    bool    rejected_width = false;
    bool    rejected_coverage = false;
};

// One pass over the vocabulary: the same classification the planner uses.
template <typename TokenInfoFn>
inline llama_mtp_vocab_token_stats llama_mtp_vocab_build_token_stats(int32_t n_vocab, TokenInfoFn && get_info) {
    llama_mtp_vocab_token_stats st;
    st.n_vocab = n_vocab > 0 ? n_vocab : 0;
    st.cat.assign((size_t) st.n_vocab, LLAMA_MTP_CAT_OTHER);
    for (int32_t t = 0; t < st.n_vocab; ++t) {
        const llama_mtp_vocab_token_info info = get_info(t);
        uint8_t cat = LLAMA_MTP_CAT_OTHER;
        if (info.is_special) {
            cat = LLAMA_MTP_CAT_SPECIAL;
            st.ids_special.push_back(t);
            st.n_special++;
        } else if (info.is_unused) {
            cat = LLAMA_MTP_CAT_UNUSED;
            st.ids_unused.push_back(t);
            st.n_unused++;
        } else if (info.is_byte || info.piece.size() == 1) {
            cat = LLAMA_MTP_CAT_BYTE;
            st.ids_byte.push_back(t);
            st.n_byte++;
        } else {
            const llama_mtp_vocab_script sc = llama_mtp_vocab_classify_utf8(info.piece);
            if (sc == LLAMA_MTP_SCRIPT_ASCII) {
                cat = LLAMA_MTP_CAT_ASCII;
                st.ids_ascii.push_back(t);
                st.n_ascii++;
            } else if (sc == LLAMA_MTP_SCRIPT_CJK) {
                cat = LLAMA_MTP_CAT_CJK;
                st.ids_cjk.push_back(t);
                st.n_cjk++;
            } else {
                cat = LLAMA_MTP_CAT_OTHER;
                st.ids_other.push_back(t);
                st.n_other++;
            }
        }
        st.cat[(size_t) t] = cat;
    }
    return st;
}

inline llama_mtp_vocab_plan_counts llama_mtp_vocab_counts_for_n_keep(
        const llama_mtp_vocab_token_stats & st, int32_t n_keep,
        const llama_mtp_vocab_plan_params & params = {}) {
    llama_mtp_vocab_plan_counts r;
    const int32_t n_vocab = st.n_vocab;
    if (n_keep <= 0 || n_vocab <= 0) {
        return r;
    }
    if (n_keep >= n_vocab) {
        r.n_sel = n_vocab;
        r.n_special = st.n_special;
        r.n_byte    = st.n_byte;
        r.n_ascii   = st.n_ascii;
        r.n_cjk     = st.n_cjk;
        r.n_other   = st.n_other;
        r.n_fixed   = st.n_special + st.n_byte;
        r.used_balanced = false;
        return r;
    }

    const int32_t weights[3] = {
        params.w_ascii > 0 ? params.w_ascii : 0,
        params.w_cjk   > 0 ? params.w_cjk   : 0,
        params.w_other > 0 ? params.w_other : 0,
    };
    const bool have_weights = (weights[0] + weights[1] + weights[2]) > 0;
    const bool use_balanced = params.balanced && have_weights && st.n_cjk > 0;

    if (!use_balanced) {
        auto below = [](const std::vector<int32_t> & ids, int32_t n) -> int32_t {
            return (int32_t) (std::lower_bound(ids.begin(), ids.end(), n) - ids.begin());
        };
        const int32_t special_below = below(st.ids_special, n_keep);
        r.n_special = st.n_special; // prefix specials + specials appended past the prefix
        r.n_byte    = below(st.ids_byte, n_keep);
        r.n_ascii   = below(st.ids_ascii, n_keep);
        r.n_cjk     = below(st.ids_cjk, n_keep);
        r.n_other   = below(st.ids_other, n_keep);
        r.n_fixed   = r.n_special + r.n_byte;
        r.n_sel     = n_keep + (st.n_special - special_below);
        r.used_balanced = false;
        return r;
    }

    int32_t budget = n_keep;
    const int32_t take_special = std::min(st.n_special, budget);
    budget -= take_special;
    const int32_t take_byte = std::min(st.n_byte, budget);
    budget -= take_byte;

    const int32_t sizes[3] = { st.n_ascii, st.n_cjk, st.n_other };
    int32_t alloc[3] = { 0, 0, 0 };
    while (budget > 0) {
        int64_t w_sum = 0;
        for (int b = 0; b < 3; ++b) {
            if (weights[b] > 0 && alloc[b] < sizes[b]) {
                w_sum += weights[b];
            }
        }
        if (w_sum <= 0) {
            break;
        }
        int32_t given = 0;
        for (int b = 0; b < 3; ++b) {
            if (weights[b] <= 0 || alloc[b] >= sizes[b]) {
                continue;
            }
            const int64_t share = (static_cast<int64_t>(budget) * weights[b]) / w_sum;
            const int32_t avail = sizes[b] - alloc[b];
            const int32_t take = std::min(avail, (int32_t) std::min<int64_t>(avail, share < 0 ? 0 : share));
            alloc[b] += take;
            given += take;
        }
        if (given == 0) {
            for (int b = 0; b < 3 && budget > 0; ++b) {
                if (weights[b] > 0 && alloc[b] < sizes[b]) {
                    alloc[b] += 1;
                    budget -= 1;
                    given += 1;
                }
            }
            continue;
        }
        budget -= given;
    }
    r.n_special = take_special;
    r.n_byte    = take_byte;
    r.n_fixed   = take_special + take_byte;
    r.n_ascii   = alloc[0];
    r.n_cjk     = alloc[1];
    r.n_other   = alloc[2];
    r.n_sel     = r.n_fixed + alloc[0] + alloc[1] + alloc[2];
    r.used_balanced = true;
    return r;
}

template <typename TokenInfoFn>
inline int32_t llama_mtp_vocab_auto_choose(
        int32_t n_vocab, int32_t n_rows, int32_t n_devices,
        TokenInfoFn && get_info,
        const llama_mtp_vocab_plan_params & params = {},
        llama_mtp_vocab_auto_stats * stats_out = nullptr) {
    llama_mtp_vocab_auto_stats stats;
    const llama_mtp_vocab_token_stats st = llama_mtp_vocab_build_token_stats(n_vocab, get_info);
    stats.total_ascii = st.n_ascii;
    stats.total_cjk   = st.n_cjk;
    stats.total_other = st.n_other;
    auto finish = [&](int32_t n) -> int32_t {
        if (stats_out) {
            *stats_out = stats;
        }
        return n;
    };
    if (st.n_vocab <= 0 || n_rows <= 1) {
        return finish(0);
    }
    if (n_devices < 1) {
        n_devices = 1;
    }
    const int32_t step = n_rows > 65536 ? 8192 : std::max(1, n_rows / 32);
    int32_t n_cand = 0;
    for (int32_t n_keep = step; n_keep < n_rows && n_cand < 64; n_keep += step, ++n_cand) {
        const llama_mtp_vocab_plan_counts c = llama_mtp_vocab_counts_for_n_keep(st, n_keep, params);
        if (c.n_sel <= 0 || n_keep >= n_rows || c.n_sel >= n_rows ||
                (int64_t) n_keep * n_devices >= n_rows ||
                (int64_t) c.n_sel * n_devices >= n_rows) {
            stats.rejected_width = true;
            continue;
        }
        bool ok = true;
        const bool have_ascii_or_cjk = st.n_ascii > 0 || st.n_cjk > 0;
        if (st.n_ascii > 0) {
            if ((int64_t) c.n_ascii * 100 < (int64_t) st.n_ascii * LLAMA_MTP_VOCAB_AUTO_ASCII_PCT) {
                ok = false;
            }
        }
        if (st.n_cjk > 0 && params.balanced && (params.w_cjk > 0)) {
            if ((int64_t) c.n_cjk * 100 < (int64_t) st.n_cjk * LLAMA_MTP_VOCAB_AUTO_CJK_PCT) {
                ok = false;
            }
        }
        if (!have_ascii_or_cjk && st.n_other > 0) {
            if ((int64_t) c.n_other * 100 < (int64_t) st.n_other * LLAMA_MTP_VOCAB_AUTO_OTHER_PCT) {
                ok = false;
            }
        }
        if (!have_ascii_or_cjk && st.n_other == 0) {
            ok = false;
        }
        if (!ok) {
            stats.rejected_coverage = true;
            continue;
        }
        stats.n_keep  = n_keep;
        stats.n_sel   = c.n_sel;
        stats.n_ascii = c.n_ascii;
        stats.n_cjk   = c.n_cjk;
        stats.n_other = c.n_other;
        stats.used_balanced = c.used_balanced;
        return finish(n_keep);
    }
    return finish(0);
}

// Model-free Release-active unit test for llama-server UTF-8 multi-byte token observation,
// partial-stop interaction, multi-byte stop-word non-leakage, termination tail flushing,
// and O(N) streaming observation cursor (tools/server/server-context.cpp + server-task.cpp).
//
// Zero GPU/HTTP runtime required. Uses Release-active CHECK() (never plain assert())
// and provides negative falsification modes that must exit non-zero (RC=1) under -DNDEBUG:
//   --legacy                  : pre-fix baseline observation drops & stop misalignment
//   --legacy-split-utf8       : emits raw invalid UTF-8 bytes during partial-stop flush
//   --legacy-early-emit       : emits incomplete UTF-8 token before stop-word resolves
//   --legacy-drop-tail             : omits pending flush when hitting n_predict / EOG / ctx limit
//   --legacy-on2                   : uses O(N^2) byte summation scan instead of prefix sums
//   --legacy-flush-split-utf8      : flush_incomplete bypasses validate_utf8 on non-tail tokens
//   --legacy-incomplete-mask-stop  : incomplete UTF-8 tail gates full stop-word search on valid prefix

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

#define CHECK_U8(cond, msg)                                                             \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "FAIL line %d: %s (%s)\n", __LINE__, #cond, (msg));    \
            ++g_fails;                                                                  \
        }                                                                               \
    } while (0)

struct tok_obs {
    int32_t     tok = -1;
    std::string raw_bytes;
    int32_t     top5_ids[5]{};
    bool        is_eog = false;
};

// Minimal valid-UTF-8 prefix length scanner (matches llama.cpp validate_utf8 behavior).
static size_t scan_valid_utf8_len(const std::string & s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t c = (uint8_t) s[i];
        size_t need = 0;
        if (c < 0x80u) {
            need = 1;
        } else if ((c & 0xE0u) == 0xC0u) {
            need = 2;
        } else if ((c & 0xF0u) == 0xE0u) {
            need = 3;
        } else if ((c & 0xF8u) == 0xF0u) {
            need = 4;
        } else {
            return i;
        }
        if (i + need > n) {
            return i;
        }
        for (size_t k = 1; k < need; ++k) {
            if (((uint8_t) s[i + k] & 0xC0u) != 0x80u) {
                return i;
            }
        }
        i += need;
    }
    return n;
}

// Simulates common_json::dump_safe() error_handler_t::replace behavior on a single SSE chunk.
static std::string json_dump_safe_utf8(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const size_t vlen = scan_valid_utf8_len(s.substr(i));
        if (vlen > 0) {
            out.append(s, i, vlen);
            i += vlen;
        } else {
            out.append("\xEF\xBF\xBD", 3); // U+FFFD replacement character
            ++i;
        }
    }
    return out;
}

// Matches llama.cpp string_find_partial_stop(text, stop).
static size_t find_partial_stop(const std::string & text, const std::string & stop) {
    if (stop.empty() || text.empty()) {
        return std::string::npos;
    }
    const size_t max_len = std::min(text.size(), stop.size() - 1);
    for (size_t len = max_len; len > 0; --len) {
        if (text.compare(text.size() - len, len, stop, 0, len) == 0) {
            return text.size() - len;
        }
    }
    return std::string::npos;
}

enum sim_stop_type {
    SIM_STOP_NONE = 0,
    SIM_STOP_WORD = 1,
    SIM_STOP_EOS  = 2,
    SIM_STOP_LIMIT_TOKEN = 3,
    SIM_STOP_LIMIT_CTX   = 4,
};

struct sim_flags {
    bool legacy                      = false;
    bool legacy_split_utf8           = false;
    bool legacy_early_emit           = false;
    bool legacy_drop_tail            = false;
    bool legacy_on2                  = false;
    bool legacy_flush_split_utf8     = false;
    bool legacy_incomplete_mask_stop = false;
};

struct obs_result {
    std::string              content;
    std::string              json_content; // concatenation after per-chunk dump_safe
    std::vector<std::string> chunk_deltas;
    std::vector<int32_t>     tokens;
    std::vector<tok_obs>     probs;
    sim_stop_type            stop_type               = SIM_STOP_NONE;
    size_t                   stop_keep_bytes         = std::string::npos;
    size_t                   stop_kept_tokens        = 0;
    size_t                   empty_delta_prob_chunks = 0;
    uint64_t                 scan_steps              = 0;
    bool                     any_invalid_utf8_chunk  = false;
};

// Simulates tools/server/server-context.cpp process_token + send_stream_observations +
// send_final_response for both stream=false and stream=true.
static obs_result simulate_server_obs(
        const std::vector<tok_obs> & sampled,
        const std::string &          stop_word,
        size_t                       legacy_stop_word_toks_len,
        bool                         stream,
        const sim_flags &            flags,
        size_t                       n_predict = 0,
        size_t                       ctx_limit_at = 0) {
    obs_result out;
    std::string          generated_text;
    std::vector<tok_obs> gen_probs;
    std::vector<size_t>  end_bytes;
    size_t               n_sent_text      = 0;
    size_t               n_sent_token_obs = 0;
    size_t               n_gen            = 0;
    sim_stop_type        stop_type        = SIM_STOP_NONE;
    bool                 has_next_token   = true;

    auto generated_tokens_within = [&](size_t max_bytes) -> size_t {
        return (size_t) (std::upper_bound(end_bytes.begin(), end_bytes.end(), max_bytes) - end_bytes.begin());
    };

    auto generated_token_bytes = [&](size_t token_count) -> size_t {
        if (flags.legacy_on2) {
            size_t bytes = 0;
            const size_t n = std::min(token_count, gen_probs.size());
            for (size_t i = 0; i < n; ++i) {
                bytes += gen_probs[i].raw_bytes.size();
                ++out.scan_steps;
            }
            return bytes;
        }
        ++out.scan_steps;
        if (token_count == 0 || end_bytes.empty()) {
            return 0;
        }
        const size_t idx = std::min(token_count, end_bytes.size()) - 1;
        return end_bytes[idx];
    };

    auto emit_chunk = [&](const std::string & delta, const tok_obs * tkn) {
        if (scan_valid_utf8_len(delta) < delta.size()) {
            out.any_invalid_utf8_chunk = true;
        }
        out.chunk_deltas.push_back(delta);
        out.content      += delta;
        out.json_content += json_dump_safe_utf8(delta);
        if (tkn != nullptr) {
            if (delta.empty()) {
                ++out.empty_delta_prob_chunks;
            }
            out.tokens.push_back(tkn->tok);
            out.probs.push_back(*tkn);
        }
    };

    auto send_stream_observations = [&](size_t n_tokens, size_t send_bytes, bool flush_incomplete) {
        const size_t n_obs = std::min(n_tokens, gen_probs.size());
        const size_t safe_send_bytes = std::min(send_bytes, generated_text.size());
        for (size_t i = n_sent_token_obs; i < n_obs; ++i) {
            const size_t token_end = generated_token_bytes(i + 1);
            const size_t target    = std::min(token_end, safe_send_bytes);
            std::string delta;
            if (target > n_sent_text) {
                const size_t avail      = target - n_sent_text;
                const bool   flush_tail = flush_incomplete &&
                    (flags.legacy_flush_split_utf8 || (i + 1 == n_obs && target == safe_send_bytes));
                const size_t emit_len   = (flush_tail || flags.legacy_split_utf8)
                    ? avail
                    : scan_valid_utf8_len(generated_text.substr(n_sent_text, avail));
                if (emit_len > 0) {
                    delta = generated_text.substr(n_sent_text, emit_len);
                    n_sent_text += emit_len;
                }
            }
            emit_chunk(delta, &gen_probs[i]);
        }
        n_sent_token_obs = std::max(n_sent_token_obs, n_obs);
        if (safe_send_bytes > n_sent_text) {
            const size_t avail = safe_send_bytes - n_sent_text;
            const size_t emit_len = (flush_incomplete || flags.legacy_split_utf8)
                ? avail
                : scan_valid_utf8_len(generated_text.substr(n_sent_text, avail));
            if (emit_len > 0) {
                std::string delta = generated_text.substr(n_sent_text, emit_len);
                n_sent_text += emit_len;
                emit_chunk(delta, nullptr);
            }
        }
    };

    for (const tok_obs & tok : sampled) {
        ++n_gen;
        generated_text += tok.raw_bytes;
        const size_t valid_len = scan_valid_utf8_len(generated_text);
        const bool incomplete  = valid_len < generated_text.size();

        if (flags.legacy) {
            if (!incomplete) {
                const size_t pos = std::min(n_sent_text, generated_text.size());
                const size_t sp  = stop_word.empty() ? std::string::npos : generated_text.find(stop_word, pos);
                bool clipped = false;
                if (sp != std::string::npos) {
                    generated_text.resize(sp);
                    stop_type = SIM_STOP_WORD;
                    clipped = true;
                }
                const size_t new_pos = std::min(n_sent_text, generated_text.size());
                const std::string delta = generated_text.substr(new_pos);
                n_sent_text += delta.size();
                gen_probs.push_back(tok);
                if (stream) {
                    emit_chunk(delta, &tok);
                }
                if (clipped) {
                    break;
                }
            }
            continue;
        }

        // Fixed path (PR-5): always retain full raw token observation + cumulative end byte.
        gen_probs.push_back(tok);
        const size_t prev_end = end_bytes.empty() ? 0 : end_bytes.back();
        end_bytes.push_back(prev_end + tok.raw_bytes.size());

        bool stop_word_clipped = false;
        const bool search_stop = flags.legacy_incomplete_mask_stop
            ? !incomplete
            : (!incomplete || valid_len > n_sent_text);
        if (search_stop) {
            const size_t pos = std::min(n_sent_text, valid_len);
            const std::string str_valid = generated_text.substr(pos, valid_len - pos);
            bool send_text = !incomplete;

            if (!str_valid.empty()) {
                const size_t sp = stop_word.empty() ? std::string::npos : str_valid.find(stop_word);
                if (sp != std::string::npos) {
                    const size_t keep_bytes = pos + sp;
                    generated_text.resize(keep_bytes);
                    out.stop_keep_bytes  = keep_bytes;
                    out.stop_kept_tokens = generated_tokens_within(keep_bytes);
                    stop_type            = SIM_STOP_WORD;
                    has_next_token       = false;
                    stop_word_clipped    = true;
                } else if (!incomplete && has_next_token && !tok.is_eog && !stop_word.empty()) {
                    send_text = (find_partial_stop(str_valid, stop_word) == std::string::npos);
                }
            }

            if (stop_word_clipped) {
                if (stream) {
                    send_stream_observations(out.stop_kept_tokens, out.stop_keep_bytes, false);
                } else {
                    n_sent_text = generated_text.size();
                }
            } else if (send_text) {
                if (stream) {
                    send_stream_observations(gen_probs.size(), generated_text.size(), false);
                } else {
                    n_sent_text = generated_text.size();
                }
            }
        }
        if (incomplete && !stop_word_clipped && flags.legacy_early_emit && stream && n_sent_token_obs + 1 == gen_probs.size()) {
            // Stage 1 defect: prematurely emitting truncated token before stop word confirms.
            emit_chunk("", &tok);
            n_sent_token_obs = gen_probs.size();
        }

        if (stop_type != SIM_STOP_WORD && ctx_limit_at > 0 && n_gen >= ctx_limit_at) {
            stop_type      = SIM_STOP_LIMIT_CTX;
            has_next_token = false;
        }
        if (n_gen > 0 && has_next_token && n_predict > 0 && n_gen >= n_predict) {
            stop_type      = SIM_STOP_LIMIT_TOKEN;
            has_next_token = false;
        }
        if (stop_type != SIM_STOP_WORD && tok.is_eog) {
            stop_type      = SIM_STOP_EOS;
            has_next_token = false;
        }
        if (!has_next_token) {
            break;
        }
    }

    // send_final_response()
    if (stream && !flags.legacy && !flags.legacy_drop_tail && stop_type != SIM_STOP_WORD &&
            (n_sent_token_obs < gen_probs.size() || n_sent_text < generated_text.size())) {
        send_stream_observations(gen_probs.size(), generated_text.size(), /*flush_incomplete=*/true);
    }

    out.stop_type = stop_type;
    if (!stream) {
        out.content      = generated_text;
        out.json_content = json_dump_safe_utf8(generated_text);
        for (const tok_obs & t : gen_probs) {
            out.tokens.push_back(t.tok);
            out.probs.push_back(t);
        }
        if (flags.legacy && stop_type == SIM_STOP_WORD) {
            const size_t pop = std::min(out.probs.size(), legacy_stop_word_toks_len);
            out.probs.resize(out.probs.size() - pop);
        } else if (!flags.legacy && stop_type == SIM_STOP_WORD) {
            out.tokens.resize(std::min(out.tokens.size(), out.stop_kept_tokens));
            out.probs.resize(std::min(out.probs.size(), out.stop_kept_tokens));
        }
    }
    return out;
}

static tok_obs make_tok(int32_t id, const char * bytes, size_t len, bool is_eog = false) {
    tok_obs t;
    t.tok = id;
    t.raw_bytes.assign(bytes, len);
    t.is_eog = is_eog;
    for (int i = 0; i < 5; ++i) {
        t.top5_ids[i] = id + i;
    }
    return t;
}

static void verify_pair_aligned(const char * label, const obs_result & ns, const obs_result & st) {
    CHECK_U8(ns.content == st.content, label);
    CHECK_U8(ns.json_content == st.json_content, label);
    CHECK_U8(ns.tokens == st.tokens, label);
    CHECK_U8(ns.probs.size() == st.probs.size(), label);
    CHECK_U8(ns.tokens.size() == ns.probs.size(), label);
    const size_t n = std::min(ns.probs.size(), st.probs.size());
    for (size_t i = 0; i < n; ++i) {
        CHECK_U8(ns.probs[i].tok == st.probs[i].tok, "prob token id parity");
        CHECK_U8(ns.probs[i].raw_bytes == st.probs[i].raw_bytes, "prob raw bytes parity");
        CHECK_U8(std::memcmp(ns.probs[i].top5_ids, st.probs[i].top5_ids, sizeof(ns.probs[i].top5_ids)) == 0,
                 "top5 parity");
    }
}

} // namespace

int main(int argc, char ** argv) {
    sim_flags flags{};
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--legacy") == 0) {
            flags.legacy = true;
        } else if (std::strcmp(argv[i], "--legacy-split-utf8") == 0) {
            flags.legacy_split_utf8 = true;
        } else if (std::strcmp(argv[i], "--legacy-early-emit") == 0) {
            flags.legacy_early_emit = true;
        } else if (std::strcmp(argv[i], "--legacy-drop-tail") == 0) {
            flags.legacy_drop_tail = true;
        } else if (std::strcmp(argv[i], "--legacy-on2") == 0) {
            flags.legacy_on2 = true;
        } else if (std::strcmp(argv[i], "--legacy-flush-split-utf8") == 0) {
            flags.legacy_flush_split_utf8 = true;
        } else if (std::strcmp(argv[i], "--legacy-incomplete-mask-stop") == 0) {
            flags.legacy_incomplete_mask_stop = true;
        }
    }

    // Case 1: Split multi-byte UTF-8 (Chinese 3-byte, emoji 4-byte, and #657 529/544 33267/118 pattern).
    {
        const uint8_t zh_a[] = { 0xE4u, 0xBDu };
        const uint8_t zh_b[] = { 0xA0u };
        const uint8_t em_a[] = { 0xF0u, 0x9Fu };
        const uint8_t em_b[] = { 0x9Au, 0x80u };
        const uint8_t s529[] = { 0x20u, 0xE2u, 0x9Fu };
        const uint8_t s530[] = { 0xBAu };

        std::vector<tok_obs> seq = {
            make_tok(10, "ok ", 3),
            make_tok(11, reinterpret_cast<const char *>(zh_a), sizeof(zh_a)),
            make_tok(12, reinterpret_cast<const char *>(zh_b), sizeof(zh_b)),
            make_tok(13, reinterpret_cast<const char *>(em_a), sizeof(em_a)),
            make_tok(14, reinterpret_cast<const char *>(em_b), sizeof(em_b)),
            make_tok(33267, reinterpret_cast<const char *>(s529), sizeof(s529)),
            make_tok(118, reinterpret_cast<const char *>(s530), sizeof(s530)),
        };

        const obs_result ns = simulate_server_obs(seq, "", 0, false, flags);
        const obs_result st = simulate_server_obs(seq, "", 0, true,  flags);
        verify_pair_aligned("utf8_split_pair", ns, st);
        CHECK_U8(!st.any_invalid_utf8_chunk, "case1: zero invalid UTF-8 bytes in SSE chunks");
        CHECK_U8(ns.tokens.size() == seq.size(), "all 7 UTF-8 tokens retained in non-stream");
        CHECK_U8(st.empty_delta_prob_chunks == 2u,
                 "2 pure-incomplete UTF-8 lead chunks emit empty delta with logprobs (s529 emits valid prefix space)");
        if (st.chunk_deltas.size() == seq.size()) {
            CHECK_U8(st.chunk_deltas[5] == " ", "token 33267 emits only its valid UTF-8 space prefix");
            CHECK_U8(st.chunk_deltas[6] == std::string("\xE2\x9F\xBA", 3),
                     "token 118 emits the completed U+27FA code point");
        }
        if (ns.probs.size() == seq.size()) {
            CHECK_U8(ns.probs[5].tok == 33267 && ns.probs[5].raw_bytes.size() == 3u,
                     "token 33267 keeps its exact 3 bytes");
            CHECK_U8(ns.probs[6].tok == 118 && ns.probs[6].raw_bytes.size() == 1u,
                     "token 118 keeps its exact 1 byte");
        }
    }

    // Case 2: Stop word landing strictly on a token boundary ("hello world" stop="world").
    {
        std::vector<tok_obs> seq = {
            make_tok(1, "hello", 5),
            make_tok(2, " ", 1),
            make_tok(3, "world", 5),
            make_tok(4, "!", 1),
        };
        const obs_result ns = simulate_server_obs(seq, "world", 1, false, flags);
        const obs_result st = simulate_server_obs(seq, "world", 1, true,  flags);
        verify_pair_aligned("stop_boundary_pair", ns, st);
        CHECK_U8(ns.content == "hello ", "retained text ends at stop boundary");
        CHECK_U8(ns.tokens.size() == 2u && ns.probs.size() == 2u, "only complete tokens before stop retained");
    }

    // Case 3: Stop word landing INSIDE a token.
    {
        std::vector<tok_obs> seq = {
            make_tok(100, "O(n) ", 5),
            make_tok(101, "time complexity", 15),
            make_tok(102, " is fast", 8),
        };
        const obs_result ns = simulate_server_obs(seq, "complexity", 2, false, flags);
        const obs_result st = simulate_server_obs(seq, "complexity", 2, true,  flags);
        verify_pair_aligned("stop_interior_pair", ns, st);
        CHECK_U8(ns.content == "O(n) time ", "retained prefix bytes match exact stop position");
        CHECK_U8(ns.tokens.size() == 1u && ns.tokens[0] == 100, "crossing token not fabricated");
        CHECK_U8(st.tokens.size() == 1u && st.probs.size() == 1u, "stream excludes crossing token");
    }

    // Case 4: Multi-token stop word preceded by incomplete UTF-8 char.
    {
        const uint8_t zh_a[] = { 0xE4u, 0xB8u };
        const uint8_t zh_b[] = { 0xADu };
        std::vector<tok_obs> seq = {
            make_tok(20, reinterpret_cast<const char *>(zh_a), sizeof(zh_a)),
            make_tok(21, reinterpret_cast<const char *>(zh_b), sizeof(zh_b)),
            make_tok(22, " END!", 5),
        };
        const obs_result ns = simulate_server_obs(seq, "END", 1, false, flags);
        const obs_result st = simulate_server_obs(seq, "END", 1, true,  flags);
        verify_pair_aligned("utf8_plus_stop_pair", ns, st);
        CHECK_U8(!st.any_invalid_utf8_chunk, "case4: zero invalid UTF-8 bytes in SSE chunks");
        CHECK_U8(ns.content == std::string("\xE4\xB8\xAD ", 4), "complete UTF-8 char + prefix retained");
        CHECK_U8(ns.tokens.size() == 2u && ns.tokens[0] == 20 && ns.tokens[1] == 21,
                 "both UTF-8 tokens retained, crossing stop token excluded");
    }

    // Case 5 (Stage 2 P1): partial stop "STOP" adjacent to split UTF-8 [53], [E2 9F], [BA].
    {
        const uint8_t iff_a[] = { 0xE2u, 0x9Fu };
        const uint8_t iff_b[] = { 0xBAu };
        std::vector<tok_obs> seq = {
            make_tok(50, "S", 1),
            make_tok(51, reinterpret_cast<const char *>(iff_a), sizeof(iff_a)),
            make_tok(52, reinterpret_cast<const char *>(iff_b), sizeof(iff_b)),
        };
        const obs_result ns = simulate_server_obs(seq, "STOP", 1, false, flags);
        const obs_result st = simulate_server_obs(seq, "STOP", 1, true,  flags);
        verify_pair_aligned("partial_stop_split_utf8", ns, st);
        CHECK_U8(!st.any_invalid_utf8_chunk, "partial stop + split UTF-8 emits zero invalid UTF-8 chunks");
        CHECK_U8(st.json_content == std::string("S\xE2\x9F\xBA", 4),
                 "partial stop + split UTF-8 produces exact text with zero U+FFFD");
        CHECK_U8(st.empty_delta_prob_chunks == 1u, "split lead token emits empty delta with token/prob");
    }

    // Case 6 (Stage 2 P2 #1): multi-byte stop word U+27FA at byte 0 and after visible prefix.
    {
        const uint8_t iff_a[] = { 0xE2u, 0x9Fu };
        const uint8_t iff_b[] = { 0xBAu };
        const std::string stop_iff("\xE2\x9F\xBA", 3);
        std::vector<tok_obs> seq_b0 = {
            make_tok(60, reinterpret_cast<const char *>(iff_a), sizeof(iff_a)),
            make_tok(61, reinterpret_cast<const char *>(iff_b), sizeof(iff_b)),
        };
        const obs_result ns0 = simulate_server_obs(seq_b0, stop_iff, 1, false, flags);
        const obs_result st0 = simulate_server_obs(seq_b0, stop_iff, 1, true,  flags);
        verify_pair_aligned("mb_stop_byte0", ns0, st0);
        CHECK_U8(ns0.tokens.empty() && st0.tokens.empty() && st0.probs.empty(),
                 "multi-byte stop at byte 0 leaks zero tokens or probs");

        std::vector<tok_obs> seq_pref = {
            make_tok(62, "hi", 2),
            make_tok(63, reinterpret_cast<const char *>(iff_a), sizeof(iff_a)),
            make_tok(64, reinterpret_cast<const char *>(iff_b), sizeof(iff_b)),
        };
        const obs_result nsp = simulate_server_obs(seq_pref, stop_iff, 1, false, flags);
        const obs_result stp = simulate_server_obs(seq_pref, stop_iff, 1, true,  flags);
        verify_pair_aligned("mb_stop_with_prefix", nsp, stp);
        CHECK_U8(nsp.content == "hi" && stp.tokens.size() == 1u && stp.tokens[0] == 62,
                 "multi-byte stop with prefix retains only prefix token");
    }

    // Case 7 (Stage 2 P2 #2): partial stop held back at n_predict / EOG / ctx limit, plus
    // STOP_TYPE_WORD preservation when EOG or ctx limit occurs on the exact same token.
    {
        std::vector<tok_obs> seq_s = { make_tok(70, "S", 1) };
        const obs_result ns_bud = simulate_server_obs(seq_s, "STOP", 1, false, flags, /*n_predict=*/1);
        const obs_result st_bud = simulate_server_obs(seq_s, "STOP", 1, true,  flags, /*n_predict=*/1);
        verify_pair_aligned("partial_stop_budget_flush", ns_bud, st_bud);
        CHECK_U8(st_bud.content == "S" && st_bud.tokens.size() == 1u, "partial stop flushed at n_predict");

        std::vector<tok_obs> seq_eog = { make_tok(71, "S", 1, /*is_eog=*/true) };
        const obs_result ns_eog = simulate_server_obs(seq_eog, "STOP", 1, false, flags);
        const obs_result st_eog = simulate_server_obs(seq_eog, "STOP", 1, true,  flags);
        verify_pair_aligned("partial_stop_eog_flush", ns_eog, st_eog);
        CHECK_U8(st_eog.content == "S" && st_eog.tokens.size() == 1u, "partial stop flushed at EOG");

        const obs_result ns_ctx = simulate_server_obs(seq_s, "STOP", 1, false, flags, 0, /*ctx_limit_at=*/1);
        const obs_result st_ctx = simulate_server_obs(seq_s, "STOP", 1, true,  flags, 0, /*ctx_limit_at=*/1);
        verify_pair_aligned("partial_stop_ctx_flush", ns_ctx, st_ctx);
        CHECK_U8(st_ctx.content == "S" && st_ctx.tokens.size() == 1u, "partial stop flushed at ctx limit");

        // Full stop word on same token as EOG / ctx limit must preserve STOP_TYPE_WORD.
        std::vector<tok_obs> seq_word_eog = {
            make_tok(72, "ok ", 3),
            make_tok(73, "STOP", 4, /*is_eog=*/true),
        };
        const obs_result ns_we = simulate_server_obs(seq_word_eog, "STOP", 1, false, flags);
        const obs_result st_we = simulate_server_obs(seq_word_eog, "STOP", 1, true,  flags);
        verify_pair_aligned("stop_word_plus_eog", ns_we, st_we);
        CHECK_U8(ns_we.stop_type == SIM_STOP_WORD && st_we.stop_type == SIM_STOP_WORD,
                 "STOP_TYPE_WORD preserved against EOG overwrite");
        CHECK_U8(ns_we.tokens.size() == 1u && st_we.tokens.size() == 1u, "crossing STOP+EOG excluded");

        const obs_result ns_wc = simulate_server_obs(seq_word_eog, "STOP", 1, false, flags, 0, /*ctx_limit_at=*/2);
        const obs_result st_wc = simulate_server_obs(seq_word_eog, "STOP", 1, true,  flags, 0, /*ctx_limit_at=*/2);
        verify_pair_aligned("stop_word_plus_ctx", ns_wc, st_wc);
        CHECK_U8(ns_wc.stop_type == SIM_STOP_WORD && st_wc.stop_type == SIM_STOP_WORD,
                 "STOP_TYPE_WORD preserved against ctx limit overwrite");
    }

    // Case 8: Incomplete UTF-8 bytes at n_predict budget limit flush identically in stream vs non-stream.
    {
        const uint8_t iff_a[] = { 0xE2u, 0x9Fu };
        std::vector<tok_obs> seq_inc = {
            make_tok(80, "A", 1),
            make_tok(81, reinterpret_cast<const char *>(iff_a), sizeof(iff_a)),
        };
        const obs_result ns_inc = simulate_server_obs(seq_inc, "", 0, false, flags, /*n_predict=*/2);
        const obs_result st_inc = simulate_server_obs(seq_inc, "", 0, true,  flags, /*n_predict=*/2);
        verify_pair_aligned("incomplete_utf8_budget_eof", ns_inc, st_inc);
        CHECK_U8(st_inc.tokens.size() == 2u && st_inc.probs.size() == 2u,
                 "incomplete trailing UTF-8 token flushed on budget EOF");
    }

    // Case 9 (Stage 2 P2 #3): 100,000-token stream linear step-count guard (O(N), not O(N^2)).
    {
        const size_t n_long = flags.legacy_on2 ? 1000u : 100000u;
        std::vector<tok_obs> long_seq;
        long_seq.reserve(n_long);
        for (size_t i = 0; i < n_long; ++i) {
            long_seq.push_back(make_tok((int32_t) (i & 0x7FFF), "a", 1));
        }
        const obs_result st_long = simulate_server_obs(long_seq, "", 0, true, flags);
        CHECK_U8(st_long.tokens.size() == n_long, "long stream emits all tokens");
        CHECK_U8(st_long.scan_steps <= 2ull * (uint64_t) n_long,
                 "streaming observation cursor must be O(N) total scan steps");
    }

    // Case 10 (Stage 4 P1): flush_incomplete must not split already-complete UTF-8 code
    // points across non-tail tokens (stop=["U+27FA X"], [E2 9F], [BA], [E2], n_predict=3).
    {
        const uint8_t t0[] = { 0xE2u, 0x9Fu };
        const uint8_t t1[] = { 0xBAu };
        const uint8_t t2[] = { 0xE2u };
        const std::string stop_iff_x("\xE2\x9F\xBAX", 4);
        std::vector<tok_obs> seq = {
            make_tok(1001, reinterpret_cast<const char *>(t0), sizeof(t0)),
            make_tok(1002, reinterpret_cast<const char *>(t1), sizeof(t1)),
            make_tok(1003, reinterpret_cast<const char *>(t2), sizeof(t2)),
        };
        const obs_result ns = simulate_server_obs(seq, stop_iff_x, 1, false, flags, /*n_predict=*/3);
        const obs_result st = simulate_server_obs(seq, stop_iff_x, 1, true,  flags, /*n_predict=*/3);
        verify_pair_aligned("flush_incomplete_preserves_complete_utf8", ns, st);
        CHECK_U8(st.stop_type == SIM_STOP_LIMIT_TOKEN && ns.stop_type == SIM_STOP_LIMIT_TOKEN,
                 "case10: stops by token budget limit");
        CHECK_U8(st.json_content == std::string("\xE2\x9F\xBA\xEF\xBF\xBD", 6),
                 "case10: preserves completed U+27FA and replaces only trailing incomplete byte");
        CHECK_U8(ns.json_content == std::string("\xE2\x9F\xBA\xEF\xBF\xBD", 6),
                 "case10: non-stream matches U+27FA + U+FFFD");
        CHECK_U8(st.tokens.size() == 3u && st.probs.size() == 3u,
                 "case10: all 3 token observations retained");
        if (st.chunk_deltas.size() == 3u) {
            CHECK_U8(st.chunk_deltas[0].empty(), "case10: token 0 defers incomplete lead bytes");
            CHECK_U8(st.chunk_deltas[1] == std::string("\xE2\x9F\xBA", 3),
                     "case10: token 1 emits completed U+27FA intact");
            CHECK_U8(st.chunk_deltas[2] == std::string("\xE2", 1),
                     "case10: tail token flushes only remaining incomplete byte");
        }
    }

    // Case 11 (Stage 4 P2): incomplete UTF-8 tail bytes must not mask a complete stop word
    // in the preceding valid UTF-8 prefix.
    {
        // 11a: s529 shape [20 E2 9F] with stop=[" "], n_predict=1.
        const uint8_t s529[] = { 0x20u, 0xE2u, 0x9Fu };
        std::vector<tok_obs> seq_sp = {
            make_tok(33267, reinterpret_cast<const char *>(s529), sizeof(s529)),
        };
        const obs_result ns_sp = simulate_server_obs(seq_sp, " ", 1, false, flags, /*n_predict=*/1);
        const obs_result st_sp = simulate_server_obs(seq_sp, " ", 1, true,  flags, /*n_predict=*/1);
        verify_pair_aligned("incomplete_tail_masks_space_stop", ns_sp, st_sp);
        CHECK_U8(ns_sp.stop_type == SIM_STOP_WORD && st_sp.stop_type == SIM_STOP_WORD,
                 "case11a: space stop detected despite incomplete tail");
        CHECK_U8(ns_sp.content.empty() && st_sp.content.empty(),
                 "case11a: zero text leaked before space stop");
        CHECK_U8(ns_sp.tokens.empty() && st_sp.tokens.empty() &&
                 ns_sp.probs.empty() && st_sp.probs.empty(),
                 "case11a: zero tokens or probs leaked on masked space stop");

        // 11b: cross-token multi-byte stop [E2 9F] + [BA E2] with stop=["U+27FA"], n_predict=2.
        const uint8_t mb_a[] = { 0xE2u, 0x9Fu };
        const uint8_t mb_b[] = { 0xBAu, 0xE2u };
        const std::string stop_iff("\xE2\x9F\xBA", 3);
        std::vector<tok_obs> seq_mb = {
            make_tok(1101, reinterpret_cast<const char *>(mb_a), sizeof(mb_a)),
            make_tok(1102, reinterpret_cast<const char *>(mb_b), sizeof(mb_b)),
        };
        const obs_result ns_mb = simulate_server_obs(seq_mb, stop_iff, 1, false, flags, /*n_predict=*/2);
        const obs_result st_mb = simulate_server_obs(seq_mb, stop_iff, 1, true,  flags, /*n_predict=*/2);
        verify_pair_aligned("incomplete_tail_masks_mb_stop", ns_mb, st_mb);
        CHECK_U8(ns_mb.stop_type == SIM_STOP_WORD && st_mb.stop_type == SIM_STOP_WORD,
                 "case11b: multi-byte stop detected despite incomplete tail");
        CHECK_U8(ns_mb.content.empty() && st_mb.content.empty(),
                 "case11b: zero text leaked before multi-byte stop");
        CHECK_U8(ns_mb.tokens.empty() && st_mb.tokens.empty() &&
                 ns_mb.probs.empty() && st_mb.probs.empty(),
                 "case11b: zero tokens or probs leaked on masked multi-byte stop");

        // 11c: visible prefix followed by [20 E2 9F] with stop=[" "], n_predict=2.
        std::vector<tok_obs> seq_pref = {
            make_tok(1103, "ok", 2),
            make_tok(33267, reinterpret_cast<const char *>(s529), sizeof(s529)),
        };
        const obs_result ns_pf = simulate_server_obs(seq_pref, " ", 1, false, flags, /*n_predict=*/2);
        const obs_result st_pf = simulate_server_obs(seq_pref, " ", 1, true,  flags, /*n_predict=*/2);
        verify_pair_aligned("incomplete_tail_masks_stop_with_prefix", ns_pf, st_pf);
        CHECK_U8(ns_pf.stop_type == SIM_STOP_WORD && st_pf.stop_type == SIM_STOP_WORD,
                 "case11c: space stop with prefix preserved as STOP_TYPE_WORD");
        CHECK_U8(ns_pf.content == "ok" && st_pf.content == "ok",
                 "case11c: only visible prefix retained");
        CHECK_U8(ns_pf.tokens.size() == 1u && ns_pf.tokens[0] == 1103 &&
                 st_pf.tokens.size() == 1u && st_pf.probs.size() == 1u,
                 "case11c: only prefix token/prob retained");
    }

    std::printf("SERVER_UTF8_TOKEN_OBS checks=%d fails=%d legacy=%d split=%d early=%d drop=%d on2=%d flush_split=%d mask_stop=%d\n",
                g_checks, g_fails,
                flags.legacy ? 1 : 0,
                flags.legacy_split_utf8 ? 1 : 0,
                flags.legacy_early_emit ? 1 : 0,
                flags.legacy_drop_tail ? 1 : 0,
                flags.legacy_on2 ? 1 : 0,
                flags.legacy_flush_split_utf8 ? 1 : 0,
                flags.legacy_incomplete_mask_stop ? 1 : 0);
    return g_fails == 0 ? 0 : 1;
}

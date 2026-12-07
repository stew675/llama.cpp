// W = 1..8 logits purity probe -- the delivery's §11 promotion gate item 1
// ("`W = 1..8` logits matrix with GGML_CUDA_MMB=1 == off").
//
// Method (adapted from archive/work/strix-halo/issue25/logits-width.cpp): feed an
// identical prefix as ONE prefill batch, then decode a W-token batch
// [t_P .. t_{P+W-1}].  Row j of that batch sees exactly the same context for every
// W (the tokens before it and its own position are identical), so its logits must
// not depend on W.  Any difference is a verify-batch width dependence, isolated
// from MTP/spec logic.
//
// Two things are checked:
//   1. width purity  -- row 0 must hash the same for every W, and every row shared
//      with the widest batch (W=8) must match it bit for bit.
//   2. MMB on == off -- run the probe twice, with GGML_CUDA_MMB=0 and =1, and diff
//      the per-W hashes.  MMB is gated T >= 512 and the band is W <= 8, so MMB
//      must never be reachable here; this is the demonstration of that claim.
//
// Usage:
//   test-logits-width-probe model.gguf text.txt [P=256] [ubatch=512]
// P >= 4096 is required to cover the RDNA4 band's 64-column block (query widths 5..8, issue #224).
// Env: RS=0|from_w|<n>  pins llama_context_params.n_rs_seq (default 0 = plain decode)
//      FA=0|1|auto     (default auto)
//      KV=f16|bf16|q8_0|q4_0|... (default f16)
//      KVV=q4_0|q5_0|q5_1 the V cache type when it differs from KV (the mixed pairs: KV=q8_0)
// Exit: 0 all rows bit-identical across widths, 2 otherwise.

#include "llama.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <string>
#include <vector>

static uint64_t fnv1a(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static ggml_type kv_from_env(const char * name = "KV", ggml_type dflt = GGML_TYPE_F16) {
    const char * s = getenv(name);
    if (!s) return dflt;
    if (!strcmp(s, "f16"))   return GGML_TYPE_F16;
    if (!strcmp(s, "bf16"))  return GGML_TYPE_BF16;
    if (!strcmp(s, "q8_0"))  return GGML_TYPE_Q8_0;
    if (!strcmp(s, "q4_0"))  return GGML_TYPE_Q4_0;
    if (!strcmp(s, "q4_1"))  return GGML_TYPE_Q4_1;
    if (!strcmp(s, "q5_0"))  return GGML_TYPE_Q5_0;
    if (!strcmp(s, "q5_1"))  return GGML_TYPE_Q5_1;
    if (!strcmp(s, "iq4_nl"))return GGML_TYPE_IQ4_NL;
    fprintf(stderr, "unknown %s=%s\n", name, s);
    exit(1);
}

static constexpr int NW = 8;   // widths 1..8

typedef void (*llama_log_cb)(ggml_log_level, const char *, void *);
static void quiet_log(ggml_log_level, const char *, void *) {}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.gguf text.txt [P=256] [ubatch=512]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * text_path  = argv[2];
    const int P      = argc > 3 ? atoi(argv[3]) : 256;
    const int ubatch = argc > 4 ? atoi(argv[4]) : 512;

    // this fork logs every tensor load at INFO; keep the probe's own output parseable
    llama_log_set(quiet_log, nullptr);

    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    // wip/moe-verify-fusions: optional host-expert offload (`NCMOE=N` = the first N layers' experts on
    // the CPU, `NCMOE=0` = every expert on the CPU), so the probe can exercise the `-ncmoe` cache-band
    // routed-expert path (all-GPU is already covered by the default).
    {
        static std::list<std::string> ov_strs;
        static std::vector<llama_model_tensor_buft_override> ov;
        const char * ncmoe_env = getenv("NCMOE");
        const int n_cpu_moe = ncmoe_env ? atoi(ncmoe_env) : -1;
        if (n_cpu_moe == 0) {
            ov.push_back({ "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() });
            ov.push_back({ nullptr, nullptr });
            mp.tensor_buft_overrides = ov.data();
        } else if (n_cpu_moe > 0) {
            for (int i = 0; i < n_cpu_moe; ++i) {
                ov_strs.push_back("blk\\." + std::to_string(i) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
                ov.push_back({ ov_strs.back().c_str(), ggml_backend_cpu_buffer_type() });
            }
            ov.push_back({ nullptr, nullptr });
            mp.tensor_buft_overrides = ov.data();
        }
    }
    // wip/moe-verify-fusions: split-mode control, so the `-sm tensor` multi-device split path (the
    // per-op upload/gather/pruning machinery) can be probed instead of the default layer split.
    if (const char * sp = getenv("SPLIT")) {
        if (!strcmp(sp, "tensor")) mp.split_mode = LLAMA_SPLIT_MODE_TENSOR;
        else if (!strcmp(sp, "row")) mp.split_mode = LLAMA_SPLIT_MODE_ROW;
        else if (!strcmp(sp, "layer")) mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    }
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    // wip/moe-verify-fusions: optionally arm the expert cache exactly like common.cpp does, so the
    // cache-band routed-expert path is exercised (the bare probe otherwise only streams host experts).
    if (getenv("CACHE") != nullptr && atoi(getenv("CACHE")) != 0) {
        const char * am = getenv("AUX_MIB");
        llama_model_moe_cache_preflight(model, (size_t) (am ? atoll(am) : 4096) * 1024 * 1024);
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::string text;
    { FILE * f = fopen(text_path, "rb"); if (!f) { perror("text"); return 1; }
      char buf[65536]; size_t r; while ((r = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, r); fclose(f); }

    // Size the token buffer from the tokenizer (llama_tokenize returns the required count, negated, when
    // the buffer is too small) rather than from a fixed 8192: a probe whose prompt is a long corpus has to
    // be runnable, and the shipped in-domain KLD corpora are 25k+ tokens -- the natural prompt for an arm
    // is often the model's own corpus.  A too-small buffer used to fail with `tokenize failed (need N)`.
    const int n_needed = -llama_tokenize(vocab, text.data(), (int) text.size(), nullptr, 0, false, false);
    std::vector<llama_token> toks((size_t) (n_needed > 0 ? n_needed : 1) + 8);
    int n = llama_tokenize(vocab, text.data(), (int) text.size(), toks.data(), (int) toks.size(), false, false);
    if (n < 0) { fprintf(stderr, "tokenize failed (need %d)\n", -n); return 1; }
    if (n < P + NW) { fprintf(stderr, "text too short: %d tokens, need %d\n", n, P + NW); return 1; }

    const int n_vocab = llama_vocab_n_tokens(vocab);
    const ggml_type kv_type = kv_from_env();
    printf("tokens=%d P=%d ubatch=%d widths=1..%d KV=%s split=%s ncmoe=%s\n", n, P, ubatch, NW,
           ggml_type_name(kv_type),
           mp.split_mode == LLAMA_SPLIT_MODE_TENSOR ? "tensor" : mp.split_mode == LLAMA_SPLIT_MODE_ROW ? "row" : "layer",
           getenv("NCMOE") ? getenv("NCMOE") : "-");

    // One width-purity arm at prefix length P_arm: prefill P_arm tokens as ONE batch, then decode a
    // W-token batch, and require every row shared with the widest batch (W=8) to match it bit for bit.
    //
    // TWO prefix lengths are run.  A flat P is not enough: at the FA op `K->ne[1]` is the KV cache's
    // PADDED USED extent (`GGML_PAD(used, 256)`), the decode batch is applied BEFORE that extent is
    // computed, so a W-row batch sees `pad(P_arm + W)`.  If P_arm sits just below a 256-cell multiple,
    // W=1 lands on the lower extent and W=8 on the upper one -- the pass that used to be missed.  The
    // launcher's KV split for the decode/verify band must be run-constant, not a function of that
    // extent (issue #330: the efficiency search picked a different parallel_blocks at the boundary,
    // which re-grouped real KV iterations and moved the last bits, up to maxdiff 0.23).
    const auto run_arm = [&](const int P_arm, const char * label) -> int {
        std::vector<std::vector<float>> rows[NW];

        for (int W = 1; W <= NW; ++W) {
            llama_context_params cp = llama_context_default_params();
            // n_batch is the max tokens per llama_decode call (the whole prefill batch),
            // n_ubatch the max per micro-batch -- they are NOT the same knob.
            // n_ctx must hold the P-token prefill plus the W-row decode.  It also decides whether the RDNA4
            // band's 64-column block (query widths 5..8) is reachable at all: the launcher's gate is
            // K->ne[1] >= 4096 and K->ne[1] is the context's USED length, so a width-purity run must pass
            // P >= 4096 (issue #224: the P=256 run never reached that block, so the gate could not see the
            // 8-warp row that broke width purity; a P=4096 run fails on it).
            cp.n_ctx = P_arm + NW + 8; cp.n_batch = P_arm > ubatch ? P_arm : ubatch; cp.n_ubatch = ubatch; cp.n_seq_max = 1;
            if (const char * q = getenv("NSEQ")) cp.n_seq_max = (uint32_t) atoi(q);
            // Replicate the MTP verify-batch recurrent-state snapshot count: common sets
            // n_rs_seq = draft.n_max, so a W-token batch with n_max = W-1 uses n_rs_seq = W-1.
            {
                const char * rs = getenv("RS");
                cp.n_rs_seq = (rs == nullptr) ? 0u
                            : (strcmp(rs, "from_w") == 0) ? (uint32_t) (W - 1)
                            : (uint32_t) atoi(rs);
            }
            {
                const char * fa = getenv("FA");
                cp.flash_attn_type = (fa && (!strcmp(fa, "0") || !strcmp(fa, "off"))) ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                    : (fa && (!strcmp(fa, "1") || !strcmp(fa, "on")))  ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                    : LLAMA_FLASH_ATTN_TYPE_AUTO;
            }
            cp.type_k = kv_type; cp.type_v = kv_from_env("KVV", kv_type);
            llama_context * ctx = llama_init_from_model(model, cp);
            if (!ctx) { fprintf(stderr, "ctx init failed (arm=%s W=%d)\n", label, W); return 1; }

            // the ext batch grows to what is added (no pre-size): prefill P_arm tokens with no logits, then the
            // W tokens of the probe width, each asking for logits
            llama_batch_ext * b = llama_batch_ext_init(ctx);
            for (int i = 0; i < P_arm; ++i) {
                const int32_t idx = llama_batch_ext_add_token(b, 0, toks[i]);
                const llama_pos pos = i;
                llama_batch_ext_set_pos(b, idx, &pos);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "prefill decode failed (arm=%s W=%d)\n", label, W); return 1; }

            llama_batch_ext_clear(b);
            for (int j = 0; j < W; ++j) {
                const int32_t idx = llama_batch_ext_add_token(b, 0, toks[P_arm + j]);
                const llama_pos pos = P_arm + j;
                llama_batch_ext_set_pos(b, idx, &pos);
                llama_batch_ext_set_output_logits(b, idx, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "batch decode failed (arm=%s W=%d)\n", label, W); return 1; }

            for (int j = 0; j < W; ++j) {
                const float * l = llama_get_logits_ith(ctx, j);
                if (!l) { fprintf(stderr, "no logits for row %d (arm=%s W=%d)\n", j, label, W); return 1; }
                rows[W - 1].push_back(std::vector<float>(l, l + n_vocab));
            }
            llama_batch_ext_free(b);
            llama_free(ctx);
        }

        // width purity: every row shared with the widest batch (W=8) must match it
        int bad = 0;
        float worst = 0.0f;
        for (int W = 1; W <= NW; ++W) {
            float wmax = 0.0f;
            for (int j = 0; j < W; ++j) {
                const std::vector<float> & a = rows[W - 1][j];
                const std::vector<float> & b = rows[NW - 1][j];
                for (size_t k = 0; k < a.size(); ++k) {
                    const float d = std::fabs(a[k] - b[k]);
                    if (d > wmax) { wmax = d; }
                }
            }
            if (wmax != 0.0f) bad++;
            if (wmax > worst) worst = wmax;
            // hash the float bytes of every row, not the std::vector objects
            uint64_t h = 1469598103934665603ULL;
            for (int j = 0; j < W; ++j) h ^= fnv1a(rows[W - 1][j].data(), (size_t) n_vocab * sizeof(float));
            printf("arm=%s P=%d W=%d rows=%d hash=%016llx maxdiff_vs_W8=%.6g%s\n",
                   label, P_arm, W, W, (unsigned long long) h, wmax, wmax == 0.0f ? "" : "   <-- DIFFERS");
        }
        printf("arm=%s P=%d row0_row1_hashes: ", label, P_arm);
        for (int W = 1; W <= NW; ++W) {
            uint64_t h0 = fnv1a(rows[W - 1][0].data(), (size_t) n_vocab * sizeof(float));
            uint64_t h1 = W >= 2 ? fnv1a(rows[W - 1][1].data(), (size_t) n_vocab * sizeof(float)) : 0;
            printf("%d:%016llx/%016llx ", W, (unsigned long long) h0, (unsigned long long) h1);
        }
        printf("\narm=%s width_purity=%s (worst maxdiff %.6g)\n", label, bad ? "FAIL" : "PASS", worst);
        return bad;
    };

    int n_bad_arms = 0;

    // arm 1: the requested prefix
    n_bad_arms += run_arm(P, "flat") != 0;

    // arm 2: the first prefix just below the next 256-cell multiple, so the W=1 decode batch lands on
    // the lower padded KV extent and W=8 on the upper one (P_b + 1 <= 256k < P_b + NW).
    const int P_b = 256*(P/256 + 1) - NW/2;
    if (P_b != P && P_b + NW <= n) {
        n_bad_arms += run_arm(P_b, "boundary") != 0;
    } else {
        printf("arm=boundary skipped: P_b=%d (P=%d, tokens=%d; need P_b != P and P_b + %d <= tokens)\n",
               P_b, P, n, NW);
    }

    printf("\nwidth_purity=%s\n", n_bad_arms ? "FAIL" : "PASS");

    llama_model_free(model);
    llama_backend_free();
    return n_bad_arms ? 2 : 0;
}

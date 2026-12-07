// QSA derived-visibility multi-sequence purity probe (issue #445).
//
// The QSA sparse attention can derive a cell's visibility from two compact keys instead of reading the
// packed kq mask: a cell carries `cell_vis[cell]` and a query token carries `q_vis[token]`, and the cell is
// visible iff `0 <= cell_vis[cell] <= q_vis[token]` (the mask's own predicate, without its causal clause).
// The two forms are a DROP-IN EQUIVALENCE: the mask holds exactly 0.0h for a visible cell and -INFINITY for
// an invisible one, and the derived form adds the same two constants, so the reference build reads the same
// logits with either form.
//
// With a UNIFIED KV cache (`--kv-unified`, the server's multi-slot default) one stream carries every
// sequence of the ubatch, and `--kv-unified`'s split concatenates each sequence's tokens into one ubatch.
// The derived form is produced per STREAM, so the pre-#445 producer filled one `cell_vis` row from the
// ubatch's FIRST token's sequence: every other sequence's cells were dropped (`-1`) and the first
// sequence's cells became visible to all of them.  A query token then read another sequence's context.
//
// This probe is the oracle, because a text check undercounts: the wrong cells have to change an answer for
// a text arm to see it, and a short generation usually does not depend on the far context it lost.  The
// probe decodes S sequences, W teacher-forced tokens each, as ONE batch (the shape that reaches the
// derived path: `n_tokens > QSA_DECODE_BAND`) and prints a hash of every row's logits.  Run it twice, with
// `GGML_QSA_DERIVED_VIS=1` (the default, derived) and `=0` (the uploaded mask, the reference), and the
// hashes must be IDENTICAL.  Pre-#445 they are not: the derived arm's rows carry another sequence's
// context.
//
// The arms are two processes because the switch is read once per process (a static), so the runner
// (`scripts/gate-qsa-multiseq-purity.sh`) diffs them.  This tool also prints the derived path's own census
// line, so a passing run cannot be vacuous (a batch that took the dense masked arm would read the same
// hashes in both arms and prove nothing).
//
// Usage:
//   test-qsa-multiseq-purity model.gguf text.txt [S=4] [W=4] [P=2048]
//
//   S  sequences in the joint ubatch (default 4 -- a 4-slot server)
//   W  teacher-forced tokens per sequence (default 4 -- an MTP-3 verify; S*W > 8 is what reaches the
//      sparse derived path on every arch)
//   P  prefix tokens per sequence (default 2048 -- the sparse arm needs `n_kv > indexer_top_k + r - 1`)
//
// Env: KV=f16|bf16|q8_0|q4_0 (default q8_0, the reporter's cache), UB (n_ubatch, default 512),
//      NGL (default 99), ALONE=1 to also decode every sequence on its own and print those hashes
//      (diagnostic only: a narrower batch legitimately differs in the last bits, so that arm is printed
//      and never compared), SHARE=1 to prefill sequence 0 only and `llama_memory_seq_cp` it to every
//      other sequence, so every cell carries ALL of the batch's sequences (the case a per-cell key
//      cannot separate and only a per-sequence column can).
//
// Exit: 0 the joint batch ran and printed its rows; 1 a setup/decode failure.  The comparison between the
// two arms is the runner's job.

#include "llama.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t fnv1a(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static ggml_type kv_from_env() {
    const char * s = getenv("KV");
    if (!s || !strcmp(s, "f16"))    return GGML_TYPE_F16;
    if (!strcmp(s, "bf16"))        return GGML_TYPE_BF16;
    if (!strcmp(s, "q8_0"))        return GGML_TYPE_Q8_0;
    if (!strcmp(s, "q4_0"))        return GGML_TYPE_Q4_0;
    fprintf(stderr, "unknown KV=%s\n", s);
    exit(1);
}

typedef void (*llama_log_cb)(ggml_log_level, const char *, void *);

// keep the log parseable but capture the derived path's census (the run must not be vacuous)
static bool g_saw_derived_census    = false;
static bool g_saw_derived_multiseq  = false;
static void probe_log(ggml_log_level level, const char * text, void * /*user*/) {
    if (text == nullptr) {
        return;
    }
    if (getenv("LOG") != nullptr) {   // debug: pass the loader/context log through
        fputs(text, stderr);
    }
    if (strstr(text, "qsa derived visibility") != nullptr) {
        g_saw_derived_census = true;
        if (strstr(text, "columns 1,") == nullptr) {
            g_saw_derived_multiseq = true;
        }
    }
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.gguf text.txt [S=4] [W=4] [P=2048]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * text_path  = argv[2];
    const int S = argc > 3 ? atoi(argv[3]) : 4;
    const int W = argc > 4 ? atoi(argv[4]) : 4;
    const int P = argc > 5 ? atoi(argv[5]) : 2048;

    llama_log_set(probe_log, nullptr);
    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = getenv("NGL") ? atoi(getenv("NGL")) : 99;

    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::string text;
    { FILE * f = fopen(text_path, "rb"); if (!f) { perror("text"); return 1; }
      char buf[65536]; size_t r; while ((r = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, r); fclose(f); }

    const int n_needed = -llama_tokenize(vocab, text.data(), (int) text.size(), nullptr, 0, false, true);
    std::vector<llama_token> toks((size_t) (n_needed > 0 ? n_needed : 1) + 8);
    const int n = llama_tokenize(vocab, text.data(), (int) text.size(), toks.data(), (int) toks.size(), false, true);
    if (n < 0) { fprintf(stderr, "tokenize failed (need %d)\n", -n); return 1; }
    if (n < (int64_t) S*(P + W) + 8) {
        fprintf(stderr, "text too short: %d tokens, need %d (S=%d P=%d W=%d)\n", n, S*(P + W) + 8, S, P, W);
        return 1;
    }

    // n_ctx must cover S*(P+W) and must be deeper than the indexer selection width
    // (indexer_top_k + ratio - 1), or the arm below the width stores keys and attends densely.
    const uint32_t n_ctx = (uint32_t) (S*(P + W) + 256);
    const ggml_type kv_type = kv_from_env();

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx        = n_ctx;
    cp.n_batch      = (uint32_t) (P > 512 ? P : 512);
    cp.n_ubatch     = getenv("UB") ? (uint32_t) atoi(getenv("UB")) : 512;
    cp.n_seq_max    = (uint32_t) S;
    cp.kv_unified   = true;                       // the shape that puts every sequence in one stream
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k       = kv_type;
    cp.type_v       = kv_type;
    cp.no_perf      = true;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context init failed\n"); return 1; }

    printf("S=%d W=%d P=%d n_ctx=%u ubatch=%u KV=%s derived_vis=%s\n",
           S, W, P, n_ctx, cp.n_ubatch, ggml_type_name(kv_type),
           getenv("GGML_QSA_DERIVED_VIS") ? getenv("GGML_QSA_DERIVED_VIS") : "unset(1)");

    // every sequence prefills its OWN region of the corpus, one batch per sequence: a single-sequence
    // batch never reaches the multi-sequence defect, so the prefill cannot mask it
    const bool share = getenv("SHARE") != nullptr && atoi(getenv("SHARE")) != 0;
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    const int n_prefill_seqs = share ? 1 : S;
    for (int s = 0; s < n_prefill_seqs; ++s) {
        for (int i = 0; i < P; ++i) {
            const int32_t idx = llama_batch_ext_add_token(b, s, toks[(size_t) s*P + i]);
            const llama_pos pos = i;
            llama_batch_ext_set_pos(b, idx, &pos);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) {
            fprintf(stderr, "prefill decode failed (seq %d)\n", s);
            return 1;
        }
        llama_batch_ext_clear(b);
    }
    if (share) {
        // one shared prefix: every cell now belongs to ALL of the batch's sequences, so which cells a
        // token may read cannot be expressed by one key per cell -- it needs the per-sequence column
        llama_memory_t mem = llama_get_memory(ctx);
        for (int s = 1; s < S; ++s) {
            llama_memory_seq_cp(mem, 0, s, -1, -1);
        }
        printf("share=1 (sequence 0's cells copied to sequences 1..%d)\n", S - 1);
    }

    // the joint batch: W teacher-forced tokens of every sequence in ONE ubatch (unified split), which is
    // the shape that reaches the derived visibility with more than one sequence in the stream
    for (int s = 0; s < S; ++s) {
        for (int j = 0; j < W; ++j) {
            const int32_t idx = llama_batch_ext_add_token(b, s, toks[(size_t) s*P + P + j]);
            const llama_pos pos = P + j;
            llama_batch_ext_set_pos(b, idx, &pos);
            llama_batch_ext_set_output_logits(b, idx, true);
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) {
        fprintf(stderr, "joint decode failed\n");
        return 1;
    }

    // DUMP=<path>: write the joint batch's logits row-major (S*W rows x n_vocab float32) so two arms
    // can be compared numerically, not only by hash.  The hash is the exact oracle; the dump is for
    // the case where the two arms legitimately regroup the attention cells (the packed-block WMMA
    // prefill drops invisible cells from its union, so the same values arrive in a different order).
    FILE * dump = nullptr;
    if (const char * dp = getenv("DUMP")) {
        dump = fopen(dp, "wb");
        if (!dump) { perror(dp); return 1; }
    }

    uint64_t all = 1469598103934665603ULL;
    for (int s = 0; s < S; ++s) {
        for (int j = 0; j < W; ++j) {
            const int row = s*W + j;
            const float * l = llama_get_logits_ith(ctx, row);
            if (!l) { fprintf(stderr, "no logits for row %d\n", row); return 1; }

            int top = 0;
            for (int i = 1; i < n_vocab; ++i) {
                if (l[i] > l[top]) { top = i; }
            }
            const uint64_t h = fnv1a(l, (size_t) n_vocab * sizeof(float));
            if (dump) { fwrite(l, sizeof(float), (size_t) n_vocab, dump); }
            all ^= h;
            printf("row=%2d seq=%d tok=%d pos=%d top1=%d hash=%016llx\n",
                   row, s, j, P + j, top, (unsigned long long) h);
        }
    }
    if (dump) { fclose(dump); }
    printf("joint_rows=%d joint_hash=%016llx\n", S*W, (unsigned long long) all);
    printf("census derived_vis=%d multiseq=%d\n", g_saw_derived_census ? 1 : 0, g_saw_derived_multiseq ? 1 : 0);

    llama_batch_ext_free(b);

    if (getenv("ALONE") != nullptr && atoi(getenv("ALONE")) != 0) {
        // diagnostic: the same W tokens per sequence, but one sequence per batch.  A narrower batch is a
        // different kernel selection, so this is a reference to LOOK at, never to compare bit for bit.
        for (int s = 0; s < S; ++s) {
            llama_batch_ext * ba = llama_batch_ext_init(ctx);
            for (int j = 0; j < W; ++j) {
                const int32_t idx = llama_batch_ext_add_token(ba, s, toks[(size_t) s*P + P + j]);
                const llama_pos pos = P + j;
                llama_batch_ext_set_pos(ba, idx, &pos);
                llama_batch_ext_set_output_logits(ba, idx, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, ba) != 0) {
                fprintf(stderr, "alone decode failed (seq %d)\n", s);
                return 1;
            }
            for (int j = 0; j < W; ++j) {
                const float * l = llama_get_logits_ith(ctx, j);
                int top = 0;
                for (int i = 1; i < n_vocab; ++i) {
                    if (l[i] > l[top]) { top = i; }
                }
                printf("alone seq=%d tok=%d top1=%d hash=%016llx\n",
                       s, j, top, (unsigned long long) fnv1a(l, (size_t) n_vocab * sizeof(float)));
            }
            llama_batch_ext_free(ba);
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

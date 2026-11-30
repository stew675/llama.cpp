#include "models.h"
#include "llama-batch.h"
#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-host-prefetch.h"
#include "llama-ple-prefetch-plan.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "ggml-meta.h"
#include "ggml-ext.h"
#include "ggml-hc.h"
#include "ggml-qsa.h"
#include "../../ggml/src/ggml-host-alloc.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <limits>
#include <set>
#include <mutex>
#include <string>
#include <cinttypes>
#include <cstdlib>
#include <system_error>
#include <thread>
#include <vector>
#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
#include <unistd.h>
#endif

// PLE gather scratch: persistent DEVICE-scope host buffer (the copy engine reads it directly for the
// per-ubatch `ggml_backend_tensor_set(emb, ...)` upload).  Vector-like interface for the call sites.
struct qwen4exp_host_scratch : llama_model_qwen4exp_host_scratch {
    std::mutex mtx;   // one model may back more than one context
    llama_ple_bitmap_state ple_pf_state; // per-table epoch + mutex for Windows PLE advise-once
    ggml_host_alloc_t alloc = nullptr;
    float * ptr = nullptr;
    size_t size_count = 0;
    size_t cap_count = 0;

    ~qwen4exp_host_scratch() override {
        if (alloc != nullptr) {
            ggml_host_alloc_free(alloc);
        }
    }

    void resize(size_t n) {
        if (n > cap_count) {
            ggml_host_alloc_desc d{};
            d.scope     = GGML_HOST_ALLOC_SCOPE_DEVICE;
            d.size      = n * sizeof(float);
            d.alignment = 4096;
            d.portable  = true;
            d.mapped    = true;
            d.tag       = "qwen4exp-ple-emb-scratch";
            ggml_host_alloc_t na = ggml_host_alloc_new(&d);
            if (na == nullptr) {
                throw std::bad_alloc();
            }
            float * np = (float *) ggml_host_alloc_host_ptr(na);
            if (ptr != nullptr && size_count > 0) {
                memcpy(np, ptr, std::min(size_count, n) * sizeof(float));
            }
            if (alloc != nullptr) {
                ggml_host_alloc_free(alloc);
            }
            alloc = na;
            ptr = np;
            cap_count = n;
        }
        size_count = n;
    }

    float * data() { return ptr; }
    size_t size() const { return size_count; }
};

// The PLE gather scratch is persistent on the model (issue #714): a graph-input object is rebuilt whenever
// another input cannot reuse (each prefill ubatch on qwen4exp), and freeing/re-registering a DEVICE-scope
// host allocation per ubatch waits on the GPU work in flight (hipHostUnregister), spinning on sched_yield.
static qwen4exp_host_scratch & qwen4exp_ple_scratch(const llama_model_qwen4exp & model) {
    std::call_once(model.ple_emb_scratch_once, [&]() {
        model.ple_emb_scratch.reset(new qwen4exp_host_scratch());
    });
    return static_cast<qwen4exp_host_scratch &>(*model.ple_emb_scratch);
}

// qsa3 (the packed-block WMMA QSA prefill path) is gated at COMPILE TIME, not by an environment
// variable, on purpose.  The rocprofiler-register shipped with ROCm 7.14 calls setenv() during
// early init (publishing GLOG_* vars), which can reallocate the process environment under a
// concurrent getenv() in the target application and intermittently make an env gate read as unset
// (ROCm issue #10196; fixed upstream 2026-09-15 in rocm-systems PR #11620).  An env gate therefore
// makes qsa3 profiling non-reproducible.  Build with -DLLAMA_QSA3_ENABLE=0 to compile it out.
#ifndef LLAMA_QSA3_ENABLE
#define LLAMA_QSA3_ENABLE 1
#endif

// Upper bound of the decode/verify band served by the fused hyper-connection ops
// (ggml_cuda_op_hc_mix, which asserts the same bound - HC_FUSED_MAX_TOKENS in
// ggml-cuda/hc-mix.cu; the BF16 mixer and the combine use HC_BF16_MAX_TOKENS below). A verify batch is --spec-draft-n-max + 1 tokens and the
// greedy-purity guarantee is defined over that band (GREEDY-PURITY.md), so routing the
// whole band through the fused path is what keeps decode and verify bit-identical; the
// prefill chunks keep the unfused chain (mmq-era numerics, untouched).
static constexpr int64_t HC_FUSED_MAX_TOKENS = 8;
// The BF16 fused mixer and the combine serve up to HC_BF16_MAX_TOKENS (the same constant in hc-mix.cu): several
// concurrent speculative streams verify 9-16 tokens per step, and the fused kernels replay the unfused BF16 chain for
// every token at any width in that band.
static constexpr int64_t HC_BF16_MAX_TOKENS = 16;

// The same band for the QSA decode arm policy: the "dense decode below the arch crossover"
// arm must not be gated on n_tokens == 1, or a W=1 decode and a W=(--spec-draft-n-max + 1)
// verify of the same state take different attention regimes (dense vs sparse top-k
// selection) and the greedy stream diverges - measured 2026-09-11 with an arm trace: at
// n_kv = 2304 > width = indexer_top_k + r - 1 = 2051 the plain run took the dense arm and
// the verify the sparse one from the first decode graph on.  Prefill (n_tokens >> the band)
// keeps the sparse selection (the arch policy: "prefill is untouched, QSA always").
// The effective band is extended to the widest rollback (n_rs_seq + 1 per-seq tokens,
// i.e. common_speculative_n_max() + 1) in build_layer_attn: this constant is only the
// no-speculation floor.  With --spec-draft-n-max clamped at 7 the verify is <= 8 tokens and
// the floor covers it, but a deeper draft (n_max > 7, LLAMA_SPEC_DRAFT_N_MAX_CLAMP=0) makes
// the verify W = n_max + 1 > 8 and the exact same dense-vs-sparse flip returns - measured
// 2026-09-13 on qwen4exp-moe at n_kv = 2501 (W = 1..8 `5009c55bca5e01ca`, W = 9..16
// `596ec8bf7461da1a`, `LLAMA_QSA_OFF=1` pure at the dense hash).
static constexpr int64_t QSA_DECODE_BAND = 8;

// LLAMA_QSA_DENSE_* values: a token count, optionally K/M/G suffixed.  -1 when unset or invalid.
static int64_t qsa_env_tokens(const char * name) {
    const char * env = getenv(name);
    if (env != nullptr && env[0] != '\0') {
        char * end = nullptr;
        const long long v = std::strtoll(env, &end, 10);
        if (end != env && v >= 0) {
            int64_t mult = 1;
            switch (*end) {
                case 'K': case 'k': mult = 1024;            break;
                case 'M': case 'm': mult = 1024*1024;       break;
                case 'G': case 'g': mult = 1024*1024*1024;  break;
                default: break;
            }
            return (int64_t) v * mult;
        }
    }
    return -1;
}

// The gfx id of the first non-CPU, non-Meta back-end device's description (the HIP/CUDA back-ends
// carry "(gfxNNNN)" for AMD parts), or -1 if none was found.  The QSA arm policy is per-arch.
static int qsa_arch_gfx() {
    int gfx = -1;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type ty = ggml_backend_dev_type(dev);
        if (ty == GGML_BACKEND_DEVICE_TYPE_CPU || ty == GGML_BACKEND_DEVICE_TYPE_META) {
            continue;   // GPU / IGPU / ACCEL all qualify (IGPU = integrated parts)
        }
        const char * desc = ggml_backend_dev_description(dev);
        if (desc != nullptr) {
            const char * p = strstr(desc, "gfx");
            if (p != nullptr) {
                gfx = (int) strtol(p + 3, nullptr, 16);
            }
        }
        break;   // homogeneous GPU set in practice
    }
    return gfx;
}

// The qwen4exp MTP draft can attend sparsely (QSA) like the trunk.  create_memory reads this
// switch to pick the memory type, and graph_mtp follows the memory type it was given.
//
// **ON by default**: the MTP draft uses the trunk's hybrid-idx memory and attends its prefill
// sparsely (QSA) above the depth gate (LLAMA_MTP_SPARSE_MIN_KV, default 32768).  Measured on
// gfx1151 (qwen4exp IQ4_NL, f16 KV, MTP n3, -b/-ub 2048 unless noted): pp150K 937.1 -> 1007.9 t/s
// (+7.6 %), pp16K -0.3 %, 8K decode parity (56.5 -> 56.4 t/s), 40K text byte-identical with
// -b/-ub 4096.  The old default-OFF reason -- the HC16 F32-elision making the sparse draft's
// depth text diverge -- was fixed by the per-context HC16 state + whole-graph consumer scan
// (patches/0023), so the feature is pure with HC16 on.  LLAMA_MTP_SPARSE=0 disables it (plain KV
// cache + dense draft attention); the decode/verify arm stays opt-in (LLAMA_MTP_SPARSE_DECODE=1).
static bool qwen4exp_mtp_sparse_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_MTP_SPARSE");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

// LLAMA_QSA_OFF=1 forces the dense no-indexer regime everywhere (a plain-dense reference: no
// indexer store, scoring or sparse selection at any layer).  graph_mtp consults it so the draft
// matches the trunk's arm.
static bool qwen4exp_qsa_off() {
    static const bool off = [] {
        const char * env = getenv("LLAMA_QSA_OFF");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return off;
}

// The MTP hidden state's norm has two defensible forms; the delivery DEFAULTS to the grouped one (r461,
// GitHub issue #454) and keeps upstream's whole-width form behind a kill switch.
//
//  - the GROUPED form (the DEFAULT): one RMS per hc stream, then the `[hc_dim]` gamma over the flattened row,
//    exactly as `build_hc_mix` normalises a hyper-connection input;
//  - the WHOLE-WIDTH form (`LLAMA_MTP_HNORM_GROUPED=0`): one RMS over the full `hc*n_embd` row, then the same
//    gamma over the whole orientation.  This is upstream `0a069810e` / #33778, the form vLLM and SGLang use.
//
// Neither can move the TARGET's text (this norm is on the DRAFT's own hidden input, so a different form only
// proposes different drafts and the target still verifies every token), so what the choice moves is draft
// ACCEPTANCE, and which form wins is a property of the head FILE.  The r461 measurement on this box (four axes,
// `-n 3000`, MTP n3, 3 devices `-sm tensor`, identical target text on every axis) reads the grouped form ahead
// on both heads available here -- Flash-Next GSQ-RCO-IQ3_S with the shared Q8_0 head +2.4 % mean decode, and
// Qwen4-35B-A3B Q8_0 +1.9 % -- which is why it is the default.  [@briansp2020](https://github.com/briansp2020)
// measured the same direction on their Flash-Next head and the other direction on the OLDER Qwen4 head
// (neutral with the current one), which is what keeps the switch: a head file that prefers upstream's form is
// one `=0` away.
static bool qwen4exp_mtp_hnorm_grouped() {
    static const bool grouped = [] {
        const char * env = getenv("LLAMA_MTP_HNORM_GROUPED");
        const bool g = env == nullptr || std::atoi(env) != 0;
        // the arm taken is logged once, so a mechanism arm can prove which one ran (neither form can be seen
        // in the target's text)
        LLAMA_LOG_INFO("qwen4exp_mtp_hnorm_grouped: MTP h norm: %s\n", g
                ? "the GROUPED per-stream form (the default; LLAMA_MTP_HNORM_GROUPED=0 restores upstream's whole-width form)"
                : "the WHOLE-WIDTH form (LLAMA_MTP_HNORM_GROUPED=0)");
        return g;
    }();
    return grouped;
}

// Sequence parallelism (default on, LLAMA_SEQPAR=0: off): in a 2-GPU -sm tensor prefill ubatch the
// per-token hyper-connection work (DSV4_HC_POST/PRE, their norms and BF16 GEMMs, the shared expert, the residual
// adds) runs on each GPU's half of the tokens instead of on all tokens on both.  The residual streams stay
// token-split from layer 0 to the last layer; each block gathers its [n_embd, T] input (all_gather, F32) for the
// feature-split attention / router / MoE, and the attention and MoE partial sums are reduce-scattered by tokens
// (token_scatter) instead of all-reduced.  The PLE layers and the last layer (output rows, MTP export) run on the
// gathered streams as before.  Off (LLAMA_SEQPAR=0, or any case it does not engage for): the graph is unchanged.
// Not bit-identical to off: the per-token work runs at half the batch width on each device, a rounding-level change
// (same as changing -ub).  Why it does not engage is logged once per reason (seqpar_not_engaged).
//   LLAMA_SEQPAR_MIN  smallest ubatch that splits (default 512; an odd ubatch splits ceil/floor, LLAMA_SEQPAR_ODD=0: even only)
//   LLAMA_SEQPAR_RS   bit 0: reduce-scatter the attention output, bit 1: the MoE output (default 3); a cleared
//                     bit all-reduces that output and slices it locally (same values, more link bytes)
static int qwen4exp_seqpar_rs_mask() {
    static const int mask = [] {
        const char * env = getenv("LLAMA_SEQPAR_RS");
        return env != nullptr ? std::atoi(env) : 3;
    }();
    return mask;
}

// Once per context and message: the key is the context's cparams, not the process, because common's --fit builds a
// trial context with the log silenced first, and a process-wide flag would be spent there.
static bool qwen4exp_seqpar_log_first(const llama_cparams & cparams, int what) {
    static std::mutex mtx;
    static std::set<std::pair<const void *, int>> seen;
    std::lock_guard<std::mutex> lock(mtx);
    return seen.insert({ (const void *) &cparams, what }).second;
}

// one INFO line per context and reason when sequence parallelism does not engage; the reason text is only built for
// the line that is logged (the predicate runs for every graph, decode included)
static bool qwen4exp_seqpar_not_engaged(const llama_cparams & cparams, int reason, const std::function<std::string()> & why) {
    if (qwen4exp_seqpar_log_first(cparams, reason)) {
        LLAMA_LOG_INFO("%s: sequence parallelism not engaged: %s (logged once per reason)\n", __func__, why().c_str());
    }
    return false;
}

static bool qwen4exp_seqpar_enabled(const llama_model & model, const llama_cparams & cparams, int64_t n_tokens) {
    static const bool on = [] {
        const char * env = getenv("LLAMA_SEQPAR");
#ifdef _WIN32
        // OFF by default on Windows: WDDM grants no direct GPU-to-GPU peer access, so every token-axis gather is a
        // hipMemcpyPeerAsync that the display driver stages through host memory.  This graph issues 80 of them per
        // 2048-token ubatch on Qwen4-35B-A3B (2 per layer), and the host-bounced copies cost far more than the
        // halved token-local compute buys (contributor, 2x R9700 WDDM: pp2048 2543 -> 3566 t/s).  The default is
        // therefore PER PLATFORM, and `LLAMA_SEQPAR=1` forces it on.  A Linux build keeps the split: the same A/B
        // here reads +13.5 % pp2048 / +13.2 % pp8192 for it (r482, 2x gfx1201 `-sm tensor`, -ub 2048).
        return env != nullptr && std::atoi(env) != 0;
#else
        return env == nullptr || std::atoi(env) != 0;
#endif
    }();
    static const int64_t min_tokens_req = [] {
        const char * env = getenv("LLAMA_SEQPAR_MIN");
        return env != nullptr ? (int64_t) std::atoll(env) : (int64_t) 512;
    }();
    // The band's floor is the GRAPH's, not an arbitrary number: at or below the fused hyper-connection decode band
    // (`nt <= HC_BF16_MAX_TOKENS`; the fused mixer and the combine ASSERT mirrored inputs in
    // `ggml_backend_meta_get_split_state`, and `GGML_OP_HC_MIX`/`HC_COMBINE` have no token-split form), so a
    // token-split ubatch that small builds a graph with an op the split cannot serve.  One floor for both mixer
    // families (the Q8_0 band ends at 8) keeps the per-layer weight-type decision out of this predicate; the
    // 9..16 band is simply not split.  Decode and verify graphs (1..n_draft+1 tokens) are below it by
    // construction, so they can never split either.
    static constexpr int64_t seqpar_floor = HC_BF16_MAX_TOKENS + 1;
    static const int64_t min_tokens = min_tokens_req < seqpar_floor ? seqpar_floor : min_tokens_req;
    if (min_tokens != min_tokens_req && qwen4exp_seqpar_log_first(cparams, 6)) {
        LLAMA_LOG_WARN("%s: LLAMA_SEQPAR_MIN=%lld is below the supported floor of %lld tokens (a token-split "
                       "ubatch inside the fused hyper-connection band selects ops the split cannot serve); "
                       "using %lld\n", __func__, (long long) min_tokens_req, (long long) seqpar_floor,
                       (long long) min_tokens);
    }
    // LLAMA_SEQPAR_ODD=0: even token counts only (the step-1 rule); default: odd counts split ceil/floor
    static const bool odd_ok = [] { const char * e = getenv("LLAMA_SEQPAR_ODD"); return e == nullptr || atoi(e) != 0; }();
    if (!on) {
        return qwen4exp_seqpar_not_engaged(cparams, 0, [] {
#ifdef _WIN32
            // the census has to say WHICH arm ran: the platform default, or a value the user set (this line is
            // the non-vacuity check for an arm that only ever runs on a platform no gate here can build)
            const char * env = getenv("LLAMA_SEQPAR");
            return env == nullptr
                ? std::string("off by default on Windows WDDM (LLAMA_SEQPAR=1 forces it on)")
                : "LLAMA_SEQPAR=" + std::string(env);
#else
            return std::string("LLAMA_SEQPAR=0");
#endif
        });
    }
    if (!llm_split_mode_is_tensor_like(model.split_mode())) {
        return qwen4exp_seqpar_not_engaged(cparams, 1, [] { return std::string("split mode is not a tensor split (-sm tensor / relaxed-tensor)"); });
    }
    // checked before the per-layer walk below: decode and verify graphs stop here
    if (n_tokens < std::max<int64_t>(min_tokens, 2) || (!odd_ok && n_tokens % 2 != 0)) {
        return qwen4exp_seqpar_not_engaged(cparams, 4, [&] {
            return "ubatch of " + std::to_string(n_tokens) + " tokens (below LLAMA_SEQPAR_MIN = " + std::to_string(min_tokens) +
                   ", or odd with LLAMA_SEQPAR_ODD=0); decode and verify never split";
        });
    }
    for (int il = 0; il < (int) model.hparams.n_layer(); ++il) {
        ggml_backend_dev_t dev = model.dev_layer(il);
        if (dev == nullptr || !ggml_backend_dev_is_meta(dev) || ggml_backend_meta_dev_n_devs(dev) < 2) {
            return qwen4exp_seqpar_not_engaged(cparams, 2, [&] {
                const std::string where = dev == nullptr ? "no device" : !ggml_backend_dev_is_meta(dev) ? "1 device" :
                                          std::to_string(ggml_backend_meta_dev_n_devs(dev)) + " devices";
                return "layer " + std::to_string(il) + " is on " + where + ", the split needs at least 2";
            });
        }
    }
    // the drafter taps read the per-layer residual of every token
    for (bool tap : cparams.embeddings_layer_inp) {
        if (tap) {
            return qwen4exp_seqpar_not_engaged(cparams, 3, [] { return std::string("a drafter reads the per-layer inputs (embeddings_layer_inp)"); });
        }
    }
    return true;
}

static ggml_tensor * qsa_get_cell_kq_mask(
        const llm_graph_context & gctx,
        const llama_kv_cache_context * mctx_attn,
        const llm_attn_mask & self_attn_mask,
        std::map<uint32_t, llama_model_qwen4exp::llm_graph_input_qsa *> & qsa_inps);

// Sparse-draft attention arm.  The draft's dense attention is O(n_q*n_kv) while the sparse cap is
// top_k + r - 1, but the indexer score + top-k cost is fixed per query, so the sparse arm only
// pays once the cache is much deeper than the selection budget.  Measured on gfx1151 (qwen4exp
// IQ4_NL, f16 KV, MTP n3, -b/-ub 2048, this campaign):
//   prefill  5K -0.9 %, 16K -0.2 %, 40K +1.6 %, 150K +6.9 %  -> sparse above ~32K tokens
//   decode   16K -13 %, 40K -15 %, 150K -16 %                -> OFF (opt-in for A/B)
// Both arms still store the indexer keys when they attend dense, so the cache stays complete.
// LLAMA_MTP_SPARSE_MIN_KV overrides the prefill depth; LLAMA_MTP_SPARSE_DECODE=1 opts the decode/
// verify band back in (LLAMA_MTP_SPARSE_DECODE_UNTIL then gates it on depth, 0 = whole band).
static bool qwen4exp_mtp_sparse_arm(int64_t n_tokens, int64_t n_kv,
        const llama_memory_hybrid_idx_context * mctx,
        const llama_cparams & cparams, const llama_hparams & hparams) {
    if (!cparams.flash_attn) {
        return false;   // the sparse FA op is the whole point; without it this is wasted indexer work
    }
    if (n_tokens >= 128) {
        static const int64_t min_kv = []() -> int64_t {
            const int64_t env = qsa_env_tokens("LLAMA_MTP_SPARSE_MIN_KV");
            return env >= 0 ? env : 32768;
        }();
        return n_kv >= min_kv;
    }
    // decode/verify: the reference's <= 8-token guard, off by default because every measured depth
    // lost (the SIMT selected-cell decode plus the per-step indexer costs more than the dense
    // attention it replaces at this geometry).
    static const bool decode = [] {
        const char * env = getenv("LLAMA_MTP_SPARSE_DECODE");
        return env != nullptr && std::atoi(env) != 0;
    }();
    if (!decode) {
        return false;
    }
    if (n_tokens <= QSA_DECODE_BAND && mctx->get_n_stream() == 1 &&
            cparams.offload_kqv && hparams.f_max_alibi_bias == 0.0f && !hparams.attn_soft_cap) {
        const int64_t until = qsa_env_tokens("LLAMA_MTP_SPARSE_DECODE_UNTIL");
        return until < 0 || until == 0 || n_kv >= until;
    }
    return false;
}

// wip/kv-residency (TODO #118) B2: does the ATTENTION cache stream at this extent?
//
// A windowed KV (block 15, `--kv-window`) keeps only its newest W cells in VRAM and the older
// tail in pinned host RAM.  When the used extent has passed W, every read of a spilled cell comes over the
// PCIe link instead of VRAM, so the DENSE decode arm -- which reads the whole used extent every step -- pays
// `bytes/55.7 GB/s` where the sparse arm reads ~top_k cells.  Measured on Flash-Next IQ3_XXS (`-ncmoe 48`,
// q8_0, 1 GPU, `-n 400`): a streamed KV decodes **+34 % (51k) / +32.5 % (103k) / +49 % (180k)** faster with the
// sparse arm, while a RESIDENT KV is the other way round (dense +18 / +23 / +46 %, because VRAM is ~10x the
// link and the sparse arm adds the `O(depth)` indexer score + top-k).  So the arm depends on PLACEMENT, not
// depth alone -- which is what the arch policy's `qsa_dense_decode_until` could not see
// (../llama-cpp-rdna-boosts/wip/kv-residency/B1-STRATA-PLAN.md §3.2).
//
// Default ON.  `LLAMA_QSA_DENSE_DECODE_STREAM=0` keeps the pre-B2 behaviour (the dense decode arm on a
// streaming cache) for A/B.  This is a DECODE ARM choice, i.e. a different attention regime, so its greedy
// text differs from the dense arm by construction (a config difference, GREEDY-PURITY.md §45/§63); prefill is
// untouched (always QSA), so the prefill-logit gate is unaffected.
static bool qwen4exp_kv_streams(const llama_memory_hybrid_idx_context * mctx, int64_t n_kv) {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_QSA_DENSE_DECODE_STREAM");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || mctx == nullptr) {
        return false;
    }
    const llama_kv_cache_context * attn = mctx->get_attn();
    return attn != nullptr && attn->is_streaming((uint32_t) std::max<int64_t>(n_kv, 0));
}

// The prefill half of the QSA arm policy is the static lambda next to the decode gate in
// build_layer_attn (default 0 = QSA prefill always, per the documented 2026-09-07 arch policy;
// LLAMA_QSA_DENSE_PREFILL_UNTIL is the opt-in A/B).

// True when the device that will execute layer il accepts the fused sparse QSA op for this K/V
// cache type.  This delegates to the back-end's own predicate (ggml_cuda_flash_attn_qsa_supported
// through ggml_backend_dev_supports_op) instead of mirroring its type list here: a stale mirror is
// not a fallback but a hard abort, because an unsupported qsa op is never split across
// tensor-parallel devices while the attention gate is (meta splitter, 2026-09-11).  Under
// -sm tensor model.dev_layer() is the Meta device, whose supports_op() requires EVERY
// tensor-parallel device to accept the op, so this query *is* the meta-split safety condition -
// which the device-mismatch fused-op probe cannot express, because a QSA node only exists once the
// cache is deeper than the indexer selection width, so a reserve-time probe graph never has one.
static bool qsa_op_supported(const llama_model & model, const llama_hparams & hparams, int il, ggml_type type_k, ggml_type type_v) {
    ggml_backend_dev_t dev = model.dev_layer(il);
    if (dev == nullptr) {
        return false;
    }

    const ggml_init_params params = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }

    // minimal shapes: the back-end predicate reads the source types and the head size (D) only
    const int64_t D = hparams.n_embd_head_k(il);
    ggml_tensor * q   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D,       1, 1, 1);
    ggml_tensor * k   = ggml_new_tensor_4d(ctx, type_k,        D,       1, 1, 1);
    ggml_tensor * v   = ggml_new_tensor_4d(ctx, type_v,        D,       1, 1, 1);
    ggml_tensor * idx = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 1,       1, 1, 1);
    ggml_tensor * msk = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 1,       1, 1, 1);

    // mask form (cell_vis/q_vis are the derived-visibility alternative, not needed for a probe)
    const bool ok = ggml_backend_dev_supports_op(dev,
            ggml_flash_attn_qsa(ctx, q, k, v, idx, msk, 1.0f, 0.0f, nullptr, nullptr));
    ggml_free(ctx);
    return ok;
}

// The sparse QSA op has a second form: the mask is replaced by the compact cell_vis/q_vis keys
// (src[5]/src[6]).  Only the CUDA kernel derives the visibility inline; the CPU reference
// implements the mask form and aborts on this one.  Probe the form the graph will actually build,
// so a device that cannot run it takes the dense masked path (exactly LLAMA_QSA_SPARSE_FA=0)
// instead of aborting.  Under -sm tensor model.dev_layer() is the Meta device, whose supports_op()
// requires EVERY child to accept, so this is also the tensor-split safety condition.
static bool qsa_derived_vis_supported(const llama_model & model, const llama_hparams & hparams, int il, ggml_type type_k, ggml_type type_v) {
    ggml_backend_dev_t dev = model.dev_layer(il);
    if (dev == nullptr) {
        return false;
    }

    const ggml_init_params params = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }

    // minimal shapes: the back-end predicate reads the source types and the head size (D) only
    const int64_t D = hparams.n_embd_head_k(il);
    ggml_tensor * q        = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D,       1, 1, 1);
    ggml_tensor * k        = ggml_new_tensor_4d(ctx, type_k,        D,       1, 1, 1);
    ggml_tensor * v        = ggml_new_tensor_4d(ctx, type_v,        D,       1, 1, 1);
    ggml_tensor * idx      = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 1,       1, 1, 1);
    ggml_tensor * cell_vis = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1,       1);
    ggml_tensor * q_vis    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1,       1);

    const bool ok = ggml_backend_dev_supports_op(dev,
            ggml_flash_attn_qsa(ctx, q, k, v, idx, nullptr, 1.0f, 0.0f, cell_vis, q_vis));
    ggml_free(ctx);
    return ok;
}

// The KV cache types the fused qsa3 pack kernels read directly from the natural contiguous cache
// view: keys F16/BF16/Q8_0/Q4_0, values F16/BF16/Q8_0/Q4_0/Q5_1.  Must stay in sync with the
// launcher dispatch in ggml/src/ggml-cuda/fattn-qsa3.cu and the pack_view_ok predicate in
// ggml_cuda_flash_attn_qsa3_supported.  A type outside these keeps the VEC kernel: casting the
// whole cache to F16 (and F32) in the graph costs two/three n_ctx-proportional tensors per QSA
// layer in the compute buffer (issue #693: +686 MiB draft / +535 MiB main at 192k with q4_0 KV).
static bool qwen4exp_qsa3_key_type(ggml_type type) {
    return type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 ||
           type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0;
}

static bool qwen4exp_qsa3_value_type(ggml_type type) {
    return type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_Q8_0 ||
           type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q5_1;
}

// True when the acting device accepts the *packed* (qsa3) QSA op for this layer's cache type.
// The packed form is only taken when the packed WMMA kernel is available (the arch policy lives
// inside ggml_cuda_flash_attn_qsa3_supported, reached here through ggml_backend_dev_supports_op
// when src[7]/src[8] are set).  This matters for memory: the natural K/V views the launcher packs
// must be the cache views themselves, with no full-cache F16 cast materialised in the graph, and
// building them on a device whose kernel will not read them is pure waste (issue #60's
// r17+qsa3-off headroom).  Under -sm tensor model.dev_layer() is the Meta device, whose
// supports_op() requires EVERY child to accept, so the probe is also the tensor-parallel safety
// condition.
static bool qsa3_op_supported(const llama_model & model, const llama_hparams & hparams, int il, ggml_type type_k, ggml_type type_v) {
    ggml_backend_dev_t dev = model.dev_layer(il);
    if (dev == nullptr) {
        return false;
    }
    if (!qwen4exp_qsa3_key_type(type_k) || !qwen4exp_qsa3_value_type(type_v)) {
        return false;
    }

    const ggml_init_params params = {
        /*.mem_size   =*/ 16*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }

    // Minimal shapes that satisfy the packed predicate: D = 256, the layer's GQA ratio, a prefill
    // width of 128 and an FATTN_KQ_STRIDE-aligned n_kv.  The predicate is a pure field check, so
    // these shapes exercise it without touching memory (no_alloc).
    const int64_t D    = hparams.n_embd_head_k(il);
    const int64_t gqa  = hparams.n_head_kv(il) != 0 ? (int64_t) hparams.n_head(il) / hparams.n_head_kv(il) : 0;
    const int64_t n_kv = 4;
    const ggml_type pack_type_k = type_k;
    const ggml_type pack_type_v = type_v;
    ggml_tensor * q   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D,       128, gqa, 1);
    ggml_tensor * k   = ggml_new_tensor_4d(ctx, type_k,        D,       n_kv, 1,  1);
    ggml_tensor * v   = ggml_new_tensor_4d(ctx, type_v,        D,       n_kv, 1,  1);
    ggml_tensor * idx = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 1,       128, 1,  1);
    ggml_tensor * msk = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv,    128, 1,  1);
    ggml_tensor * pk  = ggml_new_tensor_4d(ctx, pack_type_k,   D,       1,   n_kv, 1);
    ggml_tensor * pv  = ggml_new_tensor_4d(ctx, pack_type_v,   D,       1,   n_kv, 1);

    ggml_tensor * op = ggml_flash_attn_qsa(ctx, q, k, v, idx, msk, 1.0f, 0.0f, nullptr, nullptr);
    ggml_flash_attn_qsa_set_packed(op, pk, pv);

    const bool ok = ggml_backend_dev_supports_op(dev, op);
    ggml_free(ctx);
    return ok;
}

// True when the acting device accepts the fused 4-head lightning-indexer op (the qwen4exp QSA
// prefill score).  The probe is a pure capability query: the op has a generic fallback on every
// backend, so this is true wherever the backend implements LIGHTNING_INDEXER.  Whether the model
// should *use* the fused op over the unfused mul_mat+relu+head_sum chain is a separate policy
// (issue #59/#60) decided by use_wmma below, because on RDNA3_0 the generic vec fallback is
// slower than the chain at shallow/medium prefill yet is what keeps a deep prefill inside the
// compute-graph reserve.  The probe still guards a truly unsupported backend (and, under
// -sm tensor, the Meta device's all_of() is the split-safety condition).
static bool lightning_indexer_op_supported(const llama_model & model, int il, int64_t n_tps) {
    ggml_backend_dev_t dev = model.dev_layer(il);
    if (dev == nullptr) {
        return false;
    }

    const ggml_init_params params = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }

    const int64_t D    = 128;
    const int64_t H    = 4;
    const int64_t n_kv = 512;
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H,    n_tps, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, 1,    n_kv,  1);
    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, n_tps, 1,    1);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_tps, 1, 1);

    const bool ok = ggml_backend_dev_supports_op(dev, ggml_lightning_indexer(ctx, q, k, w, m));
    ggml_free(ctx);
    return ok;
}

static bool indexer_fill_op_supported(const llama_model & model, const llama_hparams & hparams, int il, ggml_type type_k) {
    ggml_backend_dev_t dev = model.dev_layer(il);
    if (dev == nullptr || !ggml_indexer_key_type_supported(type_k)) {
        return false;
    }

    const int64_t D = hparams.indexer_head_size;
    if (D <= 0 || (D % 2) != 0) {
        return false;
    }

    const ggml_init_params params = {
        /*.mem_size   =*/ 12*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }

    const int sections[4] = { 0, 0, 0, 0 };
    ggml_tensor * k    = ggml_new_tensor_3d(ctx, type_k,       D, 4, 1);
    ggml_tensor * blk  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 1);
    ggml_tensor * pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    ggml_tensor * w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
    ggml_tensor * rng  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    ggml_tensor * pool = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, 1);

    ggml_tensor * op = ggml_indexer_fill(ctx, k, blk, pos, w, rng, pool,
            /*r=*/4, 1e-6f, (int) D, sections, (int) GGML_ROPE_TYPE_IMROPE, 1024,
            10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    const bool ok = ggml_backend_dev_supports_op(dev, op);
    ggml_free(ctx);
    return ok;
}

// BF16 activations: the hc residual, the hc mixers and the blocks run in the activation type
// the gates and the state of the gated delta net, the QSA selection and PLE run in F32
// sets the type of the matmul results for a part of the graph
struct qwen4exp_compute_type {
    ggml_context * ctx;
    ggml_type      prev;

    qwen4exp_compute_type(ggml_context * ctx, ggml_type type) : ctx(ctx), prev(ggml_get_compute_type(ctx)) {
        ggml_set_compute_type(ctx, type);
    }
    ~qwen4exp_compute_type() {
        ggml_set_compute_type(ctx, prev);
    }
};

// the hc ops take one type for all their activation inputs
// ggml_cast could return a view when the type does not change, then this helper is not needed [TAG_GGML_VERSION_MAJOR_UPDATE]
static ggml_tensor * qwen4exp_to_type(ggml_context * ctx, ggml_tensor * x, ggml_type type) {
    return x->type == type ? x : ggml_cast(ctx, x, type);
}

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

// qwen4exp sets mtp_use_dedicated_embeddings=false, so a draft head ships without its own
// embedding table / LM head only if the converter omitted them; borrow from the target then
static const llama_model & qwen4exp_shared_model(const llama_cparams & cparams, const llama_model & model, const char * name) {
    if (cparams.ctx_other == nullptr) {
        throw std::runtime_error(format("QWEN4EXP MTP: this draft head has no '%s' of its own; "
                                        "load it as a draft of its target model, not on its own", name));
    }
    const llama_model & other = *llama_get_model(cparams.ctx_other);
    if (other.hparams.n_embd != model.hparams.n_embd || other.vocab.n_tokens() != model.vocab.n_tokens()) {
        throw std::runtime_error(format("QWEN4EXP MTP: draft and target disagree on the shape of '%s'", name));
    }
    return other;
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    // NextN/MTP: an extra trunk-shaped block appended past the trunk. Read this first, since
    // n_layer() == n_layer_all - n_layer_nextn feeds every per-layer array below.
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.n_layer_nextn, false);
    GGML_ASSERT(hparams.n_layer_nextn < hparams.n_layer_all && "n_layer_nextn must be < block_count");

    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl   = hparams.dsv4_hc_mult * hparams.n_embd;
    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    {   // The converted GGUF leaves the nextn/MTP layer's compress ratio at 0, but the MTP sidecar
        // ships blk.N.indexer.* and runs that layer with the same sparse attention as the trunk, so
        // inherit the trunk's ratio.  With the sparse draft off (the default) the layer stays dense
        // (no ratio), matching the pre-change behaviour.
        if (qwen4exp_mtp_sparse_enabled() && hparams.n_layer_nextn > 0 && hparams.indexer_head_size > 0) {
            int32_t trunk_r = 0;
            for (uint32_t j = 0; j < hparams.n_layer(); ++j) {
                if (hparams.dsv4_compress_ratios[j] > 0) { trunk_r = hparams.dsv4_compress_ratios[j]; }
            }
            for (uint32_t j = hparams.n_layer(); j < hparams.n_layer_all && trunk_r > 0; ++j) {
                if (hparams.dsv4_compress_ratios[j] == 0) {
                    hparams.dsv4_compress_ratios[j] = trunk_r;
                    LLAMA_LOG_INFO("%s: nextn layer %u compress ratio 0 -> %d\n", __func__, j, trunk_r);
                }
            }
        }
    }

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t ple_n_heads = (uint64_t)(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads;
        hparams.ple_head_dim = hparams.n_embd_per_layer;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int  trunk_flags = nf.trunk;
    const int  mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, trunk_flags);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | trunk_flags);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    if (has_lm_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
        // tie_word_embeddings is false here: never tie to a token_embd a borrowing draft lacks
        if (output == NULL && tok_embd != NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        const llama_model_loader::llama_tensor_weight * ple_w = ml.get_weight(ple_name.c_str());
        if (ple_w != nullptr) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        // The loader owns the unified-manager decision and reader creation for a
        // TENSOR_READ_LAZY table: when the lazy policy selects the manager the
        // table is metadata-only (create_tensor returns nullptr) and
        // ml.lazy.reader is populated; otherwise it is an ordinary or mapped
        // tensor under --load-mode.
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows },
                                           ml.files.empty() ? 0 : TENSOR_READ_LAZY);
        lazy_reader = ml.lazy.reader;
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    // MTP tensors sit in the trailing block(s); skip them entirely unless a draft head was asked for

    for (int il = 0; il < (int) hparams.n_layer_all; ++il) {
        auto & layer = layers[il];

        // the MTP block is structurally a trunk block: is_recr()/is_ple() are both false past
        // the trunk, so it takes the full-attention + MoE path below with no special casing
        const int flags = il < n_layer ? trunk_flags : mtp_flags;

        // a fully dense file (n_expert == 0) has no expert FFN width, and n_expert_used is 0 with it
        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, hc_dim }, flags);
        }

        // a dense file (n_expert == 0) carries a plain gated FFN per layer instead of a routed
        // expert bank.  Upstream's loader returns from the equivalent place; here the MTP head is
        // created further down THIS loop, so the dense branch must fall through to it.
        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
        } else {
            layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
            create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

            layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
            layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
            layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
            layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
        }

        if (il < n_layer) {
            continue;
        }

        // NextN/MTP head. enorm/hnorm gate the two inputs; eh_proj is the checkpoint's
        // fc_embedding and fc_hidden fused side by side, so one matmul over
        // concat(e, h) computes fc_embedding@e + fc_hidden@h.
        layer.nextn.enorm   = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,   "weight", il), { n_embd }, flags);
        layer.nextn.hnorm   = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,   "weight", il), { hc_dim }, flags);
        layer.nextn.eh_proj = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", il), { 2 * n_embd, n_embd }, flags);

        // the head's own output mixer, mirroring the trunk's hc_head_*: it collapses the
        // hc streams and stands in for the output norm, of which qwen4exp has none
        layer.nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
        layer.nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, flags);
        layer.nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, flags);

        // qwen4exp sets mtp_use_dedicated_embeddings=false, so these are absent and the
        // head falls back to the trunk's embedding table and LM head
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
    }
}

llama_model::memory_layers llama_model_qwen4exp::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

llama_memory_i * llama_model_qwen4exp::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        // The qwen4exp MTP draft attends sparsely (QSA) like the trunk by default, so
        // its MTP context gets an indexer cache instead of a plain KV cache.
        // LLAMA_MTP_SPARSE=0 restores the plain cache + dense draft attention, and so
        // does a granted --spec-draft-kv-window: the indexer cache has no window, and
        // only the plain cache can be a ring.  graph_mtp follows the memory type built
        // here, so the two cannot disagree.
        bool mtp_sparse = qwen4exp_mtp_sparse_enabled() && hparams.indexer_head_size > 0;
        if (mtp_sparse) {
            uint32_t win = 0;
            const uint32_t cells = llama_spec_draft_kv_cells(cparams.n_ctx_seq, cparams.n_ubatch,
                                                             cparams.n_seq_max, cparams.kv_unified,
                                                             cparams.spec_draft_kv_window, &win);
            if (cells != 0) {
                LLAMA_LOG_INFO("%s: MTP draft KV window granted -> plain KV cache + dense draft "
                               "attention (the sparse draft's indexer cache has no window)\n", __func__);
                mtp_sparse = false;
            } else if (cparams.spec_draft_kv_window > 0 ||
                       (cparams.spec_draft_kv_window < 0 && cparams.n_ctx_seq > 65536)) {
                LLAMA_LOG_WARN("%s: MTP draft KV window: declined for %u cells per stream x %u "
                               "sequence(s) (%s) -- the sparse draft cache stays %u cells and no "
                               "draft is truncated\n", __func__, cparams.n_ctx_seq, cparams.n_seq_max,
                               cparams.spec_draft_kv_window < 0
                                   ? "--spec-draft-kv-window auto: 65536 cells would not fit"
                                   : "--spec-draft-kv-window N: N would not fit",
                               cparams.n_ctx_seq);
            }
        }
        if (mtp_sparse) {
            llama_memory_hybrid_idx::layer_filter_cb f_attn =
                [&](uint32_t il) { return il >= hparams.n_layer(); };
            llama_memory_hybrid_idx::layer_filter_cb f_recr =
                [&](uint32_t /*il*/) { return false; };          // the nextn layer is not recurrent
            llama_memory_hybrid_idx::layer_filter_cb f_idx =
                [&](uint32_t il) { return il >= hparams.n_layer(); };
            LLAMA_LOG_INFO("%s: MTP context uses a hybrid-idx memory (sparse draft attention)\n", __func__);
            return new llama_memory_hybrid_idx(
                /* model             */ *this,
                /* no_alloc          */ params.no_alloc,
                /* attn_type_k       */ params.type_k,
                /* attn_type_v       */ params.type_v,
                /* attn_v_trans      */ !cparams.flash_attn,
                /* attn_kv_size      */ cparams.n_ctx_seq,
                /* attn_n_swa        */ hparams.n_swa,
                /* attn_swa_type     */ hparams.swa_type,
                /* recurrent_type_k  */ GGML_TYPE_F32,
                /* recurrent_type_v  */ GGML_TYPE_F32,
                /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                /* n_seq_max         */ cparams.n_seq_max,
                /* n_rs_seq          */ cparams.n_rs_seq,
                /* rs_replay         */ cparams.rs_replay,
                /* offload           */ cparams.offload_kqv,
                /* unified           */ cparams.kv_unified,
                /* filter_attn       */ std::move(f_attn),
                /* filter_recr       */ std::move(f_recr),
                /* filter_idx        */ std::move(f_idx));
        }

        // dense MTP head: a plain attention KV cache holding only the nextn layer(s)
        memory_layers layers;
        layers.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        return create_memory_attn(params, cparams, layers);
    }

    return llama_model_base::create_memory(params, cparams);
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    // without this a head-only draft loads, then walks the null trunk and segfaults
    if (hc_head_norm == nullptr) {
        throw std::runtime_error("this model is an MTP draft head without a trunk; "
                                 "load it as a draft of its target model, not on its own");
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Capability probes for the BF16-stream fused HC ops (the CUDA kernels implement the exact-shape
// BF16 replay; the CPU reference is F32-only).  The probe uses the layer's acting device, so a
// shape/arch the back-end cannot serve keeps the unfused chain instead of building an unsupported op.
static bool hc_mix_stream_supported(const llama_model & model, int il, int64_t n_embd, int64_t hc, int64_t nt,
        ggml_type st, int64_t hc_lr, ggml_type w_dt, ggml_type w_ut, ggml_type w_it, bool has_inject, float eps) {
    ggml_backend_dev_t dev = model.dev_layer(il >= 0 ? il : 0);
    if (dev == nullptr) {
        return false;
    }
    const ggml_init_params params = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }
    const int64_t hc_dim = n_embd*hc;
    ggml_tensor * x        = ggml_new_tensor_3d(ctx, st, n_embd, hc, nt);
    ggml_tensor * w_norm   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hc_dim);
    ggml_tensor * w_down   = ggml_new_tensor_2d(ctx, w_dt, hc_dim, hc_lr);
    ggml_tensor * w_up     = ggml_new_tensor_2d(ctx, w_ut, hc_lr, hc_dim);
    ggml_tensor * w_inject = has_inject ? ggml_new_tensor_2d(ctx, w_it, hc_dim, hc) : nullptr;
    ggml_tensor * op = ggml_hc_mix(ctx, x, w_norm, w_down, w_up, w_inject, hc, eps);
    const bool ok = ggml_backend_dev_supports_op(dev, op);
    ggml_free(ctx);
    return ok;
}

static bool hc_combine_stream_supported(const llama_model & model, int il, int64_t n_embd, int64_t hc, int64_t nt,
        ggml_type st) {
    ggml_backend_dev_t dev = model.dev_layer(il >= 0 ? il : 0);
    if (dev == nullptr) {
        return false;
    }
    const ggml_init_params params = {
        /*.mem_size   =*/ 4*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }
    ggml_tensor * residual  = ggml_new_tensor_3d(ctx, st, n_embd, hc, nt);
    ggml_tensor * block_out = ggml_new_tensor_2d(ctx, st, n_embd, nt);
    ggml_tensor * inject    = ggml_new_tensor_2d(ctx, st, hc, nt);
    ggml_tensor * op = ggml_hc_combine(ctx, residual, block_out, inject, hc);
    const bool ok = ggml_backend_dev_supports_op(dev, op);
    ggml_free(ctx);
    return ok;
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// Returns the mixed [n_embd, T] stream; `inject` gets the [hc, T] scatter weights.
ggml_tensor * llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        ggml_tensor ** inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // the mixer writes the type of the streams: F32 once get_rows has cropped the BF16 residual
    qwen4exp_compute_type ct(ctx0, x->type);
    // decode/verify band (nt <= HC_FUSED_MAX_TOKENS, HC_BF16_MAX_TOKENS for the BF16 mixer): fuse the whole mixer - grouped
    // RMSNorm, gamma scale, both LoRA products with the silu/sigmoid gating, the
    // stream collapse AND the inject product - into one dispatch; the model views the
    // mixed and inject outputs out of the one result. Serving the whole band (not just
    // nt == 1) is required for greedy purity: a verify batch must run the same
    // per-token arithmetic as a single-token decode. The prefill path keeps the
    // unfused chain so its numerics (mmq vs mmvq accumulation) are untouched.
    // The fused op is Q8_0-specific, so other weight types (synthetic/test
    // models) fall back to the generic chain. Inject may be F32 (the mmvf
    // tail of the collapse launch) or Q8_0 (mmvq rows on the down grid).
    // BF16 hc weights (Flash-Next GSQ-RCO): the BF16 variant of the op replays the BF16 chain bit for bit
    // (LLAMA_HC_MIX_BF16=0 keeps the unfused chain)
    static const bool hc_mix_bf16 = [] { const char * e = getenv("LLAMA_HC_MIX_BF16"); return !e || atoi(e) != 0; }();
    // A post-#31028 converter GGUF stores the down and inject products as ONE [hc_down | hc_inject] tensor, so
    // `w_down` is null and the merged branch below does the pair with one GEMM.  The FUSED mixer needs the two
    // weights separately, and a row view of the merged tensor IS that weight: the kernel addresses every weight
    // row packed at ggml_row_size(ne[0]), which a row range of a row-major tensor preserves (ne[0] is the same,
    // so the row pitch is unchanged).  Slice them here so a merged GGUF keeps the decode/verify band fused
    // instead of dropping to the chain (measured -10 % tg128 on GSQ-IQ3_XXS 3 GPU `-sm tensor`).
    // `LLAMA_FUSED_HC_MIX=0` remains the kill switch for both layouts.
    ggml_tensor * w_down_f   = w_down;
    ggml_tensor * w_inject_f = w_inject;
    if (w_down == nullptr) {
        if (w_down_inject != nullptr) {
            const int64_t n_in  = w_down_inject->ne[0];
            const int64_t n_lo  = w_down_inject->ne[1] - hc;
            const size_t  pitch = ggml_row_size(w_down_inject->type, n_in);
            w_down_f   = ggml_view_2d(ctx0, w_down_inject, n_in, n_lo, pitch, 0);
            w_inject_f = ggml_view_2d(ctx0, w_down_inject, n_in, hc,   pitch, (size_t) n_lo*pitch);
        }
    }
    // the buffer probe belongs to the tensor that OWNS the rows (a view has no buffer of its own at graph build)
    const ggml_tensor * w_down_buf = w_down != nullptr ? w_down : w_down_inject;
    // only the GPU backend implements the BF16 variant: hc weights in a host buffer (CPU-only, -ot) keep the chain
    // low rank 320 (Flash-Next) or 256 (Qwen4-35B-A3B), at the n_embd the kernels replay the chain for (hc-mix.cu)
    const bool fused_bf16 = w_down_f != nullptr && hc_mix_bf16 && hc == 4 && (w_down_f->ne[1] == 320 || w_down_f->ne[1] == 256) &&
                            n_embd >= 1024 && hc_dim % 512 == 0 && w_down_f->type == GGML_TYPE_BF16 && w_up->type == GGML_TYPE_BF16 &&
                            (w_inject_f == nullptr || w_inject_f->type == GGML_TYPE_BF16) &&
                            w_down_buf->buffer != nullptr && !ggml_backend_buffer_is_host(w_down_buf->buffer);
    // Q6_K up rows (Unsloth UD-IQ4_XS: hc_*_up Q6_K beside a Q8_0 down/inject) at low rank 256: the CUDA exact
    // rows kernel has a Q6_K arm and the CPU reference handles the pair; a host buffer keeps the CPU-only path on
    // its chain, as for the BF16 variant.  Both fused Q8_0-up (r566/A2) and Q6_K-up (r564/A1) mixers replay the
    // unfused chain bit for bit (exact per-arch Q8_0 ksplit dots and up butterfly, non-contracted collapse matching
    // DSV4_HC_PRE after r566); LLAMA_HC_MIX_Q6K=0 keeps the chain for the Q6_K pair, LLAMA_FUSED_HC_MIX=0 for both.
    static const bool hc_mix_q6k = [] { const char * e = getenv("LLAMA_HC_MIX_Q6K"); return !e || atoi(e) != 0; }();
    const bool up_q6k = hc_mix_q6k && w_up->type == GGML_TYPE_Q6_K && w_up->ne[0] == 256 && w_up->ne[1] == hc_dim &&
                        w_up->nb[1] == ggml_row_size(GGML_TYPE_Q6_K, 256) && w_down_f != nullptr &&
                        w_down_f->ne[1] == 256 && hc == 4 && n_embd % 32 == 0 &&
                        (w_inject_f == nullptr || w_inject_f->type == GGML_TYPE_Q8_0) &&
                        w_up->buffer != nullptr && !ggml_backend_buffer_is_host(w_up->buffer) &&
                        w_down_buf->buffer != nullptr && !ggml_backend_buffer_is_host(w_down_buf->buffer);
    // The fused HC ops take F32 or BF16 streams (the BF16 stream form replays the unfused BF16 chain's
    // per-op BF16 roundings); shapes/back-ends without the BF16-stream kernels keep the unfused chain.
    const bool fused_q = w_down_f != nullptr && w_down_f->type == GGML_TYPE_Q8_0 && (w_up->type == GGML_TYPE_Q8_0 || up_q6k) &&
                         (w_inject_f == nullptr || w_inject_f->type == GGML_TYPE_F32 || w_inject_f->type == GGML_TYPE_Q8_0);
    bool fused_ok = false;
    if (x->type == GGML_TYPE_F32) {
        fused_ok = fused_bf16 || fused_q;
    } else if (x->type == GGML_TYPE_BF16) {
        if (fused_bf16) {
            fused_ok = hc_mix_stream_supported(model, il, n_embd, hc, nt > 0 ? nt : 1, GGML_TYPE_BF16, w_down_f->ne[1],
                    GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16, w_inject_f != nullptr, hparams.f_norm_rms_eps);
        } else if (fused_q && (w_inject_f == nullptr || w_inject_f->type == GGML_TYPE_Q8_0)) {
            fused_ok = hc_mix_stream_supported(model, il, n_embd, hc, nt > 0 ? nt : 1, GGML_TYPE_BF16, w_down_f->ne[1],
                    GGML_TYPE_Q8_0, w_up->type, GGML_TYPE_Q8_0, w_inject_f != nullptr, hparams.f_norm_rms_eps);
        }
    }
    // nt == 0 appears in the reservation-only graphs (the old nt == 1 gate excluded them).
    // The band covers decode AND short prefill chunks: a <= HC_FUSED_MAX_TOKENS-token batch
    // cannot be told apart from a verify batch, and both must use the decode arithmetic.
    if (nt > 0 && nt <= (fused_bf16 ? HC_BF16_MAX_TOKENS : HC_FUSED_MAX_TOKENS) && cparams.fused_hc_mix && fused_ok) {
        // w_inject == nullptr only for the head call (il = -1): no tail
        ggml_tensor * dst_t = ggml_hc_mix(ctx0, x, w_norm, w_down_f, w_up, w_inject_f,
                hc, hparams.f_norm_rms_eps);
        const int64_t out_n = n_embd + (w_inject_f ? hc : 0);
        // planar output (BF16 and Q8_0 mixers): mixed [n_embd, nt] then inject [hc, nt], both contiguous, so the
        // verify band needs no ggml_cont of the mixed head; byte-identical at nt == 1.  One switch for both layouts
        // (LLAMA_HC_MIX_PLANAR=0).  A Q8_0 mixer only takes it with its hc weights in a GPU buffer, because only the
        // GPU backend implements the planar layout (the CPU op asserts the packed one).
        static const bool planar_env = [] { const char * e = getenv("LLAMA_HC_MIX_PLANAR"); return !e || atoi(e) != 0; }();
        const bool planar_q8 = !fused_bf16 && w_down_buf->buffer != nullptr && !ggml_backend_buffer_is_host(w_down_buf->buffer);
        const bool planar = planar_env && (fused_bf16 || planar_q8) && w_inject_f != nullptr;
        if (planar) {
            ggml_hc_mix_set_planar(dst_t);
        }
        ggml_tensor * mixed;
        if (planar) {
            mixed = ggml_view_2d(ctx0, dst_t, n_embd, nt, ggml_row_size(dst_t->type, n_embd), 0);
        } else if (w_inject_f) {
            // mixed = the head of dst [n_embd]; inject = the tail [hc]
            mixed = ggml_view_2d(ctx0, dst_t, n_embd, nt,
                    ggml_row_size(dst_t->type, out_n), 0);
            // the head view is strided (its row also holds the inject tail), and the
            // batched consumers (build_moe_ffn) reshape their input, so the verify
            // band needs a contiguous copy; nt == 1 does not take that path, so the
            // decode graph keeps the view untouched.  A contiguous copy preserves
            // the values bit for bit, so decode and verify stay identical.
            if (nt > 1) {
                mixed = ggml_cont(ctx0, mixed);
            }
        } else {
            mixed = dst_t;
        }
        cb(mixed, "hc_mixed", il);
        if (inject && w_inject_f) {
            *inject = planar
                ? ggml_view_2d(ctx0, dst_t, hc, nt, ggml_row_size(dst_t->type, hc), ggml_row_size(dst_t->type, n_embd*nt))
                : ggml_view_2d(ctx0, dst_t, hc, nt,
                    ggml_row_size(dst_t->type, out_n), ggml_row_size(dst_t->type, n_embd));
            cb(*inject, "hc_inject", il);
        } else if (inject) {
            *inject = nullptr;
        }
        return mixed;
    }

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // "norm" keeps the first op of the layer on the layer's device, so only the residual crosses a device boundary
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    if (inject && w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo      = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        // The inject slice is a STRIDED view of the merged GEMM (its rows also hold the hc_down tail), and
        // build_hc_combine pins whatever it is handed.  Materialize it contiguous: the combine+norm fusion
        // then reads a tensor that owns its buffer and is pinned (see the matcher's w_ok), which is what
        // lets a merged-tensor GGUF take the same fusion a separate-tensor one does.  A `cont` is a plain
        // row copy -- the values (and so the chain's result) are unchanged bit for bit.
        *inject = ggml_cont(ctx0, ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo)));
        cb(*inject, "hc_inject", il);
    } else {
        // SEPARATE-tensor GGUF (pre-#31028): emit the inject product right behind the down product and
        // expand both here, so the two BF16 GEMMs that read the SAME F32 `xn` are adjacent in the graph.
        // The CUDA BF16 GEMM path caches one converted src1 (`bf16_src1_cache`, block 10) and the fused
        // combine+norm writes that BF16 copy of `xn` in its own pass, so an adjacent pair converts
        // [hc*n_embd, n_tok] once (or not at all) while a distant one converts it again.  Emission order is
        // what decides it: upstream's #31028 shape emits the inject GEMM after the gate product, whose src1
        // is the silu output, which evicts the entry -- measured on Flash-Next GSQ-IQ3_XXS (3 GPU
        // `-sm tensor`, pp8192) as 2x the `convert_unary_cont_vec4<float, bf16>` launches and 274 vs 97 ms
        // of them in one pp2048 pass, i.e. -2.7 % prefill.  `ggml_build_forward_expand` order, not node
        // creation order, is what lands the node in the graph, hence the explicit expansion.
        lo = build_lora_mm(w_down, xn);
        if (inject) {
            ggml_build_forward_expand(gf, lo);
            // the trailing block of upstream's chain is folded in here; `inject` is only non-null when
            // this branch also means !w_down_inject (see the merged branch above)
            *inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
            cb(*inject, "hc_inject", il);
            ggml_build_forward_expand(gf, *inject);
        }
        lo = ggml_scale(ctx0, lo, 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    // F16 and F32 weights write F32 also with BF16 streams
    ggml_tensor * gate = qwen4exp_to_type(ctx0, build_lora_mm(w_up, lo), x->type);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op (exact to the MUL -> SIGMOID -> ADD -> SCALE chain)
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    return mixed;
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    block_out = qwen4exp_to_type(ctx0, block_out, residual->type);
    inject    = qwen4exp_to_type(ctx0, inject,    residual->type);

    // decode/verify band (nt <= HC_FUSED_MAX_TOKENS, HC_BF16_MAX_TOKENS for a BF16-mixer model): fuse the whole residual
    // combine into one dispatch, so a verify batch runs the same per-token
    // arithmetic as a single-token decode (see HC_FUSED_MAX_TOKENS above).
    // The prefill path keeps the unfused chain (its mmq-era numerics are
    // irrelevant here - combine is elementwise - but the chain must stay
    // identical for the prefill gates).
    // nt == 0: reservation-only graph (see build_hc_mix)
    // a BF16-mixer model (its mixers run the fused op up to HC_BF16_MAX_TOKENS) fuses the combine over the same band
    const bool bf16_hc = model.hc_head_down != nullptr && model.hc_head_down->type == GGML_TYPE_BF16;
    const bool stream_ok = residual->type == GGML_TYPE_F32 ||
        (residual->type == GGML_TYPE_BF16 &&
         hc_combine_stream_supported(model, il, n_embd, hc, nt > 0 ? nt : 1, GGML_TYPE_BF16));
    if (stream_ok && nt > 0 && nt <= (bf16_hc ? HC_BF16_MAX_TOKENS : HC_FUSED_MAX_TOKENS) && cparams.fused_hc_combine) {
        ggml_tensor * cur = ggml_hc_combine(ctx0, residual, block_out, inject, hc);
        cb(cur, "hc_combine", il);
        return cur;
    }

    // block_out and inject die at this combine; keep their buffers from being handed to the
    // next grouped norm output (the backend fuses combine + norm into one kernel whose blocks
    // all read block_out/inject while writing their own stream of the norm output, so the two
    // must not alias). Ported from the halo-box reference: with the buffers pinned, the fused
    // kernel can read the NARROW block_out base directly (block_out_hc=false) and the standalone
    // hc-wide REPEAT materialization (a ~80MB tensor per combine at pp2048) is absorbed into the
    // fusion window instead of dispatching.
    // Pinning block_out as a graph output keeps every layer's block output allocated until the end
    // of the graph (~20 MiB per layer at -ub 2048, ~1.9 GiB in all), which is what limited -ub at
    // 256K.  The CUDA combine+norm matcher checks the fused outputs against block_out at run time
    // and reads block_out from a copy when one of them reuses its buffer, so the pin is not needed.
    // LLAMA_HC_PIN_BLOCK_OUT=1 restores it for A/B.  inject is tiny and stays pinned.
    static const bool pin_block_out = [] { const char * e = getenv("LLAMA_HC_PIN_BLOCK_OUT"); return e != nullptr && atoi(e) != 0; }();
    if (pin_block_out) {
        ggml_set_output(block_out);
    }
    ggml_set_output(inject);

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    // Emit the block output first and the scatter-weight chain right after it, so that
    // scale -> sigmoid -> scale -> repeat -> mul -> add is one contiguous node run that
    // backends can fuse into a single kernel.
    ggml_build_forward_expand(gf, block_out);
    ggml_build_forward_expand(gf, w);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);
        // Emit the scatter-weight VIEW before the block_out REPEAT so the fusion window
        // repeat -> mul -> add -> rms -> mul(gamma) is contiguous.  Otherwise the w view lands
        // between the repeat and the mul (mul expands src[0]=repeat before src[1]=w) and
        // ggml_can_fuse_subgraph_ext rejects the window on its external view_src, so the
        // hc_combine_norm matcher never fires.
        ggml_build_forward_expand(gf, w);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    // upstream #30160: build the PLE gather and the embedding adjacent, before any other input,
    // so they land in the same graph split
    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding, in the activation type
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, qwen4exp_to_type(ctx0, inpL, cparams.act_type), n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor).  Upstream
    // 10f340d1a; without it the REPEAT stays on the CPU when the PLE gather is a CPU node and the
    // meta splitter views a host-resident reshaped node.
    ggml_build_forward_expand(gf, res_hc);

    // set on the last layer when the full-row residual for the unmasked MTP export is
    // built as a second tail, so the logits tail can stay gathered (see below)
    ggml_tensor * res_hc_export = nullptr;

    // sequence parallelism (see qwen4exp_seqpar_enabled): res_split = res_hc holds this device's tokens only
    const bool seqpar = qwen4exp_seqpar_enabled(model, cparams, n_tokens);
    const int  sp_rs  = seqpar ? qwen4exp_seqpar_rs_mask() : 0;
    bool res_split    = false;
    int  n_sp_scatter = 0;
    int  n_sp_gather  = 0;
    // token_scatter / all_gather land in the graph right behind their source: a reduce-scatter needs the
    // scatter to be the node after the partial sum's reduce point
    auto sp_scatter = [&](ggml_tensor * t, bool rs) {
        t = ggml_token_scatter(ctx0, t, rs);
        ggml_build_forward_expand(gf, t);
        n_sp_scatter++;
        return t;
    };
    // the per-layer hc_mixed gathers ship F32 by default: the exact wire is bit-identical to LLAMA_SEQPAR=0
    // (A5).  LLAMA_SEQPAR_GATHER_BF16=1 selects the opt-in lossy bf16 wire (it rounds its activation to bf16,
    // exactly as its F32-wire round-only control GGML_SEQPAR_GATHER_ROUND=1); the residual-stream gathers stay F32.
    static const int sp_wire = [] { const char * e = getenv("LLAMA_SEQPAR_GATHER_BF16"); return e != nullptr && atoi(e) != 0 ? 1 : 0; }();
    auto sp_gather = [&](ggml_tensor * t, int wire = 0) {
        t = ggml_all_gather_wire(ctx0, t, wire);
        ggml_build_forward_expand(gf, t);
        n_sp_gather++;
        return t;
    };

    for (int il = 0; il < n_layer; ++il) {
        // Export the layer input only when a drafter taps it (dflash/dspark set these from the head's
        // target_layers): the tap wants the n_embd-wide mean over the hc streams, not the wide residual
        // (upstream #30927 lands the same collapse as hc_stream_mean).  Gated, so a graph that taps
        // nothing (plain decode, MTP, QSA) gains no node at all.
        const bool tap_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];

        if (tap_layer_inp && !cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        // sequence parallelism: the PLE conv mixes tokens and the last layer drops output rows, so those run
        // on the gathered streams; every other layer keeps them token-split
        const bool sp_layer = seqpar && il < n_layer - 1;

        if (hparams.is_ple(il)) {
            if (res_split) {
                res_hc    = sp_gather(res_hc);
                res_split = false;
            }
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        if (sp_layer && !res_split) {
            res_hc    = sp_scatter(res_hc, false);
            res_split = true;
        } else if (!sp_layer && res_split) {
            res_hc    = sp_gather(res_hc);
            res_split = false;
        }

        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                &inject, il);

        if (res_split) {
            // the feature-split projections need every token
            cur = sp_gather(cur, sp_wire);
        }

        if (tap_layer_inp && cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, cur, inp_pos, sections, il);
        }

        if (res_split) {
            // the partial attention output: reduce-scattered by tokens (or all-reduced and sliced)
            cur = sp_scatter(cur, (sp_rs & 1) != 0);
        }

        // The last layer's tail is always computed on the gathered output rows, so the
        // logits path is bit-identical to `--spec-type none` (a plain decode gathers here
        // too).  An unmasked MTP export additionally needs a hidden row for *every* token,
        // so when this prefill chunk drops rows it gets a second, full-row tail whose
        // result is exported as t_h_nextn.  Running the logits off the full-row tail
        // instead shifts the last-position logits by a ULP (the wide ffn's reduction order
        // depends on the batch width).  A decode/verify batch drops no rows
        // (n_outputs == n_tokens), so nothing is duplicated there.
        const bool mtp_export_defer = il == n_layer - 1 && inp_out_ids &&
                cparams.embeddings_nextn && !cparams.embeddings_nextn_masked &&
                n_outputs < n_tokens && !params.nextn_tail_skip;

        ggml_tensor * res_hc_full = nullptr;
        ggml_tensor * cur_full    = nullptr;
        ggml_tensor * inject_full = nullptr;
        if (mtp_export_defer) {
            res_hc_full = res_hc;
            cur_full    = cur;
            inject_full = inject;
        }

        if (il == n_layer - 1 && inp_out_ids) {
            // everything below is per token, so drop the rows that produce no output
            cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);
            inject = ggml_get_rows(ctx0, inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        cur = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                &inject, il);

        if (res_split) {
            // shared expert on the local tokens, router + routed MoE on all of them
            cur = build_layer_ffn(cur, il, sp_gather(cur, sp_wire), (sp_rs & 2) != 0);
            n_sp_scatter++;
        } else {
            cur = build_layer_ffn(cur, il);
        }
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        res_hc = build_cvec(res_hc, il);
        cb(res_hc, "l_last", il);

        if (mtp_export_defer) {
            // second, full-row tail: the unmasked MTP export only.  It does not feed the
            // logits (those come from the gathered tail above).
            ggml_tensor * res_hc_x = build_hc_combine(res_hc_full, cur_full, inject_full, il);
            ggml_tensor * cur_x    = build_hc_mix(res_hc_x,
                    model.layers[il].hc_ffn_norm,
                    model.layers[il].hc_ffn_down,
                    model.layers[il].hc_ffn_up,
                    model.layers[il].hc_ffn_inject,
                    model.layers[il].hc_ffn_down_inject,
                    &inject_full, il);
            cur_x = build_layer_ffn(cur_x, il);
            res_hc_export = build_hc_combine(res_hc_x, cur_x, inject_full, il);
        }
    }

    GGML_ASSERT(!res_split);
    if (seqpar) {
        if (qwen4exp_seqpar_log_first(cparams, 5)) {
            LLAMA_LOG_INFO("%s: sequence parallelism (LLAMA_SEQPAR) on: T = %lld, %d token_scatter + %d all_gather "
                           "nodes per graph, reduce-scatter mask %d\n", __func__, (long long) n_tokens, n_sp_scatter,
                           n_sp_gather, sp_rs);
        }
    }

    // The MTP head consumes the wide residual before the head mixer collapses it. Export the
    // combine result itself rather than a reshape of it: a pure view gets no backend
    // assignment from the scheduler, and the readback in llama_context looks one up. It is
    // contiguous, so [n_embd, hc, rows] already has the [n_embd_out, rows] layout the reader
    // expects.  A masked export uses the gathered tail (rows already collapsed); an
    // unmasked one uses the separate full-row tail built above.
    if (cparams.embeddings_nextn) {
        ggml_tensor * h_nextn = res_hc_export ? res_hc_export : res_hc;
        cb(h_nextn, "h_nextn", -1);
        // the separate full-row export tail is not on the logits path, so it has to be
        // expanded explicitly (ggml_set_output() alone does not add it to the graph)
        ggml_build_forward_expand(gf, h_nextn);
        res->t_h_nextn = h_nextn;
    }

    // the final mixer is the output norm: there is no separate one
    ggml_tensor * cur = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, nullptr, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for qwen4exp.
//
// The head folds the next token's embedding into the trunk's wide hyper-connection residual,
// runs one trunk-shaped block (dense attention + MoE, wrapped in hyper-connections) over it,
// and collapses the result with its own mixer before reusing the trunk's LM head. The wide
// post-block residual is exported as t_h_nextn so the speculative driver can feed it straight
// back in for the next draft step.
//
// The block attends densely (the GGUF gives it compress_ratio 0; the indexer tensors it
// carries are dead weight), so this mirrors the trunk's dense full-attention branch. The head
// still rides the fused decode ops: build_hc_mix/build_hc_combine collapse to GGML_OP_HC_MIX /
// GGML_OP_HC_COMBINE for single-token decodes, so a draft step is one fused dispatch per HC
// module.
llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build_t{}) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN4EXP MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN4EXP MTP currently only supports a single MTP block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    GGML_ASSERT(hparams.n_embd_out()   == (uint32_t) hc_dim && "QWEN4EXP MTP hidden width mismatch");
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) hc_dim && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj     && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm       && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm       && "MTP block missing nextn.hnorm");
    GGML_ASSERT(layer.nextn.hc_head_norm && "MTP block missing nextn.hc_head_norm");
    GGML_ASSERT(layer.hc_attn_norm      && "MTP block missing hc_attn_norm");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());
    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;
        if (tok_embd_w == nullptr) {
            tok_embd_w = qwen4exp_shared_model(cparams, model, "token_embd.weight").tok_embd;
        }
        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        // upstream #29622: a raw-embedding batch has no tokens to gather from
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    // the MTP hidden state, flat [hc_dim, n_tokens]: upstream's MTP graphs normalise this tensor directly,
    // and it must be captured BEFORE the input is moved into the result (inp is null afterwards).
    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // The MTP context is a hybrid-idx memory when create_memory chose the sparse draft, so the draft
    // head can use the same sparse attention path as the trunk - one QSA call per target chunk, as the
    // reference does.  Otherwise (LLAMA_MTP_SPARSE=0, or a granted draft KV window) it is a plain KV
    // cache: follow the memory type actually built rather than re-deciding here.
    llm_graph_input_attn_kv * inp_attn = nullptr;
    const llama_memory_hybrid_idx_context * mctx_hyb = nullptr;
    if (dynamic_cast<const llama_memory_hybrid_idx_context *>(mctx) != nullptr) {
        auto * inp_hyb = build_inp_mem_hybrid();
        const auto * m = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);
        if (m->get_idx() != nullptr) {
            mctx_hyb = m;
            inp_attn = inp_hyb->get_attn();
            // the MTP graph has no recurrent layers, so the hybrid input's recurrent tensors are
            // never used and the allocator skips them - set_input would then hit a null buffer.
            // Give them a trivial use.
            auto * rs = inp_hyb->get_recr();
            for (ggml_tensor * t : { rs->s_copy, rs->s_copy_main, rs->s_copy_tail }) {
                if (t) { ggml_build_forward_expand(gf, ggml_scale(ctx0, ggml_cast(ctx0, t, GGML_TYPE_F32), 0.0f)); }
            }
        }
    }
    if (!inp_attn) { inp_attn = build_attn_inp_kv(); }

    ggml_tensor * h_norm;
    if (qwen4exp_mtp_hnorm_grouped()) {
        // grouped form (the default): the RMS reduces over one stream (ne[0] = n_embd) and the [hc_dim] gamma
        // then scales the flattened row, which is build_hc_mix's normalisation of a hyper-connection input
        h_norm = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), hparams.f_norm_rms_eps);
        h_norm = ggml_mul(ctx0, ggml_reshape_2d(ctx0, h_norm, hc_dim, n_tokens), layer.nextn.hnorm);
    } else {
        // whole-width form (upstream's, LLAMA_MTP_HNORM_GROUPED=0): one RMS over ne[0] = hc*n_embd, then the
        // same gamma
        h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    }
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    // the token embedding is shared across the streams, so broadcast it to hc copies
    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    ggml_tensor * inject = nullptr;
    ggml_tensor * cur = build_hc_mix(res_hc,
            layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject,
            layer.hc_attn_down_inject, &inject, il);
    cb(cur, "mtp_hc_attn_pre", il);

    // ---- dense attention, mirroring the trunk's full-attention branch ----
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * Qcur_full = build_lora_mm(layer.wq, cur);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    ggml_tensor * Kcur = build_lora_mm(layer.wk, cur);
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    ggml_tensor * Vcur = build_lora_mm(layer.wv, cur);
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    // IMRoPE, same convention and freq_base as the trunk
    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(Qcur, "mtp_Qcur", il);
    cb(Kcur, "mtp_Kcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (mctx_hyb) {
        const int64_t r        = hparams.dsv4_compress_ratios[il];
        const int64_t n_kv_idx = mctx_hyb->get_idx()->get_n_kv();
        const int64_t width    = (int64_t) hparams.indexer_top_k + r - 1;
        ggml_tensor * top_k = nullptr;
        if (!qwen4exp_qsa_off() && r > 0 && n_kv_idx > width &&
                qwen4exp_mtp_sparse_arm(n_tokens, n_kv_idx, mctx_hyb, cparams, hparams)) {
            // pass the cell-indexed QSA mask (never the row-indexed self_attn_mask.raw under
            // fused_kv_rows); when derived_vis is active, build_qsa_top_k leaves it unreferenced
            top_k = build_qsa_top_k(mctx_hyb, cur, inp_pos,
                    qsa_get_cell_kq_mask(*this, inp_attn->mctx, inp_attn->self_attn_mask, qsa_inps), sections, il);
        } else if (!qwen4exp_qsa_off() && r > 0) {
            // keep the indexer cache complete for the first selective ubatch
            build_qsa_store_k(mctx_hyb, cur, il);
        }
        if (top_k) {
            cur = build_attn_qsa(inp_attn, Qcur, Kcur, Vcur, top_k, kq_scale, il);
        } else {
            cur = build_attn(inp_attn, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        }
    } else {
        cur = build_attn(inp_attn,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "mtp_attn_pregate", il);

    cur = build_mul_act(cur, ggml_sigmoid(ctx0, gate));
    cb(cur, "mtp_attn_gated", il);

    cur = build_lora_mm(layer.wo, cur);
    cb(cur, "mtp_attn_out", il);

    if (inp_out_ids) {
        cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);
        inject = ggml_get_rows(ctx0, inject, inp_out_ids);

        res_hc = ggml_reshape_2d(ctx0, res_hc, hc_dim, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    res_hc = build_hc_combine(res_hc, cur, inject, il);
    cb(res_hc, "mtp_hc_attn_post", il);

    // ---- MoE, identical to the trunk's build_layer_ffn ----
    cur = build_hc_mix(res_hc,
            layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject,
            layer.hc_ffn_down_inject, &inject, il);
    cb(cur, "mtp_hc_ffn_pre", il);

    cur = build_layer_ffn(cur, il);
    cb(cur, "mtp_ffn_out", il);

    res_hc = build_hc_combine(res_hc, cur, inject, il);
    cb(res_hc, "mtp_hc_ffn_post", il);

    // The next draft step re-enters here, so export the wide stream before it is collapsed.
    // As in the trunk, export the combine result rather than a reshape view of it.
    cb(res_hc, "h_nextn", -1);
    res->t_h_nextn = res_hc;

    // the head's own mixer collapses the streams and doubles as the output norm
    cur = build_hc_mix(res_hc,
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, nullptr, -1);
    cb(cur, "mtp_hc_head", -1);

    // deliberately no res->t_embd: it would be n_embd wide while the context sizes its
    // embedding buffer by n_embd_out (the wide stream). The driver reads t_h_nextn instead.

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    if (head_w == nullptr) {
        const llama_model & other = qwen4exp_shared_model(cparams, model, "output.weight");
        head_w = other.output;
        GGML_ASSERT(head_w && "QWEN4EXP MTP: the target model has no LM head to borrow");
    }

    if (mtp_draft != nullptr && head_w == mtp_draft->src && n_outputs == 1) {
        // --spec-draft-mtp-vocab: this context drafts over a row subset of the LM head and scatters
        // its logits into a full-vocab row of -inf (as in the qwen35/qwen35moe MTP graphs). Only the
        // draft changes; the target still verifies against the full vocabulary. head_w may be the head
        // borrowed from the target model (shared-NextN sidecar without its own output.weight): the
        // context hook builds the subset from that same head, so src identifies both shapes.
        GGML_ASSERT(mtp_draft->n_keep == cparams.mtp_draft_vocab);
        const int64_t n_sel = mtp_draft->head->ne[1];
        const int64_t n_row = head_w->ne[1];
        ggml_tensor * sub = build_lora_mm(mtp_draft->head, cur);
        cur = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_row), -INFINITY);
        cur = ggml_set_rows(ctx0, cur, ggml_reshape_2d(ctx0, sub, 1, n_sel), mtp_draft->ids);
        cur = ggml_reshape_2d(ctx0, cur, n_row, 1);
    } else {
        cur = build_lora_mm(head_w, cur);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                    int64_t   n_seq_tokens,
                    int64_t   n_seqs,
                        int   il) {

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return build_mul_act(normalized, gated);
}

// the cells that ggml_top_k_mask keeps, as one list per group of n_group rows for ggml_flash_attn_ext_rows
// internal op "ggml_internal_top_k_rows", see ggml_compute_forward_top_k_rows in ggml-cpu/ops.cpp
static ggml_tensor * qsa_top_k_rows(
        ggml_context * ctx,
         ggml_tensor * top_k,
         ggml_tensor * score,
         ggml_tensor * blocks,
         ggml_tensor * extra,
             int64_t   n_kv,
             int64_t   n_res,
             int64_t   n_group,
           ggml_type   type) {
    GGML_ASSERT(type == GGML_TYPE_I32 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32 && score->type == GGML_TYPE_F32);
    GGML_ASSERT(blocks->type == GGML_TYPE_I32 && extra->type == GGML_TYPE_I32);
    GGML_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    GGML_ASSERT(extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]);
    GGML_ASSERT(blocks->ne[1] == score->ne[0] && blocks->ne[2] == 1 && blocks->ne[3] == 1);
    GGML_ASSERT(n_kv > 0 && n_kv <= INT32_MAX);
    GGML_ASSERT(n_group >= 1 && n_group <= 32);
    GGML_ASSERT(n_res >= std::min(blocks->ne[1], n_group*top_k->ne[0])*blocks->ne[0] + n_group*extra->ne[0]);

    const int64_t n_grp1 = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t ne1    = type == GGML_TYPE_I32 ? n_grp1 : n_grp1*n_group;

    ggml_tensor * args[] = { top_k, score, blocks, extra };
    ggml_tensor * res = ggml_custom_4d(ctx, type, n_res, ne1, top_k->ne[2], top_k->ne[3], args, 4,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));

    return res;
}

// no-memory kpool layout inputs for clef-2 (in-memory delivery QSA is llm_graph_input_qsa)
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        set_input_no_mem(ubatch);
    }

    void set_input_no_mem(const llama_ubatch * ubatch) {
        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t n_pool   = pool_mask->ne[0];

        GGML_ASSERT(n_kv >= n_tokens && pool_mask->ne[1] == n_tokens);

        std::vector<int32_t> pidx(kpool*n_pool, n_kv);
        std::vector<int32_t> tidx((kpool - 1)*n_tokens, n_kv);
        std::vector<int32_t> ppos(4*n_pool, 0);

        std::vector<llama_seq_id> pool_seq;
        std::vector<int32_t>      pool_last;

        std::map<llama_seq_id, std::vector<int32_t>> open;
        for (int32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            auto & members = open[s];
            members.push_back(i);

            if ((int64_t) members.size() < kpool) {
                std::copy(members.begin(), members.end(), tidx.begin() + i*(kpool - 1));
                continue;
            }

            const int64_t b = pool_seq.size();
            GGML_ASSERT(b < n_pool);
            std::copy(members.begin(), members.end(), pidx.begin() + b*kpool);
            for (int64_t k = 0; k < 4; ++k) {
                ppos[k*n_pool + b] = ubatch->pos[k*n_tokens + members[0]];
            }
            pool_seq.push_back(s);
            pool_last.push_back(i);
            members.clear();
        }

        std::vector<ggml_fp16_t> mask(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t i = 0; i < n_tokens; ++i) {
            for (size_t b = 0; b < pool_seq.size(); ++b) {
                if (pool_seq[b] == ubatch->seq_id[i][0] && pool_last[b] <= i) {
                    mask[i*n_pool + b] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }

        ggml_backend_tensor_set(pool_mask,    mask.data(), 0, ggml_nbytes(pool_mask));
        ggml_backend_tensor_set(pool_idxs,    pidx.data(), 0, ggml_nbytes(pool_idxs));
        ggml_backend_tensor_set(tail_idxs,    tidx.data(), 0, ggml_nbytes(tail_idxs));
        ggml_backend_tensor_set(new_pool_pos, ppos.data(), 0, ggml_nbytes(new_pool_pos));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.mctx == nullptr && pool_mask->ne[1] == params.ubatch.n_tokens;
    }

    static uint32_t n_sel_rows(uint32_t n_sel, uint32_t n_group) {
        return n_group*GGML_PAD(n_sel, 256);
    }

    ggml_tensor * pool_idxs      = nullptr;
    ggml_tensor * pool_mask      = nullptr;
    ggml_tensor * tail_idxs      = nullptr;
    ggml_tensor * new_pool_pos   = nullptr;

    const llama_memory_hybrid_idx_context * mctx = nullptr;
    const uint32_t kpool;
    uint32_t n_sel   = 0;
    uint32_t n_kv    = 0;
    uint32_t n_group = 0;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool_no_mem() {
    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = std::max<uint32_t>(n_tokens / kpool, 1);

    auto inp = std::make_unique<llm_graph_input_kpool>(nullptr, kpool);

    inp->pool_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask    = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_pool);
    for (ggml_tensor * t : { inp->pool_idxs, inp->pool_mask, inp->tail_idxs, inp->new_pool_pos }) {
        ggml_set_input(t);
        ggml_build_forward_expand(gf, t);
    }

    inp->n_kv  = GGML_PAD(n_tokens, 256);
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel_no_mem(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_mask->ne[0];

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // the indexer keys, scores and selection are F32: the top-k block choice is discrete
    qwen4exp_compute_type ct(ctx0, GGML_TYPE_F32);

    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_pad(ctx0, k_raw, 0, inp_kpool->n_kv + 1 - n_tokens, 0, 0);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * rows = ggml_get_rows(ctx0, k_raw, ggml_reshape_1d(ctx0, inp_kpool->pool_idxs, kpool*n_pool));
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_pool);

    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_pool, rows->nb[2], i*rows->nb[1]);
        pooled = pooled ? ggml_add(ctx0, pooled, slice) : ggml_cont(ctx0, slice);
    }
    pooled = ggml_scale(ctx0, pooled, 1.0f/(float) kpool);
    pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    pooled = build_rope(pooled, inp_kpool->new_pool_pos, il);
    cb(pooled, "indexer_k", il);

    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, nullptr, il);
}

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_mask(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           pooled,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        ggml_tensor **          sel_rows,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = pooled->ne[2];

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask);
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool);
    cb(top_k, "indexer_top_k", il);

    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    if (inp_kpool->n_group > 0) {
        GGML_ASSERT(sel_rows != nullptr);
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        const int64_t n_group = inp_kpool->n_group;
        const int64_t n_res   = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group);

        *sel_rows = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, GGML_TYPE_I32);
        cb(*sel_rows, "indexer_sel_rows", il);

        ggml_tensor * sel = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, type_mask);
        cb(sel, "indexer_sel", il);

        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, *sel_rows, il});
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sel,       il});

        return sel;
    }

    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs);
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens));
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k);
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0);

    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// store-only subset of the QSA layout inputs: the dense shortcut below the selection width still
// caches this ubatch's raw indexer keys (build_input_k_idxs + cpy_k), so scoring can start
// seamlessly once the context passes top_k + ratio - 1
class llama_model_qwen4exp::llm_graph_input_qsa_k : public llm_graph_input_i {
public:
    llm_graph_input_qsa_k(const llama_memory_hybrid_idx_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_qsa_k() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        return k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    ggml_tensor * k_idxs = nullptr;   // I32 [n_tokens]

    const llama_memory_hybrid_idx_context * mctx;
};

void llama_model_qwen4exp::graph::build_qsa_store_k(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *                           cur,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;

    if (qsa_k_inp == nullptr) {
        auto inp = std::make_unique<llm_graph_input_qsa_k>(mctx_hyb);
        inp->k_idxs = mctx_idx->build_input_k_idxs(ctx0, ubatch);
        qsa_k_inp = inp.get();
        res->add_input(std::move(inp));
    }

    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    cb(k_raw, "indexer_k_raw", il);

    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k_raw, qsa_k_inp->k_idxs, il));
}

// QSA attends to a budget of whole blocks of compress_ratio tokens, plus the incomplete tail
// one mean-pooled indexer key scores each block; set_input resolves the cache layout
//
// The per-block half of the bias is derived in-kernel from blk_idx/blk_tail by default (see
// build_qsa_top_k); GGML_QSA_DERIVED_BIAS=0 restores the uploaded tensor for A/B validation.
static int qwen4exp_derived_bias_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_QSA_DERIVED_BIAS");
        return env == nullptr ? 1 : std::atoi(env);
    }();
    return mode;
}

// The QSA indexer score chain materialises an [n_blocks * n_idx_h, n_tps, n_stream] F32 tensor,
// which at ctx 204800 / ub 2048 is 1.6 GB per layer - the largest single allocation in the graph.
// build_qsa_top_k keeps the relu before the 4-D reshape and assembles the block dimension in
// chunks by default; GGML_QSA_SCORE_MEM=0 restores the plain chain for A/B.
static bool qwen4exp_score_mem_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_QSA_SCORE_MEM");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

// The per-cell half of the same bias (the attention mask) is derived from two compact keys as
// well: cell_vis is a cell's compaction key (-1 for an empty or foreign cell) and q_vis is the
// query's key, and a cell is visible iff 0 <= cell_vis <= q_vis.  GGML_QSA_DERIVED_VIS=0 keeps
// the uploaded mask as the additive for A/B.  The mask tensor stays allocated until the flash
// attention derives the same value, so this is a drop-in equivalent on its own.
static bool qwen4exp_derived_vis_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_QSA_DERIVED_VIS");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

// The prefill derived-visibility gate, expressed WITHOUT the mask tensor, because the derived
// path must not create the mask at all (that is the -800 MiB win: an unreachable mask is left
// unallocated by the gallocr and then aborted on by a buffer query elsewhere).  It is exactly
// the predicate blk_bias checks against the mask's shape - the mask is always
// [n_kv, n_tps, 1, n_stream] for this model - so both paths agree by construction.
// the QSA sparse (fused, top-k only) flash attention is the DEFAULT path; LLAMA_QSA_SPARSE_FA=0
// selects the dense masked path, which still reads the kq mask through build_attn_mha and must
// therefore keep it alive.  Both paths need flash attention enabled.
static bool qwen4exp_qsa_sparse(const llama_model & model, const llama_hparams & hparams, int il, const llama_cparams & cparams) {
    static const bool enabled = []() {
        const char * env = getenv("LLAMA_QSA_SPARSE_FA");
        return env == nullptr || std::atoi(env) != 0;
    }();
    // The fused sparse kernel reads the K/V cache rows itself - F16/BF16 natively, and
    // Q8_0/q4_0/q4_1/q5_0/q5_1/iq4_nl by dequantizing them while a tile is staged.  Whether the
    // acting device accepts the op is asked of the back-end itself (qsa_op_supported, which
    // reaches ggml_cuda_flash_attn_qsa_supported through ggml_backend_dev_supports_op) rather
    // than mirrored here: a stale mirror is not a fallback but an abort, because an unsupported
    // qsa op is not split across the tensor-parallel devices, so its output stays mirrored while
    // the attention gate remains hidden-split and the meta splitter aborts on the attn_gated MUL
    // (observed with qwen4exp + --cache-type-k q4_0/q4_1 + -sm tensor before the query replaced
    // the hand-maintained list).  Under -sm tensor model.dev_layer(il) is the Meta device, whose
    // supports_op requires EVERY tensor-parallel device to accept the op, so the query covers
    // the meta split as well.  Any cache type it rejects takes the dense masked path instead
    // (the same path as LLAMA_QSA_SPARSE_FA=0): that path reads the kq mask, so the
    // derived-visibility/mask-elision arm is off with it in build_attn_qsa.
    const bool kv_native = qsa_op_supported(model, hparams, il, cparams.type_k, cparams.type_v);
    return enabled && cparams.flash_attn && kv_native;
}

// The derived keys carry ONE cell column per DISTINCT SEQUENCE of the ubatch (issue #445): a unified
// cache (`--kv-unified`) holds every sequence of the batch in one stream, so the cells a token may
// read are a per-sequence property.  A token that names several sequences (a coupled token, e.g. one
// `llama_memory_seq_cp`-shared) has no single column, so such a batch takes the uploaded mask, which
// carries its per-token `seq_has` set itself.
static bool qsa_vis_columns_ok(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 0 || ubatch.seq_idx == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.n_seq_id[i] != 1) {
            return false;
        }
    }
    return true;
}

// [QSA_SCORE_BOUNDS] prefill queries are scored in strips of at most this many tokens; for
// single-sequence prefill each strip is also trimmed to the blocks it can actually see
// (qsa_score_key_limits).  Multi-stream prefill (n_stream > 1) strips queries at full block width
// so scorer intermediates stay bounded; decode/verify (n_tokens <= strip) keeps a single strip.
// LLAMA_QSA_SCORE_STRIP=0 disables stripping; LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0 disables
// stripping for n_stream > 1 only.
static int64_t qwen4exp_query_strip(int64_t n_tokens, int64_t n_stream) {
    static const int64_t env_strip = []() -> int64_t {
        const char * env = getenv("LLAMA_QSA_SCORE_STRIP");
        // 1024 measured best on gfx1151 at -b/-ub 8192 (pp8192 +0.7 %, pp32768 neutral):
        // smaller strips multiply the per-strip matmul/top-k launches, larger ones trim less
        return env == nullptr ? 1024 : atoll(env);
    }();
    static const bool env_multistream = []() -> bool {
        const char * env = getenv("LLAMA_QSA_SCORE_STRIP_MULTISTREAM");
        return env == nullptr || atoi(env) != 0;
    }();
    if (env_strip <= 0) {
        return n_tokens;
    }
    if (n_stream > 1 && !env_multistream) {
        return n_tokens;
    }
    return std::min<int64_t>(n_tokens, env_strip);
}

// The bound is only meaningful where the score columns are complete-block ordinals and the tail is
// carried as cells - the derived-bias path.  n_tokens < 128 keeps the whole decode/verify band on
// the unbounded graph, so W = 1..8 stays byte-identical by construction.
// LLAMA_QSA_SCORE_BOUNDS=0 keeps the strips but scores every strip at full width (isolates the
// strip/launch overhead from the trim savings in an A/B).
static std::vector<int64_t> qwen4exp_score_key_limits(const llama_memory_hybrid_idx_context * mctx,
        const llama_ubatch & ubatch, bool derived_bias, bool derived_vis, int64_t n_blocks,
        int64_t strip, uint32_t ratio, int64_t budget) {
    static const bool enabled = []() {
        const char * env = getenv("LLAMA_QSA_SCORE_STRIP");
        if (env != nullptr && atoll(env) <= 0) {
            return false;
        }
        const char * bounds = getenv("LLAMA_QSA_SCORE_BOUNDS");
        return bounds == nullptr || atoi(bounds) != 0;
    }();
    // the fused top-k skips trimmed blocks by cell index, which needs the derived-visibility
    // cell-clamped kernel path and single-stream layout - keep the bound there only
    if (!enabled || !derived_bias || !derived_vis || mctx->get_n_stream() != 1 || ubatch.n_tokens < 128 || strip <= 0) {
        return {};
    }
    return mctx->qsa_score_key_limits(ubatch, n_blocks, strip, ratio, budget);
}

class llama_model_qwen4exp::llm_graph_input_qsa : public llm_graph_input_i {
public:
    llm_graph_input_qsa(const llama_memory_hybrid_idx_context * mctx, uint32_t ratio, int64_t n_col, bool blk_bias, bool derived_bias, bool derived_vis, bool vis_supported) :
        mctx(mctx), ratio(ratio), n_col(n_col), blk_bias(blk_bias), derived_bias(derived_bias), derived_vis(derived_vis), vis_supported(vis_supported) {}
    virtual ~llm_graph_input_qsa() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);

        // the QSA mapping tensors (cell_blk/blk_cells/blk_pos + the per-block and per-cell bias
        // forms) are reachable only from the indexer top-k node.  The policies that store K only
        // (decode and short-context graphs) do not build it, so the allocator leaves these
        // unallocated - and there is nothing to fill for a tensor no node reads.
        if (cell_blk == nullptr || cell_blk->buffer == nullptr) {
            return;
        }

        if (rng != nullptr) {
            // derived-cache decode: emit the per-step fill range [from, lim) into the leaf
            int32_t * d = (int32_t *) rng->data;
            mctx->set_input_qsa(cell_blk, blk_cells, blk_pos, bias, blk_idx, blk_tail, cell_vis, q_vis, q_vis_col,
                    ubatch, ratio, blk_bias, d, d + 1);
        } else {
            mctx->set_input_qsa(cell_blk, blk_cells, blk_pos, bias, blk_idx, blk_tail, cell_vis, q_vis, q_vis_col,
                    ubatch, ratio, blk_bias);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const int64_t n_kv     = idx->get_n_kv();
        const int64_t n_stream = mctx->get_n_stream();
        // blocks are keyed by position, which can run ahead of the occupied cells (M-RoPE image + MTP)
        const int64_t n_blocks = ((int64_t) mctx->qsa_n_kv_window() + ratio - 1)/ratio;

        bool res = true;

        res &= params.ubatch.n_tokens % n_stream == 0;

        // a graph built for one form of the per-block bias cannot serve the other; the per-cell
        // half can be derived at any width (TODO #125), so it no longer follows the per-block one
        const int  dbias_mode   = qwen4exp_derived_bias_mode();
        const bool want_derived = dbias_mode != 0 && blk_bias && params.ubatch.n_tokens > 1;
        const bool want_vis     = dbias_mode != 0 && qwen4exp_derived_vis_enabled() &&
                blk_bias && vis_supported && qsa_vis_columns_ok(params.ubatch);
        res &= derived_bias == want_derived;
        res &= derived_vis  == want_vis;

        res &= k_idxs->ne[0]    == params.ubatch.n_tokens;
        res &= cell_blk->ne[0]  == n_kv;
        res &= cell_blk->ne[1]  == n_stream;
        res &= blk_cells->ne[0] == (int64_t) ratio*n_blocks;
        res &= blk_pos->ne[0]   == 4*n_blocks*n_stream;
        if (derived_bias) {
            res &= blk_idx->ne[0]  == n_blocks;
            res &= blk_idx->ne[1]  == n_stream;
            res &= blk_tail->ne[0] == params.ubatch.n_tokens/n_stream;
            res &= blk_tail->ne[1] == n_stream;
        }
        if (derived_vis) {
            res &= cell_vis->ne[0] == n_kv;
            // the per-sequence cell column count is a graph dimension (issue #445)
            res &= cell_vis->ne[1] == (int64_t) params.ubatch.n_seqs_unq;
            res &= cell_vis->ne[2] == n_stream;
            res &= q_vis->ne[0]    == params.ubatch.n_tokens/n_stream;
            res &= q_vis->ne[1]    == n_stream;
            if (q_vis_col != nullptr) {
                res &= (int64_t) params.ubatch.n_seqs_unq > 1;
                res &= q_vis_col->ne[0] == params.ubatch.n_tokens/n_stream;
                res &= q_vis_col->ne[1] == n_stream;
            } else {
                res &= (int64_t) params.ubatch.n_seqs_unq == 1;
            }
        }
        if (!derived_bias) {
            res &= bias->ne[0] == (blk_bias ? n_blocks : n_kv);
            res &= bias->ne[1] == params.ubatch.n_tokens/n_stream;
        }

        // [QSA_SCORE_BOUNDS] the trimmed scorer widths are baked into the graph, so a reused graph
        // must agree on the strip size and the per-strip column limits.
        const int64_t next_strip  = qwen4exp_query_strip(params.ubatch.n_tokens/n_stream, n_stream);
        const auto    next_limits = qwen4exp_score_key_limits(mctx, params.ubatch, derived_bias, derived_vis, n_blocks,
                next_strip, ratio, (int64_t) params.model->hparams.indexer_top_k/ratio);
        res &= score_strip == next_strip;
        res &= score_key_limits == next_limits;

        return res;
    }

    // per stream: a cell index names a different token in each stream
    ggml_tensor * k_idxs    = nullptr;   // I32 [n_tokens]
    ggml_tensor * cell_blk  = nullptr;   // I32 [n_kv, n_stream]
    ggml_tensor * blk_cells = nullptr;   // I32 [ratio*n_blocks, n_stream]
    ggml_tensor * blk_pos   = nullptr;   // I32 [4*n_blocks*n_stream]
    ggml_tensor * bias      = nullptr;   // F32 [n_blocks or n_kv, n_tokens/n_stream, n_stream]
    ggml_tensor * rng       = nullptr;   // I32 [2*n_stream] derived-cache range leaf (decode only)

    // derived_bias: the per-block half of the bias is not uploaded at all - the top-k derives
    // it in-kernel from this compact pair (4 bytes per block instead of n_tokens/n_stream)
    ggml_tensor * blk_idx   = nullptr;   // I32 [n_blocks, n_stream]
    ggml_tensor * blk_tail  = nullptr;   // I32 [n_tokens/n_stream, n_stream]

    // derived_vis: the per-cell half (the attention mask) is not uploaded either - a cell carries
    // a compaction key per SEQUENCE COLUMN and a token a query key, and the cell is visible iff
    // 0 <= cell_vis[cell, col] <= q_vis[token] (issue #445: a unified cache holds every sequence of
    // the ubatch in one stream, so the column - not the stream - is what makes a cell the token's own)
    ggml_tensor * cell_vis  = nullptr;   // I32 [n_kv, n_col, n_stream], n_col = the ubatch's sequences
    ggml_tensor * q_vis     = nullptr;   // I32 [n_tokens/n_stream, n_stream]
    ggml_tensor * q_vis_col = nullptr;   // I32 [n_tokens/n_stream, n_stream], null when n_col == 1

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t ratio;

    // distinct sequences of the ubatch: the width of the cell_vis column axis (issue #445)
    const int64_t n_col;

    // the per-cell half of the bias is the attention mask, so only the per-block half is uploaded
    const bool blk_bias;

    // ... unless it is derived from blk_idx/blk_tail (prefill/verify only: the fused decode score
    // op applies the uploaded bias itself, so plain decode keeps the tensor)
    const bool derived_bias;

    // ... and the per-cell half is derived from the visibility keys, at ANY width (TODO #125).
    // Non-const so a later layer on a device supporting derived visibility can upgrade the shared
    // per-ratio input in place under partial GPU offload or heterogeneous layer placement.
    bool derived_vis;

    // whether any layer sharing this input supports the derived-visibility FA/top-k form; baked
    // into the graph, and what can_reuse compares against (the predicate needs the layer's device)
    bool vis_supported;

    // [QSA_SCORE_BOUNDS] strip size and per-strip score column limits baked into this graph
    int64_t score_strip = 0;
    std::vector<int64_t> score_key_limits;

    // Cell-indexed QSA KQ mask [n_kv, n_tps, 1, n_stream] (rows == nullptr), shared across all
    // QSA layers and compress ratios in this graph (self_attn_mask.raw when rows == nullptr, or
    // the lazily-created llm_graph_input_qsa_mask tensor when fused_kv_rows is active).
    ggml_tensor * kq_mask = nullptr;
};

// Dedicated cell-indexed QSA KQ mask [n_kv, n_tps, 1, n_stream] (rows == nullptr), created
// lazily only when fused_kv_rows makes inp_attn->self_attn_mask row-indexed (rows != nullptr).
// Left unallocated by ggml_gallocr whenever every QSA layer uses derived visibility.
class llm_graph_input_qsa_mask : public llm_graph_input_i {
public:
    llm_graph_input_qsa_mask(
            const llama_cparams & cparams,
            const llama_kv_cache_context * mctx) :
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_qsa_mask() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (kq_mask && kq_mask->buffer) {
            const llm_attn_mask mask = {
                /*.raw           =*/ kq_mask,
                /*.rows          =*/ nullptr,
                /*.n_kv          =*/ (uint32_t) kq_mask->ne[0],
                /*.block_uniform =*/ false,
            };
            mctx->set_input_attn_mask(mask, ubatch, cparams.causal_attn);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        mctx = mctx_hyb->get_attn();
        if (mctx == nullptr) {
            return false;
        }
        const int64_t n_kv     = mctx->get_n_kv();
        const int64_t n_stream = params.cparams.kv_unified ? 1 : params.ubatch.n_seqs_unq;
        if (n_stream <= 0 || params.ubatch.n_tokens % n_stream != 0) {
            return false;
        }
        const int64_t n_tps = params.ubatch.n_tokens / n_stream;
        return kq_mask != nullptr &&
                kq_mask->ne[0] == n_kv &&
                kq_mask->ne[1] == n_tps &&
                kq_mask->ne[2] == 1 &&
                kq_mask->ne[3] == n_stream;
    }

    ggml_tensor * kq_mask = nullptr;

    const llama_cparams cparams;
    const llama_kv_cache_context * mctx;
};

static ggml_tensor * qsa_get_cell_kq_mask(
        const llm_graph_context & gctx,
        const llama_kv_cache_context * mctx_attn,
        const llm_attn_mask & self_attn_mask,
        std::map<uint32_t, llama_model_qwen4exp::llm_graph_input_qsa *> & qsa_inps) {
    if (self_attn_mask.rows == nullptr) {
        return self_attn_mask.raw;
    }
    for (const auto & kv : qsa_inps) {
        if (kv.second->kq_mask != nullptr) {
            return kv.second->kq_mask;
        }
    }
    auto inp_mask = std::make_unique<llm_graph_input_qsa_mask>(gctx.cparams, mctx_attn);
    inp_mask->kq_mask = gctx.build_attn_inp_kq_mask(mctx_attn, gctx.ubatch, gctx.cparams, /*allow_derived=*/false);
    ggml_set_name(inp_mask->kq_mask, "qsa_kq_mask");
    ggml_tensor * mask = inp_mask->kq_mask;
    gctx.res->add_input(std::move(inp_mask));
    for (auto & kv : qsa_inps) {
        kv.second->kq_mask = mask;
    }
    return mask;
}

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_top_k(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor *                           kq_mask,
        int *                                   sections,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    // the indexer keys, scores and selection are F32: the top-k block choice is discrete
    qwen4exp_compute_type ct(ctx0, GGML_TYPE_F32);

    const int64_t idx_dim  = hparams.indexer_head_size;
    const int64_t n_idx_h  = hparams.indexer_n_head;
    const int64_t r        = hparams.dsv4_compress_ratios[il];
    const int64_t n_kv     = mctx_idx->get_n_kv();

    GGML_ASSERT(r > 0);

    // blocks are keyed by position, which can run ahead of the occupied cells (see qsa_n_kv_window)
    const int64_t n_blocks = ((int64_t) mctx_hyb->qsa_n_kv_window() + r - 1)/r;
    // build_attn_qsa and the KQ mask need the tokens to divide evenly across the streams
    const int64_t n_stream = mctx_hyb->get_n_stream();
    GGML_ASSERT(n_tokens % n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    // issue #445: the cell columns of the derived visibility are the DISTINCT SEQUENCES of the ubatch,
    // not its streams.  n_col == 1 is the single-sequence case and keeps the pre-#445 tensor shapes,
    // the kernel arithmetic and the top-k's single-sequence fast paths untouched.
    const int64_t n_col = ubatch.n_seqs_unq;

    // only the "which block is visible" half of the bias varies per block
    // the rest is the visible/not test the attention mask already carries, so upload the per-block half only: 1/ratio of the cells
    // alibi writes distances instead of a mask and non-causal keeps future cells, so both opt out
    // the mask also holds an mrope rule for the query's own position, but only 2d image positions can differ there
    //
    // kq_mask is always cell-indexed [n_kv, n_tps, 1, n_stream] (rows == nullptr) via
    // qsa_get_cell_kq_mask(), even under fused_kv_rows, so blk_bias is layer-independent.
    const bool blk_bias = kq_mask != nullptr &&
            kq_mask->ne[0] == n_kv && kq_mask->ne[1] == n_tps && kq_mask->ne[3] == n_stream &&
            cparams.causal_attn && !hparams.use_alibi;

    // The per-block half of the bias is a pure function of the block bookkeeping (blk_idx) and
    // the token's tail start (blk_tail), so the prefill graph has the top-k derive it in-kernel
    // instead of uploading an [n_blocks, n_tps] F32 tensor (400 MiB at ctx 204800 / ub 2048).
    // Decode keeps the tensor: the fused INDEXER_SCORE op applies the bias internally and its
    // rows are one token wide anyway.
    //
    // Note: not gated on !ubatch.is_pos_2d().  This model is IMROPE, so n_pos_per_embd() is 4 and
    // is_pos_2d() is always true, but that only describes the position *tensor*, not the data.
    // Both sides of the bias test come from the same code path - the memory layer computes
    // bid_idx and the query's tail start in rank units when it ranked the cells (mrope repeats a
    // position across an image) and in position units otherwise - so the comparison is exact
    // either way and the per-sequence half is redundant with the visibility.
    const int  dbias_mode   = qwen4exp_derived_bias_mode();
    const bool derived_bias = dbias_mode != 0 && blk_bias && n_tokens > 1;
    // the per-cell half of the same bias (the attention mask) is derived from the visibility
    // keys too; the mask tensor stays until the flash attention reads the keys as well
    // the derived-visibility form is CUDA-only (the CPU reference implements the mask form), so
    // allocate cell_vis/q_vis only when the acting device accepts that form; otherwise this graph
    // keeps the mask and the op stays on a backend that can run it.
    //
    // TODO #125: unlike the per-block half, this one can be derived at ANY width.  At n_tokens == 1
    // the per-block bias stays the uploaded tensor (the fused decode score op applies it itself),
    // but the per-cell half is exactly the visibility keys, and handing the top-k the derived form
    // is what lets it take the BLOCK-level radix path instead of re-reading the [n_kv] mask on
    // every pass.  Whether the attention itself can drop its mask is decided per layer in
    // build_attn_qsa(); the shared per-ratio input keeps the derived keys whenever any layer on
    // the device supports them.
    const bool vis_supported = qsa_derived_vis_supported(model, hparams, il, cparams.type_k, cparams.type_v);
    const bool derived_vis   = dbias_mode != 0 && qwen4exp_derived_vis_enabled() &&
            blk_bias && vis_supported && qsa_vis_columns_ok(ubatch);

    // CENSUS (once per column count, at -lv 4): which form of the per-cell visibility this graph
    // built.  The derived form is the default and the uploaded mask costs gigabytes of compute buffer
    // at depth, so a batch that silently fell back (a coupled token) has the same text and a
    // different memory profile -- and a gate that claims something about the derived form has to be
    // able to see that the derived form was the one built (issue #445's multi-sequence arm).
    if (derived_vis) {
        static std::atomic<uint64_t> seen_cols{0};
        const uint64_t bit = uint64_t(1) << std::min<int64_t>(n_col, 63);
        if ((seen_cols.fetch_or(bit) & bit) == 0) {
            LLAMA_LOG_INFO("%s: qsa derived visibility: columns %lld, streams %lld, tokens %lld, kv %lld\n",
                    __func__, (long long) n_col, (long long) n_stream, (long long) n_tokens, (long long) n_kv);
        }
    }

    // env gates (per-process, read once): the fused INDEXER_SCORE op + the incremental derived
    // cache are the DEFAULT decode path (parity-verified byte-identical to the per-op chain);
    // =0 disables them for A/B.  The derived cache is what makes the QSA decode hold up at
    // depth (the 2026-09-07 crossover tables measured decode with both on).
    static const bool idx_score_fused = [] {
        const char * env = getenv("GGML_CUDA_QSA_INDEXER_SCORE");
        return env == nullptr || std::atoi(env) != 0;
    }();
    static const int idx_cache = [] {
        // 0 = off, 1 = on (default), 2 = probe-2 (pool passed to the score WITHOUT the fill)
        const char * env = getenv("GGML_CUDA_QSA_INDEXER_CACHE");
        return env == nullptr ? 1 : std::atoi(env);
    }();
    // [QSA_SCORE_WMMA] prefill indexer score -> one fused lightning-indexer op (all-ones weights,
    // zero mask) instead of the mul_mat + relu + head-sum chain.  RDNA3_5/RDNA4's 4-head WMMA
    // kernel is the fast path; elsewhere the generic vec kernel backs it.  The fused op casts q/k
    // to F16, so this is a *prefill re-baseline* (decode/verify width purity is untouched: the band
    // is n_tps >= 128).  Tri-state: unset = auto (see use_wmma; on RDNA3_0 auto picks the fused op
    // once the unfused score would exceed the threshold below, so the deep-prefill reserve stays
    // inside the device while shallow/medium prefill keeps the faster chain); =0 forces the per-op
    // chain; =1 forces the fused op.  (Issue #59/#60.)
    static const int idx_score_wmma = [] {
        const char * env = getenv("LLAMA_QSA_SCORE_WMMA");
        return env == nullptr ? -1 : (std::atoi(env) != 0 ? 1 : 0);
    }();
    // [issue #60] Auto's fused-vs-chain score-size threshold, in MiB.  The unfused chain's score
    // buffer is `score_blocks * n_idx_h * n_query * n_stream * 4`, and below the chunked branch
    // (also 128 MiB) it materialises the mul_mat result and its separate relu, so its reserve
    // peaks at twice the score size just under the old 128 MiB cutoff.  The old RDNA3_0 auto
    // threshold was 64 MiB because the generic vec fused op was ~7 % slower than the chain there.
    // Since r696 the RDNA3_0 indexer4 WMMA default is ON and the packed QSA prefill is the
    // default (shortcut off on RDNA3), so the fused op uses the tuned 4-head WMMA kernel:
    // 2026-12-30 gfx1100 Qwen4 GSQ q8_0 ub512 (2 interleaved rounds, fused vs chain) reads
    // pp512 +0.8 %, pp2048 +0.3 %, pp4096 -0.2 %, pp8192 -0.1 %, pp16384 -0.1 %,
    // pp32768 +0.5 %, pp65536 +0.6 % -- parity at shallow/medium, a win at depth, and it bounds
    // the score reserve.  Auto therefore defaults to always-fused (0 = no threshold);
    // LLAMA_QSA_SCORE_WMMA_MB=N restores a score-size threshold for A/B (64 = the old policy).
    static const int64_t idx_score_wmma_threshold_bytes = []() -> int64_t {
        const char * env = getenv("LLAMA_QSA_SCORE_WMMA_MB");
        const long mb = env != nullptr ? atol(env) : 0;
        return mb <= 0 ? 0 : (int64_t) mb * 1024 * 1024;
    }();

    // The block/cell layout inputs depend on the compress ratio (not the layer), so layers sharing
    // a ratio share one llm_graph_input_qsa (also keeping a single rng watermark advance in
    // set_input_qsa).  Under partial GPU offload or heterogeneous layer placement, however,
    // qsa_derived_vis_supported() is per-layer: an earlier CPU layer creates the shared input
    // without cell_vis/q_vis, and a later GPU layer upgrades it in place.
    llm_graph_input_qsa * inp = nullptr;

    const auto it = qsa_inps.find((uint32_t) r);
    if (it != qsa_inps.end()) {
        inp = it->second;
        GGML_ASSERT(inp->blk_bias == blk_bias && inp->derived_bias == derived_bias);

        if (vis_supported) {
            inp->vis_supported = true;
        }
        if (derived_vis && !inp->derived_vis) {
            inp->derived_vis   = true;
            inp->cell_vis      = ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, n_kv, n_col, n_stream);
            inp->q_vis         = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tps, n_stream);
            ggml_set_input(inp->cell_vis);
            ggml_set_input(inp->q_vis);
            if (n_col > 1) {
                inp->q_vis_col = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tps, n_stream);
                ggml_set_input(inp->q_vis_col);
            }
            inp->score_key_limits = qwen4exp_score_key_limits(mctx_hyb, ubatch, inp->derived_bias, inp->derived_vis, n_blocks,
                    inp->score_strip, (uint32_t) r, (int64_t) hparams.indexer_top_k/r);
        }
    } else {
        auto qsa = std::make_unique<llm_graph_input_qsa>(mctx_hyb, (uint32_t) r, n_col, blk_bias, derived_bias, derived_vis, vis_supported);
        qsa->kq_mask = kq_mask;

        qsa->k_idxs    = mctx_idx->build_input_k_idxs(ctx0, ubatch);
        qsa->cell_blk  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_stream);
        qsa->blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r*n_blocks, n_stream);
        qsa->blk_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_blocks*n_stream);
        if (derived_bias) {
            qsa->blk_idx  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_blocks, n_stream);
            qsa->blk_tail = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tps,    n_stream);
        }
        if (derived_vis) {
            qsa->cell_vis = ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, n_kv, n_col, n_stream);
            qsa->q_vis    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tps, n_stream);
            if (n_col > 1) {
                qsa->q_vis_col = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tps, n_stream);
            }
        }
        if (!derived_bias) {
            qsa->bias = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, blk_bias ? n_blocks : n_kv, n_tps, n_stream);
        }
        if (idx_cache && n_stream == 1) {
            // per-step derived fill range leaf: [from_s, lim_s] (one stream in decode)
            qsa->rng = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 2);
        }

        ggml_set_input(qsa->cell_blk);
        ggml_set_input(qsa->blk_cells);
        ggml_set_input(qsa->blk_pos);
        if (derived_bias) {
            ggml_set_input(qsa->blk_idx);
            ggml_set_input(qsa->blk_tail);
        }
        if (derived_vis) {
            ggml_set_input(qsa->cell_vis);
            ggml_set_input(qsa->q_vis);
            if (qsa->q_vis_col != nullptr) {
                ggml_set_input(qsa->q_vis_col);
            }
        }
        if (!derived_bias) {
            ggml_set_input(qsa->bias);
        }
        if (qsa->rng != nullptr) {
            ggml_set_input(qsa->rng);
        }

        // [QSA_SCORE_BOUNDS] the prefill scorer is striped and causally trimmed; the widths are
        // baked into this graph and re-checked by can_reuse above.
        qsa->score_strip      = qwen4exp_query_strip(n_tps, n_stream);
        qsa->score_key_limits = qwen4exp_score_key_limits(mctx_hyb, ubatch, derived_bias, derived_vis, n_blocks,
                qsa->score_strip, (uint32_t) r, (int64_t) hparams.indexer_top_k/r);

        inp = qsa.get();
        res->add_input(std::move(qsa));
        qsa_inps.emplace((uint32_t) r, inp);
    }

    // cached indexer keys are raw: pooling precedes norm and rotation, so apply neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    cb(k_raw, "indexer_k_raw", il);

    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k_raw, inp->k_idxs, il));

    // one key head, so rows are contiguous. get_k gives [idx_dim, n_head_kv, n_kv, n_stream].
    ggml_tensor * k_all = mctx_idx->get_k(ctx0, il);
    k_all = ggml_view_3d(ctx0, k_all, idx_dim, n_kv, n_stream, k_all->nb[2], k_all->nb[3], 0);

    // query side: project + norm + rotate (shared by the fused and per-op paths)
    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "indexer_q", il);

    // the fused score ops read the raw cache rows themselves and dequantize a quantized indexer key cache
    // in-kernel with ggml's own helpers, so they serve --cache-type-k q8_0 (and the q4/q5 family) with the same
    // values the per-op chain's get_rows would produce.  A type the fused op does not support (e.g. q6_k) still
    // falls back to the per-op chain below, whose get_rows dequantizes ANY cache type on gather.
    const bool idx_key_fused = ggml_indexer_key_type_supported(k_all->type);

    // every token of a block gets the block score; the budget is whole blocks, so top-k cuts on a block boundary
    // the reference returns indexer_top_k + compress_ratio - 1: whole blocks plus the tail
    const int64_t width = std::min<int64_t>(n_kv, (int64_t) hparams.indexer_top_k + r - 1);

    // fused expand + mask + top-k: value[c] = score[cell_blk[c]] + additive[c]
    // avoids materializing the [n_kv, n_tps] F32 expanded tensor (512MB at 64K) per layer
    // the mask is [n_kv, n_tps, 1, n_stream]; the size-1 dim is a no-op stride, so the
    // kernel reads it as [n_kv, n_tps, n_stream] and no per-layer copy is needed
    ggml_tensor * additive = derived_vis ? nullptr : (blk_bias ? kq_mask : inp->bias);
    GGML_ASSERT(derived_vis || additive != nullptr);

    // [QSA_SCORE_BOUNDS] the query-indexed inputs (additive, q_vis, blk_tail) are sliced to the
    // strip so each per-strip top-k sees the same shapes the whole-batch decode call does.
    auto run_top_k = [&](ggml_tensor * sc, int64_t first, int64_t n_query, int64_t score_blocks) -> ggml_tensor * {
        ggml_tensor * add_s = nullptr;
        if (additive != nullptr) {
            add_s = ggml_n_dims(additive) == 4
                    ? ggml_view_4d(ctx0, additive, additive->ne[0], n_query, 1, n_stream,
                            additive->nb[1], additive->nb[2], additive->nb[3], first*additive->nb[1])
                    : ggml_view_3d(ctx0, additive, additive->ne[0], n_query, n_stream,
                            additive->nb[1], additive->nb[2], first*additive->nb[1]);
        }
        ggml_tensor * qpos_s = derived_vis ? ggml_view_2d(ctx0, inp->q_vis, n_query, n_stream,
                inp->q_vis->nb[1], first*inp->q_vis->nb[0]) : nullptr;
        ggml_tensor * qcol_s = derived_vis && inp->q_vis_col != nullptr
                ? ggml_view_2d(ctx0, inp->q_vis_col, n_query, n_stream,
                        inp->q_vis_col->nb[1], first*inp->q_vis_col->nb[0]) : nullptr;
        ggml_tensor * tail_s = derived_bias ? ggml_view_2d(ctx0, inp->blk_tail, n_query, n_stream,
                inp->blk_tail->nb[1], first*inp->blk_tail->nb[0]) : nullptr;
        // [QSA_SCORE_BOUNDS] a trimmed score holds only the visible prefix; the block fast path
        // then skips the trimmed blocks by cell index.  The bound only applies with n_stream == 1,
        // so these views stay contiguous even though the source's stream stride is the full width.
        ggml_tensor * blk_idx_s = derived_bias
                ? (score_blocks < n_blocks
                        ? ggml_view_2d(ctx0, inp->blk_idx, score_blocks, n_stream, inp->blk_idx->nb[1], 0)
                        : inp->blk_idx)
                : nullptr;
        ggml_tensor * blk_cells_s = score_blocks < n_blocks
                ? ggml_view_2d(ctx0, inp->blk_cells, (int64_t) r*score_blocks, n_stream, inp->blk_cells->nb[1], 0)
                : inp->blk_cells;
        ggml_tensor * tk = ggml_indexer_top_k(ctx0, sc, inp->cell_blk, add_s,
                derived_vis ? inp->cell_vis : nullptr,
                qpos_s,
                blk_idx_s,
                tail_s,
                blk_cells_s,
                (int) width);
        if (qcol_s != nullptr) {
            // one cell_vis column per sequence of the ubatch: the token's own (issue #445)
            ggml_indexer_top_k_set_vis_col(tk, qcol_s);
        }
        return tk;
    };

    ggml_tensor * top_k = nullptr;

    ggml_tensor * score = nullptr;
    // the decode/verify band (MTP verify is 2-4 tokens): the fused score handles n_tps <= 8 query tokens, so the
    // derived cache keeps the indexer O(new blocks) per step instead of re-pooling every key of the context
    // one stream only: n_tokens == 1 implied it before, and the derived cache (rng) exists only there
    if (idx_score_fused && idx_key_fused && n_tps <= QSA_DECODE_BAND && n_stream == 1 && blk_bias && n_idx_h <= 8 &&
            rope_type == GGML_ROPE_TYPE_IMROPE) {
        // FUSED SCORE (default on, GGML_CUDA_QSA_INDEXER_SCORE=0 is the per-op-chain A/B): ONE kernel replaces the
        // per-token decode chain gather + r-slice pool + scale + rms_norm + rope_multi +
        // score mul_mat + relu + head-sum + bias (~12 kernels/layer) with the fused
        // INDEXER_SCORE op.  The kernel replicates the per-op F32 arithmetic byte-
        // identically (same gather addresses, add order, 256-thread rms_norm reduction,
        // IMROPE half-pair rope, mmvf F32 vec-dot order) - see ggml-cuda/indexer-score.cu.
        ggml_tensor * score_pool = nullptr;   // derived-cache pool view (fill dst), if used
        if (idx_cache && inp->rng != nullptr) {
            // DERIVED CACHE (default on, GGML_CUDA_QSA_INDEXER_CACHE=0 is the A/B, on top of the fused
            // score): a fill op first writes the completed blocks' pooled+normed+ROTATED vectors
            // into the memory-layer pool (rows [from, lim) of this step's range leaf), then the
            // score op reads the pool rows for blocks below the limit instead of re-pooling the
            // raw cache - the same F32 arithmetic at fill time, so the score is byte-identical.
            ggml_tensor * pool_v = mctx_hyb->get_pool(ctx0, il, (uint32_t) n_blocks);
            if (pool_v != nullptr) {
                // idx_cache == 2 is a DEBUG PROBE: pass the pool to the score (lim = n_bid)
                // WITHOUT building the fill - if the output diverges, the score genuinely reads
                // the (unfilled) pool rows; if it stays identical, the derived read is a no-op.
                if (idx_cache != 2) {
                    score_pool = ggml_indexer_fill(ctx0, k_all, inp->blk_cells, inp->blk_pos,
                            model.layers[il].index_k_norm, inp->rng, pool_v,
                            (int) r, hparams.f_norm_rms_eps,
                            (int) n_rot, sections, (int) rope_type, (int) n_ctx_orig,
                            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                    cb(score_pool, "indexer_fill", il);
                } else {
                    // probe-2: the score reads pool_v directly, rows are garbage (never filled)
                    score_pool = pool_v;
                }
            }
        }
        // pass the fill's dst (a view of the pool buffer) so the score reads the rows the fill
        // just wrote: the graph orders the score after the fill through the src dependency
        score = ggml_indexer_score(ctx0, k_all, inp->blk_cells, inp->blk_pos,
                ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h*n_tps, n_stream),
                // the derived-bias band adds the bias in the top-k instead (inp->bias is not built then)
                model.layers[il].index_k_norm, derived_bias ? nullptr : inp->bias, (int) n_tps,
                (int) r, hparams.f_norm_rms_eps,
                (int) n_rot, sections, (int) rope_type, (int) n_ctx_orig,
                freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow,
                score_pool, score_pool != nullptr ? inp->rng : nullptr);
        // register the fused indexer score so resolve_fused_ops()'s Lightning Indexer probe can
        // report a layer/device mismatch.  cparams.auto_flid is false in this tree (TODO #345: a
        // shape-dependent predicate cannot be probed at one shape), so the registration is inert
        // for now, but it keeps us aligned with upstream 889edf43d.
        res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
    } else {
        // Incremental derived indexer pool for prefill (OPT-IN: LLAMA_QSA_PREFILL_POOL=1;
        // GGML_CUDA_QSA_INDEXER_CACHE=0 restores the full per-op re-pool chain for A/B).
        // Reuses the already-allocated per-layer F32 pool via ggml_indexer_fill so each prefill
        // chunk only pools/norms/rotates newly completed blocks [from, lim) instead of re-gathering
        // and re-computing all n_kv cells from scratch every ubatch (also eliminates the
        // [idx_dim, n_kv] members + slice intermediates from the prefill compute buffer).
        // OFF by default, and no longer for the reason it was made opt-in (PR #457 review,
        // 2026-12-08): the fill kernel then disagreed with the per-op chain by +0.0040 (f16) /
        // +0.0055 (bf16) / +0.0061 (q8_0) mean KLD, because clang contracted the IMROPE rotation
        // into FMA where ggml_rope_multi does not.  r462 (TODO #459) scopes the same
        // `#pragma clang fp contract(off)` that rope.cu uses into that rotation, so the arm is now
        // bit-identical to the chain: mean KLD -0.000000 / same-top-p 100.000 % at f16 and at q8_0,
        // ctx 4096 chunks 2, -device 0,1,2 -sm tensor -ncmoe 48 (`gate-prefill-logits.sh
        // --ab "LLAMA_QSA_PREFILL_POOL=0" --candidate-env "LLAMA_QSA_PREFILL_POOL=1"`), and the
        // INDEXER_FILL op cases in `test-backend-ops` read err = 0 against the same chain.  The
        // default still stays OFF: its throughput on the delivery's own shapes is flat, which is
        // what r456 declined to turn on, and what it buys is the 1M-ctx compute buffer.  Flipping
        // it is a default-on decision that these arms are the evidence for, not a correctness fix.
        static const bool prefill_pool = [] {
            const char * env = getenv("LLAMA_QSA_PREFILL_POOL");
            return env != nullptr && std::atoi(env) != 0;
        }();

        ggml_tensor * pooled = nullptr;
        if (prefill_pool && idx_cache && idx_key_fused && inp->rng != nullptr &&
                n_stream == 1 && rope_type == GGML_ROPE_TYPE_IMROPE &&
                indexer_fill_op_supported(model, hparams, il, k_all->type)) {
            ggml_tensor * pool_v = mctx_hyb->get_pool(ctx0, il, (uint32_t) n_blocks);
            if (pool_v != nullptr) {
                if (idx_cache != 2) {
                    pooled = ggml_indexer_fill(ctx0, k_all, inp->blk_cells, inp->blk_pos,
                            model.layers[il].index_k_norm, inp->rng, pool_v,
                            (int) r, hparams.f_norm_rms_eps,
                            (int) n_rot, sections, (int) rope_type, (int) n_ctx_orig,
                            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                    cb(pooled, "indexer_fill", il);
                } else {
                    pooled = pool_v;
                }
                cb(pooled, "indexer_k", il);
            }
        }

        if (pooled == nullptr) {
            // gathers per stream: blk_cells row s indexes stream s's own cells
            ggml_tensor * members = ggml_get_rows(ctx0, k_all, inp->blk_cells);
            members = ggml_reshape_4d(ctx0, members, idx_dim, r, n_blocks, n_stream);

            {
                // mean over the block members; r is small, so summing slices beats a transpose plus sum_rows
                for (int64_t i = 0; i < r; ++i) {
                    ggml_tensor * slice = ggml_cont(ctx0,
                            ggml_view_3d(ctx0, members, idx_dim, n_blocks, n_stream,
                                    members->nb[2], members->nb[3], i*members->nb[1]));
                    pooled = pooled ? ggml_add(ctx0, pooled, slice) : slice;
                }
                pooled = ggml_scale(ctx0, pooled, 1.0f/(float) r);
                // count blocks along ne1: rms_norm launches gridDim.y = ne2, capped at 65535, and 262144/4 = 65536
                pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, n_blocks*n_stream, 1);
                pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
                pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, n_blocks, n_stream);
            }
            cb(pooled, "indexer_k_pooled", il);

            // rope wants [n_dims, n_head, n_tokens]: lay every stream's blocks flat, split after.
            pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_blocks*n_stream);
            pooled = ggml_rope_multi(ctx0, pooled, inp->blk_pos, nullptr,
                    n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, n_blocks, n_stream);
            cb(pooled, "indexer_k", il);
        }

        // rectify each head dot product before the sum, as in the DeepSeek lightning indexer
        // mul_mat matches ne[2], so the queries of stream s only meet the blocks of stream s
        ggml_tensor * q3 = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h*n_tps, n_stream);

        // The score chain is the largest F32 tensor in the graph, so it carries two memory fixes
        // that together are the L2 win (GGML_QSA_SCORE_MEM, default on - =0 restores the plain
        // reference chain for A/B):
        //
        //   L2a: relu BEFORE the 4-D reshape.  relu is elementwise, so this is bit-identical, but
        //        it makes the relu's parent the mul_mat result instead of a reshape view.  The
        //        allocator cannot reuse a view parent in place (a view's data is NULL at planning
        //        time, so it is treated as external), which otherwise keeps the
        //        [n_blocks, n_idx_h, n_tps] F32 result and its relu alive simultaneously
        //        (2 x 1600 MB at ctx 204800 / ub 2048).
        //   L2m: M-chunked assembly.  n_blocks is an independent output (M) dimension of the
        //        matmul (the reduction is over idx_dim only), so slicing it leaves the per-element
        //        arithmetic untouched; the slices are assembled with ggml_concat (a produced tensor
        //        frees normally, unlike cpy into a view of an allocator-owned tensor, which leaks).
        //        The threshold is internal policy, not the A/B knob.
        //
        // [QSA_SCORE_BOUNDS] prefill is additionally scored in `strip`-token query strips, each
        // trimmed to the blocks it can see (qwen4exp_score_key_limits): a complete block's ordinal
        // cannot exceed its logical block number, so columns past (max_query_pos+1)/ratio are
        // invisible.  The trimmed score is handed straight to the fused top-k, whose cell range is
        // clamped to n_blocks*ratio so the trimmed cells (cell_blk[c] >= n_blocks) are never read;
        // the padded-blocks variant was measured slower because it re-materialises the full score.
        // A strip that is not trimmed (decode/verify, no bound) builds exactly the pre-strip graph,
        // so W = 1..8 stays byte-identical.
        const bool    score_mem = qwen4exp_score_mem_enabled();
        const int64_t strip     = inp->score_strip > 0 ? inp->score_strip : n_tps;
        static const bool strip_debug = getenv("LLAMA_QSA_SCORE_STRIP_DEBUG") != nullptr;
        if (strip_debug) {
            fprintf(stderr, "QSA query strip: n_tps=%lld n_stream=%lld strip=%lld strips=%lld\n",
                    (long long) n_tps, (long long) n_stream, (long long) strip,
                    (long long) ((n_tps + strip - 1)/strip));
        }

        // sum the indexer heads: ne[1] holds them side by side and there are only a few
        auto head_sum = [&](ggml_tensor * sc, int64_t nb, int64_t n_query) {
            ggml_tensor * summed = nullptr;
            for (int64_t h = 0; h < n_idx_h; ++h) {
                ggml_tensor * slice = ggml_view_3d(ctx0, sc, nb, n_query, n_stream,
                        sc->nb[2], sc->nb[3], h*sc->nb[1]);
                summed = summed ? ggml_add(ctx0, summed, slice) : ggml_cont(ctx0, slice);
            }
            return summed;
        };

        auto compute_score = [&](int64_t first, int64_t n_query, int64_t score_blocks) {
            ggml_tensor * pooled_s = score_blocks == n_blocks ? pooled :
                    ggml_view_3d(ctx0, pooled, idx_dim, score_blocks, n_stream,
                            pooled->nb[1], pooled->nb[2], 0);
            ggml_tensor * q_s = (first == 0 && n_query == n_tps) ? q3 :
                    ggml_view_3d(ctx0, q, idx_dim, n_idx_h*n_query, n_stream,
                            q->nb[1], q->nb[2]*n_tps, first*q->nb[2]);

            // [QSA_SCORE_WMMA] the fused op needs 128 dims and exactly 4 heads (the AMD WMMA
            // kernel's shape), and only pays in the prefill band; decode/verify keep the per-op
            // chain so the W=1..8 reduction order is unchanged.
            //
            // [issue #59/#60] On RDNA3_0 the generic-vec fused op is slower than the unfused
            // chain at shallow/medium prefill (measured ~7% in the 64K band) but its score buffer
            // is bounded, where the unfused chain's is not: below its own 128 MiB chunked branch
            // the chain materialises the mul_mat result and a separate relu, so its reserve peaks
            // at twice the score size, and past that the chunked assembly still reserves more than
            // the fused op.  The 196K prefill lives on the wrong side of that, so auto switches to
            // the fused op once the score passes idx_score_wmma_threshold_bytes (64 MiB by default,
            // LLAMA_QSA_SCORE_WMMA_MB overrides); the chain stays below it, and everywhere on
            // RDNA3_5/RDNA4, whose 4-head WMMA arm is the tuned path.  LLAMA_QSA_SCORE_WMMA=0/1
            // overrides the policy, so the knob works on gfx1100 again.
            const int64_t score_bytes = score_blocks * n_idx_h * n_query * n_stream * (int64_t) sizeof(float);
            const int  gfx      = qsa_arch_gfx();
            const bool rdna3_0  = gfx >= 0x1100 && gfx < 0x1150;   // gfx1100/1101/1102/1103 (RDNA3_5 is 0x1150+)
            const bool wmma_wanted = idx_score_wmma < 0
                    ? (!rdna3_0 || score_bytes > idx_score_wmma_threshold_bytes)
                    : (idx_score_wmma != 0);
            const bool use_wmma = wmma_wanted && n_tps >= 128 && idx_dim == 128 && n_idx_h == 4 &&
                    lightning_indexer_op_supported(model, il, n_query);

            // ones-weights / zero-mask, shared across layers on the SAME device by name (the graph
            // context outlives a layer build); keying by dev_layer(il) avoids sharing a ROCm0 buffer
            // across ROCm1 layers under -sm layer, where each layer's view_4d would otherwise trigger
            // a separate cross-device copy x GGML_SCHED_MAX_COPIES (e.g. 5 x 4 x 512 MiB = 10 GiB on
            // ROCm1 at 1M ctx / ub 1024). Under -sm tensor every layer shares the same Meta device.
            auto score_wmma_weights = [&]() -> ggml_tensor * {
                char name[64];
                snprintf(name, sizeof(name), "qsw_%llx_%lld_%lld_%lld",
                        (unsigned long long) (uintptr_t) model.dev_layer(il),
                        (long long) n_idx_h, (long long) strip, (long long) n_stream);
                ggml_tensor * t = ggml_get_tensor(ctx0, name);
                if (t == nullptr) {
                    t = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_idx_h, strip, 1, n_stream), 1.0f);
                    ggml_set_name(t, name);
                }
                return t;
            };
            auto score_wmma_mask = [&]() -> ggml_tensor * {
                char name[64];
                snprintf(name, sizeof(name), "qsm_%llx_%lld_%lld_%lld",
                        (unsigned long long) (uintptr_t) model.dev_layer(il),
                        (long long) n_blocks, (long long) strip, (long long) n_stream);
                ggml_tensor * t = ggml_get_tensor(ctx0, name);
                if (t == nullptr) {
                    t = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, n_blocks, strip, 1, n_stream), 0.0f);
                    ggml_set_name(t, name);
                }
                return t;
            };

            ggml_tensor * strip_score = nullptr;
            if (use_wmma) {
                ggml_tensor * w_full = score_wmma_weights();
                ggml_tensor * m_full = score_wmma_mask();
                ggml_tensor * query = ggml_view_4d(ctx0, q, idx_dim, n_idx_h, n_query, n_stream,
                        q->nb[1], q->nb[2], q->nb[2]*n_tps, first*q->nb[2]);
                ggml_tensor * key = ggml_view_4d(ctx0, pooled, idx_dim, 1, score_blocks, n_stream,
                        pooled->nb[1], pooled->nb[1], pooled->nb[2], 0);
                ggml_tensor * weights_v = (n_query == strip) ? w_full
                        : ggml_view_4d(ctx0, w_full, n_idx_h, n_query, 1, n_stream,
                                w_full->nb[1], w_full->nb[2], w_full->nb[3], 0);
                // leading-rows view: the all-zero mask's ne0 is n_blocks, the op needs score_blocks
                ggml_tensor * mask_v = (score_blocks == n_blocks && n_query == strip) ? m_full
                        : ggml_view_4d(ctx0, m_full, score_blocks, n_query, 1, n_stream,
                                m_full->nb[1], m_full->nb[2], m_full->nb[3], 0);
                ggml_tensor * li = ggml_lightning_indexer(ctx0, query, key, weights_v, mask_v);
                res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, li, il});
                strip_score = ggml_reshape_3d(ctx0, li, score_blocks, n_query, n_stream);
            } else if (score_mem && score_bytes > 128*1024*1024) {
                const int64_t chunk = std::max<int64_t>(4096, (score_blocks + 15)/16);
                ggml_tensor * acc = nullptr;
                for (int64_t b0 = 0; b0 < score_blocks; b0 += chunk) {
                    const int64_t cb = std::min<int64_t>(chunk, score_blocks - b0);

                    ggml_tensor * pooled_c = ggml_view_3d(ctx0, pooled_s, idx_dim, cb, n_stream,
                            pooled_s->nb[1], pooled_s->nb[2], b0*pooled_s->nb[1]);

                    ggml_tensor * sc = ggml_mul_mat(ctx0, pooled_c, q_s);
                    // non-view relu: the allocator reuses the single-child mul_mat buffer for the
                    // UNARY node (ggml_op_can_inplace), so the chunked assembly does not hold the
                    // score and its relu at once (issue #60; bit-identical), and the relu node stays
                    // a non-view root the relu+head_sum fusion can match (2026-12-30 I2)
                    sc = ggml_relu(ctx0, sc);
                    sc = ggml_reshape_4d(ctx0, sc, cb, n_idx_h, n_query, n_stream);

                    ggml_tensor * summed = head_sum(sc, cb, n_query);

                    acc = acc ? ggml_concat(ctx0, acc, summed, 0) : summed;
                }
                strip_score = acc;
            } else if (score_mem) {
                strip_score = ggml_mul_mat(ctx0, pooled_s, q_s);
                // non-view relu: the allocator reuses the single-child mul_mat buffer for the UNARY
                // node, so the reserve peak stays halved (issue #60; bit-identical) while the relu
                // node stays a non-view root the relu+head_sum fusion can match (2026-12-30 I2)
                strip_score = ggml_relu(ctx0, strip_score);
                strip_score = ggml_reshape_4d(ctx0, strip_score, score_blocks, n_idx_h, n_query, n_stream);
                strip_score = head_sum(strip_score, score_blocks, n_query);
            } else {
                strip_score = ggml_mul_mat(ctx0, pooled_s, q_s);
                strip_score = ggml_reshape_4d(ctx0, strip_score, score_blocks, n_idx_h, n_query, n_stream);
                strip_score = ggml_relu(ctx0, strip_score);
                strip_score = head_sum(strip_score, score_blocks, n_query);
            }

            // one value per block, so it is cheaper to bias here than after the cells are expanded
            // (the derived path drops this tensor and lets the top-k add the bias in-kernel instead)
            if (blk_bias && !derived_bias) {
                ggml_tensor * bias_s = ggml_view_3d(ctx0, inp->bias, n_blocks, n_query, n_stream,
                        inp->bias->nb[1], inp->bias->nb[2], first*inp->bias->nb[1]);
                strip_score = ggml_add(ctx0, strip_score, bias_s);
            }

            return strip_score;
        };

        std::vector<ggml_tensor *> strips;
        for (int64_t first = 0; first < n_tps; first += strip) {
            const int64_t n_query = std::min(strip, n_tps - first);
            // Only derived-vis layers take trimmed strips (the cell-clamped top-k kernel path);
            // a CPU / non-derived-vis layer sharing inp with an earlier GPU layer keeps n_blocks.
            const int64_t score_blocks = (derived_vis && !inp->score_key_limits.empty())
                    ? inp->score_key_limits[first/strip] : n_blocks;
            GGML_ASSERT(score_blocks > 0 && score_blocks <= n_blocks);

            ggml_tensor * sc = compute_score(first, n_query, score_blocks);
            cb(sc, "indexer_score", il);

            ggml_tensor * tk = run_top_k(sc, first, n_query, score_blocks);
            cb(tk, "indexer_top_k", il);
            strips.push_back(tk);
        }

        // balanced concatenation along the query dimension keeps the strips in order
        while (strips.size() > 1) {
            ggml_tensor * right = strips.back(); strips.pop_back();
            ggml_tensor * left  = strips.back(); strips.pop_back();
            ggml_tensor * joined = ggml_concat(ctx0, left, right, 1);
            ggml_build_forward_expand(gf, joined);
            strips.push_back(joined);
        }
        top_k = strips.front();
    }
    if (score != nullptr) {
        cb(score, "indexer_score", il);
        top_k = run_top_k(score, 0, n_tps, n_blocks);
        cb(top_k, "indexer_top_k", il);
    }

    return top_k;
}

// qsa3 packed-block layouts (the F16 layouts the WMMA prefill kernel reads, ggml/src/ggml-cuda/
// fattn-qsa3.cu).  The pack itself is done by the launcher in one fused pass per tensor
// (qsa3_pack_{keys,values}_kernel); the graph passes the natural contiguous cache views
// [D, n_head_kv, n_kv] the launcher packs from, with no cast/cont node and no whole-cache
// intermediate in the compute buffer.  Keys -> [16, 4, 16, n_kv/4*n_kvh]; Values ->
// [4, 256, n_kv/4*n_kvh, 1].  Both are built only for the prefill band and a cache type the
// fused pack kernels handle; anything else leaves the VEC kernel in charge.

// Dense GQA self-attention restricted to the cells that top_k names.
// The mask build below copies the MLA sparse path in llm_graph_context::build_attn.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             top_k,
        float                     kq_scale,
        int                       il) {
    // the attention reads Q as F32, as in build_attn
    if (q_cur->type == GGML_TYPE_BF16) {
        q_cur = ggml_cast(ctx0, q_cur, GGML_TYPE_F32);
    }

    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_top_k, so top_k is unaffected.
    if (ggml_tensor * k_rot = inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
    }

    if (ggml_tensor * v_rot = inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, v_rot);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    // Fused sparse FA (top-k cells only) vs dense masked FA: see qwen4exp_qsa_sparse().
    const bool qsa_sparse = qwen4exp_qsa_sparse(model, hparams, il, cparams);

    // the derived visibility keys live in this layer's QSA graph input set (null on the tensor
    // path, where the kernel keeps gathering the mask); gate on this layer's device support so a
    // CPU (or non-derived-vis) layer never inherits cell_vis/q_vis created by a GPU layer sharing
    // the same compress ratio
    ggml_tensor * qsa_cell_vis = nullptr;
    ggml_tensor * qsa_q_vis    = nullptr;
    ggml_tensor * qsa_vis_col  = nullptr;
    if (qsa_sparse && qsa_derived_vis_supported(model, hparams, il, cparams.type_k, cparams.type_v)) {
        const auto it_qsa = qsa_inps.find((uint32_t) hparams.dsv4_compress_ratios[il]);

        if (it_qsa != qsa_inps.end()) {
            qsa_cell_vis = it_qsa->second->cell_vis;
            qsa_q_vis    = it_qsa->second->q_vis;
            qsa_vis_col  = it_qsa->second->q_vis_col;
        }
    }

    // the derived-visibility path leaves the mask unreferenced (unallocated: the -800 MiB win).
    // Otherwise use the cell-indexed QSA mask (never the row-indexed self_attn_mask.raw under
    // fused_kv_rows, whose ne[0]=n_kv_rows and ne[3]=n_slices are row-indexed rather than cell-indexed).
    const bool qsa_derive_vis = qsa_sparse && qsa_cell_vis != nullptr;
    ggml_tensor * kq_mask = qsa_derive_vis
            ? nullptr
            : qsa_get_cell_kq_mask(*this, mctx_cur, inp->self_attn_mask, qsa_inps);

    ggml_tensor * kq_mask_top_k = nullptr;

    if (kq_mask != nullptr) {
    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

    // reshape KQ mask into tensor with rows of size 1:
    // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
    // this will be our source of zero values for unmasking top k mask elements
    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    // modify KQ mask by unmasking elements that are in top_k indices
    // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
    kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

    // reshape to restore the original shape of KQ mask:
    // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    // combine with the original kq mask
    kq_mask_top_k = ggml_add(ctx0, kq_mask_top_k, kq_mask);
    }

    // wip/kv-residency (TODO #118) B-A step 2: the ATTENDANCE POOL -- the sparse decode reads its K/V out
    // of a compact device pool through a page table instead of the whole cache (`BA-POOL-DESIGN.md`).  The
    // pool carries copies only; the CELL-indexed cache tensor (the pinned host mirror) stays authoritative,
    // so the mask / visibility keys keep addressing cells and only the K/V gather is redirected.
    //
    // Decode band only: a prefill's union of selections is not sparse (every block is somebody's top-k), so
    // a prefill chunks through the pool would thrash it and would need the capacity of the whole context.
    // A batch too wide for the pool takes the cell-indexed path instead (`kv_pool_serves`).
    ggml_tensor * top_k_kv = nullptr;
    if (qsa_sparse && mctx_cur->has_kv_pool()) {
        const int64_t pool_band = std::max<int64_t>(QSA_DECODE_BAND, (int64_t) cparams.n_rs_seq + 1);
        if (n_tokens <= pool_band && mctx_cur->kv_pool_serves((uint32_t) n_tokens)) {
            top_k_kv = mctx_cur->build_kv_pool_resolve(ctx0, top_k, inp->get_k_idxs(), il);
            ggml_build_forward_expand(gf, top_k_kv);
        }
    }
    // ours: a batch that wrote the mirror without the resolve unmaps the pages it wrote (ggml_kv_pool_drop)
    if (top_k_kv == nullptr && mctx_cur->has_kv_pool()) {
        if (ggml_tensor * drop = mctx_cur->build_kv_pool_drop(ctx0, inp->get_k_idxs(), il)) {
            ggml_build_forward_expand(gf, drop);
        }
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = top_k_kv != nullptr ? mctx_cur->get_k_pool(ctx0, il) : mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = top_k_kv != nullptr ? mctx_cur->get_v_pool(ctx0, il) : mctx_cur->get_v(ctx0, il);
    // the natural cache views, kept for the qsa3 packs (which must cast before permuting)
    ggml_tensor * k_raw = k;
    ggml_tensor * v_raw = v;
    ggml_tensor * cur;

    if (qsa_sparse) {
        // same view/permute as build_attn_mha does internally
        const int64_t n_stream = k->ne[3];
        ggml_tensor * q_p = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream,
                q->nb[1], q->nb[2], q->nb[3]/n_stream, 0);
        q_p = ggml_permute(ctx0, q_p, 0, 2, 1, 3);
        k = ggml_permute(ctx0, k, 0, 2, 1, 3);
        v = ggml_permute(ctx0, v, 0, 2, 1, 3);

        // kq_mask is null on the derived-visibility path (the graph never creates it): the kernel
        // derives each cell's visibility from cell_vis/q_vis instead - see findings 2c
        cur = ggml_flash_attn_qsa(ctx0, q_p, k, v, top_k, kq_mask, kq_scale, 0.0f,
                qsa_cell_vis, qsa_q_vis);
        if (qsa_vis_col != nullptr) {
            // the token's cell_vis column: the batch holds more than one sequence (issue #445)
            ggml_flash_attn_qsa_set_vis_col(cur, qsa_vis_col);
        }
        if (top_k_kv != nullptr) {
            // the K/V gather follows the page table; the mask / visibility keys stay at the cell ids
            ggml_flash_attn_qsa_set_kv_idx(cur, top_k_kv);
        }
        // qsa3 (packed-block WMMA) needs the packed F16 layouts; it is prefill-only, so the whole
        // W=1..8 decode/verify band keeps the VEC kernel and width purity holds by construction.
        // Compile-time gate (see LLAMA_QSA3_ENABLE at the top of this file, default 1) plus the
        // backend probe: never materialise the F16 packs when the acting device's qsa3 predicate
        // will not read them (the runtime arch/env policy lives there; issue #59/#60).
        constexpr bool qsa3_pack = LLAMA_QSA3_ENABLE != 0;
        if (qsa3_pack && n_stream == 1 && q_p->ne[1] >= 128 && k_raw->ne[0] == 256 && k_raw->ne[2] % 4 == 0 &&
            k_raw->ne[3] == 1 && v_raw->ne[3] == 1 && k_raw->ne[1] == v_raw->ne[1] && k_raw->ne[2] == v_raw->ne[2] &&
            qwen4exp_qsa3_key_type(k_raw->type) && qwen4exp_qsa3_value_type(v_raw->type) &&
            ggml_is_contiguous(k_raw) && ggml_is_contiguous(v_raw) &&
            qsa3_op_supported(model, hparams, il, k_raw->type, v_raw->type)) {
            // The launcher packs the natural contiguous cache views into the block layouts itself
            // (one fused pass); no graph cast/cont node, no n_ctx-proportional compute buffer.
            ggml_flash_attn_qsa_set_packed(cur, k_raw, v_raw);
        }

        ggml_flash_attn_qsa_set_prec(cur, GGML_PREC_F32);
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
        cb(cur, "kqv_out", il);

        // the rotation is its own inverse, so undo it on the value side of the output
        if (ggml_tensor * v_rot = inp->self_v_rot[il]) {
            cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
        }

        return cur;
    }

    cur = build_attn_mha(q, k, v, kq_mask_top_k, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (ggml_tensor * v_rot = inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
    }

    return cur;
}

// Collapse the hc streams by their mean.  A DFlash/DSpark drafter taps the target's layer inputs and
ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no context, no cache, or no ratio means dense.
    // LLAMA_QSA_OFF=1 forces the dense no-indexer regime everywhere (a plain-dense reference:
    // no indexer store, scoring or sparse selection at any layer) - a gate knob, default OFF.
    const bool qsa_off = qwen4exp_qsa_off();
    const bool qsa = !qsa_off && mctx_hyb != nullptr && mctx_hyb->get_idx() != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * top_k = nullptr;
    if (qsa) {
        // The selection keeps min(n_kv, top_k + ratio - 1) cells. While the cache holds no more
        // cells than that, every cell is selected and the top-k mask is a no-op on the causal
        // mask, so attend dense (same result) and only store this ubatch's indexer keys for
        // when the context grows past the budget. Mirrors the reference "seqlen <= topk" path.
        const int64_t r     = hparams.dsv4_compress_ratios[il];
        const int64_t n_kv  = mctx_hyb->get_idx()->get_n_kv();
        const int64_t width = (int64_t) hparams.indexer_top_k + r - 1;
        // LLAMA_QSA_DENSE_SHORTCUT: attend dense while every cell is still selected (n_kv <= the
        // selection width).  **DEFAULT OFF as of 2026-09-19 = always QSA** (the env name matches B
        // for cross-testing; LLAMA_QSA_DENSE_SHORTCUT=1 restores the dense shortcut).
        //
        // It was DEFAULT ON for B parity, on the reasoning that below the width the top-k selects
        // every cell, so sparse attention saves no work while still paying the indexer + top-k.
        // That stopped being true once qsa3 landed: measured at pp2048 (single ubatch, every cell
        // selected, gfx1151) the qsa3 attention kernel is 137.8 ms vs 149.9 ms for the dense
        // flash_attn_ext_f16 - i.e. qsa3 is already 8 % faster on the attention even when nothing
        // is skipped.  The path only still lost because the indexer + top-k (20.9 ms) costs more
        // than the kernel saves (12.1 ms), so the shortcut's net value had fallen to ~1 % at short
        // prefill and ~0 at depth.  It also left a numerics discontinuity at n_kv == width and kept
        // qsa3 out of every <= 2051-token validation (a `-c 2048` PPL exercise was silently dense).
        // Removing the split makes the prefill attention path uniform and always exercised; the
        // remaining gap is an indexer/top-k cost to attack, not a reason to keep two regimes.
        //
        // History (kept because it documents the alternative): the shortcut was once opt-in OFF
        // while a llama-bench-only multi-ubatch artifact (pp4096+@0 slower with it on) lacked a root
        // cause. Root-caused 2026-09-08/09: llama-bench's sync-free decode pipeline x ggml-gallocr's
        // single-layout alloc-fallback doing an unconditional full-device sync on every dense/sparse
        // topology flip (record: benchmarks/2026-09-10-*-shortcut-fix.md).  NOTE (2026-09-06): the
        // follow-up that removed that sync (ggml_gallocr_reserve_n_probe - sync only when a buffer
        // must grow) was UNSAFE across backends and has been reverted: a re-reserve re-points tensor
        // addresses while the previous ubatch's kernels may still be in flight on other GPUs
        // (cross-GPU race -> in-kernel spin / memory faults at multi-ubatch prefill, reproduced on
        // 3x R9700 gfx1201).  The per-flip full-device sync is back (upstream behavior).  Note the
        // dense path's numerics below the width equal the LLAMA_QSA_SPARSE_FA=0 masked-dense path -
        // useful as a cross-check, and still reachable with LLAMA_QSA_DENSE_SHORTCUT=1.  Decode is
        // unaffected by this default either way: it stays dense via qsa_dense_decode_until below.
        //
        // ARCH POLICY (2026-09-21, gfx1201 port; RDNA3_0 re-measured 2026-12-30): the WIP's
        // always-QSA default (shortcut OFF) was measured on gfx1151, where qsa3 makes the sparse
        // attention competitive below the selection width.  On gfx1201 the VEC QSA path is NOT:
        // measured 2026-09-21, 3x R9700 -sm tensor, IQ4_XS, -b/-ub 2048, restoring the shortcut
        // took pp2048 1539.6 -> 2097.4, pp8192 2169.8 -> 2429.5, pp32768 2359.4 -> 2420.5
        // (+36 % / +12 % / +2.6 %).  The shortcut also gates the first ~2051 tokens of EVERY
        // prefill, so it is not a pp2048-only effect.  Now that the packed-WMMA qsa3 prefill is
        // default ON for RDNA3_0 too (r692/r696), always-QSA wins there as well: gfx1100
        // 2026-12-30 (Qwen4 GSQ, q8_0 KV, ub512, 2 interleaved rounds) shortcut OFF vs ON reads
        // pp512 2741/2816 vs 2682/2756 (+2.2 %), pp2048 3631/3700 vs 3459/3556 (+4.5 %),
        // pp4096 3814/3854 vs 3772/3738 (+2.1 %), pp8192 3855/3891 vs 3798/3825 (+1.6 %).
        // RDNA3 (gfx11xx) therefore defaults to always-QSA; other arches keep the shortcut ON.
        // LLAMA_QSA_DENSE_SHORTCUT=1 restores the dense shortcut for A/B.
        static const bool shortcut = [] {
            const char * env = getenv("LLAMA_QSA_DENSE_SHORTCUT");
            if (env != nullptr) return atoi(env) != 0;
            const int gfx = qsa_arch_gfx();
            return !(gfx >= 0x1100 && gfx < 0x1200);   // RDNA3/3.5: always-QSA
        }();
        // ARCH POLICY (re-measured 2026-09-22, fork `gap-closing-r13`, qwen4exp IQ4_NL f16 KV):
        // decode uses the plain dense attend while n_kv < the per-arch crossover depth and
        // QSA (sparse) at/above it.  gfx1151 (Strix Halo, 1 GPU) - interleaved forced-dense vs
        // forced-sparse, `-n 200 --ctx-checkpoints 0`: 16K dense 30.4 / sparse 29.4 (dense +3.4 %),
        // 32K 28.7 / 28.6 (parity), 48K 27.4 / 27.9 (sparse +1.8 %), 64K 26.1 / 27.3 (sparse
        // +4.6 %) -> the gfx1151 crossover is now **32K**, down from the 64K of the 2026-09-07
        // tables.  The move is the derived indexer cache (patches/0021): with it ON the sparse
        // decode stops re-pooling the raw indexer cache every step, which is what the old 64K
        // threshold was sized around.  gfx1201 (3x R9700) - dense wins at every measured depth
        // (8K-160K, flat ~8 %), so it never switches.  PREFILL has its own crossover
        // (qsa_dense_prefill_until, below).  The indexer keys are stored as the width-shortcut
        // does, so the sparse path takes over seamlessly above the depth.
        // LLAMA_QSA_DENSE_DECODE_UNTIL overrides the threshold in tokens (0 disables the
        // gate = QSA decode always, for A/B).
        static const int64_t qsa_dense_decode_until = []() -> int64_t {
            const int64_t env = qsa_env_tokens("LLAMA_QSA_DENSE_DECODE_UNTIL");
            if (env >= 0) {
                return env;
            }
            return qsa_arch_gfx() == 0x1151 ? 32768 : ((int64_t) 1 << 62);  // gfx1151 crossover ~32K; else dense always
        }();
        // the prefill counterpart: dense below `qsa_dense_prefill_until`, sparse above.  DEFAULT 0 =
        // **QSA prefill always**, the documented ARCH POLICY (2026-09-07 crossover tables;
        // beta/qwen4exp/README.md + wip/archive/qwen4exp/discovery/2026-09-07-qsa-dense-crossover-
        // tables-soar-halo.md): "decode uses the dense attend below a per-arch depth and QSA above;
        // **prefill is always QSA**" - on Soar (gfx1201, 3x R9700 tensor) QSA wins prefill from ~8K
        // monotonically to +181 % @160K, on Halo from ~16K, so there is no dense-prefill regime to
        // default to on either arch.  The knob exists because the crossover was not
        // depth-configurable (TODO item 9); it is opt-in only (LLAMA_QSA_DENSE_PREFILL_UNTIL=<tokens>,
        // K/M/G suffixes), 0 = the default = sparse prefill always.
        //
        // If it is ever turned on by default, measure it in the *comparable* shape: the 2026-09-07
        // tables are pp2048 *at depth*, and that record explicitly rejects the whole-prompt banner
        // shape ("the old \"dense wins prefill at 30K\" record is obsolete ... also a non-comparable
        // whole-prompt llama-cli banner").  The 2026-09-12 dev-box A/B below is that non-comparable
        // shape, so it documents what the knob does rather than setting a default: whole-prompt pp,
        // arm at `=1000000000` vs `=0`, r2, interleaved, gfx1151 IQ4_XS f16, b=ub=2048 -
        // pp4096 754.6/740.8 (dense +2.4 %), pp8192 747.3/737.8 (dense +1.6 %),
        // pp16384 712.4/735.1 (sparse +3.0 %), pp32768 604.5/709.5 (sparse +17.4 %).
        // Full data, gates and caveats: wip/strix-halo/qsa-item9/RECORD-2026-09-12-qsa-prefill-crossover.md
        static const int64_t qsa_dense_prefill_until = []() -> int64_t {
            const int64_t env = qsa_env_tokens("LLAMA_QSA_DENSE_PREFILL_UNTIL");
            return env >= 0 ? env : 0;
        }();
        // the dense decode band and the verify width: a speculative verify batch must take the
        // dense decode arm whenever the W=1 decode does (see QSA_DECODE_BAND above).  The widest
        // batch that can be a verify is n_rs_seq + 1 (the rollback bound = the longest
        // enabled draft + 1), so the effective band is at least that wide; it is 1 without
        // speculation, which leaves the plain QSA_DECODE_BAND in charge.
        const int64_t qsa_decode_band = std::max<int64_t>(QSA_DECODE_BAND, (int64_t) cparams.n_rs_seq + 1);
        if (shortcut && n_kv <= width) {
            build_qsa_store_k(mctx_hyb, cur, il);
        } else if (qsa_dense_decode_until > 0 && n_tokens <= qsa_decode_band && n_kv < qsa_dense_decode_until &&
                   !qwen4exp_kv_streams(mctx_hyb, n_kv)) {
            // arch policy gate: dense decode below the crossover depth (store keys only).
            // qsa_decode_band, not n_tokens == 1: the verify batch must take the same arm as
            // the W=1 decode (see QSA_DECODE_BAND above).
            // B2: ... but NOT while the KV is streaming -- a spilled read is `bytes/55.7 GB/s` over the link,
            // so the dense arm's `O(depth)` read dominates and the sparse arm wins (see qwen4exp_kv_streams).
            build_qsa_store_k(mctx_hyb, cur, il);
        } else if (qsa_dense_prefill_until > 0 && n_tokens > qsa_decode_band &&
                   n_kv < qsa_dense_prefill_until) {
            // arch policy, prefill half: dense attend below the prefill crossover (store keys
            // only).  n_tokens > qsa_decode_band keeps this arm disjoint from the decode one, so
            // a W=1 decode and a W=(--spec-draft-n-max + 1) verify of the same state still take
            // the same arm; a prefill chunk is > the band by definition (a chunk <= the band
            // cannot be distinguished from a verify batch - that is the point).
            build_qsa_store_k(mctx_hyb, cur, il);
        } else {
            // pass the cell-indexed QSA mask (never the row-indexed self_attn_mask.raw under
            // fused_kv_rows); when derived_vis is active, build_qsa_top_k leaves it unreferenced
            top_k = build_qsa_top_k(mctx_hyb, cur, inp_pos,
                    qsa_get_cell_kq_mask(*this, inp->mctx, inp->self_attn_mask, qsa_inps), sections, il);
        }
    }

    // Each query head packs the query and gate together.
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (top_k) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, top_k, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        // ours: the dense arm wrote the mirror without the pool's resolve (see build_attn_qsa)
        if (inp->mctx->has_kv_pool()) {
            if (ggml_tensor * drop = inp->mctx->build_kv_pool_drop(ctx0, inp->get_k_idxs(), il)) {
                ggml_build_forward_expand(gf, drop);
            }
        }
    }
    cb(cur, "attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = build_mul_act(cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

// no-memory attention for clef-2: the ubatch is the whole sequence and the selection mask keeps the top blocks + tail
ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_no_mem(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        int                     il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * sel = nullptr;
    if (inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0) {
        sel = build_qsa_sel_no_mem(inp_kpool, cur, inp_pos, il);
    }

    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr, n_rot, sections, rope_type, n_ctx_orig,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr, n_rot, sections, rope_type, n_ctx_orig,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    GGML_ASSERT(sel != nullptr);
    const int64_t n_kv_pad = sel->ne[0] - Kcur->ne[2];
    Kcur = ggml_pad(ctx0, Kcur, 0, 0, n_kv_pad, 0);
    Vcur = ggml_pad(ctx0, Vcur, 0, 0, n_kv_pad, 0);
    cur = build_attn_mha(Qcur, Kcur, Vcur, sel, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);
    cur = build_mul_act(cur, gate_sigmoid);
    cb(cur, "attn_gated", il);
    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);
    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp ? inp->mctx : nullptr;

    // without memory, the ubatch is one sequence that starts from a zero state
    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(!inp || ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, n_seq_tokens, n_seqs, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    // beta and alpha stay F32: the delta net reads F32 gates
    const ggml_type act_type = ggml_get_compute_type(ctx0);
    ggml_set_compute_type(ctx0, GGML_TYPE_F32);

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur ? mctx_cur->get_r_l(il) : nullptr;
    ggml_tensor * ssm_states_all  = mctx_cur ? mctx_cur->get_s_l(il) : nullptr;

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = nullptr;
    if (inp) {
        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    } else {
        // the tensor split policy places a cache_s_l tensor's heads on matching devices; shape this
        // zero state the same way (2-D like the recurrent cache, then reshaped below) so a tensor split
        // gives every device its own head slice instead of a full mirrored copy the GDN op rejects
        ggml_tensor * state_zero = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_s(), n_seqs);
        ggml_format_name(state_zero, "cache_s_l%d", il);
        state = ggml_fill(ctx0, state_zero, 0.0f);
    }
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (inp) {
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else {
        output = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state).first;
    }

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    ggml_set_compute_type(ctx0, act_type);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il, ggml_tensor * cur_full,
        bool reduce_scatter) {
    // the FFN writes the type of the streams: F32 once get_rows has cropped the BF16 residual
    qwen4exp_compute_type ct(ctx0, cur->type);
    // a fully dense file has no routed experts: a plain SILU FFN instead of the MoE below
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    // The shared expert is mirrored under -sm tensor while the MoE output is a partial sum: expanding the shared
    // expert first keeps it in the same meta-backend segment as the MoE (before the MoE AllReduce), so its Q8_1
    // activation is quantized once for both instead of again after the segment boundary.  Node order only;
    // LLAMA_SHEXP_FIRST=0 restores the old order (A/B).
    static const bool shexp_first = [] { const char * e = getenv("LLAMA_SHEXP_FIRST"); return e == nullptr || atoi(e) != 0; }();
    ggml_tensor * ffn_shexp = nullptr;
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);
        if (shexp_first) {
            ggml_build_forward_expand(gf, ffn_shexp);
        }
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur_full ? cur_full : cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    if (cur_full != nullptr) {
        // sequence parallelism: this device's tokens of the routed sum (reduce-scattered when the scatter is the
        // node right behind the reduce point, which the immediate expansion keeps it)
        moe_out = ggml_token_scatter(ctx0, moe_out, reduce_scatter);
        ggml_build_forward_expand(gf, moe_out);
    }

    // shared experts, as in the Qwen3Next reference
    if (ffn_shexp != nullptr) {
        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        if (cur_full != nullptr) {
            // A5/Qwen4: the shared-expert gate is an F32 weight; its tiny-M MMB path is admitted on a
            // token-count floor, so the token-split local slice below the floor would take a different
            // kernel than the full-token OFF run.  Tell the dispatch the full token count (the shape and
            // grid still use the local slice) -- same arithmetic as OFF, no gather, no split change.
            ggml_mul_mat_set_full_tokens(shared_gate, (int32_t) n_tokens);
        }
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        // float experts (the BF16 MTP layer of NVFP4 files) and experts in host memory write F32, also with BF16 activations
        cur = build_add_act(moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

// The PLE n-gram hash, shared by the gather (set_input) and the read-ahead
// predictor so the two cannot drift: idx[i*n_heads + h] for token i, given the
// token ids and their predecessors (prev oldest-first, LLAMA_TOKEN_NULL where
// there is none).
static void qwen4exp_ple_rows(const llama_hparams & hp,
                              const llama_token * tok, const llama_token * prev,
                              int64_t n_tokens, int32_t * idx) {
    const int64_t n_gram   = hp.ple_ngram_size;
    const int64_t n_heads  = hp.ple_n_heads;
    const int64_t per_gram = hp.ple_heads_per_ngram;
    const int64_t eos      = hp.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int64_t> ctx(n_gram);
    for (int64_t i = 0; i < n_tokens; ++i) {
        ctx[0] = tok[i];
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hp.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
            }
        }
    }
}

void llama_model_qwen4exp::ple_prefetch(const llama_batch_ext & batch) const {
    if (!lazy_reader || hparams.ple_n_heads == 0 || batch.tokens.empty()) {
        return;
    }
    const int64_t n       = (int64_t) batch.tokens.size();
    const int64_t n_gram  = hparams.ple_ngram_size;
    const int64_t n_prev  = n_gram - 1;
    const int64_t n_heads = hparams.ple_n_heads;
    if (n_heads <= 0 || n_prev <= 0) {
        return;
    }
    auto tok_of = [&](int64_t i) -> llama_token {
        const auto & t = batch.tokens[(size_t) i];
        return (t.has_embd || t.embd_row >= 0 || t.id < 0) ? hparams.ple_embd_token : t.id;
    };
    bool by_order = batch.n_embd > 0;
    for (int64_t i = 0; i < n; ++i) {
        const auto & t = batch.tokens[(size_t) i];
        if (t.has_embd || t.embd_row >= 0 || t.id < 0) {
            by_order = true;
        }
    }
    std::vector<llama_token> tok((size_t) n);
    std::vector<llama_token> prev((size_t) n * n_prev, LLAMA_TOKEN_NULL);
    std::vector<char>        has_hist((size_t) n, 0);
    for (int64_t i = 0; i < n; ++i) {
        tok[(size_t) i] = tok_of(i);
    }
    std::unordered_map<llama_seq_id, std::vector<int64_t>> seq_lists;
    for (int64_t i = 0; i < n; ++i) {
        const auto & t = batch.tokens[(size_t) i];
        if (t.seq_ids.size() != 1) {
            continue; // ambiguous shared token; the gather asserts this too
        }
        seq_lists[*t.seq_ids.begin()].push_back(i);
    }
    for (const auto & kv : seq_lists) {
        const auto & list = kv.second;
        for (size_t ord = 0; ord < list.size(); ++ord) {
            const int64_t i = list[ord];
            bool ok = true;
            const llama_pos p_base = batch.tokens[(size_t) list[0]].pos[0];
            const llama_pos p_i    = batch.tokens[(size_t) i].pos[0];
            for (int64_t k = 1; k <= n_prev; ++k) {
                llama_token pred = LLAMA_TOKEN_NULL;
                if (by_order) {
                    const llama_pos pp = p_base + (llama_pos) ord - (llama_pos) k;
                    if (pp < 0) {
                        // genuine sequence start: NULL/EOS-reset is the real predictor
                    } else if ((int64_t) ord >= k) {
                        pred = tok[(size_t) list[ord - (size_t) k]];
                    } else {
                        ok = false;
                        break;
                    }
                } else {
                    if (p_i - k < 0) {
                        // genuine sequence start
                    } else {
                        bool found = false;
                        for (int64_t j = (int64_t) ord - 1; j >= 0; --j) {
                            const int64_t ji = list[(size_t) j];
                            if (batch.tokens[(size_t) ji].pos[0] == p_i - k) {
                                pred = tok[(size_t) ji];
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            ok = false;
                            break;
                        }
                    }
                }
                prev[(size_t) i * n_prev + (size_t) (n_prev - k)] = pred;
            }
            has_hist[(size_t) i] = ok;
        }
    }
    std::vector<int32_t> idx((size_t) n * n_heads);
    qwen4exp_ple_rows(hparams, tok.data(), prev.data(), n, idx.data());
    std::vector<int32_t> use;
    use.reserve(idx.size());
    for (int64_t i = 0; i < n; ++i) {
        if (!has_hist[(size_t) i]) {
            continue;
        }
        for (int64_t h = 0; h < n_heads; ++h) {
            use.push_back(idx[(size_t) i * n_heads + h]);
        }
    }
    if (!use.empty()) {
        lazy_reader->prefetch(use.data(), use.size());
    }
}

void llama_model_qwen4exp::ple_prefetch(const llama_ple_prefetch & req) const {
    if (!lazy_reader || hparams.ple_n_heads == 0 || req.n_tokens == 0 || req.tokens == nullptr) {
        return;
    }
    const int64_t n       = (int64_t) req.n_tokens;
    const int64_t n_gram  = hparams.ple_ngram_size;
    const int64_t n_prev  = n_gram - 1;
    const int64_t n_heads = hparams.ple_n_heads;
    if (n_heads <= 0 || n_prev <= 0) {
        return;
    }
    std::vector<llama_token> tok((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const llama_token t = req.tokens[i];
        tok[(size_t) i] = t < 0 ? hparams.ple_embd_token : t;
    }
    auto hist_tok = [&](size_t idx) -> llama_token {
        const llama_token t = req.history[idx];
        return t < 0 ? hparams.ple_embd_token : t;
    };
    std::vector<llama_token> prev((size_t) n * n_prev, LLAMA_TOKEN_NULL);
    std::vector<char> has_hist((size_t) n, 0);
    for (int64_t i = 0; i < n; ++i) {
        bool ok = true;
        for (int64_t k = 1; k <= n_prev; ++k) {
            llama_token pred = LLAMA_TOKEN_NULL;
            bool have = false;
            if (req.pos != nullptr) {
                const llama_pos p = req.pos[i];
                if (p < 0) {
                    ok = false;
                    break;
                }
                if (p - k < 0) {
                    // genuine sequence start
                    have = true;
                }
            }
            if (!have) {
                if ((int64_t) k <= i) {
                    pred = tok[(size_t) (i - k)];
                    have = true;
                } else if (req.history != nullptr && (size_t) (k - i) <= req.n_history) {
                    pred = hist_tok(req.n_history - (size_t) (k - i));
                    have = true;
                }
            }
            if (!have) {
                // a required predecessor cannot be proven: skip this token instead of guessing
                ok = false;
                break;
            }
            prev[(size_t) i * n_prev + (size_t) (n_prev - k)] = pred;
        }
        has_hist[(size_t) i] = ok;
    }
    std::vector<int32_t> idx((size_t) n * n_heads);
    qwen4exp_ple_rows(hparams, tok.data(), prev.data(), n, idx.data());
    std::vector<int32_t> use;
    use.reserve(idx.size());
    for (int64_t i = 0; i < n; ++i) {
        if (!has_hist[(size_t) i]) {
            continue;
        }
        for (int64_t h = 0; h < n_heads; ++h) {
            use.push_back(idx[(size_t) i * n_heads + h]);
        }
    }
    if (!use.empty()) {
        lazy_reader->prefetch(use.data(), use.size(), req.low_priority);
    }
}

// File pages the kernel has reclaimed so far (pgsteal_file; the pgsteal_* sum on a kernel without it) plus page-cache drops,
// or UINT64_MAX when it cannot be read.  Only its changes matter: llm_graph_input_ple forgets which PLE pages it gave to
// madvise whenever it moves.
static uint64_t ple_reclaim_count() {
#if defined(__linux__)
    FILE * f = fopen("/proc/vmstat", "r");
    if (f == nullptr) {
        return UINT64_MAX;
    }
    char key[64];
    unsigned long long v = 0;
    uint64_t file = 0, any = 0, drop = 0;
    bool has_file = false, has_any = false;
    while (fscanf(f, "%63s %llu", key, &v) == 2) {
        if (strcmp(key, "pgsteal_file") == 0) {
            file = v; has_file = true;
        } else if (strncmp(key, "pgsteal_", 8) == 0) {
            any += v; has_any = true;
        } else if (strcmp(key, "drop_pagecache") == 0) {
            drop = v;
        }
    }
    fclose(f);
    if (!has_file && !has_any) {
        return UINT64_MAX;
    }
    return (has_file ? file : any) + drop;
#else
    return UINT64_MAX;
#endif
}

class llm_graph_input_ple : public llm_graph_input_i {
public:
    llm_graph_input_ple(const llama_model_qwen4exp & pmodel,
                        const llama_kv_cache_context * mctx,
                        int n_threads) : pmodel(pmodel), mctx(mctx), n_threads(n_threads) {}
    virtual ~llm_graph_input_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = params.mctx ? static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn() : nullptr;
        if (emb != nullptr) {
            return emb->ne[1] == params.ubatch.n_tokens;
        }
        return rows->ne[0] == (int64_t) pmodel.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens] (device-table path: graph get_rows)
    ggml_tensor * emb  = nullptr;   // F32 [ple_head_dim * n_heads, n_tokens] (host-table path: set_input gathers)

    const llama_model_qwen4exp & pmodel;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // the host gather's thread ceiling, from cparams.n_threads_batch (--threads/-tb), see set_input()
    const int n_threads;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hp = pmodel.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hp.ple_image_token_id != 0
        ? (llama_token) hp.ple_image_token_id
        : (llama_token) hp.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        // upstream #29622/#30257: a mixed batch distinguishes embedded rows from raw tokens
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hp.ple_ngram_size;
    const int64_t n_heads  = hp.ple_n_heads;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    if (mctx) {
        // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
        mctx->get_prev_tokens(*ubatch, n_prev, prev);
    } else {
        // the ubatch holds the whole sequences, in order
        prev.assign(n_tokens*n_prev, LLAMA_TOKEN_NULL);
        std::map<llama_seq_id, std::vector<llama_token>> hist;
        for (int64_t i = 0; i < n_tokens; ++i) {
            auto & h = hist[ubatch->seq_id[i][0]];
            std::copy(h.begin(), h.end(), prev.begin() + i*n_prev + (n_prev - (int64_t) h.size()));
            h.push_back(tok_of(i));
            if ((int64_t) h.size() > n_prev) {
                h.erase(h.begin());
            }
        }
    }

    {
        std::vector<llama_token> tok(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            tok[i] = tok_of(i);
        }
        qwen4exp_ple_rows(hp, tok.data(), prev.data(), n_tokens, idx.data());
    }

    if (pmodel.lazy_reader) {
        // managed path: dequantize the needed rows straight into the graph input.
        // gather() lays dst out as dst[(i*n_heads + h)*ple_head_dim + d], which is
        // exactly the flat layout of emb ([ple_head_dim*n_heads, n_tokens]).
        // A recoverable read/scratch failure is reported as a graph-setup error
        // rather than aborting the process.
        qwen4exp_host_scratch & scratch = qwen4exp_ple_scratch(pmodel);
        std::lock_guard<std::mutex> scratch_lock(scratch.mtx);
        try {
            scratch.resize(idx.size() * pmodel.hparams.ple_head_dim);
        } catch (const std::bad_alloc &) {
            throw std::runtime_error("qwen4exp: out of memory allocating the PLE gather scratch");
        }
        if (!pmodel.lazy_reader->gather(idx.data(), idx.size(), scratch.data(), n_threads)) {
            throw std::runtime_error("qwen4exp: PLE manager gather failed (row read or scratch allocation)");
        }
        ggml_backend_tensor_set(emb, scratch.data(), 0, scratch.size()*sizeof(float));

        if (debug) {
            fprintf(stderr, "ple managed: %" PRId64 " tokens, cache hits=%" PRIu64 " misses=%" PRIu64 " bytes=%" PRIu64 "\n",
                    n_tokens, pmodel.lazy_reader->hits(), pmodel.lazy_reader->misses(),
                    pmodel.lazy_reader->bytes_read());
        }
    } else if (emb != nullptr) {
        // host-resident table (memory-mapped or in RAM): gather it here, exactly as the
        // CPU get_rows would (same to_float dequant), so that no CPU get_rows node cuts
        // the graph into GPU/CPU/GPU splits with a launch + sync per ubatch. The mmap
        // pages are random-access, so queue every distinct page with one WILLNEED batch
        // instead of taking the faults one after another (~0.2 ms each from NVMe).
        const ggml_tensor * tab = pmodel.per_layer_tok_embd;
        const size_t  row_size = ggml_row_size(tab->type, tab->ne[0]);
        const int64_t dim      = tab->ne[0];
        GGML_ASSERT(dim == hp.ple_head_dim);
        GGML_ASSERT(tab->data != nullptr);

        const auto * traits = ggml_get_type_traits(tab->type);

#if defined(__linux__) || defined(__APPLE__)
        {
            const long page = sysconf(_SC_PAGESIZE);
            if (page > 0) {
                const uintptr_t base  = (uintptr_t) tab->data;
                const uintptr_t mask  = ~((uintptr_t) page - 1);
                const uintptr_t first = base & mask;
                // the pages already given to MADV_WILLNEED, one bit per page; the Linux arm below is the only one that
                // can fill it in (a mark is only sound where the kernel's own reclaim counters can be read back)
                std::atomic<uint64_t> * advised = nullptr;
#if defined(__linux__)
                // LLAMA_PLE_ADVISE_ONCE (default 1, DIAGNOSTIC.md §4): in a prompt-sized batch, give each page of the table
                // to madvise(MADV_WILLNEED) once instead of once per row.  A 2048-token ubatch gathers ~33k rows; once their
                // pages are resident the per-row calls cost 15-25 ms of host time and change nothing.  A page given once can
                // be reclaimed later, though, and the per-row call is what reads it back in one batch when the box is short
                // of RAM, so the marks are forgotten whenever the kernel reports file-page reclaim (or a page-cache drop)
                // since the previous batch, or cannot report it: under memory pressure this is the per-row path every
                // batch.  A decode step's few rows keep the per-row path (they cost less than reading the reclaim counter).
                // =0: the per-row path everywhere.
                static const bool advise_once = [] { const char * e = getenv("LLAMA_PLE_ADVISE_ONCE"); return e == nullptr || atoi(e) != 0; }();
                if (advise_once && idx.size() >= 4096) {
                    std::call_once(pmodel.ple_advised_once, [&] {
                        const size_t n_pages = (base + ggml_nbytes(tab) - first + (size_t) page - 1) / (size_t) page;
                        pmodel.ple_advised_words = (n_pages + 63) / 64;
                        pmodel.ple_advised.reset(new (std::nothrow) std::atomic<uint64_t>[pmodel.ple_advised_words]());
                    });
                    advised = pmodel.ple_advised.get();
                    const uint64_t reclaim = ple_reclaim_count();
                    const uint64_t prev    = pmodel.ple_reclaim_seen.exchange(reclaim, std::memory_order_relaxed);
                    if (advised != nullptr && (reclaim == UINT64_MAX || reclaim != prev)) {
                        for (size_t w = 0; w < pmodel.ple_advised_words; ++w) {
                            advised[w].store(0, std::memory_order_relaxed);
                        }
                        pmodel.ple_advise_resets.fetch_add(1, std::memory_order_relaxed);
                    }
                }
#else
                // macOS has no /proc/vmstat, so a mark could never be forgotten and a page reclaimed in the meantime
                // would be faulted back one row at a time -- the cost the hint exists to avoid.  Keep the per-row hint
                // (advised stays null, so every gathered page is given to madvise below).
#endif
                uintptr_t prev_page = 0;
                uint64_t  n_calls = 0, n_skipped = 0;
                for (const int32_t r : idx) {
                    const uintptr_t a0 = (base + (size_t) r * row_size) & mask;
                    const uintptr_t a1 = base + (size_t) r * row_size + row_size;
                    if (a0 != prev_page) {
                        prev_page = a0;
                        bool fresh = advised == nullptr;
                        for (uintptr_t pg = a0; pg < a1 && !fresh; pg += (uintptr_t) page) {
                            const size_t   i   = (pg - first) / (size_t) page;
                            const uint64_t bit = 1ull << (i & 63);
                            fresh = (advised[i >> 6].fetch_or(bit, std::memory_order_relaxed) & bit) == 0;
                        }
                        if (fresh) {
                            madvise((void *) a0, a1 - a0, MADV_WILLNEED);
                            n_calls++;
                        } else {
                            n_skipped++;
                        }
                    }
                }
                pmodel.ple_advise_calls.fetch_add(n_calls, std::memory_order_relaxed);
                pmodel.ple_advise_skipped.fetch_add(n_skipped, std::memory_order_relaxed);
            }
        }
#elif defined(_WIN32)
        // Same advise-once page dedup + coalesced PrefetchVirtualMemory batch as Linux,
        // using two-phase plan (read-only) -> OS prefetch -> epoch-checked commit so
        // transient OS failures never poison the bitmap and resets are strictly atomic.
        // LLAMA_PLE_ADVISE_ONCE=0 restores the uncached legacy row-prefetch path everywhere
        // while keeping the same distinct-page census unit for A/B comparison.
        static const bool win_advise_once = [] { const char * e = getenv("LLAMA_PLE_ADVISE_ONCE"); return e == nullptr || atoi(e) != 0; }();
        static const bool win_ple_debug   = [] { const char * e = getenv("LLAMA_PLE_DEBUG"); return e != nullptr && atoi(e) != 0; }();
        const auto t_pf_start = win_ple_debug ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!win_advise_once) {
            llama_prefetch_result pf_res{};
            if (tab->buffer != nullptr && ggml_backend_buffer_is_host(tab->buffer) && !idx.empty()) {
                GGML_ASSERT(ggml_is_matrix(tab));
                const auto * base = (const char *) tab->data;
                llama_memory_ranges mr;
                mr.reserve(idx.size());
                for (const int32_t r : idx) {
                    GGML_ASSERT(r >= 0 && r < tab->ne[1]);
                    mr.push_back({ base + (size_t) r * tab->nb[1], row_size });
                }
                pf_res = llama_prefetch_checked_ex(std::move(mr));
                if (pf_res.ok) {
                    pmodel.ple_advise_calls.fetch_add(pf_res.submitted_pages, std::memory_order_relaxed);
                }
            }
            if (win_ple_debug) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf_start).count();
                LLAMA_LOG_INFO("%s: ple prefetch (win): mode=legacy rows=%zu os_calls=%" PRIu64
                        " submitted_pages=%" PRIu64 " bitmap_skipped_pages=0 ok=%d %.3f ms\n",
                        __func__, idx.size(), pf_res.os_calls, pf_res.submitted_pages, (int) pf_res.ok, ms);
            }
        } else if (tab->buffer != nullptr && ggml_backend_buffer_is_host(tab->buffer) && !idx.empty()) {
            static const size_t page = llama_os_page_size();
            llama_ple_prefetch_config cfg{};
            cfg.base_addr     = static_cast<uint64_t>((uintptr_t) tab->data);
            cfg.table_bytes   = static_cast<uint64_t>(ggml_nbytes(tab));
            cfg.n_table_rows  = static_cast<uint64_t>(tab->ne[1]);
            cfg.row_bytes     = static_cast<uint64_t>(row_size);
            cfg.row_stride    = static_cast<uint64_t>(tab->nb[1]);
            cfg.page_size     = static_cast<uint64_t>(page);
            cfg.min_rows_once = 4096;
            cfg.advise_once   = true;

            uint64_t aligned_base = 0;
            uint64_t n_pages      = 0;
            const bool span_ok = llama_ple_compute_page_span(cfg, aligned_base, n_pages);
            llama_ple_bitmap_state * pf_state = nullptr;
            std::atomic<uint64_t> * advised = nullptr;
            size_t advised_words = 0;
            if (span_ok && idx.size() >= cfg.min_rows_once) {
                std::call_once(pmodel.ple_advised_once, [&] {
                    const size_t need = llama_ple_bitmap_words_for_pages(n_pages);
                    if (need > 0) {
                        pmodel.ple_advised.reset(new (std::nothrow) std::atomic<uint64_t>[need]());
                        pmodel.ple_advised_words = pmodel.ple_advised ? need : 0;
                    }
                });
                advised       = pmodel.ple_advised.get();
                advised_words = pmodel.ple_advised_words;
                if (advised != nullptr && advised_words > 0) {
                    pf_state        = &qwen4exp_ple_scratch(pmodel).ple_pf_state;
                    cfg.force_reset = llama_os_memory_pressure();
                }
            }

            llama_ple_prefetch_plan plan;
            llama_ple_prefetch_submit_result pf_submit{};
            llama_ple_census_counters batch_census{};
            bool committed = false;
            if (span_ok) {
                committed = llama_ple_execute_prefetch_plan(
                        cfg, idx.data(), idx.size(), pf_state, advised, advised_words,
                        [&](const std::vector<llama_ple_page_range> & ranges) -> llama_ple_prefetch_submit_result {
                            llama_memory_ranges mr;
                            mr.reserve(ranges.size());
                            for (const auto & r : ranges) {
                                if (r.length > 0 &&
                                    r.offset <= std::numeric_limits<uint64_t>::max() - aligned_base &&
                                    r.length <= std::numeric_limits<uint64_t>::max() - (aligned_base + r.offset) &&
                                    r.length <= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                                    mr.push_back({ (const void *) static_cast<uintptr_t>(aligned_base + r.offset),
                                                   static_cast<size_t>(r.length) });
                                }
                            }
                            if (mr.empty()) {
                                return { false, 0, 0 };
                            }
                            const auto os_res = llama_prefetch_checked_ex(std::move(mr));
                            return { os_res.ok, os_res.os_calls, os_res.submitted_pages };
                        },
                        plan, pf_submit, &batch_census);
            }

            if (batch_census.advise_calls > 0) {
                pmodel.ple_advise_calls.fetch_add(batch_census.advise_calls, std::memory_order_relaxed);
            }
            if (batch_census.advise_skipped > 0) {
                pmodel.ple_advise_skipped.fetch_add(batch_census.advise_skipped, std::memory_order_relaxed);
            }
            if (batch_census.advise_resets > 0) {
                pmodel.ple_advise_resets.fetch_add(batch_census.advise_resets, std::memory_order_relaxed);
            }
            if (win_ple_debug) {
                const auto & s = plan.stats;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf_start).count();
                LLAMA_LOG_INFO("%s: ple prefetch (win): mode=plan rows=%" PRIu64 " valid=%" PRIu64 " invalid=%" PRIu64
                        " touched_pages=%" PRIu64 " fresh_pages=%" PRIu64 " bitmap_skipped_pages=%" PRIu64
                        " intrabatch_dedup=%" PRIu64 " ranges=%" PRIu64 " os_calls=%" PRIu64
                        " submitted_pages=%" PRIu64 " ok=%d committed=%d bitmap=%d reset=%d epoch=%" PRIu64 " %.3f ms\n",
                        __func__, s.input_rows, s.valid_rows, s.invalid_rows,
                        s.pages_touched, s.pages_fresh, s.pages_skipped_bitmap,
                        s.pages_deduped_intrabatch, s.merged_ranges, pf_submit.os_calls,
                        pf_submit.submitted_pages, (int) pf_submit.ok, (int) committed,
                        (int) s.used_bitmap, (int) s.bitmap_reset, plan.epoch, ms);
            }
        }
#endif

        // the input sits in a host buffer: write the rows straight into it instead of copying the whole thing per prompt
        // ubatch from the scratch (same bytes).  LLAMA_PLE_DIRECT=0: through the scratch and ggml_backend_tensor_set.
        // the buffer follows ggml_backend_tensor_set()'s own rule (a view owns no buffer of its own)
        static const bool direct_ok = [] { const char * e = getenv("LLAMA_PLE_DIRECT"); return e == nullptr || atoi(e) != 0; }();
        const ggml_backend_buffer_t buf = emb->view_src ? emb->view_src->buffer : emb->buffer;
        const bool direct = direct_ok && buf != nullptr && ggml_backend_buffer_is_host(buf) &&
                            ggml_nbytes(emb) == idx.size() * (size_t) dim * sizeof(float);
        std::unique_lock<std::mutex> scratch_lock;
        qwen4exp_host_scratch * scratch = nullptr;
        float * out = nullptr;
        if (direct) {
            out = (float *) emb->data;
        } else {
            scratch = &qwen4exp_ple_scratch(pmodel);
            scratch_lock = std::unique_lock<std::mutex>(scratch->mtx);
            scratch->resize(idx.size() * (size_t) dim);
            out = scratch->data();
        }
        // every row is dequantized on its own, so splitting the rows over threads gives the same bytes; a prompt ubatch
        // has ~100k rows at -ub 6144, a few ms of one thread's time between the GPU's ubatches.  One thread per 4096 rows,
        // so fewer than 8192 rows (decode) stay on this thread.  The width is the smaller of this ceiling, the hardware
        // and `--threads` (n_threads): the CPU graph threads are idle while the GPUs run the prefill, and ggml's
        // threadpool only ever executes a ggml_graph_compute, so a host fan-out spawns its own -- the lazy reader's
        // gather() and llama_state_copy_jobs do the same.  LLAMA_PLE_THREADS overrides the ceiling (_=1 for the A/B).
        static const int n_thr_cfg = [] {
            const char * e = getenv("LLAMA_PLE_THREADS");
            return e != nullptr ? std::max(1, atoi(e)) : 8;
        }();
        static const int n_thr_hw = (int) std::min<size_t>((size_t) n_thr_cfg,
                                                            std::max<unsigned>(1u, std::thread::hardware_concurrency()));
        const auto gather_rows = [&](size_t k0, size_t k1) {
            for (size_t k = k0; k < k1; ++k) {
                const char * src = (const char *) tab->data + (size_t) idx[k] * row_size;
                float *      dst = out + k * (size_t) dim;
                if (tab->type == GGML_TYPE_F32) {
                    memcpy(dst, src, dim * sizeof(float));
                } else {
                    traits->to_float(src, dst, dim);
                }
            }
        };
        const size_t n_rows = idx.size();
        const int    n_thr  = (int) std::min<size_t>((size_t) std::min(n_thr_hw, n_threads),
                                                    std::max<size_t>(1, n_rows / 4096));
        if (n_thr <= 1) {
            gather_rows(0, n_rows);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(n_thr - 1);
            const size_t chunk = (n_rows + n_thr - 1) / n_thr;
            try {
                for (int t = 1; t < n_thr; ++t) {
                    const size_t k0 = std::min(n_rows, t * chunk), k1 = std::min(n_rows, k0 + chunk);
                    workers.emplace_back(gather_rows, k0, k1);
                }
            } catch (const std::system_error &) {
                // a worker could not be started: this thread also takes the rows of the ones that are missing
            }
            gather_rows(0, std::min(n_rows, chunk));
            gather_rows(std::min(n_rows, (workers.size() + 1) * chunk), n_rows);
            for (auto & w : workers) {
                w.join();
            }
        }
        // a silent optimisation makes a later arm vacuous (the r225/r238 rule), so name the split when asked
        static const bool gather_debug = [] { const char * e = getenv("LLAMA_PLE_DEBUG"); return e != nullptr && atoi(e) != 0; }();
        if (gather_debug) {
            LLAMA_LOG_INFO("%s: ple gather: %zu rows, %d threads, direct=%d\n", __func__, n_rows, n_thr, (int) direct);
        }
        if (!direct) {
            ggml_backend_tensor_set(emb, scratch->data(), 0, scratch->size()*sizeof(float));
        }
    } else {
        ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
    }
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    // without memory, the history is zero
    if (inp == nullptr) {
        ggml_tensor * state = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, x->type, state_cols, channels, x->ne[2]), 0.0f);
        return ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);
    }

    // a rollback depth means the replay engine (the delivery's only one, TODO #401)
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    // a BF16 input reads a BF16 copy of the F32 conv state
    if (state->type != x->type) {
        state = ggml_cast(ctx0, state, x->type);
    }

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    // no rollback depth (no speculator): one state row, one tail write
    const size_t row_size = ggml_row_size(conv_states_all->type, row_total);
    ggml_tensor * tail = ggml_view_3d(ctx0, conv_input,
            state_cols, channels, n_seqs,
            conv_input->nb[1], conv_input->nb[2],
            ggml_row_size(conv_input->type, conv_input->ne[0] - state_cols));

    ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
            state_cols * channels, n_seqs,
            conv_states_all->nb[1],
            kv_head * row_size);

    // copy the strided tail straight into the row (one copy, a 2D memcpy on CUDA) instead of cont + cpy;
    // LLAMA_CONV_TAIL_CONT=1 restores the intermediate contiguous copy for A/B
    static const bool tail_cont = [] { const char * e = getenv("LLAMA_CONV_TAIL_CONT"); return e != nullptr && atoi(e) != 0; }();
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail_cont ? ggml_cont(ctx0, tail) : tail, dst));

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_ple>(
            static_cast<const llama_model_qwen4exp &>(model), mctx_hyb ? mctx_hyb->get_attn() : nullptr,
            cparams.n_threads_batch > 0 ? (int) cparams.n_threads_batch : 8);

    const auto & pmodel = static_cast<const llama_model_qwen4exp &>(model);
    if (pmodel.lazy_reader) {
        // managed path: no gather node in the graph; set_input fills this tensor
        // with the dequantized rows (the layout matches the get_rows output below)
        ple_inp->emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32,
                                          hparams.ple_head_dim * n_heads, n_tokens);
        ggml_set_input(ple_inp->emb);
        ggml_tensor * emb = ple_inp->emb;
        res->add_input(std::move(ple_inp));
        cb(emb, "ple_embd", -1);
        return emb;
    }

    // A host-resident table (memory-mapped or loaded into RAM) is gathered on the host in
    // set_input too: a get_rows node on the CPU backend would cut the graph into three splits
    // (GPU, CPU, GPU) and, for a big random-access mmap, fault one 4 KB page at a time from
    // disk (the input-layer tables stay CPU-pinned). Only a device-resident table is gathered
    // by a graph get_rows node. LLAMA_QSA_PLE_HOSTGATHER=0 restores the graph get_rows path.
    // read once: this runs on every qwen4exp graph build; getenv() is expensive on Windows
    static const bool host_gather_disabled = [] {
        const char * env_hg = getenv("LLAMA_QSA_PLE_HOSTGATHER");
        return env_hg != nullptr && env_hg[0] == '0';
    }();
    const bool host_gather = model.per_layer_tok_embd && model.per_layer_tok_embd->buffer &&
        ggml_backend_buffer_is_host(model.per_layer_tok_embd->buffer) &&
        !host_gather_disabled;
    if (host_gather) {
        ple_inp->emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32,
                                          hparams.ple_head_dim * n_heads, n_tokens);
        ggml_set_input(ple_inp->emb);
        ggml_tensor * emb = ple_inp->emb;
        res->add_input(std::move(ple_inp));
        cb(emb, "ple_embd", -1);
        return emb;
    }

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    // PLE runs in F32 (SUM_ROWS, the conv state and the conv take F32), only its residual add reads the stream type
    qwen4exp_compute_type ct(ctx0, GGML_TYPE_F32);

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(qwen4exp_to_type(ctx0, hidden, GGML_TYPE_F32), model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    // without memory, the ubatch is one sequence
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp ? inp->mctx->get_p_l(il) : nullptr,
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * conv_out = nullptr;
    for (int64_t k = 0; k < kern; ++k) {
        // tap k reads (kern-1-k)*dilation positions back
        const int64_t start = hist - (kern - 1 - k) * dil;

        ggml_tensor * shifted = ggml_cont(ctx0,
                ggml_transpose(ctx0,
                        ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                                padded->nb[1], padded->nb[2],
                                ggml_row_size(padded->type, start))));

        // column k of the [kern, hc_dim] kernel is one weight per channel
        ggml_tensor * wk = ggml_cont(ctx0,
                ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,
                        model.layers[il].ple_conv1d->nb[1],
                        k * model.layers[il].ple_conv1d->nb[0]));
        // this kernel keeps the file type, so cast it before it multiplies an f32 activation
        wk = ggml_reshape_1d(ctx0, wk, hc_dim);
        if (wk->type != GGML_TYPE_F32) {
            wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
        }

        ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, ggml_cont(ctx0, conv_out), n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}

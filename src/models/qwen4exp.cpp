#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cinttypes>
#endif

#endif

#define LLAMA_QSA3_ENABLE 1
#endif

// Upper bound of the decode/verify band served by the fused hyper-connection ops
// (ggml_cuda_op_hc_mix, which asserts the same bound - HC_FUSED_MAX_TOKENS in
// ggml-cuda/hc-mix.cu; the BF16 mixer and the combine use HC_BF16_MAX_TOKENS below). A verify batch is --spec-draft-n-max + 1 tokens and the
// greedy-purity guarantee is defined over that band (GREEDY-PURITY.md), so routing the
// prefill chunks keep the unfused chain (mmq-era numerics, untouched).
static constexpr int64_t HC_FUSED_MAX_TOKENS = 8;
// The BF16 fused mixer and the combine serve up to HC_BF16_MAX_TOKENS (the same constant in hc-mix.cu): several
// concurrent speculative streams verify 9-16 tokens per step, and the fused kernels replay the unfused BF16 chain for
// every token at any width in that band.
static constexpr int64_t HC_BF16_MAX_TOKENS = 16;

// The same band for the QSA decode arm policy: the "dense decode below the arch crossover"
// arm must not be gated on n_tokens == 1, or a W=1 decode and a W=(--spec-draft-n-max + 1)
// selection) and the greedy stream diverges - measured 2026-09-11 with an arm trace: at
// n_kv = 2304 > width = indexer_top_k + r - 1 = 2051 the plain run took the dense arm and
// the verify the sparse one from the first decode graph on.  Prefill (n_tokens >> the band)
// keeps the sparse selection (the arch policy: "prefill is untouched, QSA always").
// The effective band is extended to the widest speculative verify batch (cparams.n_rs_batch,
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

// The qwen4exp MTP draft can attend sparsely (QSA) like the trunk.  The memory type
// (create_memory) and the graph routing (graph_mtp) must agree, so both read this one switch.
//
// **ON by default**: the MTP draft uses the trunk's hybrid-idx memory and attends its prefill
// sparsely (QSA) above the depth gate (LLAMA_MTP_SPARSE_MIN_KV, default 32768).  Measured on
// gfx1151 (qwen4exp IQ4_NL, f16 KV, MTP n3, -b/-ub 2048 unless noted): pp150K 937.1 -> 1007.9 t/s
// (+7.6 %), pp16K -0.3 %, 8K decode parity (56.5 -> 56.4 t/s), 40K text byte-identical with
// -b/-ub 4096.  The old default-OFF reason -- the HC16 F32-elision making the sparse draft's
// depth text diverge -- was fixed by the per-context HC16 state + whole-graph consumer scan
// (patches/0023), so the feature is pure with HC16 on.  LLAMA_MTP_SPARSE=0 disables it (plain KV
// cache + dense draft attention); the decode/verify arm stays opt-in (LLAMA_MTP_SPARSE_DECODE=1).
        return env == nullptr || std::atoi(env) != 0;
    }();
static bool qwen4exp_qsa_off() {
    static const bool off = [] {
        const char * env = getenv("LLAMA_QSA_OFF");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return off;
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
        return env == nullptr || std::atoi(env) != 0;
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
        return qwen4exp_seqpar_not_engaged(cparams, 0, [] { return std::string("LLAMA_SEQPAR=0"); });
    }
    if (model.split_mode() != LLAMA_SPLIT_MODE_TENSOR) {
        return qwen4exp_seqpar_not_engaged(cparams, 1, [] { return std::string("split mode is not -sm tensor"); });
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

static bool qwen4exp_want_derived_vis(const llama_model & model, const llama_hparams & hparams, int il, const llama_cparams & cparams, int64_t n_tokens);

        }();
        return env != nullptr && std::atoi(env) != 0;
    }();
        return false;
    }
    return false;
}
//
//
static bool qwen4exp_kv_streams(const llama_memory_hybrid_idx_context * mctx, int64_t n_kv) {
    }();
        return false;
    }
static bool qsa_op_supported(const llama_model & model, const llama_hparams & hparams, int il, ggml_type type_kv) {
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
    const int64_t D = hparams.n_embd_head_k(il);
    ggml_tensor * q   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D,       1, 1, 1);
    ggml_tensor * k   = ggml_new_tensor_4d(ctx, type_kv,       D,       1, 1, 1);
    ggml_tensor * v   = ggml_new_tensor_4d(ctx, type_kv,       D,       1, 1, 1);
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
// instead of aborting.  Under -sm tensor model.dev_layer() is the Meta device, whose supports_op()
// requires EVERY child to accept, so this is also the tensor-split safety condition.
static bool qsa_derived_vis_supported(const llama_model & model, const llama_hparams & hparams, int il, ggml_type type_kv) {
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
    const int64_t D = hparams.n_embd_head_k(il);
    ggml_tensor * q        = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D,       1, 1, 1);
    ggml_tensor * k        = ggml_new_tensor_4d(ctx, type_kv,       D,       1, 1, 1);
    ggml_tensor * v        = ggml_new_tensor_4d(ctx, type_kv,       D,       1, 1, 1);
    ggml_tensor * idx      = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 1,       1, 1, 1);
    ggml_tensor * cell_vis = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1,       1);
    ggml_tensor * q_vis    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1,       1);

    const bool ok = ggml_backend_dev_supports_op(dev,
            ggml_flash_attn_qsa(ctx, q, k, v, idx, nullptr, 1.0f, 0.0f, cell_vis, q_vis));
    ggml_free(ctx);
    return ok;
}

// True when the acting device accepts the *packed* (qsa3) QSA op for this layer's cache type.
// The packed form is only taken when the packed WMMA kernel is available (the arch policy lives
// inside ggml_cuda_flash_attn_qsa3_supported, reached here through ggml_backend_dev_supports_op
// when src[7]/src[8] are set).  This matters for memory: the natural F16 K/V packs the graph
// materialises are two full F16 copies of the cache, and building them on a device whose kernel
// will not read them is pure waste (issue #60's r17+qsa3-off headroom).  Under -sm tensor
// model.dev_layer() is the Meta device, whose supports_op() requires EVERY child to accept, so
// the probe is also the tensor-parallel safety condition.
static bool qsa3_op_supported(const llama_model & model, const llama_hparams & hparams, int il, ggml_type type_kv) {
    ggml_backend_dev_t dev = model.dev_layer(il);
    if (dev == nullptr) {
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
    ggml_tensor * q   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D,       128, gqa, 1);
    ggml_tensor * k   = ggml_new_tensor_4d(ctx, type_kv,       D,       n_kv, 1,  1);
    ggml_tensor * v   = ggml_new_tensor_4d(ctx, type_kv,       D,       n_kv, 1,  1);
    ggml_tensor * idx = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 1,       128, 1,  1);
    ggml_tensor * msk = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv,    128, 1,  1);
    ggml_tensor * pk  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D,       1,   n_kv, 1);
    ggml_tensor * pv  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D,       1,   n_kv, 1);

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

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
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
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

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

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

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


    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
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
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

            });
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;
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
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, hc_dim }, flags);
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);



    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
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

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
    } else {
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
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

}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

        return cur;
    }
    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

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

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
        }

            // everything below is per token, so drop the rows that produce no output

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }


                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,

        cb(cur, "ffn_out", il);


        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }


    }

    // the final mixer is the output norm: there is no separate one
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

//
//
llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    ASSERT_EMBD_OR_TOKEN(ubatch);


    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];


    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());
    ggml_tensor * tok_embd;
    if (ubatch.token) {
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);


    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(res_hc, "mtp_eh_proj", il);



    ggml_tensor * Qcur_full = build_lora_mm(layer.wq, cur);

    ggml_tensor * Kcur = build_lora_mm(layer.wk, cur);
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    ggml_tensor * Vcur = build_lora_mm(layer.wv, cur);
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            top_k = build_qsa_top_k(mctx_hyb, cur, inp_pos,
            build_qsa_store_k(mctx_hyb, cur, il);
        }
                nullptr, nullptr,
    cur = build_lora_mm(layer.wo, cur);
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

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

    return ggml_mul(ctx0, normalized, gated);
}

public:

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

//
    }();
        return env == nullptr || std::atoi(env) != 0;
    }();
        return env == nullptr || std::atoi(env) != 0;
    }();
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
    const bool kv_native = qsa_op_supported(model, hparams, il, cparams.type_k);
    return enabled && cparams.flash_attn && kv_native;
}

// the mask may be dropped (never created, hence never allocated) only when nothing in the graph
// its kernel.  This is the -800 MiB win; the predicate is exactly the one blk_bias would have
// checked against the mask's own shape (the mask is always [n_kv, n_tps, 1, n_stream] here).
static bool qwen4exp_want_derived_vis(const llama_model & model, const llama_hparams & hparams, int il, const llama_cparams & cparams, int64_t n_tokens) {
    }();
    static const bool enabled = []() {
            return false;
        }
    }();
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }
        bool res = true;


        return res;
    }


    const llama_memory_hybrid_idx_context * mctx;
};

        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();



    //
    //
        return env == nullptr || std::atoi(env) != 0;
    }();
    }();
    }();
    }();

    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);



    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
    cb(q, "indexer_q", il);





    ggml_tensor * top_k = nullptr;

        //
        //
    }

}

static bool qwen4exp_qsa3_kv_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ4_NL:
            return true;
        default:
            return false;
    }
}

// qsa3 works on F16 packs.  Materialize the cache view as F16 from its *natural* (contiguous)
// layout before any permute: a quantized tensor cannot be permuted, and the backend dup only
// dequantizes to F32, so those route through an F32 intermediate.  The permute/cont that follows
// is then a plain F16 copy.
static ggml_tensor * qsa3_f16_cast(ggml_context * ctx0, ggml_tensor * raw) {
    if (raw->type == GGML_TYPE_F16)  { return raw; }
    if (raw->type == GGML_TYPE_BF16) { return ggml_cast(ctx0, raw, GGML_TYPE_F16); }
    return ggml_cast(ctx0, ggml_cast(ctx0, raw, GGML_TYPE_F32), GGML_TYPE_F16);
}

static ggml_tensor * qsa3_f16_natural(ggml_context * ctx0, ggml_tensor * raw) {
    ggml_tensor * t = qsa3_f16_cast(ctx0, raw);
    if (!ggml_is_contiguous(t)) { t = ggml_cont(ctx0, t); }
    return t;
}

// Dense GQA self-attention restricted to the cells that top_k names.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             top_k,
        float                     kq_scale,
        int                       il) {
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
    ggml_tensor * qsa_cell_vis = nullptr;
    ggml_tensor * qsa_q_vis    = nullptr;
    {
            qsa_cell_vis = it_qsa->second->cell_vis;
            qsa_q_vis    = it_qsa->second->q_vis;
        }
    }
    // derives from the keys and the dense fallback below is off) - this is the -800 MiB win
    const bool qsa_derive_vis = qsa_sparse && qsa_cell_vis != nullptr;
    ggml_tensor * kq_mask = qsa_derive_vis ? nullptr : inp->self_attn_mask.raw;

    ggml_tensor * kq_mask_top_k = nullptr;

    if (kq_mask != nullptr) {
    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

    // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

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
    //
    // Decode band only: a prefill's union of selections is not sparse (every block is somebody's top-k), so
    // a prefill chunks through the pool would thrash it and would need the capacity of the whole context.
    ggml_tensor * top_k_kv = nullptr;
        const int64_t pool_band = std::max<int64_t>(QSA_DECODE_BAND, (int64_t) cparams.n_rs_batch);
            ggml_build_forward_expand(gf, top_k_kv);
        }
    }
    // ours: a batch that wrote the mirror without the resolve unmaps the pages it wrote (ggml_kv_pool_drop)
            ggml_build_forward_expand(gf, drop);
        }
    }

    ggml_tensor * q = q_cur;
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

        // derives each cell's visibility from cell_vis/q_vis instead - see findings 2c
        cur = ggml_flash_attn_qsa(ctx0, q_p, k, v, top_k, kq_mask, kq_scale, 0.0f,
                qsa_cell_vis, qsa_q_vis);
        if (top_k_kv != nullptr) {
            ggml_flash_attn_qsa_set_kv_idx(cur, top_k_kv);
        }
        // qsa3 (packed-block WMMA) needs the packed F16 layouts; it is prefill-only, so the whole
        // W=1..8 decode/verify band keeps the VEC kernel and width purity holds by construction.
        // Compile-time gate (see LLAMA_QSA3_ENABLE at the top of this file, default 1) plus the
        // backend probe: never materialise the F16 packs when the acting device's qsa3 predicate
        // will not read them (the runtime arch/env policy lives there; issue #59/#60).
        constexpr bool qsa3_pack = LLAMA_QSA3_ENABLE != 0;
        if (qsa3_pack && n_stream == 1 && q_p->ne[1] >= 128 && k_raw->ne[0] == 256 && k_raw->ne[2] % 4 == 0 &&
            qwen4exp_qsa3_kv_type(k_raw->type) && qsa3_op_supported(model, hparams, il, k_raw->type)) {
            // The launcher packs these into the block layouts itself (one fused pass, session 7);
            // the graph only materialises the natural contiguous F16 view [D, n_head_kv, n_kv].
            ggml_tensor * k16 = qsa3_f16_natural(ctx0, k_raw);
            ggml_tensor * v16 = qsa3_f16_natural(ctx0, v_raw);
            ggml_flash_attn_qsa_set_packed(cur, k16, v16);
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
        const int64_t r     = hparams.dsv4_compress_ratios[il];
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
        // than the kernel saves (12.1 ms), so the shortcut's net value had fallen to ~1 % at short
        // prefill and ~0 at depth.  It also left a numerics discontinuity at n_kv == width and kept
        // qsa3 out of every <= 2051-token validation (a `-c 2048` PPL exercise was silently dense).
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
        // useful as a cross-check, and still reachable with LLAMA_QSA_DENSE_SHORTCUT=1.  Decode is
        // unaffected by this default either way: it stays dense via qsa_dense_decode_until below.
        //
        // ARCH POLICY (2026-09-21, gfx1201 port): the WIP's always-QSA default (shortcut OFF) was
        // measured on gfx1151, where qsa3 makes the sparse attention competitive below the
        // -sm tensor, IQ4_XS, -b/-ub 2048, restoring the shortcut took pp2048 1539.6 -> 2097.4,
        // pp8192 2169.8 -> 2429.5, pp32768 2359.4 -> 2420.5 (+36 % / +12 % / +2.6 %).  The
        // shortcut also gates the first ~2051 tokens of EVERY prefill, so it is not a pp2048-only
        // effect.  Default the shortcut ON on every arch not measured to prefer always-QSA;
        // gfx1151 keeps the WIP's measured always-QSA.  Revisit per arch once qsa3 (the
        // packed-WMMA prefill) is ported - it is what made always-QSA viable on gfx1151.
        static const bool shortcut = [] {
            const char * env = getenv("LLAMA_QSA_DENSE_SHORTCUT");
            if (env != nullptr) return atoi(env) != 0;
            return qsa_arch_gfx() != 0x1151;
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
        // dense decode arm whenever the W=1 decode does (see QSA_DECODE_BAND above).  The widest
        // batch that can be a verify is cparams.n_rs_batch (the rollback bound = the longest
        // enabled draft + 1), so the effective band is at least that wide; it is 1 without
        // speculation, which leaves the plain QSA_DECODE_BAND in charge.
        const int64_t qsa_decode_band = std::max<int64_t>(QSA_DECODE_BAND, (int64_t) cparams.n_rs_batch);
        if (shortcut && n_kv <= width) {
            build_qsa_store_k(mctx_hyb, cur, il);
        } else if (qsa_dense_decode_until > 0 && n_tokens <= qsa_decode_band && n_kv < qsa_dense_decode_until &&
            // arch policy gate: dense decode below the crossover depth (store keys only).
            // the W=1 decode (see QSA_DECODE_BAND above).
            // B2: ... but NOT while the KV is streaming -- a spilled read is `bytes/55.7 GB/s` over the link,
            build_qsa_store_k(mctx_hyb, cur, il);
        } else if (qsa_dense_prefill_until > 0 && n_tokens > qsa_decode_band &&
                   n_kv < qsa_dense_prefill_until) {
            // arch policy, prefill half: dense attend below the prefill crossover (store keys
            // only).  n_tokens > qsa_decode_band keeps this arm disjoint from the decode one, so
            // the same arm; a prefill chunk is > the band by definition (a chunk <= the band
            // cannot be distinguished from a verify batch - that is the point).
            build_qsa_store_k(mctx_hyb, cur, il);
        } else {
            // the same gate, so a prefill graph (no mask) and a decode graph (mask) never mix
            top_k = build_qsa_top_k(mctx_hyb, cur, inp_pos,
                    want_derived_vis ? nullptr : inp->self_attn_mask.raw, sections, il);
        }
    }

    // Qwen3Next uses a single Q projection that outputs query + gate
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    cb(Kcur, "Kcur", il);

    cb(Vcur, "Vcur", il);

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
                ggml_build_forward_expand(gf, drop);
            }
        }
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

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

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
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

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il, ggml_tensor * cur_full,
        bool reduce_scatter) {
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr);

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
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_ple : public llm_graph_input_i {
public:
    llm_graph_input_ple(const llama_model_qwen4exp & pmodel,
                        const llama_kv_cache_context * mctx,
                        int n_threads) : pmodel(pmodel), mctx(mctx), n_threads(n_threads) {}
    virtual ~llm_graph_input_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        if (emb != nullptr) {
            return emb->ne[1] == params.ubatch.n_tokens;
        }
        return rows->ne[0] == (int64_t) pmodel.hparams.ple_n_heads * params.ubatch.n_tokens;
    }


    const llama_model_qwen4exp & pmodel;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    const int n_threads;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
    std::vector<float> emb_scratch;
};

void llm_graph_input_ple::set_input(const llama_ubatch * ubatch) {

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            for (int64_t j = 1; j < n; ++j) {
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
            }
        }
    }


        }
#endif

        }();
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
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);


    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    }();

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);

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

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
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

// Fold (r96, PR #189): std::find in llama_state_sync_all.
#include <algorithm>
#include <mutex>

#include "llama-context.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-kv-cache-iswa.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-mtp-vocab-plan.h"
#include "llama-ext.h"
#include "llama-mtp-helpers.h"
#include "llama-sampler.h"
#include "llama.h"
#include "ggml-ext.h"
#include "ggml-qsa.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <condition_variable>
#include <thread>
#include <unordered_map>

#if defined(__SSE2__) || defined(_M_X64)
#define LLAMA_STATE_COPY_STREAM 1
#include <emmintrin.h>
#endif

//
// llama_context
//

// a batch of several sequences the derived kq mask cannot serve (see llama_kv_cache::kq_mask_derivable_seqs); a batch of
// at most KQ_DERIVED_MULTISEQ_MIN_TOKENS tokens has only ubatches that keep the packed mask, which the reserve covers
static bool batch_needs_packed_multiseq(const llama_batch_ext & batch, const std::vector<llama_kv_cache *> & kvs) {
    if (kvs.empty() || batch.tokens.size() <= llama_kv_cache::KQ_DERIVED_MULTISEQ_MIN_TOKENS) {
        return false;
    }

    // fixed-size, no allocation: this runs on every decode() batch until a latch fires
    llama_seq_id seqs[LLAMA_MAX_SEQ];
    bool seen[LLAMA_MAX_SEQ] = {};
    uint32_t n_seqs = 0;
    llama_pos pos_max = 0;

    for (const auto & tok : batch.tokens) {
        if (tok.seq_ids.size() > 1) {
            return true;
        }
        for (const llama_seq_id s : tok.seq_ids) {
            if (s < 0 || s >= LLAMA_MAX_SEQ) {
                return true;
            }
            if (!seen[s]) {
                seen[s] = true;
                seqs[n_seqs++] = s;
            }
        }
        pos_max = std::max(pos_max, tok.pos[0]);
    }

    if (n_seqs <= 1) {
        return false;
    }
    for (const auto * kv : kvs) {
        if (!kv->kq_mask_derivable_seqs(seqs, n_seqs, pos_max)) {
            return true;
        }
    }
    return false;
}

// issue #238: does this batch carry a non-degenerate 2-D (M-RoPE) position?  Only an embedding entry (an
// image/audio chunk, i.e. no token id) can: the batch allocator expands a text entry to [p, p, p, 0], so a
// text token is degenerate by construction.  This mirrors what llama_ubatch::is_pos_2d() + the check in
// llama_kv_cache::kq_mask_derivable() will decide for the resulting ubatch - an embedding whose sections
// differ, or whose later sections were left at 0, needs the packed mask.
static bool batch_has_pos_2d(const llama_batch_ext & batch) {
    for (const auto & tok : batch.tokens) {
        if (tok.id != LLAMA_TOKEN_NULL) {
            continue;
        }
        if (tok.pos[0] != tok.pos[1] || tok.pos[0] != tok.pos[2]) {
            return true;
        }
    }
    return false;
}

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (moe_cache != nullptr) {
            for (const ggml_tensor * cached : moe_cache->get_experts_all(w)) {
                forward.emplace(cached, t);
            }
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;

    // number of sequences to reserve the probe graph with (0 = the context's n_seq_max)
    uint32_t n_seqs = 0;

    // the fused node has to land on a GPU device (used by features that only make sense on a GPU)
    bool require_gpu = false;

    // ... and specifically on a backend that implements the derived kq mask (CUDA/HIP)
    bool require_kq_derived = false;

    // the probe graph has to actually contain the fused op - otherwise nothing was verified
    bool require_observed = false;

    // ... and when the node is legitimately absent from the probe graph, ask the acting DEVICE
    // whether it implements the op (ggml_backend_dev_supports_op) instead of reporting "enabled"
    // from a graph that never built it.  That is r308's vacuity class (TODO #345): an op can be
    // PREFILL-only (qwen4exp's DSV4 HC ops: its 1-token arm runs the fused HC_MIX/HC_COMBINE band),
    // or belong to another arch entirely (TOP_K_MASK is built only by the DSA arches, while
    // qwen4exp's indexer_top_k still arms this probe).  Only for ops whose backend predicate reads
    // the SOURCE TYPES rather than the runtime geometry -- a shape-dependent predicate (the
    // lightning indexer's) cannot be answered by any single probe shape, so that one stays inert.
    bool query_supports_op = false;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

// V5 (r308): the kv_rows probe must OBSERVE the node, because its probe graph can be built on a shape that
// never creates one.  The reserve/probe context carries `n_kv = kv->get_size()` (the whole PADDED cache
// extent, llama-kv-cache.cpp), not the used depth, and a model's decode arm can depend on that extent:
// qwen4exp (QSA) decodes dense only while `n_kv < qsa_dense_decode_until`, which is 32768 on gfx1151, so at
// `-c 32768` (or any larger ctx) the probe graph takes the SPARSE arm and builds no rows node at all.
// Without this flag that is a vacuous PASS and "enabled" is logged - and at the time (r308) NO kernel outside
// NVIDIA turing-MMA read the rows form (fattn.cu's kv_rows branch returned NONE on every AMD arch, so the node
// landed on the CPU backend), leaving every joint attention layer on the CPU at decode time.  Since r358 an AMD
// MMA kernel (CDNA MFMA / RDNA WMMA, with the GQA-optimised layout) does read it, so "enabled" means the rows
// form runs on the GPU - a CPU placement is still the defect this flag exists to catch, and
// `scripts/gate-fused-probe-splits.sh` grades it by the device the node landed on and by `splits`, not by the
// verdict alone (`INVARIANTS.md` r308 item 2, r358).
//
// Since r359 the form is OPT-IN and this probe runs only when `LLAMA_KV_ROWS_DISABLE=0` asks for it: the rows
// form was measured slower than the dense one on gfx1201 at every reachable shape, including an 18x-compacted
// row list (the seven-arm table is in `INVARIANTS.md` r359 and in the constructor's `auto_fkvr` block below),
// because a rows graph cannot take the derived kq mask and must run the stream-k MMA kernel at decode width.
//
// Measured (Strix Halo, gfx1151, Qwen3.8 Flash-Next IQ4_NL, `--kv-unified`, ONE active slot, 15.5K depth):
// plain decode `-c 32768` 11.0 t/s and 25 backend splits in the decode graph, against 32.5 t/s with
// `LLAMA_KV_ROWS_DISABLE=1` and 32.5 t/s for `--no-kv-unified` (prefill unaffected); MTP `draft-mtp n3`
// `-c 32768` 18.7 -> 62.4-65.0 t/s (3.3-3.5x), because the verify band takes the same dense arm, so every
// verify step built the rows form too.  RDNA3_0 (gfx1100) and RDNA4 (gfx1201) cannot reach it (their
// `qsa_dense_decode_until` is unbounded, so the probe always reaches the node and declines by placement), and
// a non-QSA model never can; both were re-verified with the flag.
//
// DO NOT SHORTEN THIS INITIALIZER.  The list is POSITIONAL - the `/*.field =*/` designators below are
// comments, not C++20 designated initializers - so a value inserted at the wrong position initializes the
// wrong field.  Writing only `{op, name, 1, /*.require_observed =*/ true}` sets `n_seqs = 1` and leaves the
// flag false, which measures exactly nothing (r308's first cut did that).
static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
    /*.n_seqs           =*/ 0,
    /*.require_gpu      =*/ false,
    /*.require_kq_derived =*/ false,
    /*.require_observed =*/ true,
};

// TODO #345 (a): this probe is INERT and stays inert (option (c) of the r308 follow-up).  Its backend
// predicate is SHAPE-dependent -- ggml_cuda_lightning_indexer_generic_supported() rejects anything whose
// q->ne[0] != 128 or whose head width is not 64/32/4 -- so no single probe shape answers the question
// for a model whose indexer geometry differs (dsv4's is 64 heads, qwen4exp's is 4), and every backend has
// a generic fallback for the op, so a device that cannot run the fused form is SLOW rather than wrong.
// The models that read cparams.fused_lid gate on their own capability at their OWN geometry
// (qwen4exp.cpp's lightning_indexer_op_supported() queries the real per-layer shape), which is the only
// faithful instrument here.  `cparams.auto_flid` is therefore false, and the resolve block below never
// runs -- keep the descriptor for that hook, not as a live probe.
static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
    /*.n_seqs           =*/ 0,
    /*.require_gpu      =*/ false,
    /*.require_kq_derived =*/ false,
    /*.require_observed =*/ false,
    /*.query_supports_op =*/ false,
};

// The three DSV4 hyper-connection ops are built on EVERY shape by deepseek4/glm5-next/xing4-0, so the
// placement verdict is available there -- but on qwen4exp they are PREFILL-only (build_hc_mix and
// build_hc_combine collapse to HC_MIX/HC_COMBINE up to HC_FUSED_MAX_TOKENS/HC_BF16_MAX_TOKENS, i.e. at
// the probe's 1 token), so the probe graph can never contain them for the model family this box actually
// runs.  `query_supports_op` is the fallback for exactly that case: when the probe graph DID contain the
// node the placement verdict below is the stronger answer and is used unchanged.
static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
    /*.n_seqs           =*/ 0,
    /*.require_gpu      =*/ false,
    /*.require_kq_derived =*/ false,
    /*.require_observed =*/ false,
    /*.query_supports_op =*/ true,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
    /*.n_seqs           =*/ 0,
    /*.require_gpu      =*/ false,
    /*.require_kq_derived =*/ false,
    /*.require_observed =*/ false,
    /*.query_supports_op =*/ true,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
    /*.n_seqs           =*/ 0,
    /*.require_gpu      =*/ false,
    /*.require_kq_derived =*/ false,
    /*.require_observed =*/ false,
    /*.query_supports_op =*/ true,
};

// TOP_K_MASK is built by the DSA arches (deepseek4/deepseek41/kimi-k31/glm5-next/dots3note/glm-dsa/
// hy-v4/mistral-large4/deepseek32), never by qwen4exp -- whose GGUF still carries indexer_top_k (2048)
// and therefore still ARMS this probe (cparams.auto_ftkm = hparams.indexer_top_k > 0).  On qwen4exp the
// probe graph has no such node and there is no second gate, so before r311 this line reported "enabled"
// having verified nothing.  Its backend predicate is a pure mask-type check (F16/F32), so the device
// query is faithful.
static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
    /*.n_seqs           =*/ 0,
    /*.require_gpu      =*/ false,
    /*.require_kq_derived =*/ false,
    /*.require_observed =*/ false,
    /*.query_supports_op =*/ true,
};

// V3: the derived kq mask only changes the flash attention prefill path (the packed mask stays for
// decode and small batches), so the probe is a prefill-shaped single sequence
static const llm_fused_op_probe llm_fused_op_kq_derived_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_DERIVED,
    /*.name             =*/ "derived kq mask flash attention",
    /*.n_tokens_per_seq =*/ 64,
    /*.n_seqs           =*/ 1,
    /*.require_gpu      =*/ true,
    /*.require_kq_derived =*/ true,
    /*.require_observed =*/ true,
};

// the derived kq mask is implemented by the CUDA/HIP backend only - any other backend that accepts
// the flash attention op would silently ignore the derived sources.  An iGPU (APU) is still the
// CUDA/HIP backend, so it implements the derived path too (the MMA kernel is the same one).
static bool ggml_backend_dev_is_cuda(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return false;
    }

    const auto type = ggml_backend_dev_type(dev);
    if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return false;
    }

    const char * name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));

    return name != nullptr && (strcmp(name, "CUDA") == 0 || strcmp(name, "ROCm") == 0);
}

// Only a tensor split distributes a single attention op across devices; tell the HIP FA chooser
// so it can pick a per-GPU-bandwidth-friendly kernel config instead of the whole-card one.
static void llama_context_set_fa_tensor_parallel_hint(const llama_model & model) {
    int n_cuda_dev = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_is_cuda(ggml_backend_dev_get(i))) {
            n_cuda_dev++;
        }
    }
    ggml_set_fa_tensor_parallel(llm_split_mode_is_tensor_like(model.split_mode()) && n_cuda_dev > 1);
}

// true when this build exposes the CUDA/HIP backend at all
static bool ggml_backend_cuda_family_available() {
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        const char * name = ggml_backend_reg_name(ggml_backend_reg_get(i));

        if (name != nullptr && (strcmp(name, "CUDA") == 0 || strcmp(name, "ROCm") == 0)) {
            return true;
        }
    }

    return false;
}

// A minimal op tensor for `probe.query_supports_op`: the direct device query needs a tensor whose
// SOURCE TYPES are the ones the graph will build, because that is all the backends' predicates for
// these ops read (see ggml-cuda.cu's DSV4_HC_PRE/COMB/POST and TOP_K_MASK cases -- a type check, no
// geometry).  Returns nullptr for an op with no faithful minimal form (a shape-dependent predicate),
// which turns into "cannot verify" at the call site rather than a silent pass.
static ggml_tensor * llm_fused_op_query_tensor(ggml_context * ctx, llm_fused_op op) {
    switch (op) {
        // the GATED form: qwen4exp -- the family whose probe graph never contains this op -- builds
        // ggml_dsv4_hc_pre_gated(), and both forms share src types and the same op
        case LLM_FUSED_OP_DSV4_HC_PRE: {
            ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 4, 1);
            ggml_tensor * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 4, 1);
            return ggml_dsv4_hc_pre_gated(ctx, x, gate, 1.0f/4.0f);
        }
        // hc_comb asserts hc == 4, so mixes is exactly (2 + hc)*hc = 24 wide
        case LLM_FUSED_OP_DSV4_HC_COMB: {
            ggml_tensor * mixes = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 24, 1);
            ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
            ggml_tensor * base  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 24);
            return ggml_dsv4_hc_comb(ctx, mixes, scale, base, 0.0f, 1);
        }
        // the comb-present form (deepseek4); qwen4exp passes nullptr, and the predicate accepts both
        case LLM_FUSED_OP_DSV4_HC_POST: {
            ggml_tensor * x        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
            ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 4, 1);
            ggml_tensor * post     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1);
            ggml_tensor * comb     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 4, 1);
            return ggml_dsv4_hc_post(ctx, x, residual, post, comb);
        }
        case LLM_FUSED_OP_TOP_K_MASK: {
            ggml_tensor * mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 8, 1, 1, 1);
            ggml_tensor * top_k = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, 1, 1, 1);
            return ggml_top_k_mask(ctx, mask, top_k, nullptr, nullptr, nullptr);
        }
        default:
            return nullptr;
    }
}

// Ask every acting DEVICE whether it implements the op -- the fallback for a probe whose node the probe
// graph legitimately does not contain.  `model.dev_layer(il)` is the device that executes layer il; under
// `-sm tensor` it is the Meta device, whose supports_op() requires EVERY tensor-parallel child to accept
// the op, so this query is also the split-safety condition (the same reason qsa_op_supported() asks it).
// Returns true when all of them accept it; on a refusal `*refused_dev`/`*refused_il` name the culprit.
// Returns false with `*refused_dev == nullptr` when the op could not even be constructed (nothing verified).
static bool llm_fused_op_query_devices(
        const llama_model & model, llm_fused_op op,
        ggml_backend_dev_t * refused_dev, uint32_t * refused_il) {
    *refused_dev = nullptr;
    *refused_il  = 0;

    const ggml_init_params params = {
        /*.mem_size   =*/ 16*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }

    ggml_tensor * qop = llm_fused_op_query_tensor(ctx, op);
    bool ok = qop != nullptr;

    std::vector<ggml_backend_dev_t> seen;
    for (uint32_t il = 0; ok && il < model.hparams.n_layer_all; ++il) {
        ggml_backend_dev_t dev = model.dev_layer((int) il);
        if (dev == nullptr) {
            continue;
        }
        // one query per distinct device: a layer split repeats the same answer per layer
        if (std::find(seen.begin(), seen.end(), dev) != seen.end()) {
            continue;
        }
        seen.push_back(dev);

        if (!ggml_backend_dev_supports_op(dev, qop)) {
            *refused_dev = dev;
            *refused_il  = il;
            ok = false;
        }
    }

    ggml_free(ctx);

    return ok;
}

// the derived kq mask is only implemented by the CUDA/HIP backend.  A "meta" device (the
// tensor-parallel wrapper used for multi-GPU tensor split) does not expose its sub-devices here, but
// its supports_op forwards to all of them - which is exactly how the probed node ended up on it - so
// accepting it is only safe while this build has the CUDA/HIP backend that the check above enforces.
static bool ggml_backend_dev_implements_kq_derived(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return false;
    }

    switch (ggml_backend_dev_type(dev)) {
        case GGML_BACKEND_DEVICE_TYPE_GPU:
        case GGML_BACKEND_DEVICE_TYPE_IGPU:
            return ggml_backend_dev_is_cuda(dev);
        case GGML_BACKEND_DEVICE_TYPE_META:
            return ggml_backend_cuda_family_available();
        default:
            return false;
    }
}

namespace {

// The Meta backend keeps a rotating PAIR of view containers per (buffer, view slot), and a slot pair is a
// resource of the BUFFER: every context that uses the same model tensors shares it (see
// `llama_context::meta_slot_base`).  So each LIVE context needs its own pair, and the pair must be an identity
// -- never a role (`alt ? 1 : 0`), which gives a target plus a drafter only two pairs for three contexts.
//
// A process-wide allocator hands out the lowest free pair and takes it back when the context is destroyed, so a
// sequence of short-lived contexts (llama-bench's per-test contexts, common's `--fit` trial context) reuses pair
// 0 instead of counting up.  Only a FIFTH context alive at once cannot be served: it wraps to pair 0 with one
// WARN, which is the pre-fix behaviour and is the only honest answer left.
class llama_meta_slot_pairs {
public:
    static constexpr int n_pairs = 4;   // ggml-backend-meta.cpp's g_meta_n_view_slots / 2

    int acquire() {
        std::lock_guard<std::mutex> lock(mtx);
        for (int i = 0; i < n_pairs; ++i) {
            if (!used[i]) {
                used[i] = true;
                return i;
            }
        }
        return -1;
    }

    void release(int pair) {
        if (pair < 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(mtx);
        used[pair] = false;
    }

private:
    std::mutex mtx;
    bool       used[n_pairs] = {};
};

llama_meta_slot_pairs & meta_slot_pairs() {
    static llama_meta_slot_pairs inst;
    return inst;
}

} // namespace


static const llm_fused_op_probe llm_fused_op_conv_2d_dw_probe = {
    /*.op               =*/ LLM_FUSED_OP_CONV_2D_DW,
    /*.name             =*/ "direct depthwise conv",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_out_prod_probe = {
    /*.op               =*/ LLM_FUSED_OP_OUT_PROD,
    /*.name             =*/ "outer product",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    // the Meta backend view slot PAIR this context owns (see meta_slot_base): a target plus an in-model MTP
    // draft is TWO contexts over one model, and a role-derived slot gave them one shared pair, which resolved
    // the target's graph-local views of a merged-layout GGUF's hc weights through the draft's per-device
    // tensors (issue #430: incoherent output from the first verify step under `-sm tensor`).
    meta_slot_pair = meta_slot_pairs().acquire();
    if (meta_slot_pair < 0) {
        LLAMA_LOG_WARN("%s: %d contexts are already alive and the Meta backend has only %d view-slot pairs: "
                "this context WRAPS to pair 0 and shares its views with the first one.  A graph that registers "
                "graph-local views over a Meta-buffer tensor (the merged-layout hyper-connection weights) can "
                "then resolve the other context's per-device tensors\n",
                __func__, llama_meta_slot_pairs::n_pairs, llama_meta_slot_pairs::n_pairs);
        meta_slot_pair = 0;
    }
    meta_slot_base = 2*meta_slot_pair;
    // DEBUG, not INFO: a per-context line at INFO would change the startup log of every single-context run
    // (llama-cli, llama-bench, every gate) for a diagnostic only a multi-context run reads.
    LLAMA_LOG_DEBUG("%s: this context %p owns Meta view slots %d/%d (slot pair %d of %d)\n",
            __func__, (const void *) this, meta_slot_base, meta_slot_base + 1,
            meta_slot_pair, llama_meta_slot_pairs::n_pairs);

    const auto & hparams = model.hparams;

    llama_context_set_fa_tensor_parallel_hint(model);

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    // TEMP diagnostic (wip/moe-verify-fusions): force the target's snapshot depth independently of the
    // spec config, to A/B the n_rs_seq=0 (plain) vs n_rs_seq>0 (MTP) GDN/conv path with the cache armed.
    bool rs_forced = false;
    if (const char * e = getenv("GGML_FORCE_N_RS_SEQ")) {
        cparams.n_rs_seq = (uint32_t) atoi(e);
        rs_forced = true;
    }
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }
    // Delta-net rollback keeps ONE state and the inputs of the last ubatch; the gdn op replays the kept
    // tokens before the new ones.  That is the delivery's only rollback engine (campaign TODO #401,
    // measured on the delivery's own shapes: 4.5x less recurrent state than the snapshot engine it
    // replaced, decode parity, prefill -1.4 %) -- the per-token snapshot form is gone, with its
    // `n_rs_batch` bound, its `s_copy_extra` relocation and `LLAMA_RS_MOVED_OUT_ROLLBACK`.  Upstream's
    // architecture list is kept verbatim below: if it grows, this block is the one that decides.
    // (upstream 67c5ad3dd: NEMOCHONK joins the delta-net rollback list; TODO: consider a dedicated
    // llm_arch_supports_rs_replay helper for the delta-net architecture list)
    const bool arch_replays = hparams.causal_attn && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE || model.arch == LLM_ARCH_NEMOCHONK ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    // A deeper rollback asked for long n-gram drafts (port of rdna-lab D169 v2.2, `n_rs_seq_replay`; common sets
    // it behind LLAMA_NGRAM_V2_REPLAY=1).  Only where the arch rolls back by replay: replay keeps one state plus
    // the inputs and conv columns of the pending tokens, so the depth costs memory linear in it (Qwen3.8 27B,
    // 48 gated delta net layers: 72 KiB per layer per token of depth, the RS buffer of one sequence 163 MiB at
    // depth 3 and 367 MiB at depth 63), while the K-snapshot form of the other archs would hold a full state
    // (3 MiB per layer there) per token.  Refused, with the reason, where it cannot hold:
    //   - an MTP draft context keeps no recurrent state of the target;
    //   - a window that is a hard draft limit (n_rs_seq_draft_cap, if one was already applied);
    //   - more than one sequence: llama_batch_allocr::split_equal() may split a long verify across ubatches
    //     when another sequence shares the batch, and the rollback only reaches the last ubatch (D169 section 13);
    //   - a ubatch that cannot hold the rollback tail: split_equal() asserts n_ubatch > n_rs_seq + 1, so the
    //     depth is lowered to n_ubatch - 2 rather than aborting there.
    // The NemoChonk tensor-split hard cap is applied AFTER this raise, so a replay request cannot lift the
    // 16-segment split-state window either (the request is raised, then capped, and the server draft cap set).
    if (params.n_rs_seq_replay > cparams.n_rs_seq && params.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        uint32_t n_ub = params.n_ubatch == 0 ? params.n_batch : std::min(params.n_batch, params.n_ubatch);
        if (params.n_ctx > 0) {
            n_ub = std::min(n_ub, params.n_ctx);
        }
        const uint32_t n_fit = n_ub >= 2 ? n_ub - 2 : 0;
        const uint32_t n_want = std::min(params.n_rs_seq_replay, n_fit);
        if (!arch_replays) {
            LLAMA_LOG_INFO("%s: n_rs_seq_replay = %u ignored: %s does not roll back by replay (long drafts keep the "
                    "host checkpoint)\n", __func__, params.n_rs_seq_replay, llm_arch_name(model.arch));
        } else if (cparams.n_rs_seq_draft_cap) {
            // The window above is a hard draft limit (NemoChonk under tensor split: a split state holds 16
            // segments), so it may not be raised; the server caps the drafts at it instead.
            LLAMA_LOG_WARN("%s: n_rs_seq_replay = %u ignored: the recurrent rollback window %u is a hard draft cap "
                    "here (llama_n_rs_seq_draft_cap); drafts are capped at it\n",
                    __func__, params.n_rs_seq_replay, cparams.n_rs_seq);
        } else if (cparams.n_seq_max > 1) {
            LLAMA_LOG_WARN("%s: n_rs_seq_replay = %u ignored: the replay rollback of long drafts needs one sequence "
                    "(n_seq_max = %u; -np 1); long drafts keep the host checkpoint\n",
                    __func__, params.n_rs_seq_replay, cparams.n_seq_max);
        } else if (n_want <= cparams.n_rs_seq) {
            LLAMA_LOG_WARN("%s: n_rs_seq_replay = %u ignored: n_ubatch %u holds a rollback of at most %u tokens\n",
                    __func__, params.n_rs_seq_replay, n_ub, n_fit);
        } else {
            if (n_want < params.n_rs_seq_replay) {
                LLAMA_LOG_WARN("%s: n_rs_seq_replay = %u lowered to %u: n_ubatch %u must hold n_rs_seq + 2 tokens; "
                        "drafts longer than %u keep the host checkpoint\n",
                        __func__, params.n_rs_seq_replay, n_want, n_ub, n_want);
            }
            LLAMA_LOG_INFO("%s: n_rs_seq raised from %u to %u for long n-gram drafts (replay rollback)\n",
                    __func__, cparams.n_rs_seq, n_want);
            cparams.n_rs_seq = n_want;
        }
    }

    // NemoChonk on a Meta (tensor split) device: every column of the replay conv row is two split segments (its k and
    // v heads differ in width), and a split state holds 16, so the window is at most 16/2 - (d_conv - 1) - 1 drafts.
    // The window is then a hard draft limit: the server caps every draft at llama_n_rs_seq (llama_n_rs_seq_draft_cap),
    // since a longer draft (e.g. an ngram-mod draft longer than the MTP n-max the window was sized for) would take the
    // checkpoint path, which is not exact for NemoChonk.  Applied after the n-gram replay raise above so a replay
    // request cannot lift the cap (including when n_rs_seq started at 0 with ngram-v2 alone).
    if (cparams.n_rs_seq > 0 && model.arch == LLM_ARCH_NEMOCHONK) {
        bool meta = false;
        for (const auto & dev : model.devices) {
            meta = meta || dev.is_meta;
        }
        if (meta) {
            const int64_t n_max = std::max<int64_t>(0, 16/2 - ((int64_t) hparams.ssm_d_conv - 1) - 1);
            if ((int64_t) cparams.n_rs_seq > n_max) {
                LLAMA_LOG_WARN("%s: NemoChonk under tensor split: recurrent rollback window %u -> %u (the server caps its drafts at it)\n", __func__, cparams.n_rs_seq, (uint32_t) n_max);
                cparams.n_rs_seq = (uint32_t) n_max;
            }
            cparams.n_rs_seq_draft_cap = true;
        }
    }

    cparams.rs_replay = cparams.n_rs_seq > 0 && arch_replays;

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_input_dev    = false;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.two_lane_prefill        = params.two_lane_prefill;
    cparams.bimodal                 = params.bimodal;
    if (cparams.bimodal) {
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            // The MTP draft context shares the target's model/device but is not the inferencing context
            // the bimodal arena policy is defined for.
            cparams.bimodal = false;
        } else {
            // --bimodal requires discrete GPU device(s) only: one GPU, a -sm layer split, or a
            // -sm tensor / Meta split over discrete GPUs.  Integrated/non-discrete devices (and a
            // CPU-only model) are refused here; the option is turned off with a warning rather than
            // changing the transport/arena behaviour on those layouts.
            bool         all_discrete = !model.devices.empty();
            const char * why          = all_discrete ? nullptr : "no GPU device";
            auto check_dev = [&](ggml_backend_dev_t dev) {
                const auto type = ggml_backend_dev_type(dev);
                if (type == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    return;
                }
                all_discrete = false;
                if (why == nullptr) {
                    why = type == GGML_BACKEND_DEVICE_TYPE_IGPU
                              ? "integrated GPU (shared host/device memory)"
                              : "non-discrete device";
                }
            };
            for (const auto & mdev : model.devices) {
                if (mdev.is_meta) {
                    const size_t n = ggml_backend_meta_dev_n_devs(mdev.dev);
                    if (n == 0) {
                        all_discrete = false;
                        if (why == nullptr) {
                            why = "empty Meta split";
                        }
                        continue;
                    }
                    for (size_t j = 0; j < n; ++j) {
                        check_dev(ggml_backend_meta_dev_simple_dev(mdev.dev, j));
                    }
                } else {
                    check_dev(mdev.dev);
                }
            }
            if (!all_discrete) {
                LLAMA_LOG_WARN("%s: --bimodal requires discrete GPU device(s) only; disabling it (%s)\n",
                               __func__, why != nullptr ? why : "non-discrete device");
                cparams.bimodal = false;
            }
        }
    }
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev  = false;
    cparams.embeddings_layer_inp_attn = false;
    cparams.embeddings_nextn_dev      = false;
    cparams.ctx_state_src             = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);
    for (const int32_t lid : model.embeddings_layer_inp_preset) {
        if (lid >= 0 && (size_t) lid < cparams.embeddings_layer_inp.size()) {
            cparams.embeddings_layer_inp[lid] = true;
        }
    }

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // kept for every architecture, cparams.ctx_other only for the ones that read the parent's state
    ctx_parent = params.ctx_other;

    // TODO: more generic
    if (model.arch == LLM_ARCH_HY_V4_NEXT_DFLY) {
        dfly_init(params.ctx_other);
        cparams.ctx_other = params.ctx_other;
        cparams.dfly = dfly_inputs.get();
    }

    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_QWEN4EXP) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }

        // draft reads the concatenated target layer features (EAGLE3/DFLASH; qwen4exp has no target layer list)
        if (params.ctx_other && (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH)) {
            const auto & hparams_tgt = llama_get_model(params.ctx_other)->hparams;

            for (const auto id : model.target_layer_ids) {
                if (id < 0 || (uint32_t) id > hparams_tgt.n_layer()) {
                    throw std::runtime_error(format("%s target layer id %d is out of range [0, %u]",
                                                    model.arch_name().c_str(), id, hparams_tgt.n_layer()));
                }
            }

            const uint64_t n_embd_inp_enc = (uint64_t) model.target_layer_ids.size() * hparams_tgt.n_embd;
            if (n_embd_inp_enc != hparams.n_embd_inp_enc()) {
                throw std::runtime_error(model.arch_name() + " encoder width mismatch: draft " +
                                         std::to_string(hparams.n_embd_inp_enc()) + " != target " + std::to_string(n_embd_inp_enc));
            }
        }
    }

    // older DFlash GGUFs for M-RoPE targets have no rope sections
    // NeoX rope == degenerate M-RoPE [n_rot/2, 0, 0, 0], so switch the draft to M-RoPE to follow the target positions
    if (model.arch == LLM_ARCH_DFLASH && params.ctx_other != nullptr &&
            params.ctx_other->get_model().hparams.n_pos_per_embd() > 1 &&
            hparams.rope_type == LLAMA_ROPE_TYPE_NEOX && model.layers[0].rope_freqs == nullptr) {
        LLAMA_LOG_WARN("%s: DFlash draft has no rope sections but the target uses M-RoPE, using [%u, 0, 0, 0]\n", __func__, hparams.n_rot_full / 2);
        auto & hparams_mut = const_cast<llama_model &>(model).hparams;
        hparams_mut.rope_sections = { (int) hparams.n_rot_full / 2, 0, 0, 0 };
        hparams_mut.rope_type     = llama_model_rope_type(&model);
        GGML_ASSERT(hparams.rope_type == LLAMA_ROPE_TYPE_MROPE);
        balloc = std::make_unique<llama_batch_allocr>(hparams.n_pos_per_embd(), llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT);
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.kq_mask_derived = true;
    cparams.auto_kq_mask_derived = true;
    {
        const char * LLAMA_KQ_MASK_DERIVED = getenv("LLAMA_KQ_MASK_DERIVED");
        if (LLAMA_KQ_MASK_DERIVED) {
            // only an explicit 0 forces the packed mask - the probe below stays in charge of whether
            // the backend can actually run the derived form
            cparams.kq_mask_derived = atoi(LLAMA_KQ_MASK_DERIVED) != 0;
            cparams.auto_kq_mask_derived = cparams.kq_mask_derived;
            LLAMA_LOG_INFO("%s: derived kq mask = %d (env)\n", __func__, cparams.kq_mask_derived);
        }
    }

    // issue #238: the packed kq mask costs 2 bytes per KV cell per ubatch token (860 MiB of VRAM plus as
    // much pinned host memory at -c 220160 -ub 2048) and only a batch the derived form cannot serve needs
    // it.  For an M-RoPE model (Qwen3.x is IMROPE even for text) that is a batch carrying non-degenerate
    // 2-D positions, i.e. an image/audio chunk from a multimodal projector.  Two signals decide it:
    //   * `params.pos_2d` - the caller declares that 2-D positions can reach this context (`common` sets
    //     it when --mmproj is given), so a multimodal run keeps the worst-case reserve at load time and
    //     never has to grow later;
    //   * `kq_mask_pos_2d_seen` - latched in decode() when a 2-D batch actually arrives from a caller that
    //     did not declare it, which forces one re-reserve with the packed mask.
    // Without either, the much smaller derived layout is reserved: a text-only M-RoPE context never pays.
    // LLAMA_KQ_MASK_PACKED_RESERVE=1 forces the packed reserve for every M-RoPE context (the pre-r160
    // behaviour); =0 forces the derived one and disables the latch (the growth path is the fallback).
    cparams.kq_mask_pos_2d        = params.pos_2d;
    cparams.kq_mask_packed_reserve = -1;
    {
        const char * e = getenv("LLAMA_KQ_MASK_PACKED_RESERVE");
        if (e != nullptr) {
            cparams.kq_mask_packed_reserve = atoi(e) != 0 ? 1 : 0;
            LLAMA_LOG_INFO("%s: packed kq mask reserve = %d (env)\n", __func__, cparams.kq_mask_packed_reserve);
        } else if (cparams.kq_mask_pos_2d && hparams.n_pos_per_embd() > 1) {
            LLAMA_LOG_INFO("%s: packed kq mask reserve = 1 (2-D positions declared, e.g. a multimodal projector)\n",
                    __func__);
        }
    }


    // TODO #345 (c): the Lightning Indexer probe is inert ON PURPOSE.  Its backend predicate is
    // shape-dependent (q->ne[0] == 128 and a 64/32/4 head width in
    // ggml_cuda_lightning_indexer_generic_supported), so no single probe shape answers it for a model
    // whose indexer geometry differs -- dsv4 is 64 heads, qwen4exp is 4 -- and every backend has a
    // generic fallback for the op, so an unsupported device is SLOW rather than wrong.  The models that
    // read fused_lid gate on their own capability at their OWN geometry (qwen4exp.cpp's
    // lightning_indexer_op_supported(), which asks the real per-layer shape).
    cparams.fused_lid = true;
    cparams.auto_flid = false;

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    // The hc_combine_norm chain spelled out (the plain scale->sigmoid->scale->repeat->mul->add->rms->mul
    // form of DSV4_HC_POST) is faster on ONE device: measured +0.9..+1.8 % prefill on qwen4exp IQ4_NL,
    // gfx1151, which is why it is the default there.  Under a Meta (tensor-split) device the op is the
    // default: since r566 (correctness audit A3) the fused post op and the plain chain are bit-identical
    // on every split, so this is a split-dependent default kept from the op's history, not a numerics
    // difference; `LLAMA_FUSED_DSV4_HC_POST` still forces either arm for A/B.
    bool meta_split_active = false;
    for (const auto & dev : model.devices) {
        meta_split_active = meta_split_active || dev.is_meta;
    }
    cparams.fused_dsv4_hc_post = meta_split_active;
    cparams.auto_fhc           = true;
    {
        // gap-closing WIP: LLAMA_FUSED_DSV4_HC_PRE/_POST=1 force the DSV4 HC ops (the env only ever
        // re-enables the slower op path, for A/B and bisection).
        const char * env_pre = getenv("LLAMA_FUSED_DSV4_HC_PRE");
        if (env_pre) {
            cparams.fused_dsv4_hc_pre = atoi(env_pre) != 0;
            LLAMA_LOG_INFO("%s: fused dsv4_hc_pre = %d (env)\n", __func__, cparams.fused_dsv4_hc_pre);
        }
        const char * env_post = getenv("LLAMA_FUSED_DSV4_HC_POST");
        if (env_post) {
            cparams.fused_dsv4_hc_post = atoi(env_post) != 0;
            LLAMA_LOG_INFO("%s: fused dsv4_hc_post = %d (env)\n", __func__, cparams.fused_dsv4_hc_post);
        }
    }

    cparams.fused_hc_mix = true;
    {
        const char * LLAMA_FUSED_HC_MIX = getenv("LLAMA_FUSED_HC_MIX");
        if (LLAMA_FUSED_HC_MIX) {
            cparams.fused_hc_mix = atoi(LLAMA_FUSED_HC_MIX) != 0;
            LLAMA_LOG_INFO("%s: fused hc_mix = %d (env)\n", __func__, cparams.fused_hc_mix);
        }
    }

    cparams.fused_hc_combine = true;
    {
        const char * LLAMA_FUSED_HC_COMBINE = getenv("LLAMA_FUSED_HC_COMBINE");
        if (LLAMA_FUSED_HC_COMBINE) {
            cparams.fused_hc_combine = atoi(LLAMA_FUSED_HC_COMBINE) != 0;
            LLAMA_LOG_INFO("%s: fused hc_combine = %d (env)\n", __func__, cparams.fused_hc_combine);
        }
    }

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // delivery's PLE conv fold (r441) is the default for qwen4exp; upstream's direct depthwise conv
    // (d820375bd) stays carried in the backends/tests but its qwen4exp branch is NOT taken until an
    // op-level A/B measures it against the fold (D303).  Probe left unarmed accordingly.
    cparams.fused_conv_2d_dw = false;
    cparams.auto_fcdw        = false;

    // only the Inkling 2 depth mix uses it, skip the probe for the other models
    cparams.fused_out_prod = true;
    cparams.auto_fop       = model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    // [TAG_N_RS_SEQ_UBATCH] The rollback tracker keeps the trailing (1 + n_rs_seq) tokens of a sequence
    // inside ONE ubatch (`n_keep_tail` in llama_batch_allocr::split_equal, which asserts n_ubatch >
    // n_keep_tail).  A narrower ubatch cannot express that tail at all, so the diagnostic below refuses
    // the arm with a message naming the constraint instead of letting the splitter abort on it.
    // Only the FORCE diagnostic is refused: the plain (n_rs_seq == 0) path is untouched, and a real draft
    // context keeps upstream's behaviour (TODO #315, INVARIANTS r250).
    if (rs_forced && cparams.n_rs_seq > 0 && cparams.n_ubatch < cparams.n_rs_seq + 2) {
        throw std::runtime_error("GGML_FORCE_N_RS_SEQ=" + std::to_string(cparams.n_rs_seq) +
                " needs --ub >= " + std::to_string(cparams.n_rs_seq + 2) +
                " (one ubatch must hold the rollback tail of n_rs_seq + 1 tokens); refusing instead of "
                "aborting in llama_batch_allocr::split_equal()");
    }

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // resolved for each reserve, see resolve_act_type()
    cparams.act_type_req = params.type_act;
    cparams.act_type     = GGML_TYPE_F32;
    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size; // upstream MoE cache (dormant unless --moe-cache-mib)
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;
    cparams.drop_compute_buffers = params.drop_compute_buffers;
    // --- the delivery's KV-placement options (block 15; all three DEFAULT OFF since r247) ---
    cparams.spec_draft_kv_window = params.spec_draft_kv_window;
    cparams.kv_region_pool       = params.kv_region_pool;
    cparams.kv_resident_cells    = params.kv_resident_cells;
    // hand the resident-window REQUEST to the library before any cache exists (a library consumer sets it
    // through `llama_context_params`; `common_params_fit` sets the same thing, and its own decision arrives
    // through `llama_kv_region_set_resident_cells`).
    llama_kv_region_set_window_request(params.kv_resident_cells);
    cparams.moe_cache_host_size = params.moe_cache_host_size;

    if (params.kv_offload_dir != nullptr && params.kv_offload_dir[0] != '\0') {
#if !defined(__linux__) && !defined(__APPLE__)
        throw std::runtime_error("kv_offload_dir is only supported on Linux and macOS");
#endif
        // the memory of the model decides which layers go to the file, see the check after create_memory
        cparams.kv_offload_dir = params.kv_offload_dir;
    }

    // resolved after flash attention, see resolve_fused_ops()
    //
    // Upstream's `ggml_flash_attn_ext_rows` ("kv_rows") form is OPT-IN on this delivery since r359: it is the
    // one attention form that ONLY the MMA kernel reads, so on an RDNA box it always costs both the band/tile
    // kernel family and the derived (materialised-mask-free) kq mask, and together those outweigh every
    // compaction the row list can buy.  Measured on gfx1201 (GitHub issue #365), ONE R9700,
    // `--kv-unified -np 2 -ctk/-ctv q8_0`; the same-seed greedy text is identical in every arm, so this is a
    // pure form/placement decision and not a numerics one:
    //
    //   Qwen3.8-27B-UD-Q5_K_XL, -c 131072, a 94428-token prompt into slot 0 (row list == the whole extent):
    //     rows on  pp 833.6 tg 14.74       rows off pp 847.1 tg 23.41     -> dense +59 %
    //   ... then a 5246-token prompt into slot 1 while slot 0 stays resident (row list 18x shorter):
    //     rows on  pp 1219.3 tg 25.96      rows off pp 1223.2 tg 27.23    -> dense  +5 %
    //   Flash-Next GSQ-RCO-IQ3_XXS (host experts), the same two shapes:
    //     rows on  pp 1998.9 tg 14.80      rows off pp 1994.9 tg 18.20    -> dense +23 %
    //     rows on  pp 1654.4 tg 31.98      rows off pp 1664.2 tg 34.34    -> dense  +7 %
    //   and on the dense model with the band disabled, i.e. inside the MMA family alone:
    //     rows on  tg 14.74                 rows off tg 21.78             -> the row list itself costs ~32 %
    //
    // The compaction never paid, not even at 18x.  Two mechanisms, both visible in `-lv 4`: a rows graph builds
    // no plain `ggml_flash_attn_ext` node, so the derived kq mask probe cannot observe its op and the mask is
    // then MATERIALISED (n_kv_rows x n_tokens f16 per ubatch, host-filled) where the dense form derives it in
    // the kernel and materialises nothing; and the rows kernel is stream-k MMA, which at decode width is
    // slower than the band/tile family even at equal work.  The dense form is upstream's own pre-kv_rows path
    // and reads the same text (prefill-logit KLD 0.000000 against the recorded base), so opting out gives
    // nothing up.  The switch keeps its upstream meaning on both sides of the flip: `0` = "do not disable" =
    // the opt-in, `1`/unset = off.  The probe below still runs on request and still grades the hardware
    // capability (r358), which `scripts/gate-fused-probe-splits.sh` exercises with the opt-in set.
    {
        cparams.fused_kv_rows = false;

        // value-gated, not presence-only: an EMPTY value (or an unset one) keeps the delivery default, so a
        // script that exports `LLAMA_KV_ROWS_DISABLE=` (or a `set -u` slip) cannot turn the measured-loss form on
        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        const bool   kv_rows_opt_in = LLAMA_KV_ROWS_DISABLE != nullptr && LLAMA_KV_ROWS_DISABLE[0] != '\0' &&
                                      atoi(LLAMA_KV_ROWS_DISABLE) == 0;

        // a unified cache attends to the cells of each sequence only
        // the k-pool (QSA) selection attends through row lists whenever the cache has a single stream
        const bool   kv_rows_supported = (cparams.kv_unified && model.arch != LLM_ARCH_NEMOCHONK) ||
                                         (hparams.indexer_kpool > 0 && cparams.n_seq_max == 1);

        cparams.auto_fkvr = kv_rows_opt_in && kv_rows_supported;

        LLAMA_LOG_INFO("%s: K/V rows attention: %s\n", __func__,
                cparams.auto_fkvr ?   "requested (LLAMA_KV_ROWS_DISABLE=0), probing the device" :
                kv_rows_opt_in ?      "not used (shape does not support row lists)" :
                                      "dense form (opt-in: LLAMA_KV_ROWS_DISABLE=0; INVARIANTS.md r359)");
    }

    // NemoChonk prefill path status (both default ON; =0 restores the stock path).
    if (model.arch == LLM_ARCH_NEMOCHONK) {
        const char * e_sparse = getenv("LLAMA_NEMOCHONK_SPARSE_ATTN");
        const int sparse_topk = (e_sparse != nullptr && e_sparse[0] != '\0' && atoi(e_sparse) == 0) ? 0 : 3;
        const char * e_idx = getenv("LLAMA_NEMOCHONK_FILTERED_INDEXER");
        const int idx_topk = (e_idx != nullptr && e_idx[0] != '\0' && atoi(e_idx) == 0) ? 0 : 1;
        LLAMA_LOG_INFO("%s: NemoChonk sparse top-k attention: %s%s\n", __func__,
                sparse_topk == 3 ? "1B-direct: top_k -> sparse union+membership MMA (no dense top-k mask)"
                                 : "OFF: dense top-k mask path",
                sparse_topk == 3 ? " (LLAMA_NEMOCHONK_SPARSE_ATTN=0 disables)" : "");
        LLAMA_LOG_INFO("%s: NemoChonk filtered indexer/top-k: %s%s\n", __func__,
                idx_topk ? "filtered/streamed sampled-bound candidates + exact top-k (no full score matrix)"
                         : "OFF: dense lightning_indexer + full top_k score matrix",
                idx_topk ? " (LLAMA_NEMOCHONK_FILTERED_INDEXER=0 disables)" : "");
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_GRAPH_ARENAS_DISABLE = getenv("LLAMA_GRAPH_ARENAS_DISABLE");
        graph_arenas_disable = LLAMA_GRAPH_ARENAS_DISABLE ? (atoi(LLAMA_GRAPH_ARENAS_DISABLE) != 0) : graph_arenas_disable;

        if (graph_arenas_disable) {
            LLAMA_LOG_WARN("%s: graph arenas disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        // the arenas in gf_res_prev are created on first use, see get_gf_res_prev()
        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
            /*.kv_pool   =*/ cparams.ctx_other == nullptr,
            /*.kv_pool_cells =*/ cparams.kv_region_pool,
        };
        // the graph builders that choose between quantized-aware attention arms need the same
        // types the memory module was given (see qwen4exp_qsa_sparse)
        cparams.type_k = params_mem.type_k;
        cparams.type_v = params_mem.type_v;

        memory.reset(model.create_memory(params_mem, cparams));

        // a model whose memory keeps no layer in the file does not support it (the draft heads may have none)
        if (!cparams.kv_offload_dir.empty() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && params.ctx_other == nullptr &&
                (!memory || memory->n_layers_in_file() == 0)) {
            throw std::runtime_error(std::string("kv_offload_dir is not supported for ") + llm_arch_name(model.arch));
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > llama_model_n_layer_offload(&model) &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        // the schedulers of the arenas do not pipeline, so with several devices the ubatches stay on the main one
        // with -sm tensor, every reset of the meta compute buffers frees the state of their tensors, so the graphs of
        // the arenas could not stay allocated.  The delivery's own second schedulers (draft alt / two-lane prefill)
        // already partition the graphs, so the per-arena child schedulers stay off there.
        gf_res_scheds = !graph_arenas_disable && !pipeline_parallel &&
            model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
            cparams.ctx_other == nullptr &&
            cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP &&
            !cparams.two_lane_prefill;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share, cparams.moe_cache_host_size);
        } else if (llama_moe_cache::required(model)) {
            throw std::runtime_error("the experts that are not in host memory need a MoE cache (moe_cache_size > 0)");
        }

        // wip/slab-ring-region (issue #164): auto-size the transport region (per GPU).  It only has to keep the
        // prefill staging fed; too large and it evicts more arena on each wide pass.  Capped at 1/4 of the smallest
        // staging device's VRAM so it scales down on a small card, and the region is one global carve on a split, so
        // the smallest cap wins.  Runs before `sched_reserve`, i.e. before the slab exists.
        // Only the target context actually streams host-resident expert tables through the transport region,
        // so only it may size it.  The MTP draft context is built against the same model
        // (`moe_host_expert_bytes` is non-empty) but its weights are fully resident and it never stages a
        // table; running the auto-size here would overwrite the shared global region with the draft's
        // (smaller, ubatch-derived) value -- last-writer-wins -- and move the wide compute buffer inside the
        // target's carved region.  Same MTP exclusion as the narrow-floor pin and the arm blocks below.
        if (!model.moe_host_expert_bytes.empty() && cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
            const ggml_backend_dev_t stage_dev = model.moe_host_expert_bytes.begin()->first;
            const bool slab_enabled = ggml_backend_dev_slab_enabled(stage_dev);
            // A staged buffer must fit the region's per-buffer capacity; a model whose per-device expert-table
            // slice is larger than `region / depth` falls back to a cudaMalloc staging buffer, and once the arena
            // has grown that fallback is refused by the optional-allocation cap -- a large prefill after a decode
            // then streams at ~half speed (measured 1462 -> 755 t/s on Qwen3.8-Flash-Next IQ4_NL `-ncmoe 46`).
            // `llama_model::max_host_expert_slice_bytes` and `ggml_backend_meta_stage_input` share the rule.
            size_t slice = 0, split_bytes = 0, n_slots = 0;
            if (slab_enabled) {
                const char * merge_env = getenv("GGML_SCHED_PREFILL_MOE_MERGE");
                const bool merge_up_gate = merge_env == nullptr || merge_env[0] == '\0' || atoi(merge_env) != 0;
                slice = model.max_host_expert_slice_bytes();
                split_bytes = model.max_host_expert_split_bytes(merge_up_gate);
                if (cparams.bimodal) {
                    // With bimodal complete layers pinning the arena, the cache-aware fusions stand
                    // down and the scheduler merges all of a layer's routed tables into one split;
                    // size the transport unit from the whole layer so the pipeline slot fits it.
                    const size_t layer_bytes = model.max_host_expert_layer_bytes();
                    if (layer_bytes > split_bytes) {
                        split_bytes = layer_bytes;
                    }
                }
                if (split_bytes > 0) {
                    n_slots = ggml_backend_dev_slab_stage_slots(stage_dev);
                    if (n_slots == 0) {
                        n_slots = 8;
                    }
                }
            }
            {
                // wip/flash-next-prefill: there is no "ring size" to give the slab -- the transport region is
                // DERIVED (`one buffer x the pipeline's depth`), so this layer publishes the two inputs only it
                // knows: ONE BUFFER's bytes and the CAP (VRAM/4).  `GGML_SCHED_PIPELINE_BUFS` is the depth.
                const double n_stage = (double) model.moe_host_expert_bytes.size();
                if (n_stage > 0.0) {
                    // The region is `ONE BUFFER x the transport's DEPTH`, sized from what the pipeline actually
                    // holds -- one split's host-weight set -- not from a throughput knee (the r362 formula read
                    // 6618 MiB where the buffers hold 3412.5, so ~3.2 GiB of the work band was reserved for
                    // nothing and the arena could not have it: 51 tables stood down per prefill).
                    //
                    // This layer publishes the UNIT only (it is the only one that knows the model's largest split
                    // set): the DEPTH is chosen from the expert-cache RESIDENCY once the arena settles
                    // (`ggml_backend_cuda_transport_bufs`), and the backend derives the request as `unit x depth`.
                    // Deciding the depth here as well would be a second, earlier answer to the same question.
                    // The UNIT is the largest host expert SPLIT SET (per device): one routed table, or the
                    // same-layer up+gate pair the prefill MoE merge keeps in one split (issue #641).  A
                    // per-LAYER sum of all roles over-states it by 2.5-3x -- measured: 122B 1686 vs 630 MiB,
                    // 35B-A3B 816 vs 272, Flash-Next GSQ 1137 vs 450 -- and the over-statement is paid by the
                    // ARENA for the whole prefill (the wide view is placed above the region).  The merged pair
                    // is the one multi-role split the scheduler creates, and sizing the unit from the largest
                    // single table made its buffer exceed the per-slot capacity (issue #641: Flash-Next 850 MiB
                    // merged vs 576 MiB slot -> first slot overgrows the region, the second is refused, serial
                    // whole-table uploads).  Pair-aware sizing keeps the merged split staged and fused.
                    size_t unit = split_bytes;
                    // A model with a host-expert map but no per-device slice (a fully mirrored map) has nothing to
                    // stage.  This must NOT `return` -- this is a CONSTRUCTOR body, so it would abandon the rest of
                    // it (the draft vocabulary, the scheduler reserve, the output buffers) and leave a half-built
                    // context behind.  Skip the transport sizing only.
                    if (unit > 0) {
                        // Reserve headroom matching H2D_STAGE_TAIL_RESERVE (quantized MATRIX_ROW_PADDING tail
                        // + 256-byte pipeline packing alignment + h2d_stage_buffer slack) per staged input, so
                        // slab stage slots always accept padded alloc_bytes without refusal.  A merged up+gate
                        // split carries two inputs and needs two tails.
                        const size_t n_inputs = cparams.bimodal && split_bytes > 2 * slice ? 3
                                              : (split_bytes > slice ? 2 : 1);
                        const size_t tail_reserve = 2048 * n_inputs;
                        unit += tail_reserve;
                        size_t vram_cap = (size_t) -1;
                        for (const auto & kv : model.moe_host_expert_bytes) {
                            size_t free_b = 0, total_b = 0;
                            ggml_backend_dev_memory(kv.first, &free_b, &total_b);
                            if (total_b > 0) {
                                vram_cap = std::min(vram_cap, total_b / 4);
                            }
                        }
                        ggml_backend_dev_slab_set_stage_cap(stage_dev, vram_cap == (size_t) -1 ? 0 : vram_cap);
                        ggml_backend_dev_slab_set_stage_unit(stage_dev, unit);
                        // Say WHERE the number comes from: the transport region is a carve the user cannot see in
                        // the fit report, so the line names one buffer, the set and the floor -- and says that the
                        // depth (hence the region's size) is decided later, from the arena.
                        const std::string cap_str = vram_cap == (size_t) -1 ? std::string("n/a")
                                                                           : std::to_string(vram_cap >> 20) + " MiB";
                        LLAMA_LOG_INFO("%s: transport buffer: %zu MiB (the largest host expert split set per "
                                "device: %zu MiB single table%s, + %zu B -- %s), VRAM/4 cap %s; the DEPTH is chosen "
                                "from the expert-cache residency once the arena settles (provisional: %zu "
                                "buffer(s) of %zu MiB = %zu MiB)\n",
                                __func__, unit >> 20, split_bytes >> 20,
                                split_bytes > slice ? " or merged up+gate pair" : "", tail_reserve,
                                split_bytes > slice ? "one merged split input set" : "one split input",
                                cap_str.c_str(), n_slots, unit >> 20, (unit * n_slots) >> 20);
                    }
                }
            }
        }

        // The MTP draft vocabulary: an explicit `--spec-draft-mtp-vocab N` wins, else the file's `d2t` trim (which
        // the loader has already applied to the head), else the full vocabulary.  ONE arm runs per graph, and the
        // line below is what says which -- two arms can read identical text, so the census is the only oracle.
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            int32_t n_req = params.mtp_draft_vocab;
            const bool auto_req = n_req == LLAMA_MTP_VOCAB_AUTO;
            if (auto_req) {
                const llama_model * hm = &model;
                bool shared_head = false;
                if (model.output == nullptr && !model.no_alloc() && cparams.ctx_other != nullptr) {
                    hm = llama_get_model(cparams.ctx_other);
                    shared_head = true;
                }
                const size_t n_devs = hm->n_devices_split();
                std::string auto_why;
                n_req = hm->mtp_draft_vocab_auto_resolve((int32_t) n_devs, shared_head, &auto_why);
                if (n_req > 0) {
                    LLAMA_LOG_INFO("%s: mtp_draft_vocab auto -> %d (%s)\n", __func__, n_req, auto_why.c_str());
                } else {
                    LLAMA_LOG_INFO("%s: mtp_draft_vocab auto -> no subset (%s); leaving %s\n", __func__,
                            auto_why.c_str(), model.d2t ? "the file's d2t trim" : "the full vocabulary");
                }
                cparams.mtp_draft_vocab = n_req > 0 ? n_req : 0;
            }
            if (n_req > 0) {
                mtp_draft = model.mtp_draft_vocab_get(n_req);
                if (mtp_draft == nullptr && model.output == nullptr && !model.no_alloc() && cparams.ctx_other != nullptr) {
                    // shared-NextN sidecar (nextn_shared_target_tensors): this draft owns no LM head and its graph scores
                    // with the head it borrows from the target model (see qwen4exp.cpp) - build the subset from that same
                    // head. Fit-probe contexts (no_alloc) never see an allocated head; skipping them keeps the fitting
                    // pass from allocating the subset outside its estimate
                    mtp_draft = llama_get_model(cparams.ctx_other)->mtp_draft_vocab_get(n_req,
                            /*shared_target_head=*/true);
                }
                if (mtp_draft) {
                    cparams.mtp_draft_vocab = mtp_draft->n_keep;
                    LLAMA_LOG_INFO("%s: mtp_draft_vocab = %d (runtime subset of %lld rows%s%s)\n", __func__,
                            mtp_draft->n_keep, (long long) mtp_draft->head->ne[1],
                            mtp_draft->d2t_mapped ? ", mapped through the file's d2t table" : "",
                            auto_req ? ", auto" : "");
                } else if (model.d2t) {
                    LLAMA_LOG_WARN("%s: mtp_draft_vocab = %d declined; using the file's d2t draft-vocab trim\n",
                            __func__, n_req);
                } else {
                    LLAMA_LOG_WARN("%s: mtp_draft_vocab = %d declined; drafting over the full vocabulary\n",
                            __func__, n_req);
                }
            } else if (model.d2t) {
                LLAMA_LOG_INFO("%s: mtp_draft_vocab: d2t draft-vocab trim (draft_vocab_size = %lld)\n", __func__,
                        (long long) model.d2t->ne[0]);
            } else {
                LLAMA_LOG_INFO("%s: mtp_draft_vocab: full vocabulary (%s, no d2t)\n", __func__,
                        auto_req ? "auto selected no subset" : "no subset requested");
            }
        }

        sched_reserve();

        // wip/first-prefill-latency: reserve the wide prefill work region in the slab BEFORE the MoE
        // cache's priming sizing (during the warmup) places the arena.  `sched_reserve` has just measured
        // the widest compute layout, so its largest compute buffer is the wide view; pinning that much
        // above the narrow floor + ring keeps the load-time arena above the region the first wide prefill
        // will use, instead of taking it and being evicted back on the first request.
        if (!model.moe_host_expert_bytes.empty()) {
            size_t wide_bytes = 0;
            for (size_t i = 0; i < backend_buf_exp_size.size(); ++i) {
                if (backend_buf_exp_size[i] > wide_bytes) {
                    wide_bytes = backend_buf_exp_size[i];
                }
            }
            if (wide_bytes > 0) {
                for (const auto & kv : model.moe_host_expert_bytes) {
                    ggml_backend_dev_slab_reserve_wide(kv.first, wide_bytes);
                }
                for (size_t d = 0; d < model.devices.size(); ++d) {
                    if (!model.devices[d].is_meta) {
                        ggml_backend_dev_slab_reserve_wide(model.devices[d].dev, wide_bytes);
                    }
                }
            }
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // registered last, so that a constructor that throws leaves no dangling child in the parent
    if (sched_child) {
        ctx_parent->ctx_children.push_back(this);
    }
    // the target exports the KV cells that its sparse layers select for as long as a draft is attached
    if (dfly_inputs && ctx_parent->n_dfly++ == 0) {
        ctx_parent->cparams.dfly_layers = model.target_layer_ids;
        ctx_parent->sched_need_reserve = true;
    }
}

llama_context::~llama_context() {
    mtp_dev_greedy_init(false);

    // give the Meta view-slot pair back: the pair belongs to the BUFFER, so a later context may reuse it
    meta_slot_pairs().release(meta_slot_pair);
    meta_slot_pair = -1;

    for (auto & be : state_pipe_evs) {
        for (ggml_backend_event_t ev : be.second) {
            if (ev != nullptr) {
                ggml_backend_event_free(ev);
            }
        }
    }
    state_pipe_evs.clear();
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // the MoE cache reads its counters from the devices
    moe_cache.reset();

    // the children allocate their graphs in the compute buffers of this context, they must be freed first
    GGML_ASSERT(ctx_children.empty());

    if (dfly_inputs && --ctx_parent->n_dfly == 0) {
        ctx_parent->synchronize();
        ctx_parent->dfly_outputs.clear();
        ctx_parent->cparams.dfly_layers.clear();
        ctx_parent->sched_need_reserve = true;
    }

    if (sched_child) {
        auto & children = ctx_parent->ctx_children;
        children.erase(std::remove(children.begin(), children.end(), this), children.end());
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if (size_act < size_exp) {
                // The buffers were RE-RESERVED smaller during the run (the post-prefill compute-buffer
                // drop, or a narrower later reserve).  A legitimate shrink is not an accounting error.
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size of %8.4f MiB after a mid-run re-reserve "
                    "(the reserve-time expectation was %8.4f MiB)\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if ((sched_child || !ctx_children.empty() || gf_res_scheds) && size_act > size_exp) {
                // shared compute buffers also fit the graphs of the parent or child contexts, and of the graph arenas
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, shared with the parent or child contexts, expectation %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

bool llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_seqs_probe    = probe.n_seqs > 0 ? probe.n_seqs : n_seqs;
        // no sequence has more tokens in a graph than n_ubatch: with experts outside host memory the MoE cache takes a graph
        // of at most 32 tokens, and the 64 tokens of the derived kq mask's probe failed the context there
        const uint32_t n_tokens_probe  = std::min(probe.n_tokens_per_seq, cparams.n_ubatch)*n_seqs_probe;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs_probe, n_tokens_probe, mctx, true);
        if (!gf) {
            // the probe graph could not be built or does not fit the scheduler's per-tensor tables.  Nothing
            // was verified, so the fused op is disabled (its unfused path is the reference); the reserve
            // that follows this probe reports the model's own graph as a hard failure if that does not fit
            // either.  Throwing here would turn an unverifiable optimization into a load failure.
            LLAMA_LOG_WARN("%s: %s: the probe graph could not be reserved, set to disabled\n", func, probe.name);
            enabled = false;
            return;
        }

        bool device_mismatch = false;
        bool observed = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            observed = true;

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            // A layer that repeats over shared weights (inkling2_loop, nanbeige, metis16) has one
            // placement unit per WEIGHT layer: under LLAMA_LAYER_WEIGHTS=0 the cache slot and its
            // weights can sit on different devices, and comparing against the slot's own unit
            // misses the cross-device attention that placement exists to show.
            ggml_backend_dev_t device_layer = model.dev_layer(model.layer_weights(node.il));

            // ACCEL devices run ops of the CPU layers
            const bool is_cpu_accel = device_fused && device_layer &&
                ggml_backend_dev_type(device_fused) == GGML_BACKEND_DEVICE_TYPE_ACCEL &&
                ggml_backend_dev_type(device_layer) == GGML_BACKEND_DEVICE_TYPE_CPU;

            if (device_fused != device_layer && !is_cpu_accel) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }

            const auto device_fused_type = ggml_backend_dev_type(device_fused);

            if (probe.require_gpu && device_fused_type != GGML_BACKEND_DEVICE_TYPE_GPU &&
                    device_fused_type != GGML_BACKEND_DEVICE_TYPE_IGPU &&
                    device_fused_type != GGML_BACKEND_DEVICE_TYPE_META) {
                LLAMA_LOG_WARN("%s: %s is not supported on a CPU device\n", func, probe.name);
                device_mismatch = true;
                break;
            }

            if (probe.require_kq_derived && !ggml_backend_dev_implements_kq_derived(device_fused)) {
                LLAMA_LOG_WARN("%s: %s is assigned to %s, but it is only implemented by the CUDA/HIP backend\n",
                        func, probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (!observed && probe.require_observed) {
            LLAMA_LOG_WARN("%s: %s was not used in the probe graph, set to disabled\n", func, probe.name);
            device_mismatch = true;
        }

        // The node can be legitimately absent (a PREFILL-only op, or a model that does not build it at
        // all): a probe graph that never contained it has verified nothing, so ask the acting DEVICE
        // instead of reporting "enabled" from the graph's shape (r308's class, TODO #345).
        bool verified_by_query = false;
        if (!observed && !probe.require_observed && probe.query_supports_op) {
            ggml_backend_dev_t refused_dev = nullptr;
            uint32_t           refused_il  = 0;

            if (!llm_fused_op_query_devices(model, probe.op, &refused_dev, &refused_il)) {
                if (refused_dev != nullptr) {
                    LLAMA_LOG_WARN("%s: %s: layer %u is assigned to device %s, which does not implement the op "
                            "(the probe graph built no such node, so this was asked of the device directly)\n",
                            func, probe.name, refused_il, ggml_backend_dev_name(refused_dev));
                } else {
                    LLAMA_LOG_WARN("%s: %s: no minimal op tensor could be built for the device query\n",
                            func, probe.name);
                }
                device_mismatch = true;
            } else {
                verified_by_query = true;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);

            // The derived kq mask is implemented by both kernels that can serve a prefill: the MMA
            // and the tile flash attention kernel (the vec kernel is decode/verify-only, and the
            // derived form only exists for prefill-shaped batches).  So a rejection here is no longer
            // a head-cap or kernel-tuning issue - it means neither kernel served this graph.  The
            // generic "missing support" text sends people looking at the device instead, hence the
            // pointer at the kernel selection.
            if (probe.require_kq_derived) {
                LLAMA_LOG_WARN("%s: note: the derived kq mask is implemented by the MMA and the tile "
                        "flash attention kernels; it is disabled here because neither served this "
                        "graph (or the node did not reach the GPU)\n", func);
            }
        } else {
            enabled = true;
            if (verified_by_query) {
                // the marker is what the gate greps for: "enabled" is only claimed here after the
                // acting device was asked about the op itself (ggml_backend_dev_supports_op), never
                // from a probe graph that happened not to build the node
                LLAMA_LOG_INFO("%s: %s enabled (the probe graph built no such node; the acting device accepts "
                        "the op, verified by ggml_backend_dev_supports_op)\n", func, probe.name);
            } else if (probe.query_supports_op) {
                // the node WAS in the probe graph, so the placement check above is the verdict.  Say so
                // explicitly: for these probes a bare "enabled" must never appear, or a regression to
                // the vacuous form (r308) would be indistinguishable from a verified pass.
                LLAMA_LOG_INFO("%s: %s enabled (the probe graph contained the node and its placement was "
                        "checked)\n", func, probe.name);
            } else {
                LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
            }
        }
    };

    bool fa_auto_disabled = false;
    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
        fa_auto_disabled = !cparams.flash_attn;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        if (cparams.fused_kv_rows && cparams.kv_unified) {
            for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
                if (node.op == LLM_FUSED_OP_FLASH_ATTN) {
                    kv_rows_active = false;
                    break;
                }
                if (node.op == LLM_FUSED_OP_FLASH_ATTN_KV_ROWS) {
                    kv_rows_active = true;
                }
            }
        }
        cparams.auto_fkvr = false;
    }

    // note: after the flash attention probe, so that cparams.flash_attn is already resolved
    if (cparams.auto_kq_mask_derived) {
        // dsv4 caches keep per-sequence streams even in unified mode and tie the lightning indexer
        // query stream count to cache K ne[3]; keep them disabled for multi-sequence caches.
        const bool dsv4_multi = n_seqs > 1 &&
                (model.arch == LLM_ARCH_DEEPSEEK4 || model.arch == LLM_ARCH_DEEPSEEK41);
        const bool multi_stream_cache = n_seqs > 1 && !cparams.kv_unified;
        const bool multi_stream_disabled = dsv4_multi ||
                (multi_stream_cache && !llama_kv_cache::kq_mask_derived_multistream_enabled());
        // Gemma 4 with KV-shared layers prunes the token rows before its first KV-shared layer and reads the packed
        // mask on the host to do it (llm_graph_input_gemma4_prune, upstream #32342).  With the derived form the packed
        // mask has no consumer in the graph and is never allocated, so that read asserts.  Keep the packed mask there.
        const bool host_reads_mask = model.arch == LLM_ARCH_GEMMA4 &&
                model.hparams.n_layer_kv_from_start > 0 && (uint32_t) model.hparams.n_layer_kv_from_start < model.hparams.n_layer();

        if (host_reads_mask) {
            LLAMA_LOG_INFO("%s: derived kq mask disabled (Gemma 4 reads the packed mask on the host to prune KV-shared layers)\n", func);
            cparams.kq_mask_derived = false;
        } else if (multi_stream_disabled) {
            LLAMA_LOG_INFO("%s: derived kq mask disabled (multi-stream KV cache)\n", func);
            cparams.kq_mask_derived = false;
        } else {
            LLAMA_LOG_INFO("%s: resolving derived kq mask support:\n", func);
            if (multi_stream_cache) {
                llm_fused_op_probe probe = llm_fused_op_kq_derived_probe;
                probe.n_seqs = n_seqs;
                resolve(probe, cparams.kq_mask_derived);
            } else {
                resolve(llm_fused_op_kq_derived_probe, cparams.kq_mask_derived);
            }
        }
        cparams.auto_kq_mask_derived = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }

    if (cparams.auto_fcdw) {
        resolve(llm_fused_op_conv_2d_dw_probe, cparams.fused_conv_2d_dw);
        cparams.auto_fcdw = false;
    }

    if (cparams.auto_fop) {
        resolve(llm_fused_op_out_prod_probe, cparams.fused_out_prod);
        cparams.auto_fop = false;
    }

    return fa_auto_disabled;
}

void llama_context::resolve_act_type(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    cparams.act_type = GGML_TYPE_F32;

    if (cparams.act_type_req == GGML_TYPE_F32) {
        return;
    }

    const ggml_type act_type = cparams.act_type_req;

    std::string reason;
    std::set<ggml_backend_dev_t> devs;

    if (!llm_arch_supports_act_bf16(model.arch)) {
        reason = "the model architecture is not supported";
    } else if (loras && !loras->empty()) {
        // documented clean decline: LoRA deltas are F32 and read F32 activation inputs
        reason = "LoRA adapters are not supported";
    } else if (cparams.cb_eval) {
        // eval callbacks (imatrix, cvector-generator) read the activations as F32
        reason = "eval callbacks are not supported";
    } else if (!cparams.offload_kqv) {
        reason = "the KV cache must be offloaded";
    } else if (cparams.moe_cache_size > 0) {
        // upstream's llama_moe_cache engine only (C-API reachable; D402 keeps it dormant).  The delivery's
        // host-resident MoE tiers (-ncmoe / --host-experts / -lme) and its MoE arena (MOE_EXPERT_CACHE_MIB /
        // --moe-cache-mib) do NOT set this field: llm_graph_f32_act() keeps host-memory and cached expert
        // weights on F32 activations and the op/device probe below decides the rest.
        reason = "upstream llama_moe_cache (moe_cache_size) is not supported";
    } else {
        // tensor and relaxed-tensor splits are both supported: dev_layer(il) is the Meta device there and its
        // supports_op() requires EVERY child device to accept the op, so the probe below covers both modes.
        // Two-lane prefill (-tlp), KV window/streaming/attendance and MTP/draft contexts carry the resolved
        // act_type through their graphs; they need no separate decline here.
        // the CPU backend accepts most ops with any type in supports_op, so the check below cannot test the layers on the CPU
        for (int il = 0; il <= (int) model.hparams.n_layer_all; ++il) {
            ggml_backend_dev_t dev = il < (int) model.hparams.n_layer_all ? model.dev_layer(il) : model.dev_output();
            if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                reason = il < (int) model.hparams.n_layer_all ? "layer " + std::to_string(il) + " is on the CPU" : "the output layer is on the CPU";
                break;
            }
            devs.insert(dev);
        }
    }

    // every op of the prompt and token graphs that reads or writes the activation type must be supported by the device that runs it
    // the graphs are checked before they reach the scheduler, which aborts on an op that no backend supports
    if (reason.empty()) {
        // the device of a weight or KV tensor that a GPU uses in place, else nullptr
        auto buffer_dev = [](const ggml_tensor * t) -> ggml_backend_dev_t {
            t = t->view_src ? t->view_src : t;
            if (t->buffer == nullptr || llm_graph_buffer_cpu_only(t->buffer)) {
                return nullptr;
            }
            return ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
        };

        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        // the prompt graph with all sequences and with one, and the token graph
        std::vector<std::pair<uint32_t, uint32_t>> shapes = { { n_tokens, n_seqs }, { n_seqs, n_seqs } };
        if (n_seqs > 1) {
            shapes.push_back({ n_tokens, 1 });
        }

        cparams.act_type = act_type;

        // the backends check the result type of a matmul, but not always the types of the other ops
        // so at least one matmul must write the activation type
        bool mm_writes_act = false;

        for (const auto & [n_tokens_probe, n_seqs_probe] : shapes) {
            ggml_cgraph * gf = graph_build_reserve(n_tokens_probe, n_seqs_probe, std::min(n_tokens_probe, cparams.n_outputs_max), mctx);
            if (!gf) {
                throw std::runtime_error("failed to build graph for the activation type check");
            }

            for (int i = 0; i < ggml_graph_n_nodes(gf) && reason.empty(); ++i) {
                const ggml_tensor * node = ggml_graph_node(gf, i);

                bool uses_act_type = node->type == act_type;
                ggml_backend_dev_t dev_node = nullptr;
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (node->src[j] == nullptr) {
                        continue;
                    }
                    uses_act_type = uses_act_type || node->src[j]->type == act_type;
                    dev_node = dev_node ? dev_node : buffer_dev(node->src[j]);
                }
                if (!uses_act_type) {
                    continue;
                }

                // a matmul with weights in host memory must read and write F32, see llm_graph_f32_act()
                // build_lora_mm() and build_lora_mm_id() do this, this check catches the other matmuls
                const bool is_mm = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID;
                const ggml_tensor * w = is_mm ? (node->src[0]->view_src ? node->src[0]->view_src : node->src[0]) : nullptr;
                if (w && w->buffer != nullptr && buffer_dev(w) == nullptr && (node->type == act_type || node->src[1]->type == act_type)) {
                    reason = format("the weights of %s (%s) are in host memory", ggml_op_desc(node), node->name);
                    break;
                }

                // a node with a weight or KV source runs on the device of that source, the others can run on any layer device
                ggml_backend_dev_t dev_bad = nullptr;
                if (dev_node) {
                    dev_bad = ggml_backend_dev_supports_op(dev_node, node) ? nullptr : dev_node;
                } else {
                    for (ggml_backend_dev_t dev : devs) {
                        if (!ggml_backend_dev_supports_op(dev, node)) {
                            dev_bad = dev;
                            break;
                        }
                    }
                }
                if (dev_bad) {
                    reason = format("%s (%s) is not supported on %s", ggml_op_desc(node), node->name, ggml_backend_dev_name(dev_bad));
                }
                mm_writes_act = mm_writes_act || (is_mm && node->type == act_type);
            }

            if (!reason.empty()) {
                break;
            }
        }

        if (reason.empty() && !mm_writes_act) {
            reason = format("no matmul writes a %s result", ggml_type_name(act_type));
        }

        cparams.act_type = GGML_TYPE_F32;
    }

    if (reason.empty()) {
        cparams.act_type = act_type;
    }

    // sched_reserve() runs again after setting changes, log only a new result.  When BF16 is accepted, state
    // the delivery interaction once: the F32-activation delivery paths (MMB BF16/FP8/I8/NVFP4, the BF16
    // producer/src1 cache, MMB_PRODUCER_BF16) stand down where the operand is already BF16, while BF16 K/V,
    // GGML_PREC_BF16, GDN/HC fused BF16 arms and the lossy opt-ins stay selected by their own switches.
    const std::string msg = reason.empty() ?
        (act_type == GGML_TYPE_BF16
            ? format("act_type = bf16 (F32-activation MMB/BF16-producer paths stand down on BF16 operands; BF16 K/V and explicit BF16 switches stay independent)")
            : format("act_type = %s", ggml_type_name(act_type))) :
        format("act_type = %s is not used, %s - using f32", ggml_type_name(act_type), reason.c_str());
    if (msg != act_type_msg) {
        act_type_msg = msg;
        if (reason.empty()) {
            LLAMA_LOG_INFO("%s: %s\n", __func__, msg.c_str());
        } else {
            LLAMA_LOG_WARN("%s: %s\n", __func__, msg.c_str());
        }
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                continue;   // an op may leave a hole (INDEXER_SCORE without a bias still has src[6..7])
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

// The derived kq mask is a *per-batch* optimization, not a property of the context, but the reverse is
// not true either: not every batch shape is reachable in every context.  This predicate answers the
// reserve-time question "can a batch the derived form cannot serve actually be decoded here?" - if it
// cannot, the reserve stays with the (much smaller) derived layout and keeps V3's memory win.
//
// The reserve's own measure batch is 1-D and holds `n_seq_max` sequences of `n_tokens` tokens each
// (graph_reserve() -> llama_batch_allocr::ubatch_reserve()), so the runtime triggers have to be reasoned
// about from the model/context, not from a real ubatch:
//   * 2-D (M-RoPE) batches - an image/audio chunk decode carries 2-D positions (mtmd), which is only
//     possible for an M-RoPE model: llama_batch::is_pos_2d() is `n_pos >= 3`, and n_pos_per_embd() is
//     4 only for MROPE/IMROPE.  The packed mask's ext-based causal clause cannot be derived.  This is
//     the reason the M-RoPE term is NOT "any M-RoPE model" (issue #238): Qwen3.x is IMROPE even for
//     text, so that form reserved ~2 bytes per cell per ubatch token for a batch a text-only context
//     can never produce.  It is now `cparams.kq_mask_pos_2d` (the caller declared 2-D positions, e.g.
//     a multimodal projector) or the `kq_mask_pos_2d_seen` latch that decode() sets on the first 2-D
//     batch - which re-reserves once with the packed mask instead of relying on a per-graph growth.
//   * multi-sequence batches (ubatch.n_seqs_unq != 1), e.g. `--kv-unified` with several slots, when the
//     derived cell encoding cannot separate them (r172): a cell that carries two of the batch's
//     sequences (a prefix copied with llama_memory_seq_cp), a token in more than one sequence, a position
//     past KQ_DERIVED_SEQ_STRIDE, or at most KQ_DERIVED_MULTISEQ_MIN_TOKENS tokens.  That is exactly
//     llama_kv_cache::kq_mask_derivable_seqs(), and a multi-sequence batch is the one shape whose refusal
//     depends on the *cache* rather than only on the batch - which is why the decode() latch exists.
//   * alibi, which encodes a *value* (the distance) rather than a predicate.
// Every other reason the derived form is skipped is already covered without this predicate:
//   * the `allow_derived == false` builders (MLA / lightning-indexer / MSA) never take the derived
//     branch at all, so their reserve graph already holds the packed mask;
//   * alibi, a multi-stream KV cache and a disabled flash attention disable the derived form globally
//     (resolve_fused_ops()'s probe), so those reserves are packed anyway - the alibi term above is
//     belt-and-braces for that path;
//   * `n_kv % LLM_KQ_MASK_DERIVED_KV_STRIDE == 0` is not a runtime variable: llama_kv_cache::get_n_kv()
//     pads to at least 256 cells, so the stride gate always holds (verified on gfx1100 with a
//     text-only append at an off-stride position: every prefill graph logged DERIVED);
//   * a `n_tokens <= 8` batch, and a multi-sequence batch of at most KQ_DERIVED_MULTISEQ_MIN_TOKENS (32)
//     tokens - the multi-slot verify steps - take a packed mask, but it is a few MiB and fits the reserved
//     layout's slack (the same was true before the derived form existed).
// If a new reason to reject the derived form is ever added to kq_mask_derivable(), it must be added
// here too - otherwise a later batch can force the growth this predicate exists to prevent.  The
// ggml-alloc layout invalidation + the compute-buffer growth log are the safety net if that happens.
// upstream #29943/#29887: (re)create the scheduler and (re)install the expert-copy and graph-realloc
// callbacks.  The delivery's scheduler keeps its own copy path, but the realloc callback is load-bearing.
void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    // a draft context becomes a child of its parent when its first scheduler is created
    llama_context * parent = sched == nullptr ? sched_shared_parent() : nullptr;

    // the children allocate their graphs in the compute buffers of this scheduler, and a child in the ones of its parent:
    // neither is replaced (only a pipeline parallelism fallback replaces a scheduler, and both run without it)
    GGML_ASSERT(!sched || (ctx_children.empty() && !sched_child));

    ggml_backend_sched_t sched_next = parent != nullptr
        ? ggml_backend_sched_new_child(parent->sched.get(),
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload)
        : ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload);

    sched.reset(sched_next);

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    if (parent != nullptr) {
        sched_child = true;

        LLAMA_LOG_INFO("%s: sharing the compute buffers of the parent context\n", __func__);

        // the first reservation can grow the shared compute buffers
        sched_sync_family();
    }

    sched_params_cur = params;
}

std::vector<std::pair<ggml_backend_t, size_t>> llama_context::moe_cache_borrow_reserve(const llama_memory_context_i * mctx) {
    std::vector<std::pair<ggml_backend_t, size_t>> res;

    const std::vector<ggml_backend_t> backends = moe_cache->borrow_backends();
    if (backends.empty()) {
        return res;
    }

    // a decode step (one token per sequence) must be a small ubatch
    const uint32_t n_tokens = moe_cache->borrow_n_tokens();
    if (n_tokens == 0) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: every ubatch copies the host experts to the device\n", __func__);
        return res;
    }
    if (std::min(cparams.n_ctx, cparams.n_ubatch) <= n_tokens || cparams.n_seq_max > n_tokens) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: needs n_ubatch > %u and n_seq_max <= %u\n", __func__, n_tokens, n_tokens);
        return res;
    }

    // the buffers of the new scheduler are still empty, so this reserve gives the size that the small ubatches need
    // a ubatch of all the sequences works with a unified KV cache and with a stream per sequence, the size grows about linearly with its tokens
    const uint32_t n_seqs     = cparams.n_seq_max;
    const uint32_t n_measured = n_tokens/n_seqs*n_seqs;
    // without allocations, the reserve gives the sizes that the buffers would have
    std::vector<size_t> sizes(backend_ptrs.size(), 0);
    if (!graph_reserve(n_measured, n_seqs, std::min(n_measured, cparams.n_outputs_max), mctx, model.no_alloc(), model.no_alloc() ? sizes.data() : nullptr)) {
        LLAMA_LOG_WARN("%s: the MoE cache does not use the compute buffer: failed to reserve a small ubatch graph\n", __func__);
        return res;
    }
    for (ggml_backend_t backend : backends) {
        const size_t ib   = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t size = model.no_alloc() ? sizes[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        res.emplace_back(backend, (size_t) ((uint64_t) size*n_tokens/n_measured));
    }
    return res;
}

// what sched_shared_parent needs of each of the two contexts
bool llama_context::sched_shareable() const {
    // also without allocations, where the MoE cache only tells what it would keep in the compute buffers
    if (moe_cache && moe_cache->borrow_size(nullptr) > 0) {
        return false;
    }

    // The Meta backend (used by -sm tensor) advertises a buffer reset callback for its runtime
    // partial-sync state.  A shared pool would then bump its generation on every allocation, so the
    // target and draft graphs would invalidate each other and reallocate on every forward pass.
    for (size_t i = 0; i < backend_ptrs.size(); i++) {
        if (ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[i])) == GGML_BACKEND_DEVICE_TYPE_META) {
            LLAMA_LOG_INFO("%s: the split uses the Meta backend, not sharing its compute buffers\n", __func__);
            return false;
        }
    }

    {
        const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
        if (env && atoi(env) == 0) {
            return false;
        }
    }

    // pipeline parallelism keeps several copies of the split inputs in flight
    return !cparams.pipeline_parallel;
}

// a context with a parent (the target of a draft context: MTP, DFlash, Eagle3, a draft model) never computes at the same
// time as it, so it can allocate its graphs in the compute buffers of the parent
llama_context * llama_context::sched_shared_parent() const {
    llama_context * parent = ctx_parent;
    if (parent == nullptr) {
        return nullptr;
    }

    // a draft graph can overwrite the experts that the parent keeps between decode steps
    if (parent->moe_cache && parent->moe_cache->borrow_active()) {
        LLAMA_LOG_INFO("%s: the MoE cache uses the parent compute buffers, not sharing them\n", __func__);
        return nullptr;
    }

    if (!sched_shareable() || !parent->sched_shareable()) {
        return nullptr;
    }

    // the meta backend (split mode tensor) keeps the per-device tensors of a graph in the compute buffer and recycles them
    // when it builds another graph, so every allocation in a shared buffer would force both contexts to rebuild their graphs
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || parent->get_model().split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        LLAMA_LOG_INFO("%s: split mode tensor, not sharing the parent compute buffers\n", __func__);
        return nullptr;
    }

    bool ok = parent->sched != nullptr && parent->backend_ptrs.size() == backend_ptrs.size();

    for (size_t i = 0; ok && i < backend_ptrs.size(); i++) {
        ok = ggml_backend_get_device(backend_ptrs[i]) == ggml_backend_get_device(parent->backend_ptrs[i]) &&
            backend_buft[i] == parent->backend_buft[i];
    }

    if (!ok) {
        LLAMA_LOG_INFO("%s: the parent context uses other backends, not sharing its compute buffers\n", __func__);
        return nullptr;
    }

    return parent;
}

void llama_context::sched_sync_family() {
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        ggml_backend_sched_synchronize(root->sched.get());
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            ggml_backend_sched_synchronize(child->sched.get());
        }
    }
}

void llama_context::sched_reserve() {
    // the contexts that share the compute buffers must be done with them, before this context uses or grows them
    sched_sync_family();

    if (!sched_need_reserve) {
        return;
    }

    // a reserve builds, allocates AND resolves a graph, so it must run under THIS context's view slot: the
    // reserve can happen with no alt-state change, i.e. without going through sched_alt_select()
    meta_bind_view_slot(sched_alt_in_use);

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us_l = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    // DFlash draft (issue #239): the draft context alternates two graph shapes - the target-feature KV
    // injection (embd rows, up to `n_ubatch`, on the main scheduler) and the noise-block decoder (at most
    // `n_seqs x block` tokens, on the alt scheduler).  The decoder applies the lm_head to every row, so
    // measuring it at `n_ubatch` reserves `result_output` as `[n_vocab, n_ubatch]` f32 - about 1.9 GiB at
    // 2048 tokens and a 248k vocabulary - for a width no graph ever uses.  Reserve the injection at
    // `n_ubatch` and the decoder at the only width it receives; the compute buffer keeps the larger of the
    // two, so neither shape can grow it mid-run (issue #42).
    // `block` covers the lilicorr block and the DSpark/Dflash `n_max + 1` rows per sequence.  A model that
    // does not declare `dflash.block_size` gets common's default 16, which is also the bound its `n_max`
    // clamp uses.
    const bool dflash_draft = model.arch == LLM_ARCH_DFLASH && cparams.ctx_other != nullptr;
    const uint32_t dflash_block = model.hparams.dflash_block_size > 0 ? model.hparams.dflash_block_size : 16;
    const uint32_t n_tokens_draft = dflash_draft
            ? std::min<uint32_t>(n_tokens, n_seqs*std::max<uint32_t>(dflash_block,
                    std::max<uint32_t>(cparams.n_outputs_max_per_seq, 1)))
            : n_tokens;

    // size the compute buffers for the packed kq mask when a batch the derived form cannot serve is
    // reachable in this context - see kq_mask_packed_reachable()
    const bool packed_kq_mask = kq_mask_packed_reachable();

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    GGML_ASSERT(!sched_alt_in_use);
    sched_alt.reset();

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & arena : gf_res_prev) {
        if (arena.res) {
            arena.res->set_max_nodes(max_nodes);
            arena.res->reset();
        }
        // the scheduler of the arena is a child of the main scheduler, which sched_new can replace below
        arena.sched.reset();
        arena.sched_owner = nullptr;
    }
    if (gf_res_prev_lane) {
        gf_res_prev_lane->set_max_nodes(max_nodes);
        gf_res_prev_lane->reset();
    }
    gf_res_invalidate();

    // with the MoE cache only the first reserve creates the scheduler (no pipeline parallelism), the later ones reuse it
    const bool sched_created = !sched;

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs_l = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs_l);

    // the fused-op probes use F32 activations, the activation type is resolved after them
    // a fused op without a BF16 version on its device makes the whole context use F32, the op is not unfused
    cparams.act_type = GGML_TYPE_F32;

    // auto flash attention is resolved only in the first reserve, before anything is stored in the memory
    const bool fa_auto_disabled = resolve_fused_ops(mctx.get(), n_seqs);

    // the memory was created before auto flash attention was resolved, with V laid out for flash attention;
    // without it that layout costs a full V transpose per layer and token, so recreate the (still empty) memory
    if (fa_auto_disabled && memory) {
        LLAMA_LOG_INFO("%s: flash attention disabled, recreating the memory with transposed V\n", __func__);
        mctx.reset();
        memory.reset();
        memory.reset(model.create_memory(params_mem, cparams));
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // only the recreate above uses the memory parameters
    params_mem.mem_other = nullptr;

    resolve_act_type(mctx.get(), n_seqs);

    // the MoE cache borrows the part of the compute buffer that only the large ubatches use
    // only the main decoder uses the borrowed layers
    // without allocations nothing is borrowed, the cache only tells what it would borrow (see llama_get_moe_cache_borrow_size)
    std::vector<std::pair<ggml_backend_t, size_t>> borrow_need;
    if (sched_created && !sched_child && moe_cache && memory && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training) {
        borrow_need = moe_cache_borrow_reserve(mctx.get());
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);
    const uint32_t n_outputs_draft = std::min(n_tokens_draft, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr,
                packed_kq_mask, /*reserve_injection =*/ dflash_draft);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), /*split_only =*/ false, nullptr, packed_kq_mask,
                        /*reserve_injection =*/ dflash_draft);
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // the margin covers the small graphs that need more than the measured one, and the alignment and padding of the banks
    for (const auto & [backend, need] : borrow_need) {
        const size_t ib     = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t have   = model.no_alloc() ? backend_buf_exp_size[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        const size_t margin = need/4;
        LLAMA_LOG_INFO("%s: %s compute buffer = %.2f MiB, the small ubatches need %.2f MiB + %.2f MiB margin\n", __func__,
                ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0);
        moe_cache->borrow(backend, have > need + margin ? have - need - margin : 0, model.no_alloc());
    }

    // fill the MoE cache after borrowing, before the first graph; no_alloc probes skip it
    if (sched_created && !sched_child && moe_cache && memory &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training && !model.no_alloc()) {
        moe_cache->warmup();
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        // a DFlash draft's token graph is the noise-block decoder, whose width is the block (not `n_ubatch`)
        auto * gf = dflash_draft
                ? graph_reserve(n_tokens_draft, n_seqs, n_outputs_draft, mctx.get(), model.no_alloc(), nullptr, packed_kq_mask)
                : graph_reserve(n_seqs,         n_seqs, n_seqs,           mctx.get(), model.no_alloc(), nullptr, packed_kq_mask);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;

        // the pp (injection) reserve has no lm_head, so for a DFlash draft the token graph is the one that
        // decides whether logits exist
        if (dflash_draft) {
            graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
        }
    }

    // reserve one draft block per sequence so multi-slot draft heads (DSpark Markov, DFlash2 selector)
    // are sized up front and visible to --fit (model.no_alloc())
    if (!cparams.training && model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_block_size > 1) {
        const uint32_t n_block_per_seq = std::min(model.hparams.dflash_block_size,
                std::max<uint32_t>(1u, n_outputs_pp / n_seqs));
        const uint32_t n_tokens_block = std::min(n_tokens, n_block_per_seq * n_seqs);
        if (n_tokens_block > n_seqs && (n_tokens_block < n_tokens || model.hparams.dspark_f_rnn)) {
            const uint32_t n_outputs_block = model.hparams.dspark_f_rnn ? 0 : n_tokens_block;
            std::vector<size_t> block_sizes(backend_ptrs.size(), 0);
            auto * gf = graph_reserve(n_tokens_block, n_seqs, n_outputs_block, mctx.get(),
                    model.no_alloc(), model.no_alloc() ? block_sizes.data() : nullptr);
            if (!gf) {
                throw std::runtime_error("failed to allocate compute draft block buffers");
            }
            if (model.no_alloc()) {
                for (size_t i = 0; i < backend_buf_exp_size.size(); ++i) {
                    backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i], block_sizes[i]);
                }
            }
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc(), nullptr, packed_kq_mask);
                break;
            default:
                // a DFlash draft leaves the layout at the injection graph: that is the graph this scheduler
                // runs on every verify step, and the decoder width was already reserved above
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc(), nullptr, packed_kq_mask,
                        /*reserve_injection =*/ dflash_draft);
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    // the buffers now cover a backend sampler of this size for these sequences (see set_sampler)
    sampling.reserved.clear();
    for (const auto & entry : sampling.samplers) {
        sampling.reserved[entry.first] = llama_sampler_backend_n_nodes(entry.second);
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    // halo-hybrid: two-lane prefill. Consecutive prefill ubatches are built on two schedulers and their splits are
    // submitted alternately (ggml_backend_sched_graph_compute_async_pair), so one device's experts overlap the
    // other's attention. Costs a second set of compute buffers. Needs >= 2 non-CPU backends, no pipeline
    // parallelism, and a target context: a draft's second scheduler would collide with this one.
    // `ctx_other` is set only for the draft architectures the context constructor keeps it for (Gemma4-assistant,
    // EAGLE3, DFlash, qwen4exp); an MTP draft runs the target's own model with `ctx_type = MTP`, so it is identified
    // by the type instead -- without that check it passes `n_gpu >= 2` (its backends are the model's devices) and
    // allocates a second compute-buffer set it can never pair on.
    cparams.prefill_lanes = 1;
    {
        const bool lanes_req = cparams.two_lane_prefill;
        int n_gpu = 0;
        for (auto & backend : backends) {
            if (ggml_backend_dev_type(ggml_backend_get_device(backend.get())) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                n_gpu++;
            }
        }
        const bool is_draft_ctx = cparams.ctx_other != nullptr || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
        // A ROUTED EXPERT TIER THAT IS CACHE-MANAGED IS REFUSED (r369 for the delivery's host tier, widened at
        // r502 to upstream's `--moe-cache-mib` engine).  The pair shares its BACKENDS between the lanes
        // (`ggml_backend_sched_graph_compute_async_pair` asserts `sched_a->backends[i] == sched_b->backends[i]`),
        // so every piece of state that hangs off a backend is shared, and two of them cannot serve two lanes:
        //   * the H2D staging slots (`stage_buffer`/`stage_upload`, one set per backend, slot `b` = one buffer of
        //     that one backend), which is why the staging pipeline is a SINGLE-lane transport and the pair path
        //     turns it off (`sched->pipe_on = false`) -- closed by construction, not by this gate;
        //   * the routed expert engine (`moe-expert-cache.cu`): its arena, the per-table expert -> slot maps, the
        //     in-place admission and the take-over promises are per DEVICE state with a host-side residency
        //     policy and no notion of a lane, so two interleaved lanes both admit experts into ONE arena and both
        //     rewrite the ids a consumer reads.  A second arena does not fit in VRAM, so this one cannot be
        //     partitioned the way the stage slots could: the tier stays refused.
        // Measured at r502 with the refusal removed (3 x R9700, `-sm layer -ot 'blk\.0\.attn_q\.weight=ROCm0'`,
        // 35B-A3B Q8_0 `-ncmoe 40`, heat map pinned): **-11.8 %** prefill at `-ub 2048` (6107/6123 vs 6907/6933
        // t/s), and the bench shapes abort (`GGML_ASSERT(id >= 0 && id < n_expert)` in the scheduler's ids
        // readback) with real GPU page faults in the kernel journal.  Before that, the r369 port of the staging
        // pipeline livelocked here.  Nothing is lost: this artifact's own record measures the tier as a loss
        // anyway, at a wide ubatch.  `scripts/gate-two-lane-prefill.sh` pins the refusal (and its `--self-test`
        // is this defect).
        const bool is_host_expert = !model.moe_host_expert_bytes.empty() || cparams.moe_cache_size > 0;
        if (lanes_req && n_gpu >= 2 && !cparams.pipeline_parallel && !model.no_alloc() &&
                !is_draft_ctx && !is_host_expert) {
            cparams.prefill_lanes = 2;

            gf_res_prev_lane.reset(new llm_graph_result(max_nodes));
            sched_lane.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
            if (sched_lane) {
                auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc(), nullptr, packed_kq_mask, false, 1);
                if (!gf) {
                    fprintf(stderr, "%s: warning: --two-lane-prefill (-tlp) ignored (failed to allocate compute buffers for the second prefill lane)\n", __func__);
                    throw std::runtime_error("failed to allocate compute buffers for the second prefill lane");
                }
                // graph inputs live in host memory; stream-ordered copies instead of a host wait per split
                // (prepare_ubatch drains the lane before rewriting its host inputs)
                ggml_backend_sched_set_async_inputs(sched.get(),      true);
                ggml_backend_sched_set_async_inputs(sched_lane.get(), true);
                // and copies issued right behind their producer, otherwise a lane's output copy queues behind the
                // other lane's split on the producing device and the consumer waits for both
                ggml_backend_sched_set_eager_copies(sched.get(),      true);
                ggml_backend_sched_set_eager_copies(sched_lane.get(), true);
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    const size_t size = ggml_backend_sched_get_buffer_size(sched_lane.get(), backend_ptrs[i]);
                    if (size > 1) {
                        LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB (prefill lane 2)\n", __func__,
                                ggml_backend_buft_name(backend_buft[i]), size / 1024.0 / 1024.0);
                    }
                }
                LLAMA_LOG_INFO("%s: two-lane prefill enabled (--two-lane-prefill)\n", __func__);
            } else {
                fprintf(stderr, "%s: warning: --two-lane-prefill (-tlp) ignored (failed to create the second prefill scheduler)\n", __func__);
                cparams.prefill_lanes = 1;
            }
        } else if (lanes_req) {
            // `host_experts` is a host-resident routed tier; `moe_cache` is upstream's `--moe-cache-mib`
            // engine on device-resident experts -- the same shared per-device arena state, hence the same
            // refusal (r502).
            fprintf(stderr, "%s: warning: --two-lane-prefill (-tlp) ignored (n_gpu = %d, pipeline_parallel = %d, draft = %d, "
                    "host_experts = %d, moe_cache = %d, no_alloc = %d)\n",
                    __func__, n_gpu, cparams.pipeline_parallel, (int) is_draft_ctx,
                    (int) !model.moe_host_expert_bytes.empty(), (int) (cparams.moe_cache_size > 0),
                    (int) model.no_alloc());
        }
    }

    // wip/moe-verify-fusions (narrow-2): re-affirm the pinned narrow-2 floor for the MTP draft context
    // from its measured compute size.  The region is established lazily on the draft's first allocation
    // (its widest reserve); this keeps the pin at least as large as that layout.  A no-op for the target
    // and when the slab is not live on a device.  An unshared draft only: with HOP-11's shared compute
    // buffers (`sched_child`) the draft allocates in the parent's pool and `backend_buf_exp_size` is the
    // PARENT's size, so pinning from it charged the expert arena the target's full wide layout on every
    // MTP run (issue #560: narrow-2 2.94 GiB instead of 0.50 GiB, evicting 1.2-1.7 GiB of arena tables).
    if (cparams.ctx_other != nullptr && !sched_child && !model.no_alloc()) {
        size_t narrow2_bytes = 0;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            if (backend_buf_exp_size[i] > narrow2_bytes) {
                narrow2_bytes = backend_buf_exp_size[i];
            }
        }
        if (narrow2_bytes > 0) {
            for (const auto & d : model.devices) {
                ggml_backend_dev_slab_narrow2_floor(d.dev, narrow2_bytes);
            }
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us_l)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::drop_compute_buffers() {
    // WIP r42 (TODO #42): release the grow-only compute buffers so the next alloc_graph re-reserves them
    // from the graph at hand.  See ggml_backend_sched_drop_buffers().
    if (!sched) {
        return;
    }
    ggml_backend_sched_drop_buffers(sched.get());
}

void llama_context_drop_compute_buffers(struct llama_context * ctx) {
    if (ctx == nullptr) {
        return;
    }
    ctx->drop_compute_buffers();
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());
    ev_h_nextn_written_synced = true;
    if (cparams.ctx_state_src != nullptr) {
        cparams.ctx_state_src->ev_h_nextn_read_recorded = false;
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_prefill_lanes() const {
    return cparams.prefill_lanes;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & arena : gf_res_prev) {
            if (arena.res) {
                arena.res->reset();
            }
        }
        if (gf_res_prev_lane) {
            gf_res_prev_lane->reset();
        }
        gf_res_invalidate();

        // the memory update graphs use the compute buffer without the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        std::vector<size_t> sizes_prev;
        for (ggml_backend_t backend : backend_ptrs) {
            sizes_prev.push_back(ggml_backend_sched_get_buffer_size(sched.get(), backend));
        }

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get(), /*split_only =*/ false, nullptr, kq_mask_packed_reachable());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }

        // the memory module can raise its worst case with an update
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const size_t size = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            if (size > sizes_prev[i]) {
                backend_buf_exp_size[i] = size;
                LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(backend_buft[i]), size / 1024.0 / 1024.0);
            }
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        // the stride the rows were actually packed at (`embd_row`; `n_embd_out()` only before any read), so a
        // model whose graph embeds at `n_embd` no longer hands out a multi-row span per token
        const uint32_t n_embd_row = (uint32_t) (embd_row > 0 ? embd_row : model.hparams.n_embd_out());
        return embd.data + j*n_embd_row;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span, ggml_backend_sched_t sched_res) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_res, t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_nextn();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool_l,
           ggml_threadpool_t threadpool_batch_l) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool_l;
    this->threadpool_batch = threadpool_batch_l ? threadpool_batch_l : threadpool_l;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback_l)(void * data), void * abort_callback_data_l) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback_l;
    this->abort_callback_data = abort_callback_data_l;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_nextn_from(llama_seq_id seq_id, llama_pos pos) {
    if (seq_id >= 0 && seq_id < LLAMA_MAX_SEQ) {
        embd_nextn_from[seq_id] = std::max<llama_pos>(0, pos);
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    if (cparams.embeddings_layer_inp[lid] == enable) {
        // unchanged (preset at context creation): the reserved graph has it already, and a reserve would free and
        // allocate all compute buffers again
        return;
    }

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

bool llama_context::set_embeddings_layer_inp_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // only the hyper-connection graphs have an attention input that differs from the layer input
    if (value && model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }

    if (cparams.embeddings_layer_inp_attn != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_attn = value;

    return true;
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & dev : model.devices) {
        if (ggml_backend_dev_supports_buft(dev.dev, buft)) {
            return true;
        }
    }

    if (backend_cpu && ggml_backend_supports_buft(backend_cpu, buft)) {
        return true;
    }

    // backends also includes the devices added only for ctx_other, e.g. the target's GPU when the draft is on another GPU.
    // On a simple device the rows are gathered there and only they are copied.
    // A meta (tensor split) buffer would be copied whole before GET_ROWS, the host copies are faster then.
    ggml_backend_dev_t src_dev = ggml_backend_buft_get_device(buft);
    if (src_dev == nullptr || ggml_backend_dev_type(src_dev) == GGML_BACKEND_DEVICE_TYPE_META) {
        return false;
    }
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    // The device buffer is read back with ggml_get_rows (the DFlash draft's target-feature gather).  Under a tensor
    // split the output device is the Meta device, whose buffers have no single device pointer: the gather then has
    // to be served by the Meta split state, and it GPU-faults instead (measured: 3x gfx1201 -sm tensor, DFlash2
    // draft, first draft injection).  Keep the host copies there - which is what the delivery's F1 did for the same
    // reason ("layer inputs are in a Meta buffer").
    if (model.dev_output() != nullptr && ggml_backend_dev_is_meta(model.dev_output())) {
        LLAMA_LOG_INFO("%s: layer inputs are in a Meta buffer (tensor split), using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_written_synced   = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }
    ggml_backend_buffer_set_usage(buf_h_nextn_dev.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (!ev_h_nextn_written_synced) {
        if (ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(ev_h_nextn_written.get());
            ev_h_nextn_written_synced = true;
        } else {
            synchronize();
        }
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
        ev_h_nextn_read_recorded = false;
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::mtp_draft_dev_h_init(bool enable) {
    synchronize();

    auto reset = [&]() {
        h_nextn_draft_dev        = nullptr;
        h_nextn_draft_dev_dev    = nullptr;
        h_nextn_draft_backend    = nullptr;
        h_nextn_draft_active     = false;
        h_nextn_draft_write_slot = 0;
        buf_h_nextn_draft_dev.reset();
        ctx_h_nextn_draft_dev.reset();
    };

    reset();

    if (!enable) {
        return true;
    }

    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || !cparams.embeddings_nextn || cparams.pooling_type != LLAMA_POOLING_TYPE_NONE) {
        return false;
    }

    const int64_t n_embd_nextn = model.hparams.n_embd_nextn();
    const int64_t n_embd_state = (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams);
    if (n_embd_nextn <= 0 || n_embd_nextn != n_embd_state || cparams.n_seq_max == 0) {
        return false;
    }

    const int64_t n_rows = 2 * (int64_t) cparams.n_seq_max;
    const size_t  n_bytes = (size_t) n_embd_nextn * (size_t) n_rows * sizeof(float);
    if (n_bytes > 64u * 1024u * 1024u) {
        LLAMA_LOG_WARN("%s: ping-pong buffer (%zu bytes) exceeds 64 MiB cap; using host h rows\n", __func__, n_bytes);
        return false;
    }

    h_nextn_draft_dev_dev = model.dev_output();
    h_nextn_draft_backend = h_nextn_draft_dev_dev ? backend_from_dev(h_nextn_draft_dev_dev) : nullptr;
    if (h_nextn_draft_backend == nullptr) {
        reset();
        return false;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_draft_dev.reset(ggml_init(params));

    h_nextn_draft_dev = ggml_new_tensor_2d(ctx_h_nextn_draft_dev.get(), GGML_TYPE_F32, n_embd_nextn, n_rows);
    ggml_set_name(h_nextn_draft_dev, "h_nextn_draft_dev");

    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(h_nextn_draft_dev_dev);
    // require at least one backend to read the buffer and avoid cross-device split mismatch
    bool supported = false;
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            supported = true;
            break;
        }
    }
    if (!supported) {
        reset();
        return false;
    }

    buf_h_nextn_draft_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_draft_dev.get(), buft));
    if (!buf_h_nextn_draft_dev) {
        reset();
        return false;
    }
    ggml_backend_buffer_set_usage(buf_h_nextn_draft_dev.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);

    LLAMA_LOG_INFO("%s: %10s M4-D draft ping-pong buffer size = %8.3f MiB (%" PRId64 " rows)\n",
            __func__, ggml_backend_buffer_name(buf_h_nextn_draft_dev.get()),
            ggml_backend_buffer_get_size(buf_h_nextn_draft_dev.get())/1024.0/1024.0, n_rows);

    return true;
}

bool llama_context::mtp_draft_dev_h_same_device(const llama_context * ctx_tgt) const {
    if (ctx_tgt == nullptr || model.dev_output() == nullptr) {
        return false;
    }
    // require output device of ctx_dft to match output device of ctx_tgt: the same machine device,
    // or under `-sm tensor` two Meta wrappers over the same ordered simple devices (a separate `-md`
    // MTP model creates its own Meta device over the same GPUs, so pointer identity alone rejects a
    // compatible split)
    ggml_backend_dev_t dev_dft = model.dev_output();
    ggml_backend_dev_t dev_tgt = ctx_tgt->model.dev_output();
    const bool dft_meta = ggml_backend_dev_is_meta(dev_dft);
    const bool tgt_meta = dev_tgt != nullptr && ggml_backend_dev_is_meta(dev_tgt);
    const size_t dft_n  = dft_meta ? ggml_backend_meta_dev_n_devs(dev_dft) : 1;
    const size_t tgt_n  = tgt_meta ? ggml_backend_meta_dev_n_devs(dev_tgt) : 1;
    bool simple_devs_equal = true;
    if (dev_dft != dev_tgt && dft_meta && tgt_meta) {
        simple_devs_equal = dft_n == tgt_n;
        for (size_t j = 0; simple_devs_equal && j < dft_n; ++j) {
            simple_devs_equal = ggml_backend_meta_dev_simple_dev(dev_dft, j) ==
                                ggml_backend_meta_dev_simple_dev(dev_tgt, j);
        }
    }
    if (!mtp_draft_dev_h_devices_compatible(dev_dft == dev_tgt, dft_meta, dft_n, tgt_meta, tgt_n, simple_devs_equal)) {
        return false;
    }
    // Check MTP layer(s) [n_layer, n_layer_all), not trunk layer 0 (which sits on ROCm0 under -sm layer).
    const uint32_t il_start = model.hparams.n_layer();
    const uint32_t il_end   = model.hparams.n_layer_all;
    if (il_start >= il_end) {
        return false;
    }
    for (uint32_t il = il_start; il < il_end; ++il) {
        ggml_backend_dev_t dev_mtp = model.dev_layer((int) il);
        if (dev_mtp != nullptr && dev_mtp != dev_dft) {
            return false;
        }
    }
    return true;
}

bool llama_context::mtp_draft_dev_h_set_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_draft_dev == nullptr || data == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_draft_dev->ne[1]) {
        return false;
    }
    ggml_backend_tensor_set(h_nextn_draft_dev, data, row0*h_nextn_draft_dev->nb[1], n_rows*h_nextn_draft_dev->nb[1]);
    return true;
}

bool llama_context::mtp_draft_dev_h_set_mode(bool active, int32_t write_slot) {
    if (active) {
        if (h_nextn_draft_dev == nullptr || (write_slot != 0 && write_slot != 1)) {
            return false;
        }
        h_nextn_draft_active     = true;
        h_nextn_draft_write_slot = write_slot;
        return true;
    }
    h_nextn_draft_active     = false;
    h_nextn_draft_write_slot = 0;
    return true;
}

bool llama_context::mtp_dev_greedy_init(bool enable) {
    if (!mtp_greedy_lanes.empty()) {
        synchronize();
        for (auto & lane : mtp_greedy_lanes) {
            if (lane.free_fn != nullptr && lane.handle != nullptr) {
                lane.free_fn(lane.handle);
            }
        }
        mtp_greedy_lanes.clear();
    }
    mtp_greedy_dev        = nullptr;
    mtp_greedy_seq        = 0;
    mtp_dev_greedy_active = false;
    mtp_greedy_launched   = false;

    if (!enable) {
        return true;
    }

    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || cparams.pooling_type != LLAMA_POOLING_TYPE_NONE) {
        return false;
    }

    ggml_backend_dev_t dev = model.dev_output();
    ggml_backend_t backend = dev ? backend_from_dev(dev) : nullptr;
    if (dev == nullptr || backend == nullptr) {
        return false;
    }

    auto resolve_lane = [](ggml_backend_dev_t lane_dev, mtp_greedy_lane & lane) -> bool {
        ggml_backend_reg_t reg = lane_dev ? ggml_backend_dev_backend_reg(lane_dev) : nullptr;
        if (reg == nullptr) {
            return false;
        }
        lane.dev       = lane_dev;
        lane.alloc_fn  = (void * (*)(ggml_backend_t, void **))
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mtp_greedy_alloc");
        lane.free_fn   = (void (*)(void *))
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mtp_greedy_free");
        lane.launch_fn = (bool (*)(ggml_backend_t, void *, const float *, int32_t, int32_t, uint32_t))
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mtp_greedy_launch");
        lane.flush_fn  = (void (*)(ggml_backend_t, void *))
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mtp_greedy_flush");
        return lane.alloc_fn != nullptr && lane.free_fn != nullptr && lane.launch_fn != nullptr;
    };

    if (ggml_backend_dev_is_meta(dev)) {
        // `-sm tensor`: the logits live in a Meta buffer split along the vocabulary, one slice per
        // simple device.  One greedy lane per simple device; each lane's handle and mapped slot are
        // allocated on first launch, where the split reader names the exact simple backend the Meta
        // backend computed the logits on (so the kernel is queued on that backend's own stream).
        const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
        if (n_devs == 0 || n_devs > MTP_GREEDY_MAX_LANES) {
            return false;
        }
        for (size_t j = 0; j < n_devs; ++j) {
            mtp_greedy_lane lane;
            if (!resolve_lane(ggml_backend_meta_dev_simple_dev(dev, j), lane)) {
                mtp_greedy_lanes.clear();
                return false;
            }
            mtp_greedy_lanes.push_back(lane);
        }
    } else {
        mtp_greedy_lane lane;
        if (!resolve_lane(dev, lane)) {
            return false;
        }
        void * host_slot = nullptr;
        void * handle = lane.alloc_fn(backend, &host_slot);
        if (handle == nullptr || host_slot == nullptr) {
            if (handle != nullptr) {
                lane.free_fn(handle);
            }
            return false;
        }
        lane.backend   = backend;
        lane.handle    = handle;
        lane.host_slot = host_slot;
        mtp_greedy_lanes.push_back(lane);
    }

    mtp_greedy_dev = dev;
    mtp_greedy_seq = 0;

    if (mtp_greedy_lanes.size() == 1) {
        LLAMA_LOG_INFO("%s: MTP-CHAIN Ph1 mapped exact greedy argmax ready on %s\n",
                __func__, ggml_backend_dev_name(dev));
    } else {
        LLAMA_LOG_INFO("%s: MTP-CHAIN Ph1 mapped exact greedy argmax ready on %s (%zu lanes)\n",
                __func__, ggml_backend_dev_name(dev), mtp_greedy_lanes.size());
    }
    return true;
}

bool llama_context::mtp_dev_greedy_set_mode(bool active) {
    if (active) {
        if (mtp_greedy_lanes.empty()) {
            return false;
        }
        for (auto & lane : mtp_greedy_lanes) {
            lane.launched = false;
        }
        mtp_dev_greedy_active = true;
        mtp_greedy_launched   = false;
        return true;
    }
    mtp_dev_greedy_active = false;
    for (auto & lane : mtp_greedy_lanes) {
        lane.launched = false;
    }
    return true;
}

// MTP-CHAIN Ph1: launch the exact greedy argmax kernel for this ubatch's single logits row (its mapped
// result is polled by mtp_dev_greedy_poll).  False when the fast path does not apply to this ubatch, the
// logits are not on the greedy device, or the launch failed.  The upper vocabulary bound keeps the
// kernel's int32 block / column arithmetic (MTP_GREEDY_MAX_BLOCKS * MTP_GREEDY_BLOCK_SIZE) overflow-free.
// Under `-sm tensor` the row is split along the vocabulary across the simple devices of the Meta
// backend: one kernel per slice, launched on the exact stream that produced that slice, with the
// slice's global column base; mtp_dev_greedy_poll merges the lane results on the host.
bool llama_context::mtp_dev_greedy_try_launch(ggml_tensor * t_logits, ggml_backend_sched_t sched_x, bool active) {
    if (!active || t_logits == nullptr || n_outputs != 1 ||
        t_logits->type != GGML_TYPE_F32 || t_logits->ne[0] <= 0 ||
        t_logits->ne[0] > INT32_MAX - 16384 ||
        t_logits->view_src != nullptr || !ggml_is_contiguous(t_logits) ||
        ggml_nrows(t_logits) != 1) {
        return false;
    }
    ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_x, t_logits);
    if (backend_res == nullptr || ggml_backend_get_device(backend_res) != mtp_greedy_dev) {
        return false;
    }
    uint32_t next_seq = mtp_greedy_seq + 1u;
    if (next_seq == 0u) {
        next_seq = 1u;
    }

    for (auto & lane : mtp_greedy_lanes) {
        lane.launched = false;
    }

    if (!ggml_backend_dev_is_meta(mtp_greedy_dev)) {
        // single device (1x / -sm layer): one lane over the whole row on its own stream
        if (mtp_greedy_lanes.size() != 1) {
            return false;
        }
        mtp_greedy_lane & lane = mtp_greedy_lanes[0];
        if (lane.handle == nullptr || lane.launch_fn == nullptr) {
            return false;
        }
        if (!lane.launch_fn(backend_res, lane.handle, (const float *) t_logits->data, 0,
                (int32_t) t_logits->ne[0], next_seq)) {
            return false;
        }
        lane.backend  = backend_res;
        lane.launched = true;
        mtp_greedy_seq      = next_seq;
        mtp_greedy_launched = true;
        return true;
    }

    // `-sm tensor`: the logits row is a single [n_vocab, 1] F32 tensor in a Meta buffer.  Build the
    // lane layout from the same split plan the host readback uses, then launch one kernel per
    // simple-device slice with its global column base.
    if (t_logits->buffer == nullptr) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(t_logits);
    size_t n_pieces = 0;
    if (!ggml_backend_buffer_get_tensor_split_plan(t_logits->buffer, t_logits, 0, nbytes, nullptr, &n_pieces) ||
            n_pieces == 0 || n_pieces > MTP_GREEDY_MAX_LANES) {
        return false;
    }
    ggml_backend_split_piece raw_pieces[MTP_GREEDY_MAX_LANES];
    size_t cap = n_pieces;
    if (!ggml_backend_buffer_get_tensor_split_plan(t_logits->buffer, t_logits, 0, nbytes, raw_pieces, &cap) ||
            cap != n_pieces) {
        return false;
    }
    mtp_greedy_split_piece pieces[MTP_GREEDY_MAX_LANES];
    for (size_t i = 0; i < n_pieces; ++i) {
        pieces[i].device   = raw_pieces[i].device;
        pieces[i].dst_off  = raw_pieces[i].dst_off;
        pieces[i].size     = raw_pieces[i].size;
        pieces[i].n_rows   = raw_pieces[i].n_rows;
        pieces[i].mirrored = raw_pieces[i].mirrored;
    }
    mtp_greedy_lane_span spans[MTP_GREEDY_MAX_LANES];
    size_t n_spans = 0;
    if (!mtp_greedy_lane_spans(pieces, n_pieces, (int64_t) t_logits->ne[0], (int64_t) ggml_nrows(t_logits),
            spans, MTP_GREEDY_MAX_LANES, &n_spans) || n_spans == 0) {
        return false;
    }

    struct launch_lane {
        mtp_greedy_lane * lane;
        ggml_backend_t    backend;
        const float *     logits;
        int32_t           col_base;
        int32_t           ncols;
    };
    launch_lane plan[MTP_GREEDY_MAX_LANES];

    for (size_t i = 0; i < n_spans; ++i) {
        const mtp_greedy_lane_span & span = spans[i];
        if (span.device < 0 || (size_t) span.device >= mtp_greedy_lanes.size()) {
            return false;
        }
        ggml_backend_t     simple_bk = nullptr;
        const ggml_tensor * simple_t = nullptr;
        if (!ggml_backend_meta_split_reader(backend_res, t_logits, (size_t) span.device, &simple_bk, &simple_t) ||
                simple_bk == nullptr || simple_t == nullptr) {
            return false;
        }
        mtp_greedy_lane & lane = mtp_greedy_lanes[(size_t) span.device];
        if (lane.dev == nullptr || ggml_backend_get_device(simple_bk) != lane.dev) {
            return false;
        }
        if (simple_t->type != GGML_TYPE_F32 || simple_t->data == nullptr ||
                simple_t->ne[0] != span.ncols || ggml_nrows(simple_t) != 1 || !ggml_is_contiguous(simple_t)) {
            return false;
        }
        if (lane.handle == nullptr) {
            if (lane.alloc_fn == nullptr) {
                return false;
            }
            void * host_slot = nullptr;
            void * handle = lane.alloc_fn(simple_bk, &host_slot);
            if (handle == nullptr || host_slot == nullptr) {
                if (handle != nullptr && lane.free_fn != nullptr) {
                    lane.free_fn(handle);
                }
                return false;
            }
            lane.backend   = simple_bk;
            lane.handle    = handle;
            lane.host_slot = host_slot;
        }
        plan[i] = { &lane, simple_bk, (const float *) simple_t->data, span.col_base, span.ncols };
    }

    // From here on the sequence is consumed: advance it even when a launch fails so a partially
    // launched round can never make the next poll accept a stale slot.
    mtp_greedy_seq = next_seq;

    bool all_launched = true;
    for (size_t i = 0; i < n_spans; ++i) {
        mtp_greedy_lane & lane = *plan[i].lane;
        if (!all_launched || !lane.launch_fn(plan[i].backend, lane.handle, plan[i].logits,
                plan[i].col_base, plan[i].ncols, next_seq)) {
            all_launched = false;
            continue;
        }
        lane.backend  = plan[i].backend;
        lane.launched = true;
    }
    if (!all_launched) {
        for (auto & lane : mtp_greedy_lanes) {
            lane.launched = false;
        }
        return false;
    }
    mtp_greedy_launched = true;
    return true;
}

// MTP-CHAIN Ph1 / P2-1: samplers were skipped for the fast greedy path but its launch did not run.
// Force the raw-logits readback and neutralize stale backend-sampling rows so CPU sampling never
// reads old data.  Returns true when the caller must read logits back (force_raw_logits).
bool llama_context::mtp_dev_greedy_fallback_arm(ggml_tensor * t_logits, int64_t n_outputs_prev) {
    if (!mtp_greedy_samplers_skipped || mtp_greedy_launched || t_logits == nullptr || n_outputs <= 0) {
        return false;
    }
    if (!mtp_greedy_fallback_warned) {
        mtp_greedy_fallback_warned = true;
        LLAMA_LOG_WARN("%s: MTP-CHAIN Ph1 skipped backend samplers but fast greedy launch was unavailable; "
                       "falling back to raw logits readback\n", __func__);
    }
    if (sampling.sampled.has_data()) {
        for (int64_t r = 0; r < n_outputs && n_outputs_prev + r < (int64_t) sampling.sampled.size; ++r) {
            sampling.sampled.data[n_outputs_prev + r] = LLAMA_TOKEN_NULL;
        }
    }
    for (int64_t r = 0; r < n_outputs; ++r) {
        const size_t idx_row = (size_t) (n_outputs_prev + r);
        if (idx_row < sampling.logits_count.size())     { sampling.logits_count[idx_row]     = 0; }
        if (idx_row < sampling.probs_count.size())      { sampling.probs_count[idx_row]      = 0; }
        if (idx_row < sampling.candidates_count.size()) { sampling.candidates_count[idx_row] = 0; }
    }
    return true;
}

bool llama_context::mtp_dev_greedy_poll(int32_t * out_id, float * out_p_top1) {
    if (!mtp_greedy_launched || mtp_greedy_lanes.empty() || out_id == nullptr || out_p_top1 == nullptr) {
        return false;
    }
    mtp_greedy_launched = false;

    const uint32_t expected_seq = mtp_greedy_seq;

    auto slot_of = [](const mtp_greedy_lane & lane) -> const struct mtp_greedy_host_slot * {
        return static_cast<const struct mtp_greedy_host_slot *>(lane.host_slot);
    };
    auto lane_done = [&](const mtp_greedy_lane & lane) -> bool {
        if (!lane.launched) {
            return true;
        }
        const auto * slot = slot_of(lane);
        return slot != nullptr && slot->seq == expected_seq;
    };
    auto all_done = [&]() -> bool {
        for (const auto & lane : mtp_greedy_lanes) {
            if (!lane_done(lane)) {
                return false;
            }
        }
        return true;
    };

    const auto t_start = std::chrono::steady_clock::now();
    bool kicked = false;
    constexpr int CHECK_EVERY = 2048;
    constexpr auto KICK_AFTER = std::chrono::milliseconds(1);
    constexpr auto SYNC_AFTER = std::chrono::milliseconds(5);
    int iters = 0;
    while (!all_done()) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield");
#endif
        if ((++iters & (CHECK_EVERY - 1)) == 0) {
            const auto elapsed = std::chrono::steady_clock::now() - t_start;
            if (!kicked && elapsed >= KICK_AFTER) {
                kicked = true;
                for (const auto & lane : mtp_greedy_lanes) {
                    if (lane.launched && lane.flush_fn != nullptr && lane.backend != nullptr && lane.handle != nullptr) {
                        lane.flush_fn(lane.backend, lane.handle);
                    }
                }
            }
            if (elapsed >= SYNC_AFTER) {
                break;
            }
        }
    }

    if (!all_done()) {
        // Safety net for unusual driver/WDDM latency spikes (5 ms cap instead of 160 ms spin).
        synchronize();
        if (!all_done()) {
            return false;
        }
    }

    std::atomic_thread_fence(std::memory_order_acquire);

    mtp_greedy_acc results[MTP_GREEDY_MAX_LANES];
    size_t n_results = 0;
    for (const auto & lane : mtp_greedy_lanes) {
        if (!lane.launched) {
            continue;
        }
        const auto * slot = slot_of(lane);
        if (slot == nullptr) {
            return false;
        }
        mtp_greedy_acc a;
        a.max_val = (float) slot->max_val;
        a.best_id = (int32_t) slot->id;
        a.any_bad = (int32_t) slot->any_bad;
        results[n_results++] = a;
    }
    if (n_results == 0 || n_results > MTP_GREEDY_MAX_LANES) {
        return false;
    }
    for (auto & lane : mtp_greedy_lanes) {
        lane.launched = false;
    }
    mtp_greedy_merge_lanes(results, n_results, out_id, out_p_top1);
    return true;
}

bool llama_context::mtp_dev_greedy_fallback_topk(int32_t row, int32_t k, llama_token * out_id, float * out_p_top1) {
    if (out_id == nullptr || out_p_top1 == nullptr || row < 0 || k <= 0) {
        return false;
    }
    synchronize();

    const int32_t n_vocab = (int32_t) model.vocab.n_tokens();
    if (n_vocab <= 0) {
        return false;
    }

    const float * logits_row = nullptr;
    if (gf_res_prev_active != nullptr && gf_res_prev_active->get_logits() != nullptr) {
        ggml_tensor * t_logits = gf_res_prev_active->get_logits();
        if (t_logits->type == GGML_TYPE_F32 && t_logits->ne[0] == n_vocab && row < ggml_nrows(t_logits)) {
            mtp_greedy_fallback_buf.resize((size_t) n_vocab);
            ggml_backend_tensor_get(t_logits, mtp_greedy_fallback_buf.data(),
                    (size_t) row * (size_t) t_logits->nb[1], (size_t) n_vocab * sizeof(float));
            logits_row = mtp_greedy_fallback_buf.data();
        }
    }
    if (logits_row == nullptr) {
        logits_row = get_logits_ith(row);
    }
    if (logits_row == nullptr) {
        return false;
    }

    // Match llama_sampler_greedy_apply exactly (strict lowest token_id on ties; NaN at idx 0 stays 0).
    // Only invoked for NaN/+Inf/-Inf-only fallback when p_min <= 0.0f, so no top-k partial_sort is needed.
    int32_t best_id = 0;
    float   best_l  = logits_row[0];
    for (int32_t j = 1; j < n_vocab; ++j) {
        if (logits_row[j] > best_l) {
            best_l  = logits_row[j];
            best_id = j;
        }
    }

    *out_id     = best_id;
    *out_p_top1 = 1.0f;
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

int32_t llama_context::set_mtp_draft_full(bool full) {
    if (!mtp_draft) {
        return 0;
    }
    // the graph params carry the subset pointer (nullptr when full) and graph reuse compares it, so a flip rebuilds
    // the draft graph once and never replays a graph built for the other head
    mtp_draft_full = full;
    return 1;
}

bool llama_context::mtp_draft_vocab_contains(llama_token id) const {
    if (!mtp_draft || id < 0 || (size_t) id >= mtp_draft->member.size() * 8) {
        return false;
    }
    return (mtp_draft->member[(size_t) id >> 3] & (1u << (id & 7))) != 0;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

// LLAMA_BACKEND_SAMPLER_RESERVE_ONCE=0: reserve the compute buffers again on every set or removal of a backend sampler,
// as before (see set_sampler).  Note upstream's `llama : prune (#30565)` deleted `set_warmup()`/`cparams.warmup`
// in this re-base range; the delivery never read that flag, so it is NOT re-added here (D8's prune class).
static bool backend_sampler_reserve_once() {
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_BACKEND_SAMPLER_RESERVE_ONCE");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && llm_split_mode_is_tensor_like(model.split_mode())) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        // A reserve re-creates the scheduler, which frees and allocates every compute buffer again, so ask for one only
        // when the buffers were not reserved with a backend sampler at least as wide as this one for the sequence.  A
        // chain set again (the server sets a new one for every request), a narrower one, or a removal needs none: the
        // graph is rebuilt anyway (its samplers are part of the reuse check), the output buffers are sized per decode,
        // the allocator grows a buffer if a chain needs more, and only a WIDER chain can exceed the node capacity that
        // graph_max_nodes() froze at the last reserve (ggml_build_forward asserts on it).
        const uint32_t n_nodes = llama_sampler_backend_n_nodes(sampler);
        const auto it = sampling.reserved.find(seq_id);
        if (!backend_sampler_reserve_once() || it == sampling.reserved.end() || it->second < n_nodes) {
            sched_need_reserve = true;
        }

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        // no reserve: the buffers reserved with the sampler are large enough without it
        if (!backend_sampler_reserve_once() && sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);

        return false;
    }

    // no reserve: the buffers reserved with the sampler are large enough without it
    sampling.samplers.erase(seq_id);

    if (!backend_sampler_reserve_once()) {
        sched_need_reserve = true;
    }

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

    // OPEN 2: how much wider than the last settled narrow layout the live work region must be before the
    // compute reserve is dropped and re-reserved.  A material difference only -- the narrow layout varies a
    // little between a 1-token decode and an `n_rs_seq + 1`-token verify pass, and dropping for that would
    // thrash the layout every token.  The real cases are GiBs (a 6.75 GiB wide reserve vs a ~1 GiB narrow
    // one), so 512 MiB is comfortably below anything worth reclaiming.
    static const size_t GGML_DROP_RESERVE_SLACK_BYTES = (size_t) 512 << 20;

llm_graph_result * llama_context::prepare_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret, int lane) {
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    // TODO #42 (OPEN 1): release the wide-prefill compute layout at the prefill -> decode transition so
    // the MoE expert-cache arena can be sized large.  ON by default for every tool now that the
    // movable-boundary slab can reclaim a wide layout later (the boundary move evicts only the arena
    // tables in the chunks the work pool takes), so a server with `-np 4` still benefits whenever fewer
    // streams are active.  `LLAMA_DROP_COMPUTE_BUFFERS=0` is the kill switch.
    // read once: this runs for every ubatch; getenv() is expensive on Windows
    static const int drop_env = [] {
        const char * e = getenv("LLAMA_DROP_COMPUTE_BUFFERS");
        return e != nullptr ? atoi(e) : -1;
    }();
    const bool drop_enabled = drop_env >= 0 ? drop_env != 0 : cparams.drop_compute_buffers;
    // OPEN 2: WHEN to drop.  The compute reserve is created for the WIDEST graph the parameters allow, and
    // the work region holds it until a drop releases it.  The classic condition below only drops after a
    // WIDE pass (`n_tokens_prev > 8`), so a workload that never prefills -- a chat of short prompts -- keeps
    // the full reserve forever, and the MoE arena (sized against that boundary) stays small: measured on
    // `-ub 4096 -c 163860`, arena 32263 MiB with the wide reserve held vs 34645 MiB once it was released.
    //
    // Under the movable-boundary slab a drop is cheap and safe (the layout comes back via a boundary move),
    // so the condition becomes "the live work region is materially wider than the narrow layout we last
    // settled on" -- self-calibrating, no history guess, and it fires on the FIRST narrow pass of a
    // short-prompt workload.  Without a slab the classic wide-pass condition is kept, because there
    // reclaiming the wide layout is exactly what used to abort.
    // The reserve probe below is synthetic: it asks for a `n_verify`-token graph, which is not this pass's
    // shape.  Two things have to agree with it.
    //
    // (1) The sequence count.  A dsv4 cache builds its raw attention from the per-stream index fanout, so its
    // probe has always used a multi-stream shape and must keep doing so: a one-stream reserve left the next
    // real decode reading a one-stream sinfo and aborting in cpy_k.  Every other arch uses the real sequence
    // count, because the 4-D kq mask derives its stream dim from it and must agree with the single-stream
    // query tensor.
    //
    // (2) The memory context (issue #300).  A dsv4 cache sizes its write indices (`k_idxs`) from the
    // context's own write ubatch, so probing `n_verify` tokens against the LIVE context (whose write ubatch
    // is THIS pass) disagreed with `k_cur`; `cpy_k` then took its multi-stream branch with a one-stream
    // `sinfo` and aborted (`GGML_ASSERT(sinfo.n_stream() > 1)`).  Probe those caches against a full-cache
    // context instead: `init_full()` has no write ubatch (its `k_idxs` follows the reserve) and its stream
    // layout is the cache's persistent one, which is `n_seq_max` for dsv4 (whose caches pin unified to
    // false).  That is exactly the shape `sched_reserve()` reserves the widest graph with, so the probe also
    // measures what the run will really issue.
    const bool dsv4_cache = model.arch == LLM_ARCH_DEEPSEEK4 || model.arch == LLM_ARCH_DEEPSEEK41 ||
            (model.arch == LLM_ARCH_DFLASH && model.hparams.dsv4_hc_mult > 0);
    llama_memory_context_ptr dsv4_probe_owned;
    const auto probe_mctx = [&]() -> llama_memory_context_i * {
        if (!dsv4_cache || !memory) {
            return mctx;
        }
        if (!dsv4_probe_owned) {
            dsv4_probe_owned = memory->init_full();
        }
        return dsv4_probe_owned ? dsv4_probe_owned.get() : mctx;
    };
    const auto probe_n_rs_seqs = [&]() -> uint32_t {
        return std::max<uint32_t>(1, dsv4_cache ? cparams.n_seq_max : ubatch.n_seqs_unq);
    };
    bool drop_now = false;
    // The work region actually observed before the drop.  The reference must be at least this: the narrow
    // layout varies with the graph (the MTP decode/verify graph is wider than the `n_rs_seq + 1` reserve the
    // drop re-creates), and recording only the post-reserve size made every following pass look
    // "materially wider" -- one drop per decode step, each evicting the band from the arena.
    size_t drop_observed = 0;
    if (drop_enabled && sched && ubatch.n_tokens <= 8 && n_tokens_prev > 0 &&
            !model.moe_host_expert_bytes.empty() && cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        bool any_slab = false;
        for (const auto & kv : model.moe_host_expert_bytes) {
            const size_t cur = ggml_backend_dev_slab_work_size(kv.first);
            if (cur == 0) {
                continue;   // this device has no slab to reclaim the wide layout with
            }
            any_slab = true;
            drop_observed = std::max(drop_observed, cur);
            const auto it = slab_narrow_boundary.find(kv.first);
            const size_t was = it == slab_narrow_boundary.end() ? 0 : it->second;
            // A material difference only: the narrow layout varies a little between a 1-token and a
            // `n_rs_seq + 1`-token verify pass, and dropping for that would thrash the layout every token.
            // A wide -> narrow transition ALWAYS drops.  `slab_narrow_boundary` is recorded as
            // `max(re-reserved narrow, drop_observed)`, and at a prefill -> decode transition
            // `drop_observed` is the WIDE prefill region, so an equally-wide SECOND prefill would compare
            // equal and never release the wide layout or re-arm the arena (r85 regression: the second
            // request keeps the wide work buffer and a small arena, decode ~half speed).
            if (n_tokens_prev > 8 || cur >= was + (size_t) GGML_DROP_RESERVE_SLACK_BYTES) {
                drop_now = true;
                break;
            }
        }
        if (!any_slab) {
            drop_now = n_tokens_prev > 8;
        }
    }

    // wip/slab-ring-region (early narrow floor): the ring is one meta-unit with the WIDE (prefill) work
    // view, and the slab can only place it once the always-resident NARROW (decode/verify) floor is pinned.
    // That used to happen only inside the `drop_now` block below (the prefill -> decode transition), so
    // the FIRST prefill -- exactly the pass the ring exists for -- ran with `stage_region == 0` and fell
    // back to a raw cudaMalloc bounded by the slab's optional-allocation cap (measured: the 70K-token
    // IQ4_NL prefill runs `WORK_ALLOC ... narrow_floor=0.0 ring=0.0`, and the ring is only carved
    // afterwards).  Measure the narrow layout once with a size-only reserve and pin the floor BEFORE the
    // first wide view is placed, so the ring is carved for that prefill too.  The size-only reserve is
    // the same probe the `drop_now` path already uses (`split_only`, no allocation).
    if (!slab_narrow_pinned && !model.moe_host_expert_bytes.empty() &&
            cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        slab_narrow_pinned = true;
        const uint32_t n_rs_seqs = probe_n_rs_seqs();
        size_t narrow_sizes[16] = {0};
        // TODO #96: reserve the width the run will actually issue, not the unclamped safety bound
        const uint32_t n_verify = verify_batch_width();
        if (graph_reserve(n_verify, n_rs_seqs, n_verify, probe_mctx(), /*split_only=*/true,
                          narrow_sizes, kq_mask_packed_reachable()) != nullptr) {
            size_t narrow_bytes = 0;
            for (int i = 0; i < 16; i++) {
                if (narrow_sizes[i] > narrow_bytes) {
                    narrow_bytes = narrow_sizes[i];
                }
            }
            if (narrow_bytes > 0) {
                for (const auto & kv : model.moe_host_expert_bytes) {
                    ggml_backend_dev_slab_narrow_floor(kv.first, narrow_bytes);
                }
                for (size_t d = 0; d < model.devices.size(); ++d) {
                    if (!model.devices[d].is_meta) {
                        ggml_backend_dev_slab_narrow_floor(model.devices[d].dev, narrow_bytes);
                    }
                }
            }
        }
    }

    // wip/slab-ring-region: the H2D staging transport is one meta-unit with the WIDE (prefill) compute layout.
    // It is armed for a wide pass (>= the staging gate floor, 64 tokens) and disarmed for a narrow one, so
    // a decode-only stretch returns its hole to the arena.  This runs BEFORE the drop's cache re-arm, so a
    // post-prefill re-arm sizes against the FULL (disarmed) arena instead of the ring-reduced one.  It does
    // NOT piggyback on the compute-buffer drop: the drop only fires when the work boundary actually grew,
    // while the ring is used on every wide pass.  `stage_set` is a no-op when the state already matches.
    // halo-hybrid: lane-0 state.  These two blocks drop / re-reserve `sched` (lane 0) and refresh the
    // context's lane-0 expectations, so they must not run again for the lane-1 ubatch that the pair path
    // prepares right after this one -- re-running the narrow->wide drop there releases lane 0's
    // allocation AFTER it was prepared, and the pair then asserts (sched_a->is_alloc).
    if (lane == 0 && !model.moe_host_expert_bytes.empty() && cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        const bool ring_arm = ubatch.n_tokens >= 64;
        // wip/slab-ring-region (issue #164): the narrow -> wide drop below exists only to force the wide
        // view to re-place ABOVE a carved stage region so the ring arms.  When the slab carved no hole
        // (`stage_region == 0`; e.g. the requested hole does not fit under `mapped`), the drop has nothing
        // to arm and merely churns the compute layout -- measured ~13-16 % decode on a pinned-host-expert
        // MoE config, where the replayed HIP graph lost its replay benefit.  Only drop when a hole exists.
        bool ring_carved = false;
        for (const auto & kv : model.moe_host_expert_bytes) {
            ggml_backend_dev_slab_stage_set(kv.first, ring_arm);
            ring_carved = ring_carved || ggml_backend_dev_slab_stage_region(kv.first) > 0;
        }
        for (size_t d = 0; d < model.devices.size(); ++d) {
            if (!model.devices[d].is_meta) {
                ggml_backend_dev_slab_stage_set(model.devices[d].dev, ring_arm);
                ring_carved = ring_carved || ggml_backend_dev_slab_stage_region(model.devices[d].dev) > 0;
            }
        }
        // wip/slab-ring-region (prefill arming): the WIDE (prefill) view is what places the ring -- the
        // slab arms it when `boundary >= narrow_floor + stage_region` -- but the scheduler REUSES the
        // previous compute buffer whenever the new layout fits, and for these models the prefill and the
        // narrow (decode/verify) layout are the same size.  A prefill that follows a decode therefore
        // reused the narrow buffer at base 0, never re-placed a wide view, and the carved ring stayed
        // unarmed (`ring_slot_capacity() == 0`) -- the H2D staging fell back to a capped cudaMalloc and
        // the prefill streamed.  Release the narrow layout on a narrow -> wide transition so the prefill
        // re-reserves above the ring (`stage_set` has already marked the request wide).  Symmetric with the
        // `drop_now` wide -> narrow transition below; consecutive prefill ubatches (`n_tokens_prev >= 64`)
        // keep the wide buffer.
        if (ring_carved && ring_arm && n_tokens_prev < 64) {
            ggml_backend_sched_drop_buffers(sched.get());
        }
    }
    // --bimodal: enter the complete-layer prefill arena layout AFTER the narrow -> wide
    // compute-buffer drop above and BEFORE graph build/split, so the split is planned against the new
    // identity tables and the wide work region is reserved (the complete layers are packed above the
    // recorded wide band + wide-aux margin).  `moe_cache_rearm` leaves the mode at the prefill drop.
    if (bimodal_enter_pending && lane == 0 && ubatch.n_tokens > 1) {
        bimodal_enter_pending = false;
        for (const auto & kv : model.moe_host_expert_bytes) {
            (void) ggml_backend_dev_moe_cache_bimodal_enter(kv.first);
        }
        for (size_t d = 0; d < model.devices.size(); ++d) {
            if (!model.devices[d].is_meta) {
                (void) ggml_backend_dev_moe_cache_bimodal_enter(model.devices[d].dev);
            }
        }
    }
    if (drop_now && lane == 0) {
        ggml_backend_sched_drop_buffers(sched.get());
        // re-reserve the widest post-prefill (verify) layout so the first decode graphs fit.
        // The reserve must use the CURRENT ubatch's sequence count, not a fixed 1: the memory context
        // (`mctx`) spans this ubatch's streams, and `build_attn_mha`/`ggml_flash_attn_ext` require the
        // query and the cache to agree on the stream dim (`q->ne[3] == k->ne[3]`).  A hard-coded 1
        // against a multi-sequence batch took `q->ne[2]/n_stream` to zero and aborted (issue #48).
        // A dsv4 cache is probed against the full-cache context instead -- see `probe_mctx()` above.
        const uint32_t n_rs_seqs = probe_n_rs_seqs();
        // wip/slab-ring-region: measure the narrow (decode/verify) layout BEFORE allocating it, so the slab
        // can pin its narrow floor AHEAD of the cache's deferred sizing (which runs later in this same pass).
        // `split_only` + a `sizes` array is a size-only reserve (no allocation); the real reserve follows.
        // TODO #96: the width is the band-limited one (`verify_batch_width`), so a live arena reserves for
        // the clamped draft while the rollback bound (`n_rs_seq + 1`) stays the unclamped one.
        const uint32_t n_verify = verify_batch_width();
        {
            size_t narrow_sizes[16] = {0};
            if (graph_reserve(n_verify, n_rs_seqs, n_verify, probe_mctx(), /*split_only=*/true,
                              narrow_sizes, kq_mask_packed_reachable()) != nullptr) {
                size_t narrow_bytes = 0;
                for (int i = 0; i < 16; i++) {
                    if (narrow_sizes[i] > narrow_bytes) {
                        narrow_bytes = narrow_sizes[i];
                    }
                }
                if (narrow_bytes > 0) {
                    for (const auto & kv : model.moe_host_expert_bytes) {
                        ggml_backend_dev_slab_narrow_floor(kv.first, narrow_bytes);
                    }
                    for (size_t d = 0; d < model.devices.size(); ++d) {
                        if (!model.devices[d].is_meta) {
                            ggml_backend_dev_slab_narrow_floor(model.devices[d].dev, narrow_bytes);
                        }
                    }
                }
            }
        }
        const bool narrow_ok = graph_reserve(n_verify, n_rs_seqs, n_verify, probe_mctx(), false) != nullptr;
        if (!narrow_ok) {
            LLAMA_LOG_WARN("%s: failed to re-reserve the post-prefill compute layout; a later"
                    " growth may not fit next to the MoE expert cache arena\n", __func__);
        } else if (!model.no_alloc()) {
            // `~llama_context` compares the CURRENT sched buffer sizes against `backend_buf_exp_size`,
            // which `sched_reserve()` captured for the WIDEST layout.  The drop legitimately narrows the
            // buffers, so refresh the expectation to the layout this workload settled on -- otherwise
            // every dropped run reports a healthy buffer as a mismatch.  (The field's only other reader is
            // the no-alloc memory accounting, which this branch skips.)
            size_t narrow_bytes = 0;
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
                if (backend_buf_exp_size[i] > narrow_bytes) {
                    narrow_bytes = backend_buf_exp_size[i];
                }
            }
            // wip/slab-ring-region: pin the narrow (decode/verify) work floor so the slab places the H2D
            // staging ring just above it (and reclaims it with the wide view on a decode stretch).
            if (narrow_bytes > 0) {
                for (const auto & kv : model.moe_host_expert_bytes) {
                    ggml_backend_dev_slab_narrow_floor(kv.first, narrow_bytes);
                }
                for (size_t d = 0; d < model.devices.size(); ++d) {
                    if (!model.devices[d].is_meta) {
                        ggml_backend_dev_slab_narrow_floor(model.devices[d].dev, narrow_bytes);
                    }
                }
            }
        }
        // Record the work region's size AFTER the narrow re-reserve: that is the steady state this workload
        // settled on, and the value the next pass is compared against.  Take the MAX with the region
        // actually observed before the drop, because the re-reserve here is not the widest narrow graph
        // (`n_rs_seq + 1` vs the MTP decode/verify layout).
        for (const auto & kv : model.moe_host_expert_bytes) {
            const size_t cur = ggml_backend_dev_slab_work_size(kv.first);
            const size_t settled = std::max(cur, drop_observed);
            if (settled > 0) {
                slab_narrow_boundary[kv.first] = settled;
            }
        }
        // OPEN 2 (TODO #42): re-arm the MoE expert-cache arena with the VRAM the wide layout just
        // released.  The arena was culled to make room for the wide compute buffer; the surviving tables
        // were never freed and the cache is merely bypassed while any table is down (the
        // wholesale-fallback invariant), so re-allocating the stood-down tables restores the cache WITH
        // its residents -- not cold -- for the decode that follows.  Idempotent: the first call does the
        // work, the rest are no-ops.  The narrow layout is reserved first, so the arena takes only what is
        // left free.
        for (const auto & kv : model.moe_host_expert_bytes) {
            (void) ggml_backend_dev_moe_cache_rearm(kv.first);
        }
        for (size_t d = 0; d < model.devices.size(); ++d) {
            if (!model.devices[d].is_meta) {
                (void) ggml_backend_dev_moe_cache_rearm(model.devices[d].dev);
            }
        }
        // Extra arena reserve.  DEFAULT 0: the compute-buffer margin covers the small post-drop growth
        // and the layer-uniform re-size absorbs arena fragmentation, so holding VRAM out only costs
        // arena.  `LLAMA_DROP_EXTRA_RESERVE_MIB=N` raises it (per device) for A/B.
        const char * extra_mib_env = getenv("LLAMA_DROP_EXTRA_RESERVE_MIB");
        const int64_t extra_mib = extra_mib_env != nullptr ? atoll(extra_mib_env) : 0;
        if (extra_mib > 0) {
            // Under -sm tensor the scheduler's backends are Meta wrappers, so set the reserve on the
            // model's real (host-expert-owning) devices, which own the MoE expert cache.
            const size_t extra_bytes = (size_t) extra_mib * 1024 * 1024;
            for (const auto & kv : model.moe_host_expert_bytes) {
                ggml_backend_dev_moe_cache_set_reserve(kv.first, extra_bytes);
            }
            for (size_t d = 0; d < model.devices.size(); ++d) {
                if (!model.devices[d].is_meta) {
                    ggml_backend_dev_moe_cache_set_reserve(model.devices[d].dev, extra_bytes);
                }
            }
        }
    }

    const bool alt = (lane == 0) ? sched_alt_for(ubatch) : false;
    sched_alt_select(alt);

    // Select the arena and scheduler of this ubatch.  A lane-1 prefill keeps its own scheduler/graph
    // result; lane 0 uses the topology-keyed arenas, whose per-arena child scheduler is enabled only
    // when the context does not already run a second scheduler (draft alt / two-lane / pipeline / tensor).
    llm_graph_result * res = nullptr;
    ggml_backend_sched_t sched_ub = lane_sched(lane);
    llm_graph_result * & act = (lane == 0) ? gf_res_prev_active : gf_res_prev_active_lane;
    bool on_main = true;
    gf_res_arena * arena_ptr = nullptr;
    if (lane == 0) {
        const auto sel_params = graph_params(nullptr, ubatch, mctx, gtype, lane);
        auto & arena = get_gf_res_prev(sel_params);
        arena_ptr = &arena;
        on_main = !gf_res_scheds || !sampling.samplers.empty() || ubatch.n_tokens >= cparams.n_ubatch;
        if (!on_main && !arena.sched) {
            // graph_max_nodes() is an upper bound that is much larger than most graphs, and each scheduler allocates
            // host memory for its size. Start from the size of the reserved graph, the scheduler grows if a graph
            // does not fit.
            const size_t n_nodes = std::min<size_t>(graph_max_nodes(),
                    std::max(1024, 2*ggml_graph_n_nodes(gf_res_reserve->get_gf())));
            arena.sched.reset(ggml_backend_sched_new_child(sched.get(),
                    backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), n_nodes, false, cparams.op_offload));
            ggml_backend_sched_set_copy_callback(arena.sched.get(), sched_copy_experts, this);
            ggml_backend_sched_set_realloc_callback(arena.sched.get(), sched_graph_realloc, this);
        }
        res = arena.res.get();
        sched_ub = on_main ? sched.get() : arena.sched.get();
    } else {
        res = lane_res(lane);
    }
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, its full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype, lane, sched_ub);

    // Under pipeline parallelism (-sm layer, n_copies = 4), reusing the previous graph keeps
    // sched->cur_copy pinned to one slot and forces the full ggml_backend_sched_synchronize()
    // below, serializing all pipeline stages.  Because kv-cache bucketing keeps n_kv constant
    // across many consecutive prefill ubatches, can_reuse() fires during long prefills and
    // cuts multi-GPU prefill throughput in half (slower than 1 GPU).  Skip graph reuse for
    // wide prefill ubatches (> 65 tokens, strictly above HIP graph capture and n-gram/MTP
    // verify batches) so alloc_graph rotates cur_copy across slots and overlaps stages, while
    // keeping full graph reuse + HIP graph replay intact for decode and verify.
    // LLAMA_PIPELINE_PREFILL_REUSE=1 restores the previous behavior for A/B testing.
    static const bool pipeline_prefill_reuse = [] {
        const char * e = getenv("LLAMA_PIPELINE_PREFILL_REUSE");
        return e != nullptr && atoi(e) != 0;
    }();
    const bool skip_reuse_for_pipeline =
        cparams.pipeline_parallel && ubatch.n_tokens > 65 && !pipeline_prefill_reuse;

    // the graph is no longer allocated if a context that shares the compute buffers reallocated them
    const bool allocated = (lane == 0)
        ? (arena_ptr->allocated && arena_ptr->on_main == on_main && arena_ptr->sched_owner == sched.get() &&
           (!on_main || gf_res_prev_active == res))
        : (act == res);
    if (!graph_reuse_disable && !skip_reuse_for_pipeline && allocated && res->can_reuse(gparams) && ggml_backend_sched_can_reuse(sched_ub)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        // Kept against upstream 62d6c8cb3's removal (DECISIONS.md D103 sub-question 2): the delivery's CUDA
        // `set_tensor_async` is the async-input ring, which orders the upload against the NEXT graph, never
        // against the previous compute's reads of the destination -- so the destination side still needs this.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched_ub);
        }

        n_reused++;
    } else {
        if (lane == 0) {
            arena_ptr->allocated = false;
            if (on_main) {
                gf_res_prev_active = nullptr;
            }
        } else {
            act = nullptr;
        }
        res->reset();

        ggml_backend_sched_reset(sched_ub);
        ggml_backend_sched_set_eval_callback(sched_ub, cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        try {
            gf = model.build_graph(gparams);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: failed to build graph: %s\n", __func__, err.what());
            gf = nullptr;
        }

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        // wip/moe-verify-fusions (narrow-2): route the MTP draft context's compute allocation to the
        // slab's pinned narrow-2 region (the reserve-time toggle in `graph_reserve` does not cover the
        // first `alloc_graph`).  A draft that shares its parent's compute buffers uses the shared pool
        // instead, so it needs neither narrow-2 nor the plain bypass for its alt scheduler (issue #560).
        const bool is_draft = cparams.ctx_other != nullptr && !sched_child;
        if (is_draft) {
            for (const auto & d : model.devices) {
                ggml_backend_dev_slab_compute_narrow2(d.dev, true);
                // the second scheduler's small buffer is never served by the slab (narrow-2 holds one view)
                ggml_backend_dev_slab_compute_plain(d.dev, sched_alt_in_use);
            }
        }
        const bool alloc_ok = ggml_backend_sched_alloc_graph(sched_ub, gf);
        if (is_draft) {
            for (const auto & d : model.devices) {
                ggml_backend_dev_slab_compute_narrow2(d.dev, false);
                ggml_backend_dev_slab_compute_plain(d.dev, false);
            }
        }
        if (!alloc_ok) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            // a failed allocation can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
            if (moe_cache) {
                moe_cache->borrow_invalidate();
            }
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        if (lane == 0) {
            arena_ptr->allocated = true;
            arena_ptr->on_main = on_main;
            arena_ptr->sched_owner = sched.get();
            if (on_main) {
                gf_res_prev_active = res;
            }
        } else {
            act = res;
        }
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // halo-hybrid: two-lane prefill uses stream-ordered host input copies. The previous pair (or single
        // graph) on the shared backends may still be reading this lane's host inputs, so drain before rewriting
        // them (ggml_backend_sched_synchronize covers every backend the lane shares).
        if (sched_lane) {
            ggml_backend_sched_synchronize(sched_ub);
        }

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        // the previous graph may still read the device input
        if (ubatch.has_embd() && cparams.embeddings_input_dev) {
            ggml_backend_sched_synchronize(sched_ub);
        }
        try {
            res->set_inputs(&ubatch);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: failed to set graph inputs: %s\n", __func__, err.what());
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    gf_res_last = nullptr;

    // halo-hybrid: the single-lane path. The two-lane pair path prepares its two consecutive ubatches on the two
    // lanes (prepare_ubatch) and computes them together with graph_compute_pair.
    auto * res = prepare_ubatch(ubatch, gtype, mctx, ret, 0);
    if (!res) {
        return nullptr;
    }

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1, res->get_sched());
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    n_tokens_prev = ubatch.n_tokens;
    ret = GGML_STATUS_SUCCESS;

    gf_res_last = res;

    return res;
}

//
// DFly2: a draft context without a KV cache of its own, its block attends to rows of the target's MLA cache
//

// the MLA cache of an HY4 Flash context
static llama_kv_cache * dfly_kv(const llama_context * target) {
    return static_cast<llama_kv_cache_dsa_iswa *>(target->get_memory())->get_dsa()->get_mla();
}

void llama_context::dfly_init(llama_context * target) {
    if (target == nullptr) {
        throw std::runtime_error("DFly2 requires ctx_other to be set (this warning is normal during memory fitting)");
    }
    if (target->model.arch != LLM_ARCH_HY_V4_FLASH || !dynamic_cast<llama_kv_cache_dsa_iswa *>(target->get_memory())) {
        throw std::runtime_error("DFly2 requires a paired HY4 Flash target with a DSA cache");
    }
    if (!target->cparams.causal_attn) {
        throw std::runtime_error("DFly2 requires causal attention");
    }

    const auto & hp    = target->model.hparams;
    const auto & draft = model.hparams;

    // the draft was trained on the cells that the target's indexer selects
    if (hp.n_embd != draft.n_embd || hp.n_lora_kv != draft.n_lora_kv || hp.n_rot() != draft.n_rot() ||
        hp.indexer_top_k != draft.indexer_top_k || hp.indexer_kpool == 0 || hp.indexer_top_k % hp.indexer_kpool != 0 ||
        !hp.indexer_kpool_select_tail || hp.rope_freq_base_train != draft.rope_freq_base_train ||
        (hp.use_mrope() && hp.rope_sections != draft.rope_sections)) {
        throw std::runtime_error("incompatible HY4 Flash DFly2 target geometry");
    }

    // Only the mask ID comes from the draft. All other IDs and both matrices belong to the target.
    const auto & vocab     = model.vocab;
    const auto & vocab_tgt = target->model.vocab;
    const llama_token mask = vocab.token_mask();
    if (vocab_tgt.n_tokens() != vocab.n_tokens() || vocab_tgt.get_type() != vocab.get_type() ||
        vocab_tgt.get_token_data(mask).text != vocab.get_token_data(mask).text) {
        throw std::runtime_error("incompatible DFly2 target vocabulary or mask token");
    }

    if (target->n_dfly > 0 && target->cparams.dfly_layers != model.target_layer_ids) {
        throw std::runtime_error("the target already has a DFly2 draft that reads other layers");
    }

    auto inputs = std::make_unique<llama_dfly_inputs>();
    inputs->cparams_tgt = &target->cparams;
    const auto k_rot = dfly_kv(target)->get_k_rot();
    for (int il : model.target_layer_ids) {
        if ((uint32_t) il >= hp.n_layer() || !hp.is_indexer_full(il) || hp.is_swa(il)) {
            throw std::runtime_error("DFly2 requires sparse target layers");
        }
        auto * k = dfly_kv(target)->get_k_storage(il);
        if (!k || k->ne[0] != hp.n_lora_kv + hp.n_rot() || !ggml_is_matrix(k) || !ggml_is_contiguous(k)) {
            throw std::runtime_error("DFly2 requires contiguous MLA keys");
        }
        if (target->model.get_rope_params(target->cparams, il).n_rot != (int32_t) draft.n_rot()) {
            throw std::runtime_error("DFly2 requires matching rotary dimensions on every target layer");
        }
        inputs->keys.push_back(k);
        inputs->k_rot.push_back(k_rot[il]);
    }

    dfly_inputs = std::move(inputs);
}

void llama_context::dfly_capture(const llama_ubatch & ubatch, const llm_graph_result & res) {
    auto * h = res.t_h_nextn;
    GGML_ASSERT(h && h->type == GGML_TYPE_F32 && h->ne[0] == model.hparams.n_embd);

    // the hidden rows are indexed by token when the graph does not mask them
    const bool      by_token = h->ne[1] == ubatch.n_tokens;
    const llama_pos top_k    = model.hparams.indexer_top_k;

    // the outputs of the ubatch share one host copy
    auto rows = std::make_shared<dfly_rows>();

    std::vector<int64_t> idx_h; // hidden row of each output
    bool sparse = false;
    for (uint32_t t = 0; t < ubatch.n_tokens; ++t) {
        if (!ubatch.output[t]) {
            continue;
        }
        const int64_t i = idx_h.size();
        // a sequence of at most top_k cells is visible in full
        const bool selected = ubatch.pos[t] >= top_k;
        sparse = sparse || selected;
        for (int j = 0; j < ubatch.n_seq_id[t]; ++j) {
            dfly_outputs[ubatch.seq_id[t][j]][ubatch.pos[t]] = { rows, i, selected };
        }
        idx_h.push_back(by_token ? t : i);
    }
    const int64_t n_out = idx_h.size();
    if (n_out == 0) {
        return;
    }

    auto read = [&](ggml_tensor * src, void * dst, int64_t i0, int64_t n) {
        GGML_ASSERT(i0 + n <= src->ne[1]);
        auto * backend = ggml_backend_sched_get_tensor_backend(res.get_sched(), src);
        ggml_backend_tensor_get_async(backend, src, dst, i0*src->nb[1], n*src->nb[1]);
    };

    // one read per run of adjacent rows, a verified block is a single run
    rows->hidden.resize(n_out*h->ne[0]);
    for (int64_t i0 = 0, i1 = 0; i0 < n_out; i0 = i1) {
        for (i1 = i0 + 1; i1 < n_out && idx_h[i1] == idx_h[i1 - 1] + 1; ++i1) {
        }
        read(h, rows->hidden.data() + i0*h->ne[0], idx_h[i0], i1 - i0);
    }

    if (sparse) {
        rows->cells.resize(cparams.dfly_layers.size());
        for (size_t i = 0; i < cparams.dfly_layers.size(); ++i) {
            auto it = res.t_dfly_cells.find(cparams.dfly_layers[i]);
            if (it != res.t_dfly_cells.end() && it->second->ne[0] == top_k) {
                rows->cells[i].resize(n_out*top_k);
                read(it->second, rows->cells[i].data(), 0, n_out);
            }
        }
    }
}

bool llama_context::dfly_take(llama_seq_id seq_id, llama_pos pos, llama_dfly_inputs::row & row) {
    auto seq = dfly_outputs.find(seq_id);
    if (seq == dfly_outputs.end()) {
        return false;
    }
    // the other rows belong to rejected tokens
    const auto outputs = std::move(seq->second);
    dfly_outputs.erase(seq);

    auto it = outputs.find(pos - 1);
    if (it == outputs.end()) {
        return false;
    }
    const auto & out = it->second;

    const auto * kv = dfly_kv(this);
    const auto & cells   = kv->get_cells(seq_id);
    const auto & ordered = cells.seq_pos_get(seq_id);
    if (ordered.empty() || ordered.rbegin()->first != pos - 1) {
        return false;
    }

    const size_t n_embd  = model.hparams.n_embd;
    const size_t top_k   = model.hparams.indexer_top_k;
    const size_t kpool   = model.hparams.indexer_kpool;
    const size_t n_layer = cparams.dfly_layers.size();

    const auto hidden = out.rows->hidden.begin() + out.i*n_embd;
    row.hidden.assign(hidden, hidden + n_embd);
    row.cells.assign(n_layer, {});

    if (ordered.size() <= top_k) {
        auto & all = row.cells[0];
        for (const auto & cell : ordered) {
            all.push_back(cell.second);
        }
        std::fill(row.cells.begin() + 1, row.cells.end(), all);
        return true;
    }
    if (!out.selected) {
        return false;
    }

    // The last pool repeats the boundary cell in its unused slots.
    const size_t n_sel = top_k - kpool + (ordered.size() - 1)%kpool + 1;
    for (size_t i = 0; i < n_layer; ++i) {
        const auto & src = out.rows->cells[i];
        if (src.size() < (out.i + 1)*top_k) {
            return false;
        }
        const auto first = src.begin() + out.i*top_k;
        row.cells[i].assign(first, first + n_sel);
        for (int32_t cell : row.cells[i]) {
            if ((uint32_t) cell >= kv->get_size() || cells.is_empty(cell) ||
                    !cells.seq_has(cell, seq_id) || cells.pos_get(cell) >= pos) {
                return false;
            }
        }
    }
    return true;
}

bool llama_context::dfly_draft(std::vector<llama_dfly_request> & requests, int32_t n_draft) {
    if (!dfly_inputs || n_draft <= 0 || (uint32_t) n_draft >= model.hparams.dflash_block_size) {
        return false;
    }
    auto * target = cparams.ctx_other;
    target->synchronize();
    dfly_inputs->n_draft = n_draft;
    llama_batch_ext batch(this);
    std::vector<llama_dfly_request *> active;
    auto run = [&]() {
        const int status = encode(batch);
        dfly_inputs->rows.clear();
        // gf_res_last is the graph result of the last computed ubatch on any scheduler (the delivery's
        // alt-scheduler seam runs this draft graph on the second scheduler; the upstream arenas also
        // track a child-scheduler result), so it carries this draft graph's outputs either way.
        llm_graph_result * dfly_res = gf_res_last;
        if (!dfly_res || !dfly_res->t_dfly_tokens || !dfly_res->t_dfly_conf) {
            dfly_res = gf_res_prev_active;
        }
        if (!dfly_res || !dfly_res->t_dfly_tokens || !dfly_res->t_dfly_conf) {
            dfly_res = gf_res_prev_active_alt;
        }
        if (status != 0 || !dfly_res || !dfly_res->t_dfly_tokens || !dfly_res->t_dfly_conf) {
            return false;
        }
        synchronize();
        const size_t n = active.size();
        std::vector<llama_token> ids(n*n_draft);
        std::vector<float> confidence(n*n_draft);
        ggml_backend_tensor_get(dfly_res->t_dfly_tokens, ids.data(), 0, ids.size()*sizeof(llama_token));
        ggml_backend_tensor_get(dfly_res->t_dfly_conf, confidence.data(), 0, confidence.size()*sizeof(float));
        for (size_t s = 0; s < n; ++s) {
            for (int j = 0; j < n_draft; ++j) {
                active[s]->tokens.push_back(ids[j*n + s]);
                active[s]->confidence.push_back(confidence[j*n + s]);
            }
        }
        batch.clear();
        active.clear();
        return true;
    };

    for (auto & r : requests) {
        r.tokens.clear();
        r.confidence.clear();
        if (r.seq_id < 0 || (uint32_t) r.seq_id >= n_seq_max() || (uint32_t) r.seq_id >= target->n_seq_max() ||
            r.pos <= 0 || r.pos > INT32_MAX - n_draft || r.anchor < 0 || (uint32_t) r.anchor >= model.vocab.n_tokens()) {
            continue;
        }
        llama_dfly_inputs::row row;
        if (!target->dfly_take(r.seq_id, r.pos, row)) {
            continue;
        }
        const int idx = llama_batch_ext_add_token(&batch, r.seq_id, r.anchor);
        if (idx < 0 || !batch.set_token_pos(idx, &r.pos) || !batch.set_output(idx, true)) {
            dfly_inputs->rows.clear();
            return false;
        }
        dfly_inputs->rows.emplace_back(std::move(row));
        active.push_back(&r);
        if (active.size() == n_ubatch() && !run()) {
            return false;
        }
    }
    return active.empty() || run();
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    // the draft context's second scheduler is swapped into `sched` only while this call runs
    struct sched_alt_restore {
        llama_context * ctx;
        ~sched_alt_restore() { ctx->sched_alt_select(false); }
    } sched_alt_restore_ { this };

    if (dfly_inputs && dfly_inputs->rows.empty()) {
        LLAMA_LOG_ERROR("%s: DFly2 requires llama_dfly_draft()\n", __func__);
        return -1;
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    if (!cparams.embeddings_input_dev && batch_inp.has_device_embd()) {
        cparams.embeddings_input_dev = true;
        sched_need_reserve = true;
    }

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(res->get_sched(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span, res->get_sched());
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(res->get_sched(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings.  The row width is the GRAPH TENSOR's (`t_embd->ne[0]`), never
                    // `n_embd_out()`: that is the model's declared OUTPUT width, and a model whose graph embeds
                    // at `n_embd` (qwen4exp/hc: `dsv4_hc_mult` x `n_embd` = 10 240 vs 2 560) has the two differ,
                    // so asking `n_embd_out()` per row read 4 tensor rows as one and tripped ggml's out-of-bounds
                    // check at `n_outputs > 1` (TODO #394).  A model whose tensor really is `n_embd_out` wide
                    // reads the same bytes as before.
                    GGML_ASSERT(embd.data != nullptr);
                    const int64_t n_embd_row = t_embd->ne[0];
                    embd_row = (size_t) n_embd_row;

                    GGML_ASSERT(n_outputs*n_embd_row <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_row*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // the pooled row width is the TENSOR's own: `n_embd_out()` where the graph really pools
                        // at the output dimension (e.g. qwen3vl), `n_embd` where it pools the `n_embd`-wide
                        // hidden (qwen4exp) -- see TODO #394
                        const int64_t n_embd_row = t_embd->ne[0];
                        embd_row = (size_t) n_embd_row;
                        embd_seq_out[seq_id].resize(n_embd_row);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_row*seq_idx)*sizeof(float), n_embd_row*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(res->get_sched(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_nextn();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if ((model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

// LLAMA_MTP_TAIL_READBACK=0: disable the prompt-tail readback skip on both halves (this ubatch's nextn copy and
// the MTP hook's early return, which is what stops llama_get_embeddings_nextn() from draining the backends).
static bool nextn_tail_readback_skip_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_MTP_TAIL_READBACK");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// LLAMA_QWEN4EXP_MTP_SKIP_TAIL2=1 (default ON; =0 restores legacy): skip the unused second full-row last-layer
// tail during MTP prefill for ubatches whose every row lies strictly below its sequence's embd_nextn_from
// threshold (so neither host readback nor h_nextn_dev is consumed by draft-mtp).
static bool qwen4exp_mtp_skip_tail2_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_QWEN4EXP_MTP_SKIP_TAIL2");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// set_embeddings_nextn_from: true when every row in an unmasked ubatch is a non-vision token strictly below its
// sequence's threshold, so neither draft-mtp ingestion nor pending_h will ever read any h_nextn row of this
// ubatch.  Embedding (vision) rows never qualify: under M-RoPE the text after an image resumes at a jumped
// section-0 position, so the last image row can be the h(p - 1) of an ingested row.
static bool ubatch_nextn_rows_unneeded(const llama_ubatch & ub, const llama_pos * embd_nextn_from) {
    if (ub.n_tokens == 0 || ub.pos == nullptr || ub.n_seq_id == nullptr || ub.seq_id == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        if (ub.type ? ub.type[i] != 0 : ub.token == nullptr) {
            return false;
        }
        if (ub.n_seq_id[i] <= 0) {
            return false;
        }
        for (int32_t j = 0; j < ub.n_seq_id[i]; ++j) {
            const llama_seq_id s = ub.seq_id[i][j];
            if (s < 0 || s >= LLAMA_MAX_SEQ || ub.pos[i] >= embd_nextn_from[s]) {
                return false;
            }
        }
    }
    return true;
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    // the draft context's second scheduler is swapped into `sched` only while this call runs
    struct sched_alt_restore {
        llama_context * ctx;
        ~sched_alt_restore() { ctx->sched_alt_select(false); }
    } sched_alt_restore_ { this };

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !(h_nextn_draft_active ? (h_nextn_draft_dev != nullptr) : supports_state_row())) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    bool use_mtp_dev_greedy = mtp_dev_greedy_active && !mtp_greedy_lanes.empty();
    if (use_mtp_dev_greedy) {
        size_t n_out_inp = 0;
        for (const auto & tok : batch_inp.tokens) {
            n_out_inp += (output_all || tok.output) ? 1 : 0;
        }
        use_mtp_dev_greedy = (n_out_inp == 1);
    }
    mtp_greedy_launched         = false;
    mtp_greedy_samplers_skipped = use_mtp_dev_greedy;
    const bool has_samplers     = !sampling.samplers.empty() && !use_mtp_dev_greedy;

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!cparams.embeddings_input_dev && batch_inp.has_device_embd()) {
        cparams.embeddings_input_dev = true;
        sched_need_reserve = true;
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // --bimodal: decide whether this decode call starts a multi-batch prefill.  A batch larger
    // than the ubatch needs 2+ ubatches by itself; a full-width server chunk with no output rows is an
    // intermediate prompt chunk (a single-ubatch prompt carries its output row).  The cache enters after
    // this ubatch's graph reserve/alloc (so the wide band is accounted) and leaves at the prefill drop.
    bimodal_enter_pending = false;
    if (cparams.bimodal && cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP &&
            !cparams.embeddings && !batch_inp.tokens.empty()) {
        const bool multi_ubatch_in_call = n_tokens_all > (uint32_t) cparams.n_ubatch;
        const bool more_prompt_chunks   = n_tokens_all >= 64u && n_outputs_all == 0;
        if (multi_ubatch_in_call || more_prompt_chunks) {
            bimodal_enter_pending = true;
        }
    }

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // Retain every possible accepted boundary across microbatches. Other slots
    // may have completed their verification in an earlier decode call.
    if (!dfly_outputs.empty()) {
        synchronize();
        for (const auto & t : batch_inp.tokens) {
            for (auto seq_id : t.seq_ids) {
                dfly_outputs.erase(seq_id);
            }
        }
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    // issue #238: a 2-D (M-RoPE) position can only come from a multimodal chunk, and the compute reserve
    // covers the packed kq mask for such a batch only when the caller declared it at context creation.
    // When one arrives from a caller that did not, re-reserve ONCE here (before this batch is split into
    // ubatches) instead of leaving the graph to grow a buffer mid-flight - the packed mask is 2 bytes per
    // KV cell per ubatch token.  A text-only context never reaches this.  See kq_mask_packed_reachable().
    if (!kq_mask_pos_2d_seen && !cparams.kq_mask_pos_2d && cparams.kq_mask_packed_reserve != 0 &&
            model.hparams.n_pos_per_embd() > 1 && batch_has_pos_2d(batch_inp)) {
        kq_mask_pos_2d_seen = true;
        sched_need_reserve = true;
        LLAMA_LOG_INFO("%s: 2-D (M-RoPE) positions in this batch - re-reserving with the packed kq mask\n", __func__);
    }

    // the same for a batch of several sequences the derived kq mask cannot serve together
    const bool kq_derived_multi_on = cparams.kv_unified
            ? llama_kv_cache::kq_mask_derived_multiseq_enabled()
            : llama_kv_cache::kq_mask_derived_multistream_enabled();
    if (!kq_mask_multiseq_seen && cparams.kq_mask_packed_reserve != 0 && cparams.n_seq_max > 1 && cparams.kq_mask_derived &&
            kq_derived_multi_on && batch_needs_packed_multiseq(batch_inp, kq_mask_kvs())) {
        kq_mask_multiseq_seen = true;
        sched_need_reserve = true;
        LLAMA_LOG_INFO("%s: a batch of several sequences the derived kq mask cannot serve - re-reserving with the packed kq mask\n", __func__);
    }

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    // halo-hybrid: with two prefill lanes a batch of fewer than two full ubatches would leave a lopsided pair
    // (2048 + 687) or a lone ubatch that runs on one device at a time; split it into two ubatches, the first taking
    // LLAMA_LANES_SPLIT_FRAC of it (rounded up to 64 tokens, the chunked-GDN chunk). Only batches of at least
    // LLAMA_LANES_SPLIT_MIN tokens (default 1024); LLAMA_LANES_SPLIT_MIN=0 disables. Batches above 2 x n_ubatch keep
    // the plain split.
    // The gate MIRRORS the pair gate below, field for field: a batch is only split when its two halves will actually
    // be paired.  A workload that declines the pair (the F1 layer-input path)
    // and is split anyway pays a narrower ubatch and gains nothing -- measured on 35B-A3B Q8_0 + DFlash2, pp2048:
    // 3981.8 -> 3427.4 t/s (-13.9 %) before the two gates agreed.
    uint32_t n_ubatch_eff = cparams.n_ubatch;
    if (cparams.prefill_lanes >= 2 && sched_lane != nullptr && cparams.cb_eval == nullptr &&
            !cparams.embeddings_layer_inp_dev) {
        static const uint32_t split_min  = (uint32_t) (getenv("LLAMA_LANES_SPLIT_MIN")  ? atoi(getenv("LLAMA_LANES_SPLIT_MIN"))  : 1024);
        static const double   split_frac = std::clamp(getenv("LLAMA_LANES_SPLIT_FRAC") ? atof(getenv("LLAMA_LANES_SPLIT_FRAC")) : 0.55, 0.1, 0.9);
        const uint32_t n = n_tokens_all;
        if (split_min > 0 && n >= split_min && n < 2*cparams.n_ubatch) {
            n_ubatch_eff = std::min(cparams.n_ubatch, (uint32_t) GGML_PAD((uint32_t) (n*split_frac + 0.5), 64));
        }
    }

    // unified PLE manager read-ahead: predict this batch's rows and start fetching
    // them under the ubatches' compute (a no-op for models without a managed table).
    model.ple_prefetch(batch_inp);

    while (true) {
        mctx = memory->init_batch(*balloc, n_ubatch_eff, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    if (has_samplers) {
        for (const auto & entry : sampling.samplers) {
            llama_sampler_backend_begin(entry.second);
        }
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev_l  = 0;

    // LLAMA_MTP_TAIL_READBACK=0: disable the prompt-tail readback skip on both halves (this ubatch's nextn copy and
    // the MTP hook's early return, which is what stops llama_get_embeddings_nextn() from draining the backends).  That
    // is the pre-r118 behaviour with LLAMA_MTP_INGEST_TAIL still set.  Bisect/debug kill-switch; the skip is on by
    // default, and without LLAMA_MTP_INGEST_TAIL no row's threshold is above 0, so it cannot trigger.
    const bool nextn_readback_skip = nextn_tail_readback_skip_enabled();

    // complete the async device->host readbacks issued for one ubatch
    auto sync_readback = [&](ggml_tensor * t, ggml_backend_sched_t sched_x) {
        if (t == nullptr) {
            return;
        }
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched_x, t);
        if (backend != nullptr) {
            ggml_backend_synchronize(backend);
        }
    };

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = (has_state_row && !h_nextn_draft_active) ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (!state_src->ev_h_nextn_written_synced) {
            if (state_src->ev_h_nextn_written_recorded) {
                const bool is_metal = state_backend != nullptr &&
                    strncmp(ggml_backend_name(state_backend), "Metal", 5) == 0;
                if (state_backend && !is_metal) {
                    ggml_backend_event_wait(state_backend, state_src->ev_h_nextn_written.get());
                } else {
                    ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
                    state_src->ev_h_nextn_written_synced = true;
                }
            } else {
                state_src->synchronize();
            }
        }
    }
    const bool write_h_nextn       = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr && !h_nextn_draft_active;
    const bool write_h_nextn_draft = h_nextn_draft_active && h_nextn_draft_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    // remove this ubatch's positions from the memory module and map a failed compute to a return code
    auto ubatch_fail = [&](const llama_ubatch & ub, ggml_status st) -> int {
        llama_pos pos_min[LLAMA_MAX_SEQ];
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            pos_min[s] = std::numeric_limits<llama_pos>::max();
        }
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            const auto & seq_id = ub.seq_id[i][0];
            pos_min[seq_id] = std::min(pos_min[seq_id], ub.pos[i]);
        }
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                continue;
            }
            LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);
            memory->seq_rm(s, pos_min[s], -1);
        }
        switch (st) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            default:                       return -1;
        }
    };

    // halo-hybrid: count a ubatch's output rows (same rule as the loop's own output counting)
    auto count_outputs = [&](const llama_ubatch & ub) -> int32_t {
        if (n_outputs_all == n_tokens_all) {
            return ub.n_tokens;
        }
        int32_t n = 0;
        for (uint32_t i = 0; i < ub.n_tokens; i++) {
            n += (int32_t) (ub.output[i] != 0);
        }
        return n;
    };

    // halo-hybrid: extract a computed ubatch's outputs (logits / embeddings / F1 layer inputs / nextn / sampler
    // rows) into the host buffers, update the running counters, and - when another ubatch follows - sync the
    // backends so the async readbacks have completed before the next graph reuses the output buffers.  On backends
    // whose pinned async device->host copy is not ordered against the compute stream (observed on ROCm) the next
    // ubatch otherwise overwrites the source before an earlier copy reads it, and the host rows end up holding a
    // later ubatch's data (multi-ubatch per-token outputs: perplexity / KLD, and the server's multi-sequence
    // batches).  A single-ubatch decode has nothing to order against and pays nothing.  The per-token readbacks
    // (the DFlash layer inputs, the unmasked nextn embeddings) also run in a ubatch without outputs (a prompt chunk
    // that does not end its prompt), so they need the same wait there: the next ubatch's input upload waits only for
    // this graph's compute, not for the copies queued after it, and was observed (Windows, ROCm) to overwrite a
    // layer input before its copy had read it.
    // sched_x is the scheduler that owns the graph: the main path passes sched.get(), the lane paths pass
    // sched.get() (lane 0) or sched_lane.get() (lane 1).
    auto extract_outputs = [&](const llm_graph_result * res, const llama_ubatch & ub, ggml_backend_sched_t sched_x,
                               int32_t n_outputs_cur, bool has_next) {
        n_outputs = n_outputs_cur;
        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ub.span ? res->get_embd_span() : nullptr;

        // MTP-CHAIN Ph1: single-pass exact 0-ULP greedy argmax into mapped memory (WDDM-flushed)
        mtp_dev_greedy_try_launch(t_logits, sched_x, use_mtp_dev_greedy);
        // P2-1: samplers were skipped for fast greedy but the launch did not run -> raw logits.
        const bool force_raw_logits = mtp_dev_greedy_fallback_arm(t_logits, n_outputs_prev);

        // extract logits
        if (!mtp_greedy_launched && logits.data && t_logits && n_outputs > 0 &&
                (force_raw_logits || needs_raw_logits(ub, sampling.samplers))) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_x, t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ub, t_embd_span, sched_x);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_x, t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings -- the row width is the GRAPH TENSOR's (`t_embd->ne[0]`),
                        // never `n_embd_out()`: a model whose graph embeds at `n_embd` (qwen4exp/hc,
                        // `dsv4_hc_mult` x `n_embd`) declares a WIDER output for its nextn hidden, and sizing
                        // the row by it over-read the packed rows (TODO #394).  Mirror of the release tree's fix.
                        GGML_ASSERT(embd.data != nullptr);
                        const int64_t n_embd_row = t_embd->ne[0];
                        embd_row = (size_t) n_embd_row;
                        float * embd_out = embd.data + n_outputs_prev*n_embd_row;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_row <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_row*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // the pooled row width is the TENSOR's own (see the NONE arm above, TODO #394)
                        const int64_t n_embd_row = t_embd->ne[0];
                        embd_row = (size_t) n_embd_row;

                        for (uint32_t s = 0; s < ub.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ub.seq_id_unq[s];
                            const int32_t      seq_idx = ub.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_row);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_row*seq_idx)*sizeof(float), n_embd_row*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ub.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ub.seq_id_unq[s];
                            const int32_t      seq_idx = ub.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        if (n_dfly > 0 && n_outputs > 0) {
            dfly_capture(ub, *res);
        }

        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev_l, ub.n_tokens, sched_x);
        const bool layer_inp_read = extract_all_idxs;
        bool nextn_read = false;

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ub.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev_l;
            const bool nextn_rows = embd_nextn.data && t_h_nextn && n_rows > 0 &&
                                    cparams.pooling_type == LLAMA_POOLING_TYPE_NONE;

            // set_embeddings_nextn_from: an unmasked ub whose every row is below its sequence's threshold is not
            // read back (its host rows stay stale).  Embedding (vision) rows are always read: under M-RoPE the text
            // after an image resumes at a jumped section-0 position, so the last image row can be the h(p - 1) of an
            // ingested row although its own position is below the threshold.  The scan runs only when the nextn rows
            // are extracted at all, so a decode without them (every non-MTP run) is untouched.
            bool nextn_unneeded = false;
            if (nextn_rows && !masked && nextn_readback_skip) {
                nextn_unneeded = ubatch_nextn_rows_unneeded(ub, embd_nextn_from);
            }

            // the device buffer replaces the host extraction when it is active (build_h_nextn_dev(), #31927)
            if (nextn_rows && !write_h_nextn && !write_h_nextn_draft) {
                if (nextn_unneeded) {
                    // the host row bookkeeping below is kept: embd_batch_idxs must stay aligned with the dense unmasked
                    // host rows, or output_reorder()'s nextn permutation would place a later ub's rows wrongly
                    extract_all_idxs = true;
                } else {
                    ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_x, t_h_nextn);
                    GGML_ASSERT(backend_h != nullptr);

                    const uint32_t n_embd  = hparams.n_embd_out();
                    float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                    GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                    ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                    nextn_read = true;
                    extract_all_idxs = extract_all_idxs || !masked;
                }
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ub.data && ub.data->batch_idxs.size() == ub.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev_l);
            const auto & batch_idxs = ub.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched_x);
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched_x, &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched_x, &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched_x, &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev_l  += ub.n_tokens;

        static const bool readback_sync = [] { const char * e = getenv("GGML_READBACK_SYNC"); return e == nullptr || atoi(e) != 0; }();
        // F1 (issue #240): with the in-graph stores there is no layer-input readback to order (the copy that needed
        // it no longer exists, and syncing the device once per ubatch would serialize a multi-ubatch prefill) -
        // except for an embedding ubatch, which fills the host rows the draft reads.
        if (has_next && readback_sync && (n_outputs > 0 || layer_inp_read || nextn_read)) {
            if (!mtp_greedy_launched) {
                sync_readback(t_logits, sched_x);
            }
            sync_readback(t_embd, sched_x);
            if (!write_h_nextn_draft) {
                sync_readback(t_h_nextn, sched_x);
            }
            if (layer_inp_read) {
                for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
                    if (cparams.embeddings_layer_inp[il]) {
                        sync_readback(res->get_layer_inp((int) il), sched_x);
                    }
                }
            }
            if (has_samplers) {
                for (ggml_tensor * t : res->t_sampled)        { sync_readback(t, sched_x); }
                for (ggml_tensor * t : res->t_sampled_logits) { sync_readback(t, sched_x); }
                for (ggml_tensor * t : res->t_sampled_probs)  { sync_readback(t, sched_x); }
                for (ggml_tensor * t : res->t_candidates)     { sync_readback(t, sched_x); }
            }
        }
    };

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        // halo-hybrid: two-lane prefill. A wide ubatch (a plain prefill chunk) is prepared on lane 0 and, when the
        // next ubatch is also wide, on lane 1; the two are computed with interleaved splits
        // (ggml_backend_sched_graph_compute_async_pair) so the two devices overlap. Either partner may carry the
        // batch's outputs (the sub-ubatch split above puts them on the second ubatch): the outputs are extracted per
        // lane after compute, so the single-lane path below is left untouched.  The F1 layer-input
        // reads are the exception: they run on 0-output ubatches, so that workload stays on the single-lane path.
        if (cparams.prefill_lanes >= 2 && sched_lane != nullptr && cparams.cb_eval == nullptr &&
                !cparams.embeddings_layer_inp_dev &&
                ubatch.n_tokens > 1) {
            const auto gtype_lane = ctx_type_to_graph_type(cparams.ctx_type);
            const int32_t n_outputs_a = n_outputs;
            auto * res_a = prepare_ubatch(ubatch, gtype_lane, mctx.get(), status, 0);
            if (!res_a) {
                return ubatch_fail(ubatch, status);
            }
            bool paired = false;
            const bool have_next = mctx->next();
            if (have_next) {
                const auto & ubn = mctx->get_ubatch();
                const int32_t n_out_n = count_outputs(ubn);
                if (ubn.n_tokens > 1) {
                    // two consecutive wide ubatches: pair them, one per lane (outputs allowed on either)
                    const llama_ubatch ubatch_b = ubn;
                    n_outputs = n_out_n;
                    auto * res_b = prepare_ubatch(ubatch_b, gtype_lane, mctx.get(), status, 1);
                    if (!res_b) {
                        return ubatch_fail(ubatch_b, status);
                    }
                    if (graph_compute_pair(true) == GGML_STATUS_SUCCESS) {
                        n_tokens_prev = std::max(n_tokens_prev, ubatch_b.n_tokens);
                        const bool has_next = mctx->next();
                        extract_outputs(res_a, ubatch,   res_a->get_sched(), n_outputs_a, has_next);
                        extract_outputs(res_b, ubatch_b, res_b->get_sched(), n_out_n,     has_next);
                        if (!has_next) {
                            break;
                        }
                        paired = true;
                    }
                }
            }
            if (paired) {
                continue;
            }
            // no partner (last ubatch, or the next one is narrow): this ubatch runs alone on lane 0
            if (graph_compute(res_a->get_gf(), true, res_a->get_sched()) != GGML_STATUS_SUCCESS) {
                return ubatch_fail(ubatch, status);
            }
            extract_outputs(res_a, ubatch, res_a->get_sched(), n_outputs_a, have_next);
            n_tokens_prev = ubatch.n_tokens;
            if (!have_next) {
                break;
            }
            continue;   // mctx is already at the next (narrow) ubatch; the loop processes it on its own
        }

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // MTP-CHAIN Ph1: single-pass exact 0-ULP greedy argmax into mapped memory (WDDM-flushed)
        mtp_dev_greedy_try_launch(t_logits, res->get_sched(), use_mtp_dev_greedy);
        // P2-1: samplers were skipped for fast greedy but the launch did not run -> raw logits.
        const bool force_raw_logits = mtp_dev_greedy_fallback_arm(t_logits, n_outputs_prev);

        // extract logits
        if (!mtp_greedy_launched && logits.data && t_logits && n_outputs > 0 &&
                (force_raw_logits || needs_raw_logits(ubatch, sampling.samplers))) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(res->get_sched(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span, res->get_sched());
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(res->get_sched(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings -- the row width is the GRAPH TENSOR's (see the sync path)
                        GGML_ASSERT(embd.data != nullptr);
                        const int64_t n_embd_row = t_embd->ne[0];
                        embd_row = (size_t) n_embd_row;
                        float * embd_out = embd.data + n_outputs_prev*n_embd_row;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_row <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_row*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // the pooled row width is the TENSOR's own (see the sync path above)
                        const int64_t n_embd_row = t_embd->ne[0];
                        embd_row = (size_t) n_embd_row;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_row);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_row*seq_idx)*sizeof(float), n_embd_row*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        if (n_dfly > 0 && n_outputs > 0) {
            dfly_capture(ubatch, *res);
        }

        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev_l, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev_l;
            const bool nextn_rows = embd_nextn.data && t_h_nextn && n_rows > 0 &&
                                    cparams.pooling_type == LLAMA_POOLING_TYPE_NONE;

            // set_embeddings_nextn_from: an unmasked ubatch whose every row is below its sequence's threshold is not
            // read back (its host rows stay stale).  Embedding (vision) rows are always read: under M-RoPE the text
            // after an image resumes at a jumped section-0 position, so the last image row can be the h(p - 1) of an
            // ingested row although its own position is below the threshold.  The scan runs only when the nextn rows
            // are extracted at all, so a decode without them (every non-MTP run) is untouched.
            bool nextn_unneeded = false;
            if (nextn_rows && !masked && nextn_readback_skip) {
                nextn_unneeded = ubatch_nextn_rows_unneeded(ubatch, embd_nextn_from);
            }

            // the device buffer replaces the host extraction when it is active (build_h_nextn_dev(), #31927)
            if (nextn_rows && !write_h_nextn && !write_h_nextn_draft) {
                if (nextn_unneeded) {
                    // the host row bookkeeping below is kept: embd_batch_idxs must stay aligned with the dense unmasked
                    // host rows, or output_reorder()'s nextn permutation would place a later ubatch's rows wrongly
                    extract_all_idxs = true;
                } else {
                    ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(res->get_sched(), t_h_nextn);
                    GGML_ASSERT(backend_h != nullptr);

                    const uint32_t n_embd  = hparams.n_embd_nextn();
                    float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                    GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                    ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                    extract_all_idxs = extract_all_idxs || !masked;
                }
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev_l);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, res->get_sched());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, res->get_sched(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, res->get_sched(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, res->get_sched(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev_l  += ubatch.n_tokens;

        // NOTE (re-cut at r486): this loop keeps its INLINE readback (our tree's, with the TODO #394 row-width
        // fix).  The patch's original hunk moved it into extract_outputs(); whoever resolves it by keeping the
        // inline block must also drop that call, or the counters advance twice.  The two-lane arms above use
        // extract_outputs() directly.
        if (!mctx->next()) {
            break;
        }
    } while (true);

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
        ev_h_nextn_written_synced   = false;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // Device embeddings can replace the worst-case graph reservation used for text prefill.
    if (batch_inp.has_device_embd()) {
        sched_need_reserve = true;
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs_l) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs_l, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd_out   = hparams.n_embd_out();
    const auto n_embd_nextn = hparams.n_embd_nextn();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_nextn*n_outputs_max : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_nextn * n_batch;
    }

    // issue #240: the host layer-input rows are NOT part of the output buffer.  They are reserved lazily, by
    // the host extraction path only (layer_inp_host_reserve): `n_embd x n_batch` floats of pinned memory per
    // extracted layer is 200 MiB at -b 2048 on a 27B, and a context that never extracts must not pay it.

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + backend_float_count) * sizeof(float) +
        (                                               backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
        }

        auto * buft = output_host_buft();
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

// issue #240: the pinned host rows of the host extraction path.  Reserved when that path runs, not at context
// creation: with F1 they are never read, and `n_embd x n_batch` floats per extracted layer is 200 MiB at -b 2048.
bool llama_context::layer_inp_host_reserve() {
    const size_t   n_embd  = model.hparams.n_embd;
    const uint32_t n_batch = cparams.n_batch;

    int il_first = -1;
    size_t n_bytes = 0;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (il_first < 0) {
            il_first = (int) il;
        }
        n_bytes += (size_t) n_embd * n_batch * sizeof(float);
    }
    if (il_first < 0) {
        return true; // nothing enabled: nothing to reserve (and nothing to extract)
    }
    if (embd_layer_inp[il_first].has_data()) {
        return true; // already reserved (n_batch and n_embd are fixed for the context)
    }

    buf_layer_inp.reset(ggml_backend_buft_alloc_buffer(output_host_buft(), n_bytes));
    if (!buf_layer_inp) {
        LLAMA_LOG_ERROR("%s: failed to allocate the host layer-input buffer of size %.2f MiB\n",
                __func__, n_bytes / (1024.0 * 1024.0));
        return false;
    }
    ggml_backend_buffer_clear(buf_layer_inp.get(), 0);

    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf_layer_inp.get());
    size_t offset = 0;
    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }
    LLAMA_LOG_DEBUG("%s: host layer-input buffers: %.2f MiB\n", __func__, n_bytes / (1024.0 * 1024.0));

    return true;
}

// try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
ggml_backend_buffer_type_t llama_context::output_host_buft() const {
    auto * buft = ggml_backend_cpu_buffer_type();

    auto * output_dev             = model.dev_output();
    auto * output_dev_host_buft   = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
    // A meta (tensor-split) device has no single host buffer type when its devices each have their own (the CUDA
    // per-device pinned types differ only in `device`).  The output buffer is never scheduled on, so the first
    // simple device's pinned type serves it: without it the per-step D2H reads of the outputs land in pageable
    // memory and each one blocks the host until the GPU is done.
    static const bool output_pinned = [] { const char * e = getenv("LLAMA_OUTPUT_PINNED"); return e == nullptr || atoi(e) != 0; }();
    if (output_pinned && output_dev_host_buft == nullptr && output_dev != nullptr && ggml_backend_dev_is_meta(output_dev) &&
            ggml_backend_meta_dev_n_devs(output_dev) > 0) {
        output_dev_host_buft = ggml_backend_dev_host_buffer_type(ggml_backend_meta_dev_simple_dev(output_dev, 0));
    }
    if (output_dev_host_buft) {
        buft = output_dev_host_buft;
    }

    return buft;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens,
        ggml_backend_sched_t sched_x) {
    if (sched_x == nullptr) {
        sched_x = res->get_sched();
    }
    if (cparams.embeddings_layer_inp_dev) {
        return false;
    }
    if (!layer_inp_host_reserve()) {
        GGML_ABORT("output layer input buffer not allocated");
    }

    bool extracted = false;
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched_x, t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();
    const uint64_t n_embd_nextn = model.hparams.n_embd_nextn();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            const uint64_t n_row = embd_row > 0 ? (uint64_t) embd_row : n_embd_out;
            for (uint64_t k = 0; k < n_row; k++) {
                std::swap(embd.data[i0*n_row + k], embd.data[i1*n_row + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_nextn; k++) {
                std::swap(embd_nextn.data[i0*n_embd_nextn + k], embd_nextn.data[i1*n_embd_nextn + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_nextn; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_nextn + k], embd_nextn.data[j*n_embd_nextn + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    // the memory module's own graph builders: the KV Hadamard rotation adds two mul-mat chains and one
    // rotation-constant leaf per rotated tensor per layer, and every one of them occupies an entry of the
    // scheduler's hash table / node+leaf id arrays.  Without this term a quantized-KV model whose graph
    // lands just above `8 * n_tensors` aborts inside ggml_backend_sched_split_graph with "visited all hash
    // table entries" (phi-4 q8_0: 2064 entries against a 1944-entry budget, issue #302).
    res += memory ? memory->graph_extra_entries() : 0;

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

void llama_context::gf_res_invalidate() {
    gf_res_prev_active = nullptr;
    gf_res_prev_active_alt = nullptr;
    gf_res_prev_active_lane = nullptr;
    gf_res_last = nullptr;
    for (auto & arena : gf_res_prev) {
        arena.allocated = false;
        arena.sched_owner = nullptr;
    }
}

llama_context::gf_res_arena & llama_context::get_gf_res_prev(const llm_graph_params & params) {
    if (graph_arenas_disable) {
        // only two graphs, separate ones give batches with and without outputs distinct CUDA graph cache keys
        while (gf_res_prev.size() < 2) {
            gf_res_prev.push_back({});
            gf_res_prev.back().res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
        }
        const size_t slot = sched_alt_in_use ? 1 : 0;
        return gf_res_prev[slot];
    }

    gf_res_arena * unused = nullptr;
    gf_res_arena * lru    = nullptr;
    for (auto & arena : gf_res_prev) {
        if (!arena.allocated) {
            unused = &arena;
            continue;
        }
        if (arena.sched_owner == params.sched && arena.res && arena.res->allow_reuse(params)) {
            arena.last_used = ++gf_res_tick;
            return arena;
        }
        if (lru == nullptr || arena.last_used < lru->last_used) {
            lru = &arena;
        }
    }

    // a memory update resets all graphs, but their arenas and schedulers are still available
    if (unused != nullptr) {
        lru = unused;
    } else if (gf_res_prev.size() < gf_res_max) {
        gf_res_prev.push_back({});
        lru = &gf_res_prev.back();
        lru->res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    } else {
        // the least recently used arena takes the new topology, it keeps its scheduler and its share of the compute
        // buffers, its graph is rebuilt in prepare_ubatch
        LLAMA_LOG_DEBUG("%s: the least recently used graph arena takes a new topology, n_tokens = %u\n", __func__, params.ubatch.n_tokens);
        if (gf_res_prev_active == lru->res.get()) {
            gf_res_prev_active = nullptr;
        }
        if (gf_res_prev_active_alt == lru->res.get()) {
            gf_res_prev_active_alt = nullptr;
        }
        if (gf_res_prev_active_lane == lru->res.get()) {
            gf_res_prev_active_lane = nullptr;
        }
        lru->allocated = false;
        lru->sched_owner = nullptr;
    }
    if (!lru->res) {
        lru->res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }

    lru->last_used = ++gf_res_tick;

    return *lru;
}

// halo-hybrid: lane 0 is the main scheduler and its graph-reuse state; lane 1 is the second prefill lane
ggml_backend_sched_t llama_context::lane_sched(int lane) const {
    return (lane == 0 || !sched_lane) ? sched.get() : sched_lane.get();
}

llm_graph_result * llama_context::lane_res(int lane) {
    GGML_ASSERT(lane != 0 && gf_res_prev_lane);
    return gf_res_prev_lane.get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_build_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs_l, const llama_memory_context_i * mctx,
        bool packed_kq_mask, bool reserve_injection, int lane) {
    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs_l);
    }

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs_l;

    llama_batch_allocr balloc_l(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc_l.ubatch_reserve(n_tokens/n_seqs, n_seqs, reserve_injection);

    ubatch_prepare_reserve(ubatch, n_outputs_l, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type), lane, lane_sched(lane));

    // Keep the worst-case reserve graph at the full-row nextn tail so the reserved compute buffer is unchanged.
    gparams.nextn_tail_skip = false;

    // The derived kq mask is a *per-batch* optimization, so a batch it cannot serve allocates the
    // packed mask, n_kv*n_tokens*2 bytes - and at a deep context that is hundreds of MiB, which a
    // reserve measured with the derived form on does not contain.  The first such batch then has to
    // *grow* the compute buffer mid-run, and on a --fit server whose target left less free memory than
    // that the growth fails with cudaMalloc out of memory and the request dies
    // (github.com/stew675/llama-cpp-rdna-boosts/issues/42).  Building the measure graph with the
    // packed mask makes the reserve (and therefore --fit) account for it up front, so the growth
    // cannot happen.  Callers pass kq_mask_packed_reachable(), which is true only when such a batch is
    // actually reachable in this context - see its definition.  Only the *reserve* changes: every
    // derivable batch still takes the derived path at runtime, and a non-derivable one takes the
    // packed-mask kernel upstream ships for it anyway.
    if (packed_kq_mask) {
        gparams.cparams.kq_mask_derived = false;
    }
    gparams.is_reserve = true;

    res->reset();

    auto * gf = model.build_graph(gparams);

    // The scheduler's hash table and its node/leaf id arrays are sized from graph_max_nodes(), which is a
    // heuristic.  A graph that does not fit them aborts deep inside ggml_backend_sched_split_graph with
    // "visited all hash table entries" (ggml-impl.h), which is what github.com/stew675/llama-cpp-rdna-boosts
    // issues/302 looked like from a caller's side.  Refuse the graph here instead, so the cause is named:
    // `resolve_fused_ops()` treats it as "cannot verify -> disable" and the reserve that follows reports it
    // as a hard failure with the numbers.
    const int n_nodes_gf = gf ? ggml_graph_n_nodes(gf) : 0;
    const int n_leafs_gf = gf ? ggml_graph_n_leafs(gf) : 0;
    if ((int64_t) n_nodes_gf + n_leafs_gf > res->get_max_nodes()) {
        LLAMA_LOG_WARN("%s: the graph needs %d entries (%d nodes + %d leafs) but the scheduler was reserved "
                "for %d - this model/configuration is over its node budget (graph_max_nodes)\n",
                __func__, n_nodes_gf + n_leafs_gf, n_nodes_gf, n_leafs_gf, (int) res->get_max_nodes());
        return nullptr;
    }

    this->n_outputs = save_n_outputs;

    return gf;
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes,
        bool packed_kq_mask, bool reserve_injection, int lane) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1 || model.arch == LLM_ARCH_DFLASH);

    ggml_backend_sched_reset(sched.get());
    ggml_backend_sched_reset(lane_sched(lane));

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & arena : gf_res_prev) {
        if (arena.res) {
            arena.res->reset();
        }
    }
    if (gf_res_prev_lane) {
        gf_res_prev_lane->reset();
    }
    gf_res_invalidate();

    auto * gf = graph_build_reserve(n_tokens, n_seqs, n_outputs, mctx, packed_kq_mask, reserve_injection, lane);
    if (!gf) {
        return nullptr;
    }

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(lane_sched(lane), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(lane_sched(lane), gf);
        }
    } else {
        // wip/moe-verify-fusions (narrow-2): the MTP draft context (identified by `ctx_other`, set for
        // every speculative draft context) routes its COMPUTE buffer to the slab's pinned narrow-2 region
        // at the top of the reserved VA.  The slab used to hand a single narrow base to every narrow view,
        // so the draft's buffer aliased the target's narrow verify buffer at base 0 (the MTP-vs-plain
        // near-tie drift).  `GGML_CUDA_SLAB_NARROW2=0` is the A/B arm (the draft bypasses the slab).
        // A draft that shares its parent's compute buffers (`sched_child`, HOP-11) allocates in that
        // shared pool instead of a narrow-2 region of its own (issue #560).
        const bool is_draft = cparams.ctx_other != nullptr && !sched_child;
        // read once: this runs on every reserve; getenv() is expensive on Windows
        static const bool work_alloc_debug = getenv("GGML_CUDA_WORK_ALLOC_DEBUG") != nullptr;
        if (work_alloc_debug) {
            LLAMA_LOG_WARN("GRAPH_RESERVE ctx=%p is_draft=%d n_tokens=%u\n", (void *) this, (int) is_draft, n_tokens);
        }
        if (is_draft) {
            for (const auto & d : model.devices) {
                ggml_backend_dev_slab_compute_narrow2(d.dev, true);
            }
        }
        const bool reserved = ggml_backend_sched_reserve(lane_sched(lane), gf);
        if (is_draft) {
            for (const auto & d : model.devices) {
                ggml_backend_dev_slab_compute_narrow2(d.dev, false);
            }
        }
        if (!reserved) {
            GGML_ASSERT(!sizes);
            LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
            // a failed reserve can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
            if (moe_cache) {
                moe_cache->borrow_invalidate();
            }
            return nullptr;
        }
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                       int          lane,
            ggml_backend_sched_t   sched) const {
    ggml_backend_sched_t sched_use = sched ? sched : lane_sched(lane);
    auto cb = [this, sched_use](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > llama_model_n_layer_offload(&model);
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched_use, cur, backend.get());
                        }
                    }
                }
            }
        }
    };
    const bool skip_nextn_tail =
        (gtype == LLM_GRAPH_TYPE_DEFAULT || gtype == LLM_GRAPH_TYPE_DECODER) &&
        cparams.embeddings_nextn && !cparams.embeddings_nextn_masked &&
        cparams.pooling_type == LLAMA_POOLING_TYPE_NONE &&
        n_outputs == 0 &&
        nextn_tail_readback_skip_enabled() &&
        qwen4exp_mtp_skip_tail2_enabled() &&
        ubatch_nextn_rows_unneeded(ubatch, embd_nextn_from);
    if (skip_nextn_tail) {
        static std::atomic<int64_t> n_nextn_tail_skipped { 0 };
        const int64_t n_skip = n_nextn_tail_skipped.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n_skip == 1) {
            LLAMA_LOG_INFO("%s: LLAMA_QWEN4EXP_MTP_SKIP_TAIL2 active: skipping unused full-row layer-tail export "
                           "(n_tokens=%u, pos=[%d..%d]; LLAMA_QWEN4EXP_MTP_SKIP_TAIL2=0 disables)\n",
                           __func__, ubatch.n_tokens, (int) ubatch.pos[0],
                           (int) ubatch.pos[ubatch.n_tokens - 1]);
        } else {
            LLAMA_LOG_DEBUG("%s: nextn_tail_skip #%lld (n_tokens=%u, pos=[%d..%d])\n",
                            __func__, (long long) n_skip, ubatch.n_tokens,
                            (int) ubatch.pos[0], (int) ubatch.pos[ubatch.n_tokens - 1]);
        }
    }
    static const std::map<llama_seq_id, llama_sampler *> empty_samplers;
    const bool skip_samplers = mtp_greedy_samplers_skipped && n_outputs == 1;
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched_use,
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev         =*/ h_nextn_draft_active ? h_nextn_draft_dev : (cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr),
        /*.h_nextn_src         =*/ h_nextn_draft_active ? h_nextn_draft_dev : (supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr),
        /*.h_nextn_draft_write =*/ h_nextn_draft_active && h_nextn_draft_dev != nullptr,
        /*.h_nextn_draft_slot  =*/ &h_nextn_draft_write_slot,
        /*.h_nextn_draft_n_seq =*/ (int32_t) cparams.n_seq_max,
        /*.nextn_tail_skip     =*/ skip_nextn_tail,
        /*.w_scales    =*/ &model.w_scales,
        /*.samplers    =*/ skip_samplers ? empty_samplers : sampling.samplers,
        /*.mtp_draft   =*/ mtp_draft_full ? nullptr : mtp_draft.get(),
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ std::move(cb),
        /*.res         =*/ res,
        /*.is_reserve  =*/ false,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched,
   ggml_backend_sched_t   sched_x) {
    if (sched_x == nullptr) {
        sched_x = sched.get();
    }
    // resolving a graph reads the Meta backend's per-view-slot state, so bind on this path too: it is the one
    // choke point every resolve goes through, including the ones that do not pass sched_alt_select() (the KV
    // cache's own cache-compute graph).  Same thread-local store, same reason as in sched_alt_select().
    meta_bind_view_slot(sched_alt_in_use);

    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    // halo-hybrid: eager copies and async inputs (two-lane prefill) require the previous graphs to be done before
    // host inputs are rewritten.  prepare_ubatch drains before its own set_inputs, so this only has to cover a
    // graph (memory updates) that follows a pair without going through it.
    if (cparams.prefill_lanes >= 2 && lanes_sync_pending) {
        ggml_backend_sched_synchronize(sched.get());
        ggml_backend_sched_synchronize(sched_lane.get());
        lanes_sync_pending = false;
    }

    auto status = ggml_backend_sched_graph_compute_async(sched_x, gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched_x) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

// halo-hybrid: compute the graphs prepared on both lanes with their splits interleaved (see
// ggml_backend_sched_graph_compute_async_pair). Neither graph is synchronized here; the next prepare_ubatch drains
// the shared backends before rewriting its host inputs, and lanes_sync_pending covers a graph that skips it.
ggml_status llama_context::graph_compute_pair(bool batched) {
    GGML_ASSERT(sched_lane);

    const int n_threads = batched ? cparams.n_threads_batch : cparams.n_threads;
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    auto status = ggml_backend_sched_graph_compute_async_pair(sched.get(), sched_lane.get());
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async_pair failed with error %d\n", __func__, status);
    } else {
        // the host inputs of both lanes may still be in flight; a graph that follows this pair without going
        // through prepare_ubatch must drain first
        lanes_sync_pending = true;
    }

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // The slot maps of the upstream `llama_moe_cache` (`--moe-cache-mib`): plan the slots, upload
    // the missing experts and fill the slot map, so the GET_ROWS that follows reads fresh slot ids.
    // This is the ONLY thing this callback answers for.  The used-expert staging and pruning of
    // the delivery's own host-expert paths (op-offload / expert cache / slab) lives in the
    // scheduler (`ggml_backend_sched_copy_input`), which is the sole owner of that machinery --
    // keeping a second copy of it here would double-stage every host expert table.
    return lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph);
    // (re-base 261130, upstream 5bacb7c86 adds an LLM_ARCH_INKLING2_LOOP early-out and the per-pass
    // expert-ids copy to the body above -- that body is upstream's per-node staging, which this fork
    // does not use, so the guard has no site here.  upstream 759d43c1e replaces that early-out with a
    // `ggml_backend_sched_get_n_copies(...) > 1` guard for per-split host weight copies; it lives in the
    // same unused body, so it has no site here either.)
}

//
// state save/load
//

class llama_io_write_layout : public llama_io_write_i {
public:
    bool layout_only() const override { return true; }

    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
        size_written += size;
    }

    void write_tensor(ggml_tensor *, size_t, size_t) override {}

    size_t n_bytes() override { return size_written; }

    uint64_t hash = 14695981039346656037ULL; // FNV-1a
    size_t size_written = 0;
};

uint64_t llama_state_seq_compat_id(const llama_context * ctx) {
    const auto & model   = ctx->get_model();
    const auto & cparams = ctx->get_cparams();

    llama_io_write_layout io;
    const auto add = [&io](const auto & value) {
        io.write(&value, sizeof(value));
    };

    add((uint32_t) LLAMA_STATE_SEQ_VERSION);
    add(model.arch);
    add(cparams.ctx_type);
    add(cparams.n_rs_seq);
    add(cparams.causal_attn);
    add(cparams.rope_scaling_type);
    add(cparams.rope_freq_base);
    add(cparams.rope_freq_scale);
    add(cparams.flash_attn);
    add(cparams.kv_unified);
    add(cparams.offload_kqv);
    add(cparams.op_offload);
    add(cparams.n_batch);
    add(cparams.n_ubatch);
    add(cparams.n_threads);
    add(cparams.n_threads_batch);
    add(cparams.rs_replay);
    add(cparams.prefill_lanes);
    add(cparams.spec_draft_kv_window);
    add(cparams.kv_region_pool);
    add(cparams.kv_resident_cells);
    add(cparams.mtp_draft_vocab);
    add(cparams.moe_random_routing);
    add(cparams.kq_mask_derived);
    add(cparams.fused_lid);
    add(cparams.fused_dsv4_hc_pre);
    add(cparams.fused_dsv4_hc_comb);
    add(cparams.fused_dsv4_hc_post);
    add(cparams.fused_top_k_mask);
    add(cparams.fused_conv_2d_dw);
    add(cparams.fused_kv_rows);
    add(cparams.fused_hc_mix);
    add(cparams.fused_hc_combine);

    const auto add_rope = [&io, &add](const llama_rope_params & rp) {
        add(rp.n_rot);
        add(rp.n_offs);
        add(rp.type);
        add(rp.n_ctx_orig);
        add(rp.freq_base);
        add(rp.freq_scale);
        add(rp.ext_factor);
        add(rp.attn_factor);
        add(rp.beta_fast);
        add(rp.beta_slow);
        io.write_string(rp.factors ? ggml_get_name(rp.factors) : "");
    };

    for (uint32_t il = 0; il < model.layers.size(); ++il) {
        if (!model.hparams.has_rope(il)) {
            continue;
        }
        add(il);
        add_rope(model.get_rope_params(cparams, il));
    }

    add(model.hparams.indexer_head_size);
    if (model.hparams.indexer_head_size > 0) {
        for (uint32_t il = 0; il < model.layers.size(); ++il) {
            add(il);
            add_rope(model.get_rope_params_indexer(cparams, il));
        }
    }

    if (const auto * memory = ctx->get_memory()) {
        memory->state_write(io, 0);
    }
    return io.hash;
}

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

// Batched state reads (LLAMA_STATE_ASYNC, default on; 0 = the per-tensor synchronous reads).  A context checkpoint
// of a recurrent model is ~75 small tensors (one sequence's cells), split over the devices under -sm tensor, and each
// synchronous read costs a device sync plus a bounce through the shared pinned chunk.  Instead, queue them all
// as async copies into one reused pinned staging area, synchronize each backend once, and copy to the caller's
// buffer on the host.  Restores are batched the same way through the same stage (llama_io_read_host, below;
// LLAMA_STATE_ASYNC_READ=0 keeps their per-tensor synchronous sets).  States above LLAMA_STATE_ASYNC_MAX_MIB (default
// 256) keep the old path in both directions, so a whole slot save or load never pins gigabytes.
//
// Fold (r96, PR #189): the pinned regions (`state_stage_dev`, one per simple device of the split, or one when the
// output is not a split) are kept by the context across saves and rounded up to 16 MiB, so a context holds the
// checkpoint size (never more than LLAMA_STATE_ASYNC_MAX_MIB) in pinned host memory for its lifetime.  They are the
// context's only staging, so state saves and restores on the same context must not run concurrently; the llama state
// API is not documented as thread-safe, and this makes that concrete.
static size_t llama_state_async_max_bytes() {
    static const size_t max_bytes = [] {
        const char * e = getenv("LLAMA_STATE_ASYNC_MAX_MIB");
        const long long v = e != nullptr ? atoll(e) : 256;
        return v > 0 ? ((size_t) v << 20) : 0;
    }();
    return max_bytes;
}

// Banded streaming for states above LLAMA_STATE_ASYNC_MAX_MIB (default on; 0 = restore the pre-banded hard refusal
// above max_bytes for A/B gating).  Streams arbitrarily large states (multi-GiB 32K-1M contexts) through the existing
// per-device packed pinned regions in bounded bands whose staged bytes per slot sum to <= LLAMA_STATE_ASYNC_MAX_MIB
// (each region's allocation is rounded up to state_stage_dev's 16 MiB grow-only granule, so actual pinned memory is
// <= the cap plus that per-region rounding).
static bool llama_state_banded_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_STATE_BANDED");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static bool llama_state_async_enabled(size_t total) {
    static const bool on = [] { const char * e = getenv("LLAMA_STATE_ASYNC"); return e == nullptr || atoi(e) != 0; }();
    const size_t max_bytes = llama_state_async_max_bytes();
    if (!on || total == 0 || max_bytes == 0) {
        return false;
    }
    return total <= max_bytes || llama_state_banded_enabled();
}

// Pipelined batched state copies (fold r151, PR #233).  The batched copy ran the host memcpy into/out of the
// pinned regions and the device copies back to back, so a 112.6 MiB recurrent checkpoint paid ~5.3 ms of
// memcpy plus ~6.4 ms of device copies per restore (and 5.7 + 6.3 per save) serially.  The pieces are cut into
// up to LLAMA_STATE_PIPE_GROUPS (default 8; 1 = the unpipelined copy) size-balanced groups, so the host memcpy
// of one group overlaps the device copies of another.  Returns the first piece index of each group plus the
// end index.  Host DRAM bandwidth bounds the overlap (the memcpy moves twice the bytes the DMA does), so expect
// a fraction of the sum back, not the max.
//
// Invariants (a torn state is a wrong answer, not a crash): every group owns a distinct range of the stage, so
// the next group's pack never overwrites a range a queued copy still reads; the SAVE side records one event per
// (backend, group) AFTER that group's copies are queued and synchronizes it before the group is copied out (an
// event re-recorded for a later group would move past the earlier one, hence one event per group); and a
// backend with no events (the CPU backend, a device whose iface has no `event_new`) makes the whole copy take
// the single `llama_state_sync_all` path, exactly as before.  The restore side needs no events: it queues each
// group's `set_async` and keeps the one-per-backend sync at the end.
static std::vector<size_t> llama_state_pipe_groups(const std::vector<size_t> & sizes, size_t total,
        size_t max_groups = llama_context::n_state_pipe_events) {
    static const size_t n_groups_env = [] {
        const char * e = getenv("LLAMA_STATE_PIPE_GROUPS");
        const long v = e != nullptr ? atol(e) : 8;
        return (size_t) std::max(1L, std::min(v, (long) llama_context::n_state_pipe_events));
    }();
    const size_t n_groups = std::max<size_t>(1, std::min(n_groups_env, max_groups));
    std::vector<size_t> first = {0};
    const size_t g = std::min(n_groups, sizes.size());
    size_t acc = 0;
    for (size_t i = 0; i < sizes.size() && first.size() < g; ++i) {
        acc += sizes[i];
        if (acc * g >= total * first.size() && i + 1 < sizes.size()) {
            first.push_back(i + 1);
        }
    }
    first.push_back(sizes.size());
    return first;
}

// Streaming (non-temporal) host copies for the batched state path (fold r152, PR #235).  Both directions move a
// checkpoint between the pinned regions and the caller's buffer with one `memcpy` per piece, and that copy is
// bound by host memory bandwidth.  Two things get in its way, and both are fixed here:
//   * a plain store first reads the destination line into the cache (read-for-ownership), so the copy pays a
//     destination read on top of its own read and write.  A non-temporal store writes straight to memory and drops
//     it.  Whether that is worth anything depends on the box: it is the whole win where the checkpoint does not fit
//     in the CPU's last-level cache (a 3900X + DDR4, the submitter's measurement: 19.4 -> 11.8 ms per 150 MiB) and
//     it is ~0 where it does (a 9950X3D has 192 MiB of L3, so a 164 MiB checkpoint's destination lines are mostly
//     resident and the read-for-ownership hits cache).
//   * one thread cannot saturate the memory controller on either box.  Measured on the 9950X3D, 164 MiB in the
//     pieces a 35B-A3B 5246-token checkpoint actually has (30 x 80 KiB, 30 x 2.6 MiB, 20 x 4.2 MiB): plain memcpy
//     1 thread 6.4 ms, streaming 1 thread 6.4 ms, streaming 2 threads 3.0 ms, streaming 3-4 threads 3.3-3.7 ms.  So
//     the threads are where this box's win is and the streaming stores are free; three or more threads lose to two
//     on a dual-channel DDR5 controller.
// The copy is per group (see llama_state_pipe_groups), and the group loop stays the caller's: a group's device
// copies are fenced by its event before it is copied out, so the pieces of ONE group are what the workers take.
// LLAMA_STATE_COPY_THREADS: 0 = the pre-r152 path (one plain memcpy per piece), 1 = streaming stores on one
// thread, N = streaming stores on N threads (default 2).  States below 16 MiB keep the plain copy: the whole copy
// is then a few hundred us and a thread hand-off costs more than it saves.
// Streaming stores are x86-only (`__SSE2__`, or `_M_X64` for MSVC's always-on SSE2); every other target keeps the
// memcpy and only gains the threads.  The bytes are the same, and nothing reads them until after the copy returns
// (the save hands them to the caller, the restore hands them to the device), so bypassing the cache costs nothing.
#ifdef LLAMA_STATE_COPY_STREAM
static constexpr size_t llama_state_copy_min_piece = 64u << 10;   // below this a piece is not worth a streamed run
#endif
static constexpr size_t llama_state_copy_min_total = 16u << 20;   // below this the whole state takes the plain copy

static int llama_state_copy_threads(size_t total) {
    static const int n = [] {
        const char * e = getenv("LLAMA_STATE_COPY_THREADS");
        return std::max(0, e != nullptr ? atoi(e) : 2);
    }();
    return total >= llama_state_copy_min_total ? n : 0;
}

// one contiguous run without per-run sfence (caller emits a single sfence after its slice batch)
static bool llama_state_copy_run_nofence(uint8_t * dst, const uint8_t * src, size_t n, size_t stream_min) {
#ifdef LLAMA_STATE_COPY_STREAM
    if (n >= stream_min) {
        size_t i = 0;
        // aligned to a cache line, not just to the store width: a run that starts mid-line makes the two half-lines
        // each carry a partial write-combining buffer, which is slower than the memcpy it replaced
        for (; i < n && (((uintptr_t) (dst + i)) & 63) != 0; ++i) {
            dst[i] = src[i];
        }
        for (; i + 64 <= n; i += 64) {
            const __m128i a = _mm_loadu_si128((const __m128i *) (src + i));
            const __m128i b = _mm_loadu_si128((const __m128i *) (src + i + 16));
            const __m128i c = _mm_loadu_si128((const __m128i *) (src + i + 32));
            const __m128i d = _mm_loadu_si128((const __m128i *) (src + i + 48));
            _mm_stream_si128((__m128i *) (dst + i),      a);
            _mm_stream_si128((__m128i *) (dst + i + 16), b);
            _mm_stream_si128((__m128i *) (dst + i + 32), c);
            _mm_stream_si128((__m128i *) (dst + i + 48), d);
        }
        if (i < n) {
            memcpy(dst + i, src + i, n - i);
        }
        return true;
    }
#else
    (void) stream_min;
#endif
    memcpy(dst, src, n);
    return false;
}

// compact 2-D host splice descriptor: represents an entire slice (potentially tens of thousands of KV rows) in one
// struct rather than materializing one per-row struct (~56 MiB for a 36K-token 27B slot).  Contiguous slices
// (`dst_pitch == row_bytes && src_pitch == row_bytes`) are collapsed to `n_rows == 1` on push.
struct llama_state_copy_slice {
    uint8_t       * dst;
    const uint8_t * src;
    size_t          row_bytes;
    size_t          n_rows;
    size_t          dst_pitch;
    size_t          src_pitch;
};

static void llama_state_copy_slice_push(std::vector<llama_state_copy_slice> & out,
        uint8_t * dst, const uint8_t * src, size_t row_bytes, size_t n_rows, size_t dst_pitch, size_t src_pitch) {
    if (row_bytes == 0 || n_rows == 0) {
        return;
    }
    if (n_rows > 1 && dst_pitch == row_bytes && src_pitch == row_bytes) {
        const size_t total = n_rows * row_bytes;
        out.push_back({ dst, src, total, 1, total, total });
    } else {
        out.push_back({ dst, src, row_bytes, n_rows, dst_pitch, src_pitch });
    }
}

// copy the byte partition [b_beg, b_end) across `slices[i0..i1)` using whole-row boundaries for 2-D slices and
// 64-byte-aligned boundaries for 1-D slices so adjacent workers never overlap or leave gaps.
static void llama_state_copy_slices_range(const std::vector<llama_state_copy_slice> & slices,
        size_t i0, size_t i1, size_t b_beg, size_t b_end, bool use_stream) {
#ifdef LLAMA_STATE_COPY_STREAM
    const size_t stream_1d_min = use_stream ? llama_state_copy_min_piece : SIZE_MAX;
    // strided rows (e.g. 544 B/row on a 2-GPU tensor split) benefit from NT stores when the slice itself is large
    const size_t stream_2d_min = use_stream ? 256u : SIZE_MAX;
#else
    const size_t stream_1d_min = SIZE_MAX;
    const size_t stream_2d_min = SIZE_MAX;
    (void) use_stream;
#endif
    bool did_stream = false;
    size_t pos = 0;
    for (size_t i = i0; i < i1; ++i) {
        const auto & s = slices[i];
        const size_t sb = s.n_rows * s.row_bytes;
        const size_t s_end = pos + sb;
        if (s_end > b_beg && pos < b_end) {
            const size_t lo = pos < b_beg ? b_beg - pos : 0;
            const size_t hi = s_end > b_end ? b_end - pos : sb;
            if (s.n_rows == 1) {
                const size_t lo_adj = lo == 0  ? 0  : std::min(sb, (lo + 63) & ~size_t(63));
                const size_t hi_adj = hi == sb ? sb : std::min(sb, (hi + 63) & ~size_t(63));
                if (hi_adj > lo_adj) {
                    did_stream |= llama_state_copy_run_nofence(s.dst + lo_adj, s.src + lo_adj, hi_adj - lo_adj, stream_1d_min);
                }
            } else {
                const size_t r0 = lo == 0  ? 0        : lo / s.row_bytes;
                const size_t r1 = hi == sb ? s.n_rows : hi / s.row_bytes;
                const size_t row_stream_min = (use_stream && sb >= 65536u) ? stream_2d_min : SIZE_MAX;
                for (size_t k = r0; k < r1; ++k) {
                    did_stream |= llama_state_copy_run_nofence(
                            s.dst + k*s.dst_pitch, s.src + k*s.src_pitch, s.row_bytes, row_stream_min);
                }
            }
        }
        pos = s_end;
        if (pos >= b_end) {
            break;
        }
    }
#ifdef LLAMA_STATE_COPY_STREAM
    if (did_stream) {
        _mm_sfence();   // non-temporal stores are unordered until the fence: visible before returning to DMA or caller
    }
#else
    (void) did_stream;
#endif
}

// scoped worker pool for one flush_async(): spawns (n_threads - 1) workers once per flush rather than per (band, group)
// so a multi-band state save/restore does not pay dozens of OS thread creations and joins, and leaves zero background
// threads alive once the flush returns.
class llama_state_copy_pool {
public:
    explicit llama_state_copy_pool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        if (n_threads_ > 1) {
            workers_.reserve((size_t) (n_threads_ - 1));
            for (int w = 1; w < n_threads_; ++w) {
                workers_.emplace_back([this, w]() { worker_main(w); });
            }
        }
    }

    ~llama_state_copy_pool() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                stop_ = true;
            }
            cv_work_.notify_all();
            for (auto & th : workers_) {
                th.join();
            }
        }
    }

    void run(const std::vector<llama_state_copy_slice> & slices, size_t i0, size_t i1, int n_threads) {
        if (i0 >= i1) {
            return;
        }
        if (n_threads == 0) {   // LLAMA_STATE_COPY_THREADS=0: plain single-threaded memcpy (copy0 A/B arm)
            size_t total = 0;
            for (size_t i = i0; i < i1; ++i) {
                total += slices[i].n_rows * slices[i].row_bytes;
            }
            llama_state_copy_slices_range(slices, i0, i1, 0, total, /*use_stream=*/false);
            return;
        }
        size_t total = 0;
        for (size_t i = i0; i < i1; ++i) {
            total += slices[i].n_rows * slices[i].row_bytes;
        }
        const int active = std::min(n_threads_, std::max(1, n_threads));
        if (active <= 1 || total < (64u << 10)) {
            llama_state_copy_slices_range(slices, i0, i1, 0, total, /*use_stream=*/true);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            job_slices_ = &slices;
            job_i0_     = i0;
            job_i1_     = i1;
            job_total_  = total;
            job_active_ = active;
            pending_    = active - 1;
            ++job_gen_;
        }
        cv_work_.notify_all();
        llama_state_copy_slices_range(slices, i0, i1, 0, total / (size_t) active, /*use_stream=*/true);
        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [this]() { return pending_ == 0; });
    }

private:
    void worker_main(int w) {
        uint64_t seen = 0;
        while (true) {
            const std::vector<llama_state_copy_slice> * slices = nullptr;
            size_t i0 = 0, i1 = 0, total = 0;
            int active = 1;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [this, seen]() { return stop_ || job_gen_ != seen; });
                if (stop_) {
                    return;
                }
                seen   = job_gen_;
                slices = job_slices_;
                i0     = job_i0_;
                i1     = job_i1_;
                total  = job_total_;
                active = job_active_;
            }
            if (w < active) {
                const size_t b_beg = (total * (size_t) w) / (size_t) active;
                const size_t b_end = (total * (size_t) (w + 1)) / (size_t) active;
                llama_state_copy_slices_range(*slices, i0, i1, b_beg, b_end, /*use_stream=*/true);
                std::lock_guard<std::mutex> lk(mtx_);
                if (--pending_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int                      n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex               mtx_;
    std::condition_variable  cv_work_;
    std::condition_variable  cv_done_;
    bool                     stop_       = false;
    uint64_t                 job_gen_    = 0;
    int                      pending_    = 0;
    int                      job_active_ = 1;
    const std::vector<llama_state_copy_slice> * job_slices_ = nullptr;
    size_t                   job_i0_     = 0;
    size_t                   job_i1_     = 0;
    size_t                   job_total_  = 0;
};

// Bounded band plan for streaming arbitrary-size states through fixed-budget per-device pinned regions.
// Each device j holds at most `max_dev_need[j]` bytes per slot, and `n_slots * sum_j(max_dev_need[j]) <= max_bytes`
// by construction (splitting oversized individual slices along rows or 64-byte-aligned 1-D chunks).  The per-region
// allocation is still rounded up to state_stage_dev's 16 MiB grow-only granule, so the cap bounds the staged bytes,
// not the underlying allocation.
struct llama_state_band_plan {
    std::vector<llama_context::state_stage_slice> slices;
    std::vector<ggml_backend_t>                   readers;
    std::vector<ggml_tensor *>                    simple_t;
    std::vector<size_t>                           band_first;    // slice start index of each band (size = n_bands + 1)
    std::vector<size_t>                           max_dev_need;  // per-device max bytes needed in any single band
    size_t                                        n_slots = 1;   // 1 = single slot; 2 = ping-pong double buffer
};

static llama_state_band_plan llama_state_build_bands(
        std::vector<llama_context::state_stage_slice> && slices_in,
        std::vector<ggml_backend_t> && readers_in,
        std::vector<ggml_tensor *> && simple_t_in,
        const std::vector<size_t> & needs_in,
        size_t total, size_t max_bytes, size_t n_slots_want) {
    llama_state_band_plan plan;
    const size_t n_dev = needs_in.size();
    if (total <= max_bytes) {
        plan.slices       = std::move(slices_in);
        plan.readers      = std::move(readers_in);
        plan.simple_t     = std::move(simple_t_in);
        plan.band_first   = { 0, plan.slices.size() };
        plan.max_dev_need = needs_in;
        plan.n_slots      = 1;
        return plan;
    }

    const size_t n_slots = std::max<size_t>(1, n_slots_want);
    // `max_bytes` is a MiB-granular env value (>= 1 MiB when positive); the 64-byte floor only guards degenerate
    // divides and still lets n_slots * sum_j(max_dev_need[j]) stay <= max_bytes for every reachable setting.
    const size_t dev_cap = std::max<size_t>(64, max_bytes / (n_slots * std::max<size_t>(1, n_dev)));

    plan.slices.reserve(slices_in.size());
    plan.readers.reserve(readers_in.size());
    plan.simple_t.reserve(simple_t_in.size());

    // Step 1: split any individual slice larger than `dev_cap` along rows (or 64B-aligned byte chunks if 1 row > cap)
    for (size_t si = 0; si < slices_in.size(); ++si) {
        const auto & sl = slices_in[si];
        const size_t sb = sl.n_rows * sl.size;
        if (sb <= dev_cap) {
            plan.slices.push_back(sl);
            plan.readers.push_back(readers_in[si]);
            plan.simple_t.push_back(simple_t_in[si]);
        } else if (sl.size <= dev_cap) {
            const size_t max_rows = std::max<size_t>(1, dev_cap / sl.size);
            for (size_t r0 = 0; r0 < sl.n_rows; r0 += max_rows) {
                const size_t cr = std::min(max_rows, sl.n_rows - r0);
                auto sub = sl;
                sub.src_off += r0 * sl.src_pitch;
                sub.dst_off += r0 * sl.dst_pitch;
                sub.n_rows   = cr;
                plan.slices.push_back(sub);
                plan.readers.push_back(readers_in[si]);
                plan.simple_t.push_back(simple_t_in[si]);
            }
        } else {
            const size_t chunk_cap = std::max<size_t>(64, dev_cap & ~size_t(63));
            for (size_t r0 = 0; r0 < sl.n_rows; ++r0) {
                for (size_t off = 0; off < sl.size; off += chunk_cap) {
                    const size_t cb = std::min(chunk_cap, sl.size - off);
                    auto sub = sl;
                    sub.src_off   = sl.src_off + r0 * sl.src_pitch + off;
                    sub.dst_off   = sl.dst_off + r0 * sl.dst_pitch + off;
                    sub.size      = cb;
                    sub.src_pitch = cb;
                    sub.dst_pitch = cb;
                    sub.n_rows    = 1;
                    plan.slices.push_back(sub);
                    plan.readers.push_back(readers_in[si]);
                    plan.simple_t.push_back(simple_t_in[si]);
                }
            }
        }
    }

    // Step 2: pack sub-slices into bands, bounding every device's usage per band to <= dev_cap
    plan.band_first.push_back(0);
    plan.max_dev_need.assign(n_dev, 0);
    std::vector<size_t> cur_need(n_dev, 0);
    size_t cur_total = 0;
    for (size_t i = 0; i < plan.slices.size(); ++i) {
        auto & sub = plan.slices[i];
        const size_t nb = sub.n_rows * sub.size;
        if (cur_total > 0 && cur_need[sub.device] + nb > dev_cap) {
            for (size_t j = 0; j < n_dev; ++j) {
                plan.max_dev_need[j] = std::max(plan.max_dev_need[j], cur_need[j]);
                cur_need[j] = 0;
            }
            cur_total = 0;
            plan.band_first.push_back(i);
        }
        sub.pack_off = cur_need[sub.device];
        cur_need[sub.device] += nb;
        cur_total += nb;
    }
    for (size_t j = 0; j < n_dev; ++j) {
        plan.max_dev_need[j] = std::max(plan.max_dev_need[j], cur_need[j]);
    }
    plan.band_first.push_back(plan.slices.size());
    plan.n_slots = (plan.band_first.size() - 1 > 1) ? n_slots : 1;
    return plan;
}

static void llama_state_sync_all(const std::vector<ggml_backend_t> & bks) {
    std::vector<ggml_backend_t> done;
    for (ggml_backend_t b : bks) {
        if (std::find(done.begin(), done.end(), b) == done.end()) {
            ggml_backend_synchronize(b);
            done.push_back(b);
        }
    }
}

// one piece of a device-state copy, as byte ranges into two tensors
struct llama_state_copy_job {
    ggml_tensor * src;
    ggml_tensor * dst;
    size_t        src_off;
    size_t        dst_off;
    size_t        n;
};

// Fold (r157, TODO #110): a copy between two meta buffers has to go through the host (a meta buffer has no
// `.cpy_tensor`), and `ggml_backend_tensor_copy`'s fallback does it one piece at a time through a *pageable*
// `malloc` with a synchronize per piece.  The device-state path copies one piece per (layer, K/V) per cell
// range, so a 1024-token 2-slot state is ~130 pieces: measured 2.23 s to save and 2.28 s to restore 213.6 MiB
// (~100 MB/s) against 21.9/38.9 ms for the same bytes over the host path.  Queue one band of pieces through the
// context's pinned state stage and synchronize once per band instead: 14.7/17.2 ms, i.e. 150x, and the
// single-device arm (which copies on the device and never reaches this) is unchanged at 3.0/3.2 ms.
// Returns false when the caller must take its own path (no context, no pinned host buffer type, LLAMA_STATE_
// STAGE_MIB=0 which is the A/B arm).
static bool llama_state_copy_staged(llama_context * lctx, const std::vector<llama_state_copy_job> & jobs) {
    static const size_t band_max = [] {
        const char * e = getenv("LLAMA_STATE_STAGE_MIB");
        return e != nullptr ? (size_t) strtoull(e, nullptr, 10) << 20 : (size_t) 64 << 20;
    }();
    if (lctx == nullptr || jobs.empty() || band_max == 0) {
        return false;
    }
    std::vector<ggml_backend_t> bks(2*jobs.size(), nullptr);
    for (size_t i = 0; i < jobs.size(); ++i) {
        if ((bks[2*i + 0] = lctx->state_backend(jobs[i].src)) == nullptr ||
            (bks[2*i + 1] = lctx->state_backend(jobs[i].dst)) == nullptr) {
            return false;
        }
    }
    struct band_piece {
        size_t   job;
        size_t   n;
        size_t   pos;
        uint8_t * data;
    };
    std::vector<band_piece>     band;
    std::vector<ggml_backend_t> band_bks;
    size_t pos = 0;
    // a band is a run of whole pieces: a piece is only ever a window the backends accept (a tensor or a view of
    // it), so it is never cut.  A single piece larger than the band gets a band of its own.
    auto flush = [&]() {
        size_t need = 0;
        for (const auto & b : band) {
            need += b.n;
        }
        uint8_t * stage = lctx->state_stage_dev(0, need);
        if (stage == nullptr) {
            return false;
        }
        for (auto & b : band) {
            b.data = stage + b.pos;
        }
        band_bks.clear();
        for (const auto & b : band) {
            const auto & j = jobs[b.job];
            ggml_backend_tensor_get_async(bks[2*b.job + 0], j.src, b.data, j.src_off, b.n);
            if (std::find(band_bks.begin(), band_bks.end(), bks[2*b.job + 0]) == band_bks.end()) {
                band_bks.push_back(bks[2*b.job + 0]);
            }
        }
        llama_state_sync_all(band_bks);
        for (const auto & b : band) {
            const auto & j = jobs[b.job];
            ggml_backend_tensor_set_async(bks[2*b.job + 1], j.dst, b.data, j.dst_off, b.n);
            if (std::find(band_bks.begin(), band_bks.end(), bks[2*b.job + 1]) == band_bks.end()) {
                band_bks.push_back(bks[2*b.job + 1]);
            }
        }
        llama_state_sync_all(band_bks);   // also what makes the stage reusable by the next band
        band.clear();
        pos = 0;
        return true;
    };
    for (size_t i = 0; i < jobs.size(); ++i) {
        if (pos > 0 && pos + jobs[i].n > band_max && !flush()) {
            return false;
        }
        band.push_back({ i, jobs[i].n, pos, nullptr });
        pos += jobs[i].n;
    }
    return band.empty() || flush();
}

// whether a (tensor, offset, size) window is one the backend serves directly.  A meta buffer's setter/reader
// splices a window aligned to the tensor's own layout with one strided copy per device; a view of the piece is
// correct for anything else but walks its split state row by row (measured: 4.5 ms vs 0.15 ms for 2 MiB), so
// the copy stays on the tensor itself whenever it can.  `nb[1]` is the coarsest of those units, hence the test.
static bool llama_state_copy_window_ok(const ggml_tensor * t, size_t off, size_t n) {
    const size_t unit = t->nb[1] != 0 ? t->nb[1] : 1;
    return off % unit == 0 && n % unit == 0;
}

// whether a copy into `buf` has to be staged: the destination cannot copy on device (the meta backend), so
// `ggml_backend_tensor_copy` would take its own pageable bounce
static bool llama_state_copy_bounces(ggml_backend_buffer_t buf) {
    ggml_backend_dev_t dev = buf != nullptr ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) : nullptr;
    return dev != nullptr && ggml_backend_dev_is_meta(dev);
}

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len, llama_context * lctx = nullptr) : ptr(p), base_ptr(p), buf_size(len), lctx(lctx) {}

    // The batched save: every piece's destination is the packed region of the device that fills it, so the copy is
    // tight (one 1-D DMA per piece per device instead of one per row) and the interleave moves out of the DMA
    // descriptor into the host splice below -- which is how the 2-D D2H (and the peer grant it needs, INVARIANTS r364)
    // stops existing for these destinations by construction rather than by a refusal path.  A non-split output device
    // (`-sm layer`, one GPU) is one region and one whole-window copy per window: the same machinery, one piece class
    // (r498 removed the second destination path; the region r96 allocated is region 0 of this set).
    //
    // The structure is one level down from that old single-region path (same group plan, same
    // one-event-per-(backend, group), same group -> copy-out order): a group's copies are its windows' pieces instead
    // of its windows.  False = NOT TAKEN and nothing copied: the destructor then takes the per-tensor path.
    bool flush_async() {
        if (lctx == nullptr || winfos.empty()) {
            return false;
        }
        size_t total = 0;
        for (const auto & w : winfos) {
            total += w.size;
        }
        if (!llama_state_async_enabled(total)) {
            return false;
        }

        const size_t max_bytes   = llama_state_async_max_bytes();
        const bool   need_banded = total > max_bytes;

        std::vector<llama_context::state_stage_window> wins(winfos.size());
        std::vector<size_t> data_offsets(winfos.size());
        for (size_t i = 0; i < winfos.size(); ++i) {
            wins[i] = { winfos[i].tensor, winfos[i].offset, winfos[i].size };
            data_offsets[i] = winfos[i].data_offset;
        }
        std::vector<llama_context::state_stage_slice> slices_raw;
        std::vector<size_t> needs_raw;
        std::vector<ggml_backend_t> readers_raw;
        std::vector<ggml_tensor *> simple_t_raw;
        if (!lctx->state_stage_dev_begin(wins, slices_raw, needs_raw, readers_raw, simple_t_raw, /*alloc_regions=*/!need_banded) || slices_raw.empty()) {
            return false;
        }

        const size_t n_dev_raw = needs_raw.size();
        // Check whether all reader backends support events so multi-band saves can ping-pong across 2 disjoint slots
        // (slot 0 uses event indices [0..half_ev), slot 1 uses [half_ev..2*half_ev), zero extra events or pinned RAM).
        const size_t half_ev = llama_context::n_state_pipe_events / 2;
        bool can_ping_pong = need_banded && half_ev >= 2 && max_bytes >= 2 * std::max<size_t>(1, n_dev_raw) * (1u << 20);
        if (can_ping_pong) {
            std::vector<ggml_backend_t> probe_bks;
            for (ggml_backend_t bk : readers_raw) {
                if (std::find(probe_bks.begin(), probe_bks.end(), bk) == probe_bks.end()) {
                    probe_bks.push_back(bk);
                    for (size_t e = 0; e < 2 * half_ev; ++e) {
                        if (lctx->state_pipe_event(bk, e) == nullptr) {
                            can_ping_pong = false;
                            break;
                        }
                    }
                    if (!can_ping_pong) {
                        break;
                    }
                }
            }
        }

        llama_state_band_plan plan = llama_state_build_bands(
                std::move(slices_raw), std::move(readers_raw), std::move(simple_t_raw),
                needs_raw, total, max_bytes, /*n_slots_want=*/can_ping_pong ? 2 : 1);
        const size_t n_dev   = plan.max_dev_need.size();
        const size_t n_bands = plan.band_first.size() - 1;

        std::vector<size_t> slot_stride(n_dev, 0);
        std::vector<uint8_t *> reg(n_dev, nullptr);
        for (size_t j = 0; j < n_dev; ++j) {
            if (plan.max_dev_need[j] == 0) {
                continue;
            }
            slot_stride[j] = (plan.max_dev_need[j] + 63) & ~size_t(63);
            const size_t req_bytes = plan.n_slots > 1 ? plan.n_slots * slot_stride[j] : plan.max_dev_need[j];
            if ((reg[j] = lctx->state_stage_dev(j, req_bytes)) == nullptr) {
                return false;
            }
        }

        static const bool st_timing = getenv("LLAMA_STATE_TIMING") != nullptr;
        const int n_copy_threads = llama_state_copy_threads(total);
        llama_state_copy_pool copy_pool(n_copy_threads > 1 ? n_copy_threads : 0);

        const int64_t t_start = ggml_time_us();
        int64_t us_enq_total  = 0;
        int64_t us_copy_total = 0;
        size_t  n_grp_total   = 0;
        size_t  n_copy_slices_total = 0;

        struct save_slot_state {
            bool   active = false;
            bool   piped  = false;
            size_t n_grp  = 0;
            std::vector<llama_state_copy_slice> copy_slices;
            std::vector<size_t>                 copy_grp;
            std::vector<std::vector<std::pair<ggml_backend_t, ggml_backend_event_t>>> grp_ev;
        };
        std::array<save_slot_state, 2> slot_st;
        std::vector<size_t> bsizes;
        std::vector<ggml_backend_t> band_readers;
        const size_t max_grp_per_band = plan.n_slots > 1 ? half_ev : llama_context::n_state_pipe_events;

        auto enqueue_band = [&](size_t b) {
            const size_t s0   = plan.band_first[b];
            const size_t s1   = plan.band_first[b + 1];
            const size_t n_bs = s1 - s0;
            const size_t slot = plan.n_slots > 1 ? (b & 1) : 0;
            auto & st = slot_st[slot];
            st.active = false;
            if (n_bs == 0) {
                return;
            }

            bsizes.resize(n_bs);
            size_t band_bytes = 0;
            band_readers.clear();
            for (size_t k = 0; k < n_bs; ++k) {
                const auto & sl = plan.slices[s0 + k];
                bsizes[k] = sl.n_rows * sl.size;
                band_bytes += bsizes[k];
                ggml_backend_t bk = plan.readers[s0 + k];
                if (std::find(band_readers.begin(), band_readers.end(), bk) == band_readers.end()) {
                    band_readers.push_back(bk);
                }
            }

            const std::vector<size_t> grp = llama_state_pipe_groups(bsizes, band_bytes, max_grp_per_band);
            const size_t n_grp = grp.size() - 1;
            n_grp_total += n_grp;

            const size_t ev_base = plan.n_slots > 1 ? slot * half_ev : 0;
            st.grp_ev.assign(n_grp, {});
            bool piped = (plan.n_slots > 1) || (n_grp > 1);
            for (size_t g = 0; piped && g < n_grp; ++g) {
                for (size_t k = grp[g]; piped && k < grp[g + 1]; ++k) {
                    ggml_backend_t bk = plan.readers[s0 + k];
                    bool seen = false;
                    for (const auto & be : st.grp_ev[g]) {
                        seen = seen || be.first == bk;
                    }
                    if (!seen) {
                        ggml_backend_event_t ev = lctx->state_pipe_event(bk, ev_base + g);
                        piped = ev != nullptr;
                        st.grp_ev[g].emplace_back(bk, ev);
                    }
                }
            }

            const int64_t t_enq = ggml_time_us();
            for (size_t g = 0; g < n_grp; ++g) {
                for (size_t k = grp[g]; k < grp[g + 1]; ++k) {
                    const size_t si = s0 + k;
                    const auto & sl = plan.slices[si];
                    uint8_t * stage_dst = reg[sl.device] + slot * slot_stride[sl.device] + sl.pack_off;
                    // destination pitch == size: the tight 1-D copy whose source the device owns
                    ggml_backend_tensor_get_2d_async(plan.readers[si], plan.simple_t[si], stage_dst,
                            sl.src_off, sl.size, sl.n_rows, sl.src_pitch, sl.size);
                }
                if (piped) {
                    for (const auto & be : st.grp_ev[g]) {
                        ggml_backend_event_record(be.second, be.first);
                    }
                }
            }
            if (!piped) {
                llama_state_sync_all(band_readers);
            }

            // compact 2-D host splice descriptors (zero per-row vector materialization)
            st.copy_slices.clear();
            st.copy_slices.reserve(n_bs);
            st.copy_grp.assign(n_grp + 1, 0);
            for (size_t g = 0; g < n_grp; ++g) {
                st.copy_grp[g] = st.copy_slices.size();
                for (size_t k = grp[g]; k < grp[g + 1]; ++k) {
                    const auto & sl = plan.slices[s0 + k];
                    const uint8_t * src = reg[sl.device] + slot * slot_stride[sl.device] + sl.pack_off;
                    uint8_t * dst = base_ptr + data_offsets[sl.window] + sl.dst_off;
                    llama_state_copy_slice_push(st.copy_slices, dst, src, sl.size, sl.n_rows, sl.dst_pitch, sl.size);
                }
            }
            st.copy_grp[n_grp] = st.copy_slices.size();
            n_copy_slices_total += st.copy_slices.size();
            st.piped  = piped;
            st.n_grp  = n_grp;
            st.active = true;
            us_enq_total += (ggml_time_us() - t_enq);
        };

        auto drain_band = [&](size_t b) {
            const size_t slot = plan.n_slots > 1 ? (b & 1) : 0;
            auto & st = slot_st[slot];
            if (!st.active) {
                return;
            }
            const int64_t t_copy = ggml_time_us();
            for (size_t g = 0; g < st.n_grp; ++g) {
                if (st.piped) {
                    for (const auto & be : st.grp_ev[g]) {
                        ggml_backend_event_synchronize(be.second);
                    }
                }
                copy_pool.run(st.copy_slices, st.copy_grp[g], st.copy_grp[g + 1], n_copy_threads);
            }
            st.active = false;
            us_copy_total += (ggml_time_us() - t_copy);
        };

        if (plan.n_slots > 1) {
            if (n_bands > 0) {
                enqueue_band(0);
            }
            for (size_t b = 0; b < n_bands; ++b) {
                if (b + 1 < n_bands) {
                    enqueue_band(b + 1);
                }
                drain_band(b);
            }
        } else {
            for (size_t b = 0; b < n_bands; ++b) {
                enqueue_band(b);
                drain_band(b);
            }
        }

        if (st_timing) {
            size_t n_aligned = 0, n_tight = 0, n_one = 0, n_strided = 0, n_strided_rows = 0;
            for (const auto & w : winfos) {
                n_aligned += llama_state_copy_window_ok(w.tensor, w.offset, w.size) ? 1 : 0;
            }
            size_t pinned_sum = 0;
            for (size_t j = 0; j < n_dev; ++j) {
                pinned_sum += plan.n_slots > 1 ? plan.n_slots * slot_stride[j] : plan.max_dev_need[j];
            }
            for (const auto & sl : plan.slices) {
                if (sl.n_rows == 1) {
                    n_one++;
                } else if (sl.src_pitch == sl.size) {
                    n_tight++;
                } else {
                    n_strided++;
                    n_strided_rows += sl.n_rows;
                }
            }
            LLAMA_LOG_INFO("state stage: %zu windows, %.1f MiB, per-device %zu piece(s) in %zu region(s) (%zu band(s), "
                           "%zu slot(s), max_need %.1f MiB): tight %zu + one-row %zu + strided %zu; per-row copies expected %zu; "
                           "host-copy %zu slice(s), row-aligned %zu/%zu\n",
                           winfos.size(), total / 1048576.0, plan.slices.size(), n_dev, n_bands, plan.n_slots,
                           pinned_sum / 1048576.0, n_tight, n_one, n_strided, n_strided_rows,
                           n_copy_slices_total, n_aligned, winfos.size());
            if (n_tight + n_one == 0) {
                LLAMA_LOG_WARN("%s: VACUOUS arm: none of this flush's %zu pieces is tight or one-row, so the "
                        "packed destination changed nothing here\n", __func__, plan.slices.size());
            }
            const int64_t t_end = ggml_time_us();
            LLAMA_LOG_INFO("state get: %zu pieces, %.1f MiB in %zu band(s) (%zu group(s)): enqueue %.2f ms, copy+wait %.2f ms "
                           "(%.1f GiB/s), total %.2f ms\n", winfos.size(), total / 1048576.0, n_bands, n_grp_total,
                           us_enq_total / 1e3, us_copy_total / 1e3,
                           total / 1073741824.0 / std::max(1e-6, (t_end - t_start) / 1e6), (t_end - t_start) / 1e3);
        }
        return true;
    }

    ~llama_io_write_host() {
        if (flush_async()) {
            return;
        }
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_context * lctx = nullptr;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len, llama_context * lctx = nullptr) : ptr(p), base_ptr(p), lctx(lctx), buf_size(len) {}

    // The batched restore: the caller's blob is SPLICED into the region of the device that owns each piece (one
    // contiguous copy per piece per row -- the interleave the blob carries and the packed region does not), then each
    // piece is written from that region.  Pack a group, queue that group's writes, so the next group's pack overlaps
    // the previous group's transfer; one backend sync at the end (the restore needs no events -- nothing is copied out
    // of a region by the host afterwards).  A non-split output device is one region and one whole-window piece per
    // window: the same machinery (r498 removed the second destination path).
    //
    // Where a piece's rows are contiguous inside its device's slice (`src_pitch == size`, the single-segment case) the
    // write is ONE 1-D H2D of `n_rows * size` bytes; so is a one-row piece, which is every piece of a non-split
    // flush.  Only a multi-row piece whose device rows are strided takes the 2-D form, which is the class the split
    // itself makes un-tightenable (INVARIANTS r379-wip).  False = NOT TAKEN and nothing written: the destructor then
    // takes the per-tensor path.
    bool flush_async() {
        static const bool on = [] { const char * e = getenv("LLAMA_STATE_ASYNC_READ"); return e == nullptr || atoi(e) != 0; }();
        if (!on || lctx == nullptr || rinfos.empty()) {
            return false;
        }
        size_t total = 0;
        for (const auto & r : rinfos) {
            total += r.size;
        }
        if (!llama_state_async_enabled(total)) {
            return false;
        }

        const size_t max_bytes   = llama_state_async_max_bytes();
        const bool   need_banded = total > max_bytes;

        std::vector<llama_context::state_stage_window> wins(rinfos.size());
        std::vector<size_t> data_offsets(rinfos.size());
        for (size_t i = 0; i < rinfos.size(); ++i) {
            wins[i] = { rinfos[i].tensor, rinfos[i].offset, rinfos[i].size };
            data_offsets[i] = rinfos[i].data_offset;
        }
        std::vector<llama_context::state_stage_slice> slices_raw;
        std::vector<size_t> needs_raw;
        std::vector<ggml_backend_t> readers_raw;
        std::vector<ggml_tensor *> simple_t_raw;
        if (!lctx->state_stage_dev_begin(wins, slices_raw, needs_raw, readers_raw, simple_t_raw, /*alloc_regions=*/!need_banded) || slices_raw.empty()) {
            return false;
        }

        const size_t n_dev = needs_raw.size();
        // Check whether all write backends (including mirrored targets) support events for 2-slot ping-pong overlap
        bool can_ping_pong = need_banded && max_bytes >= 2 * std::max<size_t>(1, n_dev) * (1u << 20);
        if (can_ping_pong) {
            std::vector<ggml_backend_t> probe_bks;
            auto check_bk = [&](ggml_backend_t bk) {
                if (bk == nullptr) {
                    return;
                }
                if (std::find(probe_bks.begin(), probe_bks.end(), bk) == probe_bks.end()) {
                    probe_bks.push_back(bk);
                    if (lctx->state_pipe_event(bk, 0) == nullptr || lctx->state_pipe_event(bk, 1) == nullptr) {
                        can_ping_pong = false;
                    }
                }
            };
            for (size_t si = 0; can_ping_pong && si < slices_raw.size(); ++si) {
                check_bk(readers_raw[si]);
                if (slices_raw[si].mirrored && n_dev > 1) {
                    const ggml_backend_t meta_bk = lctx->state_backend(rinfos[slices_raw[si].window].tensor);
                    for (size_t dj = 0; can_ping_pong && dj < n_dev; ++dj) {
                        if (dj == slices_raw[si].device || meta_bk == nullptr) {
                            continue;
                        }
                        ggml_backend_t      dev_bk = nullptr;
                        const ggml_tensor * st     = nullptr;
                        if (ggml_backend_meta_split_reader(meta_bk, rinfos[slices_raw[si].window].tensor, dj, &dev_bk, &st) && st != nullptr) {
                            check_bk(dev_bk);
                        }
                    }
                }
            }
        }

        llama_state_band_plan plan = llama_state_build_bands(
                std::move(slices_raw), std::move(readers_raw), std::move(simple_t_raw),
                needs_raw, total, max_bytes, /*n_slots_want=*/can_ping_pong ? 2 : 1);
        const size_t n_bands = plan.band_first.size() - 1;

        std::vector<size_t> slot_stride(n_dev, 0);
        std::vector<uint8_t *> reg(n_dev, nullptr);
        for (size_t j = 0; j < n_dev; ++j) {
            if (plan.max_dev_need[j] == 0) {
                continue;
            }
            slot_stride[j] = (plan.max_dev_need[j] + 63) & ~size_t(63);
            const size_t req_bytes = plan.n_slots > 1 ? plan.n_slots * slot_stride[j] : plan.max_dev_need[j];
            if ((reg[j] = lctx->state_stage_dev(j, req_bytes)) == nullptr) {
                return false;
            }
        }

        static const bool st_timing = getenv("LLAMA_STATE_TIMING") != nullptr;
        const int n_copy_threads = llama_state_copy_threads(total);
        llama_state_copy_pool copy_pool(n_copy_threads > 1 ? n_copy_threads : 0);

        std::vector<ggml_backend_t> all_writers;
        std::vector<ggml_backend_t> band_writers;
        std::array<std::vector<std::pair<ggml_backend_t, ggml_backend_event_t>>, 2> slot_pending;
        std::vector<size_t> bsizes;
        std::vector<llama_state_copy_slice> copy_slices;
        std::vector<size_t> copy_grp;
        size_t n_grp_total = 0;
        size_t n_copy_slices_total = 0;

        const int64_t t_pack = ggml_time_us();
        for (size_t b = 0; b < n_bands; ++b) {
            const size_t s0   = plan.band_first[b];
            const size_t s1   = plan.band_first[b + 1];
            const size_t n_bs = s1 - s0;
            if (n_bs == 0) {
                continue;
            }
            const size_t slot = plan.n_slots > 1 ? (b & 1) : 0;

            // Wait for any previous band that read from this slot before overwriting it
            if (!slot_pending[slot].empty()) {
                for (const auto & be : slot_pending[slot]) {
                    ggml_backend_event_synchronize(be.second);
                }
                slot_pending[slot].clear();
            }

            bsizes.resize(n_bs);
            size_t band_bytes = 0;
            for (size_t k = 0; k < n_bs; ++k) {
                const auto & sl = plan.slices[s0 + k];
                bsizes[k] = sl.n_rows * sl.size;
                band_bytes += bsizes[k];
            }
            const std::vector<size_t> grp = llama_state_pipe_groups(bsizes, band_bytes);
            const size_t n_grp = grp.size() - 1;
            n_grp_total += n_grp;

            // compact inverse 2-D host splice descriptors into this slot of each device's pinned region
            copy_slices.clear();
            copy_slices.reserve(n_bs);
            copy_grp.assign(n_grp + 1, 0);
            for (size_t g = 0; g < n_grp; ++g) {
                copy_grp[g] = copy_slices.size();
                for (size_t k = grp[g]; k < grp[g + 1]; ++k) {
                    const auto & sl = plan.slices[s0 + k];
                    uint8_t * dst = reg[sl.device] + slot * slot_stride[sl.device] + sl.pack_off;
                    const uint8_t * src = base_ptr + data_offsets[sl.window] + sl.dst_off;
                    llama_state_copy_slice_push(copy_slices, dst, src, sl.size, sl.n_rows, sl.size, sl.dst_pitch);
                }
            }
            copy_grp[n_grp] = copy_slices.size();
            n_copy_slices_total += copy_slices.size();

            band_writers.clear();
            auto track_writer = [&](ggml_backend_t wbk) {
                if (std::find(band_writers.begin(), band_writers.end(), wbk) == band_writers.end()) {
                    band_writers.push_back(wbk);
                }
                if (std::find(all_writers.begin(), all_writers.end(), wbk) == all_writers.end()) {
                    all_writers.push_back(wbk);
                }
            };

            for (size_t g = 0; g < n_grp; ++g) {
                copy_pool.run(copy_slices, copy_grp[g], copy_grp[g + 1], n_copy_threads);
                for (size_t k = grp[g]; k < grp[g + 1]; ++k) {
                    const size_t si = s0 + k;
                    const auto & sl = plan.slices[si];
                    uint8_t * src = reg[sl.device] + slot * slot_stride[sl.device] + sl.pack_off;
                    const size_t n_dev_write = sl.mirrored ? n_dev : 1;   // a replicated run must reach every copy
                    for (size_t dj = 0; dj < n_dev_write; ++dj) {
                        const size_t j = sl.mirrored ? dj : sl.device;
                        ggml_backend_t       wbk = plan.readers[si];
                        ggml_tensor *        wt  = plan.simple_t[si];
                        if (sl.mirrored && j != sl.device) {
                            const ggml_backend_t meta_bk = lctx->state_backend(rinfos[sl.window].tensor);
                            ggml_backend_t       dev_bk  = nullptr;
                            const ggml_tensor *  st      = nullptr;
                            if (meta_bk == nullptr ||
                                !ggml_backend_meta_split_reader(meta_bk, rinfos[sl.window].tensor, j, &dev_bk, &st) ||
                                st == nullptr) {
                                continue;   // no such slice on this device: nothing to repair there
                            }
                            wbk = dev_bk;
                            wt  = const_cast<ggml_tensor *>(st);
                        }
                        track_writer(wbk);
                        if (sl.src_pitch == sl.size || sl.n_rows == 1) {
                            // contiguous inside the device's own slice: one 1-D upload, no gather, no 2-D form
                            ggml_backend_tensor_set_async(wbk, wt, src, sl.src_off, sl.n_rows * sl.size);
                        } else {
                            ggml_backend_tensor_set_2d_async(wbk, wt, src, sl.src_off, sl.size,
                                    sl.n_rows, sl.src_pitch, sl.size);
                        }
                    }
                }
            }

            if (n_bands > 1) {
                if (plan.n_slots > 1) {
                    for (ggml_backend_t wbk : band_writers) {
                        ggml_backend_event_t ev = lctx->state_pipe_event(wbk, slot);
                        GGML_ASSERT(ev != nullptr);
                        ggml_backend_event_record(ev, wbk);
                        slot_pending[slot].emplace_back(wbk, ev);
                    }
                } else {
                    llama_state_sync_all(band_writers);
                }
            }
        }

        if (st_timing) {
            size_t n_aligned = 0, n_1d = 0, n_2d = 0, n_mirror = 0, pinned_sum = 0;
            for (const auto & r : rinfos) {
                n_aligned += llama_state_copy_window_ok(r.tensor, r.offset, r.size) ? 1 : 0;
            }
            for (size_t j = 0; j < n_dev; ++j) {
                pinned_sum += plan.n_slots > 1 ? plan.n_slots * slot_stride[j] : plan.max_dev_need[j];
            }
            for (const auto & sl : plan.slices) {
                n_mirror += sl.mirrored ? 1 : 0;
                if (sl.src_pitch == sl.size || sl.n_rows == 1) {
                    n_1d++;
                } else {
                    n_2d++;
                }
            }
            LLAMA_LOG_INFO("state stage: %zu windows, %.1f MiB, per-device %zu piece(s) in %zu region(s) (%zu band(s), "
                           "%zu slot(s), max_need %.1f MiB): 1-D %zu + 2-D %zu, replicated %zu; host-copy %zu slice(s), "
                           "row-aligned %zu/%zu (restore)\n",
                           rinfos.size(), total / 1048576.0, plan.slices.size(), n_dev, n_bands, plan.n_slots,
                           pinned_sum / 1048576.0, n_1d, n_2d, n_mirror, n_copy_slices_total, n_aligned, rinfos.size());
            LLAMA_LOG_INFO("state set: %zu pieces, %.1f MiB in %zu band(s) (%zu group(s)): pack+enqueue %.2f ms\n",
                           rinfos.size(), total / 1048576.0, n_bands, n_grp_total, (ggml_time_us() - t_pack) / 1e3);
        }
        llama_state_sync_all(all_writers);   // the regions are reused by the next state copy on this context
        return true;
    }

    ~llama_io_read_host() {
        if (flush_async()) {
            return;
        }
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    llama_context * lctx = nullptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs, llama_context * lctx = nullptr)
        : ptr(p), buf_size(len), mbufs(mbufs), lctx(lctx) {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            // the pieces have to bounce through the host when the copy buffer is on a meta device: stage a band at
            // a time instead of one pageable allocation + synchronize per piece (r157, TODO #110)
            std::vector<llama_state_copy_job> jobs;
            if (llama_state_copy_bounces(mbuf_cur.buf.get())) {
                jobs.reserve(mbuf_cur.org.size());
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    ggml_tensor * org = mbuf_cur.org[i];
                    ggml_tensor * src = org->view_src != nullptr ? org->view_src : org;
                    const size_t  off = org->view_src != nullptr ? org->view_offs : 0;
                    const size_t  n   = ggml_nbytes(org);
                    if (llama_state_copy_window_ok(src, off, n) && llama_state_copy_window_ok(mbuf_cur.cpy[i], 0, n)) {
                        jobs.push_back({ src, mbuf_cur.cpy[i], off, 0, n });
                    } else {
                        jobs.push_back({ org, mbuf_cur.cpy[i], 0, 0, n });
                    }
                }
            }
            if (!llama_state_copy_staged(lctx, jobs)) {
                // upstream's batched copy is the fallback (a meta buffer has no cpy_tensor_n, so it lands on the
                // per-tensor path - which is why the staged band above exists)
                std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
                std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
            }
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
    llama_context * lctx = nullptr;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs, llama_context * lctx = nullptr)
        : ptr(p), buf_size(len), mbufs(mbufs), lctx(lctx) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index, through the state stage when the device side bounces
                    std::vector<llama_state_copy_job> jobs1(mbuf_cur.cpy.size());
                    for (size_t i = 0; i < mbuf_cur.cpy.size(); ++i) {
                        jobs1[i] = { mbuf_cur.cpy[i], mbuf.org[i], 0, 0, ggml_nbytes(mbuf.org[i]) };
                    }
                    if (!llama_state_copy_bounces(mbuf_cur.buf.get()) || !llama_state_copy_staged(lctx, jobs1)) {
                        std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                        std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                        ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    }
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            // copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org) with a byte cursor.
            // Write and read enumerate the same logical data in the same order but may chunk it differently (even
            // with an equal number of tensors), e.g. save ranges [2,1] vs restore runs [1,2], so copy across
            // tensor boundaries rather than 1:1 by index.  The pieces are collected first: when the destination is
            // on a meta device the copy has to bounce through the host anyway, and staging a band of them through
            // the pinned state stage is what makes the restore fast (r157, TODO #110).
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            std::vector<llama_state_copy_job> jobs;
            jobs.reserve(mbuf_cur.cpy.size());

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                // the piece is handed to the backend as the tensor itself plus an offset: a meta buffer splices
                // an aligned window with one strided copy per device, while a view of the piece walks its split
                // state per row (measured 4.5 ms vs 0.15 ms for 2 MiB)
                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                ggml_tensor * dst_root     = dst_t->view_src != nullptr ? dst_t->view_src : dst_t;
                const size_t  dst_root_off = dst_t->view_src != nullptr ? dst_t->view_offs : 0;

                // a zero-length piece is nothing to copy: an empty cache tensor (a recurrent state with no
                // width, say) yields src/dst pieces of 0 bytes, and `dst_root` is the tensor the read view came
                // from -- so an empty pair can carry two different (empty) layouts and the copy's layout check
                // fails on a copy of zero bytes (test-llama-context's cp_*_s on minimax-01-moe).  The walk still
                // advances past it below, which is what keeps the cursor honest.
                if (n_copy != 0) {
                    jobs.push_back({ src_t, dst_root, src_off, dst_root_off + dst_off, n_copy });
                }

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            if (!llama_state_copy_bounces(mbuf_cur.buf.get()) || !llama_state_copy_staged(lctx, jobs)) {
                // a device that copies on its own needs two same-layout tensors, so a sub-range is expressed as
                // a view of the piece (the staged arm above hands the backend the window and its offset instead)
                for (const auto & job : jobs) {
                    if (job.src_off == 0 && job.dst_off == 0 &&
                        job.n == ggml_nbytes(job.src) && job.n == ggml_nbytes(job.dst)) {
                        ggml_backend_tensor_copy(job.src, job.dst);
                        continue;
                    }

                    const size_t   el   = ggml_element_size(job.src);
                    const int64_t n_el = (int64_t) (job.n / el);

                    auto * src_v = ggml_view_1d(ctx_scratch, job.src, n_el, job.src_off);
                    ggml_backend_view_init(src_v);
                    auto * dst_v = ggml_view_1d(ctx_scratch, job.dst, n_el, job.dst_off);
                    ggml_backend_view_init(dst_v);

                    ggml_backend_tensor_copy(src_v, dst_v);
                }
            }

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
    llama_context * lctx = nullptr;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size, this);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size, this);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id], this);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size, this);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    // upstream 679d8677b's shape (one host io, the ON_DEVICE switch inside the try, a throw instead of
    // the GGML_ASSERT); the delivery's `this` (its state-staging hook) is kept on both ctors
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size, this);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second, this);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

// The FA prefill staging arena (block 15) is a raw device allocation outside the compute-graph
// reserve, so llama_get_memory_breakdown (and therefore --fit) does not include it.  A live context
// reports what the arenas have actually grown to; the no_alloc (--fit) path reserves the bounded
// worst case the runtime can request for this context, so the fit cannot under-provision a deep
// prefill.  The provider is the CUDA backend (the only backend with this arena); every other
// backend returns 0.  `f16_kv_bytes` is the F16 attention-KV size the context could stage.
//
// The cache's K/V types are an argument because a pair the kernels read natively is never staged, so
// the reserve is 0 for it: the backend answers with the launcher's own predicate (issue #367 -- the
// flat reserve this used to charge on every quantized K cache cost a memory-tight 12 GiB card eight
// layers of offload and ~4x its decode rate, on the default `-ctk q8_0 -ctv q8_0` where nothing is
// converted at all).
static size_t llama_fattn_stage_accounting(ggml_backend_t backend, bool reserve, size_t f16_kv_bytes,
                                           ggml_type type_k, ggml_type type_v) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    if (reg == nullptr) {
        return 0;
    }
    if (!reserve) {
        auto used_fn = (size_t (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fattn_stage_used");
        return used_fn != nullptr ? used_fn(backend) : 0;
    }
    auto bound_fn = (size_t (*)(ggml_backend_t, int, int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fattn_stage_bound");
    if (bound_fn == nullptr) {
        return 0;
    }
    const size_t bound = bound_fn(backend, (int) type_k, (int) type_v);
    if (bound == 0) {
        return 0;                   // this device never prefill-stages
    }
    if (bound == std::numeric_limits<size_t>::max()) {
        return f16_kv_bytes;        // unbounded cap: reserve the realistic high-water mark
    }
    return std::min(bound, f16_kv_bytes);
}

// The op-offload H2D staging transport (block 06) is also a raw device allocation outside the compute
// reserve.  `reserve` (the --fit / no_alloc path) uses the worst-case bound for a model whose largest
// host-resident weight tensor is `max_table` bytes (the ring holds one table per slot); the live path
// reports what the ring has actually grown to.  Every non-CUDA backend returns 0.
static size_t llama_h2d_stage_accounting(ggml_backend_t backend, bool reserve, size_t max_table) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    if (reg == nullptr) {
        return 0;
    }
    if (!reserve) {
        auto used_fn = (size_t (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_stage_used");
        return used_fn != nullptr ? used_fn(backend) : 0;
    }
    auto bound_fn = (size_t (*)(ggml_backend_t, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_stage_bound");
    return bound_fn != nullptr ? bound_fn(backend, max_table) : 0;
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    // F16 attention-KV size the FA prefill staging could copy for this context (used only to bound
    // the fit's arena reserve; the cap is the hard bound).  Only the types the launcher stages
    // (anything a native-capable arm can read) are counted.
    const bool fa_stages =
            cparams.flash_attn && ((cparams.type_k != GGML_TYPE_F16 && cparams.type_k != GGML_TYPE_F32) ||
                                   (cparams.type_v != GGML_TYPE_F16 && cparams.type_v != GGML_TYPE_F32));
    size_t f16_kv_bytes = 0;
    if (model.no_alloc() && fa_stages) {
        for (uint32_t il = 0; il < model.hparams.n_layer_all; ++il) {
            f16_kv_bytes += (size_t) cparams.n_ctx * model.hparams.n_embd_k_gqa(il) * sizeof(ggml_fp16_t);
            f16_kv_bytes += (size_t) cparams.n_ctx * model.hparams.n_embd_v_gqa(il) * sizeof(ggml_fp16_t);
        }
    }

    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        const size_t max_host_table = model.max_host_weight_tensor_bytes();
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i] + llama_fattn_stage_accounting(backend, true, f16_kv_bytes, cparams.type_k, cparams.type_v)
                               + llama_h2d_stage_accounting(backend, true, max_host_table);
        }
    } else if (!sched_child) {
        // the compute buffers shared with the parent context are counted by the parent
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend) + llama_fattn_stage_accounting(backend, false, 0, cparams.type_k, cparams.type_v)
                               + llama_h2d_stage_accounting(backend, false, 0);
        }
    }
    return ret;
}

llama_test_moe_cache_borrow_info llama_context::moe_cache_borrow_info(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_info(dev) : llama_test_moe_cache_borrow_info{};
}

llama_test_moe_cache_host_info llama_context::moe_cache_host_info() const {
    return moe_cache ? moe_cache->host_info() : llama_test_moe_cache_host_info{};
}

size_t llama_context::moe_cache_borrow_size(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_size(dev) : 0;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model_l, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model_l->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model_l->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model_l->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // training keeps F32 activations, set before the reserve below
    if (cparams.act_type_req != GGML_TYPE_F32) {
        LLAMA_LOG_WARN("%s: act_type = %s is not used, training is not supported - using f32\n", __func__, ggml_type_name(cparams.act_type_req));
        cparams.act_type_req = GGML_TYPE_F32;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model_l->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model_l->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model_l->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model_l->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model_l->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model_l->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model_l->output,          param_filter, param_filter_ud);
    llama_set_param(model_l->output_b,        param_filter, param_filter_ud);
    llama_set_param(model_l->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model_l->cls,             param_filter, param_filter_ud);
    llama_set_param(model_l->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model_l->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model_l->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model_l->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model_l->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            const auto sel_params = graph_params(nullptr, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type), 0, sched.get());
            auto & arena = get_gf_res_prev(sel_params);
            auto * res = arena.res.get();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type), 0, sched.get());

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_invalidate();
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_rs_seq_replay             =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.mtp_draft_vocab             =*/ 0,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.type_act                    =*/ GGML_TYPE_F32,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.moe_cache_host_size         =*/ 0,
        /*.kv_offload_dir              =*/ nullptr,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.drop_compute_buffers        =*/ false,
        /*.pos_2d                      =*/ false,
        /*.two_lane_prefill            =*/ false,
        /*.bimodal                     =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
        /*.spec_draft_kv_window        =*/ 0,
        /*.kv_region_pool              =*/ 0,
        /*.kv_resident_cells           =*/ 0,
    };

    return result;
}

// True for the KV cache types whose flash-attention kernels have a native read path on the
// HIP/CUDA backends and can therefore be used with SPLIT_MODE_TENSOR (see the gate below).
// Keep in sync with ggml_cuda_fattn_kv_type_supported() in ggml/src/ggml-cuda/fattn.cu.
static bool llama_kv_type_has_native_fa(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
            return true;
        default:
            return false;
    }
}

static bool llama_kv_mixed_pair_supported(
        const llama_model * model,
        ggml_type           type_k,
        ggml_type           type_v) {
    // Query the assigned backend(s) for each attention layer to confirm that this build actually
    // compiled native mixed-KV support for (type_k, type_v) at head size 256.  This prevents
    // accepting a pair whose tile/MMA instances were compiled out of GGML_CUDA_FA_QUANTS and
    // would otherwise fall back silently to CPU for every FlashAttention node.
    const ggml_init_params init_params = {
        /*.mem_size   =*/ 16 * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(init_params);
    if (!ctx) {
        return false;
    }

    ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256,  16, 8, 1);
    ggml_tensor * k  = ggml_new_tensor_4d(ctx, type_k,        256, 256, 1, 1);
    ggml_tensor * v  = ggml_new_tensor_4d(ctx, type_v,        256, 256, 1, 1);
    ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 256,  16, 1, 1);
    ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f, 0.0f, 0.0f);

    ggml_tensor * qsa = nullptr;
    if (model->arch == LLM_ARCH_QWEN4EXP) {
        ggml_tensor * q1  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, 1, 1, 1);
        ggml_tensor * k1  = ggml_new_tensor_4d(ctx, type_k,        256, 1, 1, 1);
        ggml_tensor * v1  = ggml_new_tensor_4d(ctx, type_v,        256, 1, 1, 1);
        ggml_tensor * idx = ggml_new_tensor_4d(ctx, GGML_TYPE_I32,   1, 1, 1, 1);
        ggml_tensor * m1  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16,   1, 1, 1, 1);
        qsa = ggml_flash_attn_qsa(ctx, q1, k1, v1, idx, m1, 1.0f, 0.0f, nullptr, nullptr);
    }

    bool saw_device = false;
    bool all_ok     = true;
    for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
        if (!model->hparams.has_kv(il)) {
            continue;
        }
        ggml_backend_dev_t dev = model->dev_layer(il);
        if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            all_ok = false;
            break;
        }
        saw_device = true;
        if (!ggml_backend_dev_supports_op(dev, fa) || (qsa != nullptr && !ggml_backend_dev_supports_op(dev, qsa))) {
            all_ok = false;
            break;
        }
    }

    ggml_free(ctx);
    return saw_device && all_ok;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (llm_split_mode_is_tensor_like(model->split_mode())) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }

        // SPLIT_MODE_TENSOR runs the attention through the flash-attention kernels split across
        // the tensor-parallel devices. Those kernels have a native read path only for a subset of
        // quantized types (see llama_kv_type_has_native_fa below, which must mirror
        // ggml_cuda_fattn_kv_type_supported() in ggml/src/ggml-cuda/fattn.cu); for the rest
        // (the k-quants and the remaining i-quants) the graph cannot express a splittable
        // attention and the meta splitter aborts during reserve. This is only a problem when
        // the Meta device is actually used
        // (tensor split over >= 2 GPUs; a single-device "tensor" mode skips the Meta wrapper and
        // is fine).
        const bool use_meta_device =
            [&]() {
                for (const auto & dev : model->devices) {
                    if (dev.is_meta) {
                        return true;
                    }
                }
                return false;
            }();
        if (use_meta_device) {
            for (ggml_type type_kv : { params.type_k, params.type_v }) {
                if (ggml_is_quantized(type_kv) && !llama_kv_type_has_native_fa(type_kv)) {
                    LLAMA_LOG_ERROR("%s: KV cache type %s is not supported with tensor parallelism "
                            "(SPLIT_MODE_TENSOR, %zu GPUs): flash attention cannot read this type from a "
                            "split KV cache\n", __func__, ggml_type_name(type_kv), model->get_split_state_ud.n_devices);
                    LLAMA_LOG_ERROR("%s: use f32/f16/bf16/q4_0/q4_1/q5_0/q5_1/q8_0/iq4_nl KV cache types, "
                            "or switch to SPLIT_MODE_LAYER which supports every KV cache type\n", __func__);
                    return nullptr;
                }
            }
        }
    }

    // Every model requires the same K and V cache types (rdna-boosts, 2026-09-11).  Upstream enforces
    // this for MLA and DeepSeek4 only; here it is general: every mixed pair measured 1.7-3.6x slower
    // than the same-type equivalent and never smaller, and the attention path - including the
    // split/flash-attention one - assumes type_k == type_v, so a mixed configuration is rejected
    // rather than accepted as a slow-but-valid one.  Both types default to f16, so only an explicit
    // --cache-type-k (or --cache-type-v) can trigger this.
    // Exception: a q8_0 K with a q4_0 or q5_1 V on a non-MLA model whose attention heads are all
    // 256 wide (including qwen4exp QSA/QSA3), provided the backend actually compiled native support
    // for the pair (checked via ggml_backend_dev_supports_op so uncompiled pairs are refused cleanly
    // rather than accepted and silently routed to CPU).
    bool kv_mixed_native = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED &&
        params.type_k == GGML_TYPE_Q8_0 &&
        (params.type_v == GGML_TYPE_Q4_0 || params.type_v == GGML_TYPE_Q5_1);
    if (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41) {
        kv_mixed_native = false;
    }
    for (uint32_t il = 0; kv_mixed_native && il < model->hparams.n_layer_all; ++il) {
        if (model->hparams.has_kv(il) &&
                (model->hparams.n_embd_head_k(il) != 256 || model->hparams.n_embd_head_v(il) != 256)) {
            kv_mixed_native = false;
        }
    }
    if (kv_mixed_native && !llama_kv_mixed_pair_supported(model, params.type_k, params.type_v)) {
        kv_mixed_native = false;
    }
    if (params.type_k != params.type_v && !kv_mixed_native) {
        LLAMA_LOG_ERROR("%s: models require the same K and V cache types, got K=%s and V=%s; "
                "set --cache-type-v to match --cache-type-k (both default to f16); supported mixed forms are "
                "K=q8_0 with V=q4_0 or q5_1 on a non-MLA model whose attention heads are all 256 wide, "
                "when the pair is compiled into the GPU FlashAttention backend\n",
                __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM_LOOP ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.type_act != GGML_TYPE_F32 && params.type_act != GGML_TYPE_BF16) {
        LLAMA_LOG_ERROR("%s: activation type %d is not supported, use f32 or bf16\n", __func__, (int) params.type_act);
        return nullptr;
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        // `--fit` probes the extra (draft) model by building its context BEFORE the target context exists, so a
        // model whose graph always needs the target's hidden state (ctx_other) fails here BY DESIGN; the fit
        // falls back to the derived reserve.  That case is expected, so report it as a warning; anything else
        // (including a probe that failed for a real reason) stays an error.  The message is matched rather
        // than the arch because the same arch can construct fine when it does not need ctx_other.
        if (err.what() != nullptr && strstr(err.what(), "requires ctx_other to be set") != nullptr) {
            LLAMA_LOG_WARN("%s: failed to initialize the context: %s\n", __func__, err.what());
        } else {
            LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
        }
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_prefill_lanes(const llama_context * ctx) {
    return ctx->n_prefill_lanes();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

bool llama_uses_kv_rows(const llama_context * ctx) {
    return ctx->uses_kv_rows();
}

bool llama_n_rs_seq_draft_cap(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq_draft_cap;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

uint32_t llama_get_embeddings_n_embd(const llama_context * ctx) {
    if (ctx == nullptr) {
        return 0;
    }
    return ctx->get_embeddings_n_embd();
}

uint32_t llama_context::get_embeddings_n_embd() const {
    return (uint32_t) embd_row;
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn_from(llama_context * ctx, llama_seq_id seq_id, llama_pos pos) {
    ctx->set_embeddings_nextn_from(seq_id, pos);
}

uint32_t llama_n_spans_max(const llama_context * ctx) {
    return llm_graph_n_spans_max(ctx->get_cparams());
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

bool llama_mtp_draft_dev_h_init(llama_context * ctx, bool enable) {
    return ctx != nullptr && ctx->mtp_draft_dev_h_init(enable);
}

bool llama_mtp_draft_dev_h_same_device(const llama_context * ctx_dft, const llama_context * ctx_tgt) {
    return ctx_dft != nullptr && ctx_dft->mtp_draft_dev_h_same_device(ctx_tgt);
}

bool llama_mtp_draft_dev_h_set_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx != nullptr && ctx->mtp_draft_dev_h_set_rows(row0, n_rows, data);
}

bool llama_mtp_draft_dev_h_set_mode(llama_context * ctx, bool active, int32_t write_slot) {
    return ctx != nullptr && ctx->mtp_draft_dev_h_set_mode(active, write_slot);
}

bool llama_mtp_dev_greedy_init(llama_context * ctx, bool enable) {
    return ctx != nullptr && ctx->mtp_dev_greedy_init(enable);
}

bool llama_mtp_dev_greedy_set_mode(llama_context * ctx, bool active) {
    return ctx != nullptr && ctx->mtp_dev_greedy_set_mode(active);
}

bool llama_mtp_dev_greedy_poll(llama_context * ctx, int32_t * out_id, float * out_p_top1) {
    return ctx != nullptr && ctx->mtp_dev_greedy_poll(out_id, out_p_top1);
}

bool llama_mtp_dev_greedy_fallback_topk(llama_context * ctx, int32_t row, int32_t k, llama_token * out_id, float * out_p_top1) {
    return ctx != nullptr && ctx->mtp_dev_greedy_fallback_topk(row, k, out_id, out_p_top1);
}

bool llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value) {
    return ctx->set_embeddings_layer_inp_attn(value);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

int32_t llama_set_mtp_draft_full(llama_context * ctx, bool full) {
    return ctx->set_mtp_draft_full(full);
}

bool llama_mtp_draft_vocab_contains(const llama_context * ctx, llama_token id) {
    return ctx->mtp_draft_vocab_contains(id);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

void llama_context::kv_pool_bytes(size_t & vram, size_t & ram) const {
    vram = 0;
    ram  = 0;
    if (memory) {
        memory->kv_pool_bytes(vram, ram);
    }
}

void llama_get_kv_pool_bytes(const struct llama_context * ctx, size_t * vram, size_t * ram) {
    size_t v = 0;
    size_t r = 0;
    ctx->kv_pool_bytes(v, r);
    if (vram != nullptr) { *vram = v; }
    if (ram  != nullptr) { *ram  = r; }
}

llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_info(dev);
}

llama_test_moe_cache_host_info llama_test_get_moe_cache_host_info(const struct llama_context * ctx) {
    return ctx->moe_cache_host_info();
}

size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_size(dev);
}

bool llama_get_compute_shareable(const struct llama_context * ctx) {
    return ctx->sched_shareable();
}

bool llama_dfly_draft(llama_context * ctx, std::vector<llama_dfly_request> & requests, int32_t n_draft) {
    return ctx && ctx->dfly_draft(requests, n_draft);
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

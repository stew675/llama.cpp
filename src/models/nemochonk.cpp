#include "models.h"
#include "ggml-ext.h"
#include "llama-ext.h"
#include "ggml-meta.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-loader-convert.h"

#include <vector>

// RDNA3 or RDNA4 device (gfx11xx / gfx12xx): the AMD WMMA4 indexer kernels (any device of a meta layer)
static bool nemochonk_dev_rdna_wmma(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return false;
    }
    if (ggml_backend_dev_is_meta(dev)) {
        const size_t n = ggml_backend_meta_dev_n_devs(dev);
        for (size_t i = 0; i < n; ++i) {
            if (nemochonk_dev_rdna_wmma(ggml_backend_meta_dev_simple_dev(dev, i))) {
                return true;
            }
        }
        return false;
    }
    const char * desc = ggml_backend_dev_description(dev);
    if (desc == nullptr) {
        return false;
    }
    const char * p = strstr(desc, "gfx");
    if (p == nullptr) {
        return false;
    }
    return strtol(p + 3, nullptr, 16) >= 0x1100;
}

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    const auto nf = nextn_flags(ml);
    // LLAMA_NC_DRAFT_HEAD=q3_K | q4_K | q5_K | q6_K: a separate MTP draft file keeps its output head in this type.  Drafts are
    // verified by the trunk, and the head (262144 rows) is most of a draft pass.
    if (const char * e = getenv("LLAMA_NC_DRAFT_HEAD"); e != nullptr && nf.trunk) {
        ggml_type want = GGML_TYPE_COUNT;
        for (const ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
            if (strcmp(ggml_type_name(type), e) == 0) {
                want = type;
                break;
            }
        }
        if (want == GGML_TYPE_COUNT) {
            LLAMA_LOG_WARN("%s: LLAMA_NC_DRAFT_HEAD=%s ignored (expected q3_K, q4_K, q5_K or q6_K)\n", __func__, e);
        } else if (!llama_model_tensor_convert_on_load(ml, tn(LLM_TENSOR_OUTPUT, "weight").str(), want)) {
            LLAMA_LOG_WARN("%s: LLAMA_NC_DRAFT_HEAD=%s ignored: output.weight is already %s or cannot be converted\n",
                    __func__, e, ggml_type_name(want));
        }
    }
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    if (!nf.trunk) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = nf.trunk ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];
        const bool draft = i >= n_layer;
        const int flags = draft ? nf.mtp : 0;

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, flags);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

llama_model::memory_layers llama_model_nemochonk::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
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

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft ? !hparams.n_layer_nextn || !model.layers[n_layer].nextn.eh_proj : !model.output_norm) {
        throw std::runtime_error("missing NemoChonk weights for the requested context");
    }
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x = draft ? build_mtp(inp) : build_trunk(inp);
    if (crop_before_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = build_lora_mm(model.output, x);
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = build_inp_embd(model.tok_embd);

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read_pre = [&](ggml_tensor * weights) {
        auto * sum = build_lora_mm(weights, streams);
        return ggml_reshape_2d(ctx0, sum, n_embd, n_tokens);
    };
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        return build_norm(read_pre(weights), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        // the update first: the graph then holds the update product, the stream mix and their sum back to back
        // (one fused kernel on CUDA); the sum is the same either way
        auto * upd = build_lora_mm(w, u);
        streams = ggml_add(ctx0, upd, build_lora_mm(mix, streams));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        // DFlash/DFlash2 target tap (matches the reference NemoChonk extractor): tap 0 is the
        // unmodified embedding, later taps are the wide-residual attention read before its RMS
        // norm.  Gated per layer so a graph that taps nothing keeps the same node sequence.
        const bool tap_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        ggml_tensor * attn_pre = nullptr;
        if (tap_layer_inp) {
            if (il == 0) {
                res->t_layer_inp[il] = x;
            } else {
                attn_pre = read_pre(l.hc_attn_read);
                res->t_layer_inp[il] = attn_pre;
            }
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }
        auto * cur      = attn_pre
            ? build_norm(attn_pre, l.attn_norm, nullptr, LLM_NORM_RMS, il)
            : read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]) {
        // a tap at end_layer is the final wide-residual readout before output_norm
        ggml_tensor * final_pre = read_pre(model.hc_head_read);
        res->t_layer_inp[n_layer] = final_pre;
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
        return build_norm(final_pre, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    }
    return read(model.hc_head_read, model.output_norm, -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    auto * e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    auto * top_k = build_indexer_top_k(inp, x, il);
    return build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, nullptr, top_k);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr,
            nullptr,          nullptr,
            l.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

// WIP NemoChonk prefill campaign (STEP 2): default-off filtered/streamed indexer + exact top-k
// switch.  0 = dense ggml_lightning_indexer + ggml_top_k (reference); 1 = fused filtered op.
// Never enabled by the delivery default.
static int llama_nemochonk_indexer_topk_mode() {
    static const int mode = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_FILTERED_INDEXER");
        return (e != nullptr && e[0] != '\0' && atoi(e) == 0) ? 0 : 1;
    }();
    return mode;
}

// WIP decode-width fused indexer: the fused filtered op uses the decode-width sample/filter/merge path
// (warp-cooperative score arithmetic matching lightning_indexer_kernel_vec, parallel merge, sorted select
// output) when the token count is <= 7, so decode/verify width can use it again instead of the dense
// reference score matrix + generic radix top-k.  LLAMA_NEMOCHONK_DECODE_INDEXER=0 restores the dense
// reference path at decode width (r657's fallback).
static bool llama_nemochonk_decode_indexer_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_DECODE_INDEXER");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return v;
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_top_k(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->self_attn_mask.raw;
    auto * mask_f16 = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16);
    // The STEP 2 arithmetic matches the dense generic tile kernel used for the quantized/BF16 key
    // caches.  F16/F32 dense keys take the RDNA4 WMMA4 kernel on this tree (different rounding), so
    // those key types stay on the dense reference path under the switch.
    // Q8_0 keys take the same WMMA4 kernel on RDNA3/3.5 and RDNA4 at decode/verify width (tokens <= 8),
    // where the score matrix is small, so decode/verify scores them with the WMMA rounding.  Prefill does
    // too where it scores in parts (dense_parts below: at most 512 tokens per device, 0.5 GiB at 262144
    // cells); the whole [n_kv, tokens] matrix would OOM a 2x R9700 262144-context -ub 2048 shape.
    // 2026-12-30 I2: admitted RDNA3_5/RDNA3_0 too (halo NemoChonk GSQ tg128 d8192 +0.2 %, d32768 +0.6 %
    // dense decode vs the filtered decode indexer).
    // GGML_CUDA_LIGHTNING_INDEXER4_Q8=0 (or GGML_CUDA_LIGHTNING_INDEXER4_GFX1201=0) restores the
    // filtered/generic path.
    static const bool q8_wmma = [] {
        for (const char * name : { "GGML_CUDA_LIGHTNING_INDEXER4_Q8", "GGML_CUDA_LIGHTNING_INDEXER4_GFX1201" }) {
            const char * e = getenv(name);
            if (e != nullptr && atoi(e) == 0) {
                return false;
            }
        }
        return true;
    }();
    const auto it = kq_derived.find(mask);
    bool dense_parts = llama_nemochonk_derived_mask_enabled() && llama_nemochonk_sparse_topk_mode() == 3 && tokens > 8 &&
            streams == 1 && mask->type == GGML_TYPE_F16 && mask->ne[3] == 1 && nemochonk_dev_rdna_wmma(model.dev_layer(il)) &&
            it != kq_derived.end() && it->second.cell_pos != nullptr;
    if (dense_parts) {
        auto * probe = ggml_lightning_indexer(ctx0, q, keys, weights, mask);
        ggml_lightning_indexer_add_kq_derived(probe, it->second.cell_pos, it->second.tok_lo, it->second.tok_hi);
        dense_parts = ggml_backend_dev_supports_op(model.dev_layer(il), probe);
    }
    const bool q8_dense = q8_wmma && keys->type == GGML_TYPE_Q8_0 &&
            ((tokens <= 8 && nemochonk_dev_rdna_wmma(model.dev_layer(il))) || dense_parts);
    const bool indexer_topk_key_ok = keys->type != GGML_TYPE_F16 && keys->type != GGML_TYPE_F32 && !q8_dense;
    // The fused filtered op parallelises its sample/filter passes over token rows (8 tokens per
    // block, one warp per row).  At decode/verify widths (and short ubatch tails) that collapses to
    // a handful of blocks, each scanning the whole KV cache serially, so deep-context decode fell
    // from ~80 t/s to ~20 t/s at 65K.  Use the dense reference indexer + generic top_k for narrow
    // batches, where its [n_kv, tokens] score matrix is negligible; keep the fused op for prefill
    // widths where it is the measured win.
    const bool indexer_filtered_ok = tokens >= 64 || (tokens <= 7 && llama_nemochonk_decode_indexer_enabled());
    if (llama_nemochonk_indexer_topk_mode() != 0 && indexer_topk_key_ok && indexer_filtered_ok) {
        // WIP STEP 2: filtered/streamed indexer + exact top-k.  No full [n_kv, n_tokens] score tensor.
        auto * indices = ggml_lightning_indexer_top_k(ctx0, q, keys, weights, mask_f16,
                (int) hparams.indexer_top_k);
        // WIP derived kq mask: when the sparse direct form owns the derived visibility state, feed it
        // to the indexer too and detach the packed mask (no consumer -> never allocated/filled/read).
        if (llama_nemochonk_derived_mask_enabled() && llama_nemochonk_sparse_topk_mode() == 3 &&
                mask->type == GGML_TYPE_F16 && mask->ne[3] == 1 && streams == 1) {
            if (it != kq_derived.end() && it->second.cell_pos != nullptr) {
                ggml_lightning_indexer_top_k_add_kq_derived(indices,
                        it->second.cell_pos, it->second.tok_lo, it->second.tok_hi);
            }
        }
        cb(indices, "indexer_top_k", il);
        return indices;
    }
    // The dense form where its kernel takes the derived state (RDNA4): no packed mask in prefill, and the scores of at most
    // 512 tokens per device at a time, so their buffer (1 MiB per token at 262144 cells) does not grow with the ubatch.
    // -sm tensor: every device scores and sorts its own tokens, then the index lists are gathered.  The rows do not depend
    // on each other, so the lists are the same.  LLAMA_NC_TP_INDEXER=0: every device does all tokens.
    if (dense_parts) {
        static const bool tp_indexer = [] { const char * e = getenv("LLAMA_NC_TP_INDEXER"); return e == nullptr || atoi(e) != 0; }();
        auto * dev = model.dev_layer(il);
        const int64_t n_devs = tp_indexer && llm_split_mode_is_tensor_like(model.split_mode()) && ggml_backend_dev_is_meta(dev) ?
            (int64_t) ggml_backend_meta_dev_n_devs(dev) : 1;
        const bool    split    = n_devs > 1 && tokens >= 32*n_devs;
        // at most half the ubatch: the scores are never larger than the packed mask a reserve graph may hold instead
        const int64_t rows_max = std::min<int64_t>(512, std::max<int64_t>(32, (tokens + 1)/2))*(split ? n_devs : 1);
        const int64_t n_parts  = (tokens + rows_max - 1)/rows_max;
        static const bool nc_tp_census = [] {
            const char * e = getenv("LLAMA_NC_TP_CENSUS");
            return e != nullptr && e[0] != '\0' && atoi(e) != 0;
        }();
        if (nc_tp_census) {
            static int64_t lt = -1, ld = -1, ls = -1, lr = -1, lp = -1;
            if (tokens != lt || n_devs != ld || split != ls || rows_max != lr || n_parts != lp) {
                lt = tokens; ld = n_devs; ls = split; lr = rows_max; lp = n_parts;
                LLAMA_LOG_INFO("%s: NemoChonk indexer prefill: derived=1 tokens=%lld devs=%lld split=%d rows_max=%lld parts=%lld\n",
                               __func__, (long long) tokens, (long long) n_devs, split ? 1 : 0,
                               (long long) rows_max, (long long) n_parts);
            }
        }

        // WIP W2: concat the part index lists as a balanced tree when there are several parts.  The
        // old left-to-right chain copied 2+3+...+n_parts part units (8.4x the final list at 16 parts);
        // the tree copies 4x an n-th power of two.  Values are unchanged (ggml_concat of the same
        // lists in order); LLAMA_NEMOCHONK_INDEXER_CONCAT_TREE=0 restores the linear chain.
        static const bool concat_tree = [] {
            const char * e = getenv("LLAMA_NEMOCHONK_INDEXER_CONCAT_TREE");
            return e == nullptr || atoi(e) != 0;
        }();
        if (nc_tp_census && n_parts > 1) {
            static int64_t lt = -1, lp = -1;
            static int lt_tree = -1;
            if (tokens != lt || n_parts != lp || (int) concat_tree != lt_tree) {
                lt = tokens; lp = n_parts; lt_tree = concat_tree ? 1 : 0;
                LLAMA_LOG_INFO("%s: NemoChonk indexer concat: tree=%d parts=%lld\n",
                               __func__, concat_tree ? 1 : 0, (long long) n_parts);
            }
        }
        std::vector<ggml_tensor *> part_idx;
        part_idx.reserve((size_t) n_parts);
        ggml_tensor * indices = nullptr;
        for (int64_t ip = 0, t0 = 0, nt = 0; ip < n_parts; ++ip, t0 += nt) {
            nt = tokens/n_parts + (ip < tokens % n_parts ? 1 : 0); // no part larger than the one before
            // the tokens of this part, and of them this device's slice
            auto part = [&](ggml_tensor * t, int axis) {
                if (n_parts > 1) {
                    int64_t ne[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
                    ne[axis] = nt;
                    t = ggml_view_4d(ctx0, t, ne[0], ne[1], ne[2], ne[3], t->nb[1], t->nb[2], t->nb[3], t0*t->nb[axis]);
                }
                return split ? ggml_token_scatter(ctx0, t, false) : t;
            };
            auto * m = ggml_view_2d(ctx0, mask, mask->ne[0], nt, mask->nb[1], t0*mask->nb[1]); // the shape only
            auto * scores = ggml_lightning_indexer(ctx0, part(q, 2), keys, part(weights, 1), m);
            ggml_lightning_indexer_add_kq_derived(scores, it->second.cell_pos, part(it->second.tok_lo, 0), part(it->second.tok_hi, 0));
            cb(scores, "indexer_score", il);
            auto * idx = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
            if (split) {
                idx = ggml_all_gather(ctx0, idx);
            }
            ggml_build_forward_expand(gf, idx); // before the next part, which reuses the memory of the scores
            if (!concat_tree) {
                indices = indices ? ggml_concat(ctx0, indices, idx, 1) : idx;
            } else {
                part_idx.push_back(idx);
            }
        }
        if (concat_tree) {
            while (part_idx.size() > 1) {
                std::vector<ggml_tensor *> next;
                next.reserve((part_idx.size() + 1) / 2);
                for (size_t j = 0; j < part_idx.size(); j += 2) {
                    next.push_back(j + 1 < part_idx.size() ? ggml_concat(ctx0, part_idx[j], part_idx[j + 1], 1) : part_idx[j]);
                }
                part_idx.swap(next);
            }
            indices = part_idx.empty() ? nullptr : part_idx[0];
        }
        cb(indices, "indexer_top_k", il);
        return indices;
    }
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights, mask_f16);
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return indices;
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    // Launch grouping (LLAMA_NC_GDN_ORDER=0: the plain build order): the output gate and the alpha / beta projections
    // first with their chains right after them, then q, k, v right before their concats.  The backend's row concat then
    // runs {wg, alpha, beta} (with the gate / beta epilogue) and {q, k, v} as one launch each.  Only the node order
    // changes, every value is the same.
    static const bool order = [] { const char * e = getenv("LLAMA_NC_GDN_ORDER"); return e == nullptr || atoi(e) != 0; }();
    auto * z     = build_lora_mm(l.wg, x);
    auto * alpha = build_lora_mm(l.ssm_alpha, x);
    auto * bmm   = build_lora_mm(l.ssm_beta, x);
    if (order) {
        ggml_build_forward_expand(gf, z);
        ggml_build_forward_expand(gf, alpha);
        ggml_build_forward_expand(gf, bmm);
    }
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, alpha, l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }
    auto * beta = ggml_sigmoid(ctx0, bmm);
    auto * pq = build_lora_mm(l.wq, x);
    auto * pk = build_lora_mm(l.wk, x);
    auto * pv = build_lora_mm(l.wv, x);
    if (order) {
        ggml_build_forward_expand(gf, g);
        ggml_build_forward_expand(gf, beta);
        ggml_build_forward_expand(gf, pq);
        ggml_build_forward_expand(gf, pk);
        ggml_build_forward_expand(gf, pv);
    }
    auto * qkv = ggml_concat(ctx0, pq, pk, 0);
    qkv = ggml_concat(ctx0, qkv, pv, 0);
    if (order) {
        // the concats right after wv, ahead of the conv-state gathers of the replay path (MTP decode and verify), so the
        // backend can write q | k | v straight into them at every width -- one token under rs_replay included, where the
        // gathers used to sit in between (node order only)
        ggml_build_forward_expand(gf, qkv);
    }
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    // the head axis (dim 1) sits inside the r steps, so the split dim is given, not read from the strides
    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        auto * view = ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
        ggml_set_split_hint(view, 1);
        return view;
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * beta_4d = ggml_reshape_4d(ctx0, beta, 1, h, t*r, s); // [r][h] per token: heads, not steps
    ggml_set_split_hint(beta_4d, 1);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            beta_4d, state, il);
    // WIP STEP 5 bit 1: record the real value width (v=64; the op's v/state stay padded to d=128 for the
    // square-state contract).  Default off; the backend only reads op param 3 when the bit is set.
    // WIP STEP 6 bit 8 (256) implies the same real width so its BV=32 rectangular scan is self-contained.
    static const bool rect_scan = [] {
        const char * e = getenv("GGML_CUDA_GDN_SCAN_BV32");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    if (rect_scan && v < d) {
        ggml_tensor * gdn = out;
        while (gdn->view_src != nullptr) {
            gdn = gdn->view_src;
        }
        if (gdn->op == GGML_OP_GATED_DELTA_NET) {
            gdn->op_params[3] = (int32_t) v;
        }
    }
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    ggml_set_split_hint(out, 1);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, z));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}

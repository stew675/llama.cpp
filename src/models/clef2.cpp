#include "models.h"

void llama_model_clef2::load_arch_hparams(llama_model_loader & ml) {
    llama_model_qwen4exp::load_arch_hparams(ml);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    // (the delivery's qwen4exp graph uses its cached QSA path and leaves these unset; the clef-2
    // no-memory path is upstream's kpool form and reads them)
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    head.load_hparams(ml, hparams);
}

void llama_model_clef2::load_arch_tensors(llama_model_loader & ml) {
    llama_model_qwen4exp::load_arch_tensors(ml);
    head.load_tensors(ml, *this);
}

std::unique_ptr<llm_graph_context> llama_model_clef2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// the trunk is copied from llama_model_qwen4exp::graph, without the memory module
// it also drops inp_out_ids (the head reads all tokens) and build_cvec(), as clef does
llama_model_clef2::graph::graph(const llm_graph_params & params) : llama_model_qwen4exp::graph(params, no_build_t{}) {
    const auto & model_clef = static_cast<const llama_model_clef2 &>(*params.model);

    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());
    GGML_ASSERT(hparams.indexer_kpool > 0 && "the full attention layers must have the QSA indexer");

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(nullptr);
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    auto * inp_kpool = build_inp_kpool_no_mem();

    ggml_tensor * inp_pos = build_inp_pos();

    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        if (hparams.is_ple(il)) {
            res_hc = build_ple(nullptr, ple_emb, res_hc, il);
        }

        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                &inject, il);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(nullptr, cur, il);
        } else {
            cur = build_layer_attn_no_mem(inp_kpool, cur, inp_pos, il);
        }

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        cur = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                &inject, il);

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, inject, il);
        cb(res_hc, "l_last", il);
    }

    ggml_tensor * cur = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, nullptr, -1);
    cb(cur, "result_norm", -1);

    // the head is always evaluated, so that the graph has the same nodes for every batch
    cur = model_clef.head.build(*this, cur);

    res->t_embd = cur;
}

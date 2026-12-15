#include "llama-model.h"

#include "llama-arch.h"
#include "llama-ext.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-cparams.h"
#include "llama-model-loader.h"
#include "llama-loader-convert.h"
#include "llama-mtp-vocab-plan.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include "llama.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-ext.h"

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {
    switch (arch) {
        case LLM_ARCH_CLIP:
            return new llama_model_clip(params);
        case LLM_ARCH_LLAMA:
            return new llama_model_llama(params);
        case LLM_ARCH_LLAMA4:
            return new llama_model_llama4(params);
        case LLM_ARCH_LLAMA_EMBED:
            return new llama_model_llama_embed(params);
        case LLM_ARCH_MAINCODER:
            return new llama_model_maincoder(params);
        case LLM_ARCH_MAION_CODER:
            return new llama_model_maion_coder(params);
        case LLM_ARCH_TALKIE:
            return new llama_model_talkie(params);
        case LLM_ARCH_DECI:
            return new llama_model_deci(params);
        case LLM_ARCH_BAICHUAN:
            return new llama_model_baichuan(params);
        case LLM_ARCH_FALCON:
            return new llama_model_falcon(params);
        case LLM_ARCH_GROK:
            return new llama_model_grok(params);
        case LLM_ARCH_STARCODER:
            return new llama_model_starcoder(params);
        case LLM_ARCH_REFACT:
            return new llama_model_refact(params);
        case LLM_ARCH_BERT:
            return new llama_model_bert(params);
        case LLM_ARCH_JINA_BERT_V2:
            return new llama_model_jina_bert_v2(params);
        case LLM_ARCH_JINA_BERT_V3:
            return new llama_model_jina_bert_v3(params);
        case LLM_ARCH_NOMIC_BERT:
            return new llama_model_nomic_bert(params);
        case LLM_ARCH_NOMIC_BERT_MOE:
            return new llama_model_nomic_bert_moe(params);
        case LLM_ARCH_MODERN_BERT:
            return new llama_model_modern_bert(params);
        case LLM_ARCH_NEO_BERT:
            return new llama_model_neo_bert(params);
        case LLM_ARCH_EUROBERT:
            return new llama_model_eurobert(params);
        case LLM_ARCH_BLOOM:
            return new llama_model_bloom(params);
        case LLM_ARCH_MPT:
            return new llama_model_mpt(params);
        case LLM_ARCH_STABLELM:
            return new llama_model_stablelm(params);
        case LLM_ARCH_MELLUM:
            return new llama_model_mellum(params);
        case LLM_ARCH_NANBEIGE:
            return new llama_model_nanbeige(params);
        case LLM_ARCH_QWEN:
            return new llama_model_qwen(params);
        case LLM_ARCH_QWEN2:
            return new llama_model_qwen2(params);
        case LLM_ARCH_DREAM:
            return new llama_model_dream(params);
        case LLM_ARCH_LLADA:
            return new llama_model_llada(params);
        case LLM_ARCH_LLADA_MOE:
            return new llama_model_llada_moe(params);
        case LLM_ARCH_RND1:
            return new llama_model_rnd1(params);
        case LLM_ARCH_QWEN2VL:
            return new llama_model_qwen2vl(params);
        case LLM_ARCH_QWEN2MOE:
            return new llama_model_qwen2moe(params);
        case LLM_ARCH_SENSENOVA_U1:
            return new llama_model_sensenova_u1(params);
        case LLM_ARCH_QWEN3:
            return new llama_model_qwen3(params);
        case LLM_ARCH_AION:
            return new llama_model_aion(params);
        case LLM_ARCH_FLINT:
            return new llama_model_flint(params);
        case LLM_ARCH_QWEN3MOE:
            return new llama_model_qwen3moe(params);
        case LLM_ARCH_QWEN3VL:
            return new llama_model_qwen3vl(params);
        case LLM_ARCH_QWEN3VLMOE:
            return new llama_model_qwen3vlmoe(params);
        case LLM_ARCH_QWEN3TTS:
            return new llama_model_qwen3tts(params);
        case LLM_ARCH_POCKETTTS:
            return new llama_model_pockettts(params);
        case LLM_ARCH_MOSHI:
            return new llama_model_moshi(params);
        case LLM_ARCH_ZONOS3:
            return new llama_model_zonos3(params);
        case LLM_ARCH_KOKORO:
            return new llama_model_kokoro(params);
        case LLM_ARCH_TINY_VOCA:
            return new llama_model_tiny_voca(params);
        case LLM_ARCH_PHI2:
            return new llama_model_phi2(params);
        case LLM_ARCH_PHI3:
            return new llama_model_phi3(params);
        case LLM_ARCH_PHIMOE:
            return new llama_model_phimoe(params);
        case LLM_ARCH_PLAMO:
            return new llama_model_plamo(params);
        case LLM_ARCH_PLAMO2:
            return new llama_model_plamo2(params);
        case LLM_ARCH_PLAMO3:
            return new llama_model_plamo3(params);
        case LLM_ARCH_GPT2:
            return new llama_model_gpt2(params);
        case LLM_ARCH_CODESHELL:
            return new llama_model_codeshell(params);
        case LLM_ARCH_ORION:
            return new llama_model_orion(params);
        case LLM_ARCH_INTERNLM2:
            return new llama_model_internlm2(params);
        case LLM_ARCH_MINICPM3:
            return new llama_model_minicpm3(params);
        case LLM_ARCH_GEMMA:
            return new llama_model_gemma(params);
        case LLM_ARCH_GEMMA2:
            return new llama_model_gemma2(params);
        case LLM_ARCH_GEMMA3:
            return new llama_model_gemma3(params);
        case LLM_ARCH_GEMMA3N:
            return new llama_model_gemma3n(params);
        case LLM_ARCH_GEMMA4:
            return new llama_model_gemma4(params);
        case LLM_ARCH_GEMMA4_ASSISTANT:
            return new llama_model_gemma4_assistant(params);
        case LLM_ARCH_GEMMA_EMBEDDING:
            return new llama_model_gemma_embedding(params);
        case LLM_ARCH_GEMMA_EMBEDDING2:
            return new llama_model_gemma_embedding2(params);
        case LLM_ARCH_STARCODER2:
            return new llama_model_starcoder2(params);
        case LLM_ARCH_MAMBA:
            return new llama_model_mamba(params);
        case LLM_ARCH_MAMBA2:
            return new llama_model_mamba2(params);
        case LLM_ARCH_MAPLE:
            return new llama_model_maple(params);
        case LLM_ARCH_JAMBA:
            return new llama_model_jamba(params);
        case LLM_ARCH_XVERSE:
            return new llama_model_xverse(params);
        case LLM_ARCH_COMMAND_R:
            return new llama_model_command_r(params);
        case LLM_ARCH_COHERE2:
            return new llama_model_cohere2(params);
        case LLM_ARCH_COHERE2MOE:
            return new llama_model_cohere2moe(params);
        case LLM_ARCH_DBRX:
            return new llama_model_dbrx(params);
        case LLM_ARCH_OLMO:
            return new llama_model_olmo(params);
        case LLM_ARCH_OLMO2:
            return new llama_model_olmo2(params);
        case LLM_ARCH_OLMOE:
            return new llama_model_olmoe(params);
        case LLM_ARCH_MUSE_GLIMMER:
            return new llama_model_muse_glimmer(params);
        case LLM_ARCH_MUSE_SPARK:
            return new llama_model_muse_spark(params);
        case LLM_ARCH_OPENELM:
            return new llama_model_openelm(params);
        case LLM_ARCH_GPTNEOX:
            return new llama_model_gptneox(params);
        case LLM_ARCH_ARCTIC:
            return new llama_model_arctic(params);
        case LLM_ARCH_DEEPSEEK:
            return new llama_model_deepseek(params);
        case LLM_ARCH_DEEPSEEK2:
            return new llama_model_deepseek2(params);
        case LLM_ARCH_DEEPSEEK2OCR:
            return new llama_model_deepseek2ocr(params);
        case LLM_ARCH_DEEPSEEK32:
            return new llama_model_deepseek32(params);
        case LLM_ARCH_DOTS3NOTE:
            return new llama_model_dots3note(params);
        case LLM_ARCH_DEEPSEEK4:
            return new llama_model_deepseek4(params);
        case LLM_ARCH_DEEPSEEK41:
            return new llama_model_deepseek41(params);
        case LLM_ARCH_XING4_0:
            return new llama_model_xing4_0(params);
        case LLM_ARCH_GLM_LOOP:
        case LLM_ARCH_GLM_DSA:
            return new llama_model_glm_dsa(params);
        case LLM_ARCH_MISTRAL4:
            return new llama_model_mistral4(params);
        case LLM_ARCH_MISTRAL_LARGE4:
            return new llama_model_mistral_large4(params);
        case LLM_ARCH_NEMOCHONK:
            return new llama_model_nemochonk(params);
        case LLM_ARCH_CHATGLM:
            return new llama_model_chatglm(params);
        case LLM_ARCH_GLM4:
            return new llama_model_glm4(params);
        case LLM_ARCH_GLM4_MOE:
            return new llama_model_glm4_moe(params);
        case LLM_ARCH_BITNET:
            return new llama_model_bitnet(params);
        case LLM_ARCH_T5:
            return new llama_model_t5(params);
        case LLM_ARCH_T5ENCODER:
            return new llama_model_t5encoder(params);
        case LLM_ARCH_COHERE_ASR_V2:
            return new llama_model_cohere_asr_v2(params);
        case LLM_ARCH_JAIS:
            return new llama_model_jais(params);
        case LLM_ARCH_JAIS2:
            return new llama_model_jais2(params);
        case LLM_ARCH_NEMOTRON:
            return new llama_model_nemotron(params);
        case LLM_ARCH_NEMOTRON_H:
            return new llama_model_nemotron_h(params);
        case LLM_ARCH_NEMOTRON_H_MOE:
            return new llama_model_nemotron_h_moe(params);
        case LLM_ARCH_METIS16:
            return new llama_model_metis16(params);
        case LLM_ARCH_EXAONE:
            return new llama_model_exaone(params);
        case LLM_ARCH_EXAONE4:
            return new llama_model_exaone4(params);
        case LLM_ARCH_EXAONE_MOE:
            return new llama_model_exaone_moe(params);
        case LLM_ARCH_RWKV6:
            return new llama_model_rwkv6(params);
        case LLM_ARCH_RWKV6QWEN2:
            return new llama_model_rwkv6qwen2(params);
        case LLM_ARCH_RWKV7:
            return new llama_model_rwkv7(params);
        case LLM_ARCH_ARWKV7:
            return new llama_model_arwkv7(params);
        case LLM_ARCH_GRANITE:
            return new llama_model_granite(params);
        case LLM_ARCH_GRANITE_MOE:
            return new llama_model_granite_moe(params);
        case LLM_ARCH_GRANITE_SWITCH:
            return new llama_model_granite_switch(params);
        case LLM_ARCH_MINICPM:
            return new llama_model_minicpm(params);
        case LLM_ARCH_GRANITE_HYBRID:
            return new llama_model_granite_hybrid(params);
        case LLM_ARCH_GRANITE_SWA:
            return new llama_model_granite_swa(params);
        case LLM_ARCH_CHAMELEON:
            return new llama_model_chameleon(params);
        case LLM_ARCH_WAVTOKENIZER_DEC:
            return new llama_model_wavtokenizer_dec(params);
        case LLM_ARCH_PLM:
            return new llama_model_plm(params);
        case LLM_ARCH_BAILINGMOE:
            return new llama_model_bailingmoe(params);
        case LLM_ARCH_BAILINGMOE2:
            return new llama_model_bailingmoe2(params);
        case LLM_ARCH_BAILINGMOE3:
            return new llama_model_bailingmoe3(params);
        case LLM_ARCH_SEED_OSS:
            return new llama_model_seed_oss(params);
        case LLM_ARCH_DOTS1:
            return new llama_model_dots1(params);
        case LLM_ARCH_ARCEE:
            return new llama_model_arcee(params);
        case LLM_ARCH_AFMOE:
            return new llama_model_afmoe(params);
        case LLM_ARCH_MINICPM5_MOE:
            return new llama_model_minicpm5_moe(params);
        case LLM_ARCH_LAGUNA:
            return new llama_model_laguna(params);
        case LLM_ARCH_RICURSIVE:
            return new llama_model_ricursive(params);
        case LLM_ARCH_ERNIE4_5:
            return new llama_model_ernie4_5(params);
        case LLM_ARCH_ERNIE4_5_MOE:
            return new llama_model_ernie4_5_moe(params);
        case LLM_ARCH_PADDLEOCR:
            return new llama_model_paddleocr(params);
        case LLM_ARCH_HUNYUAN_MOE:
            return new llama_model_hunyuan_moe(params);
        case LLM_ARCH_HUNYUAN_VL:
            return new llama_model_hunyuan_vl(params);
        case LLM_ARCH_HUNYUAN_DENSE:
            return new llama_model_hunyuan_dense(params);
        case LLM_ARCH_HY_V3:
            return new llama_model_hy_v3(params);
        case LLM_ARCH_HY_V4:
            return new llama_model_hy_v4(params);
        case LLM_ARCH_HY_V4_FLASH:
            return new llama_model_hy_v4_flash(params);
        case LLM_ARCH_HY_V4_NEXT_DFLY:
            return new llama_model_hy_v4_next_dfly(params);
        case LLM_ARCH_SMOLLM3:
            return new llama_model_smollm3(params);
        case LLM_ARCH_OPENAI_MOE:
            return new llama_model_openai_moe(params);
        case LLM_ARCH_FALCON_H1:
            return new llama_model_falcon_h1(params);
        case LLM_ARCH_INKLING2:
            return new llama_model_inkling2(params);
        case LLM_ARCH_INKLING2_LOOP:
            return new llama_model_inkling2_loop(params);
        case LLM_ARCH_LFM2:
            return new llama_model_lfm2(params);
        case LLM_ARCH_LFM2MOE:
            return new llama_model_lfm2moe(params);
        case LLM_ARCH_LFM3:
            return new llama_model_lfm3(params);
        case LLM_ARCH_QUARK:
            return new llama_model_quark(params);
        case LLM_ARCH_ZAYA1:
            return new llama_model_zaya1(params);
        case LLM_ARCH_SMALLTHINKER:
            return new llama_model_smallthinker(params);
        case LLM_ARCH_GROVEMOE:
            return new llama_model_grovemoe(params);
        case LLM_ARCH_APERTUS:
            return new llama_model_apertus(params);
        case LLM_ARCH_MINIMAX_01:
            return new llama_model_minimax_01(params);
        case LLM_ARCH_MINIMAX_M2:
            return new llama_model_minimax_m2(params);
        case LLM_ARCH_MINIMAX_M3:
            return new llama_model_minimax_m3(params);
        case LLM_ARCH_HRM_TEXT:
            return new llama_model_hrm_text(params);
        case LLM_ARCH_BEAM:
            return new llama_model_beam(params);
        case LLM_ARCH_ERGO:
            return new llama_model_ergo(params);
        case LLM_ARCH_LIMITE:
            return new llama_model_limite(params);
        case LLM_ARCH_COGVLM:
            return new llama_model_cogvlm(params);
        case LLM_ARCH_PANGU_EMBED:
            return new llama_model_pangu_embed(params);
        case LLM_ARCH_QWEN3NEXT:
            return new llama_model_qwen3next(params);
        case LLM_ARCH_QWEN35:
            return new llama_model_qwen35(params);
        case LLM_ARCH_QWEN35MOE:
            return new llama_model_qwen35moe(params);
        case LLM_ARCH_CLEF:
            return new llama_model_clef(params);
        case LLM_ARCH_CLEF_OMNI:
            return new llama_model_clef_omni(params);
        case LLM_ARCH_CLEF2:
            return new llama_model_clef2(params);
        case LLM_ARCH_VLLM_DECISION2:
            return new llama_model_vllm_decision2(params);
        case LLM_ARCH_CLOVER_MOE:
            return new llama_model_clover_moe(params);
        case LLM_ARCH_QWEN4EXP:
            return new llama_model_qwen4exp(params);
        case LLM_ARCH_MISTRAL3:
            return new llama_model_mistral3(params);
        case LLM_ARCH_EAGLE3:
            return new llama_model_eagle3(params);
        case LLM_ARCH_DFLASH:
            return new llama_model_dflash(params);
        case LLM_ARCH_MIMO2:
            return new llama_model_mimo2(params);
        case LLM_ARCH_KIMI_LINEAR:
            return new llama_model_kimi_linear(params);
        case LLM_ARCH_KIMI_K3:
            return new llama_model_kimi_k3(params);
        case LLM_ARCH_KIMI_K31:
            return new llama_model_kimi_k31(params);
        case LLM_ARCH_RAON1_MINI:
            return new llama_model_raon1_mini(params);
        case LLM_ARCH_GLM5_NEXT:
            return new llama_model_glm5_next(params);
        case LLM_ARCH_STEP35:
            return new llama_model_step35(params);
        case LLM_ARCH_SPARK2_5:
            return new llama_model_spark2_5(params);
        case LLM_ARCH_K2_HORIZON:
            return new llama_model_k2_horizon(params);
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_BIENENELFE1:
            return new llama_model_bienenelfe1(params);
        case LLM_ARCH_DOMYN_EDGE:
            return new llama_model_domyn_edge(params);
        default:
            throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }

}

llama_model * llama_model_create(llm_arch arch, const llama_model_params & params) {
    llama_model * model = llama_model_mapping(arch, params);

    if (model != nullptr) {
        model->arch = arch;
        if (llm_split_mode_is_tensor_like(params.split_mode) && !llm_arch_supports_sm_tensor(arch)) {
            // [TAG_MOE_AMAX_SCALE] the ONLY refusal -sm relaxed-tensor relaxes is the MoE amax rescale's: no
            // device holds a complete row, so each one pools its own slice and the factor differs per device
            // -- which is exactly the per-device scalar the relaxed mode admits.  Every OTHER row of
            // llm_arch_supports_sm_tensor() is refused for a reason the relaxed mode does not touch (ALiBi, a
            // state tensor with no split state, an unsupported fused op), so it is refused there too: without
            // that, the mode would be a blanket bypass of upstream's arch gate rather than a relaxation of
            // the one rule it was added for.  `llm_arch_mmid_down_bf16()` is the amax set.
            const bool amax_only = llm_arch_mmid_down_bf16(arch);
            const bool relaxed   = params.split_mode == LLAMA_SPLIT_MODE_RELAXED_TENSOR;
            if (!(relaxed && amax_only)) {
                throw std::runtime_error(std::string(relaxed ? "LLAMA_SPLIT_MODE_RELAXED_TENSOR" :
                                                               "LLAMA_SPLIT_MODE_TENSOR") +
                        " not implemented for architecture '" + llm_arch_name(arch) + "'" +
                        (!relaxed && amax_only ? "; this arch's MoE amax rescale needs '-sm relaxed-tensor'" : ""));
            }
        }
    }

    return model;
}

llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params) {
    llm_arch arch = ml.get_arch();
    if (arch == LLM_ARCH_UNKNOWN) {
        throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
    }

    return llama_model_create(arch, params);
}

// -sm tensor: NemoChonk's attention layers have one KV head.  With K, V and their cache mirrored the query heads split in
// groups of 8, otherwise one device computes the whole layer.  LLAMA_NC_TP_ATTN=0 keeps a layer on one device.
static bool llama_nc_attn_split(const llm_arch arch, const llama_hparams & hparams) {
    static const bool on = [] { const char * e = getenv("LLAMA_NC_TP_ATTN"); return e == nullptr || atoi(e) != 0; }();
    return on && arch == LLM_ARCH_NEMOCHONK && hparams.n_head() % 8 == 0;
}

struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata) {
    const llama_meta_device_get_split_state_userdata * ud = (const llama_meta_device_get_split_state_userdata *) userdata;
    const llama_hparams & hparams = ud->model->hparams;
    // The scheduler's per-split input copies are named `<backend>#<tensor name>#<copy index>`; the
    // per-split host weight copies are `<backend>#<tensor name>#s<split>` (upstream's current form,
    // 70e2e8551) or `s<split>#<backend>#<tensor name>` (the old form, kept for compatibility)
    // (`ggml_backend_sched_alloc_splits`).
    // Under `-sm tensor` that copy is the only form in which a host-resident, op-offloaded weight reaches
    // the meta backend, so strip the wrapper to let the copy inherit the split state of the weight it
    // duplicates -- otherwise it defaults to mirrored and the whole tensor is uploaded to every device
    // and every device computes all experts.  Any other name (every activation copy) is left alone and
    // falls through to the mirrored default below.
    std::string tensor_name = tensor->name;
    {
        std::string stripped;
        bool wrapped = false;
        {
            const size_t first = tensor_name.find('#');
            const size_t last  = tensor_name.rfind('#');
            if (first != std::string::npos && last != std::string::npos) {
                bool split_name = tensor_name[0] == 's' && first > 1;
                if (split_name) {
                    for (size_t i = 1; i < first; i++) {
                        split_name = split_name && tensor_name[i] >= '0' && tensor_name[i] <= '9';
                    }
                }
                if (split_name && last > first && last + 1 < tensor_name.size()) {
                    stripped = tensor_name.substr(last + 1);
                    wrapped = true;
                } else if (last > first + 1 && last + 1 < tensor_name.size()) {
                    // `<backend>#<name>#<copy index>` and the current per-split host weight copy
                    // `<backend>#<name>#s<split>`: the suffix is digits optionally prefixed by 's'.
                    const bool s_suffix = tensor_name[last + 1] == 's' && last + 2 < tensor_name.size();
                    const size_t suffix = last + 1 + (s_suffix ? 1 : 0);
                    bool trailing_index = suffix < tensor_name.size();
                    for (size_t i = suffix; i < tensor_name.size(); i++) {
                        trailing_index = trailing_index && tensor_name[i] >= '0' && tensor_name[i] <= '9';
                    }
                    if (trailing_index) {
                        stripped = tensor_name.substr(first + 1, last - first - 1);
                        wrapped = true;
                    }
                }
            }
        }
        if (wrapped) {
            {
                // wip/tensor-split-expert-split experiment gate:
                //   0 = off (r12 behaviour: the copy stays mirrored)
                //   1 = every weight copy inherits its weight's split
                //   2 = only the axis-1 copies (gate/up: column-parallel, no reduction), leaving the
                //       axis-0 `ffn_down_exps` copies mirrored -- the bisection for the memory fault
                static const int split_copy = [] {
                    const char * e = getenv("GGML_META_SPLIT_COPY");
                    return e != nullptr ? atoi(e) : 1;
                }();
                if (split_copy != 0) {
                    const bool is_down = stripped.find("ffn_down_exps") != std::string::npos;
                    // 2 = keep only the axis-0 down copies mirrored; 3 = the inverse bisection:
                    // split only the axis-0 down copies, leave gate/up mirrored (tests the reduce path
                    // in isolation).
                    const bool axis0_only = split_copy == 2 && is_down;
                    const bool down_only  = split_copy == 3 && !is_down;
                    if (!axis0_only && !down_only) {
                        tensor_name = stripped;
                    }
                }
            }
        }
    }
    const bool is_dsv4 = ud->model->arch == LLM_ARCH_DEEPSEEK4 || ud->model->arch == LLM_ARCH_DEEPSEEK41 ||
        (ud->model->arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0);
    const bool is_glm5_next = ud->model->arch == LLM_ARCH_GLM5_NEXT;

    // a per-output-channel scale indexes the weight's ne[1], so it splits on ne[0] to match
    if (tensor_name.size() >= 6 && tensor_name.compare(tensor_name.size() - 6, 6, ".scale") == 0) {
        const std::string weight_name = tensor_name.substr(0, tensor_name.size() - 6) + ".weight";
        const ggml_tensor * w = ud->model->get_tensor(weight_name.c_str());
        if (w != nullptr) {
            ggml_backend_meta_split_state ws = llama_meta_device_get_split_state(w, userdata);
            if (ws.axis == GGML_BACKEND_SPLIT_AXIS_1 && tensor->ne[0] == w->ne[1]) {
                ws.axis = GGML_BACKEND_SPLIT_AXIS_0;
                return ws;
            }
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    }

    static const std::regex pattern_q_weight        ("blk\\.\\d*\\.attn_q.weight");
    static const std::regex pattern_kv_weight       ("blk\\.\\d*\\.attn_(k|v).weight");
    static const std::regex pattern_v_exps_weight   ("blk\\.\\d*\\.attn_v_exps.weight"); // K2 Horizon MoVA
    static const std::regex pattern_qkv_weight      ("blk\\.\\d*\\.attn_qkv.weight");
    static const std::regex pattern_qkv_gate_weight ("blk\\.\\d*\\.attn_qkv_gate.weight");
    static const std::regex pattern_q_bias          ("blk\\.\\d*\\.attn_q\\.bias");
    static const std::regex pattern_kv_bias         ("blk\\.\\d*\\.attn_(k|v)\\.bias");
    static const std::regex pattern_qkv_bias        ("blk\\.\\d*\\.attn_qkv.bias");
    static const std::regex pattern_qk_norm         ("blk\\.\\d*\\.attn_(q|k)_norm\\.weight");
    static const std::regex pattern_kv_cache        ("cache_(k|v)_l\\d*");
    static const std::regex pattern_idx_cache       ("cache_idx_(k|v)_l\\d*");
    static const std::regex pattern_dsv4_state      ("dsv4_(csa|hca|lid)_state_(kv|score)_l\\d*");
    static const std::regex pattern_attn_sinks      ("blk\\.\\d*\\.attn_sinks.weight");
    static const std::regex pattern_attn_gate_bias  ("blk\\.\\d*\\.attn_gate\\.bias");
    static const std::regex pattern_attn_out_weight ("blk\\.\\d*\\.attn_output.weight");
    static const std::regex pattern_attn_out_bias   ("blk\\.\\d*\\.attn_output.bias");
    static const std::regex pattern_attn_out_a_weight("blk\\.\\d*\\.attn_output_a\\.weight");
    static const std::regex pattern_attn_out_b_weight("blk\\.\\d*\\.attn_output_b\\.weight");
    static const std::regex pattern_attn_q_b_weight ("blk\\.\\d*\\.attn_q_b\\.weight");
    static const std::regex pattern_attn_kv_b_weight("blk\\.\\d*\\.attn_(k|v)_b\\.weight");
    static const std::regex pattern_attn_gate_weight("blk\\.\\d*\\.attn_gate.weight");

    static const std::regex pattern_ssm_dt          ("blk\\.\\d*\\.ssm_dt.bias");
    static const std::regex pattern_ssm_a           ("blk\\.\\d*\\.ssm_a");
    static const std::regex pattern_ssm_alpha       ("blk\\.\\d*\\.ssm_alpha.weight");
    static const std::regex pattern_ssm_beta        ("blk\\.\\d*\\.ssm_beta.weight");
    static const std::regex pattern_ssm_beta_alpha  ("blk\\.\\d*\\.ssm_ba.weight");
    static const std::regex pattern_ssm_beta_alpha_cat("blk\\.\\d*\\.ssm_beta_alpha.weight");
    static const std::regex pattern_r_cache         ("cache_r_l\\d*");
    static const std::regex pattern_ple_r_cache     ("cache_ple_r_l\\d*");
    static const std::regex pattern_s_cache         ("cache_s_l\\d*");
    static const std::regex pattern_spk_cache       ("cache_spk_l\\d*");
    static const std::regex pattern_spv_cache       ("cache_spv_l\\d*");
    static const std::regex pattern_spgb_cache      ("cache_spgb_l\\d*");
    static const std::regex pattern_ssm_conv1d      ("blk\\.\\d*\\.ssm_conv1d.weight");
    static const std::regex pattern_ssm_out_weight  ("blk\\.\\d*\\.ssm_out.weight");
    static const std::regex pattern_kda_conv1d      ("blk\\.\\d*\\.ssm_conv1d_(q|k|v)\\.weight");
    static const std::regex pattern_kda_gate_b      ("blk\\.\\d*\\.ssm_(f|g)_b\\.weight");

    static const std::regex pattern_ffn_up_weight     ("blk\\.\\d*\\.ffn_up(_exps)?.weight");
    static const std::regex pattern_ffn_up_bias       ("blk\\.\\d*\\.ffn_up(_exps)?.bias");
    static const std::regex pattern_ffn_gate_weight   ("blk\\.\\d*\\.ffn_gate(_exps)?.weight");
    static const std::regex pattern_ffn_gate_bias     ("blk\\.\\d*\\.ffn_gate(_exps)?.bias");
    static const std::regex pattern_ffn_gate_up_weight("blk\\.\\d*\\.ffn_gate_up(_exps)?.weight");
    static const std::regex pattern_ffn_down_weight   ("blk\\.\\d*\\.ffn_down(_exps)?.weight");
    static const std::regex pattern_ffn_down_bias         ("blk\\.\\d*\\.ffn_down.bias");
    static const std::regex pattern_ffn_down_exps_bias    ("blk\\.\\d*\\.ffn_down_exps.bias");
    static const std::regex pattern_ffn_up_shexp_weight   ("blk\\.\\d*\\.ffn_up_shexp.weight");
    static const std::regex pattern_ffn_gate_shexp_weight ("blk\\.\\d*\\.ffn_gate_shexp.weight");
    static const std::regex pattern_ffn_down_shexp_weight ("blk\\.\\d*\\.ffn_down_shexp.weight");

    static const std::regex pattern_output_weight("output\\.weight");
    static const std::regex pattern_output_bias  ("output\\.bias");

    // NemoChonk recurrent (GDN) layers: h heads, k/v/beta laid out [r][h][x] (r householder steps outermost).  Every
    // tensor splits by whole heads with the SAME head boundary in every segment, so each device holds the same layout
    // with h_j heads and the graph's views rescale proportionally.  Only the recurrent layers' tensors take this path.
    const bool is_nemochonk = ud->model->arch == LLM_ARCH_NEMOCHONK;
    static const std::regex pattern_nc_ssm_a    ("blk\\.\\d*\\.ssm_a\\.weight");
    static const std::regex pattern_nc_ssm_norm ("blk\\.\\d*\\.ssm_norm\\.weight");
    const bool nc_recr = [&]() -> bool {
        if (!is_nemochonk) {
            return false;
        }
        if (std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache) ||
                std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                std::regex_match(tensor_name, pattern_spgb_cache)) {
            return true;
        }
        if (tensor_name.compare(0, 4, "blk.") != 0) {
            return false;
        }
        const size_t dot = tensor_name.find('.', 4);
        if (dot == std::string::npos) {
            return false;
        }
        const uint32_t il = (uint32_t) std::stoul(tensor_name.substr(4, dot - 4));
        if (il >= hparams.n_layer_all || !hparams.is_recr(il)) {
            return false;
        }
        // only the GDN mixer's tensors; the layer's FFN / MoE / hc / norm tensors keep the generic rules
        return std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight) ||
            std::regex_match(tensor_name, pattern_attn_gate_weight) || std::regex_match(tensor_name, pattern_attn_out_weight) ||
            std::regex_match(tensor_name, pattern_ssm_conv1d) || std::regex_match(tensor_name, pattern_ssm_alpha) ||
            std::regex_match(tensor_name, pattern_ssm_beta) || std::regex_match(tensor_name, pattern_nc_ssm_a) ||
            std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_nc_ssm_norm);
    }();

    const bool nc_attn_split = !nc_recr && llama_nc_attn_split(ud->model->arch, hparams);
    static const bool nc_tp_census = [] {
        const char * e = getenv("LLAMA_NC_TP_CENSUS");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    if (nc_tp_census && ud->model->arch == LLM_ARCH_NEMOCHONK) {
        // once per model object: the --fit probe builds its own model and runs under a logger scope
        // that downgrades INFO to DEBUG, so the real load must not be suppressed by it
        static const void * logged_model = nullptr;
        if (logged_model != (const void *) ud->model) {
            logged_model = (const void *) ud->model;
            static const bool on = [] { const char * e = getenv("LLAMA_NC_TP_ATTN"); return e == nullptr || atoi(e) != 0; }();
            LLAMA_LOG_INFO("%s: NemoChonk tensor-split attention: nc_attn_split=%d tp_attn=%d\n",
                           __func__, nc_attn_split ? 1 : 0, on ? 1 : 0);
        }
    }

    struct tensor_config {
        ggml_backend_meta_split_axis axis;

        const ggml_tensor * tensor_axis_0;

        uint32_t il;
        size_t   rotation; // when assigning tensor slices, rotate how the rounding is done for more even allocation
    };

    auto get_tensor_config_impl = [&](
                const ggml_backend_meta_split_axis axis, const std::string & suffix = "", const std::string & suffix_fallback = "") -> tensor_config {
        // the layers in a tensor can be inhomogeneous, if the pattern is cleanly divided by the number of GPUs there can be aliasing effects,
        //     count only the same type of previous layers to avoid this
        auto get_il_eff = [&](const size_t il){
            size_t ret = 0;
            const bool il_is_recr = hparams.is_recr(il);
            const bool il_is_swa  = hparams.is_swa(il);
            for (size_t il_prev = 0; il_prev < il; il_prev++) {
                ret += hparams.is_recr(il_prev) == il_is_recr && hparams.is_swa(il_prev) == il_is_swa;
            }
            return ret;
        };

        // a Gemma 4 assistant (MTP) model shares the KV cache of the last target layer with own KV of each SWA type,
        //     but it cannot see the target's layer layout when its weights are split,
        //     so count the layers with own KV from the end for the target: the shared layers then always get rotation 0
        auto get_il_eff_kv = [&](const size_t il){
            if (ud->model->arch != LLM_ARCH_GEMMA4) {
                return get_il_eff(il);
            }
            size_t ret = 0;
            const bool il_is_swa = hparams.is_swa(il);
            for (size_t il_next = il + 1; il_next < hparams.n_layer(); il_next++) {
                ret += hparams.has_kv(il_next) && hparams.is_swa(il_next) == il_is_swa;
            }
            return ret;
        };

        uint32_t il;
        std::string prefix;
        size_t rotation;
        if (tensor_name.substr(0, 4) == "blk.") {
            const size_t length_prefix = tensor_name.find('.', 4);
            GGML_ASSERT(length_prefix != std::string::npos);
            prefix = tensor_name.substr(0, length_prefix + 1);
            il = std::stoull(tensor_name.substr(4, length_prefix));
            const bool is_attn = tensor_name.compare(prefix.size(), 5, "attn_") == 0;
            if (is_attn && ud->model->arch == LLM_ARCH_GEMMA4_ASSISTANT) {
                // the assistant reads the KV of the last target layer with own KV and the same SWA type, see get_il_eff_kv
                rotation = 0;
            } else {
                // attention heads must be on the same device as the KV of the source layer
                rotation = (is_attn ? get_il_eff_kv(hparams.kv_source(il)) : get_il_eff(il)) % ud->n_devices;
            }
        } else if (tensor_name.substr(0, 6) == "cache_") {
            const size_t layer_index_start = tensor_name.find("_l", 6);
            GGML_ASSERT(layer_index_start != std::string::npos);
            il = std::stoull(tensor_name.substr(layer_index_start + 2));
            prefix = "blk." + std::to_string(il) + ".";
            rotation = get_il_eff_kv(il) % ud->n_devices;
        } else {
            il = 0;
            rotation = hparams.n_layer() % ud->n_devices;
        }
        const ggml_tensor * tensor_axis_0 = suffix.empty() ? tensor : ud->model->get_tensor((prefix + suffix).c_str());
        if (tensor_axis_0 == nullptr) {
            GGML_ASSERT(!suffix_fallback.empty());
            tensor_axis_0 = ud->model->get_tensor((prefix + suffix_fallback).c_str());
        }
        GGML_ASSERT(tensor_axis_0 != nullptr);
        return {axis, tensor_axis_0, il, rotation};
    };

    auto get_tensor_config = [&]() -> tensor_config {
        if (ud->model->arch == LLM_ARCH_HRM_TEXT || ud->model->arch == LLM_ARCH_METIS16) {
            // aliased cache slots cannot satisfy the meta-split invariants, so replicate all tensors
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, tensor, 0, 0};
        }
        if (nc_recr) {
            // the axis-0 source is attn_output (NemoChonk has no ssm_out)
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
            }
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight) ||
                    std::regex_match(tensor_name, pattern_attn_gate_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d) ||
                    std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_nc_ssm_a) || std::regex_match(tensor_name, pattern_ssm_dt) ||
                    std::regex_match(tensor_name, pattern_nc_ssm_norm) ||
                    std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache) ||
                    std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                    std::regex_match(tensor_name, pattern_spgb_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
            }
        }
        if (nc_attn_split && (std::regex_match(tensor_name, pattern_kv_weight) || std::regex_match(tensor_name, pattern_kv_cache))) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (is_dsv4) {
            if (std::regex_match(tensor_name, pattern_kv_cache) ||
                    std::regex_match(tensor_name, pattern_dsv4_state)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output_a.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output_a.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_out_a_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2);
            }
            if (std::regex_match(tensor_name, pattern_attn_out_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
            }
        }
        if (is_glm5_next) {
            // split the KDA and MLA heads, the MLA latent cache and the indexer stay mirrored
            if (std::regex_match(tensor_name, pattern_kv_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight) || std::regex_match(tensor_name, pattern_kda_gate_b) ||
                    std::regex_match(tensor_name, pattern_ssm_beta)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_kv_b_weight) || std::regex_match(tensor_name, pattern_kda_conv1d)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache) ||
                    std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                    std::regex_match(tensor_name, pattern_spgb_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
            }
        }
        // NemoChonk: the shared expert splits too (+2.4 % decode on 2 x R9700, one more reduce per MoE layer);
        // LLAMA_NC_TP_SHEXP=0 keeps it mirrored
        static const bool nc_tp_shexp = [] { const char * e = getenv("LLAMA_NC_TP_SHEXP"); return e == nullptr || atoi(e) != 0; }();
        if (is_dsv4 || is_glm5_next || (is_nemochonk && nc_tp_shexp)) {
            if (std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
                    std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down_shexp.weight");
            }
            if (std::regex_match(tensor_name, pattern_ffn_down_shexp_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down_shexp.weight");
            }
        }

        // the qsa indexer has one key head and its projections are mirrored, so its cache cannot be split
        if (std::regex_match(tensor_name, pattern_idx_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // the PLE table is model-level and its conv is mirrored, so every device runs the whole conv and needs the whole history
        if (std::regex_match(tensor_name, pattern_ple_r_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // standard attention
        if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        // routed value experts {n_embd, n_embd_v_gqa, n_expert} produce V, so they split like attn_v
        if (std::regex_match(tensor_name, pattern_v_exps_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_q_bias) || std::regex_match(tensor_name, pattern_kv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if ( std::regex_match(tensor_name, pattern_qkv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qk_norm)) {
            return get_tensor_config_impl(tensor->ne[1] == 1 ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_kv_cache) || std::regex_match(tensor_name, pattern_attn_sinks) ||
                std::regex_match(tensor_name, pattern_attn_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }
        if (std::regex_match(tensor_name, pattern_attn_out_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                std::regex_match(tensor_name, pattern_ssm_beta_alpha) || std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache) ||
                std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                std::regex_match(tensor_name, pattern_spgb_cache)) {
            if (ud->model->arch == LLM_ARCH_LFM2 || ud->model->arch == LLM_ARCH_LFM2MOE || ud->model->arch == LLM_ARCH_LFM3) {
                // the LFM2 shortconv block runs fully mirrored, so its conv state must be mirrored too
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED, "");
            }
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_conv1d)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_bias) || std::regex_match(tensor_name, pattern_ffn_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_exps_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_PARTIAL, "ffn_down_exps.weight");
        }

        // output
        if (std::regex_match(tensor_name, pattern_output_weight)) {
            if (is_dsv4) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            // the clef decision models have no LM head: output.weight is the head's lexical embedding
            // table read by GET_ROWS, which needs the whole table on every device
            if (ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLEF2) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1);
        }
        if (std::regex_match(tensor_name, pattern_output_bias)) {
            const ggml_tensor * output_weight = ud->model->get_tensor("output.weight");
            GGML_ASSERT(output_weight != nullptr);
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // everything else
        return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    };

    // if a model has fused tensors they need to be separated into "segments", see the comments on ggml_backend_meta_split_state struct
    auto get_split_segments_nc = [&](int axis) -> std::vector<std::pair<int64_t, uint32_t>> {
            const int64_t h  = hparams.ssm_n_group;
            const int64_t d  = hparams.ssm_d_state;
            const int64_t v  = hparams.ssm_d_inner / h;
            const int64_t r  = hparams.ssm_householder_count;
            const int64_t k1 = hparams.ssm_d_conv - 1;
            if (std::regex_match(tensor_name, pattern_kv_weight)) {
                const bool is_v = tensor_name.find("attn_v") != std::string::npos;
                GGML_ASSERT(tensor->ne[axis] == r*h*(is_v ? v : d));
                return {{h*(is_v ? v : d), uint32_t(r)}};
            }
            if (std::regex_match(tensor_name, pattern_ssm_beta)) {
                GGML_ASSERT(tensor->ne[axis] == r*h);
                return {{h, uint32_t(r)}};
            }
            if (std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                GGML_ASSERT(tensor->ne[axis] == h*d*(1 + r) + h*v*r);
                return {{h*d, uint32_t(1 + r)}, {h*v, uint32_t(r)}};
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                const int64_t channels = h*d*(1 + r) + h*v*r;
                if (tensor->ne[axis] == k1*channels) {
                    // snapshot form: (k-1) values per channel, channel blocks q | k x r | v x r
                    return {{k1*h*d, uint32_t(1 + r)}, {k1*h*v, uint32_t(r)}};
                }
                // replay form (rs_replay): [channels, n_hist] columns, each q | k x r | v x r.  d != v, so every column
                // is two segments; llama_context clamps n_rs_seq so that 2 * n_hist fits the split state
                GGML_ASSERT(tensor->ne[axis] % channels == 0);
                std::vector<std::pair<int64_t, uint32_t>> seg;
                for (int64_t c = 0; c < tensor->ne[axis] / channels; c++) {
                    seg.push_back({h*d, uint32_t(1 + r)});
                    seg.push_back({h*v, uint32_t(r)});
                }
                return seg;
            }
            // replay pending inputs, per GDN step: k [d, h], v [d, h] (value padded to d), gates then betas [h]
            if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache)) {
                GGML_ASSERT(tensor->ne[axis] % (h*d) == 0);
                return {{h*d, uint32_t(tensor->ne[axis] / (h*d))}};
            }
            if (std::regex_match(tensor_name, pattern_spgb_cache)) {
                GGML_ASSERT(tensor->ne[axis] % h == 0);
                return {{h, uint32_t(tensor->ne[axis] / h)}};
            }
            return {{tensor->ne[axis], 1}};
    };

    auto get_split_segments = [&](int axis, uint32_t il) -> std::vector<std::pair<int64_t, uint32_t>> {
        if (nc_recr) {
            const std::vector<std::pair<int64_t, uint32_t>> seg = get_split_segments_nc(axis);
            int64_t sum = 0;
            for (const auto & s : seg) {
                GGML_ASSERT(s.first % hparams.ssm_n_group == 0); // every segment spans all heads
                sum += s.first * s.second;
            }
            GGML_ASSERT(sum == tensor->ne[axis]);
            return seg;
        }
        if (is_glm5_next && std::regex_match(tensor_name, pattern_r_cache)) {
            // the conv state holds the q, k and v windows one after the other
            const int64_t d_inner         = hparams.n_head(il) * hparams.n_embd_head_kda;
            const int64_t conv_state_size = (hparams.ssm_d_conv - 1) * d_inner;
            if (tensor->ne[axis] != 3*conv_state_size) {
                // replay: q, k and v histories [d_inner, window + pending], every column is a block of heads
                GGML_ASSERT(tensor->ne[axis] % (3*d_inner) == 0);
                return {{d_inner, uint32_t(tensor->ne[axis] / d_inner)}};
            }
            return {{conv_state_size, 3}};
        }
        if (is_glm5_next && (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                std::regex_match(tensor_name, pattern_spgb_cache))) {
            // replay pending inputs, per token: k [S_k, H], v [S_v, H], then the gates [S_v, H] and the betas (in element 0)
            const int64_t d_inner = hparams.n_head(il) * hparams.n_embd_head_kda;
            GGML_ASSERT(tensor->ne[axis] % d_inner == 0);
            return {{d_inner, uint32_t(tensor->ne[axis] / d_inner)}};
        }
        // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
        // zonos3 has the qwen35 GDN layout, its attention layers have no fused qkv
        if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                ud->model->arch == LLM_ARCH_QWEN4EXP || ud->model->arch == LLM_ARCH_CLEF2 || ud->model->arch == LLM_ARCH_ZONOS3) {

            // fused full attention layers with Q gate tensors that need n_embd doubled:
            if (!hparams.is_recr(il) && (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias))) {
                const int64_t n_embd      = hparams.n_head(il) * hparams.n_embd_head_k(il) * 2;
                const int64_t n_embd_gqa  = hparams.n_embd_v_gqa(il);
                GGML_ASSERT(hparams.n_embd_k_gqa(il) == n_embd_gqa);
                GGML_ASSERT(tensor->ne[axis] == n_embd + 2*n_embd_gqa);
                return {{n_embd, 1}, {n_embd_gqa, 2}};
            }

            const int64_t head_k_dim = hparams.ssm_d_state;
            const int64_t head_v_dim = hparams.ssm_d_state;
            const int64_t n_k_heads  = hparams.ssm_n_group;
            const int64_t n_v_heads  = hparams.ssm_dt_rank;
            const int64_t key_dim    = head_k_dim * n_k_heads;
            const int64_t value_dim  = head_v_dim * n_v_heads;

            // both Qwen 3 Next and Qwen 3.5 support n_v_heads > n_k_heads but the broadcasting pattern is different:
            //   - Qwen 3 Next: [k0_v0, k0_v1, k1_v2, k1_v3] (this is the default split pattern)
            //   - Qwen 3.5:    [k0_v0, k1_v1, k0_v2, k1_v3] (needs segmenting of V on the scale of K to get the correct pattern)
            if (ud->model->arch == LLM_ARCH_QWEN3NEXT) {
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {{key_dim, 2}, {value_dim, 1}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    // the replay layouts need the Qwen 3.5 pattern, llama_context keeps Qwen 3 Next on snapshots
                    GGML_ASSERT(tensor->ne[axis] == (2*key_dim + value_dim) * (hparams.ssm_d_conv - 1));
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2}, {value_dim * (hparams.ssm_d_conv - 1), 1}};
                }
            } else {
                const int64_t head_ratio = n_v_heads / n_k_heads;
                if (std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + 2*value_dim);
                    return {{key_dim, 2 + 2*head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*n_v_heads);
                    return {{n_k_heads, 2*head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {{key_dim, 2 + head_ratio}};
                }
                if ((hparams.is_recr(il) && std::regex_match(tensor_name, pattern_attn_gate_weight)) || std::regex_match(tensor_name, pattern_ssm_out_weight)) {
                    return {{key_dim, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                        std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                    return {{n_k_heads, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    const int64_t n_conv_ch = 2*key_dim + value_dim;
                    if (tensor->ne[axis] != n_conv_ch * (hparams.ssm_d_conv - 1)) {
                        // replay: [channels, window + pending] per cell, every column is a q, k, v block
                        GGML_ASSERT(tensor->ne[axis] % n_conv_ch == 0);
                        return {{key_dim, uint32_t((2 + head_ratio) * (tensor->ne[axis] / n_conv_ch))}};
                    }
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2 + head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_s_cache)) {
                    return {{n_k_heads * head_v_dim * head_v_dim, head_ratio}};
                }
                // replay pending inputs, per token: k [S_k, H_k], v [S_v, H_v], then the gates and betas [H_v]
                if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache)) {
                    GGML_ASSERT(tensor->ne[axis] % key_dim == 0);
                    return {{key_dim, uint32_t(tensor->ne[axis] / key_dim)}};
                }
                if (std::regex_match(tensor_name, pattern_spgb_cache)) {
                    GGML_ASSERT(tensor->ne[axis] % n_k_heads == 0);
                    return {{n_k_heads, uint32_t(tensor->ne[axis] / n_k_heads)}};
                }
            }

            // the FFN is the same for Qwen 3 Next and Qwen 3.5:
            if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
                const int64_t n_ff_exp = hparams.n_ff_exp(il);
                GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
                return {{n_ff_exp, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }

        if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
            const int64_t n_embd_q = hparams.n_head(il) * hparams.n_embd_head_k(il);
            const int64_t n_embd_k = hparams.n_embd_k_gqa(il);
            const int64_t n_embd_v = hparams.n_embd_v_gqa(il);
            GGML_ASSERT(tensor->ne[axis] == n_embd_q + n_embd_k + n_embd_v);
            if (n_embd_k == n_embd_v) {
                return {{n_embd_q, 1}, {n_embd_k, 2}};
            }
            // uneven K/V head sizes (e.g. MiMo d_k=192 d_v=128): split K and V as separate
            // segments so each device gets whole heads of both
            return {{n_embd_q, 1}, {n_embd_k, 1}, {n_embd_v, 1}};
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_up_bias)) {
            const int64_t n_ff = hparams.n_ff(il);
            // some models such as Phi 3 have fused up + gate tensors named "up" tensors, which need to be segmented
            if (tensor->ne[axis] == 2*n_ff) {
                return {{n_ff, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            const int64_t n_ff_exp = hparams.n_ff_exp(il);
            GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
            return {{n_ff_exp, 2}};
        }
        return {{tensor->ne[axis], 1}};
    };

    // NemoChonk recurrent layers: per-segment width of one head (granularity = G heads x width), so the split loop can
    // place the boundary in heads, identically for every segment (no per-width float rounding under -ts)
    auto nc_head_width = [&](const std::vector<std::pair<int64_t, uint32_t>> & segments) -> std::vector<int64_t> {
        std::vector<int64_t> w;
        for (const auto & seg : segments) {
            w.push_back(seg.first / hparams.ssm_n_group);
        }
        return w;
    };

    auto get_split_granularity = [&](int64_t blck_size, uint32_t il, const std::vector<std::pair<int64_t, uint32_t>> & segments) -> std::vector<int64_t> {
        if (nc_recr) {
            // G heads: v-wide slices stay multiples of 128 rows (MMQ's unchecked path) and of the quant block
            const int64_t v = hparams.ssm_d_inner / hparams.ssm_n_group;
            GGML_ASSERT(std::lcm(blck_size, int64_t(128)) % v == 0);
            const int64_t G = std::lcm(blck_size, int64_t(128)) / v;
            std::vector<int64_t> g = nc_head_width(segments);
            GGML_ASSERT(g.size() == segments.size());
            for (int64_t & x : g) {
                x *= G;
            }
            return g;
        }
        // for better performance it may make sense to round up blck_size to a higher power of 2 so that more efficient kernels can be used
        if (is_glm5_next && hparams.is_recr(il)) {
            // KDA, each device holds whole heads
            const int64_t head_dim        = hparams.n_embd_head_kda;
            const int64_t blck_size_perf  = std::lcm(blck_size, 128);
            const int64_t granularity_qkv = std::lcm(blck_size_perf, head_dim);
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight) ||
                    std::regex_match(tensor_name, pattern_kda_conv1d) || std::regex_match(tensor_name, pattern_kda_gate_b) ||
                    std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_attn_out_weight)) {
                return {granularity_qkv};
            }
            if (std::regex_match(tensor_name, pattern_ssm_a) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                return {granularity_qkv / head_dim};
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                // replay: channels first, each segment is a single conv column
                const int64_t conv_state_size = (hparams.ssm_d_conv - 1) * hparams.n_head(il) * head_dim;
                const bool    replay          = tensor->ne[0] != 3*conv_state_size;
                return std::vector<int64_t>(segments.size(), granularity_qkv * (replay ? 1 : hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                    std::regex_match(tensor_name, pattern_spgb_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return {granularity_qkv * head_dim};
            }
        } else if (is_glm5_next) {
            // MLA, each device holds whole heads
            // an even number of heads per device, the HIP tile FA kernel for D=512 needs an even GQA ratio
            const int64_t granularity_head = std::lcm(std::lcm(hparams.n_embd_head_v_mla(), blck_size) / hparams.n_embd_head_v_mla(), int64_t(2));
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                return {granularity_head * hparams.n_embd_head_k_mla()};
            }
            if (std::regex_match(tensor_name, pattern_attn_kv_b_weight)) {
                return {granularity_head};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                return {granularity_head * hparams.n_embd_head_v_mla()};
            }
        } else if (hparams.is_recr(il)) {
            // linear attention
            const int64_t head_dim        = hparams.ssm_d_state;
            const int64_t blck_size_perf  = std::lcm(blck_size, 128);
            const int64_t granularity_qkv = std::lcm(blck_size_perf, head_dim);
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_attn_gate_weight) ||
                    std::regex_match(tensor_name, pattern_ssm_conv1d) || std::regex_match(tensor_name, pattern_ssm_out_weight) ||
                    std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                    std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
            if (std::regex_match(tensor_name, pattern_ssm_beta_alpha)) {
                return std::vector<int64_t>(segments.size(), 2 * (granularity_qkv / head_dim));
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                // replay: [channels, window + pending], each segment is a single conv column
                const int64_t n_conv_ch = 2*hparams.ssm_n_group*hparams.ssm_d_state + hparams.ssm_d_inner;
                const bool    replay    = tensor->ne[0] != n_conv_ch * (hparams.ssm_d_conv - 1);
                return std::vector<int64_t>(segments.size(), granularity_qkv * (replay ? 1 : hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv * head_dim);
            }
            if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_spgb_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
        } else {
            // regular attention
            // with K and V mirrored the unit is 8 query heads: the prefill kernel that reads the top-k list folds 8 heads,
            // a device with 4 or 10 of them would take a dense kernel
            const uint32_t n_gqa    = nc_attn_split ? 8 : hparams.n_gqa(il);
            const uint32_t n_embd_q = n_gqa * hparams.n_embd_head_k(il);

            // to handle head sizes like 80, only increase granularity while it doesn't cause underutilization
            int64_t blck_size_perf = blck_size;
            while (blck_size_perf < 128 && blck_size_perf*ud->n_devices < n_embd_q) {
                blck_size_perf *= 2;
            }

            const int64_t granularity_q    = std::lcm(n_embd_q, blck_size_perf);
            const int64_t granularity_head = granularity_q / hparams.n_embd_head_k(il); // for tensors with one value per head
            if (std::regex_match(tensor_name, pattern_attn_gate_bias)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_head};
            }
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                GGML_ASSERT(segments.size() == 1);
                if (is_dsv4) {
                    return {hparams.n_head(il) / hparams.dsv4_o_group_count};
                }
                return {granularity_head};
            }

            if (is_dsv4) {
                if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    // the grouped output projection requires each device to hold whole groups of heads
                    const int64_t n_head_group = hparams.n_head(il) / hparams.dsv4_o_group_count;
                    return {n_head_group * hparams.n_embd_head_k(il)};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_a_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    return {1};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_b_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    // the boundaries must align with wo_a's per-group split, so quant blocks must not straddle groups
                    GGML_ASSERT(hparams.dsv4_o_lora_rank % blck_size == 0);
                    return {hparams.dsv4_o_lora_rank};
                }
            }
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_q_bias)) {
                GGML_ASSERT(segments.size() == 1);
                // some models have Q gate tensors, for those cases the granularity needs to be doubled:
                // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                        ud->model->arch == LLM_ARCH_QWEN4EXP || ud->model->arch == LLM_ARCH_CLEF2) {
                    return {std::lcm(2*n_embd_q, blck_size_perf)};
                }
                return {granularity_q};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_head * hparams.n_embd_head_v(il)};
            }
            if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
                GGML_ASSERT(segments.size() == 1);
                if (tensor->ne[1] == hparams.n_head(il)) {
                    return {granularity_head};
                }
                return {granularity_q};
            }

            const int64_t granularity_kv = granularity_q / n_gqa;
            // the V head size can differ from the K head size (e.g. MiMo d_k=192 d_v=128):
            // align V tensors to whole V heads at the same head-index scale as Q and K so all
            // three stay in lockstep per device
            const int64_t granularity_v  = (granularity_kv / hparams.n_embd_head_k(il)) * hparams.n_embd_head_v(il);
            if (std::regex_match(tensor_name, pattern_kv_weight) ||
                std::regex_match(tensor_name, pattern_v_exps_weight) ||
                std::regex_match(tensor_name, pattern_kv_bias) ||
                std::regex_match(tensor_name, pattern_kv_cache)) {
                GGML_ASSERT(segments.size() == 1);
                const bool is_v = tensor_name.find("attn_v") != std::string::npos || tensor_name.find("cache_v") != std::string::npos;
                return {is_v ? granularity_v : granularity_kv};
            }
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
                // fused full attention layers need Q gate tensors handled like above:
                // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                        ud->model->arch == LLM_ARCH_QWEN4EXP || ud->model->arch == LLM_ARCH_CLEF2) {
                    return {std::lcm(2*n_embd_q, blck_size_perf), granularity_kv};
                }
                if (segments.size() == 3) {
                    // uneven K/V head sizes: per-segment granularity, V aligned to whole V heads
                    return {granularity_q, granularity_kv, granularity_v};
                }
                GGML_ASSERT(segments.size() == 2);
                return {granularity_q, granularity_kv};
            }
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_up_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_weight) || std::regex_match(tensor_name, pattern_ffn_gate_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_up_weight) ||
                std::regex_match(tensor_name, pattern_ffn_down_weight) ||
                std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
                std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight) ||
                std::regex_match(tensor_name, pattern_ffn_down_shexp_weight)) {
            const int64_t blck_size_perf = std::lcm(blck_size, 128);
            GGML_ASSERT(segments.size() == 1);
            // Even FFN split (OPT-IN: `-of tp-ffn-even`, or LLAMA_TP_FFN_EVEN=1): with no -ts (or an equal one)
            // and a size that divides by the device count, lower the granularity until each device's share is a
            // multiple of it, but never below lcm(blck_size, 64) (MMB needs K % 64 on the down).
            //
            // WHY: Flash-Next's 640-wide experts / shared expert otherwise split 256 / 384 at two devices -- the
            // light GPU waits in every MoE layer's all-reduce.  Gate, up and down all take blck_size from the down
            // (tensor_axis_0), so their SPLIT-AXIS boundaries stay identical and only the grouping changes.
            //
            // WHY OPT-IN (r338): the granularity IS the reduction's grouping, so enabling this moves the logits of
            // every shape it reaches.  On the 2-device Flash-Next point it measures mean KLD 0.0140 / same-top-p
            // 96.47 % against the recorded base (the gate's limit is 0.005 / 98 %), which is BELOW that point's own
            // `-ub 4096` vs `-ub 3840` reordering control (0.0152 / 96.52 %) -- i.e. a reordering, not a defect, but
            // far above "rounding level", so a default run must not carry it (GREEDY-PURITY.md §104).  A 320-row
            // gate/up slice also takes MMQ's bounds-checked variant (ggml_cuda_mmq_needs_fallback: nrows % 128), so
            // it loses the fused gate/up kernel in prefill.  Worth +7 % `draft-mtp` decode and +4 % prefill on that
            // shape: `benchmarks/2026-11-21-ffn-even-split.md`.
            static const bool ffn_even = [] { const char * e = getenv("LLAMA_TP_FFN_EVEN"); return e != nullptr && atoi(e) != 0; }();
            if (ffn_even) {
                const float * ts = ud->model->tensor_split();
                bool equal_ts = true;
                for (size_t j = 1; ts != nullptr && j < ud->n_devices; j++) {
                    equal_ts = equal_ts && ts[j] == ts[0];
                }
                const int64_t ne_s = segments[0].first;
                if (equal_ts && ud->n_devices > 1 && ne_s % (int64_t) ud->n_devices == 0) {
                    const int64_t share = ne_s / (int64_t) ud->n_devices;
                    const int64_t g_min = std::lcm(blck_size, (int64_t) 64);
                    int64_t g = blck_size_perf;
                    while (g > g_min && share % g != 0) {
                        g /= 2;
                    }
                    if (g != blck_size_perf && g % blck_size == 0 && share % g == 0) {
                        if (!ud->ffn_even_logged) {
                            ud->ffn_even_logged = true;
                            LLAMA_LOG_WARN("%s: tensor split: FFN granularity %lld -> %lld so %s splits %lld / device (opt-in: -of tp-ffn-even)\n",
                                    __func__, (long long) blck_size_perf, (long long) g, tensor_name.c_str(), (long long) share);
                        }
                        return {g};
                    }
                }
            }
            return {blck_size_perf};
        }

        if (ud->model->arch == LLM_ARCH_STEP35 || ud->model->arch == LLM_ARCH_LAGUNA) {
            GGML_ASSERT(segments.size() == 1);
            if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
                return {hparams.n_head(il) / hparams.n_head_kv(il)};
            }
        }

        // everything else
        GGML_ASSERT(segments.size() == 1);
        return {1};
    };

    ggml_backend_meta_split_state split_state;
    memset(&split_state, 0, sizeof(split_state));
    tensor_config tc = get_tensor_config();
    split_state.axis = tc.axis;
    if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
        const int64_t blck_size = ggml_blck_size(tc.tensor_axis_0->type);
        const float * tensor_split = ud->model->tensor_split();
        std::vector<float> tensor_split_scan;
        tensor_split_scan.reserve(ud->n_devices);
        for (size_t j = 0; j < ud->n_devices; j++) {
            tensor_split_scan.push_back(tensor_split == nullptr ? 0.0f : tensor_split[(j + tc.rotation) % ud->n_devices]);
            if (j > 0) {
                tensor_split_scan[j] += tensor_split_scan[j - 1];
            }
        }
        const std::vector<std::pair<int64_t, uint32_t>> segments = get_split_segments(split_state.axis, tc.il);
        GGML_ASSERT(segments.size() <= sizeof(split_state.nr)/sizeof(split_state.nr[0]));
        const std::vector<int64_t> granularity = get_split_granularity(blck_size, tc.il, segments);
        // boundaries are placed in units of `unit` elements (1 = elements; a NemoChonk recurrent tensor uses one head)
        const std::vector<int64_t> unit = nc_recr ? nc_head_width(segments) : std::vector<int64_t>(segments.size(), 1);
        for (size_t is = 0; is < segments.size(); is++) {
            const int64_t  u    = unit[is];
            GGML_ASSERT(segments[is].first % u == 0 && granularity[is] % u == 0);
            const int64_t  ne_s = segments[is].first / u;
            const uint32_t nr_s = segments[is].second;
            const int64_t  g_s  = granularity[is] / u;
            int64_t low = 0;
            size_t j = 0;
            for (; j < ud->n_devices - 1; j++) {
                int64_t high = tensor_split_scan.back() == 0.0f ?
                    ne_s * (j+1)/ud->n_devices : ne_s * tensor_split_scan[j]/tensor_split_scan.back();
                if (high % g_s != 0) {
                    high -= high % g_s;
                }
                split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = (high - low) * u;
                low = high;
            }
            split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = (ne_s - low) * u;
            split_state.nr[is] = nr_s;
        }
        split_state.n_segments = segments.size();
    } else {
        memset(split_state.ne, 0, sizeof(split_state.ne));
        split_state.nr[0] = 1;
        split_state.n_segments = 1;
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            GGML_ASSERT(tc.tensor_axis_0 != tensor);
            const ggml_backend_meta_split_state source_split_state = llama_meta_device_get_split_state(tc.tensor_axis_0, userdata);
            GGML_ASSERT(source_split_state.axis >= 0 && source_split_state.axis < GGML_MAX_DIMS);
            for (size_t j = 0; j < ud->n_devices; j++) {
                for (size_t is = 0; is < source_split_state.n_segments; is++) {
                    split_state.ne[j] += source_split_state.ne[is*ud->n_devices + j] * source_split_state.nr[is];
                }
            }
        }
    }
    return split_state;
    GGML_UNUSED(userdata);
}

const char * llm_type_name(llm_type type) {
    switch (type) {
        case LLM_TYPE_14M:           return "14M";
        case LLM_TYPE_17M:           return "17M";
        case LLM_TYPE_22M:           return "22M";
        case LLM_TYPE_33M:           return "33M";
        case LLM_TYPE_47M:           return "47M";
        case LLM_TYPE_60M:           return "60M";
        case LLM_TYPE_70M:           return "70M";
        case LLM_TYPE_80M:           return "80M";
        case LLM_TYPE_109M:          return "109M";
        case LLM_TYPE_137M:          return "137M";
        case LLM_TYPE_140M:          return "140M";
        case LLM_TYPE_149M:          return "149M";
        case LLM_TYPE_160M:          return "160M";
        case LLM_TYPE_190M:          return "190M";
        case LLM_TYPE_220M:          return "220M";
        case LLM_TYPE_230M:          return "230M";
        case LLM_TYPE_250M:          return "250M";
        case LLM_TYPE_256M:          return "256M";
        case LLM_TYPE_270M:          return "270M";
        case LLM_TYPE_335M:          return "335M";
        case LLM_TYPE_350M:          return "350M";
        case LLM_TYPE_360M:          return "360M";
        case LLM_TYPE_395M:          return "395M";
        case LLM_TYPE_410M:          return "410M";
        case LLM_TYPE_450M:          return "450M";
        case LLM_TYPE_475M:          return "475M";
        case LLM_TYPE_558M:          return "558M";
        case LLM_TYPE_700M:          return "700M";
        case LLM_TYPE_770M:          return "770M";
        case LLM_TYPE_780M:          return "780M";
        case LLM_TYPE_950M:          return "950M";
        case LLM_TYPE_0_3B:          return "0.3B";
        case LLM_TYPE_0_5B:          return "0.5B";
        case LLM_TYPE_0_6B:          return "0.6B";
        case LLM_TYPE_0_8B:          return "0.8B";
        case LLM_TYPE_1B:            return "1B";
        case LLM_TYPE_1_2B:          return "1.2B";
        case LLM_TYPE_1_3B:          return "1.3B";
        case LLM_TYPE_1_4B:          return "1.4B";
        case LLM_TYPE_1_5B:          return "1.5B";
        case LLM_TYPE_1_6B:          return "1.6B";
        case LLM_TYPE_1_7B:          return "1.7B";
        case LLM_TYPE_1_8B:          return "1.8B";
        case LLM_TYPE_2B:            return "2B";
        case LLM_TYPE_2_6B:          return "2.6B";
        case LLM_TYPE_2_8B:          return "2.8B";
        case LLM_TYPE_2_9B:          return "2.9B";
        case LLM_TYPE_3B:            return "3B";
        case LLM_TYPE_4B:            return "4B";
        case LLM_TYPE_6B:            return "6B";
        case LLM_TYPE_6_9B:          return "6.9B";
        case LLM_TYPE_7B:            return "7B";
        case LLM_TYPE_8B:            return "8B";
        case LLM_TYPE_9B:            return "9B";
        case LLM_TYPE_10B:           return "10B";
        case LLM_TYPE_11B:           return "11B";
        case LLM_TYPE_12B:           return "12B";
        case LLM_TYPE_13B:           return "13B";
        case LLM_TYPE_14B:           return "14B";
        case LLM_TYPE_15B:           return "15B";
        case LLM_TYPE_16B:           return "16B";
        case LLM_TYPE_20B:           return "20B";
        case LLM_TYPE_26B:           return "26B";
        case LLM_TYPE_27B:           return "27B";
        case LLM_TYPE_30B:           return "30B";
        case LLM_TYPE_31B:           return "31B";
        case LLM_TYPE_32B:           return "32B";
        case LLM_TYPE_34B:           return "34B";
        case LLM_TYPE_35B:           return "35B";
        case LLM_TYPE_36B:           return "36B";
        case LLM_TYPE_40B:           return "40B";
        case LLM_TYPE_65B:           return "65B";
        case LLM_TYPE_70B:           return "70B";
        case LLM_TYPE_120B:          return "120B";
        case LLM_TYPE_142B:          return "142B";
        case LLM_TYPE_236B:          return "236B";
        case LLM_TYPE_290B:          return "290B";
        case LLM_TYPE_314B:          return "314B";
        case LLM_TYPE_405B:          return "405B";
        case LLM_TYPE_456B:          return "456B";
        case LLM_TYPE_671B:          return "671B";
        case LLM_TYPE_SMALL:         return "0.1B";
        case LLM_TYPE_MEDIUM:        return "0.4B";
        case LLM_TYPE_LARGE:         return "0.8B";
        case LLM_TYPE_XL:            return "1.5B";
        case LLM_TYPE_A1_7B:         return "A1.7B";
        case LLM_TYPE_A2_7B:         return "A2.7B";
        case LLM_TYPE_8x7B:          return "8x7B";
        case LLM_TYPE_8x22B:         return "8x22B";
        case LLM_TYPE_16x12B:        return "16x12B";
        case LLM_TYPE_16x3_8B:       return "16x3.8B";
        case LLM_TYPE_10B_128x3_66B: return "10B+128x3.66B";
        case LLM_TYPE_57B_A14B:      return "57B.A14B";
        case LLM_TYPE_816B_A42B:     return "816B.A42B";
        case LLM_TYPE_78B_A3_5B:     return "78B.A3.5B";
        case LLM_TYPE_17B_16E:       return "17Bx16E (Scout)";
        case LLM_TYPE_17B_128E:      return "17Bx128E (Maverick)";
        case LLM_TYPE_A13B:          return "A13B";
        case LLM_TYPE_1B_A400M:      return "1B.A400M";
        case LLM_TYPE_3B_A800M:      return "3B.A800M";
        case LLM_TYPE_7B_A1B:        return "7B.A1B";
        case LLM_TYPE_8B_A1B:        return "8B.A1B";
        case LLM_TYPE_7_9B_A1_3B:    return "7.9B.A1.3B";
        case LLM_TYPE_12B_A2_5B:     return "12B.A2.5B";
        case LLM_TYPE_16B_A1B:       return "16B.A1B";
        case LLM_TYPE_21B_A3B:       return "21B.A3B";
        case LLM_TYPE_24B_A2B:       return "24B.A2B";
        case LLM_TYPE_26B_A4B:       return "26B.A4B";
        case LLM_TYPE_29B_A4B:       return "29B.A4B";
        case LLM_TYPE_30B_A3B:       return "30B.A3B";
        case LLM_TYPE_31B_A3_5B:     return "31B.A3.5B";
        case LLM_TYPE_32B_A9B:       return "32B.A9B";
        case LLM_TYPE_35B_A3B:       return "35B.A3B";
        case LLM_TYPE_48B_A3B:       return "48B.A3B";
        case LLM_TYPE_75B_A9B:       return "75B.A9B";
        case LLM_TYPE_80B_A3B:       return "80B.A3B";
        case LLM_TYPE_A3B:           return "A3B";
        case LLM_TYPE_100B_A6B:      return "100B.A6B";
        case LLM_TYPE_102B_A12B:     return "102B.A12B";
        case LLM_TYPE_106B_A12B:     return "106B.A12B";
        case LLM_TYPE_118B_A8B:      return "118B.A8B";
        case LLM_TYPE_120B_A12B:     return "120B.A12B";
        case LLM_TYPE_122B_A10B:     return "122B.A10B";
        case LLM_TYPE_124B_A5_1B:    return "124B.A5.1B";
        case LLM_TYPE_196B_A11B:     return "196B.A11B";
        case LLM_TYPE_230B_A10B:     return "230B.A10B";
        case LLM_TYPE_428B_A23B:     return "428B.A23B";
        case LLM_TYPE_235B_A22B:     return "235B.A22B";
        case LLM_TYPE_288B_A19B:     return "288B.A19B";
        case LLM_TYPE_300B_A47B:     return "300B.A47B";
        case LLM_TYPE_310B_A15B:     return "310B.A15B";
        case LLM_TYPE_355B_A32B:     return "355B.A32B";
        case LLM_TYPE_397B_A17B:     return "397B.A17B";
        case LLM_TYPE_685B_A37B:     return "685B.A37B";
        case LLM_TYPE_744B_A40B:     return "744B.A40B";
        case LLM_TYPE_2_8T_A50B:     return "2.8T.A50B";
        case LLM_TYPE_320B_A18B:     return "320B.A18B";
        case LLM_TYPE_E2B:           return "E2B";
        case LLM_TYPE_E4B:           return "E4B";
        default:                     return "?B";
    }
}

static const char * llama_expert_gating_func_name(llama_expert_gating_func_type type) {
    switch (type) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX: return "softmax";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID: return "sigmoid";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: return "sqrtsoftplus";
        default:                                    return "unknown";
    }
}

static const std::map<llama_rope_scaling_type, const char *> LLAMA_ROPE_SCALING_TYPES = {
    { LLAMA_ROPE_SCALING_TYPE_NONE,       "none"       },
    { LLAMA_ROPE_SCALING_TYPE_LINEAR,     "linear"     },
    { LLAMA_ROPE_SCALING_TYPE_YARN,       "yarn"       },
    { LLAMA_ROPE_SCALING_TYPE_LONGROPE,   "longrope"   },
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type) {
    return LLAMA_ROPE_SCALING_TYPES.at(rope_scaling_type);
}

static llama_rope_scaling_type llama_rope_scaling_type_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SCALING_TYPES) {
        if (kv.second == name) {
            return (llama_rope_scaling_type) kv.first;
        }
    }

    return LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
}

static const std::map<llama_rope_section_order, const char *> LLAMA_ROPE_SECTION_ORDERS = {
    { LLAMA_ROPE_SECTION_ORDER_TYXZ, "tyxz" },
    { LLAMA_ROPE_SECTION_ORDER_ZYXT, "zyxt" },
};

std::string llama_rope_section_order_name(llama_rope_section_order rope_section_order) {
    return LLAMA_ROPE_SECTION_ORDERS.at(rope_section_order);
}

static llama_rope_section_order llama_rope_section_order_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SECTION_ORDERS) {
        if (kv.second == name) {
            return kv.first;
        }
    }

    return LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED;
}

// Maps GGUF activation names to the FFN op type used by the graph builders.
static const std::map<std::string, std::pair<llm_ffn_op_type, llm_ffn_op_type>> LLM_FFN_OP_TYPES_FROM_STRING = {
    { "gelu",              { LLM_FFN_GEGLU_ERF, LLM_FFN_GELU_ERF } },
    { "gelu_python",       { LLM_FFN_GEGLU_ERF, LLM_FFN_GELU_ERF } },
    { "gelu_pytorch_tanh", { LLM_FFN_GEGLU,     LLM_FFN_GELU } },
    { "gelu_new",          { LLM_FFN_GEGLU,     LLM_FFN_GELU } },
    { "gelu_fast",         { LLM_FFN_GEGLU,     LLM_FFN_GELU } },
    { "gelu_accurate",     { LLM_FFN_GEGLU,     LLM_FFN_GELU } },
    { "gelu_python_tanh",  { LLM_FFN_GEGLU,     LLM_FFN_GELU } },
    { "geglu",             { LLM_FFN_GEGLU,     LLM_FFN_GEGLU } },
    { "silu",              { LLM_FFN_SWIGLU,    LLM_FFN_SILU } },
    { "swish",             { LLM_FFN_SWIGLU,    LLM_FFN_SILU } },
    { "swiglu",            { LLM_FFN_SWIGLU,    LLM_FFN_SWIGLU } },
    { "relu",              { LLM_FFN_REGLU,     LLM_FFN_RELU } },
    { "relu2",             { LLM_FFN_RELU_SQR,  LLM_FFN_RELU_SQR } },
    { "reglu",             { LLM_FFN_REGLU,     LLM_FFN_REGLU } },
};

// transformers names, "gelu" is the exact (erf) variant
static const std::map<std::string, ggml_unary_op> LLM_CLS_ACT_TYPES_FROM_STRING = {
    { "gelu", GGML_UNARY_OP_GELU_ERF },
    { "relu", GGML_UNARY_OP_RELU     },
    { "silu", GGML_UNARY_OP_SILU     },
    { "tanh", GGML_UNARY_OP_TANH     },
};

llm_ffn_op_type llm_ffn_op_type_from_string(const std::string & name, llm_ffn_op_type fallback, bool force_gated) {
    const auto it = LLM_FFN_OP_TYPES_FROM_STRING.find(name);
    if (it != LLM_FFN_OP_TYPES_FROM_STRING.end()) {
        auto op = it->second;
        return force_gated ? op.first : op.second;
    }
    LLAMA_LOG_WARN("%s: unknown activation name '%s', falling back to default\n", __func__, name.c_str());
    return fallback;
}

// CPU: ACCEL -> GPU host -> CPU extra -> CPU
static buft_list_t make_cpu_buft_list(const std::vector<llama_device> & devices, bool use_extra_bufts, bool no_host) {
    buft_list_t buft_list;

    // add ACCEL buffer types
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            auto * buft = ggml_backend_dev_buffer_type(dev);
            // skip
            if (buft != ggml_backend_cpu_buffer_type()) {
                buft_list.emplace_back(dev, buft);
            }
        }
    }

    // add a host buffer type
    // storing the tensors in a host buffer is useful when the processing of large batches
    // is offloaded to a GPU device, since it reduces the time spent on data transfers
    // generally, this will be done using the first device in the list
    // a better approach would be to handle this on a weight-by-weight basis using the offload_op
    // function of the device to determine if it would benefit from being stored in a host buffer
    if (!no_host) {
        for (const auto & dev : devices) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev.dev);
            if (buft) {
                buft_list.emplace_back(dev.dev, buft);
                break;
            }
        }
    }

    // add extra buffer types
    if (use_extra_bufts) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }

        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(cpu_dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add the CPU buffer type
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));
        }
    }

    return buft_list;
}

// GPU: split if LLAMA_SPLIT_MODE_ROW -> GPU
static buft_list_t make_gpu_buft_list(ggml_backend_dev_t dev, llama_split_mode split_mode, const float * tensor_split) {
    buft_list_t buft_list;

    // add the device split buffer type if requested and available
    if (split_mode == LLAMA_SPLIT_MODE_ROW) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto ggml_backend_split_buffer_type_fn = (ggml_backend_split_buffer_type_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type");
        if (ggml_backend_split_buffer_type_fn) {
            size_t dev_index = [&]() {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
                    if (ggml_backend_reg_dev_get(reg, i) == dev) {
                        return i;
                    }
                }
                throw std::runtime_error(format("device %s not found in its backend reg", ggml_backend_dev_name(dev)));
            }();
            auto * buft = ggml_backend_split_buffer_type_fn(dev_index, tensor_split);
            if (buft != nullptr) {
                buft_list.emplace_back(dev, buft);
            }
        } else {
            throw std::runtime_error(format("device %s does not support split buffers", ggml_backend_dev_name(dev)));
        }
    }

    // add the device default buffer type
    buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));

    // add the device extra buffer type (if any)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg) {
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    return buft_list;
}

struct llama_model::impl {
    impl() = default;
    ~impl() = default;

    uint64_t n_elements = 0;

    size_t n_bytes = 0;

    std::string desc_str;

    llama_ftype ftype = LLAMA_FTYPE_ALL_F32;

    // model memory mapped files
    llama_mmaps mappings;
    std::vector<std::string> mapping_paths;

    // objects representing data potentially being locked in memory
    llama_mlocks mlock_bufs;
    llama_mlocks mlock_mmaps;

    // contexts where the model tensors metadata is stored as well as the corresponding buffers:
    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;

    // bytes of the tensors that are read on demand from the mapped file
    size_t lazy_size = 0;
    // bytes reserved by the unified PLE manager's bounded row pool (host RAM)
    size_t lazy_pool_size = 0;

    buft_list_t cpu_buft_list;
    std::map<ggml_backend_dev_t, buft_list_t> gpu_buft_list;

    struct layer_dev {
        ggml_backend_dev_t dev;
        buft_list_t * buft_list;
    };

    layer_dev dev_input = {};
    layer_dev dev_output = {};
    std::vector<layer_dev> dev_layer;

    bool has_tensor_overrides;

    std::vector<float> tensor_split_owned;

    // MTP draft vocabulary subsets by (n_keep, balanced, buffer type), alive while a context holds one
    std::mutex mtp_draft_mutex;
    std::map<std::pair<std::pair<int32_t, bool>, ggml_backend_buffer_type_t>, std::weak_ptr<const llama_mtp_draft_vocab>> mtp_draft_cache;
};

bool llama_prec_policy::apply(ggml_tensor * res, const ggml_tensor * w) const {
    if (!res) {
        return false;
    }

    const ggml_tensor * key = w ? w : res->src[0];
    if (!key) {
        return false;
    }

    bool applied = false;

    const auto it_acc = prec_acc.find(key);
    if (it_acc != prec_acc.end()) {
        applied |= ggml_prec_set_acc(res, it_acc->second);
    }

    const auto it_src1 = prec_src1.find(key);
    if (it_src1 != prec_src1.end()) {
        applied |= ggml_prec_set_src(res, it_src1->second, 1);
    }

    return applied;
}

void llama_prec_policy::load(llama_model_loader & ml, const llama_model & model) {
    std::vector<std::string> tensor_names;
    if (!ml.get_arr(LLM_KV_GENERAL_TENSOR_EXTRA_NAME, tensor_names, false)) {
        return;
    }

    const gguf_context * ctx = ml.metadata;
    const std::string key = ml.llm_kv(LLM_KV_GENERAL_TENSOR_EXTRA_PREC_A4);
    const int kid = gguf_find_key(ctx, key.c_str());
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, kid) != GGUF_TYPE_BOOL) {
        throw std::runtime_error(format("%s must be a bool array", key.c_str()));
    }

    const size_t n_values = gguf_get_arr_n(ctx, kid);
    if (n_values != tensor_names.size()) {
        throw std::runtime_error(format(
            "%s tensor/value length mismatch (%zu vs %zu)",
            key.c_str(), tensor_names.size(), n_values));
    }

    // tensors that can not use 4-bit activations, keep src1 at higher precision
    const int8_t * values = (const int8_t *) gguf_get_arr_data(ctx, kid);
    std::unordered_set<std::string> want;
    for (size_t i = 0; i < n_values; ++i) {
        if (values[i] == 0) {
            want.insert(tensor_names[i]);
        }
    }

    // resolve names to tensor pointers
    for (const auto & [name, w] : model.tensors_by_name) {
        if (want.count(name)) {
            prec_src1.emplace(w, GGML_PREC_Q8);
        }
    }
}

llama_model::llama_model(const llama_model_params & params) : params(params), pimpl(std::make_unique<impl>()) {
    if (params.tensor_split != nullptr) {
        // llama_model_params stores tensor_split as a borrowed pointer, but the model
        // may need it later for tensor-parallel KV-cache split metadata.
        pimpl->tensor_split_owned.assign(params.tensor_split, params.tensor_split + llama_max_devices());
        this->params.tensor_split = pimpl->tensor_split_owned.data();
    }
    pimpl->has_tensor_overrides = params.tensor_buft_overrides && params.tensor_buft_overrides[0].pattern;
}

llama_model::~llama_model() {
    for (auto * lora : loras) {
        delete lora;
    }
}

void llama_model_base::load_stats(llama_model_loader & ml) {
    pimpl->n_elements = ml.n_elements;
    pimpl->n_bytes = ml.n_bytes;
}

void llama_model_base::load_hparams(llama_model_loader & ml) {
    const gguf_context * ctx = ml.metadata;

    // get metadata as string
    for (int i = 0; i < gguf_get_n_kv(ctx); i++) {
        gguf_type type = gguf_get_kv_type(ctx, i);
        if (type == GGUF_TYPE_ARRAY) {
            // only the string arrays listed here are kept, see llama_model_meta_arr_str()
            static const char * const kept_prefixes[] = { "tokenizer.tts_dict" };
            const std::string arr_name = gguf_get_key(ctx, i);
            const bool is_kept = std::any_of(std::begin(kept_prefixes), std::end(kept_prefixes), [&](const char * prefix) {
                return arr_name.rfind(prefix, 0) == 0;
            });
            if (is_kept && gguf_get_arr_type(ctx, i) == GGUF_TYPE_STRING) {
                auto & arr = gguf_kv_arr[arr_name];
                const size_t n = gguf_get_arr_n(ctx, i);
                arr.reserve(n);
                for (size_t j = 0; j < n; j++) {
                    arr.emplace_back(gguf_get_arr_str(ctx, i, j));
                }
            }
            continue;
        }
        const char * name = gguf_get_key(ctx, i);
        const std::string value = gguf_kv_to_str(ctx, i);
        gguf_kv.emplace(name, value);
    }

    load_hparams_hadamard(ml);

    // get general kv
    ml.get_key(LLM_KV_GENERAL_NAME, name, false);

    // everything past this point is not vocab-related
    // for CLIP models, we only need to load tensors, no hparams
    if (hparams.vocab_only || ml.get_arch() == LLM_ARCH_CLIP) {
        return;
    }

    ml.get_key(LLM_KV_CONTEXT_LENGTH,          hparams.n_ctx_train);
    ml.get_key(LLM_KV_VOCAB_SIZE_OUT,          hparams.n_vocab_out_impl, false);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH,        hparams.n_embd);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_OUT,    hparams.n_embd_out_impl, false);
    ml.get_key(LLM_KV_ATTENTION_CAUSAL,        hparams.causal_attn,     false);
    ml.get_key(LLM_KV_POOLING_TYPE,            hparams.pooling_type,    false);
    ml.get_key(LLM_KV_CLASSIFIER_POOLING_TYPE, hparams.pooling_type_cls, false);
    ml.get_key(LLM_KV_CLASSIFIER_FREE_GUIDANCE, hparams.classifier_free_guidance, false);
    std::string act_cls;
    if (ml.get_key(LLM_KV_CLASSIFIER_ACTIVATION, act_cls, false)) {
        const auto it = LLM_CLS_ACT_TYPES_FROM_STRING.find(act_cls);
        GGML_ASSERT(it != LLM_CLS_ACT_TYPES_FROM_STRING.end() && "unsupported classifier activation");
        hparams.act_cls = it->second;
    }
    ml.get_key(LLM_KV_BLOCK_COUNT,             hparams.n_layer_all);
    GGML_ASSERT(hparams.n_layer_all > 0 && hparams.n_layer_all <= LLAMA_MAX_LAYERS);
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,    hparams.n_layer_nextn,   false);
    GGML_ASSERT(hparams.n_layer_nextn <= hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_COUNT,            hparams.n_expert,        false);
    std::fill(hparams.n_expert_used_arr.begin(), hparams.n_expert_used_arr.end(), 0);
    ml.get_key_or_arr(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,      hparams.n_expert_groups, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT, hparams.n_group_used,    false);

    if (arch == LLM_ARCH_HUNYUAN_VL || arch == LLM_ARCH_HUNYUAN_DENSE) {
        if (hparams.n_expert <= 1) {
            hparams.n_expert = 0;
            std::fill(hparams.n_expert_used_arr.begin(), hparams.n_expert_used_arr.end(), 0);
        }
    }

    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        ml.get_key(LLM_KV_FEATURES_LENGTH,  hparams.n_embd);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH, hparams.n_embd_out_impl);

        ml.get_key(LLM_KV_POSNET_EMBEDDING_LENGTH, hparams.posnet.n_embd);
        ml.get_key(LLM_KV_POSNET_BLOCK_COUNT,      hparams.posnet.n_layer);

        ml.get_key(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, hparams.convnext.n_embd);
        ml.get_key(LLM_KV_CONVNEXT_BLOCK_COUNT,      hparams.convnext.n_layer);

        GGML_ASSERT(hparams.posnet.n_layer   <= hparams.n_layer_all);
        GGML_ASSERT(hparams.convnext.n_layer <= hparams.n_layer_all);
    }

    // models may route a different number of experts per layer, so validate the maximum
    uint32_t n_expert_used_max = hparams.n_expert_used_max();

    if (hparams.n_expert > LLAMA_MAX_EXPERTS || n_expert_used_max > hparams.n_expert ||
            (hparams.n_expert > 0 && n_expert_used_max == 0)) {
        throw std::runtime_error(format("invalid expert count: %u experts, %u used", hparams.n_expert, n_expert_used_max));
    }
    if (hparams.n_expert > 0) {
        GGML_ASSERT(hparams.n_expert_groups < hparams.n_expert);
        if (hparams.n_expert_groups > 1) {
            GGML_ASSERT(hparams.n_expert % hparams.n_expert_groups == 0);
            GGML_ASSERT(hparams.n_group_used > 0);
            GGML_ASSERT(hparams.n_group_used < hparams.n_expert_groups);
        }
    } else {
        GGML_ASSERT(hparams.n_expert_groups == 0);
    }

    std::fill(hparams.n_head_arr.begin(),       hparams.n_head_arr.end(),       0);
    std::fill(hparams.n_head_kv_arr.begin(),    hparams.n_head_kv_arr.end(),    0);
    std::fill(hparams.n_ff_arr.begin(),         hparams.n_ff_arr.end(),         0);
    std::fill(hparams.n_ff_exp_arr.begin(),     hparams.n_ff_exp_arr.end(),     0);

    std::fill(hparams.rope_sections.begin(), hparams.rope_sections.end(), 0);
    std::fill(hparams.rope_pattern.begin(),  hparams.rope_pattern.end(), 1);
    std::fill(hparams.is_swa_impl.begin(),   hparams.is_swa_impl.end(), 0);
    std::fill(hparams.is_recr_impl.begin(),  hparams.is_recr_impl.end(),  llm_arch_is_recurrent(ml.get_arch()) ? 1 : 0);
    std::fill(hparams.is_indexer_full_impl.begin(), hparams.is_indexer_full_impl.end(), 0);
    std::iota(hparams.kv_source_impl.begin(), hparams.kv_source_impl.end(), 0);

    std::fill(hparams.xielu_alpha_n.begin(), hparams.xielu_alpha_n.end(), 0.0f);
    std::fill(hparams.xielu_alpha_p.begin(), hparams.xielu_alpha_p.end(), 0.0f);
    std::fill(hparams.xielu_beta.begin(),    hparams.xielu_beta.end(), 0.0f);
    std::fill(hparams.xielu_eps.begin(),     hparams.xielu_eps.end(), 0.0f);

    std::fill(hparams.swiglu_clamp_exp.begin(),   hparams.swiglu_clamp_exp.end(),   0.0f);
    std::fill(hparams.swiglu_clamp_shexp.begin(), hparams.swiglu_clamp_shexp.end(), 0.0f);
    std::fill(hparams.swiglu_clamp.begin(),       hparams.swiglu_clamp.end(),       0.0f);

    ml.get_key_or_arr(LLM_KV_FEED_FORWARD_LENGTH,  hparams.n_ff_arr,   hparams.n_layer_all, false);
    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head_arr, hparams.n_layer_all, false);

    // Populate deepstack_mapping_arr - initialized to -1 (no deepstack)
    std::fill(hparams.deepstack_mapping_arr.begin(), hparams.deepstack_mapping_arr.end(), -1);

    // n_head_kv is optional, default to n_head
    hparams.n_head_kv_arr = hparams.n_head_arr;

    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv_arr, hparams.n_layer_all, false);

    bool rope_finetuned = false;
    ml.get_key(LLM_KV_ROPE_SCALING_FINETUNED, rope_finetuned, false);
    hparams.rope_finetuned = rope_finetuned;

    hparams.n_ctx_orig_yarn = hparams.n_ctx_train;
    ml.get_key(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, hparams.n_ctx_orig_yarn, false);

    // rope_freq_base (optional)
    hparams.rope_freq_base_train = 10000.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);

    std::string rope_scaling("linear");
    ml.get_key(LLM_KV_ROPE_SCALING_TYPE, rope_scaling, false);
    hparams.rope_scaling_type_train = llama_rope_scaling_type_from_string(rope_scaling);
    GGML_ASSERT(hparams.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED);

    std::string rope_section_order("tyxz");
    ml.get_key(LLM_KV_ROPE_SECTION_ORDER, rope_section_order, false);
    hparams.rope_section_order = llama_rope_section_order_from_string(rope_section_order);
    if (hparams.rope_section_order == LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED) {
        throw std::runtime_error("unknown rope section order: " + rope_section_order);
    }

    // TODO: Handle SWA metadata similarly when models start implementing it
    // rope_freq_scale (inverse of the kv) is optional
    float ropescale = 0.0f;
    if (!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, ropescale, false)) {
        // try the old key name
        ml.get_key(LLM_KV_ROPE_SCALE_LINEAR, ropescale, false);
    }
    hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;

    ml.get_key(LLM_KV_ROPE_SCALING_ATTN_FACTOR,      hparams.rope_attn_factor,   false);
    ml.get_key(LLM_KV_ROPE_SCALING_ALPHA,            hparams.rope_scaling_alpha, false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR,  hparams.yarn_ext_factor,    false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR, hparams.yarn_attn_factor,   false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_FAST,   hparams.yarn_beta_fast,     false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   hparams.yarn_beta_slow,     false);

    // non-transformer models do not have attention heads
    if (hparams.n_head() > 0) {
        // gpt-neox n_rot = rotary_pct * (n_embd / n_head)
        // gpt-j n_rot = rotary_dim

        hparams.n_embd_head_k_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH, hparams.n_embd_head_k_full, false);

        hparams.n_embd_head_v_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH, hparams.n_embd_head_v_full, false);

        // sanity check for n_rot (optional)
        hparams.n_rot_full = hparams.n_embd_head_k_full;

        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot_full, false);

        if (arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_DECI || arch == LLM_ARCH_FALCON || arch == LLM_ARCH_LLAMA_EMBED) {
            if (hparams.n_rot_full != hparams.n_embd_head_k_full) {
                throw std::runtime_error(format("invalid n_rot: %u, expected %u", hparams.n_rot_full, hparams.n_embd_head_k_full));
            }
        }
    } else {
        hparams.n_rot_full = 0;
        hparams.n_embd_head_k_full = 0;
        hparams.n_embd_head_v_full = 0;
    }

    // head size and n_rot for SWA layers
    {
        hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
        hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA, hparams.n_embd_head_k_swa, false);
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, hparams.n_embd_head_v_swa, false);

        hparams.n_rot_swa = hparams.n_rot_full;
        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA, hparams.n_rot_swa, false);
    }

    // for classifier models
    ml.get_arr(LLM_KV_CLASSIFIER_OUTPUT_LABELS, classifier_labels, false);
    if (!classifier_labels.empty()) {
        hparams.n_cls_out = classifier_labels.size();
    }

    // for decision models
    ml.get_arr(LLM_KV_DECISION_LABELS, decision_labels, false);
    {
        const gguf_context * ctx = ml.metadata;
        const std::string prefix = std::string(llm_arch_name(arch)) + ".decision.calibration.";
        for (int64_t i = 0; i < gguf_get_n_kv(ctx); i++) {
            const std::string key = gguf_get_key(ctx, i);
            if (key.rfind(prefix, 0) == 0) {
                ml.get_arr(key, decision_calibration[key.substr(prefix.size())]);
            }
        }
    }

    // per-arch hparams
    load_arch_hparams(ml);

    pimpl->n_bytes = ml.n_bytes;

    pimpl->desc_str = arch_name() + " " + type_name() + " " + ml.ftype_name();

    pimpl->ftype = ml.ftype;

    if (hparams.f_max_alibi_bias > 0.0f) {
        hparams.use_alibi = true;
    }

    hparams.rope_type = llama_model_rope_type(this);

    if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ && hparams.n_pos_per_embd() != 4) {
        throw std::runtime_error("rope section order " + llama_rope_section_order_name(hparams.rope_section_order) + " requires M-RoPE");
    }
}

void llama_model_base::load_vocab(llama_model_loader & ml) {
    const auto kv = LLM_KV(arch);

    vocab.load(ml, kv);
}

void llama_model_base::load_prec_policy(llama_model_loader & ml) {
    // the reference computes the router in F32: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L565
    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS || hparams.expert_router_f32) {
        for (const auto & layer : layers) {
            prec_policy.set_acc(layer.ffn_gate_inp, GGML_PREC_F32);
        }
    }

    if (getenv("LLAMA_MOE_AMAX_SKIP") != nullptr) {
        LLAMA_LOG_WARN("LLAMA_MOE_AMAX_SKIP is set - the MoE amax rescaling is disabled\n");

        if (llm_arch_mmid_down_bf16(arch)) {
            for (const auto & layer : layers) {
                if (layer.ffn_down_exps) {
                    prec_policy.set_src1(layer.ffn_down_exps, GGML_PREC_BF16);
                }
            }
        }
    }

    // per-tensor activation precision policy
    prec_policy.load(ml, *this);
}

// The layer split places a cache slot with the weights it reads (see `llama_model::layer_weights()`).
// `LLAMA_LAYER_WEIGHTS=0` is the A/B and bisect arm: the pre-r427 placement, which counted every cache slot
// as its own layer (DIAGNOSTIC.md §43).  Read once, like every other load-time arm.
static bool llama_layer_weights_placement() {
    static const bool on = []() {
        const char * env = getenv("LLAMA_LAYER_WEIGHTS");
        return env == nullptr || atoi(env) != 0;
    }();
    return on;
}

// Load-time hint for the RDNA4 pinned-mode BF16 dense path (correctness audit A6, r568).  When
// ROCBLAS_USE_HIPBLASLT=0 on RDNA4 and a model has substantial BF16 dense MMB weights, the default is the
// exact-order FP32-FMA path, which is bit-identical to the pinned rocBLAS chain.  The pre-r568 WMMA/tiny-M
// arm is faster but diverges past the prefill-logit limits, so say so once, with how to opt in and what it
// costs.  Written to stderr rather than LLAMA_LOG_WARN so llama-cli's default verbosity (LOG_LEVEL_ERROR)
// shows it too; the delivery's other load/arg notices use the same channel (common/arg.cpp).
// The conditions mirror mmb.cu's routing, spelled here without a block-0006 symbol (block closure).
static bool llama_hint_env_flag(const char * name) {
    const char * e = getenv(name);
    return e == nullptr || atoi(e) != 0;
}

bool llama_hint_device_rdna4(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return false;
    }
    if (ggml_backend_dev_is_meta(dev)) {
        const size_t n = ggml_backend_meta_dev_n_devs(dev);
        for (size_t i = 0; i < n; ++i) {
            if (llama_hint_device_rdna4(ggml_backend_meta_dev_simple_dev(dev, i))) {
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
    return strtol(p + 3, nullptr, 16) >= 0x1200;   // gfx1200/gfx1201 = RDNA4
}

// GGML_CUDA_Q4K_STRIPS=1: repack the Q4_K matrices that only MUL_MAT reads (q4k-strips.cuh)
static void llama_model_q4k_strips(const std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> & ctxs_bufs) {
    const char * e = getenv("GGML_CUDA_Q4K_STRIPS");
    if (e == nullptr || atoi(e) == 0) {
        return;
    }
    static const std::regex names("blk\\.\\d+\\.(ffn_(gate|up|down)|attn_(q|k|v|gate|output))\\.weight|output\\.weight|fc\\.weight");
    int n = 0, n_large = 0, n_q4k = 0;
    for (const auto & [ctx, bufs] : ctxs_bufs) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (t->type != GGML_TYPE_Q4_K || t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
                continue;
            }
            n_q4k++;
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
            if (dev == nullptr || !std::regex_match(t->name, names)) {
                continue;
            }
            auto * convert = (bool (*)(ggml_tensor *)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_q4k_strips_convert");
            n_large += t->ne[0] >= 4096 && ggml_nelements(t) >= 16*1000*1000;
            n += convert != nullptr && convert(t);
        }
    }
    // warning level: the server shows no lower one of the library by default, and a file without uniform scales is only slower
    LLAMA_LOG_WARN("%s: %d of %d large Q4_K tensors repacked (%d Q4_K tensors in all)%s\n", __func__, n, n_large, n_q4k,
        n < n_large ? ": the others keep the normal layout and are slower (scales not uniform, or GPU / shape not supported)" : "");
    if (n > 0) {
        const char * q4kw = getenv("GGML_CUDA_Q4KW");
        if (q4kw != nullptr && atoi(q4kw) != 0) {
            LLAMA_LOG_WARN("%s: GGML_CUDA_Q4KW=1 does not apply to the %d repacked tensors (the strips layout is not Q4_K; pick one switch)\n", __func__, n);
        }
    }
}

static void llama_model_hint_bf16_dense(
        const std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> & ctxs_bufs) {
    if (!llama_hint_env_flag("GGML_CUDA_MMB") ||
        !llama_hint_env_flag("GGML_CUDA_MMB_BF16W")) {
        return;
    }
    {
        const char * e = getenv("GGML_CUDA_MMB_BF16_DENSE");
        if (e != nullptr && atoi(e) == 0) {
            return;
        }
    }
    {
        const char * e = getenv("GGML_CUDA_MMB_BF16_LEGACY");
        if (e != nullptr && e[0] != '\0') {
            return;   // the operator already chose one arm
        }
    }
    {
        const char * e = getenv("ROCBLAS_USE_HIPBLASLT");
        if (e == nullptr || atoi(e) != 0) {
            return;   // hipBLASLt-on default does not take the BF16 dense MMB path
        }
    }
    size_t n_tensors = 0;
    size_t n_bytes   = 0;
    for (const auto & [ctx, bufs] : ctxs_bufs) {
        (void) bufs;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (t->type != GGML_TYPE_BF16 || t->view_src != nullptr) continue;
            if (t->ne[2] != 1 || t->ne[3] != 1) continue;
            if (t->ne[0] % 64 != 0 || t->ne[1] < 8) continue;   // 1-D norms / tiny tables
            if (t->name[0] != '\0' && strstr(t->name, "token_embd") != nullptr) continue;   // GET_ROWS, not a GEMM
            if (t->buffer == nullptr) continue;
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
            if (ggml_backend_buft_is_host(buft)) continue;
            if (!llama_hint_device_rdna4(ggml_backend_buft_get_device(buft))) continue;
            n_tensors++;
            n_bytes += ggml_nbytes(t);
        }
    }
    if (n_tensors == 0 || n_bytes < 8u * 1024u * 1024u) {
        return;
    }
    fprintf(stderr,
            "warn: load_tensors: RDNA4 with ROCBLAS_USE_HIPBLASLT=0: %zu BF16 dense weight tensor(s) (%.1f MiB) "
            "take the exact-order FP32-FMA BF16 dense path (bit-identical to the pinned rocBLAS chain).  "
            "The pre-r568 WMMA/tiny-M BF16 path is faster -- measured pinned Flash-Next ~3110 vs ~2537 t/s "
            "(+23 %% vs exact, +45 %% vs pinned stock) -- but is NOT bit-identical: mean KLD ~0.0118 / "
            "same-top-p ~96.6 %% against the pinned stock chain, over the 0.005 / 98.0 %% limits.  "
            "Enable it deliberately with GGML_CUDA_MMB_BF16_LEGACY=1; use GGML_CUDA_MMB_BF16_DENSE=0 for stock rocBLAS.\n",
            n_tensors, (double) n_bytes / (1024.0 * 1024.0));
    fflush(stderr);
}

bool llama_model_base::load_tensors(llama_model_loader & ml) {
    const auto & split_mode   = params.split_mode;
    const bool use_mlock      = params.load_mode == LLAMA_LOAD_MODE_MLOCK || params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK;
    const auto & tensor_split = params.tensor_split;

    // Place each set of weights once. Extra KV slots reuse the original layer and device.
    const int n_layer_all = llama_model_n_layer_offload(this);
    const int n_gpu_layers = this->n_gpu_layers();

    const bool use_mmap_buffer = true;

    this->ml = &ml; // to be used by create_tensor() and load_arch_tensors()

    if (ml.use_mmap && params.load_mode == LLAMA_LOAD_MODE_AUTO) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.use_mmap = false;
                // keep the lazy policy/transport view consistent with the resolved load mode
                ml.lazy.loader_use_mmap = false;
                break;
            }
        }
    }

    const char * load_mode_name = params.load_mode == LLAMA_LOAD_MODE_AUTO
        ? llama_load_mode_name(ml.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE)
        : llama_load_mode_name(params.load_mode);

    LLAMA_LOG_INFO("%s: loading model tensors, this can take a while... (load_mode = %s)\n",
        __func__, load_mode_name);

    // build a list of buffer types for the CPU and GPU devices
    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);
    for (const auto & dev : devices) {
        buft_list_t buft_list = make_gpu_buft_list(dev.dev, split_mode, tensor_split);
        // add CPU buffer types as a fallback
        buft_list.insert(buft_list.end(), pimpl->cpu_buft_list.begin(), pimpl->cpu_buft_list.end());
        pimpl->gpu_buft_list.emplace(dev.dev, std::move(buft_list));
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        throw std::runtime_error(format("%s: no CPU backend found", __func__));
    }

    // calculate the split points
    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + n_devices(), [](float x) { return x == 0.0f; });
    std::vector<float> splits(n_devices());
    if (all_zero) {
        // default split, by free memory
        for (size_t i = 0; i < n_devices(); ++i) {
            ggml_backend_dev_t dev = devices[i].dev;
            size_t total;
            size_t free;
            ggml_backend_dev_memory(dev, &free, &total);

            // devices can return 0 bytes for free and total memory if they do not
            // have any to report. in this case, we will use the host memory as a fallback
            // fixes: https://github.com/ggml-org/llama.cpp/issues/18577
            if (free == 0 && total == 0) {
                ggml_backend_dev_memory(cpu_dev, &free, &total);
            }
            splits[i] = free;
        }
    } else {
        std::copy(tensor_split, tensor_split + n_devices(), splits.begin());
    }

    // sum and normalize the splits to get the split points
    float split_sum = 0.0f;
    for (size_t i = 0; i < n_devices(); ++i) {
        split_sum += splits[i];
        splits[i] = split_sum;
    }
    for (size_t i = 0; i < n_devices(); ++i) {
        splits[i] = split_sum != 0.0f ? splits[i] / split_sum : float(i + 1) / n_devices();
    }

    // The layer split divides the placement units: the layers that carry their own weights, then the
    // output layer.  For every model that visits each layer once these ARE the cache slots (`n_layer_all`),
    // so nothing moves.  A model that repeats a set of layers over SHARED weights has more cache slots than
    // weight layers (inkling2_loop: 24 blocks, 12 of them run three times, 48 slots), and counting the slots
    // hands the device that receives the low half of them every weight while the other carries only the
    // repeated passes' caches -- the graph then runs the whole model on one card and reads its KV over the
    // link, which measured 0.55x the prefill and 0.47x the decode of ONE card on the r426 tree, and made a
    // file that fits the pair fail its compute-buffer allocation.  `LLAMA_LAYER_WEIGHTS=0` is the pre-r427
    // placement (DIAGNOSTIC.md §43).  issue #420.
    const int n_layer_place = n_layer_weights();

    const int i_gpu_start = std::max(n_layer_place + 1 - n_gpu_layers, 0);
    const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_place + 1);
    // resolve one placement unit: a layer that carries weights, or `n_layer_place` for the output layer
    auto get_place_buft_list = [&](int ip) -> llama_model::impl::layer_dev {
        const bool is_swa = ip < n_layer_all && hparams.is_swa(ip);
        if (ip < i_gpu_start || (ip - i_gpu_start) >= act_gpu_layers) {
            LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", ip, ggml_backend_dev_name(cpu_dev), is_swa);
            return {cpu_dev, &pimpl->cpu_buft_list};
        }
        const int layer_gpu = std::upper_bound(splits.begin(), splits.begin() + n_devices(), float(ip - i_gpu_start)/act_gpu_layers) - splits.begin();
        auto * dev = devices.at(layer_gpu).dev;
        LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", ip, ggml_backend_dev_name(dev), is_swa);
        return {dev, &pimpl->gpu_buft_list.at(dev)};
    };

    // resolve every placement unit once (the output layer is the unit after the last weight layer)
    std::vector<llama_model::impl::layer_dev> dev_place(n_layer_place + 1);
    for (int ip = 0; ip <= n_layer_place; ++ip) {
        dev_place[ip] = get_place_buft_list(ip);
    }

    // assign the input layer.  Default: the upstream host placement.  On a discrete multi-GPU box
    // the input embedding then lives in host memory and the scheduler peels a CPU split off every
    // graph; the 0029 single-thread heuristic keeps that split from spinning the OpenMP pool, and
    // on gfx1201 it measures faster than the alternatives (see the OP-1 structural record).
    // LLAMA_DEVICE_INPUT=1 places the input layer on the output layer's device instead, so the
    // token-embedding GET_ROWS runs inside the GPU graph (on a tensor-split build, on the Meta
    // device) and there is no CPU split at all.  It is opt-in because the Meta-split GPU gather is
    // ~2.6% slower for MTP than the single-threaded CPU gather; the huge per-layer token embedding
    // stays host-resident either way (see create_tensor).
    static const bool dev_input_on = getenv("LLAMA_DEVICE_INPUT") != nullptr;
    if (dev_input_on) {
        pimpl->dev_input = dev_place[n_layer_place];
    } else {
        pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };
    }

    // assign the repeating layers to the devices according to the splits, each cache slot with the
    // placement unit whose weights it reads (see `layer_weights()`)
    pimpl->dev_layer.resize(hparams.n_layer_all);
    for (int il = 0; il < n_layer_all; ++il) {
        const int ip = llama_layer_weights_placement() ? layer_weights(il) : il;
        pimpl->dev_layer[il] = dev_place[ip];
        if (ip != il) {
            LLAMA_LOG_DEBUG("load_tensors: slot %3d reads weights layer %3d on device %s\n",
                    il, ip, ggml_backend_dev_name(dev_place[ip].dev));
        }
    }

    // assign the output layer
    pimpl->dev_output = dev_place[n_layer_place];

    // issue #439: record WHERE the weights land, before the `-lme` plan runs.  The plan's memory-fit
    // arithmetic charges a weight to the pool it will occupy, so a device allocation on a platform where the
    // device has a pool of its own (a Windows/WDDM dedicated segment) is not charged against system RAM --
    // while on a Linux APU, where a device allocation IS system RAM, it still is.  The placement is the one
    // resolved above, so the plan and the load cannot disagree about which layers are on the device; a
    // non-layer weight is left out deliberately (the plan charges it to the host pool, the conservative
    // direction) and an appended MTP/nextn head follows the output layer.
    {
        ml.layer_on_device.assign((size_t) n_layer_place, 0);
        for (int ip = 0; ip < n_layer_place; ++ip) {
            ml.layer_on_device[(size_t) ip] =
                dev_place[ip].dev != nullptr &&
                ggml_backend_dev_type(dev_place[ip].dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
        }
        ml.output_on_device = pimpl->dev_output.dev != nullptr &&
                ggml_backend_dev_type(pimpl->dev_output.dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
    }

    const auto TENSOR_NOT_REQUIRED = llama_model_loader::TENSOR_NOT_REQUIRED;

    // create tensors for the weights
    {
        // TODO: move to a separate function
        const auto tn = LLM_TN(arch);

        const int64_t n_expert = hparams.n_expert;

        if (n_expert > 0 && hparams.n_expert_used_max() == 0) {
            throw std::runtime_error("model has expert layers but no expert layers are used");
        }

        layers.resize(hparams.n_layer_all);

        // wip/host-expert-tier: decide the `-lme` budget and WHICH host-expert tensors get a pinned master
        // BEFORE any of them is placed.  Every input it needs (the tensor index, the `-ncmoe` selection, the
        // heat prior, MemAvailable) is known here, and a per-tensor decision cannot be revisited once the
        // buffers are allocated.
        // NB: the `-ncmoe` tail bound is the TRUNK's WEIGHT layers: not `n_layer_all` (which also counts the
        // appended nextn/MTP head) and not the cache slots (which outnumber the weight layers on a model that
        // repeats layers).  `create_tensor` names the file's own `blk.<i>` blocks, so a bound in slot space
        // asks for `blk.36..47` on a 24-block model and silently hosts NOTHING (issue #420).
        // A shared host/device memory pool (an integrated GPU) is ONE pool: hosting an expert set there buys
        // nothing, and the tier that serves a host master is denied on such a device, so the consumer would
        // read a page the GPU cannot address (measured on gfx1151: Qwen3.8-Flash-Next at `-ncmoe 24`/`48`
        // faults in `mul_mat_q<Q2_0,16>` at a host address; the same arms fault on the pre-re-base r235
        // binary).  `-ncmoe`/`-cmoe`/a CPU expert override is refused there and every weight stays on the
        // device, which is the whole point of a unified pool.
        {
            bool umem = false;
            for (const auto & d : devices) {
                if (ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    umem = true;
                    break;
                }
            }
            if (umem) {
                ml.set_host_experts_umem(true);
            }
        }

        ml.plan_host_expert_placement(n_layer_trunk());

        // call the per-model loading function
        load_arch_tensors(ml);

        for (int i = 0; i < n_layer_all; ++i) {
            auto & layer = layers[i];

            if (hparams.has_kv(i)) {
                layer.k_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_K, "k_scale", i), {1}, TENSOR_NOT_REQUIRED);
                layer.v_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_V, "v_scale", i), {1}, TENSOR_NOT_REQUIRED);

                if ((layer.k_cache_s && layer.k_cache_s->type != GGML_TYPE_F32) ||
                    (layer.v_cache_s && layer.v_cache_s->type != GGML_TYPE_F32)) {
                    throw std::runtime_error(format("KV cache scales for layer %d must be F32", i));
                }
            }
        }
        post_arch_tensors(ml);
        for (size_t i = 0; i < layer_reuse.size(); ++i) {
            layers[n_layer_all + i] = layers[layer_reuse[i]];
            pimpl->dev_layer[n_layer_all + i] = pimpl->dev_layer[layer_reuse[i]];
        }
    }

    ml.done_getting_tensors();

    pimpl->lazy_pool_size = ml.lazy.pool_bytes;

    if (per_layer_tok_embd && ml.lazy.has(per_layer_tok_embd)) {
        LLAMA_LOG_INFO("%s: enabling prefetch for '%s'\n", __func__, per_layer_tok_embd->name);

        can_prefetch.insert(per_layer_tok_embd);
    }

    // populate tensors_by_name
    bool has_host_exps = false;
    for (auto & [ctx_key, ctx_ptr] : ml.ctx_map) {
        const bool is_host = ggml_backend_buft_is_host(ctx_key.buft);
        for (auto * cur = ggml_get_first_tensor(ctx_ptr.get()); cur != NULL; cur = ggml_get_next_tensor(ctx_ptr.get(), cur)) {
            const char * name = ggml_get_name(cur);
            tensors_by_name.emplace_back(name, cur);
            if (!has_host_exps && is_host && strstr(name, "exps.weight") != nullptr) {
                has_host_exps = true;
            }
        }
    }

    // wip/moe-cache-autosize: host-resident MoE expert bytes for the --fit arena floor reservation
    moe_host_expert_bytes = ml.moe_host_expert_bytes;

    load_prec_policy(ml);

    // simple heuristic to disable prefetch when it is (probably) not helpful
    // if the model (without the lazy tensors, which are never prefetched) is larger than host RAM, then the first shards may be evicted before they are uploaded,
    // defeating the purpose of prefetching in the first place
    bool prefetch = true;
    if (ml.use_mmap && !use_mlock && act_gpu_layers > 0) {
        size_t free, total;
        ggml_backend_dev_memory(cpu_dev, &free, &total);
        prefetch = !has_host_exps && (total == 0 || ml.n_bytes - ml.lazy.n_bytes() <= total);
    }
    ml.init_mappings(prefetch, use_mlock ? &pimpl->mlock_mmaps : nullptr);

    pimpl->mappings.reserve(ml.mappings.size());

    // create the backend buffers
    // note: the buffers are owned by pimpl->ctxs_bufs, this is a raw-pointer view used to load the data
    std::vector<std::pair<ggml_context *, std::vector<ggml_backend_buffer_t>>> ctx_bufs;
    ctx_bufs.reserve(ml.ctx_map.size());

    // reserve hint: each context creates one buffer per file, or more when its tensors are spread
    //     across disjoint ranges of a file (see get_mapping_ranges)
    pimpl->ctxs_bufs.reserve(ml.ctx_map.size() * ml.files.size());

    for (auto & [ctx_key, ctx_ptr] : ml.ctx_map) {
        ggml_backend_buffer_type_t buft = ctx_key.buft;
        ggml_context * ctx = ctx_ptr.get();

        // skip contexts without tensors
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        if (ctx_key.lazy) {
            pimpl->lazy_size += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
        }

        // check if it is possible to use buffer_from_host_ptr with this buffer type
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            // FIXME: workaround for CPU backend buft having a NULL device
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!dev) {
                throw std::runtime_error(format("%s: no CPU backend found", __func__));
            }
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        bool buffer_from_host_ptr_supported = props.caps.buffer_from_host_ptr;
        bool is_default_buft = buft == ggml_backend_dev_buffer_type(dev);

        std::vector<ggml_backend_buffer_ptr> bufs;

        // a lazy context is mapped whatever the load mode, but the memory-fit pass maps nothing.
        // `--lazy-mode off` and auto-below tables are ordinary tensors under --load-mode and never
        // enter a lazy context.
        const bool is_lazy_mapped = ctx_key.lazy && !ml.no_alloc;

        // wip/host-expert-master-drop (TODO #55): a POOL-BACKED host expert master keeps its tensors in
        // the read-only model mapping instead of a full pinned allocation (`--host-experts pool`).  The
        // mapping is the source of truth (page cache / GGUF on disk, reclaimable), the bounded pinned
        // pool is the only non-swappable tier, and every GPU read is served through it -- so a host
        // expert set larger than RAM runs by streaming from disk.  The buffer type still carries this
        // device, so the expert op stays on the GPU and nothing about the schedule changes.
        const bool host_master_mapped = ml.host_expert_master_mapped() && !ml.no_alloc && dev != nullptr && buft != nullptr &&
            buft == ggml_backend_dev_moe_host_master_buft(dev);

        if (host_master_mapped) {
            const size_t max_size = ggml_get_max_tensor_size(ctx);

            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                // the mmap regions that contain this context's tensors of this file (a pool-backed master
                // can be split into several disjoint ranges, so one buffer per range)
                void * addr = ml.mappings.at(idx)->addr();

                for (const auto & range : ml.get_mapping_ranges(idx, ctx)) {
                    ggml_backend_buffer_t buf = ggml_backend_host_buffer_from_ptr(
                            buft, (char *) addr + range.first, range.last - range.first, max_size);
                    if (buf == nullptr) {
                        throw std::runtime_error(format("unable to map %s buffer over the model mapping (range %zu..%zu); "
                                                        "use --host-experts pinned or a smaller tensor layout",
                                                        ggml_backend_buft_name(buft), range.first, range.last));
                    }
                    bufs.emplace_back(buf);
                }
            }

            // the tensors point directly into the mapping: the pages must survive the load
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                const auto * w = ml.get_weight(ggml_get_name(t));
                if (w != nullptr) {
                    ml.mark_mmap_used((uint32_t) w->idx, w->offs, ggml_nbytes(t));
                }
            }
            if (bufs.empty()) {
                throw std::runtime_error(format("host expert master: no mapped range covers the %s expert tensors",
                                                ggml_backend_buft_name(buft)));
            }
        } else if ((ml.use_mmap || is_lazy_mapped) && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft &&
                !llama_model_tensor_has_converted(ml, ctx)) {
            GGML_ASSERT(!ml.no_alloc);
            const size_t max_size = ggml_get_max_tensor_size(ctx);

            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                // map the mmap regions that contain the tensors of this context
                // this is important for metal with apple silicon: a backend buffer pins everything it
                //     wraps, so the regions owned by the other contexts (lazy tensors read on demand
                //     from disk, MoE tensors kept on the CPU, etc) are left out and stay out of RAM
                // this also allows using partial offloading when the model size exceeds the metal buffer
                //     size, but not the RAM size
                void * addr = ml.mappings.at(idx)->addr();

                for (const auto & range : ml.get_mapping_ranges(idx, ctx)) {
                    ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) addr + range.first, range.last - range.first, max_size);
                    if (buf == nullptr) {
                        throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
                    }
                    bufs.emplace_back(buf);
                }
            }

            // record the exact mmap-backed ranges before any data is loaded, so the loader's
            // per-tensor release never unmaps pages that a host-pointer tensor points into
            // (a tied embedding is loaded once mmap-backed and once copied to a device)
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                const auto * w = ml.get_weight(ggml_get_name(t));
                if (w != nullptr) {
                    ml.mark_mmap_used((uint32_t) w->idx, w->offs, ggml_nbytes(t));
                }
            }
        } else {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc) {
                buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = buf; // set dummy buffer for weights so that the backend scheduler won't try to allocate them
                }
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
            }
            if (buf == nullptr) {
                throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
            }
            // lock the buffers that hold the tensors: a multi_buffer has no base, and its parts are pageable memory when pinning fails
            if (use_mlock && !ml.no_alloc && ggml_backend_buffer_is_host(buf)) {
                std::vector<ggml_backend_buffer_t> lock_bufs;
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    if (t->buffer != nullptr && std::find(lock_bufs.begin(), lock_bufs.end(), t->buffer) == lock_bufs.end()) {
                        lock_bufs.push_back(t->buffer);
                    }
                }
                for (ggml_backend_buffer_t lock_buf : lock_bufs) {
                    pimpl->mlock_bufs.emplace_back(new llama_mlock);
                    auto & mlock_buf = pimpl->mlock_bufs.back();
                    mlock_buf->init   (ggml_backend_buffer_get_base(lock_buf));
                    mlock_buf->grow_to(ggml_backend_buffer_get_size(lock_buf));
                }
            }
            bufs.emplace_back(buf);
        }

        std::vector<ggml_backend_buffer_t> buf_ptrs;
        buf_ptrs.reserve(bufs.size());

        for (auto & buf : bufs) {
            // indicate that this buffer contains weights
            // this is used by ggml_backend_sched to improve op scheduling: ops that use a weight are preferably scheduled to the backend that contains the weight
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            buf_ptrs.emplace_back(buf.get());
        }

        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));

        ctx_bufs.emplace_back(ctx, std::move(buf_ptrs));
    }

    if (llama_supports_gpu_offload()) {
        // the report counts placement units, so a 24-block model that repeats 12 of them reads 25/25 rather
        // than 49/49 over cache slots that carry no weights of their own (issue #420)
        const int n_gpu = std::min(n_gpu_layers, n_layer_place);

        int n_repeating = n_gpu;
        if (n_repeating > 0) {
            LLAMA_LOG_INFO("%s: offloading output layer to GPU\n", __func__);
            n_repeating--;
        }
        LLAMA_LOG_INFO("%s: offloading %d repeating layers to GPU\n", __func__, n_repeating);

        const int max_backend_supported_layers = n_layer_place + 1;
        const int max_offloadable_layers       = n_layer_place + 1;

        LLAMA_LOG_INFO("%s: offloaded %d/%d layers to GPU\n", __func__, std::min(n_gpu_layers, max_offloadable_layers), max_backend_supported_layers);
    }

    // print memory requirements per buffer type
    for (auto & [_, bufs] : pimpl->ctxs_bufs) {
        for (auto & buf: bufs) {
            LLAMA_LOG_INFO("%s: %12s model buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0);
        }
    }

    if (ml.no_alloc) {
        return true;
    }

    // without mmap, load non-host buffers first: their tensors go through a staging buffer, which is cheapest while the fewest weights are resident
    if (!ml.use_mmap) {
        std::stable_partition(ctx_bufs.begin(), ctx_bufs.end(), [](const auto & x) {
            const auto & bufs = x.second;
            return !bufs.empty() && !ggml_backend_buffer_is_host(bufs[0]);
        });
    }

    // load tensor data
    for (auto & [ctx, bufs] : ctx_bufs) {
        if (!ml.load_all_data(ctx, bufs, use_mlock ? &pimpl->mlock_mmaps : NULL, params.progress_callback, params.progress_callback_user_data)) {
            return false;
        }
    }

    // TODO #333: what the load mode's pin actually bought, once, so an operator can compare it with the tier's
    // budget.  `-lme`'s holes are NOT in this number: they stay pageable on purpose (their device reads come
    // from the pinned host pool), so a `-lme N --load-mode mmap+mlock` run must read ~N less pinned host-expert
    // bytes than the same run without the exemption, not the whole expert set.
    if (use_mlock && !ml.no_alloc && !pimpl->mlock_mmaps.empty()) {
        size_t pinned = 0;
        for (const auto & l : pimpl->mlock_mmaps) {
            pinned += l->size();
        }
        if (pinned > 0) {
            const size_t hole_bytes = ml.host_expert_mlock_skipped_bytes();
            LLAMA_LOG_INFO("%s: mlock: %zu MiB of the model mapping pinned (%s)%s\n", __func__,
                    pinned / 1024 / 1024,
                    hole_bytes > 0 ? format("the -lme host-expert holes, %zu MiB left pageable", hole_bytes / 1024 / 1024).c_str()
                                   : "no -lme holes",
                    hole_bytes > 0 ? ": their device reads are served from the pinned host pool" : "");
        }
    }

    if (use_mmap_buffer) {
        for (size_t idx = 0; idx < ml.mappings.size(); idx++) {
#if defined(_WIN32)
            // On Windows, retaining an unused file mapping keeps the file's DataSectionObject
            // alive and causes NTFS to serialize concurrent FILE_FLAG_NO_BUFFERING reads to
            // QD=1.  Release mappings that have no live host-backed tensor ranges (e.g. a
            // standalone PLE shard served by the unified manager).  (PR #572, @zhq445078388)
            if (!use_mlock && idx < ml.mmaps_used.size() && ml.mmaps_used[idx].empty()) {
                continue;
            }
#endif
            pimpl->mapping_paths.emplace_back(ml.files.at(idx)->path());
            pimpl->mappings.emplace_back(std::move(ml.mappings[idx]));
        }
    }

    if (per_layer_tok_embd_s) {
        ggml_backend_tensor_get(per_layer_tok_embd_s, &per_layer_tok_embd_scale, 0, sizeof(per_layer_tok_embd_scale));
    }

    load_tensors_hadamard();

    // wip/host-expert-tier: the tier census, once, after the placement is final.
    ml.report_host_expert_placement();

    // TODO #135: refuse a degenerate `-sm tensor` spread of the host-resident expert tables (a silent ~5x
    // decode cliff).  It goes here, not earlier: a host-expert tensor does not have its host buffer until
    // the loader places the tier DURING the data load (measured: 0 of 733 tensors has a host buffer before
    // `load_all_data`), so the placement is only readable afterwards -- the same point the tier census uses.
    check_host_expert_split_shares();

    llama_model_hint_bf16_dense(pimpl->ctxs_bufs);
    llama_model_q4k_strips(pimpl->ctxs_bufs);

    return true;
}

// read and check the prism.hadamard metadata, and record the folded weights (load_tensors_hadamard makes the tensors)
void llama_model_base::load_hparams_hadamard(llama_model_loader & ml) {
    uint32_t hadamard_version = 0;
    ml.get_key(LLM_KV_PRISM_HADAMARD_TIED_OUTPUT, hdmd.tied_output, false);
    if (ml.get_key(LLM_KV_PRISM_HADAMARD_VERSION, hadamard_version, false)) {
        if (hadamard_version != 1 && hadamard_version != 2) {
            throw std::runtime_error(format("unsupported prism.hadamard.version: %u", hadamard_version));
        }

        // the rotation blocks of the inputs of ffn_down, attn_output and ssm_out would straddle the device slices,
        // and the sign vectors and the grouped GDN head order of ssm_out have no tensor split state.
        // DELIVERY: the predicate is llm_split_mode_is_tensor_like(), not `== LLAMA_SPLIT_MODE_TENSOR` (upstream
        // #33080): `-sm relaxed-tensor` (block 0300) places the weights exactly as `-sm tensor` does, so a strict
        // equality would let the relaxed mode through to the meta backend's
        // GGML_ASSERT(split_state.ne[j] % div == 0) -- the abort this gate exists to prevent.  See
        // src/llama-impl.h, and DECISIONS.md D108 for the block decision the mode itself is still waiting on.
        if (llm_split_mode_is_tensor_like(split_mode())) {
            throw std::runtime_error("tensor parallel split modes are not supported for models with Hadamard-folded weights (prism.hadamard), use -sm layer");
        }

        if ((hadamard_version == 2) != hdmd.tied_output) {
            throw std::runtime_error("prism.hadamard version 2 requires tied_output=true; version 1 forbids it");
        }
        if (hdmd.tied_output && ml.get_weight("output.weight")) {
            throw std::runtime_error("prism.hadamard.tied_output requires output.weight to be absent");
        }

        uint32_t block_size = 0;
        std::string transform;
        std::string axis;
        std::string sign_mode;
        std::vector<std::string> weight_names;

        ml.get_key(LLM_KV_PRISM_HADAMARD_BLOCK_SIZE, block_size);
        ml.get_key(LLM_KV_PRISM_HADAMARD_TRANSFORM, transform);
        ml.get_key(LLM_KV_PRISM_HADAMARD_AXIS, axis);
        ml.get_key(LLM_KV_PRISM_HADAMARD_SIGN_MODE, sign_mode);
        ml.get_arr(LLM_KV_PRISM_HADAMARD_WEIGHT_NAMES, weight_names);

        if (block_size == 0 || (block_size & (block_size - 1)) != 0) {
            throw std::runtime_error(format("invalid prism.hadamard.block_size: %u", block_size));
        }
        if (transform != "normalized-sylvester-walsh-hadamard") {
            throw std::runtime_error(format("unsupported prism.hadamard.transform: %s", transform.c_str()));
        }
        if (axis != "input-last-dimension") {
            throw std::runtime_error(format("unsupported prism.hadamard.axis: %s", axis.c_str()));
        }
        if (sign_mode != "identity" && sign_mode != "explicit") {
            throw std::runtime_error(format("unsupported prism.hadamard.sign_mode: %s", sign_mode.c_str()));
        }
        if (weight_names.empty()) {
            throw std::runtime_error("prism.hadamard.weight_names is empty");
        }

        if (sign_mode == "explicit") {
            std::vector<int32_t> sign_widths;
            std::vector<int32_t> sign_values;
            ml.get_arr(LLM_KV_PRISM_HADAMARD_SIGN_WIDTHS, sign_widths);
            ml.get_arr(LLM_KV_PRISM_HADAMARD_SIGN_VALUES, sign_values);
            // explicit mode with no widths gives an empty sign table, which acts as identity and changes the model
            if (sign_widths.empty()) {
                throw std::runtime_error("prism.hadamard.sign_mode is explicit but sign_widths is empty");
            }
            size_t off = 0;
            for (const int32_t width : sign_widths) {
                if (width <= 0 || (uint32_t) width % block_size != 0 || off + width > sign_values.size()) {
                    throw std::runtime_error(format("invalid prism.hadamard sign width: %d", width));
                }
                if (hdmd.sign_data.count(width)) {
                    throw std::runtime_error(format("duplicate prism.hadamard sign width: %d", width));
                }
                auto & vec = hdmd.sign_data[width];
                vec.assign(sign_values.begin() + off, sign_values.begin() + off + width);
                for (const int32_t v : vec) {
                    if (v != 1 && v != -1) {
                        throw std::runtime_error("prism.hadamard sign values must be +/-1");
                    }
                }
                off += width;
            }
            if (off != sign_values.size()) {
                throw std::runtime_error("prism.hadamard.sign_values length mismatch");
            }
        }

        ml.get_key(LLM_KV_PRISM_HADAMARD_GDN_V_GROUPED, hdmd.gdn_v_grouped, false);

        // only build_lora_mm/build_lora_mm_id apply the transform: refuse archs and tensor kinds that can skip them
        switch (arch) {
            case LLM_ARCH_LFM3:
            case LLM_ARCH_LLAMA:
            case LLM_ARCH_QWEN3:
            case LLM_ARCH_QWEN3MOE:
            case LLM_ARCH_QWEN35:
            case LLM_ARCH_QWEN35MOE:
            case LLM_ARCH_QWEN3NEXT:
            case LLM_ARCH_QWEN4EXP:
                break;
            default:
                throw std::runtime_error(format(
                    "prism.hadamard: arch '%s' is not verified to apply the activation transform to all folded weights",
                    llm_arch_name(arch)));
        }

        // a folded weight W_f = W*D*H is the weight W with the +1/-1 signs D and the normalized block Hadamard H folded in
        // H*H = I and D*D = I, so W*x = W_f*(H*(D*x)): the graph applies D, then H, to the matmul input
        const auto is_foldable_weight = [](const std::string & name) {
            static const char * kinds[] = {
                "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_qkv_gate", "attn_output",
                "ffn_gate", "ffn_up", "ffn_down",
                "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps",
                "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
                "ssm_out",
                "shortconv.in_proj", "shortconv.out_proj",
            };
            if (name == "output.weight") {
                return true; // the output head is built through build_lora_mm in every arch
            }
            if (name.compare(0, 4, "blk.") != 0) {
                return false;
            }
            size_t pos = 4;
            while (pos < name.size() && isdigit((unsigned char) name[pos])) {
                pos++;
            }
            if (pos == 4 || pos >= name.size() || name[pos] != '.') {
                return false;
            }
            pos++;
            for (const char * kind : kinds) {
                const std::string suffix = std::string(kind) + ".weight";
                if (name.compare(pos, std::string::npos, suffix) == 0) {
                    return true;
                }
            }
            return false;
        };

        for (const auto & weight_name : weight_names) {
            if (!is_foldable_weight(weight_name)) {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not on a verified Hadamard-aware matmul path", weight_name.c_str()));
            }
            if (!hdmd.weight_blocks.emplace(weight_name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard weight: %s", weight_name.c_str()));
            }
        }

        // tables read by row lookup store latent rows: the inverse transform goes on the lookup result
        std::vector<std::string> inverse_names;
        ml.get_arr(LLM_KV_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES, inverse_names, false);
        for (const auto & name : inverse_names) {
            // the graph applies the inverse only after the token-embedding lookup, other latent tables stay rotated
            if (name != "token_embd.weight") {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not a verified inverse-after-lookup table", name.c_str()));
            }
            if (hdmd.weight_blocks.count(name) || !hdmd.inverse_blocks.emplace(name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard inverse weight: %s", name.c_str()));
            }
        }
    }

    if (hdmd.tied_output) {
        if (hadamard_version != 2) {
            throw std::runtime_error("prism.hadamard.tied_output requires version 2");
        }
        const auto it = hdmd.inverse_blocks.find("token_embd.weight");
        if (it == hdmd.inverse_blocks.end()) {
            throw std::runtime_error("prism.hadamard.tied_output requires a latent token embedding");
        }
        hdmd.weight_blocks.emplace("token_embd.weight", it->second);
    } else if (hdmd.inverse_blocks.count("token_embd.weight") && !ml.get_weight("output.weight")) {
        throw std::runtime_error("a tied Hadamard output requires version 2 and tied_output=true");
    }
}

// make one Hadamard matrix per block size and one sign vector per width (the GGUF does not contain them)
// each tensor goes on the buffer type of its weights (never a CPU extra type), and each transform goes in hdmd.rot or hdmd.inv
void llama_model_base::load_tensors_hadamard() {
    if (hdmd.weight_blocks.empty() && hdmd.inverse_blocks.empty()) {
        return;
    }

    struct hadamard_rotation {
        uint32_t block_size;
        ggml_backend_buffer_type_t buft;
        ggml_tensor * tensor;
    };

    std::vector<hadamard_rotation> rotations;
    std::map<std::pair<uint32_t, ggml_backend_buffer_type_t>, ggml_tensor *> sign_tensors;

    const std::pair<const std::unordered_map<std::string, uint32_t> *, llama_hadamard_rotations *> groups[] = {
        { &hdmd.weight_blocks,  &hdmd.rot },
        { &hdmd.inverse_blocks, &hdmd.inv  },
    };
    // inverse transforms use the buffer type of the forward rotations, not the host type of a CPU-mapped table (no PCIe round trip per token)
    ggml_backend_buffer_type_t preferred_buft = nullptr;

    for (const auto & [blocks, target] : groups) {
        for (const auto & entry : *blocks) {
            const std::string & weight_name = entry.first;
            const uint32_t block_size = entry.second;
            const ggml_tensor * weight = get_tensor(weight_name.c_str());
            if (hdmd.tied_output && weight_name == "token_embd.weight") {
                weight = target == &hdmd.rot ? output : tok_embd;
                if (!weight || strcmp(weight->name, "token_embd.weight") != 0) {
                    throw std::runtime_error("prism.hadamard.tied_output is not bound to the token embedding");
                }
            }
            if (weight == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight not found: %s", weight_name.c_str()));
            }
            if (weight->ne[0] % block_size != 0) {
                throw std::runtime_error(format(
                    "prism.hadamard block size %u does not divide input dimension %lld for %s",
                    block_size, (long long) weight->ne[0], weight_name.c_str()));
            }
            if (weight->buffer == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight has no buffer: %s", weight_name.c_str()));
            }

            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(weight->buffer);
            // CPU extra buffer types (e.g. CPU_REPACK) only accept tensors they can repack
            if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft)) {
                if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    buft = ggml_backend_dev_buffer_type(dev);
                }
            }
            if (target == &hdmd.rot) {
                preferred_buft = buft;
            } else if (preferred_buft) {
                buft = preferred_buft;
            }
            auto it = std::find_if(rotations.begin(), rotations.end(),
                    [block_size, buft](const hadamard_rotation & rotation) {
                        return rotation.block_size == block_size && rotation.buft == buft;
                    });

            if (it == rotations.end()) {
                ggml_init_params params = {
                    /*.mem_size   =*/ ggml_tensor_overhead(),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ggml_context_ptr ctx { ggml_init(params) };
                if (!ctx) {
                    throw std::runtime_error("failed to create Hadamard rotation context");
                }

                ggml_tensor * rotation = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, block_size, block_size);
                char rotation_name[GGML_MAX_NAME];
                snprintf(rotation_name, sizeof(rotation_name), "prism.hadamard.%u", block_size);
                ggml_set_name(rotation, rotation_name);

                ggml_backend_buffer_ptr buffer { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
                if (!buffer) {
                    throw std::runtime_error(format("unable to allocate %s Hadamard rotation buffer", ggml_backend_buft_name(buft)));
                }
                ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                std::vector<float> data((size_t) block_size * block_size);
                const float scale = 1.0f / sqrtf((float) block_size);
                for (uint32_t row = 0; row < block_size; ++row) {
                    for (uint32_t col = 0; col < block_size; ++col) {
                        uint32_t parity = row & col;
                        parity ^= parity >> 16;
                        parity ^= parity >> 8;
                        parity ^= parity >> 4;
                        parity ^= parity >> 2;
                        parity ^= parity >> 1;
                        data[(size_t) row * block_size + col] = (parity & 1) ? -scale : scale;
                    }
                }
                ggml_backend_tensor_set(rotation, data.data(), 0, data.size() * sizeof(float));

                std::vector<ggml_backend_buffer_ptr> buffers;
                buffers.emplace_back(std::move(buffer));
                pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(buffers));
                rotations.push_back({ block_size, buft, rotation });
                it = std::prev(rotations.end());
            }

            ggml_tensor * sign_tensor = nullptr;
            if (!hdmd.sign_data.empty()) {
                const uint32_t width = (uint32_t) weight->ne[0];
                const auto sd = hdmd.sign_data.find(width);
                if (sd == hdmd.sign_data.end()) {
                    throw std::runtime_error(format(
                        "prism.hadamard has no sign vector for width %u (%s)", width, weight_name.c_str()));
                }
                const auto key = std::make_pair(width, buft);
                auto st = sign_tensors.find(key);
                if (st == sign_tensors.end()) {
                    ggml_init_params params = {
                        /*.mem_size   =*/ ggml_tensor_overhead(),
                        /*.mem_buffer =*/ NULL,
                        /*.no_alloc   =*/ true,
                    };
                    ggml_context_ptr ctx { ggml_init(params) };
                    if (!ctx) {
                        throw std::runtime_error("failed to create Hadamard sign context");
                    }

                    ggml_tensor * signs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
                    char sign_name[GGML_MAX_NAME];
                    snprintf(sign_name, sizeof(sign_name), "prism.hadamard.signs.%u", width);
                    ggml_set_name(signs, sign_name);

                    ggml_backend_buffer_ptr buffer { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
                    if (!buffer) {
                        throw std::runtime_error(format("unable to allocate %s Hadamard sign buffer", ggml_backend_buft_name(buft)));
                    }
                    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                    std::vector<float> data(width);
                    for (uint32_t i = 0; i < width; ++i) {
                        data[i] = (float) sd->second[i];
                    }
                    ggml_backend_tensor_set(signs, data.data(), 0, data.size() * sizeof(float));

                    std::vector<ggml_backend_buffer_ptr> buffers;
                    buffers.emplace_back(std::move(buffer));
                    pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(buffers));
                    st = sign_tensors.emplace(key, signs).first;
                }
                sign_tensor = st->second;
            }

            llama_hadamard_transform transform { it->tensor, sign_tensor };
            // the GDN output projection reads its value heads in tiled order, see set_gdn_v_perm
            if (hdmd.gdn_v_grouped && weight_name.find(".ssm_out.") != std::string::npos &&
                !transform.set_gdn_v_perm(weight->ne[0], hparams.ssm_dt_rank, hparams.ssm_n_group)) {
                throw std::runtime_error(format("prism.hadamard: bad GDN head geometry for %s", weight_name.c_str()));
            }
            target->emplace(weight, transform);
        }
    }

    LLAMA_LOG_INFO("%s: loaded %zu Hadamard-folded weight(s) (%zu inverse-lookup) using %zu rotation(s) and %zu sign vector(s)\n",
            __func__, hdmd.rot.size() + hdmd.inv.size(), hdmd.inv.size(), rotations.size(), sign_tensors.size());
}

ggml_tensor * llama_model_base::create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    const buft_list_t * buft_list_layer = nullptr;
    if (tn.bid != -1) {
        // blocks that are not model layers (e.g. the blocks of a head) go with the output
        buft_list_layer = (size_t) tn.bid < pimpl->dev_layer.size() ? pimpl->dev_layer.at(tn.bid).buft_list : pimpl->dev_output.buft_list;
    }
    ggml_tensor * t = ml.create_tensor(
        hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
        tn, ne, flags);

    if (tn.suffix == nullptr || strcmp(tn.suffix, "weight") != 0 || (flags & llama_model_loader::TENSOR_NO_SCALE)) {
        return t;
    }
    const ggml_op op = llm_tensor_info_for(tn.tensor).op;
    if (op != GGML_OP_MUL_MAT && op != GGML_OP_MUL_MAT_ID) {
        return t;
    }
    if (t == nullptr && !(flags & llama_model_loader::TENSOR_SKIP)) {
        return t;
    }

    const int scale_flags = TENSOR_NOT_REQUIRED | (flags & (TENSOR_SKIP | TENSOR_DUPLICATED));
    const std::pair<const char *, std::unordered_map<const ggml_tensor *, ggml_tensor *> *> scale_suffixes[] = {
        { "scale",       &w_scales.scale       },
        { "input_scale", &w_scales.input_scale },
    };
    for (const auto & [suffix, map] : scale_suffixes) {
        const LLM_TN_IMPL tn_s(tn.arch, tn.tensor, suffix, tn.bid, tn.xid);
        const std::string name = tn_s.str();
        const ggml_tensor * meta = ml.get_tensor_meta(name.c_str());
        const int64_t * ne = nullptr;
        if (meta != nullptr) {
            ne = meta->ne;
        } else {
            const int64_t tid = gguf_find_tensor(ml.metadata, name.c_str());
            if (tid == -1) {
                continue;
            }
            ne = gguf_get_tensor_ne(ml.metadata, tid);
        }
        ggml_tensor * s = ml.create_tensor(
            hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
            tn_s, {ne[0], ne[1], ne[2], ne[3]}, scale_flags);
        if (t != nullptr && s != nullptr) {
            if (s->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("scale tensor %s must be F32", s->name));
            }
            if (strcmp(suffix, "input_scale") == 0 && !ggml_is_scalar(s) &&
                    !(op == GGML_OP_MUL_MAT_ID && ggml_is_vector(s) && s->ne[0] == t->ne[2])) {
                throw std::runtime_error(format("input scale tensor %s must be scalar or have one value per expert", s->name));
            }
            (*map)[t] = s;
        }
    }

    return t;
}

std::string llama_model::arch_name() const {
    return llm_arch_name(arch);
}

std::string llama_model::type_name() const {
    return llm_type_name(type);
}

std::string llama_model::desc() const {
    return pimpl->desc_str;
}

llama_ftype llama_model::ftype() const {
    return pimpl->ftype;
}

size_t llama_model::size() const {
    return pimpl->n_bytes;
}

size_t llama_model::n_tensors() const {
    return tensors_by_name.size();
}

size_t llama_model::n_devices() const {
    return devices.size();
}

size_t llama_model::n_devices_split() const {
    if (devices.size() == 1 && devices[0].is_meta) {
        const size_t n = ggml_backend_meta_dev_n_devs(devices[0].dev);
        return n > 0 ? n : 1;
    }
    return devices.empty() ? 1 : devices.size();
}

const float * llama_model::tensor_split() const {
    return params.tensor_split;
}

uint32_t llama_model::n_gpu_layers() const {
    // note: plus 1 for the "output" layer
    return params.n_gpu_layers >= 0 ? params.n_gpu_layers : llama_model_n_layer_offload(this) + 1;
}

llama_split_mode llama_model::split_mode() const {
    return params.split_mode;
}

llama_load_mode llama_model::load_mode() const {
    return params.load_mode;
}

std::vector<llama_model::mapping> llama_model::get_mappings() const {
    std::vector<mapping> res;
    for (size_t i = 0; i < pimpl->mappings.size(); i++) {
        res.push_back({ pimpl->mapping_paths[i], pimpl->mappings[i]->addr(), pimpl->mappings[i]->size() });
    }
    return res;
}

bool llama_model::no_alloc() const {
    return params.no_alloc;
}

bool llama_model::no_host() const {
    return params.no_host;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_model::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        if (no_alloc()) {
            GGML_ASSERT(bufs.size() == 1);
            ggml_backend_buffer_t buf = bufs[0].get();
            GGML_ASSERT(ggml_backend_buffer_get_base(buf) == nullptr);
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            for (const auto & buf : bufs) {
                // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
                ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
            }
        }
    }
    if (pimpl->lazy_pool_size > 0) {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_buffer_type_t cpu_buft = cpu_dev != nullptr ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
        if (cpu_buft != nullptr) {
            ret[cpu_buft] += pimpl->lazy_pool_size;
        }
    }
    return ret;
}

size_t llama_model::max_host_weight_tensor_bytes() const {
    size_t max_bytes = 0;
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        ggml_context * c = ctx.get();
        for (ggml_tensor * t = ggml_get_first_tensor(c); t != nullptr; t = ggml_get_next_tensor(c, t)) {
            if (t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
                continue;
            }
            if (ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                continue;
            }
            const size_t bytes = ggml_nbytes(t);
            if (bytes > max_bytes) {
                max_bytes = bytes;
            }
        }
    }
    return max_bytes;
}

size_t llama_model::max_host_expert_slice_bytes() const {
    // issue #164: the per-device slice of a host expert table is not the table divided by the device count
    // -- the meta split is granularity-rounded and came out 180 MiB / 270 MiB on a 450 MiB table with two
    // devices.  Ask the split-state callback (the same one the meta backend uses for the staging copies)
    // and the shared size rule, so this and the staging always agree.
    const size_t n_devs = get_split_state_ud.n_devices;
    const bool   split  = n_devs > 1 && n_devs <= GGML_BACKEND_META_MAX_DEVICES && get_split_state_ud.model != nullptr;
    size_t max_slice = 0;
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        ggml_context * c = ctx.get();
        for (ggml_tensor * t = ggml_get_first_tensor(c); t != nullptr; t = ggml_get_next_tensor(c, t)) {
            if (t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
                continue;
            }
            if (ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                continue;
            }
            if (std::string(t->name).find("exps") == std::string::npos) {
                continue;
            }
            if (split) {
                const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(t, const_cast<void *>(static_cast<const void *>(&get_split_state_ud)));
                for (size_t d = 0; d < n_devs; d++) {
                    const size_t b = ggml_backend_meta_split_dev_bytes(t, &ss, n_devs, d);
                    if (b > max_slice) {
                        max_slice = b;
                    }
                }
            } else if (ggml_nbytes(t) > max_slice) {
                max_slice = ggml_nbytes(t);
            }
        }
    }
    return max_slice;
}

size_t llama_model::max_host_expert_split_bytes(bool merge_up_gate) const {
    // issue #641: at prefill width the scheduler merges a same-layer routed up+gate pair into one split so the
    // backend's pair fusion can fire (`GGML_SCHED_PREFILL_MOE_MERGE`).  That split stages BOTH tables into one
    // pipeline buffer, so the transport unit must cover their per-device slice sum as well as the largest single
    // table.  A model that already fuses gate+up into `ffn_gate_up_exps` has one table and needs no pair sum.
    size_t max_bytes = max_host_expert_slice_bytes();
    if (!merge_up_gate) {
        return max_bytes;
    }
    const size_t n_devs = get_split_state_ud.n_devices;
    const bool   split  = n_devs > 1 && n_devs <= GGML_BACKEND_META_MAX_DEVICES && get_split_state_ud.model != nullptr;
    const auto host_expert_weight = [](const ggml_tensor * t) {
        if (t == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
            return false;
        }
        if (ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
        return std::string(t->name).find("exps") != std::string::npos;
    };
    for (const auto & layer : layers) {
        const ggml_tensor * gate = layer.ffn_gate_exps;
        const ggml_tensor * up   = layer.ffn_up_exps;
        if (!host_expert_weight(gate) || !host_expert_weight(up)) {
            continue;
        }
        if (split) {
            const ggml_backend_meta_split_state ss_gate = llama_meta_device_get_split_state(gate, const_cast<void *>(static_cast<const void *>(&get_split_state_ud)));
            const ggml_backend_meta_split_state ss_up   = llama_meta_device_get_split_state(up,   const_cast<void *>(static_cast<const void *>(&get_split_state_ud)));
            for (size_t d = 0; d < n_devs; d++) {
                const size_t b = ggml_backend_meta_split_dev_bytes(gate, &ss_gate, n_devs, d) +
                                 ggml_backend_meta_split_dev_bytes(up,   &ss_up,   n_devs, d);
                if (b > max_bytes) {
                    max_bytes = b;
                }
            }
        } else {
            const size_t b = ggml_nbytes(gate) + ggml_nbytes(up);
            if (b > max_bytes) {
                max_bytes = b;
            }
        }
    }
    return max_bytes;
}

size_t llama_model::max_host_expert_layer_bytes() const {
    const size_t n_devs = get_split_state_ud.n_devices;
    const bool   split  = n_devs > 1 && n_devs <= GGML_BACKEND_META_MAX_DEVICES && get_split_state_ud.model != nullptr;
    const auto host_expert_weight = [](const ggml_tensor * t) {
        if (t == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
            return false;
        }
        if (ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
        return std::string(t->name).find("exps") != std::string::npos;
    };
    size_t max_bytes = 0;
    for (const auto & layer : layers) {
        const ggml_tensor * exps[4] = {
            layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps,
        };
        if (split) {
            std::vector<size_t> dev_bytes((size_t) n_devs, 0);
            for (const ggml_tensor * t : exps) {
                if (!host_expert_weight(t)) {
                    continue;
                }
                const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(
                        t, const_cast<void *>(static_cast<const void *>(&get_split_state_ud)));
                for (size_t d = 0; d < n_devs; d++) {
                    dev_bytes[d] += ggml_backend_meta_split_dev_bytes(t, &ss, n_devs, d);
                }
            }
            for (size_t d = 0; d < n_devs; d++) {
                if (dev_bytes[d] > max_bytes) {
                    max_bytes = dev_bytes[d];
                }
            }
        } else {
            size_t b = 0;
            for (const ggml_tensor * t : exps) {
                if (host_expert_weight(t)) {
                    b += ggml_nbytes(t);
                }
            }
            if (b > max_bytes) {
                max_bytes = b;
            }
        }
    }
    return max_bytes;
}

// TODO #124: keep this in step with the split-state callback's own MIRRORED rule for `cache_k_*`/`cache_v_*`
// (`llama_meta_device_get_split_state`, above): HRM_TEXT replicates every cache tensor, and dsv4
// (DEEPSEEK4/41, or DFLASH with the hyper-connection state) mirrors the KV cache and its state tensors.
bool llama_model::kv_cache_split_mirrored() const {
    if (arch == LLM_ARCH_HRM_TEXT) {
        return true;
    }
    return arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 ||
        (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0) || llama_nc_attn_split(arch, hparams);
}

size_t llama_model::lazy_size() const {
    return pimpl->lazy_size;
}

uint64_t llama_model::n_elements() const {
    return pimpl->n_elements;
}

void llama_model::print_info() const {
    const std::string rope_scaling_type = llama_rope_scaling_type_name(hparams.rope_scaling_type_train);

    auto print_f = [](const std::function<int32_t(uint32_t)> & f, uint32_t n) {
        bool is_var = false;

        std::vector<int32_t> v;
        for (uint32_t i = 0; i < n; ++i) {
            v.push_back(f(i));
            if (v[i] != v[0]) {
                is_var = true;
            }
        }

        std::stringstream ss;

        if (is_var) {
            ss << "[";
            for (uint32_t i = 0; i < n; ++i) {
                ss << v[i];
                if (i < n - 1) {
                    ss << ", ";
                }
            }
            ss << "]";
        } else {
            ss << v[0];
        }

        return ss.str();
    };

    // hparams
    LLAMA_LOG_INFO("%s: arch                  = %s\n",     __func__, arch_name().c_str());
    LLAMA_LOG_INFO("%s: vocab_only            = %d\n",     __func__, hparams.vocab_only);
    LLAMA_LOG_INFO("%s: no_alloc              = %d\n",     __func__, no_alloc());

    if (!hparams.vocab_only) {
        LLAMA_LOG_INFO("%s: n_ctx_train           = %u\n",     __func__, hparams.n_ctx_train);
        LLAMA_LOG_INFO("%s: n_embd_inp            = %u\n",     __func__, hparams.n_embd_inp());
        LLAMA_LOG_INFO("%s: n_embd                = %u\n",     __func__, hparams.n_embd);
        LLAMA_LOG_INFO("%s: n_embd_out            = %u\n",     __func__, hparams.n_embd_out());
        LLAMA_LOG_INFO("%s: n_layer               = %u\n",     __func__, hparams.n_layer());
        LLAMA_LOG_INFO("%s: n_layer_all           = %u\n",     __func__, hparams.n_layer_all);
        LLAMA_LOG_INFO("%s: n_head                = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head(il);    }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_head_kv             = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head_kv(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_rot                 = %u\n",     __func__, hparams.n_rot_full);
        LLAMA_LOG_INFO("%s: n_swa                 = %u\n",     __func__, hparams.n_swa);
        LLAMA_LOG_INFO("%s: is_swa_any            = %u\n",     __func__, hparams.is_swa_any());
        LLAMA_LOG_INFO("%s: non_causal_type       = %d\n",     __func__, hparams.non_causal_type);
        LLAMA_LOG_INFO("%s: n_embd_head_k         = %u\n",     __func__, hparams.n_embd_head_k_full);
        LLAMA_LOG_INFO("%s: n_embd_head_v         = %u\n",     __func__, hparams.n_embd_head_v_full);
        LLAMA_LOG_INFO("%s: n_gqa                 = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_gqa(il);        }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_k_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_k_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_v_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_v_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: f_norm_eps            = %.1e\n",   __func__, hparams.f_norm_eps);
        LLAMA_LOG_INFO("%s: f_norm_rms_eps        = %.1e\n",   __func__, hparams.f_norm_rms_eps);
        LLAMA_LOG_INFO("%s: f_clamp_kqv           = %.1e\n",   __func__, hparams.f_clamp_kqv);
        LLAMA_LOG_INFO("%s: f_max_alibi_bias      = %.1e\n",   __func__, hparams.f_max_alibi_bias);
        LLAMA_LOG_INFO("%s: f_logit_scale         = %.1e\n",   __func__, hparams.f_logit_scale);
        LLAMA_LOG_INFO("%s: f_attn_scale          = %.1e\n",   __func__, hparams.f_attention_scale);
        LLAMA_LOG_INFO("%s: f_attn_value_scale    = %.4f\n",   __func__, hparams.f_attn_value_scale);
        LLAMA_LOG_INFO("%s: n_ff                  = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_expert              = %u\n",     __func__, hparams.n_expert);
        LLAMA_LOG_INFO("%s: n_expert_used         = %u\n",     __func__, hparams.n_expert_used());
        LLAMA_LOG_INFO("%s: n_expert_groups       = %d\n",     __func__, hparams.n_expert_groups);
        LLAMA_LOG_INFO("%s: n_group_used          = %d\n",     __func__, hparams.n_group_used);
        LLAMA_LOG_INFO("%s: causal attn           = %d\n",     __func__, hparams.causal_attn);
        LLAMA_LOG_INFO("%s: pooling type          = %d\n",     __func__, hparams.pooling_type);
        LLAMA_LOG_INFO("%s: rope type             = %d\n",     __func__, hparams.rope_type);
        LLAMA_LOG_INFO("%s: rope scaling          = %s\n",     __func__, rope_scaling_type.c_str());
        LLAMA_LOG_INFO("%s: freq_base_train       = %.1f\n",   __func__, hparams.rope_freq_base_train);
        LLAMA_LOG_INFO("%s: freq_scale_train      = %g\n",     __func__, hparams.rope_freq_scale_train);
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            LLAMA_LOG_INFO("%s: freq_base_swa         = %.1f\n",   __func__, hparams.rope_freq_base_train_swa);
            LLAMA_LOG_INFO("%s: freq_scale_swa        = %g\n",     __func__, hparams.rope_freq_scale_train_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_k_swa     = %u\n",     __func__, hparams.n_embd_head_k_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_v_swa     = %u\n",     __func__, hparams.n_embd_head_v_swa);
            LLAMA_LOG_INFO("%s: n_rot_swa             = %u\n",     __func__, hparams.n_rot_swa);
        }
        LLAMA_LOG_INFO("%s: n_ctx_orig_yarn       = %u\n",     __func__, hparams.n_ctx_orig_yarn);
        LLAMA_LOG_INFO("%s: rope_yarn_log_mul     = %.4f\n",   __func__, hparams.rope_yarn_log_mul);
        LLAMA_LOG_INFO("%s: rope_finetuned        = %s\n",     __func__, hparams.rope_finetuned ? "yes" : "unknown");
        if (arch == LLM_ARCH_GRANITE &&
            std::any_of(hparams.deepstack_mapping_arr.begin(),
                        hparams.deepstack_mapping_arr.end(),
                        [](const auto & entry) { return entry >= 0; })) {
            LLAMA_LOG_INFO("%s: deepstack_mapping_arr = %s\n", __func__,
                           print_f([&](uint32_t il) { return hparams.deepstack_mapping_arr[il]; },
                           hparams.n_layer_all).c_str());
        }
        // MRoPE (Multi-axis Rotary Position Embedding) sections
        if (const auto & s = hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
            LLAMA_LOG_INFO("%s: mrope sections        = [%d, %d, %d, %d]\n", __func__, s[0], s[1], s[2], s[3]);
        }
        if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ) {
            LLAMA_LOG_INFO("%s: rope section order    = %s\n", __func__, llama_rope_section_order_name(hparams.rope_section_order).c_str());
        }
        if (!classifier_labels.empty()) {
            LLAMA_LOG_INFO("%s: n_cls_out             = %u\n", __func__, hparams.n_cls_out);

            size_t i = 0;
            for (const auto & label : classifier_labels) {
                LLAMA_LOG_INFO("%s: cls_label[%2zu]         = %s\n", __func__, i++, label.c_str());
            }
        }

        if (arch == LLM_ARCH_MAMBA ||
                arch == LLM_ARCH_MAMBA2 ||
                arch == LLM_ARCH_JAMBA ||
                arch == LLM_ARCH_FALCON_H1 ||
                arch == LLM_ARCH_PLAMO2 ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_QWEN3NEXT ||
                arch == LLM_ARCH_QWEN35 ||
                arch == LLM_ARCH_QWEN35MOE ||
                arch == LLM_ARCH_CLOVER_MOE ||
                arch == LLM_ARCH_ZONOS3 ||
                arch == LLM_ARCH_NEMOTRON_H ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: ssm_d_conv            = %u\n",     __func__, hparams.ssm_d_conv);
            LLAMA_LOG_INFO("%s: ssm_d_inner           = %u\n",     __func__, hparams.ssm_d_inner);
            LLAMA_LOG_INFO("%s: ssm_d_state           = %u\n",     __func__, hparams.ssm_d_state);
            LLAMA_LOG_INFO("%s: ssm_dt_rank           = %u\n",     __func__, hparams.ssm_dt_rank);
            LLAMA_LOG_INFO("%s: ssm_n_group           = %u\n",     __func__, hparams.ssm_n_group);
            LLAMA_LOG_INFO("%s: ssm_dt_b_c_rms        = %d\n",     __func__, hparams.ssm_dt_b_c_rms);
        }

        LLAMA_LOG_INFO("%s: model type            = %s\n",     __func__, type_name().c_str());
        if (pimpl->n_elements >= 1e12) {
            LLAMA_LOG_INFO("%s: model params          = %.2f T\n", __func__, pimpl->n_elements*1e-12);
        } else if (pimpl->n_elements >= 1e9) {
            LLAMA_LOG_INFO("%s: model params          = %.2f B\n", __func__, pimpl->n_elements*1e-9);
        } else if (pimpl->n_elements >= 1e6) {
            LLAMA_LOG_INFO("%s: model params          = %.2f M\n", __func__, pimpl->n_elements*1e-6);
        } else {
            LLAMA_LOG_INFO("%s: model params          = %.2f K\n", __func__, pimpl->n_elements*1e-3);
        }

        // general kv
        LLAMA_LOG_INFO("%s: general.name          = %s\n",    __func__, name.c_str());

        if (arch == LLM_ARCH_DEEPSEEK) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
        }

        if (arch == LLM_ARCH_DEEPSEEK2 || arch == LLM_ARCH_DEEPSEEK2OCR ||
                arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_GLM_LOOP ||
                arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_MISTRAL4 ||
                arch == LLM_ARCH_MISTRAL_LARGE4 || arch == LLM_ARCH_HY_V4 ||
                arch == LLM_ARCH_HY_V4_FLASH) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_lora_q              = %d\n",     __func__, hparams.n_lora_q);
            LLAMA_LOG_INFO("%s: n_lora_kv             = %d\n",     __func__, hparams.n_lora_kv);
            LLAMA_LOG_INFO("%s: n_embd_head_k_mla     = %d\n",     __func__, hparams.n_embd_head_k_mla());
            LLAMA_LOG_INFO("%s: n_embd_head_v_mla     = %d\n",     __func__, hparams.n_embd_head_v_mla());
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_QWEN2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_MELLUM ||
                arch == LLM_ARCH_COHERE2MOE ||
                arch == LLM_ARCH_QWEN3MOE ||
                arch == LLM_ARCH_OPENAI_MOE ||
                arch == LLM_ARCH_QWEN3VLMOE ||
                arch == LLM_ARCH_RND1) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
        }

        if (arch == LLM_ARCH_MINICPM ||
                arch == LLM_ARCH_GRANITE ||
                arch == LLM_ARCH_GRANITE_MOE ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_GRANITE_SWITCH ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: f_embedding_scale     = %f\n", __func__, hparams.f_embedding_scale);
            LLAMA_LOG_INFO("%s: f_residual_scale      = %f\n", __func__, hparams.f_residual_scale);
            LLAMA_LOG_INFO("%s: f_attention_scale     = %f\n", __func__, hparams.f_attention_scale);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n", __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_BAILINGMOE) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
        }

        if (arch == LLM_ARCH_BAILINGMOE2 || arch == LLM_ARCH_BAILINGMOE3) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
            LLAMA_LOG_INFO("%s: n_layer_nextn         = %d\n",     __func__, hparams.n_layer_nextn);
        }

        if (arch == LLM_ARCH_SMALLTHINKER || arch == LLM_ARCH_LFM2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_GROVEMOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_chexp            = %d\n",     __func__, hparams.n_ff_chexp);
            LLAMA_LOG_INFO("%s: n_group_experts       = %d\n",     __func__, hparams.n_group_experts);
            LLAMA_LOG_INFO("%s: expert_group_scale    = %.2f\n",   __func__, hparams.expert_group_scale);
        }
    }

    vocab.print_info();
}

int llama_model::n_layer_weights() const {
    if (!llama_layer_weights_placement()) {
        return hparams.n_layer_all;
    }

    // Trailing KV slots that reuse an original layer's weights (`layer_reuse`, e.g. GLM_LOOP) are
    // not placement units; count only the layers that carry their own weights.
    const uint32_t n_slots = hparams.n_layer_all - (uint32_t) layer_reuse.size();
    int n = 0;
    for (uint32_t il = 0; il < n_slots; ++il) {
        n = std::max(n, layer_weights((int) il) + 1);
    }
    return n;
}

ggml_backend_dev_t llama_model::dev_layer(int il) const {
    return pimpl->dev_layer.at(il).dev;
}

ggml_backend_dev_t llama_model::dev_output() const {
    return pimpl->dev_output.dev;
}

template<typename F>
static bool buft_supported(ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev, F & fn) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error(format("failed to create ggml context"));
    }

    ggml_backend_buffer_ptr buf { ggml_backend_buft_alloc_buffer(buft, 0) };
    ggml_tensor * op_tensor = fn(ctx.get());
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op_tensor->src[i] != nullptr) {
            assert(op_tensor->src[i]->buffer == nullptr);
            op_tensor->src[i]->buffer = buf.get();
        }
    }

    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);

    return op_supported;
}

template<typename F>
static ggml_backend_buffer_type_t select_buft(const buft_list_t & buft_list, const F & fn) {
    for (const auto & cur : buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (buft_supported(cur_buft, cur_dev, fn)) {
            return cur_buft;
        }
    }

    throw std::runtime_error(format("no suitable buffer type found"));
}

ggml_backend_buffer_type_t llama_model::select_buft(int il) const {
    return ::select_buft(
            *pimpl->dev_layer.at(il).buft_list,
            [&](ggml_context * ctx) {
                ggml_tensor * cur = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                ggml_tensor * layer_dir = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                return ggml_add(ctx, cur, layer_dir);
            });
}

bool llama_model::has_tensor_overrides() const {
    return pimpl->has_tensor_overrides;
}

const ggml_tensor * llama_model::get_tensor(const char * name) const {
    auto it = std::find_if(tensors_by_name.begin(), tensors_by_name.end(),
            [name](const std::pair<std::string, ggml_tensor *> & it) {
                return it.first == name;
            });
    if (it == tensors_by_name.end()) {
        return nullptr;
    }

    return it->second;
}

llama_rope_params llama_model::get_rope_params(const llama_cparams & cparams, int il) const {
    llama_rope_params res;

    res.n_rot       = hparams.has_rope(il) ? hparams.n_rot(il) : 0;
    res.n_offs      = hparams.n_lora_kv > 0 ? hparams.n_embd_head_k(il) - hparams.n_rot(il) : 0;
    res.type        = hparams.rope_type;
    res.n_ctx_orig  = cparams.n_ctx_orig_yarn;
    res.freq_base   = get_rope_freq_base (cparams, il);
    res.freq_scale  = get_rope_freq_scale(cparams, il);
    res.ext_factor  = cparams.yarn_ext_factor;
    res.attn_factor = cparams.yarn_attn_factor;
    res.beta_fast   = cparams.yarn_beta_fast;
    res.beta_slow   = cparams.yarn_beta_slow;
    res.factors     = get_rope_factors(cparams, il);

    return res;
}

llama_rope_params llama_model::get_rope_params_indexer(const llama_cparams & cparams, int il) const {
    llama_rope_params res = get_rope_params(cparams, il);

    res.n_offs     = 0;
    res.type       = LLAMA_ROPE_TYPE_NEOX;
    res.freq_base  = cparams.rope_freq_base;
    res.freq_scale = cparams.rope_freq_scale;
    res.factors    = nullptr;

    return res;
}

// A token id cutoff selects common tokens only if ids follow BPE merge order (an earlier merge is a more frequent pair).
// Check it: the vocab must be BPE, and ids must increase with the rank of the first merge that makes each token.
static bool mtp_draft_vocab_ids_follow_merge_order(const llama_vocab & vocab, std::string & why) {
    if (vocab.get_type() != LLAMA_VOCAB_TYPE_BPE) {
        why = "the tokenizer is not BPE";
        return false;
    }
    const std::vector<std::string> merges = vocab.get_bpe_merges();
    const int n_vocab = (int) vocab.n_tokens();
    if (merges.size() < (size_t) n_vocab / 2) {
        why = format("the tokenizer has only %zu merges for %d tokens", merges.size(), n_vocab);
        return false;
    }
    std::vector<uint8_t> seen((size_t) n_vocab, 0);
    llama_token prev = -1;
    size_t n_first = 0;
    size_t n_out_of_order = 0;
    for (const std::string & m : merges) {
        const size_t sp = m.find(' ');
        if (sp == std::string::npos) {
            continue;
        }
        const llama_token id = vocab.text_to_token(m.substr(0, sp) + m.substr(sp + 1));
        if (id == LLAMA_TOKEN_NULL || id < 0 || id >= n_vocab || seen[(size_t) id]) {
            continue;
        }
        seen[(size_t) id] = 1;
        n_first++;
        // Compare with the PREVIOUS merge-produced id, not with the running maximum: a tokenizer may map an
        // early merge to a high id (gemma4 maps a few leading-space pieces to 2559xx) and that single peak
        // would otherwise mark every later id as out of order.  A handful of inverted pairs are tolerated —
        // they are a rounding error against the ordering, which is what a token-id cutoff needs.
        if (prev >= 0 && id < prev) {
            n_out_of_order++;
        }
        prev = id;
    }
    if (n_first < (size_t) n_vocab / 2 || n_out_of_order > n_first / 100) {
        why = format("token ids do not follow BPE merge order (%zu of %zu merge-produced tokens out of order)",
                n_out_of_order, n_first);
        return false;
    }
    return true;
}

// The same rule applied to an explicit id list.  A d2t-trimmed head's row i is draft token d2t[i], so the subset's
// ids are the MAPPED ones and a row prefix of that head is not automatically a low-id prefix: check the mapped ids
// against the merge ranks (the same 1 % tolerance) before the subset may be used.
static bool mtp_draft_vocab_ids_ranks_monotonic(const llama_vocab & vocab, const std::vector<int64_t> & ids,
        std::string & why) {
    if (vocab.get_type() != LLAMA_VOCAB_TYPE_BPE) {
        why = "the tokenizer is not BPE";
        return false;
    }
    const std::vector<std::string> merges = vocab.get_bpe_merges();
    const int n_vocab = (int) vocab.n_tokens();
    if (merges.size() < (size_t) n_vocab / 2) {
        why = format("the tokenizer has only %zu merges for %d tokens", merges.size(), n_vocab);
        return false;
    }
    std::vector<int32_t> rank((size_t) n_vocab, -1);
    int32_t next_rank = 0;
    for (const std::string & m : merges) {
        const size_t sp = m.find(' ');
        if (sp == std::string::npos) {
            continue;
        }
        const llama_token id = vocab.text_to_token(m.substr(0, sp) + m.substr(sp + 1));
        if (id == LLAMA_TOKEN_NULL || id < 0 || id >= n_vocab || rank[(size_t) id] >= 0) {
            continue;
        }
        rank[(size_t) id] = next_rank++;
    }
    size_t n_cmp = 0;
    size_t n_inv = 0;
    int32_t prev = -1;
    for (int64_t id : ids) {
        if (id < 0 || id >= n_vocab) {
            why = format("a mapped id (%lld) is outside the vocabulary", (long long) id);
            return false;
        }
        const int32_t r = rank[(size_t) id];
        if (r < 0) {
            continue; // a special token no merge produces: it has no frequency to be monotonic about
        }
        n_cmp++;
        if (prev >= 0 && r < prev) {
            n_inv++;
        }
        prev = r;
    }
    if (n_cmp < ids.size() / 2 || n_inv > n_cmp / 100) {
        why = format("the mapped ids do not follow BPE merge order (%zu of %zu out of order)", n_inv, n_cmp);
        return false;
    }
    return true;
}

std::shared_ptr<const llama_mtp_draft_vocab> llama_model::mtp_draft_vocab_get(int32_t n_keep, bool shared_target_head) const {
    const ggml_tensor * out = output;
    // probe contexts (common_fit_params) use a model with unallocated weights: no subset
    if (n_keep <= 0 || out == nullptr || out->buffer == nullptr || out->data == nullptr) {
        return nullptr;
    }
    // only the MTP graphs that were taught the subset use it, and only when they score with the model LM head:
    // qwen35/qwen35moe/qwen4exp (their nextn block or the borrowed target head), and gemma4-assistant, whose
    // `output` is its own tied token embedding
    const bool own_head_always = arch == LLM_ARCH_GEMMA4_ASSISTANT;
    if (arch != LLM_ARCH_QWEN35 && arch != LLM_ARCH_QWEN35MOE && arch != LLM_ARCH_QWEN4EXP &&
            arch != LLM_ARCH_GEMMA4 && !own_head_always) {
        LLAMA_LOG_WARN("%s: mtp_draft_vocab = %d ignored: not supported for this model\n", __func__, n_keep);
        return nullptr;
    }
    // The nextn checks apply to a model whose own MTP block scores with this head.  They are skipped for a
    // shared-NextN target (it owns no MTP block, n_layer_nextn == 0, so the layers[n_layer()] access would read
    // past its layer array; the consumer there is the sidecar's graph, checked against src) and for
    // gemma4-assistant, whose layer array has exactly n_layer() entries and no nextn sub-struct at all.
    if (!own_head_always && !shared_target_head && (hparams.n_layer_nextn == 0 ||
            layers[hparams.n_layer()].nextn.shared_head_head != nullptr)) {
        LLAMA_LOG_WARN("%s: mtp_draft_vocab = %d ignored: not supported for this model\n", __func__, n_keep);
        return nullptr;
    }
    const int n_vocab = (int) vocab.n_tokens();
    // A file that carries `d2t` ships an ALREADY TRIMMED head: `output` has d2t->ne[0] rows and row i is draft
    // token d2t[i] (upstream's load_arch_tensors sets n_vocab_out from the table).  The subset is then a row prefix
    // of THAT head and its scatter ids are the mapped token ids, so the cutoff is against the head's row count.
    const bool    d2t_trimmed = d2t != nullptr && out->ne[1] > 0 && d2t->ne[0] == out->ne[1] && out->ne[1] < n_vocab;
    const int64_t n_rows      = out->ne[1];
    if (n_keep >= n_rows) {
        return nullptr;
    }

    const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(out->buffer);

    const char * e_bal = getenv("LLAMA_MTP_VOCAB_BALANCED");
    const bool use_balanced = (e_bal == nullptr || atoi(e_bal) != 0);

    // the lock covers the build, so that contexts created at the same time with the same n_keep share one subset
    std::lock_guard<std::mutex> lock(pimpl->mtp_draft_mutex);

    auto & cache = pimpl->mtp_draft_cache;
    for (auto it = cache.begin(); it != cache.end(); ) {
        it = it->second.expired() ? cache.erase(it) : std::next(it);
    }
    const auto key = std::make_pair(std::make_pair(n_keep, use_balanced), buft);
    if (auto it = cache.find(key); it != cache.end()) {
        return it->second.lock();
    }

    std::string why;
    std::string mode_desc;
    std::vector<int64_t> ids;      // the token id each selected row scatters to
    std::vector<int64_t> rows;     // the HEAD ROW each selected row is copied from
    if (d2t_trimmed) {
        // the first n_keep DRAFT rows of the trimmed head, scattered to the token ids the table names.  A
        // control/user-defined token is draftable on this arm only when the file's own draft rows contain it --
        // the head has no row to copy otherwise (the census line says which arm ran).
        ids.reserve((size_t) n_keep);
        rows.reserve((size_t) n_keep);
        std::vector<int64_t> map((size_t) n_keep);
        ggml_backend_tensor_get(d2t, map.data(), 0, map.size() * sizeof(int64_t));
        for (int64_t r = 0; r < n_keep; ++r) {
            ids.push_back(map[(size_t) r]);
            rows.push_back(r);
        }
        if (!mtp_draft_vocab_ids_ranks_monotonic(vocab, ids, why)) {
            LLAMA_LOG_WARN("%s: mtp_draft_vocab = %d declined on a d2t-trimmed head: %s\n", __func__, n_keep, why.c_str());
            return nullptr;
        }
        mode_desc = ", mapped through the file's d2t table";
    } else {
        if (!mtp_draft_vocab_ids_follow_merge_order(vocab, why)) {
            LLAMA_LOG_ERROR("%s: mtp_draft_vocab = %d ignored: %s\n", __func__, n_keep, why.c_str());
            return nullptr;
        }
        llama_mtp_vocab_plan_params plan_params;
        plan_params.balanced = use_balanced;
        llama_mtp_vocab_plan_stats plan_stats;
        char stack_buf[256];
        std::string tmp_piece;
        ids = llama_mtp_vocab_build_plan(
            n_vocab,
            n_keep,
            [&](int32_t t) -> llama_mtp_vocab_token_info {
                const int attr = (int) vocab.token_get_attr(t);
                llama_mtp_vocab_token_info info;
                info.is_special = (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) != 0;
                info.is_byte    = (attr & LLAMA_TOKEN_ATTR_BYTE) != 0;
                info.is_unused  = (attr & LLAMA_TOKEN_ATTR_UNUSED) != 0;
                if (!info.is_special && !info.is_unused) {
                    int32_t len = vocab.token_to_piece(t, stack_buf, (int32_t) sizeof(stack_buf), 0, /*special=*/ true);
                    if (len < 0) {
                        tmp_piece.resize((size_t) (-len));
                        len = vocab.token_to_piece(t, tmp_piece.data(), (int32_t) tmp_piece.size(), 0, /*special=*/ true);
                        if (len > 0) {
                            info.piece = std::string_view(tmp_piece.data(), (size_t) len);
                        }
                    } else if (len > 0) {
                        info.piece = std::string_view(stack_buf, (size_t) len);
                    }
                }
                return info;
            },
            plan_params,
            &plan_stats);
        rows = ids;
        if (plan_stats.used_balanced) {
            mode_desc = format(", balanced: ascii=%d cjk=%d other=%d fixed=%d",
                    plan_stats.n_ascii, plan_stats.n_cjk, plan_stats.n_other, plan_stats.n_fixed);
        } else {
            mode_desc = ", prefix (id < N)";
        }
    }
    const int64_t n_sel = (int64_t) ids.size();
    if (n_sel >= n_rows) {
        return nullptr;
    }
    const size_t row_bytes = out->nb[1];
    std::vector<uint8_t> host((size_t) n_sel * row_bytes);
    // Count the contiguous row runs.  The legacy prefix rule is one run; the balanced planner scatters
    // its rows over the whole vocabulary (one run per token), so above a handful of runs gather them
    // in ONE ggml_backend_tensor_get_n: the CUDA/HIP buffer path enqueues every row copy on one stream
    // and synchronises once instead of paying a host round-trip for every row.
    size_t n_runs = 0;
    for (size_t j = 0; j < rows.size(); ++j) {
        if (j == 0 || rows[j] != rows[j - 1] + 1) {
            n_runs++;
        }
    }
    if (n_runs <= 8) {
        for (size_t j = 0; j < ids.size(); ) {
            size_t k = j;
            while (k + 1 < ids.size() && rows[k + 1] == rows[k] + 1) {
                k++;
            }
            ggml_backend_tensor_get(out, host.data() + j * row_bytes, (size_t) rows[j] * row_bytes, (k - j + 1) * row_bytes);
            j = k + 1;
        }
    } else {
        const size_t n_sel_size = rows.size();
        std::vector<const ggml_tensor *> t_ptrs(n_sel_size, out);
        std::vector<size_t> offsets(n_sel_size);
        std::vector<size_t> sizes(n_sel_size, row_bytes);
        std::vector<size_t> data_offsets(n_sel_size);
        for (size_t j = 0; j < n_sel_size; ++j) {
            offsets[j]      = (size_t) rows[j] * row_bytes;
            data_offsets[j] = j * row_bytes;
        }
        ggml_backend_tensor_get_n(t_ptrs.data(), host.data(), offsets.data(), sizes.data(), data_offsets.data(), n_sel_size);
    }

    auto res = std::make_shared<llama_mtp_draft_vocab>();
    res->n_keep     = n_keep;
    res->src        = out;
    res->d2t_mapped = d2t_trimmed;
    res->member.assign(((size_t) n_vocab + 7) / 8, 0);
    for (int64_t id : ids) {
        res->member[(size_t) id >> 3] |= (uint8_t) (1u << (id & 7));
    }

    ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
    res->ctx.reset(ggml_init(ip));
    res->head = ggml_new_tensor_2d(res->ctx.get(), out->type, out->ne[0], n_sel);
    res->ids  = ggml_new_tensor_1d(res->ctx.get(), GGML_TYPE_I64, n_sel);
    ggml_format_name(res->head, "mtp_draft_head_%d", n_keep);
    ggml_format_name(res->ids,  "mtp_draft_ids_%d",  n_keep);
    res->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(res->ctx.get(), buft));
    if (!res->buf) {
        LLAMA_LOG_ERROR("%s: mtp_draft_vocab = %d: buffer allocation failed, drafting over the full vocabulary\n", __func__, n_keep);
        return nullptr;
    }
    ggml_backend_buffer_set_usage(res->buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(res->head, host.data(), 0, host.size());
    ggml_backend_tensor_set(res->ids, ids.data(), 0, ids.size() * sizeof(int64_t));

    LLAMA_LOG_INFO("%s: mtp_draft_vocab = %d: MTP draft head uses %lld of %lld rows (%.2f MiB of %s, %s)%s\n", __func__, n_keep,
                   (long long) n_sel, (long long) n_rows, (double) (n_sel * row_bytes) / 1048576.0, ggml_type_name(out->type),
                   ggml_backend_buft_name(buft),
                   mode_desc.c_str());

    cache[key] = res;
    return res;
}

int32_t llama_model::mtp_draft_vocab_auto_resolve(int32_t n_devices, bool shared_target_head, std::string * why) const {
    auto fail = [&](const std::string & msg) -> int32_t {
        if (why) {
            *why = msg;
        }
        return 0;
    };
    const ggml_tensor * out = output;
    if (out == nullptr) {
        return fail("no LM head");
    }
    if (n_devices < 1) {
        n_devices = 1;
    }
    const bool own_head_always = arch == LLM_ARCH_GEMMA4_ASSISTANT;
    if (arch != LLM_ARCH_QWEN35 && arch != LLM_ARCH_QWEN35MOE && arch != LLM_ARCH_QWEN4EXP &&
            arch != LLM_ARCH_GEMMA4 && !own_head_always) {
        return fail("--spec-draft-mtp-vocab is not supported for this model");
    }
    if (arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        // measured on gemma4-26B-A4B (archive/work/spec-draft-mtp-vocab/README.md §3.3): any cut below
        // ~245760 halves draft acceptance and the only lossless cut saves nothing; the coverage floors
        // calibrated on the Qwen tokenizer would pick a paying-looking N here and regress.  Explicit N
        // still wins for a measured arm.
        return fail("gemma4 MTP head: recorded cuts below ~245760 halve draft acceptance and the only "
                "lossless cut (245760) saves nothing; pass an explicit N to override");
    }
    if (!own_head_always && !shared_target_head && (hparams.n_layer_nextn == 0 ||
            layers[hparams.n_layer()].nextn.shared_head_head != nullptr)) {
        return fail("the model's MTP head is not the model LM head");
    }
    const int n_vocab = (int) vocab.n_tokens();
    if (n_vocab <= 0) {
        return fail("the vocabulary is empty");
    }
    const bool d2t_trimmed = d2t != nullptr && out->ne[1] > 0 && d2t->ne[0] == out->ne[1] && out->ne[1] < n_vocab;
    const int64_t n_rows = out->ne[1];
    if (n_rows <= 1) {
        return fail("the LM head has too few rows");
    }
    const char * e_bal = getenv("LLAMA_MTP_VOCAB_BALANCED");
    const bool use_balanced = (e_bal == nullptr || atoi(e_bal) != 0);
    llama_mtp_vocab_plan_params plan_params;
    plan_params.balanced = use_balanced;

    char stack_buf[256];
    std::string tmp_piece;
    auto get_info = [&](int32_t t) -> llama_mtp_vocab_token_info {
        const int attr = (int) vocab.token_get_attr(t);
        llama_mtp_vocab_token_info info;
        info.is_special = (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) != 0;
        info.is_byte    = (attr & LLAMA_TOKEN_ATTR_BYTE) != 0;
        info.is_unused  = (attr & LLAMA_TOKEN_ATTR_UNUSED) != 0;
        if (!info.is_special && !info.is_unused) {
            int32_t len = vocab.token_to_piece(t, stack_buf, (int32_t) sizeof(stack_buf), 0, /*special=*/ true);
            if (len < 0) {
                tmp_piece.resize((size_t) (-len));
                len = vocab.token_to_piece(t, tmp_piece.data(), (int32_t) tmp_piece.size(), 0, /*special=*/ true);
                if (len > 0) {
                    info.piece = std::string_view(tmp_piece.data(), (size_t) len);
                }
            } else if (len > 0) {
                info.piece = std::string_view(stack_buf, (size_t) len);
            }
        }
        return info;
    };

    if (d2t_trimmed) {
        if (d2t->data == nullptr) {
            return fail("the d2t table is not allocated, cannot grade the mapped prefix");
        }
        std::vector<int64_t> mapped((size_t) n_rows);
        ggml_backend_tensor_get(d2t, mapped.data(), 0, mapped.size() * sizeof(int64_t));
        const llama_mtp_vocab_token_stats st = llama_mtp_vocab_build_token_stats(n_vocab, get_info);
        // d2t arm: table order is fixed, so the prefix law is the ASCII/Latin floor (the CJK floor is
        // a balanced-planner property), matching utilities/mtp-vocab-oracle.
        const int32_t step = n_rows > 65536 ? 8192 : std::max<int32_t>(1, (int32_t) (n_rows / 32));
        int32_t n_cand = 0;
        for (int64_t n_keep = step; n_keep < n_rows && n_cand < 64; n_keep += step, ++n_cand) {
            if ((int64_t) n_keep * n_devices >= n_rows) {
                continue;
            }
            int32_t cnt_ascii = 0, cnt_cjk = 0, cnt_other = 0;
            for (int64_t j = 0; j < n_keep; ++j) {
                const int64_t id = mapped[(size_t) j];
                if (id < 0 || id >= st.n_vocab) {
                    continue;
                }
                const uint8_t cat = st.cat[(size_t) id];
                if (cat == LLAMA_MTP_CAT_ASCII) {
                    cnt_ascii++;
                } else if (cat == LLAMA_MTP_CAT_CJK) {
                    cnt_cjk++;
                } else if (cat == LLAMA_MTP_CAT_OTHER) {
                    cnt_other++;
                }
            }
            bool ok = true;
            const bool have_prim = st.n_ascii > 0 || st.n_cjk > 0;
            if (st.n_ascii > 0 && (int64_t) cnt_ascii * 100 < (int64_t) st.n_ascii * LLAMA_MTP_VOCAB_AUTO_ASCII_PCT) {
                ok = false;
            }
            if (!have_prim && st.n_other > 0 &&
                    (int64_t) cnt_other * 100 < (int64_t) st.n_other * LLAMA_MTP_VOCAB_AUTO_OTHER_PCT) {
                ok = false;
            }
            if (!have_prim && st.n_other == 0) {
                ok = false;
            }
            if (ok) {
                std::vector<int64_t> ids(mapped.begin(), mapped.begin() + (ptrdiff_t) n_keep);
                std::string mono_why;
                if (!mtp_draft_vocab_ids_ranks_monotonic(vocab, ids, mono_why)) {
                    ok = false;
                }
            }
            if (!ok) {
                continue;
            }
            if (why) {
                *why = format("d2t-mapped prefix N=%lld clears width, coverage and merge-rank checks",
                        (long long) n_keep);
            }
            LLAMA_LOG_INFO("%s: mtp_draft_vocab auto: d2t-trimmed head, N = %lld draft rows, mapped "
                    "ascii %d/%d, cjk %d/%d, other %d/%d; n_devices %d, rows %lld -> width %lld * %d < %lld\n",
                    __func__, (long long) n_keep, cnt_ascii, st.n_ascii, cnt_cjk, st.n_cjk, cnt_other, st.n_other,
                    n_devices, (long long) n_rows, (long long) n_keep, n_devices, (long long) n_rows);
            return (int32_t) n_keep;
        }
        return fail("no width-feasible d2t mapped prefix clears the coverage/merge-rank floors");
    }

    std::string guard_why;
    if (!mtp_draft_vocab_ids_follow_merge_order(vocab, guard_why)) {
        return fail(guard_why);
    }
    llama_mtp_vocab_auto_stats ast;
    const int32_t chosen = llama_mtp_vocab_auto_choose(n_vocab, (int32_t) n_rows, n_devices, get_info, plan_params, &ast);
    if (chosen <= 0) {
        if (ast.rejected_coverage) {
            return fail(format("no width-feasible candidate clears the script-coverage floors "
                    "(head %lld rows, %d device(s))", (long long) n_rows, n_devices));
        }
        if (ast.rejected_width) {
            return fail(format("no candidate satisfies the width/row rule (head %lld rows, %d device(s))",
                    (long long) n_rows, n_devices));
        }
        return fail("no candidate in the auto grid");
    }
    if (why) {
        *why = format("N=%d clears the coverage floors (ascii %d/%d %.1f%%, cjk %d/%d %.1f%%) at %d device(s)",
                chosen, ast.n_ascii, ast.total_ascii,
                ast.total_ascii > 0 ? 100.0 * ast.n_ascii / ast.total_ascii : 0.0,
                ast.n_cjk, ast.total_cjk,
                ast.total_cjk > 0 ? 100.0 * ast.n_cjk / ast.total_cjk : 0.0, n_devices);
    }
    LLAMA_LOG_INFO("%s: mtp_draft_vocab auto: resolved to %d (%s): ascii %d/%d (%.1f%%), cjk %d/%d "
            "(%.1f%%), other %d/%d (%.1f%%); head %lld rows, n_devices %d, width %d * %d < %lld\n",
            __func__, chosen, ast.used_balanced ? "balanced" : "prefix",
            ast.n_ascii, ast.total_ascii,
            ast.total_ascii > 0 ? 100.0 * ast.n_ascii / ast.total_ascii : 0.0,
            ast.n_cjk, ast.total_cjk,
            ast.total_cjk > 0 ? 100.0 * ast.n_cjk / ast.total_cjk : 0.0,
            ast.n_other, ast.total_other,
            ast.total_other > 0 ? 100.0 * ast.n_other / ast.total_other : 0.0,
            (long long) n_rows, n_devices, chosen, n_devices, (long long) n_rows);
    return chosen;
}

void llama_model::mtp_draft_vocab_estimate(int32_t requested_n, int32_t n_devices, bool shared_target_head,
        int32_t * n_resolved, int32_t * n_sel, size_t * per_device_bytes, size_t * total_bytes) const {
    if (n_resolved) *n_resolved = 0;
    if (n_sel) *n_sel = 0;
    if (per_device_bytes) *per_device_bytes = 0;
    if (total_bytes) *total_bytes = 0;
    if (requested_n == 0 || output == nullptr) {
        return;
    }
    if (n_devices < 1) {
        n_devices = 1;
    }
    const int n_vocab = (int) vocab.n_tokens();
    const int64_t n_rows = output->ne[1];
    const int64_t row_bytes = output->nb[1];
    if (n_vocab <= 0 || n_rows <= 1 || row_bytes <= 0) {
        return;
    }
    const bool own_head_always = arch == LLM_ARCH_GEMMA4_ASSISTANT;
    if (arch != LLM_ARCH_QWEN35 && arch != LLM_ARCH_QWEN35MOE && arch != LLM_ARCH_QWEN4EXP &&
            arch != LLM_ARCH_GEMMA4 && !own_head_always) {
        return;
    }
    if (!own_head_always && !shared_target_head && (hparams.n_layer_nextn == 0 ||
            layers[hparams.n_layer()].nextn.shared_head_head != nullptr)) {
        return;
    }
    const bool d2t_trimmed = d2t != nullptr && output->ne[1] > 0 && d2t->ne[0] == output->ne[1] && output->ne[1] < n_vocab;
    const auto copy_count = [&]() -> int32_t {
        const auto sm = split_mode();
        if ((sm == LLAMA_SPLIT_MODE_TENSOR || sm == LLAMA_SPLIT_MODE_RELAXED_TENSOR) && n_devices > 1) {
            return n_devices;
        }
        return 1;
    };
    const int64_t per_row = row_bytes + (int64_t) sizeof(int64_t);
    int32_t resolved = 0;
    int32_t sel = 0;

    if (requested_n == LLAMA_MTP_VOCAB_AUTO) {
        if (d2t_trimmed) {
            if (d2t != nullptr && d2t->data != nullptr) {
                resolved = mtp_draft_vocab_auto_resolve(n_devices, shared_target_head, nullptr);
                sel = resolved > 0 ? resolved : 0;
            } else {
                // a no_alloc fit probe cannot read the mapped table; charge the worst-case subset
                // (bounded by the width rule: per-device rows <= (n_rows - 1) / n_devices)
                const int64_t max_sel = (n_rows - 1) / n_devices;
                if (per_device_bytes) *per_device_bytes = (size_t) (max_sel * per_row);
                if (total_bytes) *total_bytes = (size_t) (max_sel * per_row * copy_count());
                if (n_sel) *n_sel = (int32_t) max_sel;
                return;
            }
        } else {
            resolved = mtp_draft_vocab_auto_resolve(n_devices, shared_target_head, nullptr);
            if (resolved > 0) {
                char stack_buf[256];
                std::string tmp_piece;
                auto get_info = [&](int32_t t) -> llama_mtp_vocab_token_info {
                    const int attr = (int) vocab.token_get_attr(t);
                    llama_mtp_vocab_token_info info;
                    info.is_special = (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) != 0;
                    info.is_byte    = (attr & LLAMA_TOKEN_ATTR_BYTE) != 0;
                    info.is_unused  = (attr & LLAMA_TOKEN_ATTR_UNUSED) != 0;
                    if (!info.is_special && !info.is_unused) {
                        int32_t len = vocab.token_to_piece(t, stack_buf, (int32_t) sizeof(stack_buf), 0, /*special=*/ true);
                        if (len < 0) {
                            tmp_piece.resize((size_t) (-len));
                            len = vocab.token_to_piece(t, tmp_piece.data(), (int32_t) tmp_piece.size(), 0, /*special=*/ true);
                            if (len > 0) {
                                info.piece = std::string_view(tmp_piece.data(), (size_t) len);
                            }
                        } else if (len > 0) {
                            info.piece = std::string_view(stack_buf, (size_t) len);
                        }
                    }
                    return info;
                };
                const char * e_bal = getenv("LLAMA_MTP_VOCAB_BALANCED");
                llama_mtp_vocab_plan_params plan_params;
                plan_params.balanced = (e_bal == nullptr || atoi(e_bal) != 0);
                const llama_mtp_vocab_token_stats st = llama_mtp_vocab_build_token_stats(n_vocab, get_info);
                const llama_mtp_vocab_plan_counts c = llama_mtp_vocab_counts_for_n_keep(st, resolved, plan_params);
                sel = c.n_sel;
            }
        }
    } else if (requested_n > 0) {
        if (requested_n >= n_rows) {
            return; // the runtime builder declines it, so it allocates nothing
        }
        resolved = requested_n;
        if (d2t_trimmed) {
            sel = requested_n;
        } else {
            char stack_buf[256];
            std::string tmp_piece;
            auto get_info = [&](int32_t t) -> llama_mtp_vocab_token_info {
                const int attr = (int) vocab.token_get_attr(t);
                llama_mtp_vocab_token_info info;
                info.is_special = (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) != 0;
                info.is_byte    = (attr & (LLAMA_TOKEN_ATTR_BYTE)) != 0;
                info.is_unused  = (attr & (LLAMA_TOKEN_ATTR_UNUSED)) != 0;
                if (!info.is_special && !info.is_unused) {
                    int32_t len = vocab.token_to_piece(t, stack_buf, (int32_t) sizeof(stack_buf), 0, /*special=*/ true);
                    if (len < 0) {
                        tmp_piece.resize((size_t) (-len));
                        len = vocab.token_to_piece(t, tmp_piece.data(), (int32_t) tmp_piece.size(), 0, /*special=*/ true);
                        if (len > 0) {
                            info.piece = std::string_view(tmp_piece.data(), (size_t) len);
                        }
                    } else if (len > 0) {
                        info.piece = std::string_view(stack_buf, (size_t) len);
                    }
                }
                return info;
            };
            const char * e_bal = getenv("LLAMA_MTP_VOCAB_BALANCED");
            llama_mtp_vocab_plan_params plan_params;
            plan_params.balanced = (e_bal == nullptr || atoi(e_bal) != 0);
            const llama_mtp_vocab_token_stats st = llama_mtp_vocab_build_token_stats(n_vocab, get_info);
            const llama_mtp_vocab_plan_counts c = llama_mtp_vocab_counts_for_n_keep(st, requested_n, plan_params);
            sel = c.n_sel;
            if (sel >= n_rows) {
                return;
            }
        }
    }
    if (resolved <= 0 || sel <= 0) {
        return;
    }
    const int64_t per_dev = (int64_t) sel * per_row;
    if (n_resolved) *n_resolved = resolved;
    if (n_sel) *n_sel = sel;
    if (per_device_bytes) *per_device_bytes = (size_t) per_dev;
    if (total_bytes) *total_bytes = (size_t) (per_dev * copy_count());
}

float llama_model::get_yarn_attn_factor(const llama_cparams & cparams) const {
    auto get_mscale = [](float scale, float mscale) {
        return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
    };

    if (cparams.yarn_ext_factor == 0.0f) {
        return cparams.yarn_attn_factor;
    }

    const float factor = 1.0f / cparams.rope_freq_scale;

    float yarn;
    if (hparams.rope_yarn_log_mul != 0.0f) {
        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        // note: we assume mscale == 1.0f
        // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
        const float mscale          = 1.0f;
        const float mscale_all_dims = hparams.rope_yarn_log_mul;

        yarn = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

        LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                __func__, yarn, mscale, mscale_all_dims);
    } else {
        yarn = get_mscale(factor, 1.0f);
    }

    return yarn;
}

float llama_model::get_rope_freq_base (const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_base_train_swa : cparams.rope_freq_base;
}

float llama_model::get_rope_freq_scale(const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_scale_train_swa : cparams.rope_freq_scale;
}

ggml_tensor * llama_model::get_rope_factors(const llama_cparams & cparams, int il) const {
    const uint32_t n_ctx_seq = cparams.n_ctx_seq;

    // choose long/short freq factors based on the context size
    if (layers[il].rope_freqs != nullptr) {
        return layers[il].rope_freqs;
    }

    if (n_ctx_seq > hparams.n_ctx_orig_yarn) {
        return layers[il].rope_long;
    }

    return layers[il].rope_short;
}

// The MTP drafter's KV window policy (see llama-ext.h).  `req` is the request: -1 = `auto` (the policy),
// 0 = off (a full `-c` draft cache), N = N cells per sequence (floored at one batch).
//
// `auto` is THE CAP OR NOTHING.  The cap (65536 cells, one draft layer, ~1 GiB of a 27B at `-c 262144`) is where
// the window stops buying anything: at or above the context the drafter works over it changes no draft, and every
// cell below it that the window masks is a decode cost -- 7-9 % when the request is deeper than the window.
// A window that would have to be SMALLER than the cap is therefore declined instead of granted: it saves at
// most one batch of cells per sequence and guarantees the draft the drafter's oldest cells are gone.  The
// pre-r246 policy took `n_ctx_seq/4` clamped to [32768, 65536], which at `-c 131072` picked 32768 -- a quarter
// of the context, i.e. below the depth a 62k request reaches -- and cost 8 % of decode on BOTH builds
// (issue #293, measured 2026-11-10: 55.14 t/s at a 32768 window against 59.81 with the window off).
uint32_t llama_spec_draft_window_cells(uint32_t n_ctx_seq, uint32_t n_ubatch, int32_t req) {
    if (n_ctx_seq == 0 || req == 0) {
        return 0;
    }

    // one ubatch must always be placeable (`llama_kv_cache::find_slot` refuses a batch wider than the cache)
    const uint32_t floor_cells = GGML_PAD(n_ubatch + 256, 256);

    uint32_t w;
    if (req < 0) {
        w = std::min<uint32_t>(65536, n_ctx_seq);
    } else {
        w = (uint32_t) req;
    }

    if (w < floor_cells) {
        w = floor_cells;
    }
    // nothing to save: the window would hold the whole cache
    if (w >= n_ctx_seq) {
        return 0;
    }

    return w;
}

// The cache's cell count for that window (see llama-ext.h).  One function so the cache, the slab's reserve
// estimate (common/draft-reserve.cpp) and the "is a window active" test cannot disagree about the geometry.
uint32_t llama_spec_draft_kv_cells(uint32_t n_ctx_seq, uint32_t n_ubatch, uint32_t n_seq_max, bool kv_unified,
                                   int32_t req, uint32_t * win_out) {
    GGML_ASSERT(win_out != nullptr);
    *win_out = 0;

    if (n_ctx_seq == 0) {
        return 0;
    }

    const uint32_t win = llama_spec_draft_window_cells(n_ctx_seq, n_ubatch, req);
    if (win == 0) {
        return 0;
    }

    // one whole batch must always be placeable on top of the window (the `iswa` sizing shape)
    const uint32_t batch = std::max<uint32_t>(1, n_ubatch);

    if (!kv_unified) {
        // one stream per sequence: each stream already owns `n_ctx_seq` cells and its own `n_swa`
        *win_out = win;
        return GGML_PAD(std::min(n_ctx_seq, win + batch), 256);
    }

    // A unified cache holds every sequence in ONE stream, so the window has to be granted per sequence or the
    // first sequence to fill it starves the rest (issue #264).  `per_seq` is the most any one sequence can ever
    // own, and the window may only claim what leaves a batch of room beside it: a window that does not is
    // declined rather than lowered, because lowering it to `per_seq - batch` saves `batch` cells per sequence
    // and masks the drafter's newest cells to do it.
    const uint32_t n_seq   = std::max<uint32_t>(1, n_seq_max);
    const uint32_t per_seq = n_ctx_seq / n_seq;

    if (win + batch > per_seq) {
        return 0;
    }

    *win_out = win;

    return std::min(n_ctx_seq, GGML_PAD((win + batch)*n_seq, 256));
}

llama_memory_i * llama_model::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    if (llm_arch_is_recurrent(arch)) {
        return new llama_memory_recurrent(
                *this,
                params.no_alloc,
                GGML_TYPE_F32,
                GGML_TYPE_F32,
                cparams.offload_kqv,
                std::max((uint32_t) 1, cparams.n_seq_max),
                cparams.n_seq_max,
                cparams.n_rs_seq,
                false,
                nullptr);
    }

    memory_layers layers = get_memory_layers(params, cparams);

    if (!llm_arch_is_hybrid(arch)) {
        return create_memory_attn(params, cparams, layers);
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        // Use hybrid-iswa for hybrid models with SWA
        return new llama_memory_hybrid_iswa(
            /* model             */ *this,
            /* no_alloc          */ params.no_alloc,
            /* attn_type_k       */ params.type_k,
            /* attn_type_v       */ params.type_v,
            /* attn_v_trans      */ !cparams.flash_attn,
            /* attn_swa_full     */ params.swa_full,
            /* attn_kv_size      */ cparams.n_ctx_seq,
            /* attn_n_ubatch     */ cparams.n_ubatch,
            /* recurrent_type_r  */ GGML_TYPE_F32,
            /* recurrent_type_s  */ GGML_TYPE_F32,
            /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
            /* n_seq_max         */ cparams.n_seq_max,
            /* n_rs_seq          */ cparams.n_rs_seq,
            /* rs_replay         */ cparams.rs_replay,
            /* offload           */ cparams.offload_kqv,
            /* unified           */ cparams.kv_unified,
            /* filter_attn       */ std::move(layers.attn),
            /* filter_recr       */ std::move(layers.recr));
    }

    if (layers.use_idx) {
        llama_memory_i::layer_filter_cb filter_attn_mmap = nullptr;
        if (arch == LLM_ARCH_QWEN4EXP) {
            filter_attn_mmap = [&](int32_t il) {
                return il >= 0 && (size_t) il < hparams.dsv4_compress_ratios.size() && hparams.dsv4_compress_ratios[il] > 0;
            };
        }

        // sparse attention over a per-token indexer cache, in its own memory type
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
            /* filter_attn       */ std::move(layers.attn),
            /* filter_recr       */ std::move(layers.recr),
            /* filter_idx        */ std::move(layers.idx),
            /* kv_pool           */ params.kv_pool,
            /* kv_pool_cells     */ params.kv_pool_cells,
            /* attn_mmap_dir     */ cparams.kv_offload_dir.empty() ? nullptr : cparams.kv_offload_dir.c_str(),
            /* filter_attn_mmap  */ std::move(filter_attn_mmap));
    }

    return new llama_memory_hybrid(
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
        /* filter_attn       */ std::move(layers.attn),
        /* filter_recr       */ std::move(layers.recr),
        /* kv_pool           */ params.kv_pool,
        /* kv_pool_cells     */ params.kv_pool_cells);
}

llama_model::memory_layers llama_model::get_memory_layers(const llama_memory_params & /*params*/, const llama_cparams & /*cparams*/) const {
    return {};
}

llama_memory_i * llama_model::create_memory_attn(const llama_memory_params & params, const llama_cparams & cparams, const memory_layers & layers) const {
    llama_kv_cache::layer_filter_cb filter = layers.attn;

    // don't filter when n_layer_nextn is repurposed for a router layer the trunk attends
    // or when a model is entirely n_layer_nextn layers and has no trunk
    if (hparams.n_layer_nextn > 0 && hparams.n_layer() > 0 && hparams.router_layer < 0) {
        if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
        } else {
            filter = [&](uint32_t il) { return il <  hparams.n_layer(); };
        }
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(hparams.is_swa_any());

        return new llama_kv_cache_iswa(
                *this,
                params.no_alloc,
                params.type_k,
                params.type_v,
                !cparams.flash_attn,
                cparams.offload_kqv,
                params.swa_full,
                cparams.kv_unified,
                cparams.n_ctx_seq,
                cparams.n_seq_max,
                cparams.n_ubatch,
                layers.share ? llama_get_memory(cparams.ctx_other) : nullptr,
                filter,
                layers.reuse,
                layers.share);
    }

    GGML_ASSERT(!hparams.is_swa_any());

    // The MTP drafter's KV window (llama-ext.h).  The draft context is created AFTER the
    // target, so this is the only place its cell count exists.
    //
    // A sliding window, backed by a ring: `find_slot` already reclaims a cell whose
    // position is more than `n_swa` behind the newest one for its sequence, which IS the
    // ring while positions advance, and it evicts the sequence's oldest cells when they
    // do not (a multimodal / M-RoPE chunk, issue #297 -- `swa_ring` below).  Both read
    // THIS cache's `n_swa`, so the packed mask windows consistently and `hparams` (shared
    // with the target) is untouched.  The derived mask stays valid as well -- its
    // predicate is `tok_lo <= cell_pos <= tok_hi` over the per-cell POSITION, so a recycled
    // cell reports its new position (a position range, not a cell-index range).  Only the
    // drafter loses the tokens older than the window, and the target verifies every token
    // it proposes.
    //
    // The window is per SEQUENCE: under `--kv-unified` this cache holds every sequence in
    // one stream, so `llama_spec_draft_kv_cells()` multiplies the cell count by
    // `n_seq_max` (issue #264 -- a `win + n_ubatch` cache left a second sequence no cell to
    // place its batch in, and every request on that slot failed).
    uint32_t mtp_kv_size = cparams.n_ctx_seq;
    uint32_t mtp_n_swa   = hparams.n_swa;
    llama_swa_type mtp_swa_type = hparams.swa_type;
    // `n_swa` of a windowed draft cache is a LOSSY bound, not a mask the model depends on,
    // so the cache may make it a true ring (evict the sequence's oldest cells) when a
    // batch cannot be placed by position alone -- an M-RoPE image chunk puts ~1k tokens
    // on one temporal position, and `win + batch` spare cells then run out mid-chunk
    // (issue #297).  A model's OWN sliding window never sets this.
    bool mtp_ring = false;
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        uint32_t win = 0;
        const uint32_t cells = llama_spec_draft_kv_cells(cparams.n_ctx_seq, cparams.n_ubatch,
                                                         cparams.n_seq_max, cparams.kv_unified,
                                                         cparams.spec_draft_kv_window,
                                                         &win);
        if (cells != 0) {
            mtp_kv_size  = cells;
            mtp_n_swa    = win;
            mtp_swa_type = LLAMA_SWA_TYPE_STANDARD;
            mtp_ring     = true;
            LLAMA_LOG_INFO("%s: MTP draft KV window = %u cells per sequence (draft cache %u "
                           "of %u cells per stream, n_seq_max %u, %s; --spec-draft-kv-window "
                           "%s -- the target still verifies every token)\n",
                           __func__, win, mtp_kv_size, cparams.n_ctx_seq, cparams.n_seq_max,
                           cparams.kv_unified ? "unified" : "per-sequence streams",
                           cparams.spec_draft_kv_window < 0 ? "auto" :
                           std::to_string(cparams.spec_draft_kv_window).c_str());
        } else if (cparams.spec_draft_kv_window > 0 ||
                   (cparams.spec_draft_kv_window < 0 && cparams.n_ctx_seq > 65536)) {
            // `auto` (or an explicit size) declined although there was something to save:
            // say which, so "no window" is never a silent outcome.  auto declines when the
            // cap would not leave a batch of room per sequence -- the window is a VRAM
            // saving, never a decode tax (issue #293).  WARN, not INFO: an INFO from the
            // library needs `-lv 4` on both tools, and this is a user-visible change (the
            // window a previous release granted here is gone)
            LLAMA_LOG_WARN("%s: MTP draft KV window: declined for %u cells per stream x %u "
                           "sequence(s) (%s) -- the draft cache stays %u cells and no draft "
                           "is truncated\n", __func__, cparams.n_ctx_seq, cparams.n_seq_max,
                           cparams.spec_draft_kv_window < 0
                               ? "--spec-draft-kv-window auto: 65536 cells would not fit"
                               : "--spec-draft-kv-window N: N would not fit",
                           mtp_kv_size);
        }
    }

    return new llama_kv_cache(
            *this,
            params.no_alloc,
            hparams,
            params.type_k,
            params.type_v,
            !cparams.flash_attn,
            cparams.offload_kqv,
            cparams.kv_unified,
            mtp_kv_size,
            cparams.n_seq_max,
            mtp_n_swa,
            mtp_swa_type,
            nullptr,
            filter,
            nullptr,
            nullptr,
            "",
            false,
            true,
            false,
            -1,
            /*.swa_ring    =*/ mtp_ring);
}

llama_model::memory_layers llama_model::get_memory_layers_trunk() const {
    memory_layers res;

    res.attn = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    res.recr = [this](uint32_t il) { return il < hparams.n_layer() &&  hparams.is_recr(il); };

    return res;
}

ggml_cgraph * llama_model::build_graph(const llm_graph_params & params) const {
    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);

    llm->build_out_f32();

    // add on pooling layer
    llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);

    // add the LM head (if the context outputs logits)
    llm->build_logits();

    // add backend sampling layers (if any)
    llm->build_sampling();

    // if the gguf model was converted with --sentence-transformers-dense-modules
    // there will be two additional dense projection layers
    // dense linear projections are applied after pooling
    // TODO: move reranking logic here and generalize
    llm->build_dense_out(dense_2_out_layers, dense_2_out_layers_b, dense_3_out_layers);

    llm->build_layer_inp_dev();

    llm->build_h_nextn_dev();

    llm->res->set_outputs(params);

    return llm->res->get_gf();
}


//
// interface implementation
//

llama_model_params llama_model_default_params() {
    llama_model_params result = {
        /*.devices                     =*/ nullptr,
        /*.tensor_buft_overrides       =*/ nullptr,
        /*.n_gpu_layers                =*/ -1,
        /*.split_mode                  =*/ LLAMA_SPLIT_MODE_LAYER,
        /*.load_mode                   =*/ LLAMA_LOAD_MODE_AUTO,
        /*.lazy_mode                   =*/ LLAMA_LAZY_MODE_AUTO,
        /*.lazy_size_mib               =*/ 0,
        /*.lazy_threshold_mib          =*/ 4096,
        /*.host_experts_mode           =*/ LLAMA_HOST_EXPERTS_MODE_PINNED,
        /*.host_experts_limit_gib      =*/ -1,
        /*.main_gpu                    =*/ 0,
        /*.n_cpu_moe_from_end          =*/ 0,
        /*.tensor_split                =*/ nullptr,
        /*.progress_callback           =*/ nullptr,
        /*.progress_callback_user_data =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.vocab_only                  =*/ false,
        /*.check_tensors               =*/ false,
        /*.use_extra_bufts             =*/ true,
        /*.no_host                     =*/ false,
        /*.no_alloc                    =*/ false,
        /*.load_mtp                    =*/ false,
        /*.allow_nextn_cpu_offload     =*/ false,
        /*.model_scan                  =*/ false,
    };

    return result;
}

const llama_vocab * llama_model_get_vocab(const llama_model * model) {
    return &model->vocab;
}

void llama_model_free(llama_model * model) {
    // r143: the expert cache is process-global and its tables point at THIS model's host expert masters.
    // Drop them while the model (and so the masters) are still valid -- otherwise a later arena sizing
    // fills a dead table from freed host memory.
    if (model != nullptr) {
        llama_model_moe_cache_forget(model);
    }
    delete model;
}

int32_t llama_model_n_ctx_train(const llama_model * model) {
    return model->hparams.n_ctx_train;
}

int32_t llama_model_n_embd(const llama_model * model) {
    return model->hparams.n_embd;
}

int32_t llama_model_n_embd_inp(const llama_model * model) {
    return model->hparams.n_embd_inp();
}

int32_t llama_model_n_embd_out(const llama_model * model) {
    return model->hparams.n_embd_out();
}

int32_t llama_model_n_embd_nextn(const llama_model * model) {
    return model->hparams.n_embd_nextn();
}

int32_t llama_model_n_layer(const llama_model * model) {
    return model->hparams.n_layer();
}

int32_t llama_model_n_layer_weights(const llama_model * model) {
    return model->n_layer_weights();
}

uint32_t llama_model_n_layer_offload(const llama_model * model) {
    return model->hparams.n_layer_all - model->layer_reuse.size();
}

int32_t llama_model_n_layer_nextn(const llama_model * model) {
    return model->hparams.n_layer_nextn;
}

llama_dflash_variant llama_model_dflash_variant(const llama_model * model) {
    const auto * dflash = dynamic_cast<const llama_model_dflash *>(model);
    if (dflash == nullptr) {
        return LLAMA_DFLASH_VARIANT_NONE;
    }

    switch (dflash->variant) {
        case llama_model_dflash::VARIANT_DFLASH:   return LLAMA_DFLASH_VARIANT_DFLASH;
        case llama_model_dflash::VARIANT_DFLASH2:  return LLAMA_DFLASH_VARIANT_DFLASH2;
        case llama_model_dflash::VARIANT_DSPARK:   return LLAMA_DFLASH_VARIANT_DSPARK;
        case llama_model_dflash::VARIANT_LILICORR: return LLAMA_DFLASH_VARIANT_LILICORR;
    }

    return LLAMA_DFLASH_VARIANT_NONE;
}

int32_t llama_model_dflash_selector_top_k(const llama_model * model) {
    return model->hparams.dflash_selector_top_k;
}

int32_t llama_model_n_head(const llama_model * model) {
    return model->hparams.n_head();
}

int32_t llama_model_n_head_kv(const llama_model * model) {
    return model->hparams.n_head_kv();
}

int32_t llama_model_n_swa(const llama_model * model) {
    // dsv4 kv-cache has SWA but it cannot be used as a rollback because of
    // other compression ratios, so we return 0 here
    if (model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) {
        return 0;
    }
    return model->hparams.n_swa;
}

int32_t llama_model_n_layer_swa(const llama_model * model) {
    if (model->hparams.n_swa == 0) {
        return 0;
    }
    int32_t n = 0;
    for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
        n += model->hparams.is_swa(il) ? 1 : 0;
    }
    return n;
}

uint32_t llama_model_n_cls_out(const struct llama_model * model) {
    return model->hparams.n_cls_out;
}

const char * llama_model_cls_label(const struct llama_model * model, uint32_t i) {
    if (i < model->classifier_labels.size()) {
        return model->classifier_labels[i].c_str();
    }

    return nullptr;
}

const char * llama_model_decision_label(const struct llama_model * model, uint32_t i) {
    if (i < model->decision_labels.size()) {
        return model->decision_labels[i].c_str();
    }

    return nullptr;
}

std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name) {
    const auto it = model->decision_calibration.find(name);
    return it == model->decision_calibration.end() ? std::vector<float>() : it->second;
}

llama_rope_type llama_model_rope_type(const llama_model * model) {
    switch (model->arch) {
        // these models do not use RoPE
        case LLM_ARCH_CLIP:
        case LLM_ARCH_GPT2:
        case LLM_ARCH_GPTJ:
        case LLM_ARCH_MPT:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_BLOOM:
        case LLM_ARCH_MAMBA:
        case LLM_ARCH_MAMBA2:
        case LLM_ARCH_JAMBA:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_JAIS:
        case LLM_ARCH_RWKV6:
        case LLM_ARCH_RWKV6QWEN2:
        case LLM_ARCH_RWKV7:
        case LLM_ARCH_ARWKV7:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STARCODER:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_KOKORO:
            return LLAMA_ROPE_TYPE_NONE;

        // use what we call a normal RoPE, operating on pairs of consecutive head values
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_DECI:
        case LLM_ARCH_BAICHUAN:
        case LLM_ARCH_INTERNLM2:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_XVERSE:
        case LLM_ARCH_COMMAND_R:
        case LLM_ARCH_COHERE2:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_OLMO:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_MUSE_GLIMMER:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_PLM:
        case LLM_ARCH_CHATGLM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_GRANITE_HYBRID:
        case LLM_ARCH_GRANITE_SWITCH:
        case LLM_ARCH_GRANITE_SWA:
        case LLM_ARCH_CHAMELEON:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_SMOLLM3:
        case LLM_ARCH_ARCEE:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_MAINCODER:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_GLM_LOOP:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_NANBEIGE:
        case LLM_ARCH_POCKETTTS:
        case LLM_ARCH_MOSHI:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_LIMITE:
        case LLM_ARCH_TINY_VOCA:
        case LLM_ARCH_ERGO:
            return LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_BAILINGMOE3:
            // VL files carry mrope sections; text-only files keep NORM rope
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        // HY_V4 rotates consecutive pairs, matching the reference implementation
        case LLM_ARCH_HY_V4_NEXT_DFLY:
        case LLM_ARCH_HY_V4:
            return LLAMA_ROPE_TYPE_NORM;
        // HY_V4_FLASH keeps the interleaved rope rows and reorders them in the graph for M-RoPE (see src/models/hy-v4-flash.cpp)
        case LLM_ARCH_HY_V4_FLASH:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_IMROPE : LLAMA_ROPE_TYPE_NORM;

        // the pairs of head values are offset by n_rot/2
        case LLM_ARCH_FALCON:
        case LLM_ARCH_FALCON_H1:
        case LLM_ARCH_GROK:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_STABLELM:
        case LLM_ARCH_BITNET:
        case LLM_ARCH_QWEN:
        case LLM_ARCH_QWEN2:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3:
        case LLM_ARCH_AION:
        case LLM_ARCH_VLLM_DECISION2:
        case LLM_ARCH_FLINT:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_RICURSIVE:
        case LLM_ARCH_OLMO2:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_PHI2:
        case LLM_ARCH_PHI3:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_PLAMO:
        case LLM_ARCH_PLAMO2:
        case LLM_ARCH_PLAMO3:
        case LLM_ARCH_GEMMA:
        case LLM_ARCH_GEMMA2:
        case LLM_ARCH_GEMMA3:
        case LLM_ARCH_GEMMA3N:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_GEMMA4_ASSISTANT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_GEMMA_EMBEDDING2:
        case LLM_ARCH_STARCODER2:
        case LLM_ARCH_OPENELM:
        case LLM_ARCH_GPTNEOX:
        case LLM_ARCH_CODESHELL:
        case LLM_ARCH_ORION:
        case LLM_ARCH_NEMOTRON:
        case LLM_ARCH_EXAONE:
        case LLM_ARCH_EXAONE4:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_MINICPM3:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_JAIS2:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_HUNYUAN_DENSE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_LFM2:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_LFM3:
        case LLM_ARCH_QUARK:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_SEED_OSS:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_APERTUS:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_COGVLM:
        case LLM_ARCH_PANGU_EMBED:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_SPARK2_5:
        case LLM_ARCH_TALKIE:
        case LLM_ARCH_K2_HORIZON:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_HRM_TEXT:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_BIENENELFE1:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_DOMYN_EDGE:
        case LLM_ARCH_COHERE_ASR_V2:
            return LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_DFLASH:
            // drafts for M-RoPE targets carry rope sections and follow the target's temporal dim
            if (const auto & s = model->hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
                return LLAMA_ROPE_TYPE_MROPE;
            }
            // DSV4 and ML4 DSpark drafters use normal RoPE; legacy DFlash backbones are NeoX
            return model->hparams.dsv4_hc_mult > 0 || model->hparams.n_lora_kv > 0 ? LLAMA_ROPE_TYPE_NORM : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_SENSENOVA_U1:
        case LLM_ARCH_QWEN2VL:
        case LLM_ARCH_PADDLEOCR:
            return LLAMA_ROPE_TYPE_MROPE;
        case LLM_ARCH_QWEN3VL:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLEF:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_CLEF2:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_QWEN3TTS:
            return LLAMA_ROPE_TYPE_IMROPE;

        case LLM_ARCH_GLM4:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_GLM4_MOE:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_HUNYUAN_VL:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        // all model arches should be listed explicitly here
        case LLM_ARCH_UNKNOWN:
            GGML_ABORT("unknown architecture");
    }

    return LLAMA_ROPE_TYPE_NONE;
}

float llama_model_rope_freq_scale_train(const llama_model * model) {
    return model->hparams.rope_freq_scale_train;
}

int32_t llama_model_meta_val_str(const llama_model * model, const char * key, char * buf, size_t buf_size) {
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_count(const llama_model * model) {
    return (int)model->gguf_kv.size();
}

const char * llama_model_meta_key_str(llama_model_meta_key key) {
    switch (key) {
        case LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE:        return "general.sampling.sequence";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_K:           return "general.sampling.top_k";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_P:           return "general.sampling.top_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIN_P:           return "general.sampling.min_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY: return "general.sampling.xtc_probability";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD:   return "general.sampling.xtc_threshold";
        case LLAMA_MODEL_META_KEY_SAMPLING_TEMP:            return "general.sampling.temp";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N:  return "general.sampling.penalty_last_n";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT:  return "general.sampling.penalty_repeat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT:        return "general.sampling.mirostat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU:    return "general.sampling.mirostat_tau";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA:    return "general.sampling.mirostat_eta";
        default:                                            return nullptr;
    }
}

int32_t llama_model_meta_key_by_index(const llama_model * model, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_model_meta_val_str_by_index(const llama_model * model, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_arr_n(const llama_model * model, const char * key) {
    const auto it = model->gguf_kv_arr.find(key);
    if (it == model->gguf_kv_arr.end() || it->second.size() > (size_t) INT32_MAX) {
        return -1;
    }
    return (int32_t) it->second.size();
}

const char * llama_model_meta_arr_str(const llama_model * model, const char * key, int32_t i) {
    const auto it = model->gguf_kv_arr.find(key);
    if (it == model->gguf_kv_arr.end() || i < 0 || (size_t) i >= it->second.size()) {
        return nullptr;
    }
    return it->second[i].c_str();
}

int32_t llama_model_desc(const llama_model * model, char * buf, size_t buf_size) {
    return snprintf(buf, buf_size, "%s", model->desc().c_str());
}

llama_ftype llama_model_ftype(const llama_model * model) {
    return model->ftype();
}

uint64_t llama_model_size(const llama_model * model) {
    return model->size();
}

const char * llama_model_chat_template(const llama_model * model, const char * name) {
    const auto key = name ? LLM_KV(model->arch, name)(LLM_KV_TOKENIZER_CHAT_TEMPLATE)
        : LLM_KV(model->arch)(LLM_KV_TOKENIZER_CHAT_TEMPLATE);
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        // one-off fix for very popular models (so we are not flooded with issues)
        // do not extend this list unless absolutely necessary
        // Mistral-Small-2503 does not have built-in chat template
        llama_vocab_pre_type pre_type = model->vocab.get_pre_type();
        if (!name && pre_type == LLAMA_VOCAB_PRE_TYPE_TEKKEN && model->layers.size() == 40) {
            return "mistral-v7-tekken";
        }

        return nullptr;
    }

    return it->second.c_str();
}

uint64_t llama_model_n_params(const llama_model * model) {
    return model->n_elements();
}

bool llama_model_has_encoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_COHERE_ASR_V2:
        case LLM_ARCH_EAGLE3:    return true;
        default:                 return false;
    }
}

bool llama_model_has_decoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5ENCODER: return false;
        default:                 return true;
    }
}

llama_token llama_model_decoder_start_token(const llama_model * model) {
    return model->hparams.dec_start_token_id;
}

bool llama_model_is_recurrent(const llama_model * model) {
    return llm_arch_is_recurrent(model->arch);
}

bool llama_model_is_hybrid(const llama_model * model) {
    return llm_arch_is_hybrid(model->arch);
}

bool llama_model_is_diffusion(const llama_model * model) {
    return llm_arch_is_diffusion(model->arch);
}

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model) {
    return model->tensors_by_name;
}

static void llama_model_moe_cache_preflight_impl(const llama_model * model, size_t aux_reserve_bytes, bool aux_derived) {
    if (model == nullptr) {
        return;
    }
    // wip/slab-ring-region: the largest single host weight tensor sizes the slab's staging region.  It is
    // model-global (the same bound for every device), and it is known here (the model is fully loaded).
    const size_t max_host_table = model->max_host_weight_tensor_bytes();
    // Walk the HOST-EXPERT map, not `model->devices`.  The map is keyed by the real device that owns the
    // host-expert buffer, while `model->devices` holds the scheduler's META device under `-sm tensor`;
    // looking a meta device up in the map returns 0 for every device, which silently skipped the whole
    // preflight -- and with it BOTH auto floors (`MOE_EXPERT_CACHE_MIN_MIB` and `_MIN_RES_PCT`) -- in the
    // `-sm tensor` + host-expert configuration.  That left `alloc_all_locked`'s floor as the only one,
    // and that one runs AFTER the tables are registered and graphs are planned against them: a late
    // `g_enabled = false` there plans the MTP draft and the target with different kernels (measured MTP
    // acceptance 0.00874 instead of the streaming path's 0.89506).  The map's keys are real devices -- the
    // post-prefill drop already relies on that (`ggml_backend_dev_slab_work_size(kv.first)`).
    for (const auto & kv : model->moe_host_expert_bytes) {
        if (kv.second > 0) {
            if (aux_derived) {
                ggml_backend_dev_moe_cache_preflight_derived(kv.first, kv.second, aux_reserve_bytes, max_host_table);
            } else {
                ggml_backend_dev_moe_cache_preflight(kv.first, kv.second, aux_reserve_bytes, max_host_table);
            }
        }
    }
}

void llama_model_moe_cache_preflight(const llama_model * model, size_t aux_reserve_bytes) {
    llama_model_moe_cache_preflight_impl(model, aux_reserve_bytes, false);
}

void llama_model_moe_cache_preflight_derived(const llama_model * model, size_t aux_reserve_bytes) {
    llama_model_moe_cache_preflight_impl(model, aux_reserve_bytes, true);
}

void llama_model_moe_cache_forget(const llama_model * model) {
    if (model == nullptr) {
        return;
    }
    // Walk the HOST-EXPERT map (the real devices that own the masters), exactly like the preflight: under
    // `-sm tensor` `model->devices` holds the Meta device, which owns no host-expert table.
    for (const auto & kv : model->moe_host_expert_bytes) {
        if (kv.second > 0) {
            ggml_backend_dev_moe_cache_forget(kv.first);
        }
    }
}

bool llama_moe_cache_stats(const llama_model * model, int64_t * hits, int64_t * misses, int64_t * arena_bytes) {
    if (model == nullptr) {
        return false;
    }
    // The arena is one process-global cache, so any MoE-capable device returns the same aggregate.
    // Under -sm tensor the model's device list is a Meta wrapper, so try the host-expert devices first.
    for (const auto & kv : model->moe_host_expert_bytes) {
        if (ggml_backend_dev_moe_cache_stats(kv.first, hits, misses, arena_bytes)) {
            return true;
        }
    }
    for (size_t i = 0; i < model->devices.size(); i++) {
        if (ggml_backend_dev_moe_cache_stats(llama_model_get_device(model, (uint32_t) i), hits, misses, arena_bytes)) {
            return true;
        }
    }
    return false;
}

bool llama_model_host_expert_verdict(const llama_model * model, llama_host_expert_verdict * out) {
    if (model == nullptr || out == nullptr) {
        return false;
    }
    auto ask = [&](ggml_backend_dev_t dev) -> bool {
        char state[32]  = "";
        char fill[96]   = "";
        int  slots      = 0;
        int  n_experts  = 0;
        double cov      = 0.0;
        if (!ggml_backend_dev_moe_cache_host_pool_verdict(dev, state, sizeof(state), &slots, &n_experts,
                                                          &cov, fill, sizeof(fill))) {
            return false;
        }
        out->state        = state;
        out->fill_mode    = fill;
        out->slots        = slots;
        out->n_experts    = n_experts;
        out->coverage_pct = cov;
        return true;
    };
    // Prefer the devices that carry host-resident experts (the real devices; under -sm tensor the model's
    // own device list is the Meta wrapper).
    for (const auto & kv : model->moe_host_expert_bytes) {
        if (kv.second > 0 && ask(kv.first)) {
            return true;
        }
    }
    for (size_t i = 0; i < model->devices.size(); i++) {
        if (ask(llama_model_get_device(model, (uint32_t) i))) {
            return true;
        }
    }
    return false;
}

int llama_model_moe_cache_band(const llama_model * model) {
    if (model == nullptr) {
        return 0;
    }
    // TODO #59: the band is a per-device kernel property, so answer with the SMALLEST band across the
    // model's host-expert devices: a verify batch is replicated over every device of a tensor split, so
    // the narrowest band is the one that decides whether the batch is served from the arena.
    //
    // TODO #117: ONLY a device that actually carries host-resident experts has a band.  This used to fall
    // back to `model->devices`, and with `moe_cache_enabled()` true by default (AUTO) that answered 16 for
    // a DENSE model on every non-Meta device list -- a single GPU, or any `-sm layer` run -- where no
    // routed expert exists anywhere and there is nothing to respect: `common`'s n-gram clamp then cut a
    // 64-token draft to 15, and the MTP/DFlash2 multi-slot alignment bounded every slot to
    // `band / n_drafting - 1` rows (measured -7.5 % wall on a dense 3-slot DFlash2 arm).  The fallback also
    // contradicted this function's documented contract.  `moe_host_expert_bytes` is the host-resident
    // expert account the loader fills (r97: a pageable CPU-only placement is deliberately not accounted),
    // so it is empty exactly when no routed expert is streamed from a host master.  Keep the
    // `moe_cache_enabled()` gate the device hook applies -- a slab-declined or arena-released host-expert
    // config reports 0 (TODO #96) -- and do NOT test `moe_cache_has_tables()` here: tables register during
    // the first compute, after `llama_init_from_model`, which is exactly the r129 bug.
    int band = 0;
    for (const auto & kv : model->moe_host_expert_bytes) {
        const int b = ggml_backend_dev_moe_cache_band(kv.first);
        if (b > 0 && (band == 0 || b < band)) {
            band = b;
        }
    }
    return band;
}

size_t llama_model_moe_host_expert_bytes(const llama_model * model, uint32_t dev_index) {
    if (model == nullptr || dev_index >= model->devices.size()) {
        return 0;
    }
    const auto it = model->moe_host_expert_bytes.find(llama_model_get_device(model, dev_index));
    return it != model->moe_host_expert_bytes.end() ? it->second : 0;
}

int32_t llama_model_moe_host_expert_dev_count(const struct llama_model * model) {
    return model == nullptr ? 0 : (int32_t) model->moe_host_expert_bytes.size();
}

bool llama_model_moe_host_expert_dev(const struct llama_model * model, int32_t i,
                                     ggml_backend_dev_t * dev, size_t * bytes) {
    if (model == nullptr || i < 0 || i >= (int32_t) model->moe_host_expert_bytes.size()) {
        return false;
    }
    auto it = model->moe_host_expert_bytes.begin();
    std::advance(it, i);
    if (dev   != nullptr) { *dev   = it->first;  }
    if (bytes != nullptr) { *bytes = it->second; }
    return true;
}

int32_t llama_model_n_expert(const struct llama_model * model) {
    return model->hparams.n_expert;
}

bool llama_model_has_kv_indexer(const struct llama_model * model) {
    return model->hparams.indexer_head_size > 0;
}

size_t llama_model_lazy_size(const struct llama_model * model) {
    return model->lazy_size();
}

int32_t llama_model_n_devices(const struct llama_model * model) {
    return (int32_t)model->devices.size();
}

int32_t llama_model_n_devices_split(const struct llama_model * model) {
    return model != nullptr ? (int32_t) model->n_devices_split() : 1;
}

void llama_model_mtp_draft_vocab_estimate(const struct llama_model * model, int32_t requested_n,
        int32_t n_devices, bool shared_target_head, int32_t * n_resolved, int32_t * n_sel,
        size_t * per_device_bytes, size_t * total_bytes) {
    if (model == nullptr) {
        if (n_resolved) *n_resolved = 0;
        if (n_sel) *n_sel = 0;
        if (per_device_bytes) *per_device_bytes = 0;
        if (total_bytes) *total_bytes = 0;
        return;
    }
    model->mtp_draft_vocab_estimate(requested_n, n_devices, shared_target_head,
            n_resolved, n_sel, per_device_bytes, total_bytes);
}

ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i) {
    if (i < 0 || i >= (int)model->devices.size()) {
        return nullptr;
    }
    return model->devices[i].dev;
}

void llama_model_set_attn_rot(struct llama_model * model, bool value) {
    model->attn_rot = value;
}

//
// llama_model_base
//

llama_model_base::llama_model_base(const struct llama_model_params & params) : llama_model(params), model(this), tn(model->arch),
    TENSOR_DUPLICATED     (llama_model_loader::TENSOR_DUPLICATED),
    TENSOR_NOT_REQUIRED   (llama_model_loader::TENSOR_NOT_REQUIRED),
    TENSOR_SKIP           (llama_model_loader::TENSOR_SKIP),
    TENSOR_SKIP_IF_VIRTUAL(llama_model_loader::TENSOR_SKIP_IF_VIRTUAL),
    TENSOR_ALLOW_RESHAPE  (llama_model_loader::TENSOR_ALLOW_RESHAPE),
    TENSOR_READ_LAZY      (llama_model_loader::TENSOR_READ_LAZY),
    TENSOR_NO_SCALE       (llama_model_loader::TENSOR_NO_SCALE) {}

ggml_tensor * llama_model_base::create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    GGML_ASSERT(ml != nullptr);
    return create_tensor(*ml, tn, ne, flags);
}

void llama_model_base::create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd_, int64_t n_ff_, int64_t n_expert_, int flags) {
    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,    "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        return;
    }

    layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, TENSOR_NOT_REQUIRED);
    if (layer.ffn_gate_up_exps == nullptr) {
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
    }
}

void llama_model_base::create_tensor_qkv(llama_layer & layer, int bid,
        int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
        int flags) {
    const int64_t n_embd_qkv = n_embd_q_ + n_embd_k_ + n_embd_v_;

    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias",   bid), {n_embd_qkv},          skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", bid), {n_embd_, n_embd_q_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", bid), {n_embd_, n_embd_k_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", bid), {n_embd_, n_embd_v_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "bias",   bid), {n_embd_q_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "bias",   bid), {n_embd_k_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "bias",   bid), {n_embd_v_},           skip);
        return;
    }

    layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    if (layer.wqkv) {
        layer.wqkv_b = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias", bid), {n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
        if (!layer.wqkv_b) {
            layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
            layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
            layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
        }
    } else {
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", bid), {n_embd_, n_embd_q_}, flags);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", bid), {n_embd_, n_embd_k_}, flags);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", bid), {n_embd_, n_embd_v_}, flags);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
    }
}

llama_model_base::nextn_flags_t llama_model_base::nextn_flags(llama_model_loader & ml, llm_tensor trunk_probe) const {
    int trunk = 0;
    int mtp   = 0;

    // a file without the first trunk layer is MTP-only, a file without the first NextN layer is trunk-only
    if (hparams.n_layer_nextn > 0) {
        if (ml.get_weight(tn(trunk_probe, "weight", 0).str().c_str()) == nullptr) {
            trunk = TENSOR_NOT_REQUIRED;
        }
        if (ml.get_weight(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", hparams.n_layer()).str().c_str()) == nullptr) {
            mtp = TENSOR_NOT_REQUIRED;
        }
    }

    if (!ml.load_mtp) {
        mtp |= TENSOR_SKIP;
    }

    return { trunk, mtp };
}

void llama_model_base::load_swa_pattern(llama_model_loader & ml, uint32_t n_pattern, bool dense_first) {
    if (ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, false)) {
        return;
    }

    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern, false);
    hparams.set_swa_pattern(n_pattern, dense_first);
}

const int32_t * llama_model_target_layer_ids(const struct llama_model * model) {
    const auto & v = model->target_layer_ids;
    return v.empty() ? nullptr : v.data();
}

uint32_t llama_model_target_layer_ids_n(const struct llama_model * model) {
    return (uint32_t) model->target_layer_ids.size();
}

// read rows [row0, row0 + n_rows) of a 2D tensor as F32
static void llama_tensor_rows_to_f32(const ggml_tensor * tensor, int64_t row0, int64_t n_rows, float * out) {
    const size_t   nelements = (size_t) n_rows * tensor->ne[0];
    const size_t   offset    = (size_t) row0 * tensor->nb[1];
    const size_t   nbytes    = ggml_row_size(tensor->type, tensor->ne[0]) * n_rows;

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, out, offset, nbytes);
        return;
    }

    std::vector<uint8_t> buf(nbytes);
    ggml_backend_tensor_get(tensor, buf.data(), offset, nbytes);

    const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
    if (tensor->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) buf.data(), out, nelements);
    } else if (tensor->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) buf.data(), out, nelements);
    } else if (ggml_is_quantized(tensor->type) && traits->to_float != nullptr) {
        traits->to_float(buf.data(), out, nelements);
    } else {
        GGML_ABORT("unsupported tensor type for dequantization: %s", ggml_type_name(tensor->type));
    }
}

void llama_model_set_embeddings_layer_inp_preset(struct llama_model * model, const int32_t * lids, uint32_t n) {
    if (n == 0) {
        model->embeddings_layer_inp_preset.clear();
    } else {
        model->embeddings_layer_inp_preset.assign(lids, lids + n);
    }
}

uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out) {
    if (model->vocab.n_tokens() == 0 || model->tok_embd == nullptr) {
        return 0;
    }

    const ggml_tensor * tensor = model->tok_embd;
    const size_t nelements = ggml_nelements(tensor);
    GGML_ASSERT(nelements <= UINT32_MAX); // for the return type

    if (out == nullptr) {
        return (uint32_t) nelements;
    }

    llama_tensor_rows_to_f32(tensor, 0, tensor->ne[1], out);

    return (uint32_t) nelements;
}

uint32_t llama_model_n_tokens_delay(const struct llama_model * model) {
    return model->hparams.n_tokens_delay;
}

bool llama_model_classifier_free_guidance(const struct llama_model * model) {
    return model->hparams.classifier_free_guidance;
}

uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out) {
    if (model->vocab.n_tokens() == 0 || model->tok_embd == nullptr || tokens == nullptr || out == nullptr) {
        return 0;
    }

    const ggml_tensor * tensor = model->tok_embd;
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || tokens[i] >= tensor->ne[1]) {
            return 0;
        }
        llama_tensor_rows_to_f32(tensor, tokens[i], 1, out + (size_t) i * tensor->ne[0]);
    }

    return n_tokens * (uint32_t) tensor->ne[0];
}

// TODO #135 (r250): refuse a `-sm tensor` split whose granularity-rounded share of a HOST-RESIDENT expert
// table leaves a device with ZERO of that table's split-axis columns.
//
// WHY: measured on gfx1201 with 35B-A3B (`n_embd` 2048, expert FF 512), `-ncmoe 40`, decode 109.7 t/s at 2
// devices against 20.5 at 3 -- Q3_K_M 105.0/23.0, and Q8_0 95.7/90.2.  The share is the LOADER's own rule
// (FFN granularity `lcm(blck_size,128)`, get_split_granularity + the `ne_s*(j+1)/n` flooring in the
// split-state callback): Q4_K/Q3_K blocks are 256 elements, so `ffn_down_exps` (axis0 512) splits
// 0/256/256 at three devices, while Q8_0's 32-element blocks split 128/128/256.  So this decides from the
// model's own geometry AND the quant's block size -- never a model list -- and the predicate is
// deliberately narrow:
//   * host-resident experts only.  The SAME zero share exists in the all-VRAM 3-device arm (130.9 t/s) and
//     in every 3-device `-sm tensor` arm the delivery validates (all Q8_0), so a placement-blind rule would
//     refuse a configuration that measures healthy;
//   * an explicit `--tensor-split` zero share is a placement choice, not a defect -- skip it;
//   * `GGML_TENSOR_SPLIT_ALLOW_DEGENERATE=1` is the escape hatch (an explicit "I know what this shape is"
//     for a measurement, not a default).
// The failure mode it prevents is a silent 5x decode cliff, so a WARN would not be enough (TODO #135 asks
// for vLLM-style TP validation).
void llama_model::check_host_expert_split_shares() const {
    static const bool allow_degenerate = [] {
        const char * e = getenv("GGML_TENSOR_SPLIT_ALLOW_DEGENERATE");
        return e != nullptr && atoi(e) != 0;
    }();
    if (allow_degenerate) {
        return;
    }
    const size_t n_devs = get_split_state_ud.n_devices;
    if (n_devs < 2 || n_devs > GGML_BACKEND_META_MAX_DEVICES || get_split_state_ud.model == nullptr) {
        return;
    }
    // An explicit 0 share means the user chose that placement (e.g. `--tensor-split 1,0,1`); do not refuse it.
    // An all-zero vector is "no explicit split" (the proportional default), not an explicit choice.
    const float * ts = tensor_split();
    if (ts != nullptr) {
        float ts_sum = 0.0f;
        for (size_t d = 0; d < n_devs; d++) {
            ts_sum += ts[d];
        }
        if (ts_sum > 0.0f) {
            for (size_t d = 0; d < n_devs; d++) {
                if (ts[d] == 0.0f) {
                    return;
                }
            }
        }
    }
    std::string worst;
    size_t n_bad = 0;
    size_t n_seen = 0;
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        ggml_context * c = ctx.get();
        for (ggml_tensor * t = ggml_get_first_tensor(c); t != nullptr; t = ggml_get_next_tensor(c, t)) {
            if (t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
                continue;
            }
            if (ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                continue;
            }
            if (std::string(t->name).find("exps") == std::string::npos) {
                continue;
            }
            const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(t, const_cast<void *>(static_cast<const void *>(&get_split_state_ud)));
            if (ss.axis < 0 || ss.axis >= GGML_MAX_DIMS || ss.n_segments == 0) {
                continue; // mirrored (or partial) -- not a split-axis table
            }
            n_seen++;
            std::string zero_at;
            for (size_t d = 0; d < n_devs; d++) {
                int64_t extent = 0;
                for (uint32_t s = 0; s < ss.n_segments; s++) {
                    extent += ss.ne[s*n_devs + d] * ss.nr[s];
                }
                if (extent == 0) {
                    zero_at += zero_at.empty() ? std::to_string(d) : ("," + std::to_string(d));
                }
            }
            if (!zero_at.empty()) {
                n_bad++;
                if (worst.empty()) {
                    worst = format("%s (axis %d: %lld columns over %zu devices, granularity <= %lld) -> device %s holds 0",
                            t->name, (int) ss.axis, (long long) t->ne[ss.axis], n_devs,
                            (long long) std::lcm((int64_t) ggml_blck_size(t->type), (int64_t) 128), zero_at.c_str());
                }
            }
        }
    }
    if (n_bad > 0) {
        throw std::runtime_error(format(
                "-sm tensor: %zu of %zu host-resident expert tables get a ZERO per-device share of their split "
                "axis (first: %s).  This split cannot work: the host-expert path degenerates (measured 20.5 t/s "
                "decode against 109.7 at two devices on such a shape).  Use -sm layer, fewer devices, or a quant "
                "whose block size leaves every device a share; GGML_TENSOR_SPLIT_ALLOW_DEGENERATE=1 overrides.",
                n_bad, n_seen, worst.c_str()));
    }
}

std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name) {
    std::vector<ggml_tensor *> res;
    for (const auto & [tname, tensor] : model->tensors_by_name) {
        if (tname == name) { res.push_back(tensor); }
    }

    return res;
}

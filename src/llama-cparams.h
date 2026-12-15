#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams;

// State of a DFly2 draft context. Only the active sequences are packed into the draft graph.
struct llama_dfly_inputs {
    struct row {
        std::vector<float> hidden;               // normalized target hidden state of the last accepted token
        std::vector<std::vector<int32_t>> cells; // per draft layer, the target KV cells that the block attends to
    };

    // set once, when the draft attaches to its target
    const llama_cparams * cparams_tgt = nullptr; // rotation settings of the target layers
    std::vector<ggml_tensor *> keys;             // per draft layer, the MLA K rows of its target layer
    std::vector<ggml_tensor *> k_rot;            // per draft layer, the rotation of these rows in a quantized cache, or nullptr

    int32_t n_draft = 0; // proposals per block
    std::vector<row> rows;
};

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     n_rs_seq_draft_cap = false; // the rollback window is a hard draft cap (NemoChonk under tensor split: llama_n_rs_seq_draft_cap)
    bool     rs_replay;       // rollback replays the kept pending tokens (one state plane; n_rs_seq + 1 per seq)
                              // (off by default in this delivery: D102 option 1 keeps the snapshot engine live,
                              //  the replay engine is reachable through LLAMA_RS_REPLAY=1, TODO #401)
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    int32_t  mtp_draft_vocab = 0; // MTP draft vocabulary subset in use by this context (0 = full vocabulary)

    // The delivery's KV-placement options, from `llama_context_params` (first-class since r246, default OFF
    // since r247):
    //   spec_draft_kv_window  the MTP draft cache's TRUNCATING window (-1 = auto, 0 = off, N = N cells)
    //   kv_region_pool        the attendance pool: 0 = off, non-zero = on (size is derived, not a knob)
    //   kv_resident_cells     the LOSSLESS resident window: -1 = auto (fit), 0 = off, N = N cells
    int32_t  spec_draft_kv_window = 0;
    int32_t  kv_region_pool       = 0;
    int32_t  kv_resident_cells    = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_input_dev;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool kq_mask_derived;      // V3: derive the kq mask in the FA kernel instead of materializing it
    bool auto_kq_mask_derived; // the derived kq mask still has to be confirmed by the backend probe
    bool kq_mask_pos_2d;       // the caller can submit 2-D (M-RoPE) positions (a multimodal projector)
    int  kq_mask_packed_reserve; // LLAMA_KQ_MASK_PACKED_RESERVE: -1 auto, 0 never, 1 always (issue #238)
    bool fused_lid;          // use fused lightning indexer
    bool auto_flid;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_conv_2d_dw;   // use the direct depthwise conv instead of im2col + mul_mat
    bool auto_fcdw;
    bool fused_out_prod;     // weighted sums as an outer product instead of a transposed copy and mul_mat
    bool auto_fop;
    bool fused_kv_rows;      // flash attention over K/V row lists (ggml_flash_attn_ext_rows): per-sequence cells of a unified cache, k-pool selections
    bool auto_fkvr;
    bool fused_hc_mix;       // use the fused hyper-connection mixer (qwen4exp decode)
    bool fused_hc_combine;   // use the fused hyper-connection combine (qwen4exp decode)
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    ggml_type act_type_req;  // activation type requested by the user
    ggml_type act_type;      // activation type of the graph: act_type_req if the checks pass, else F32, see resolve_act_type()
    bool drop_compute_buffers; // release the wide-prefill compute layout at the prefill->decode transition

    ggml_type type_k;          // KV cache types, as handed to the memory module (the qwen4exp
    ggml_type type_v;          // QSA arm selection needs to know what the sparse kernel can read)
    bool pipeline_parallel;
    bool two_lane_prefill = false; // requested via --two-lane-prefill / -tlp (default off); resolved into prefill_lanes in sched_reserve()
    bool bimodal = false; // requested via --bimodal on (default off); complete-layer prefill arena
    int32_t prefill_lanes = 1; // resolved lane count: 1, or 2 with two-lane prefill on an eligible layout
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;
    size_t moe_cache_host_size;

    std::string kv_offload_dir; // K/V of the sparse attention layers in a mapped file in this dir, empty = off

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev;  // write enabled layer inputs to a device buffer instead of host
    bool embeddings_layer_inp_attn; // extract the input of the layer's attention instead of the layer input
    bool embeddings_nextn_dev;      // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;
    std::vector<int32_t> dfly_layers;   // sorted layers whose selected KV cells an attached DFly2 draft reads
    llama_dfly_inputs * dfly = nullptr; // owned by the DFly2 draft context

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};

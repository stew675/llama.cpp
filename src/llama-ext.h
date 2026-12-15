#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

// One request per active sequence. pos is the position of the anchor after rollback.
struct llama_dfly_request {
    llama_seq_id seq_id;
    llama_token  anchor;
    llama_pos    pos;
    std::vector<llama_token> tokens;
    std::vector<float> confidence;
};

LLAMA_API bool llama_dfly_draft(llama_context * ctx, std::vector<llama_dfly_request> & requests, int32_t n_draft);

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// TODO: remove this soon when mtmd moves into libllama
// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a llama_batch_ext_add() error code or -4 (allocation failed)
LLAMA_API int32_t llama_batch_ext_add_embd_tensor(
        llama_batch_ext * batch,
        llama_seq_id seq_id,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// MTP draft-vocabulary auto resolution / fit estimate (block 0012; --spec-draft-mtp-vocab auto).
// n_devices is the physical split count (llama_model_n_devices_split), not devices.size() (which is
// 1 for the Meta wrapper of a tensor split).
LLAMA_API int32_t llama_model_n_devices_split(const struct llama_model * model);

// true for an RDNA4 device, or a Meta device that holds one (device-table helper)
bool llama_hint_device_rdna4(ggml_backend_dev_t dev);
LLAMA_API void llama_model_mtp_draft_vocab_estimate(
        const struct llama_model * model,
        int32_t requested_n,          // 0 off, >0 explicit N, -1 auto
        int32_t n_devices,
        bool shared_target_head,
        int32_t * n_resolved,
        int32_t * n_sel,
        size_t * per_device_bytes,
        size_t * total_bytes);

// true when the context's rollback window is also a hard draft cap (today only NemoChonk under tensor split):
// drafts longer than llama_n_rs_seq() would take the checkpoint path, which is not exact for NemoChonk, so the
// server caps every draft (including ngram-mod) at llama_n_rs_seq() when this is true.
LLAMA_API bool llama_n_rs_seq_draft_cap(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

// Tokenize a text with the given byte spans [first, second) kept as ordinary text: no special token is matched inside
// a span, whether or not parse_special is set (a match that overlaps a span is not a match), and everything outside
// the spans is tokenized exactly as llama_tokenize() would tokenize it.  Spans may not overlap each other.
LLAMA_API std::vector<llama_token> llama_tokenize_text_spans(
        const struct llama_vocab * vocab,
                    const std::string & text,
                               bool   add_special,
                               bool   parse_special,
         const std::vector<std::pair<size_t, size_t>> & text_only);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    size_t moe_host_experts = 0; // see llama_model_moe_cache_host_experts_size (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// wip/kv-residency (TODO #300): does this model's attention KV carry the sparse INDEXER geometry the
// ATTENDANCE POOL resolves through (one indexer block per page -- a qwen4exp/glm5-next trunk)?  A trunk
// without it has nothing the pool could serve, so every cache declines the request and `--fit` must not
// advertise the placement (it would be a wall of advice about a no-op).  Model-level predicate only; the
// cache ALSO checks its own shape, the resident window and the device (see `kv_pool_shared_pool_device`).
LLAMA_API bool llama_model_has_kv_indexer(const struct llama_model * model);

// Number of weight layers for device placement, including NextN and excluding extra KV slots.
LLAMA_API uint32_t llama_model_n_layer_offload(const struct llama_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

// wip/fit-slab-accounting (Phase 1): enumerate the REAL devices that own host-resident MoE expert
// weights (the `moe_host_expert_bytes` map).  Under `-sm tensor` the model's device list is the
// scheduler's Meta wrapper, so `llama_model_moe_host_expert_bytes()` sees 0 on every device; `--fit`
// needs the per-real-device bytes to reserve the expert-cache arena and the slab headroom.
LLAMA_API int32_t llama_model_moe_host_expert_dev_count(const struct llama_model * model);

// Fill *dev/*bytes with the i-th host-expert device (map iteration order).  Returns false when i is out
// of range.  Either out pointer may be null.
LLAMA_API bool llama_model_moe_host_expert_dev(const struct llama_model * model, int32_t i,
                                               ggml_backend_dev_t * dev, size_t * bytes);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// bytes of the host experts that a MoE cache of the model would cache: those of the layers that keep all of their experts in CPU memory
// and are assigned to a GPU, once for layers that share their experts, with their scales
LLAMA_API size_t llama_model_moe_cache_host_experts_size(const struct llama_model * model);

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

struct llama_test_moe_cache_host_info {
    int64_t n_slots;       // slots of the host tier, 0 if none
    size_t  device_misses; // experts uploaded by the lookups on the host
    size_t  hits;          // of those, served by the host tier
    size_t  misses;        // of those, read into the host tier
    size_t  fallback;      // of those, read without the host tier
    size_t  large_hits;    // expert tensors that large batches uploaded from the host tier
    size_t  large_misses;  // and from the model files
};

LLAMA_API llama_test_moe_cache_host_info llama_test_get_moe_cache_host_info(const struct llama_context * ctx);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// wip/kv-residency (TODO #118) B-A: the attendance pool's footprint -- `vram` is the compact device pool and
// `ram` the pinned host mirror that holds the authoritative copy of the whole context (both 0 when off).
// `--fit` uses it to report the split and to know the KV's VRAM does NOT grow with `-c` in this mode.
LLAMA_API void llama_get_kv_pool_bytes(const struct llama_context * ctx, size_t * vram, size_t * ram);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// Parking (unified KV cache).  park = true moves the cells of an idle sequence to the top of the attention cache(s) of
// mem: the sequences that are decoded keep the low cells, and attend over the same range at the same cell indices as
// in a cache that holds nothing else, so their results no longer depend on what is parked.  park = false moves a
// parked sequence back to the lowest free cells.  Returns false, changing nothing, when the move is not possible
// (a split cache, shared or fragmented cells, no room); a memory without an attention cache returns true.  The K/V data
// are copied on the device, so synchronize the context first.  A memory whose second cache mirrors the attention cells
// (the qwen4exp/glm5-next indexer) moves both, or neither.
LLAMA_API bool llama_memory_seq_park(llama_memory_t mem, llama_seq_id seq_id, bool park);

// Whether the attention cache(s) of mem support parking at all (see llama_memory_seq_park): a unified cache whose cells
// no other cache shares, with V not transposed and no sliding window, plus, for a memory whose second cache mirrors the
// attention cells, that cache as well.  A memory without an attention cache: true.
LLAMA_API bool llama_memory_can_park(llama_memory_t mem);

// Compaction (unified KV cache): move the cells of a sequence into the low cells [0, n) in position order,
// preserving every (position, value) pair.  This is the layout a request gets when it runs alone from an
// empty cache, so a request that runs alone after a concurrent one sees the same cell indices again.
// Returns false, changing nothing, when the move is not possible (a split cache, shared cells, no room).
LLAMA_API bool llama_memory_seq_compact(llama_memory_t mem, llama_seq_id seq_id);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// Unmasked nextn rows of `seq_id` at positions < `pos` are not needed by the caller: a ubatch whose every row is
// such a row skips the device->host copy of the nextn embeddings (and the readback wait).  Those host rows then hold
// stale data.  0 (the default) = every row is needed.  Used by the MTP prompt-tail ingest (LLAMA_MTP_INGEST_TAIL);
// the skip it enables is a bisect kill-switch away (LLAMA_MTP_TAIL_READBACK=0 reads every row again).
LLAMA_API void llama_set_embeddings_nextn_from(struct llama_context * ctx, llama_seq_id seq_id, llama_pos pos);

// Device-resident 2-slot ping-pong buffer for MTP draft hidden state rows (M4-D).
// Avoids synchronous D2H + H2D round-trips of h_nextn between consecutive draft steps.
LLAMA_API bool llama_mtp_draft_dev_h_init(struct llama_context * ctx, bool enable);
LLAMA_API bool llama_mtp_draft_dev_h_same_device(const struct llama_context * ctx_dft, const struct llama_context * ctx_tgt);
LLAMA_API bool llama_mtp_draft_dev_h_set_rows(struct llama_context * ctx, int64_t row0, int64_t n_rows, const float * data);
LLAMA_API bool llama_mtp_draft_dev_h_set_mode(struct llama_context * ctx, bool active, int32_t write_slot);

// Exact 0-ULP greedy device argmax + WDDM-flushed mapped-memory poll for MTP draft steps
// (MTP-CHAIN Phase 1). Active only when p_min <= 0.0f; bypasses top_k_radix_cuda on single-row greedy steps.
LLAMA_API bool llama_mtp_dev_greedy_init(struct llama_context * ctx, bool enable);
LLAMA_API bool llama_mtp_dev_greedy_set_mode(struct llama_context * ctx, bool active);
LLAMA_API bool llama_mtp_dev_greedy_poll(struct llama_context * ctx, int32_t * out_id, float * out_p_top1);
LLAMA_API bool llama_mtp_dev_greedy_fallback_topk(struct llama_context * ctx, int32_t row, int32_t k, llama_token * out_id, float * out_p_top1);
// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// The row width of the embeddings the context last extracted (`llama_get_embeddings` / `_ith` / `_seq`), i.e. the
// width of the graph's embedding TENSOR.  It is `llama_model_n_embd_out()` for every model whose graph embeds at
// the output width; it is NARROWER on a model that declares its output width for its wide nextn hidden instead
// (qwen4exp / deepseek4: `hc_mult x n_embd`, 10 240 vs 2 560) -- the two differ, and a reader that sized a row by
// `n_embd_out()` over-read the packed rows (an abort at >1 output token, TODO #394).  0 before any extraction.
LLAMA_API uint32_t llama_get_embeddings_n_embd(const struct llama_context * ctx);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// max number of spans pooled in one batch
#define LLAMA_MAX_POOL_SPANS 64

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

// LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);
LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

// Set whether the context outputs the input embeddings of a specific layer
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

// Write the enabled layer inputs to a device buffer [n_layer_inp*n_embd, n_batch] instead of host memory.
// Row r holds the token at batch index r, layers in ascending layer id order.
LLAMA_API void llama_set_embeddings_layer_inp_dev(struct llama_context * ctx, bool value);

// Whether decode accepts entries added with llama_batch_ext_add_embd_row()
// (needs a DFlash/DSpark decoder context whose ctx_other has a layer input device buffer).
LLAMA_API bool llama_supports_embd_row(const struct llama_context * ctx);

// Add an entry whose embedding is row `row` of the layer input device buffer of ctx_other.
// All entries of the batch must be of this kind. Positions are set with llama_batch_ext_set_pos(), n_pos_per_embd of them.
// Returns the batch index (>= 0), or the llama_batch_ext_add() error codes.
LLAMA_API int32_t llama_batch_ext_add_embd_row(struct llama_batch_ext * batch, llama_seq_id seq_id, int32_t row);
LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

//
// model/context data extraction
//

// number of layers that attend over a sliding window of llama_model_n_swa() positions
//
// (D8: upstream's `llama : prune (#30565)` promoted the other three declarations this block appended --
// llama_model_dflash_selector_top_k(), llama_model_target_layer_ids() and its _n() -- into include/llama.h's
// "NextN / speculative draft model queries" section, so only the missing one is re-added here.  No duplicate.)
LLAMA_API int32_t llama_model_n_layer_swa(const struct llama_model * model);
// layers whose input embeddings contexts created from this model extract from the start (as if
// llama_set_embeddings_layer_inp(ctx, lid, true) had been called before the context's first graph reserve).
// For a target whose draft will turn the extraction on (DFlash): the compute buffers are then sized for it once,
// instead of being freed and allocated again, larger, at the first decode after the draft attaches.
LLAMA_API void llama_model_set_embeddings_layer_inp_preset(struct llama_model * model, const int32_t * lids, uint32_t n);
// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);

//
// The windowed KV cache.
//
// `--kv-window N` keeps the newest N cells of the KV in VRAM and puts everything older in pinned system RAM;
// `--kv-window auto` leaves the number to `--fit`, which sizes it against the device memory it has left after
// the expert arena's reserve and the pinned-RAM ceiling on the spill.  Off (the default, since r247) = no
// window: the KV takes the plain device buffer and the run is byte-identical to a build without this feature,
// including its OOM.  The legacy `LLAMA_KV_RESIDENT_CELLS` env var is honoured as the option's alias.
//
// Is the KV region provider available (a device that offers VMM, and `LLAMA_KV_REGION=0` not given)?
LLAMA_API bool llama_kv_region_is_enabled(void);

// The window the cache would use: 0 = none, UINT32_MAX = `auto` (fit decides), else the cell count.
// Precedence: the fit's decision, then the `--kv-window` request (a library consumer sets it through
// `llama_context_params.kv_resident_cells`), then the deprecated `LLAMA_KV_RESIDENT_CELLS` env alias.
LLAMA_API uint32_t llama_kv_region_resident_cells_requested(void);

// The `--kv-window` REQUEST in cells: 0 = nothing asked, -1 = `auto` (fit decides), N = N cells.  Set from
// `llama_context_params.kv_resident_cells` at context creation and by `common_params_fit` before any context
// exists; the fit's own DECISION still goes through `llama_kv_region_set_resident_cells`.
LLAMA_API void llama_kv_region_set_window_request(int32_t req);

// For `--fit`'s measurement context only: take a region buffer even with no window, so the fit can identify
// the KV's bytes.  No batch ever runs on such a context.
LLAMA_API void llama_kv_region_set_probe(bool on);

// Hand a window (in cells) down to every context created afterwards; 0 clears it.  `common_params_fit` calls
// this before the real contexts exist.  One W covers every cache in the process (the A2 rule).
LLAMA_API void llama_kv_region_set_resident_cells(uint32_t cells);

//
// The speculative draft's KV window (the MTP drafter's ring).
//
// The MTP draft context carries a KV cache of its own, sized `-c` cells, although the drafter only ever reads
// its recent prefix (measured: 256 MiB of a 27B at `-c 65536`, 1 GiB at `-c 262144` -- one draft layer).
// `--spec-draft-kv-window` makes it a sliding window instead, which is an APPROXIMATION the target verifies
// (a wrong draft is a slower run, never a wrong answer).  `req` is the request as `llama_context_params`
// carries it:
//
//   `0` (DEFAULT, r247)   no window: a full `-c` draft cache, byte-identical to a pre-window build.  The
//                         default because a window the request outgrows costs decode: measured -9.7 % of MTP
//                         decode on a `-sm tensor` split at ~105k tokens (65 536-cell `auto` window against
//                         off), through BOTH a lower draft acceptance (0.500 -> 0.453) and a per-step cost
//                         past the ring wrap that grows with the window (`benchmarks/mtp-draft-window-depth.md`)
//   `auto` (-1)           THE CAP OR NOTHING: 65536 cells -- or no window at all when 65536 would not leave a
//                         batch of room below every sequence's own context.  Every cell below the cap that the
//                         window masks is a decode cost once the request is deeper than it, so a window that
//                         has to be smaller than the cap is declined instead of granted (issue #293)
//   `N`                   N cells per sequence (floored at one ubatch, and declined where it would not fit)
//
// `auto` and `N` are a conscious opt-in: they are a fittability feature (the freed VRAM reaches the expert
// arena), and the cost above is the documented price of using one past its depth.
//
// Returns the PER-SEQUENCE window in cells, or 0 for "no window" (nothing to save at this context, or
// disabled).  MTP only: a DFlash2/`-md` draft keeps its own `-c` cache.  This is the policy; the cache's cell
// count comes from `llama_spec_draft_kv_cells()` below.
LLAMA_API uint32_t llama_spec_draft_window_cells(uint32_t n_ctx_seq, uint32_t n_ubatch, int32_t req);

// The draft cache's geometry for that window, as the cache has to actually allocate it: writes the window the
// cache will use to `win_out` (0 = no window, i.e. the full `-c` cache with `n_swa` 0) and returns its cell
// count, 0 meaning "no window".
//
// The window is PER SEQUENCE, so a UNIFIED cache -- which holds every sequence in ONE stream -- must be sized
// per sequence: `(win + one batch) x n_seq_max`, capped at the context.  Sizing it as `win + n_ubatch` while
// several sequences share it is the r193 defect (issue #264): once the first sequence filled the window no
// cell was left for a second sequence's batch, `find_slot` had no contiguous run to place it in and the server
// answered `decode() failed: failed to process speculative batch` on that slot for every request.  A
// per-stream cache (no `--kv-unified`) already sizes each stream separately, so its shape is unchanged.
//
// The window is lowered when `win` per sequence does not fit the context, and declined when what is left
// cannot hold one batch: the window is a VRAM saving, never a reason a batch cannot be placed.
LLAMA_API uint32_t llama_spec_draft_kv_cells(uint32_t n_ctx_seq, uint32_t n_ubatch, uint32_t n_seq_max,
                                             bool kv_unified, int32_t req, uint32_t * win_out);

// Did `--fit` hand a decision down?  Writes it to `cells` (0 = it decided no window is needed) and returns
// true, so a cache can tell "the fit decided the KV stays fully resident" from "nobody sized `auto`".
LLAMA_API bool llama_kv_region_resident_cells_decided(uint32_t * cells);

//
// wip/host-expert-coverage step 3: the RESOLVED host-expert pool verdict, for the server's /props field.
// `state` is MIRROR / NEAR-MIRROR / COMPLEMENT (a host pool was laid out at that coverage) or NONE (no
// host pool was built); `fill_mode` names the effective fill transport (buffered page-cache arm or
// O_DIRECT).  Returns true when a device answered; the server renders NONE when no answer exists.
//
struct llama_host_expert_verdict {
    std::string state;
    std::string fill_mode;
    int    slots        = 0;
    int    n_experts    = 0;
    double coverage_pct = 0.0;
};

LLAMA_API bool llama_model_host_expert_verdict(const struct llama_model * model,
                                               struct llama_host_expert_verdict * out);

// wip/slab-draft-aux-reserve: the MoE expert cache preflight whose slab aux reserve is AUTHORITATIVE --
// the target+draft CONTEXT reserve derived by `common` (weights are already resident before the slab),
// not the flat weights-inclusive model-load default.  Once this has run, a later model-load preflight
// (the separate draft model's own load) must not overwrite the slab's reserve.
LLAMA_API void llama_model_moe_cache_preflight_derived(const struct llama_model * model, size_t aux_reserve_bytes);

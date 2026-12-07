// `llama_context`'s DERIVED kq mask -- block 05's attention-shape work: which KV caches a batch's mask can be
// derived from, and whether the packed fallback is still reachable.
//
// (patch-restructure T5 moved it out of `src/llama-context.cpp`; T7 split it out of
// `src/llama-context-seams.cpp`, where it sat next to block 09's second scheduler, so that block 05's patch
// carries its own code.)  Moved VERBATIM -- no behaviour changed.
//
// Gate: `scripts/gate-prefill-logits.sh` (the mask path is prefill code) plus the same-seed text arms.

#include "llama-context.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"

#include <vector>

// the attention KV caches that decide the derived kq mask: the cache itself, the attention part of a hybrid memory,
// or both caches of an iSWA memory; empty for any other memory (which then keeps the packed reserve).  Resolved once:
// `memory` is immutable for the lifetime of the context, and decode() asks this on every batch until a latch fires.
const std::vector<llama_kv_cache *> & llama_context::kq_mask_kvs() const {
    if (memory && !kq_mask_kvs_done) {
        kq_mask_kvs_store.clear();

        if (auto * kv = dynamic_cast<llama_kv_cache *>(memory.get())) {
            kq_mask_kvs_store = { kv };
        } else if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
            kq_mask_kvs_store = { hybrid->get_mem_attn() };
        } else if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(memory.get())) {
            kq_mask_kvs_store = { iswa->get_base(), iswa->get_swa() };
        }

        kq_mask_kvs_done = true;
    }

    return kq_mask_kvs_store;
}

bool llama_context::kq_mask_packed_reachable() const {
    // issue #238: an explicit LLAMA_KQ_MASK_PACKED_RESERVE=1 restores the pre-r160 worst-case reserve for
    // every model (an A/B arm and a safety valve, not a policy)
    if (cparams.kq_mask_packed_reserve > 0) {
        return true;
    }

    // several sequences in one batch: on a single-stream cache they derive their mask too (each in its own position
    // range, llama_kv_cache::kq_mask_derivable_seqs); a batch they cannot serve latches `kq_mask_multiseq_seen` in
    // decode() and re-reserves once.  Without the multi-sequence form (LLAMA_KQ_MASK_DERIVED_MULTISEQ=0, or a memory
    // it does not cover) such batches take the packed mask.
    const bool multi_enabled = cparams.kv_unified
            ? llama_kv_cache::kq_mask_derived_multiseq_enabled()
            : llama_kv_cache::kq_mask_derived_multistream_enabled();
    const bool multiseq_packed = cparams.n_seq_max > 1 &&
            (kq_mask_multiseq_seen || !cparams.kq_mask_derived || kq_mask_kvs().empty() ||
             !multi_enabled);

    if (model.hparams.n_pos_per_embd() > 1) {
        // 2-D (M-RoPE) positions.  Only a caller that can submit them (a multimodal projector) needs the
        // packed mask reserved up front; a 2-D batch that arrives on a context which did not declare it
        // latches `kq_mask_pos_2d_seen` and re-reserves once (see decode()).  A text-only context keeps
        // the derived layout, which every M-RoPE text batch satisfies (kq_mask_derivable() accepts
        // degenerate positions, and qwen35/qwen3.8 are IMROPE even for text).
        if (cparams.kq_mask_packed_reserve == 0) {
            return false;
        }
        return cparams.kq_mask_pos_2d || kq_mask_pos_2d_seen || multiseq_packed;
    }

    if (multiseq_packed) {
        return true;
    }

    return model.hparams.use_alibi;
}

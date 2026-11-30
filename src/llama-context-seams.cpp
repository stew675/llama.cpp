// `llama_context`'s scheduling seam (patch-restructure T5: moved VERBATIM out of `src/llama-context.cpp`):
//
//   sched_alt_select / sched_alt_for  block 09's second scheduler -- the one the host-resident MoE offload runs on
//                                     (`-ncmoe`/`-lme`), switched per ubatch by `process_ubatch`
//   verify_batch_width                the speculative verify width (block 12's n_rs_seq + 1, band-limited)
//
// T7 split the DERIVED kq mask (block 05's `kq_mask_kvs`/`kq_mask_packed_reachable`) out into
// `src/llama-context-mask.cpp`, so each block's patch carries only its own code.  `verify_batch_width` stays
// here as block 12's: it is a member of the same class and a later block amends this file.
//
// No behaviour changed.  Gates: the three text arms (the alt scheduler is visible in the MoE arms) and,
// through block 12, `gate-spec-width-band.sh`.

#include <algorithm>
#include "llama-context.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-kv-cache-iswa.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"
#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <emmintrin.h>

void llama_context::sched_alt_select(bool alt) {
    // Bind the Meta view slot BEFORE the "already in this state" early return.  The slot is `thread_local`, and a
    // thread that runs two contexts (a target and its MTP draft head) has last bound whichever context built a
    // graph most recently, so "the requested state is already the current state" says nothing about the SLOT.
    // Without this rebind the context's graph is built AND allocated under the other context's view containers,
    // and the Meta backend's pointer-keyed view lookup resolves a recycled address to the other graph's
    // per-device tensors: silently the wrong device pointers (issue #430), or a null tensor for a buffer the two
    // share (`GGML_ASSERT` in ggml_backend_tensor_set_async, `INVARIANTS.md` r806).  A thread-local int store.
    meta_bind_view_slot(alt);
    if (alt == sched_alt_in_use) {
        return;
    }
    if (alt && !sched_alt) {
        ggml_backend_sched_ptr sched_main = std::move(sched);
        sched_new({
            /*.max_nodes  =*/ (size_t) gf_res_reserve->get_max_nodes(),
            /*.parallel   =*/ cparams.pipeline_parallel,
            /*.op_offload =*/ cparams.op_offload,
        });
        sched_alt = std::move(sched);
        sched     = std::move(sched_main);
    }
    std::swap(sched, sched_alt);
    std::swap(gf_res_prev_active, gf_res_prev_active_alt);
    sched_alt_in_use = alt;
}

bool llama_context::sched_alt_for(const llama_ubatch & ubatch) const {
    if (cparams.ctx_other == nullptr) {
        return false;
    }

    // read once: this runs for every ubatch; getenv() is expensive on Windows
    static const bool draft_sched2 = [] {
        const char * e = getenv("LLAMA_DRAFT_SCHED2");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!draft_sched2) {
        return false;
    }

    if (model.arch == LLM_ARCH_DFLASH) {
        // A DFlash/DFlash2 draft context alternates two graphs and NEITHER marks outputs: the KV injection
        // (host feature rows, or the device-buffer injection whose batch carries target rows), and the noise-block
        // draft step, whose result is read from h_nextn (the selector lattice) instead of the logits.  So
        // `n_outputs` cannot tell them apart -- the batch kind can: the injection is the one that carries the
        // target features.  Without this split both graphs share one scheduler and one `gf_res_prev` slot, the
        // draft context rebuilds and re-allocates both of them on every verify step and never reuses a graph
        // (issue #208).  MTP keeps `n_outputs`: its ingest is a token batch without outputs and its step graph
        // is the one with outputs, so the batch kind would merge the two graphs instead of separating them.
        return ubatch.embd == nullptr && ubatch.embd_row == nullptr;
    }

    return n_outputs > 0;
}

uint32_t llama_context::verify_batch_width() const {
    // TODO #96: see the declaration.  The band is queried live (not cached) on purpose: it is 0 once the
    // slab declines or the arena is released, and the reserve probes below run after the first compute
    // buffer (i.e. after that decision), so the answer here is the one the run will really issue.
    // the rollback bound: one state plane plus the pending columns of the last ubatch, i.e. n_rs_seq + 1
    // per-seq tokens (the delivery's replay engine, TODO #401; the snapshot engine's separate `n_rs_batch`
    // bound is gone with it)
    const uint32_t n_rollback = cparams.n_rs_seq + 1;
    const int band = llama_model_moe_cache_band(&model);
    if (band > 1 && (uint32_t) band < n_rollback) {
        return (uint32_t) band;
    }
    return n_rollback;
}

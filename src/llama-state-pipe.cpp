// `llama_context`'s state PIPELINE -- the staged save/restore transport: the staging buffers, the per-device
// events and the backend a tensor's bytes are copied through (patch-restructure T5: moved VERBATIM out of
// `src/llama-context.cpp`).  Upstream's `state_get_size`/`state_get_data`/`state_set_data` keep their
// definitions there and call in here; the whole pipe is a `llama_context` member, so the move costs no
// interface beyond whatever the compiler names.
//
// No behaviour changed.  See `patches/README.md` block 12 and `MANIFESTS.md` gate `gate-state-pipe.sh`.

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

uint8_t * llama_context::state_stage(size_t size) {
    if (buf_state_stage == nullptr || ggml_backend_buffer_get_size(buf_state_stage.get()) < size) {
        buf_state_stage.reset();
        // the pinned type of the output device (the first simple device of a meta device), as for the outputs
        // Fold (r96, PR #189): retained after the save (see the note above `llama_state_async_enabled`); it only
        // ever grows, so a small save after a large one keeps the large allocation.
        auto * dev = model.dev_output();
        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (buft == nullptr && dev != nullptr && ggml_backend_dev_is_meta(dev) && ggml_backend_meta_dev_n_devs(dev) > 0) {
            buft = ggml_backend_dev_host_buffer_type(ggml_backend_meta_dev_simple_dev(dev, 0));
        }
        if (buft == nullptr) {
            return nullptr;
        }
        const size_t gran = 16u << 20;
        buf_state_stage.reset(ggml_backend_buft_alloc_buffer(buft, (size + gran - 1) / gran * gran));
        if (buf_state_stage == nullptr) {
            return nullptr;
        }
        // census (LLAMA_STATE_TIMING): WHICH allocation the batched state copy reads into.  Every device's pinned
        // host buffer type is named the same (`ROCm_Host`), so the DEVICE is the load-bearing field: under `-sm
        // tensor` this names simple device 0, i.e. one device's allocation read by all of them -- the destination
        // shape r379-wip measured at 313 ms of enqueue, and what wip/state-stage-per-device/ replaces with one
        // region per device (so this line is also how the new path proves it ran).
        static const bool st_timing_stage = getenv("LLAMA_STATE_TIMING") != nullptr;
        if (st_timing_stage) {
            ggml_backend_dev_t sdev = ggml_backend_buft_get_device(buft);
            LLAMA_LOG_INFO("state stage: dest %s on %s, %.1f MiB (%.1f MiB requested), grow-only\n",
                    ggml_backend_buffer_name(buf_state_stage.get()), sdev != nullptr ? ggml_backend_dev_name(sdev) : "?",
                    ggml_backend_buffer_get_size(buf_state_stage.get()) / 1048576.0, size / 1048576.0);
        }
    }
    return (uint8_t *) ggml_backend_buffer_get_base(buf_state_stage.get());
}

// wip/state-stage-per-device: the destination of a batched state copy as one PACKED pinned region per simple device
// of a `-sm tensor` split (see llama-context.h).  One sentence of why: a device's slice of a state row is strided
// only because the destination is ONE device's allocation at that allocation's row pitch, and the split plan
// (`ggml_backend_buffer_get_tensor_split_plan`) describes exactly which runs belong to which device, so sizing the
// per-device regions is a sum over that plan and nothing here has to know the split geometry itself.
//
// Step 2 allocates and sizes the set from the plan and leaves every copy where it is; the census line reports each
// region's need and its grown (16 MiB-rounded, grow-only) capacity, which is the one cost this step introduces.  The
// cap is unchanged and stays a TOTAL: the per-device needs add up to the flush's own size by construction (a plan
// tiles its window, tests/test-backend-meta-plan.cpp), so `llama_state_async_enabled(total)` still bounds the sum,
// and a plan that did not add up is a decline rather than a silently over-pinned set.
size_t llama_context::state_stage_dev_count() const {
    const ggml_backend_dev_t dev = model.dev_output();
    if (dev == nullptr || !ggml_backend_dev_is_meta(dev)) {
        return 1;
    }
    return ggml_backend_meta_dev_n_devs(dev);
}

// ON by default (step 7): the campaign's gates read 0.37x the synchronous arm with it on and 1.58x with it off, the
// restored text is byte-identical to the synchronous arm cycle by cycle on every arm, and the single-region path is
// kept as the kill switch's fallback (`LLAMA_STATE_STAGE_PER_DEVICE=0`) until one release has run it on -- AGENTS.md's
// default-on policy: a beneficial, gated feature ships ON and the variable exists only to turn it off.
bool llama_context::state_stage_dev_on() const {
    static const bool on = [] { const char * e = getenv("LLAMA_STATE_STAGE_PER_DEVICE"); return e == nullptr || atoi(e) != 0; }();
    return on && state_stage_dev_count() > 1;
}

uint8_t * llama_context::state_stage_dev(size_t j, size_t size) {
    const ggml_backend_dev_t dev = model.dev_output();
    if (dev == nullptr || !ggml_backend_dev_is_meta(dev) || j >= ggml_backend_meta_dev_n_devs(dev)) {
        return nullptr;
    }
    const size_t n_dev = state_stage_dev_count();
    if (buf_state_stage_dev.size() < n_dev) {
        buf_state_stage_dev.resize(n_dev);
    }
    ggml_backend_buffer_ptr & buf = buf_state_stage_dev[j];
    if (buf == nullptr || ggml_backend_buffer_get_size(buf.get()) < size) {
        // grow-only, as the single region is: a small save after a large one keeps the large allocation.  The
        // 16 MiB granule is the single region's, so the set's overhead is at most n_dev x 16 MiB over the state.
        buf.reset();
        ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(ggml_backend_meta_dev_simple_dev(dev, j));
        if (buft == nullptr) {
            return nullptr;
        }
        const size_t gran = 16u << 20;
        buf.reset(ggml_backend_buft_alloc_buffer(buft, (size + gran - 1) / gran * gran));
        if (buf == nullptr) {
            return nullptr;
        }
    }
    return (uint8_t *) ggml_backend_buffer_get_base(buf.get());
}

bool llama_context::state_stage_dev_begin(const std::vector<state_stage_window> & wins,
        std::vector<state_stage_slice> & slices, std::vector<size_t> & needs,
        std::vector<ggml_backend_t> & readers, std::vector<ggml_tensor *> & simple_tensors) {
    const size_t n_dev = state_stage_dev_count();
    slices.clear();
    readers.clear();
    simple_tensors.clear();
    needs.assign(n_dev, 0);
    if (!state_stage_dev_on()) {
        return false;
    }
    // one warning per CONTEXT rather than one per flush: a decline is a property of the shape, not of the save
    auto decline = [&](const char * why, const ggml_tensor * t) {
        if (!state_stage_dev_warned) {
            state_stage_dev_warned = true;
            LLAMA_LOG_WARN("%s: the per-device state stage declined (%s%s%s); keeping the single region\n", __func__,
                    why, t != nullptr ? " on " : "", t != nullptr ? t->name : "");
        }
        return false;
    };

    size_t total = 0;
    size_t n_pieces = 0;
    std::vector<ggml_backend_split_piece> pcs;
    for (size_t i = 0; i < wins.size(); ++i) {
        const auto & w = wins[i];
        total += w.size;
        ggml_backend_buffer_t buf = w.tensor->view_src ? w.tensor->view_src->buffer : w.tensor->buffer;
        if (buf == nullptr) {
            return decline("no buffer", w.tensor);
        }
        size_t n = 0;
        if (!ggml_backend_buffer_get_tensor_split_plan(buf, w.tensor, w.offset, w.size, nullptr, &n) || n == 0) {
            return decline("no plan", w.tensor);
        }
        pcs.resize(n);
        size_t cap = n;
        if (!ggml_backend_buffer_get_tensor_split_plan(buf, w.tensor, w.offset, w.size, pcs.data(), &cap) || cap != n) {
            return decline("the plan changed between calls", w.tensor);
        }
        for (const auto & p : pcs) {
            if (p.device < 0 || (size_t) p.device >= n_dev || p.n_rows == 0 || p.size == 0) {
                return decline("a piece this split cannot place", w.tensor);
            }
            // the packed layout: device j's runs are concatenated in the order the plan emits them, so each copy's
            // destination is contiguous at pitch == size (that is what makes it tight)
            state_stage_slice sl;
            sl.window    = i;
            sl.device    = (size_t) p.device;
            sl.src_off   = p.src_off;
            sl.src_pitch = p.src_pitch;
            sl.dst_off   = p.dst_off;
            sl.dst_pitch = p.dst_pitch;
            sl.size      = p.size;
            sl.n_rows    = p.n_rows;
            sl.pack_off  = needs[sl.device];
            sl.mirrored  = p.mirrored;
            needs[sl.device] += p.n_rows * p.size;
            slices.push_back(sl);
            n_pieces++;
        }
    }

    size_t sum = 0;
    for (const size_t need : needs) {
        sum += need;
    }
    if (sum != total) {
        // the plan tiles its window (tests/test-backend-meta-plan.cpp); a mismatch means it did not, so the set cannot
        // be the destination -- never size a region from a plan that does not add up
        return decline("the plan does not add up to the flush", nullptr);
    }

    // the READER of every slice, resolved BEFORE anything is allocated: the simple backend and the simple tensor its
    // `device` names.  A window whose backend/buffer this split cannot address declines here, so a shape that will not
    // use the set never pins it (a `-nkvo` KV window lives in a CPU buffer and only yields the plan's one-piece
    // default, which is why this test -- not the plan -- is what rejects it).
    for (size_t si = 0; si < slices.size(); ++si) {
        const auto & sl = slices[si];
        ggml_backend_t bk = state_backend(wins[sl.window].tensor);
        ggml_backend_t simple_bk = nullptr;
        const ggml_tensor * simple_t = nullptr;
        if (bk == nullptr ||
            !ggml_backend_meta_split_reader(bk, wins[sl.window].tensor, sl.device, &simple_bk, &simple_t) ||
            simple_t == nullptr) {
            return decline("a window this split cannot read", wins[sl.window].tensor);
        }
        readers.push_back(simple_bk);
        simple_tensors.push_back(const_cast<ggml_tensor *>(simple_t));
    }

    for (size_t j = 0; j < n_dev; j++) {
        if (needs[j] == 0) {
            continue;   // a device with no piece: nothing to hold for this flush (it keeps whatever it had)
        }
        if (state_stage_dev(j, needs[j]) == nullptr) {
            return decline("a region could not be allocated", nullptr);
        }
    }

    // census (LLAMA_STATE_TIMING): what the set must hold against what it is holding, whose allocations they are, and
    // how the flush's windows divide into pieces.  A window with ONE piece on one device is already a whole-window
    // copy (MIRRORED, or a single-chunk row split); a multi-piece window is the one whose stride a per-device
    // destination can or cannot remove, so the histogram is what makes step 3's arms readable.
    static const bool st_timing = getenv("LLAMA_STATE_TIMING") != nullptr;
    if (st_timing) {
        const ggml_backend_dev_t dev = model.dev_output();
        std::string line;
        for (size_t j = 0; j < n_dev && j < buf_state_stage_dev.size(); j++) {
            const ggml_backend_buffer_ptr & b = buf_state_stage_dev[j];
            if (b == nullptr) {
                continue;
            }
            const ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(dev, j);
            char item[160];
            snprintf(item, sizeof(item), "%s%.1f/%.1f MiB on %s", line.empty() ? "" : " + ",
                    needs[j] / 1048576.0, ggml_backend_buffer_get_size(b.get()) / 1048576.0,
                    sdev != nullptr ? ggml_backend_dev_name(sdev) : "?");
            line += item;
        }
        std::map<size_t, size_t> per_window;   // pieces -> windows
        for (size_t i = 0; i < wins.size(); ++i) {
            size_t n = 0;
            for (const auto & sl : slices) {
                n += sl.window == i ? 1 : 0;
            }
            per_window[n]++;
        }
        std::string hist;
        for (const auto & e : per_window) {
            char item[48];
            snprintf(item, sizeof(item), "%s%zux%zu", hist.empty() ? "" : ",", e.first, e.second);
            hist += item;
        }
        LLAMA_LOG_INFO("state stage: per-device %zu region(s), %zu piece(s) [pieces/window %s], need/pinned %s "
                       "(state %.1f MiB)\n", n_dev, n_pieces, hist.c_str(), line.c_str(), total / 1048576.0);
    }
    return true;
}

// Fold (r151, PR #233): the pipelined save's events, one per (backend, group), created on first use and kept
// for the context's lifetime (the backends it copies between do not change).  A device with no `event_new`
// (the CPU backend; any backend whose iface leaves events NULL) yields all-nullptr here, and the caller falls
// back to the single `llama_state_sync_all` - so this never turns a supported config into a failure.
ggml_backend_event_t llama_context::state_pipe_event(ggml_backend_t backend, size_t group) {
    GGML_ASSERT(group < n_state_pipe_events);
    for (auto & be : state_pipe_evs) {
        if (be.first == backend) {
            return be.second[group];
        }
    }
    std::array<ggml_backend_event_t, n_state_pipe_events> evs = {};
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    for (size_t g = 0; dev != nullptr && g < n_state_pipe_events; ++g) {
        if ((evs[g] = ggml_backend_event_new(dev)) == nullptr) {
            for (size_t k = 0; k < g; ++k) {
                ggml_backend_event_free(evs[k]);
                evs[k] = nullptr;
            }
            break;
        }
    }
    state_pipe_evs.emplace_back(backend, evs);   // all nullptr when the device has no events: the caller falls back
    return evs[group];
}

ggml_backend_t llama_context::state_backend(const ggml_tensor * t) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    if (buf == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    for (auto & b : backends) {
        if (ggml_backend_supports_buft(b.get(), buft)) {
            return b.get();
        }
    }
    return nullptr;
}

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

// The destination of a batched state copy: one PACKED pinned region per simple device of a `-sm tensor` split, and
// ONE region on the output device's own pinned host type when the output is not a split (`-sm layer`, one GPU) --
// i.e. the single region r96 introduced is region 0 of this set, served by the same code, and there is no second
// destination path (r498, `TODO` #395 retired the single-region branch).  See llama-context.h.
//
// One sentence of why: a device's slice of a state row is strided only because ONE destination at one allocation's
// row pitch is read by every device of the split, and the split plan (`ggml_backend_buffer_get_tensor_split_plan`)
// describes exactly which runs belong to which device, so sizing the regions is a sum over that plan and nothing here
// has to know the split geometry itself.
//
// The cap stays a TOTAL: the per-device needs add up to the flush's own size by construction (a plan tiles its
// window, tests/test-backend-meta-plan.cpp), so `llama_state_async_enabled(total)` bounds the sum, and a plan that
// did not add up is a decline rather than a silently over-pinned set.  Each region is grown 16 MiB at a time and kept
// for the context's lifetime (a small save after a large one keeps the large allocation), so the set's overhead is at
// most n_dev x 16 MiB over the state.
size_t llama_context::state_stage_dev_count() const {
    const ggml_backend_dev_t dev = model.dev_output();
    if (dev == nullptr || !ggml_backend_dev_is_meta(dev)) {
        return 1;
    }
    return ggml_backend_meta_dev_n_devs(dev);
}

uint8_t * llama_context::state_stage_dev(size_t j, size_t size) {
    const ggml_backend_dev_t dev = model.dev_output();
    const ggml_backend_dev_t sdev = dev == nullptr ? nullptr :
            (ggml_backend_dev_is_meta(dev) ?
                    (j < ggml_backend_meta_dev_n_devs(dev) ? ggml_backend_meta_dev_simple_dev(dev, j) : nullptr) :
                    (j == 0 ? dev : nullptr));
    if (sdev == nullptr) {
        return nullptr;
    }
    const size_t n_dev = state_stage_dev_count();
    if (buf_state_stage_dev.size() < n_dev) {
        buf_state_stage_dev.resize(n_dev);
    }
    ggml_backend_buffer_ptr & buf = buf_state_stage_dev[j];
    if (buf == nullptr || ggml_backend_buffer_get_size(buf.get()) < size) {
        buf.reset();
        ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(sdev);
        if (buft == nullptr) {
            return nullptr;
        }
        const size_t gran = 16u << 20;
        buf.reset(ggml_backend_buft_alloc_buffer(buft, (size + gran - 1) / gran * gran));
        if (buf == nullptr) {
            return nullptr;
        }
        // census (LLAMA_STATE_TIMING): WHICH allocation each region is.  Every device's pinned host buffer type is
        // named the same (`ROCm_Host`), so the DEVICE is the load-bearing field: a region allocated on the device
        // that reads it is the whole point, and a line naming one device while the split has several is the r378
        // destination shape (313 ms of enqueue on a 226.5 MiB state, `INVARIANTS.md` r379-wip).
        static const bool st_timing_stage = getenv("LLAMA_STATE_TIMING") != nullptr;
        if (st_timing_stage) {
            LLAMA_LOG_INFO("state stage: region %zu: dest %s on %s, %.1f MiB (%.1f MiB requested), grow-only\n", j,
                    ggml_backend_buffer_name(buf.get()), ggml_backend_dev_name(sdev),
                    ggml_backend_buffer_get_size(buf.get()) / 1048576.0, size / 1048576.0);
        }
    }
    return (uint8_t *) ggml_backend_buffer_get_base(buf.get());
}

bool llama_context::state_stage_dev_begin(const std::vector<state_stage_window> & wins,
        std::vector<state_stage_slice> & slices, std::vector<size_t> & needs,
        std::vector<ggml_backend_t> & readers, std::vector<ggml_tensor *> & simple_tensors,
        bool alloc_regions) {
    const size_t n_dev = state_stage_dev_count();
    slices.clear();
    readers.clear();
    simple_tensors.clear();
    needs.assign(n_dev, 0);
    const ggml_backend_dev_t out_dev = model.dev_output();
    if (out_dev == nullptr || wins.empty()) {
        return false;
    }
    // one warning per CONTEXT rather than one per flush: a decline is a property of the shape, not of the save
    auto decline = [&](const char * why, const ggml_tensor * t) {
        if (!state_stage_dev_warned) {
            state_stage_dev_warned = true;
            LLAMA_LOG_WARN("%s: the batched state stage declined (%s%s%s); taking the per-tensor path\n", __func__,
                    why, t != nullptr ? " on " : "", t != nullptr ? t->name : "");
        }
        return false;
    };

    // NOT a split: one region on the output device's pinned host type, one whole-window copy per window, issued by the
    // backend that owns that window's buffer.  This is r96's single region, expressed in the same slice machinery as
    // the split below -- a one-piece plan per window -- so there is exactly ONE destination path (r498).
    if (!ggml_backend_dev_is_meta(out_dev)) {
        size_t total = 0;
        for (size_t i = 0; i < wins.size(); ++i) {
            const auto & w = wins[i];
            ggml_backend_t bk = state_backend(w.tensor);
            if (bk == nullptr) {
                return decline("no backend for a window", w.tensor);
            }
            state_stage_slice sl;
            sl.window    = i;
            sl.device    = 0;
            sl.src_off   = w.offset;
            sl.src_pitch = w.size;
            sl.dst_off   = 0;
            sl.dst_pitch = w.size;
            sl.size      = w.size;
            sl.n_rows    = 1;          // one contiguous run: the `one-row` class of the census, one 1-D copy
            sl.pack_off  = needs[0];
            sl.mirrored  = false;
            needs[0] += w.size;
            slices.push_back(sl);
            readers.push_back(bk);
            simple_tensors.push_back(w.tensor);
            total += w.size;
        }
        if (needs[0] == 0 || (alloc_regions && state_stage_dev(0, needs[0]) == nullptr)) {
            return decline("the region could not be allocated", nullptr);
        }
        static const bool st_timing_nosplit = getenv("LLAMA_STATE_TIMING") != nullptr;
        if (alloc_regions && st_timing_nosplit) {
            LLAMA_LOG_INFO("state stage: not a split, 1 region, %zu whole-window piece(s) (state %.1f MiB)\n",
                    slices.size(), total / 1048576.0);
        }
        return true;
    }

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

    if (alloc_regions) {
        for (size_t j = 0; j < n_dev; j++) {
            if (needs[j] == 0) {
                continue;   // a device with no piece: nothing to hold for this flush (it keeps whatever it had)
            }
            if (state_stage_dev(j, needs[j]) == nullptr) {
                return decline("a region could not be allocated", nullptr);
            }
        }
    }

    // census (LLAMA_STATE_TIMING): what the set must hold against what it is holding, whose allocations they are, and
    // how the flush's windows divide into pieces.  A window with ONE piece on one device is already a whole-window
    // copy (MIRRORED, a single-chunk row split, or any window of a non-split flush); a multi-piece window is the one
    // whose stride a per-device destination can or cannot remove, so the histogram is what makes the arms readable.
    static const bool st_timing = getenv("LLAMA_STATE_TIMING") != nullptr;
    if (alloc_regions && st_timing) {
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

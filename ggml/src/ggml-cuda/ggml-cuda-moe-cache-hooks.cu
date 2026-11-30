#include "common-context.cuh"
#include "ggml-host-alloc.h"
// MoE expert-cache callbacks + op-offload staging hooks (block 06/09) and the FA/H2D staging
// accounting.  Split out of ggml-cuda.cu (an upstream hub).

#include "ggml-cuda-moe-cache-hooks.cuh"
#include "common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda-vmm.h"
#include "moe-expert-cache.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

// SEAM TABLE (T3 shape, T4 fill; LAYER-MAP.md §5.1, FOUNDATIONS.md R3).  Zero-initialised at load, i.e. every
// entry reads "that producer is not present" before any layer fills it, and this trivially-initialisable object's
// static initialisation completes before any other TU's dynamic initialiser runs -- so a setter called from
// another TU's file-scope initialiser is ordering-safe.  The table lives here (F1) because every consumer of it
// is F1; the entries are installed by the layer that owns each one.
static struct ggml_cuda_moe_cache_ops g_moe_cache_ops = {};

// One setter per entry: a layer fills the rows it owns and leaves the rest absent (see the header for why a
// whole-struct install is the wrong shape -- a NULL `fattn_kv_pair_native_host` in a half-installed table is
// issue #367's flat reserve, not "not ours").
void ggml_cuda_moe_cache_ops_set_source_pageable(bool (* fn)(const void * p)) {
    g_moe_cache_ops.source_pageable = fn;
}

void ggml_cuda_moe_cache_ops_set_upload_pageable(bool (* fn)(void * dst, const void * src_host, size_t size, void * stream, int device)) {
    g_moe_cache_ops.upload_pageable = fn;
}

void ggml_cuda_moe_cache_ops_set_serves_in_place(bool (* fn)(const struct ggml_tensor * weight, int64_t n_tok, int device)) {
    g_moe_cache_ops.serves_in_place = fn;
}

void ggml_cuda_moe_cache_ops_set_evict_slab_range(size_t (* fn)(int device, void * lo, void * hi)) {
    g_moe_cache_ops.evict_slab_range = fn;
}

void ggml_cuda_moe_cache_ops_set_resident_bytes(int64_t (* fn)(int device)) {
    g_moe_cache_ops.resident_bytes = fn;
}

void ggml_cuda_moe_cache_ops_set_residency(bool (* fn)(int device, int64_t * covered, int64_t * host, int64_t * gather_read)) {
    g_moe_cache_ops.residency = fn;
}

void ggml_cuda_moe_cache_ops_set_fattn_kv_pair_native_host(bool (* fn)(int cc, ggml_type type_k, ggml_type type_v)) {
    g_moe_cache_ops.fattn_kv_pair_native_host = fn;
}

const struct ggml_cuda_moe_cache_ops * ggml_cuda_moe_cache_ops(void) {
    return &g_moe_cache_ops;
}

void ggml_backend_cuda_stage_release(ggml_backend_t backend, int slot) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    cuda_ctx->h2d_stage_release(slot);
}

void * ggml_backend_cuda_stage_buffer(ggml_backend_t backend, int slot, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    return cuda_ctx->h2d_stage_buffer(slot, size);
}

// MoE expert cache: whole-table staging from the cache arena.  Fills the ring slot from the immutable
// prefill residency snapshot (an arena slot for a resident expert, the pinned host master for the rest),
// so only the non-resident experts cross PCIe; declines (false) when the table is not
// cache-managed/usable, so the caller falls back to the plain upload.  Kill switch
// `GGML_MOE_CACHE_STAGE=0`.  The deferred (in-place) read of the r36 design is not used: `defer` is
// ignored and the destination is always filled.
static bool ggml_backend_cuda_stage_from_cache(ggml_backend_cuda_context * cuda_ctx, const void * src, size_t offset,
        size_t width, size_t stride_src, size_t n_copies, void * dst, size_t tail_zero, ggml_backend_event_t ev, bool defer) {
    GGML_UNUSED(defer);
    if (!moe_cache_enabled()) {
        return false;
    }
    cudaEvent_t & order_ev = cuda_ctx->moe_stage_order_ev;
    const int dev = cuda_ctx->device;
    if (order_ev == nullptr && cudaEventCreateWithFlags(&order_ev, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        order_ev = nullptr;
        return false;
    }
    cudaStream_t s = cuda_ctx->copy_stream();
    if (!moe_cache_stage_table(dev, src, offset, width, stride_src, n_copies, dst,
                               cuda_ctx->stream(), s, order_ev,
                               &cuda_ctx->moe_stage_order_seq, &cuda_ctx->moe_stage_order_valid)) {
        return false;
    }
    if (tail_zero > 0) {
        CUDA_CHECK(cudaMemsetAsync((char *) dst + width * n_copies, 0, tail_zero, s));
    }
    CUDA_CHECK(cudaEventRecord((cudaEvent_t) ev->context, s));
    return true;
}

void ggml_backend_cuda_stage_upload(ggml_backend_t backend, void * dst, const void * data, size_t size, size_t tail_zero, ggml_backend_event_t ev) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    // `defer` is the scheduler ring's stage-then-D2D form: the copy is resolved when the ring slot is drained
    // into the split input with stage_d2d.  The old redirect form is retired (r250, TODO #284).
    // wip/host-expert-master-drop (TODO #55): `stage_from_cache` also serves a POOL-BACKED (pageable) master,
    // filling the slot from the arena + the pinned host pool -- so a pooled table is staged without a
    // pageable transfer.  The plain fallback below (a 1-D pageable H2D) stays for a table the cache does
    // not manage; it is legal, only slower.
    if (ggml_backend_cuda_stage_from_cache(cuda_ctx, data, 0, size, size, 1, dst, tail_zero, ev, /*defer =*/ true)) {
        return;
    }
    cudaStream_t s = cuda_ctx->copy_stream();
    // wip/host-expert-master-drop (TODO #55): a POOL-BACKED host expert master is PAGEABLE, and a pageable
    // `cudaMemcpyAsync` is staged through a shared internal bounce (back-to-back copies tear -- measured as
    // nondeterministic greedy text).  Stage it through the pool / the per-table pinned bounce instead.
    // The engine's answer, through the F1 seam table (a build without it keeps the plain copy below).
    const struct ggml_cuda_moe_cache_ops * ops = ggml_cuda_moe_cache_ops();
    if (ops->upload_pageable != nullptr &&
        ops->upload_pageable(dst, data, size, s, cuda_ctx->device)) {
        if (tail_zero > 0) {
            CUDA_CHECK(cudaMemsetAsync((char *) dst + size, 0, tail_zero, s));
        }
        CUDA_CHECK(cudaEventRecord((cudaEvent_t) ev->context, s));
        return;
    }
    if (ops->source_pageable != nullptr && ops->source_pageable(data)) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("%s: a pool-backed host expert master is being uploaded with a PAGEABLE copy "
                          "(%zu bytes); this is slow and may tear -- please report\n", __func__, size);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(dst, data, size, cudaMemcpyHostToDevice, s));
    if (tail_zero > 0) {
        CUDA_CHECK(cudaMemsetAsync((char *) dst + size, 0, tail_zero, s));
    }
    CUDA_CHECK(cudaEventRecord((cudaEvent_t) ev->context, s));
}

// wip/tensor-split-expert-split: a split device's slice is strided in the source weight.  Assemble it
// into the ring slot on the copy stream -- no pageable H2D 2-D copy (pathologically slow on ROCm) and no
// host-blocking transfer.  Two shapes, chosen by how fine-grained the slice is:
//   * coarse (`n` small, e.g. ffn_gate/up: one block per expert): gather on the host into pinned staging
//     and issue ONE 1-D H2D.
//   * fine (`n` huge, e.g. ffn_down: a block per (n_embd, expert) row, 500k+ of them): a per-block host
//     gather is hundreds of thousands of `memcpy` calls, so H2D the contiguous range once into the device
//     scratch and let a device D2D 2-D copy do the compaction.  Prefer the host gather where it is cheap
//     because it moves only the device's half, while the scratch path moves the whole range.
bool ggml_backend_cuda_stage_gather(ggml_backend_t backend, int slot, const void * src, size_t offset, size_t width, size_t stride_src, size_t n_copies, size_t tail_zero, ggml_backend_event_t ev, bool src_pinned) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    // wip/host-expert-master-drop (TODO #55): the caller derives `src_pinned` from the buffer type of the
    // tensor, and a pool-backed host expert master carries its device -- yet its bytes are in the PAGEABLE
    // model mapping.  The 2-D pageable H2D is the pathological ROCm case, so refuse the pinned shape for
    // any pointer that belongs to a pool-backed master (the host-gather shape below is used instead).
    // Through the F1 seam table: an absent engine answers exactly what its pre-install call did (false).
    const struct ggml_cuda_moe_cache_ops * ops = ggml_cuda_moe_cache_ops();
    if (src_pinned && ops->source_pageable != nullptr && ops->source_pageable(src)) {
        src_pinned = false;
    }
    const size_t total = width * n_copies;                 // the device's compacted slice
    void * dst = cuda_ctx->h2d_stage_buffer(slot, total + tail_zero);
    if (dst == nullptr) {
        return false;
    }
    if (ggml_backend_cuda_stage_from_cache(cuda_ctx, src, offset, width, stride_src, n_copies, dst, tail_zero, ev, /*defer =*/ true)) {
        return true;
    }
    cudaStream_t s = cuda_ctx->copy_stream();
    // WIP r42 (stage-1 item 2): a pinned source lets the compacted slice be copied straight with one
    // 2-D H2D, moving only `total` bytes instead of the whole contiguous range.  The pageable 2-D H2D
    // was the pathological ROCm case (the campaign's `hipMemcpy2DAsync` fault); this is the pinned
    // form the source-pinning fix made possible.  `GGML_STAGE_GATHER_SCRATCH=1` forces the old path.
    static const bool force_scratch = [] { const char * e = getenv("GGML_STAGE_GATHER_SCRATCH"); return e != nullptr && atoi(e) != 0; }();
    if (src_pinned && !force_scratch) {
        CUDA_CHECK(cudaMemcpy2DAsync(dst, width, (const char *) src + offset, stride_src, width, n_copies, cudaMemcpyHostToDevice, s));
        if (tail_zero > 0) {
            CUDA_CHECK(cudaMemsetAsync((char *) dst + total, 0, tail_zero, s));
        }
        CUDA_CHECK(cudaEventRecord((cudaEvent_t) ev->context, s));
        return true;
    }
    // A host gather when the per-block compaction is cheap (few copies), else stage the whole
    // contiguous range and pick this device's `width`-byte block out of every `stride_src` on the copy
    // stream (the F2D compaction hides with the H2D).
    // wip/host-expert-master-drop (TODO #55): a POOL-BACKED (pageable) source must use the host gather
    // even when the block count is large: the alternative below is a pageable H2D of the whole range, which
    // ROCm stages through a shared internal bounce (it tears).
    const bool host_gather = n_copies <= 4096 || (ops->source_pageable != nullptr && ops->source_pageable(src));
    if (host_gather) {
        void * pin = cuda_ctx->h2d_pin_buffer(slot, total);
        if (pin == nullptr) {
            return false;
        }
        // the pinned slot may still be read by the copy that last targeted this ring slot
        CUDA_CHECK(cudaEventSynchronize(cuda_ctx->h2d_pin_ev[slot]));
        for (size_t i = 0; i < n_copies; ++i) {
            memcpy((char *) pin + i*width, (const char *) src + offset + i*stride_src, width);
        }
        CUDA_CHECK(cudaMemcpyAsync(dst, pin, total, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaEventRecord(cuda_ctx->h2d_pin_ev[slot], s));
    } else {
        // stage the whole contiguous range, then pick this device's `width`-byte block out of every
        // `stride_src` (the F2D compaction runs on the copy stream, so it hides with the H2D)
        const size_t whole = stride_src * n_copies;
        void * scratch = cuda_ctx->h2d_scratch(whole);
        if (scratch == nullptr) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(scratch, src, whole, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpy2DAsync(dst, width, (const char *) scratch + offset, stride_src, width, n_copies, cudaMemcpyDeviceToDevice, s));
    }
    if (tail_zero > 0) {
        CUDA_CHECK(cudaMemsetAsync((char *) dst + total, 0, tail_zero, s));
    }
    CUDA_CHECK(cudaEventRecord((cudaEvent_t) ev->context, s));
    return true;
}

void ggml_backend_cuda_stage_wait(ggml_backend_t backend, ggml_backend_event_t ev) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->copy_stream(), (cudaEvent_t) ev->context, 0));
}

void ggml_backend_cuda_stage_d2d(ggml_backend_t backend, void * dst, const void * src, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    if (moe_cache_has_prefill_l1_staged()) {
        moe_cache_materialize_prefill_l1(src, cuda_ctx->device, cuda_ctx->stream());
    }
    CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
}

// The per-device H2D calibration cache.  File scope (not function statics) so the read-only peek below can share
// it: a link-dependent policy asks "what does THIS device's link measure" without ever forcing the 512 MiB probe.
static float g_h2d_bw[GGML_CUDA_MAX_DEVICES];
static bool  g_h2d_done[GGML_CUDA_MAX_DEVICES] = {};

static float cuda_h2d_gbps(int dev) {
    ggml_cuda_set_device(dev);

    // One-off H2D bandwidth calibration (issue #50 WIP), cached per device.  Sized past the Infinity
    // Cache (a 64 MiB probe reads ~25 GB/s on a x4 link because the L3 serves it).  Timed with a
    // synchronous copy so it needs no event API (this toolchain does not alias cudaEventCreate /
    // cudaEventElapsedTime).
    float * bw   = g_h2d_bw;
    bool  * done = g_h2d_done;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) { return 0.0f; }
    if (done[dev]) {
        return bw[dev];
    }
    done[dev] = true;
    bw[dev] = 0.0f;

    const size_t sz = 512u << 20;
    ggml_host_alloc_desc hdesc{};
    hdesc.scope     = GGML_HOST_ALLOC_SCOPE_DEVICE;
    hdesc.size      = sz;
    hdesc.alignment = 4096;
    hdesc.portable  = true;
    hdesc.mapped    = true;
    hdesc.tag       = "h2d-calibration";
    ggml_host_alloc_t h_alloc = ggml_host_alloc_new(&hdesc);
    void * h = h_alloc != nullptr ? ggml_host_alloc_host_ptr(h_alloc) : nullptr;
    void * d = nullptr;
    // wip/slab-transient-absorption: a ONE-OFF 512 MiB probe run at load, AFTER the slab exists.  Serving
    // it from the slab's arena (allocated before the cache sizes itself, then freed) removes a 512 MiB
    // spike from the outside reserve -- the single largest reason a low GGML_CUDA_SLAB_HEADROOM_MIB is
    // unsafe today.  The arena is the right home here (the ring/wide band is not armed at load); the block
    // is released immediately, so it cannot be evicted mid-flight.
    bool d_slab = false;
    if (ggml_cuda_slab_active(dev)) {
        d = ggml_cuda_slab_arena_alloc(dev, sz);
        d_slab = d != nullptr;
    }
    if (h == nullptr || (d == nullptr && cudaMalloc(&d, sz) != cudaSuccess)) {
        (void) cudaGetLastError(); // clear the sticky error
        if (d != nullptr) {
            if (d_slab) {
                ggml_cuda_slab_arena_free(dev, d, sz);
            } else {
                CUDA_CHECK(cudaFree(d));
            }
        }
        if (h_alloc != nullptr) { ggml_host_alloc_free(h_alloc); } else { free(h); }
        return bw[dev];
    }
    memset(h, 1, sz);
    CUDA_CHECK(cudaMemcpy(d, h, sz, cudaMemcpyHostToDevice)); // warmup + fault the pages
    CUDA_CHECK(cudaDeviceSynchronize());

    const int64_t t0 = ggml_time_us();
    for (int i = 0; i < 3; ++i) {
        CUDA_CHECK(cudaMemcpy(d, h, sz, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const int64_t t1 = ggml_time_us();

    const double sec = double(t1 - t0) / 1e6;
    bw[dev] = sec > 0.0 ? float(3.0*double(sz)/1e9 / sec) : 0.0f;
    GGML_LOG_INFO("%s: H2D bandwidth calibration: %.1f GB/s (%zu MiB x3 in %.2f ms, from %s)\n", __func__, double(bw[dev]), sz >> 20, 1000.0*sec, d_slab ? "the slab arena" : "cudaMalloc");
    if (d_slab) {
        ggml_cuda_slab_arena_free(dev, d, sz);
    } else {
        CUDA_CHECK(cudaFree(d));
    }
    if (h_alloc != nullptr) { ggml_host_alloc_free(h_alloc); } else { free(h); }
    return bw[dev];
}

float ggml_backend_cuda_stage_h2d_gbps(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    return cuda_h2d_gbps(cuda_ctx->device);
}

// Read-only accessor for callers without a backend handle (the expert cache).  It never forces the probe: an
// uncalibrated device reads 0.0, which a caller must treat as "unknown" rather than as a slow link.
float ggml_cuda_device_h2d_gbps(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !g_h2d_done[device]) {
        return 0.0f;
    }
    return g_h2d_bw[device];
}

// issue #388/#389: the STAGED FILL's effective rate at the size it actually moves.
//
// The 512 MiB calibration above measures the link's ceiling, and the transport policy was written against it.
// A staged fill does not move 512 MiB: it issues one DMA per host RUN of experts (~1.6-1.9 MiB on this model
// class, `213037 MiB / 123258 DMAs` on the Flash-Next field shape) and the copy engine serializes them, so what
// a fill achieves is `piece / (latency + piece/bandwidth)` -- the reporter's box reads 175 us for 1 MiB where
// this one reads 81 us, while their 512 MiB rates differ by only 8 % (12.5-13.3 against 14.4 GB/s).  Two boxes
// with the same ceiling therefore fill at 8.1 and 13.4 GB/s, and that difference is what decides whether a fill
// can hide behind a prefill's compute (issue #388: on the slow box the fill is the critical path, so staging
// loses to the gather even at a fill/gather volume ratio of 1.1).
//
// The probe is small (a 2 MiB pinned source, `GGML_SCHED_STAGE_FILL_MIB`) and FORCED, because its consumer -- the
// transport region's carve decision -- runs at the model-load preflight, before the slab exists and long before
// the scheduler's lazy 512 MiB calibration.  The buffers are allocated and released inside the call: 4 MiB of
// transient VRAM, no slab interaction (there is no slab yet), no retained allocation.
static float g_h2d_fill_bw[GGML_CUDA_MAX_DEVICES];
static size_t g_h2d_fill_piece[GGML_CUDA_MAX_DEVICES] = {};

float ggml_cuda_device_h2d_fill_gbps(int device, size_t piece) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0.0f;
    }
    if (g_h2d_fill_piece[device] == piece) {
        return g_h2d_fill_bw[device];   // cached (0.0 = a probe that was refused: do not retry every call)
    }
    ggml_cuda_set_device(device);
    g_h2d_fill_piece[device] = piece;
    g_h2d_fill_bw[device]   = 0.0f;

    ggml_host_alloc_desc hdesc{};
    hdesc.scope     = GGML_HOST_ALLOC_SCOPE_DEVICE;
    hdesc.size      = piece;
    hdesc.alignment = 4096;
    hdesc.portable  = true;
    hdesc.mapped    = true;
    hdesc.tag       = "fill-rate-probe";
    ggml_host_alloc_t h_alloc = ggml_host_alloc_new(&hdesc);
    if (h_alloc == nullptr) {
        // A device-scope refusal falls back to a pageable buffer (which measures the same above 1 MiB on both
        // boxes), keeping the probe a measurement rather than a refusal.
        hdesc.scope = GGML_HOST_ALLOC_SCOPE_PAGEABLE;
        h_alloc = ggml_host_alloc_new(&hdesc);
    }
    const bool pinned = hdesc.scope == GGML_HOST_ALLOC_SCOPE_DEVICE;
    void * h = h_alloc != nullptr ? ggml_host_alloc_host_ptr(h_alloc) : nullptr;
    void * d = nullptr;
    if (h == nullptr || cudaMalloc(&d, piece) != cudaSuccess) {
        (void) cudaGetLastError();
        if (d != nullptr) { (void) cudaFree(d); }
        if (h_alloc != nullptr) { ggml_host_alloc_free(h_alloc); } else { free(h); }
        GGML_LOG_INFO("%s: device %d: fill-rate probe REFUSED (allocation), the transport keeps the pre-existing "
                      "rule\n", __func__, device);
        return 0.0f;
    }
    memset(h, 1, piece);
    CUDA_CHECK(cudaMemcpy(d, h, piece, cudaMemcpyHostToDevice));   // warm-up + fault both sides
    CUDA_CHECK(cudaDeviceSynchronize());

    double best = 0.0;
    int64_t us[5] = {};
    for (int i = 0; i < 5; ++i) {
        const int64_t t0 = ggml_time_us();
        CUDA_CHECK(cudaMemcpy(d, h, piece, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        us[i] = ggml_time_us() - t0;
    }
    std::sort(us, us + 5);
    const int64_t med = us[2];
    if (med <= 0) {
        best = 0.0;
    } else {
        best = (double) piece / ((double) med * 1.0e3);   // bytes / us -> GB/s
    }
    g_h2d_fill_bw[device] = float(best);
    GGML_LOG_INFO("%s: device %d: H2D FILL rate calibration: %.1f GB/s at %.1f MiB per copy (%s, median of 5: "
                  "%lld/%lld/%lld/%lld/%lld us) -- the staged transport's granularity, not the 512 MiB link "
                  "ceiling\n", __func__, device, best, (double) piece / 1048576.0,
                  pinned ? "pinned" : "pageable", (long long) us[0], (long long) us[1], (long long) us[2],
                  (long long) us[3], (long long) us[4]);
    (void) cudaFree(d);
    if (h_alloc != nullptr) { ggml_host_alloc_free(h_alloc); } else { free(h); }
    return g_h2d_fill_bw[device];
}

bool ggml_backend_cuda_moe_cache_update(ggml_backend_t backend, const ggml_tensor * weight, const ggml_tensor * weight_cpy, const int32_t * ids, int64_t n_used, int64_t n_tok, size_t ids_nb0, size_t ids_nb1, size_t slice_off, int split_axis, const struct ggml_backend_moe_slice * slices, int n_slices) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);   // issue #294: the scheduler leaves another split's device current
    return moe_cache_update_host(weight, weight_cpy, ids, n_used, n_tok, ids_nb0, ids_nb1, ctx->stream(), ctx->device, slice_off, split_axis, slices, n_slices);
}

// Session 7 identity fast path (see moe-expert-cache.h).  Called by the scheduler before it reads the
// routing ids back to the host: a true lets it skip the readback, the full device synchronize it forces,
// the used-expert pruning and the copy, because the consumer reads the compact arena with the raw ids.
bool ggml_backend_cuda_moe_cache_take_over(ggml_backend_t backend, const ggml_tensor * weight, const ggml_tensor * weight_cpy, int64_t n_tok) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    return moe_cache_take_over(weight, weight_cpy, n_tok, ctx->device);
}

// TODO #133: the side-effect-free pre-staging query (see the iface comment).  Answers for the host master
// `weight`, keyed exactly like the take-over that will follow it.
// wip/apu-expert-gtt P5: the tier's prefill-band fill path (see `moe_cache_prefill_stream`).  Runs on the
// backend's COMPUTE stream: that is the stream that read `input_cpy` for the previous ubatch, so the write needs
// no cross-stream event (exactly like the device gather below), and the fills then overlap the split's compute.
bool ggml_backend_cuda_moe_cache_prefill_stream(ggml_backend_t backend, const ggml_tensor * weight,
        const ggml_tensor * weight_cpy, const void * used, int64_t n_expert, int64_t n_tok) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    return moe_cache_prefill_stream(weight, weight_cpy, used, n_expert, n_tok, ctx->stream(), ctx->device);
}

bool ggml_backend_cuda_moe_cache_in_place(ggml_backend_t backend, const ggml_tensor * weight, const ggml_tensor * weight_cpy, int64_t n_tok) {
    GGML_UNUSED(weight_cpy);
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    const struct ggml_cuda_moe_cache_ops * ops = ggml_cuda_moe_cache_ops();
    // A build without the engine serves nothing in place -- the same answer the pre-install call gave.
    return ops->serves_in_place != nullptr && ops->serves_in_place(weight, n_tok, ctx->device);
}

// P7a (GGML_SCHED_MOE_IDENTITY_NOSPLIT): explicit no-split query -- no weight_cpy sentinel (see the iface comment).
bool ggml_backend_cuda_moe_cache_identity_nosplit(ggml_backend_t backend, const ggml_tensor * weight, int64_t n_tok,
        size_t expert_bytes, size_t slice_off, int split_axis, size_t host_pitch,
        const struct ggml_backend_moe_slice * slices, int n_slices) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    return moe_cache_nosplit_ok(weight, n_tok, ctx->device, expert_bytes, slice_off, split_axis, host_pitch,
                                slices, n_slices);
}

// TODO #388: hand the expert cache an identity view of a STAGED table (see `moe_cache_pass_view`).  Host-side
// bookkeeping only -- no device work, so this takes no device lock and issues nothing on a stream.
int ggml_backend_cuda_moe_cache_pass_view(ggml_backend_t backend, const ggml_tensor * weight,
        const ggml_tensor * weight_cpy, void * slot, size_t size) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    return moe_cache_pass_view(weight, weight_cpy, slot, size, ctx->device);
}

// B2: device-side host-weight expert gather for an offloaded `MUL_MAT_ID` prefill (see the iface comment).
bool ggml_backend_cuda_moe_cache_register(ggml_backend_t backend, const struct ggml_tensor * weight,
        const struct ggml_tensor * weight_cpy, size_t slice_off, int split_axis,
        const struct ggml_backend_moe_slice * slices, int n_slices) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);   // issue #294: the scheduler leaves another split's device current
    // wip/vram-headroom-audit F1: the 512 MiB H2D calibration probe is one-shot and asks the slab arena first,
    // but the priming sizing has already filled the arena free runs by the time the scheduler first asks for
    // the link during a prefill -- so it fell back to a raw cudaMalloc outside every census and every floor.
    // Table registration runs after the slab exists and before that priming sizing; probe here while the arena
    // is still empty, so the block is served from the slab and immediately returned.
    if (ggml_cuda_slab_active(cuda_ctx->device) && moe_cache_pending(cuda_ctx->device)) {
        (void) cuda_h2d_gbps(cuda_ctx->device);
    }
    return moe_cache_register_host(weight, weight_cpy, cuda_ctx->device, slice_off, split_axis,
                                   slices, n_slices) >= 0;
}

bool ggml_backend_cuda_moe_cache_pending(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    return moe_cache_pending(cuda_ctx->device);
}

int64_t ggml_backend_cuda_moe_cache_band(ggml_backend_t backend) {
    const ggml_backend_cuda_context * cuda_ctx = (const ggml_backend_cuda_context *) backend->context;
    return moe_cache_max_tok_dev(cuda_ctx->device);
}

bool ggml_backend_cuda_moe_cache_gather(ggml_backend_t backend, const ggml_tensor * weight, const ggml_tensor * weight_cpy, const ggml_tensor * ids, size_t slice_off, int split_axis) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);   // issue #294: the scheduler leaves another split's device current
    return moe_cache_gather_host(weight, weight_cpy, ids, ctx->stream(), ctx->device, slice_off, split_axis);
}

// Sync-free decode device remap (GGML_MOE_DEVREMAP; see the iface comment).
bool ggml_backend_cuda_moe_cache_remap(ggml_backend_t backend, const ggml_tensor * weight, const ggml_tensor * weight_cpy, const ggml_tensor * ids, bool check_only) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);   // issue #294: the scheduler leaves another split's device current
    return moe_cache_remap_dev(weight, weight_cpy, ids, ctx->stream(), ctx->device, check_only);
}

// --fit / memory-breakdown accounting for the FA prefill staging arena (block 15).  The arena is a
// raw device allocation outside the compute-graph reserve, so `llama_get_memory_breakdown` (and
// therefore --fit) cannot see it and can under-provision a deep prefill.  `bound` returns the
// worst-case per-launch staging request for the device: 0 when this device never prefill-stages
// (RDNA3_5 reads natively), SIZE_MAX when the cap is unbounded (the caller supplies an estimate),
// otherwise 2*cap because K and V are capped independently.  `used` is what the arena has grown to.
//
// The K/V types the context will actually cache are an argument because a pair the kernels read
// natively is never staged, so its bound is 0 (issue #367: the flat reserve this used to return for
// every quantized K cache cost a 12 GiB card eight layers of offload).  The predicate is the
// launcher's own (ggml_cuda_fattn_kv_pair_native_host, installed by the FA family through the F1 seam
// table), so the reserve cannot disagree with it -- and a build WITHOUT that family answers 0 here, not
// "assume non-native": there is no staging arena to reserve, and 0 is already the native-pair answer, so
// the shipped build is unchanged and the FA-less one is inert rather than over-reserving.
size_t ggml_backend_cuda_fattn_stage_bound(ggml_backend_t backend, int type_k, int type_v) {
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    if (ctx == nullptr) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return 0;
    }
    const struct ggml_cuda_moe_cache_ops * ops = ggml_cuda_moe_cache_ops();
    if (ops->fattn_kv_pair_native_host == nullptr) {
        return 0;   // no FA family in this build: nothing is ever staged, so the arena is never grown
    }
    if (ops->fattn_kv_pair_native_host(cc, (ggml_type) type_k, (ggml_type) type_v)) {
        return 0;   // nothing is ever converted, so the arena stays empty
    }
    const size_t cap = ggml_cuda_fattn_stage_max_bytes();
    if (cap == 0) {
        return SIZE_MAX;
    }
    return 2*cap;
}

size_t ggml_backend_cuda_fattn_stage_used(ggml_backend_t backend) {
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    return ctx != nullptr ? ctx->fattn_stage_bytes() : 0;
}

// --fit / memory-breakdown accounting for the op-offload H2D staging transport (block 06).  Like the FA
// arena it is a raw device allocation outside the compute-graph reserve, so
// `llama_get_memory_breakdown` (and therefore --fit) would not see it; the auto-sized budget can grow
// it to several GiB for a large host-resident expert table.  `used` is the live ring; `bound` is
// `slots x largest host table`, the worst case auto-sizing can request for this model.
size_t ggml_backend_cuda_h2d_stage_used(ggml_backend_t backend) {
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    return ctx != nullptr ? ctx->h2d_stage_bytes() : 0;
}

size_t ggml_backend_cuda_h2d_stage_bound(ggml_backend_t backend, size_t max_table) {
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    if (ctx == nullptr) {
        return 0;
    }
    // wip/slab-ring-region: when the movable-boundary slab is enabled the ring lives INSIDE it as a
    // reserved hole sized from this same bound, so counting it here as an outside allocation would reserve
    // it twice.  When the slab is inactive on HIP (Windows WDDM's default-off slab; on Linux a dense model
    // or GGML_CUDA_SLAB=0), optional H2D allocations are bounded live by the slab-inactive free-VRAM floor
    // in optional_alloc_within_free_cap(), so the static worst-case reserve is omitted on BOTH platforms
    // (the Windows PR's unset/=/0 parity, widened to Linux at r572).  A dense model (max_table == 0)
    // returns 0 below anyway.  Non-HIP CUDA keeps its old getenv accounting.
#if defined(GGML_USE_HIP)
    if (max_table > 0) {
        return 0;
    }
#else
    const char * env = getenv("GGML_CUDA_SLAB");
    if ((env == NULL || atoi(env) != 0) && max_table > 0) {
        return 0;
    }
#endif
    return ggml_backend_cuda_context::h2d_stage_bound(max_table);
}

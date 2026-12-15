// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-host-alloc.h"
#include "ggml-alloc.h"
#include "ggml-ext.h"
#include "ggml-impl.h"
#include "ggml-sched-moe-merge-plan.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <unordered_map>
#include <string>
#include <unordered_set>
#include <mutex>
#include <vector>


// getenv() is cheap on Linux but takes a lock and rescans the environment block on Windows.  These
// debug / A-B gates sit on per-graph and per-split paths, so resolve each one once per call site:
// the static inside the immediately-invoked lambda is unique to each macro expansion.
//
// Cache the *value*, not the getenv() pointer: the MSVC CRT returns a buffer that the next getenv()
// call overwrites, so a cached `const char *` can end up pointing at a different variable's value.
#define GGML_ENV_STR(name) ([]() -> const char * { \
    static const std::string v = []() { const char * e = getenv(name); return e != nullptr ? std::string(e) : std::string(); }(); \
    static const bool set = getenv(name) != nullptr; \
    return set ? v.c_str() : nullptr; \
}())

// Typed views over GGML_ENV_STR, same read-once convention: an integer is parsed in full, a flag is any
// non-zero integer (presence with an empty value reads 0, as everywhere else in this file).
#define GGML_ENV_INT(name, def) ([]() -> int { \
    static const int v = []() { const char * e = getenv(name); return e != nullptr ? atoi(e) : (def); }(); \
    return v; \
}())
#define GGML_ENV_FLAG(name, def) (GGML_ENV_INT(name, (def) ? 1 : 0) != 0)

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

// shared planning logic for allocating a list of tensors into one or more buffers of the given type
struct ggml_backend_buft_alloc_buffer_n_plan_item {
    size_t size;  // total bytes for this buffer
    int    first; // first tensor index (inclusive)
    int    last;  // last tensor index (exclusive)
};

using ggml_backend_buft_alloc_buffer_n_plan_t = std::vector<ggml_backend_buft_alloc_buffer_n_plan_item>;

static ggml_backend_buft_alloc_buffer_n_plan_t ggml_backend_buft_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_buft_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = ggml_backend_buft_get_max_size(buft);

    size_t cur_buf_size = 0;
    int    first        = 0;

    for (int i = 0; i < n_tensors; i++) {
        size_t this_size = 0;
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        // flush the current buffer if adding this tensor would exceed max_size
        if (this_size > 0 && cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            plan.push_back({ cur_buf_size, first, i });
            cur_buf_size = this_size;
            first        = i;
        } else {
            cur_buf_size += this_size;
        }
    }

    if (cur_buf_size > 0) {
        plan.push_back({ cur_buf_size, first, n_tensors });
    }

    return plan;
}

// default implementation of alloc_buffer_n
// allocates tensors from a list into one or more buffers of the given type
static ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        // allocate tensors in the current buffer
        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    // view of a pre-allocated tensor
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

// default implementation of get_alloc_size_n
// returns the total size that alloc_buffer_n_default would allocate for the given tensors
static size_t ggml_backend_buft_get_alloc_size_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        total += item.size;
    }
    return total;
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.alloc_buffer_n) {
        return buft->iface.alloc_buffer_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_alloc_buffer_n_default(buft, tensors, n_tensors);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_compute_margin_pct(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // optional, defaults to 0 (no slack: the buffer type is unaffected)
    if (buft->iface.get_compute_margin_pct) {
        return buft->iface.get_compute_margin_pct(buft);
    }
    return 0;
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_usage(ggml_backend_buffer_type_t buft, size_t size, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // same dummy zero-sized buffer ggml_backend_buft_alloc_buffer returns
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    // optional, defaults to the usage-agnostic allocation
    if (buft->iface.alloc_buffer_usage) {
        return buft->iface.alloc_buffer_usage(buft, size, usage);
    }
    return buft->iface.alloc_buffer(buft, size);
}

size_t ggml_backend_buft_get_compute_chunk_bytes(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // optional, defaults to 0 (no chunk quantization: the buffer type is unaffected)
    if (buft->iface.get_compute_chunk_bytes) {
        return buft->iface.get_compute_chunk_bytes(buft);
    }
    return 0;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

size_t ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.get_alloc_size_n) {
        return buft->iface.get_alloc_size_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_get_alloc_size_n_default(buft, tensors, n_tensors);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

bool ggml_backend_dev_moe_cache_preflight(ggml_backend_dev_t dev, size_t host_expert_bytes, size_t aux_reserve_bytes, size_t max_host_table_bytes) {
    if (dev == nullptr || dev->iface.moe_cache_preflight == nullptr) {
        return false;   // backend has no MoE expert cache
    }
    return dev->iface.moe_cache_preflight(dev, host_expert_bytes, aux_reserve_bytes, max_host_table_bytes);
}

bool ggml_backend_dev_moe_cache_preflight_derived(struct ggml_backend_device * dev, size_t host_expert_bytes, size_t aux_reserve_bytes, size_t max_host_table_bytes) {
    if (dev == nullptr) {
        return false;
    }
    if (dev->iface.moe_cache_preflight_derived != nullptr) {
        return dev->iface.moe_cache_preflight_derived(dev, host_expert_bytes, aux_reserve_bytes, max_host_table_bytes);
    }
    // a backend that does not implement the derived variant keeps the plain preflight
    return ggml_backend_dev_moe_cache_preflight(dev, host_expert_bytes, aux_reserve_bytes, max_host_table_bytes);
}

void ggml_backend_dev_moe_cache_set_reserve(ggml_backend_dev_t dev, size_t bytes) {
    // WIP r42 (TODO #42): see ggml_backend_dev_moe_cache_preflight.
    if (dev == nullptr || dev->iface.moe_cache_set_reserve == nullptr) {
        return;
    }
    dev->iface.moe_cache_set_reserve(dev, bytes);
}

void ggml_backend_dev_moe_cache_forget(ggml_backend_dev_t dev) {
    // r143: see `ggml_backend_dev_moe_cache_preflight` -- a backend without the cache ignores it.
    if (dev == nullptr || dev->iface.moe_cache_forget == nullptr) {
        return;
    }
    dev->iface.moe_cache_forget(dev);
}

// wip/host-expert-tier: the persisted per-expert heat prior, for the loader's pinned-master placement.
// A backend that does not answer leaves `moe_heat_score` at -1, and the caller keeps its own tensor order.
void ggml_backend_dev_moe_cache_set_host_pool_budget(ggml_backend_dev_t dev, size_t bytes, bool explicit_abs) {
    if (dev == nullptr || dev->iface.moe_cache_set_host_pool_budget == nullptr) {
        return;
    }
    dev->iface.moe_cache_set_host_pool_budget(dev, bytes, explicit_abs);
}

void ggml_backend_dev_moe_heat_open(ggml_backend_dev_t dev, const char * model_path) {
    if (dev == nullptr || dev->iface.moe_heat_open == nullptr) {
        return;
    }
    dev->iface.moe_heat_open(dev, model_path);
}

int64_t ggml_backend_dev_moe_heat_score(ggml_backend_dev_t dev, int layer, const char * name, int n_experts, size_t host_bytes) {
    if (dev == nullptr || dev->iface.moe_heat_score == nullptr) {
        return -1;
    }
    return dev->iface.moe_heat_score(dev, layer, name, n_experts, host_bytes);
}

void ggml_backend_dev_moe_cache_set_host_fill_mode(ggml_backend_dev_t dev, int direct) {
    if (dev == nullptr || dev->iface.moe_cache_set_host_fill_mode == nullptr) {
        return;
    }
    dev->iface.moe_cache_set_host_fill_mode(dev, direct);
}

bool ggml_backend_dev_moe_cache_host_pool_verdict(ggml_backend_dev_t dev, char * state, size_t state_len,
        int * slots, int * n_experts, double * coverage_pct, char * fill_mode, size_t fill_len) {
    if (dev == nullptr || dev->iface.moe_cache_host_pool_verdict == nullptr) {
        return false;
    }
    return dev->iface.moe_cache_host_pool_verdict(dev, state, state_len, slots, n_experts, coverage_pct,
                                                  fill_mode, fill_len);
}

// wip/apu-expert-gtt P2: the GTT expert store (see ggml-backend-impl.h for the contract).
ggml_backend_buffer_type_t ggml_backend_dev_gtt_store_open(ggml_backend_dev_t dev, size_t extent_bytes, const char * source) {
    if (dev == nullptr || dev->iface.gtt_store_open == nullptr) {
        return nullptr;
    }
    return dev->iface.gtt_store_open(dev, extent_bytes, source);
}

void ggml_backend_dev_gtt_store_report(ggml_backend_dev_t dev, size_t filled_bytes, int n_tables, int64_t n_slots) {
    if (dev == nullptr || dev->iface.gtt_store_report == nullptr) {
        return;
    }
    dev->iface.gtt_store_report(dev, filled_bytes, n_tables, n_slots);
}

bool ggml_backend_dev_gtt_store_arena(ggml_backend_dev_t dev, size_t extent_bytes,
                                      const int * pinned_layers, int n_pinned_layers) {
    if (dev == nullptr || dev->iface.gtt_store_arena == nullptr) {
        return false;
    }
    return dev->iface.gtt_store_arena(dev, extent_bytes, pinned_layers, n_pinned_layers);
}

size_t ggml_backend_dev_gtt_store_free_bytes(ggml_backend_dev_t dev) {
    if (dev == nullptr || dev->iface.gtt_store_free_bytes == nullptr) {
        return SIZE_MAX;
    }
    return dev->iface.gtt_store_free_bytes(dev);
}

size_t ggml_backend_dev_gtt_store_arena_min(ggml_backend_dev_t dev) {
    if (dev == nullptr || dev->iface.gtt_store_arena_min == nullptr) {
        return 0;
    }
    return dev->iface.gtt_store_arena_min(dev);
}

bool ggml_backend_dev_mem_pool_separate(ggml_backend_dev_t dev) {
    // No answer = the pre-#439 assumption: a weight placed on the device is resident system RAM, so the
    // loader's fit arithmetic charges it against the host ceiling.  Keeping that default matters: the other
    // direction would let a backend nobody taught about pools drop the over-commit guard.
    if (dev == nullptr || dev->iface.mem_pool_separate == nullptr) {
        return false;
    }
    return dev->iface.mem_pool_separate(dev);
}

size_t ggml_backend_dev_gtt_store_lockable(ggml_backend_dev_t dev) {
    if (dev == nullptr || dev->iface.gtt_store_lockable == nullptr) {
        return SIZE_MAX;
    }
    return dev->iface.gtt_store_lockable(dev);
}

bool ggml_backend_dev_moe_cache_stats(ggml_backend_dev_t dev, int64_t * hits, int64_t * misses, int64_t * arena_bytes) {
    if (dev == nullptr || dev->iface.moe_cache_stats == nullptr) {
        return false;
    }
    return dev->iface.moe_cache_stats(dev, hits, misses, arena_bytes);
}

int ggml_backend_dev_moe_cache_band(ggml_backend_dev_t dev) {
    // TODO #59: see ggml_backend_dev_moe_cache_stats.
    if (dev == nullptr || dev->iface.moe_cache_band == nullptr) {
        return 0;
    }
    return dev->iface.moe_cache_band(dev);
}

bool ggml_backend_dev_moe_cache_rearm(ggml_backend_dev_t dev) {
    // OPEN 2 (TODO #42): re-arm the expert-cache arena after a compute-buffer drop returned the VRAM.
    if (dev == nullptr || dev->iface.moe_cache_rearm == nullptr) {
        return false;
    }
    return dev->iface.moe_cache_rearm(dev);
}

bool ggml_backend_dev_moe_cache_bimodal_enter(ggml_backend_dev_t dev) {
    if (dev == nullptr || dev->iface.moe_cache_bimodal_enter == nullptr) {
        return false;
    }
    return dev->iface.moe_cache_bimodal_enter(dev);
}

bool ggml_backend_dev_moe_cache_bimodal_active(ggml_backend_dev_t dev) {
    if (dev == nullptr || dev->iface.moe_cache_bimodal_active == nullptr) {
        return false;
    }
    return dev->iface.moe_cache_bimodal_active(dev);
}

void ggml_backend_dev_moe_cache_set_host_pool(ggml_backend_dev_t dev, bool on) {
    if (dev == nullptr || dev->iface.moe_cache_set_host_pool == nullptr) {
        return;
    }
    dev->iface.moe_cache_set_host_pool(dev, on);
}

void ggml_backend_dev_moe_cache_set_host_source(ggml_backend_dev_t dev, const void * tensor_data, const char * path, size_t offs, int n_experts, size_t host_bytes, size_t total_bytes) {
    if (dev == nullptr || dev->iface.moe_cache_set_host_source == nullptr) {
        return;
    }
    dev->iface.moe_cache_set_host_source(dev, tensor_data, path, offs, n_experts, host_bytes, total_bytes);
}

// wip/host-expert-master-drop (TODO #55): the buffer type a pool-backed (mapping-backed, NOT pinned) host
// expert master should use.  NULL when the backend keeps its pinned master (the default), so no caller
// changes behaviour unless the backend opts in.
ggml_backend_buffer_type_t ggml_backend_dev_moe_host_master_buft(ggml_backend_dev_t dev) {
    if (dev == nullptr || dev->iface.moe_host_master_buft == nullptr) {
        return nullptr;
    }
    return dev->iface.moe_host_master_buft(dev);
}

// Wrap an existing host pointer in a buffer of `buft` without owning it.  The buffer is built over the
// public CPU_Mapped machinery (whose free is a no-op and whose set/get operate on `tensor->data`, which is
// in host memory) and then re-typed, so the tensors placed in it look like any other buffer of `buft` to
// the scheduler while the bytes stay where the caller put them.  Requires a device-carrying host buft: a
// CPU buffer type has no device, and an op whose weight sits in it would be scheduled on the CPU backend
// instead of the GPU that owns the expert table.
ggml_backend_buffer_t ggml_backend_host_buffer_from_ptr(ggml_backend_buffer_type_t buft, void * ptr, size_t size, size_t max_tensor_size) {
    if (buft == nullptr || ptr == nullptr || size == 0) {
        return nullptr;
    }
    if (!ggml_backend_buft_is_host(buft) || ggml_backend_buft_get_device(buft) == nullptr) {
        return nullptr;
    }
    if (ggml_backend_buft_get_max_size(buft) < max_tensor_size) {
        return nullptr;
    }
    if ((uintptr_t) ptr % ggml_backend_buft_get_alignment(buft) != 0) {
        return nullptr;
    }
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    return buffer;
}

void ggml_backend_dev_slab_stage_set(ggml_backend_dev_t dev, bool arm) {
    // wip/slab-ring-region: arm/disarm the reserved staging region.  No-op when the backend has no
    // slab or no stage region (the hook is optional and zero-initialized).
    if (dev == nullptr || dev->iface.slab_stage_set == nullptr) {
        return;
    }
    dev->iface.slab_stage_set(dev, arm);
}

size_t ggml_backend_dev_slab_stage_region(ggml_backend_dev_t dev) {
    // wip/slab-ring-region (issue #164): 0 when the backend has no slab, no stage region, or never set the
    // hook -- how the caller tells "the ring can be armed here" from "the drop has nothing to do".
    if (dev == nullptr || dev->iface.slab_stage_region == nullptr) {
        return 0;
    }
    return dev->iface.slab_stage_region(dev);
}

void ggml_backend_dev_slab_set_stage_cap(ggml_backend_dev_t dev, size_t bytes) {
    // wip/slab-ring-region (issue #164): hand the context's auto-sized ring cap to the backend.  Optional
    // hook; a backend that is not the allocator owner (or never sets it) is a no-op.
    if (dev == nullptr || dev->iface.slab_set_stage_cap == nullptr) {
        return;
    }
    dev->iface.slab_set_stage_cap(dev, bytes);
}

bool ggml_backend_dev_slab_enabled(ggml_backend_dev_t dev) {
    // issue #164: report whether this device's slab is enabled.  Optional hook; a backend without a slab
    // reports false (the ring sizing then does not warn).
    if (dev == nullptr || dev->iface.slab_enabled == nullptr) {
        return false;
    }
    return dev->iface.slab_enabled(dev);
}

void ggml_backend_dev_slab_set_stage_unit(ggml_backend_dev_t dev, size_t bytes) {
    // wip/flash-next-prefill: one transport buffer's bytes.  Optional hook.
    if (dev == nullptr || dev->iface.slab_set_stage_unit == nullptr) {
        return;
    }
    dev->iface.slab_set_stage_unit(dev, bytes);
}

size_t ggml_backend_dev_slab_stage_slots(ggml_backend_dev_t dev) {
    // issue #164: the transport depth, so the context can size the region for one staged host-weight set per
    // buffer.  Optional hook; 0 means "unknown" and the caller falls back to the default depth.
    //
    // wip/flash-next-prefill: this hook is ALSO how the generic layers read the transport's ONE buffer count
    // without depending on the CUDA backend's header -- the scheduler's pipeline depth and the Meta backend's
    // per-device ring depth both take it from here, so they cannot drift from the region the slab carved.
    if (dev == nullptr || dev->iface.slab_stage_slots == nullptr) {
        return 0;
    }
    return dev->iface.slab_stage_slots(dev);
}

void ggml_backend_dev_slab_narrow_floor(ggml_backend_dev_t dev, size_t bytes) {
    // wip/slab-ring-region: pin the narrow (decode/verify) work floor.  Optional hook.
    if (dev == nullptr || dev->iface.slab_narrow_floor == nullptr) {
        return;
    }
    dev->iface.slab_narrow_floor(dev, bytes);
}

void ggml_backend_dev_slab_reserve_wide(ggml_backend_dev_t dev, size_t bytes) {
    // wip/first-prefill-latency: reserve the wide prefill work region.  Optional hook.
    if (dev == nullptr || dev->iface.slab_reserve_wide == nullptr) {
        return;
    }
    dev->iface.slab_reserve_wide(dev, bytes);
}

void ggml_backend_dev_slab_narrow2_floor(ggml_backend_dev_t dev, size_t bytes) {
    // wip/moe-verify-fusions (narrow-2): pin the MTP draft's COMPUTE region.  Optional hook; a backend
    // without a slab (or that never set it) is a no-op.
    if (dev == nullptr || dev->iface.slab_narrow2_floor == nullptr) {
        return;
    }
    dev->iface.slab_narrow2_floor(dev, bytes);
}

void ggml_backend_dev_slab_compute_narrow2(ggml_backend_dev_t dev, bool enable) {
    // wip/moe-verify-fusions (narrow-2): route this context's COMPUTE allocations to the pinned narrow-2
    // region.  Optional hook; a backend without a slab (or that never set it) is a no-op.
    if (dev == nullptr || dev->iface.slab_compute_narrow2 == nullptr) {
        return;
    }
    dev->iface.slab_compute_narrow2(dev, enable);
}

void ggml_backend_dev_slab_compute_plain(ggml_backend_dev_t dev, bool enable) {
    if (dev == nullptr || dev->iface.slab_compute_plain == nullptr) {
        return;
    }
    dev->iface.slab_compute_plain(dev, enable);
}

size_t ggml_backend_dev_slab_work_size(ggml_backend_dev_t dev) {
    // OPEN 2 (TODO #42): 0 when this backend has no movable-boundary slab (or never set the hook), which is
    // how the caller tells "no slab to reclaim the wide layout with" from "slab, and it is this wide".
    if (dev == nullptr || dev->iface.slab_work_size == nullptr) {
        return 0;
    }
    return dev->iface.slab_work_size(dev);
}

size_t ggml_backend_dev_slab_headroom_bytes(ggml_backend_dev_t dev) {
    // wip/fit-slab-accounting (Phase 1): 0 when this backend has no such consumer (or never set the hook),
    // which is how --fit tells "no slab headroom" from "reserve this much".
    if (dev == nullptr || dev->iface.slab_headroom_bytes == nullptr) {
        return 0;
    }
    return dev->iface.slab_headroom_bytes(dev);
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    // A tensor needs no `ggml` buffer to be read by a kernel: the MoE expert cache redirects a routed
    // `MUL_MAT_ID` weight to its own arena (a raw `cudaMalloc`) and drops `buffer` so the compute-buffer
    // padding clears cannot offset by the full expert count (see `moe_cache_get_table`).  Those clears all
    // read this as `== GGML_BACKEND_BUFFER_USAGE_COMPUTE`, so a null buffer must answer "not a compute
    // buffer" rather than abort -- the widening is to EVERY width in r258 (an identity table is served in
    // place in the prefill band too, so MMQ/MMB now take a buffer-less table), which would otherwise be a
    // null dereference in `ggml_cuda_mul_mat_q`.
    if (buffer == NULL) {
        return GGML_BACKEND_BUFFER_USAGE_ANY;
    }
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

template <typename cb_get_buffer>
static void ggml_backend_tensor_buft_groups(size_t n_tensors, cb_get_buffer && get_buffer, std::vector<std::vector<size_t>> & groups) {
    std::unordered_map<ggml_backend_buffer_type_t, size_t> buft_idx;
    groups.clear();
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t buf = get_buffer(i);
        auto it = buft_idx.find(buf->buft);
        if (it == buft_idx.end()) {
            buft_idx[buf->buft] = groups.size();
            groups.emplace_back();
        }
        groups[buft_idx[buf->buft]].push_back(i);
    }
}

static bool ggml_backend_tensor_batch_is_2d(
        const struct ggml_tensor * const * tensors,
        const size_t * offsets,
        const size_t * sizes,
        const size_t * data_offsets,
        size_t n_tensors,
        size_t * base_offset,
        size_t * size,
        size_t * stride_tensor,
        size_t * stride_data) {
    if (n_tensors <= 1) {
        return false;
    }

    const struct ggml_tensor * tensor = tensors[0];
    const size_t size0 = sizes[0];

    if (size0 == 0 || offsets[1] < offsets[0] || data_offsets[1] < data_offsets[0]) {
        return false;
    }

    const size_t stride_tensor0 = offsets[1] - offsets[0];
    const size_t stride_data0   = data_offsets[1] - data_offsets[0];

    for (size_t i = 1; i < n_tensors; i++) {
        if (tensors[i] != tensor || sizes[i] != size0) {
            return false;
        }
        if (offsets[i] != offsets[0] + i*stride_tensor0 || data_offsets[i] != data_offsets[0] + i*stride_data0) {
            return false;
        }
    }

    *base_offset   = offsets[0];
    *size          = size0;
    *stride_tensor = stride_tensor0;
    *stride_data   = stride_data0;

    return true;
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set_n(struct ggml_tensor * const * tensors, const void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<const void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (const char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor write out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.set_tensor_n != NULL) {
        buf->iface.set_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_set_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_set_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_set(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_get_n(const struct ggml_tensor * const * tensors, void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor read out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.get_tensor_n != NULL) {
        buf->iface.get_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_get_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_get_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_get(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (buf->iface.memset_tensor == NULL) {
        GGML_ASSERT(buf->iface.set_tensor != NULL && "memset not implemented by backend buffer");

        // fallback: write the value in chunks with set_tensor
        const std::vector<uint8_t> chunk(std::min(size, (size_t) 1024*1024), value);
        for (size_t chunk_offset = 0; chunk_offset < size; chunk_offset += chunk.size()) {
            ggml_backend_tensor_set(tensor, chunk.data(), offset + chunk_offset, std::min(size - chunk_offset, chunk.size()));
        }
        return;
    }

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

bool ggml_backend_buffer_get_tensor_split_plan(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,
        size_t offset, size_t size, struct ggml_backend_split_piece * pieces, size_t * n_pieces) {
    GGML_ASSERT(buffer != NULL);
    GGML_ASSERT(tensor != NULL);
    GGML_ASSERT(n_pieces != NULL);

    if (buffer->iface.get_tensor_split_plan != NULL) {
        return buffer->iface.get_tensor_split_plan(buffer, tensor, offset, size, pieces, n_pieces);
    }

    // no split (or a split this buffer does not describe): the whole window is ONE row block, read exactly as every
    // caller read it before the plan existed.  A NULL iface member is why this is append-only: no backend had to
    // learn about the plan, and a buffer that never sets it keeps the single-copy behaviour it always had.
    if (pieces != NULL) {
        if (*n_pieces < 1) {
            *n_pieces = 1;
            return false;
        }
        pieces[0] = { /* .device = */ 0, /* .dst_off = */ 0, /* .dst_pitch = */ size,
                      /* .src_off = */ offset, /* .src_pitch = */ size, /* .size = */ size, /* .n_rows = */ 1,
                      /* .mirrored = */ false };
    }
    *n_pieces = 1;
    return true;
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }
    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        ggml_host_alloc_desc desc{};
        desc.scope     = GGML_HOST_ALLOC_SCOPE_DEVICE;
        desc.size      = nbytes;
        desc.alignment = 4096;
        desc.portable  = true;
        desc.mapped    = true;
        desc.tag       = "tensor-copy";
        ggml_host_alloc_t alloc = ggml_host_alloc_new(&desc);
        void * data = alloc != nullptr ? ggml_host_alloc_host_ptr(alloc) : malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        if (alloc != nullptr) {
            ggml_host_alloc_free(alloc);
        } else {
            free(data);
        }
    }
}

void ggml_backend_tensor_copy_n(const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        GGML_ASSERT(ggml_are_same_layout(srcs[i], dsts[i]) && "cannot copy tensors with different layouts");
    }

    ggml_backend_buffer_t buf = dsts[0]->view_src ? dsts[0]->view_src->buffer : dsts[0]->buffer;
    bool same_buft = true;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        if (dst_buf->buft != buf->buft) {
            same_buft = false;
            break;
        }
    }

    // if cpy_tensor_n returns false, it must not have performed any copies
    if (same_buft && buf->iface.cpy_tensor_n != NULL) {
        if (buf->iface.cpy_tensor_n(buf, srcs, dsts, n_tensors)) {
            return;
        }
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_srcs;
            std::vector<ggml_tensor *> g_dsts;
            g_srcs.reserve(groups[g].size());
            g_dsts.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_srcs.push_back(srcs[i]);
                g_dsts.push_back(dsts[i]);
            }

            ggml_backend_tensor_copy_n(g_srcs.data(), g_dsts.data(), g_srcs.size());
        }
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_tensor_copy(srcs[i], dsts[i]);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

// elapsed milliseconds between two event records (a first, b second); negative when b was recorded before
// a.  Both events must have completed before the query.  Backend-provided (device iface hook); the
// two events must come from the same backend family.
bool ggml_backend_event_elapsed_time(ggml_backend_event_t a, ggml_backend_event_t b, double * ms) {
    if (a == NULL || b == NULL || a->device == NULL || b->device == NULL ||
        a->device->iface.event_elapsed_time == NULL) {
        return false;
    }
    return a->device->iface.event_elapsed_time(a->device, b->device, a, b, ms);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
    /* .get_tensor_split_plan = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

// r220: per-copy events for the cross-backend input copies (see `ggml_backend_sched_next_copy_event`).
// Must exceed the copies queued between two host synchronizations, because a slot is only re-recorded
// after its previous record has completed.
#ifndef GGML_SCHED_COPY_EVENTS
#define GGML_SCHED_COPY_EVENTS 16
#endif

struct ggml_backend_sched_split_input {
    struct ggml_tensor * tensor;
    struct ggml_tensor * copy; // copy of tensor when n_copies == 1, a host weight can have a copy in each split
    bool is_split_copy;        // true if this split owns its own copy (not shared across splits)
    bool requires_copy;        // for split-local copies, true if a computed node in this split reads it
};

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_backend_sched_split_input * inputs;
    int n_inputs;
    int inputs_capacity;
    // per input: event recorded on the producer backend after an eager copy of this input (NULL: copy lazily)
    ggml_backend_event_t * input_events;
    int input_events_capacity;
    // graph view of this split
    struct ggml_cgraph graph;
    // wip/flash-next-prefill: this split carries a stageable host-weight set (host weights that are not left to
    // the gather, at a width the staging gate allows).  For a backend with a per-device staged transport (the
    // Meta backend under `-sm tensor`, which has `stage_input` and no backend slots) this is the ONLY way its
    // staged path is reached; the pipeline does not run there.
    bool stage_ok;
    // the token count of a split that holds a tiny-K (hyper-connection) matmul, from sched_graph_n_tokens; -1: none
    // (sched_stage_batch_tokens keeps its first-node read)
    int64_t n_tokens_hc;
};

// the graph token-count rule shared with ggml_cuda_graph_n_tokens (defined with sched_stage_batch_tokens); its K bound
static const int64_t SCHED_GRAPH_TINY_K = 16;
static bool    sched_graph_has_tiny_k(const struct ggml_cgraph * cgraph);
static int64_t sched_graph_n_tokens(const struct ggml_cgraph * cgraph);
static void    sched_tiny_k_seen(void);

// GGML_SCHED_MOE_IDENTITY_NOSPLIT (default on; =0 disables): one decode-band routed host weight the split pass left
// OUT of the split inputs because the backend serves it from an identity arena.  src0 stays the host master (never
// swapped).
struct ggml_backend_sched_moe_ns {
    struct ggml_tensor * node;
    struct ggml_tensor * master;
    int                  bid;
    bool                 served;   // the last pre-compute re-check answer
};

// The staging transport's buffer count is at most GGML_SCHED_PIPE_MAX_BUFS (the scheduler's per-buffer arrays are
// indexed by it), and the pipeline occupies backend stage slots 0..n-1 of the backend's stage array.
#define GGML_SCHED_PIPE_MAX_BUFS 4

// wip/flash-next-prefill: the pipeline's stageable-SPLIT list, per graph execution and per scheduler (optional block
// 0100's pair path drives two schedulers, so it cannot be a stack array in the loop's function).  One entry per split
// that carries a stageable host-weight set, and a split is one layer's routed tables, so the ceiling is ~(host-expert
// MoE layers x roles that do not fuse): the deepest shapes measured are Flash-Next at 144 (48 layers x 3) and
// 122B-A10B at 120.  A shape past the cap loses the pipeline for its TAIL -- those splits take the serial upload, the
// unstaged path this transport exists to replace -- which is why filling it warns once instead of being silent.
#define GGML_SCHED_PIPE_SPLITS 512

struct ggml_backend_sched {
    int64_t stage_min_tokens; // the staging width gate set by the owner, 0: calibrate it from the link
    bool    offload_all;      // set by the owner: ops with host weights run on the device at any batch size

    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;
    // GGML_SCHED_DEFER_ALLOC_SYNC: the last alloc_splits skipped the full multi-device sync on a non-growing re-point,
    // so the blocking split-input copy fallbacks must wait for every recorded copy-slot event on their destination
    // backend instead of only the current slot's event
    bool defer_alloc_sync_active;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids;   // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;        // [hash_set.size][n_backends][n_copies]
    bool                * hv_tensor_requires_copy; // [hash_set.size] decides if input needs to be copied to each split
    int                 * hv_tensor_split_ids;     // [hash_set.size] the split that produced the tensor (-1: not a split node)

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];

    // r220: per-copy events for `cpy_tensor_async_nowait`, keyed by the SOURCE backend (the event is
    // recorded on the source stream).  One event per queued copy, so no consumer wait is ever re-bound
    // to a later record; `copy_event_used` guards the ring wrap (see the iface comment).
    ggml_backend_event_t copy_events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_COPY_EVENTS];
    int copy_event_next[GGML_SCHED_MAX_BACKENDS];
    int copy_event_used[GGML_SCHED_MAX_BACKENDS];

    // block 0019 (two-lane-prefill): copy graph inputs that live in host memory to the split backend with a
    // stream-ordered async copy instead of a host wait + synchronous copy (ggml_backend_sched_set_async_inputs);
    // the caller guarantees the host data is not modified before the graph has been computed
    bool async_inputs;
    // block 0019 (two-lane-prefill): issue each cross-backend copy right after the split that produces its source
    // (ggml_backend_sched_set_eager_copies), on the delivery's per-copy ring event above
    bool eager_copies;
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    ggml_backend_sched_copy_callback callback_copy;
    void * callback_copy_user_data;

    ggml_backend_sched_realloc_callback callback_realloc;
    void * callback_realloc_user_data;

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    // Op-offload H2D staging (issue #50 WIP): overlap host->device weight uploads with compute.
    // wip/flash-next-prefill: the staging transport is a PIPELINE of one to three buffers, each sized ONCE to the
    // largest host-weight set of the graph, filled one set ahead and consumed IN PLACE (the split input's `data`
    // points at its offset inside the buffer, so nothing is drained).  The buffers are backend stage slots
    // 0..pipe_n_buf-1, with one done/free event pair each; the count comes from `sched_pipe_choose_bufs` (0..3,
    // re-derived per graph on slab-inactive devices).
    bool    pipe_on;
    size_t  pipe_size;                             // bytes per buffer (the largest set seen, grown once)
    void *  pipe_base[GGML_SCHED_PIPE_MAX_BUFS];   // the buffers (backend stage slots 0..n-1)
    int     pipe_backend[GGML_SCHED_PIPE_MAX_BUFS];// which backend owns each buffer (device-local!)
    int     pipe_n_ent[GGML_SCHED_PIPE_MAX_BUFS];  // entries laid out in each buffer
    int     pipe_cur;                              // buffer being consumed by the current split
    int     pipe_n_buf;                            // 0..3, re-derived per graph on slab-inactive devices
    int     pipe_host[GGML_SCHED_PIPE_SPLITS];     // the splits carrying a stageable host-weight set (this graph)
    int     pipe_n_host;                           // how many of `pipe_host` are used
    bool    pipe_held;                             // the buffers are currently allocated (released at decode)
    int     pipe_cap_logged_legacy;                // last logged cap transition (legacy -> chosen), -1 if none
    int     pipe_cap_logged_chosen;
    // wip/flash-next-prefill: has a PREVIOUS graph been a wide (prefill) one?  The selector needs it because the
    // FIRST wide ubatch pays the whole fill with nothing to overlap it (measured, a 5 218-token prompt in one
    // ubatch: staged 1266 t/s against the gather's 1612, decode 48.3 against 50.2), while an 89k prompt (11
    // ubatches) reads 2445 against 2108.  So the first wide graph keeps the gather and the staged transport takes
    // over from the second.
    bool    pipe_wide_prev;                        // a wide graph has already been executed
    bool    pipe_wide_cur;                         // ... and this one is wide
    // issue #368: the MEASURED alternative to the exposure model.  `tr_gather_bpt` is the largest host-bytes-per-token
    // any wide graph's device gather has been observed to pull (a snapshot delta over the graph's tokens), i.e. the
    // read a staged whole-table fill would replace.  The exposure model can only guess at it from COVERAGE, which is
    // the capacity the arena keeps and not the hit rate the routing achieves: on a shape whose routing concentrates,
    // the gather reads a small fraction of the exposed set and the model stages a transport that moves many times
    // more.  Monotone (max), so the answer cannot flap as the width changes.
    int64_t tr_gather_bpt;                         // 0 = nothing measured yet
    int64_t tr_gather_tok;                         // the width it was measured at (a sample is kept only when WIDER)
    int64_t tr_read0;                              // the gather-read counter at the start of this graph (-1 = n/a)
    int64_t tr_read_prev;                          // the counter at the start of the PREVIOUS graph
    int64_t tr_tok_prev;                           // the previous graph's widest hosted-set token count
    bool    tr_gathered_cur;                       // this graph let the gather take an offloaded expert table
    bool    tr_gathered_prev;                      // ... and the previous graph did (sampled at this graph's start)
    // `orig` is the copy tensor's OWN data pointer, recorded when a staged split repoints `dst` into the ring
    // buffer and put back once that split's compute has been ENQUEUED (`sched_pipe_unrepoint`).  A copy tensor is
    // a PERSISTENT scheduler tensor: left repointed, the next pass that does not stage this input copies into the
    // ring buffer's address instead of its own buffer -- which is outside that buffer's allocation as soon as the
    // ring is released at decode, so the copy fails (hipMemcpyAsync: invalid argument) or lands in a slot another
    // table is being filled into (issue #427).
    struct pipe_ent { struct ggml_tensor * dst; size_t off; size_t size; void * orig; } pipe_ent[GGML_SCHED_PIPE_MAX_BUFS][64];
    bool    stage_enabled;
    // wip/moe-expert-cache: device-side expert gather for offloaded `MUL_MAT_ID` uploads (0 = off, 1 = pool-backed
    // tables above the cache band (default), 2 = force).  `GGML_SCHED_DEVGATHER`.
    int     devgather_mode;
    struct ggml_backend_event * stage_done_ev[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_PIPE_MAX_BUFS];   // one per buffer
    struct ggml_backend_event * stage_free_ev[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_PIPE_MAX_BUFS];

    int debug;

    // graph size of the current and the previous scheduling, used by the realloc callback and for debugging
    // graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int graph_size;
    int prev_graph_size;

    size_t nodes_capacity; // size of node_backend_ids, leaf_backend_ids and their prev_ copies

    int debug_realloc;

    // inputs of the next split read from the backend of the current split before it computes, see ggml_backend_sched_prefetch_inputs
    ggml_backend_event_t prefetch_events[GGML_SCHED_MAX_BACKENDS]; // created on first use, NULL if the backend has no events
    bool                 prefetch_tried [GGML_SCHED_MAX_BACKENDS];

    // backends that take host inputs with set_tensor_async, see ggml_backend_dev_caps
    bool fast_async_host_input[GGML_SCHED_MAX_BACKENDS];
    struct ggml_tensor * prefetched[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_prefetched;
    int prefetch_split;     // the split that reads the prefetched inputs
    int prefetch_backend_id; // the backend that copies them

    // GGML_SCHED_MOE_IDENTITY_NOSPLIT: routed host weights the split pass left out of the split inputs (no
    // input_cpy, no per-layer split boundary).  One entry per collapsed consumer of the CURRENT graph; rebuilt by
    // every split pass.
    struct ggml_backend_sched_moe_ns * moe_ns;
    int                                moe_ns_n;
    int                                moe_ns_cap;
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_backend_sched_split_input *) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_backend_sched_split_input));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_backend_sched_split_input));
        GGML_ABORT("failed to grow split inputs container");
    }
    const int old_cap = split->inputs_capacity;
    split->inputs = pnew;
    split->inputs_capacity = new_cap;
    auto * enew = (ggml_backend_event_t *) realloc((void *) split->input_events, new_cap * sizeof(ggml_backend_event_t));
    if (enew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(ggml_backend_event_t));
        GGML_ABORT("failed to grow split input events container");
    }
    split->input_events = enew;
    split->input_events_capacity = new_cap;
    memset(enew + old_cap, 0, (new_cap - old_cap) * sizeof(ggml_backend_event_t));
}

static struct ggml_tensor * ggml_backend_sched_split_input_copy(ggml_backend_sched_t sched, const struct ggml_backend_sched_split * split, int i) {
    if (sched->n_copies == 1) {
        return split->inputs[i].copy;
    }
    return tensor_copy(split->inputs[i].tensor, split->backend_id, sched->cur_copy);
}

static bool ggml_backend_sched_split_input_requires_copy(ggml_backend_sched_t sched, const struct ggml_backend_sched_split_input * split_input) {
    if (split_input->is_split_copy) {
        return split_input->requires_copy;
    }
    return sched->hv_tensor_requires_copy[hash_id(split_input->tensor)];
}

static bool ggml_backend_sched_is_host_weight(const struct ggml_tensor * t) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf != NULL &&
        ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(buf);
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static bool meta_dev_contains(ggml_backend_dev_t meta_dev, ggml_backend_dev_t simple_dev) {
    if (meta_dev == nullptr || !ggml_backend_dev_is_meta(meta_dev)) {
        return false;
    }
    const size_t n = ggml_backend_meta_dev_n_devs(meta_dev);
    for (size_t i = 0; i < n; i++) {
        if (ggml_backend_meta_dev_simple_dev(meta_dev, i) == simple_dev) {
            return true;
        }
    }
    return false;
}

static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    // skip FLASH_ATTN_QSA since the idx/mask tensors are too small to choose a backend based on them
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_QSA;

    // skip INDEXER_TOPK since the cell map / mask tensors are too small to choose a backend based on them
    allow = allow && tensor->op != GGML_OP_INDEXER_TOPK;

    allow = allow && tensor->op != GGML_OP_INDEXER_SCORE;
    allow = allow && tensor->op != GGML_OP_INDEXER_FILL;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    // A per-device host buffer type names the device that owns the weight (the pinned
                    // host buffers are per device: ggml_backend_cuda_device_get_host_buffer_type).
                    // Offload to that device so a host-resident MoE expert op runs on its own layer's
                    // GPU; otherwise the first backend that can offload wins and `-sm layer` routes
                    // every host-expert op to device 0.
                    ggml_backend_dev_t src_buft_dev = ggml_backend_buft_get_device(src->buffer->buft);
                    for (int b = 0; b < src_backend_id; b++) {
                        ggml_backend_dev_t bdev = ggml_backend_get_device(sched->backends[b]);
                        // `-sm tensor`: the split backend is a Meta device that wraps the real GPUs, so
                        // a per-device host buffer's device is never the backend's own device.  Accept a
                        // Meta device that contains it, otherwise the split's offload is skipped and the
                        // host-resident MoE expert op falls back to the CPU (never what we want -- the
                        // CPU path is ~2x slower and the expert cache cannot engage).
                        if (src_buft_dev != nullptr && bdev != src_buft_dev && !meta_dev_contains(bdev, src_buft_dev)) {
                            continue;
                        }
                        if (ggml_backend_supports_op(sched->backends[b], tensor) &&
                            (sched->offload_all || ggml_backend_offload_op(sched->backends[b], tensor))) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j].tensor->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j].tensor)));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                size_t src_id = ggml_hash_find(&sched->hash_set, src);
                int src_backend_id = (src_id != GGML_HASHSET_FULL && ggml_bitset_get(sched->hash_set.used, src_id))
                    ? sched->hv_tensor_backend_ids[src_id] : -1;
                ggml_backend_t src_backend = src_backend_id != -1 ? sched->backends[src_backend_id] : NULL;
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

// the graph input a tensor ultimately refers to, following view chains, or NULL if it is not (a
// view of) a graph input.  The recurrent-state copy, for one, is only ever read through views.
static struct ggml_tensor * ggml_backend_sched_graph_input(struct ggml_tensor * t) {
    while (t != NULL) {
        if (t->flags & GGML_TENSOR_FLAG_INPUT) {
            return t;
        }
        t = t->view_src;
    }
    return NULL;
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    if (buft != NULL && ggml_backend_buft_is_host(buft) && sched->n_copies <= 1 &&
            ggml_backend_sched_graph_input(t) != NULL) {
        // A graph input that lives in host memory is written by the host thread.  On a device
        // that accepts host buffers (an APU with info.devices[].integrated set), the scheduler
        // would otherwise let the compute backend read it in place: the next ubatch's
        // set_inputs then races the in-flight compute and a torn value can turn an index into an
        // out-of-bounds store (k_set_rows MEMORY_APERTURE_VIOLATION on gfx1151, and the #15034
        // corrupted output before that).  Force the split-input copy so the device reads a
        // stream-ordered device buffer.  Weights are unaffected: they are never
        // GGML_TENSOR_FLAG_INPUT, so zero-copy host weights (the input embeddings) keep working.
        // The view chain is resolved because an input can be reached only through a view - the
        // recurrent-state copy, for one, is.
        return false;
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
// wip/moe-expert-cache: the layer index a weight tensor belongs to, parsed from its `blk.<N>.` name.
// Used only to find which device OWNS a layer when deciding where a host-weight op should run.

// Prefill routed MoE up+gate pair merge (default on): merges same-layer prefill `MUL_MAT_ID`
// up+gate pairs sharing activation input and routing ids into one split so backend fused
// gate+up+SwiGLU kernels (`ggml_cuda_mul_mat_q_pair_try_fuse`) can fire under `-cmoe`.
// `GGML_SCHED_PREFILL_MOE_MERGE=0` restores legacy per-op prefill splitting for A/B and bisection.
static bool sched_prefill_moe_merge(void) {
    static const bool on = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_PREFILL_MOE_MERGE");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

// The MoE expert cache's decode/verify band on `backend`: routed MUL_MAT_ID batches up to this many tokens are
// taken over by the cache instead of the ids readback + used-expert copy.  The backend owns the value (the CUDA
// cache clamps it to its routed-expert MMVQ band per device); a backend without the hook keeps the historical 8.
static int64_t sched_moe_cache_band(ggml_backend_t backend) {
    return backend->iface.moe_cache_band != NULL ? backend->iface.moe_cache_band(backend) : 8;
}

static bool sched_split_after_moe_down(void);

// wip/moe-expert-cache: a second consumer of an expert table this split already stages gets a split of
// its own (see the split loop in `ggml_backend_sched_split_graph`).  Fold (r96, PR #186): default on.
// `GGML_SCHED_MOE_DUP_SPLIT=0` restores the pre-r96 merged split, for A/B and bisection.
static bool sched_moe_dup_split(void) {
    static const bool on = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_MOE_DUP_SPLIT");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// Default ON: let the split pass leave a decode-band routed host weight the backend serves from an identity arena
// out of the split inputs (no input_cpy, no split boundary).  `GGML_SCHED_MOE_IDENTITY_NOSPLIT=0` is the kill switch.
static bool sched_moe_identity_nosplit(void) {
    static const bool on = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_MOE_IDENTITY_NOSPLIT");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// Diagnostic (GGML_SCHED_MOE_NOSPLIT_FORCE_FALLBACK=<count>): make the first <count> compute passes of a collapsed
// graph treat every uncopied table as unserved, to exercise the scheduler-side fallback (served flip + split graph
// uid renewal) deterministically.  SIMULATION ONLY: the backend hook is not re-asked, CUDA-side
// moe_cache_table_serves stays true and mm.cu per-op staging is NOT reached (that needs a real arena invalidation
// or stand-down on the CUDA side).
static bool sched_moe_nosplit_force_fallback(void) {
    static int remaining = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_MOE_NOSPLIT_FORCE_FALLBACK");
        const int n = e != nullptr ? atoi(e) : 0;
        return n > 0 ? n : 0;
    }();
    if (remaining <= 0) {
        return false;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: diagnostic GGML_SCHED_MOE_NOSPLIT_FORCE_FALLBACK: simulating scheduler-side fallback "
                      "(served=false + graph.uid renewal) for %d compute pass(es); CUDA table_serves / mm.cu staging "
                      "are not exercised\n", __func__, remaining);
    }
    remaining--;
    return true;
}

static int moe_name_layer(const struct ggml_tensor * t) {
    if (t->name[0] == '\0') {
        return -1;
    }
    const char * p = strstr(t->name, "blk.");
    if (p == NULL) {
        return -1;
    }
    return atoi(p + 4);
}

// True when the op reads a host-resident weight (in any source slot).
// Issue #655: a host-weight lookup (upstream llama_moe_cache's GET_ROWS over a host `slot_map`)
// whose index tensor is computed in the same split has the same boundary problem as a routed
// op below; the split has to start AT the lookup, after the index chain.
static bool sched_node_reads_host_weight(const struct ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const struct ggml_tensor * src = node->src[j];
        if (src == NULL || src->buffer == NULL ||
            src->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !ggml_backend_buffer_is_host(src->buffer)) {
            continue;
        }
        return true;
    }
    return false;
}

// The layer of the host-resident expert weight a routed op reads, or -1 when the op has none.
// Issue #129: a routed op whose routing ids are computed by its own split cannot prune its
// upload (the ids are uninitialised when that split's inputs are copied), so the split has to
// start AT the op -- after the router chain (see `ggml_backend_sched_split_graph`).
static int sched_host_weight_layer(const struct ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const struct ggml_tensor * src = node->src[j];
        if (src == NULL || src->buffer == NULL ||
            src->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !ggml_backend_buffer_is_host(src->buffer)) {
            continue;
        }
        return moe_name_layer(src);
    }
    return -1;
}

// Record one routed host weight the split pass left out of the split inputs (see sched_moe_identity_nosplit).
static void sched_moe_nosplit_push(ggml_backend_sched_t sched, struct ggml_tensor * node, int bid) {
    if (sched->moe_ns_n >= sched->moe_ns_cap) {
        const int cap = sched->moe_ns_cap > 0 ? 2 * sched->moe_ns_cap : 256;
        sched->moe_ns = (struct ggml_backend_sched_moe_ns *) realloc(sched->moe_ns, cap * sizeof(*sched->moe_ns));
        GGML_ASSERT(sched->moe_ns != NULL);
        sched->moe_ns_cap = cap;
    }
    sched->moe_ns[sched->moe_ns_n++] = { node, node->src[0], bid, true };
}

void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // wip/moe-expert-cache: rebalance host-weight ops onto the device that OWNS their layer.
    //
    // A host-resident WEIGHT (the `-ncmoe` experts) makes its op runnable on ANY GPU, and pass 1 has to
    // pick one blindly - so the lowest-index GPU wins and every such op serialises onto device 0.
    // Observed under `-sm layer` with 2 GPUs: all 120 offloaded MoE ops on device 0, device 1 idle, and a
    // cross-device copy in and out for every layer-1 op - the cached 2-GPU path measured SLOWER than the
    // 1-GPU one (Q4_K_M 44.62 vs 56.21 t/s, Q8_0 42.39 vs 52.06).
    //
    // The owning device cannot be read from the op's own data inputs here: at this point they are still
    // unassigned (-1) and pass 4 below would only drag them onto whichever device pass 1 happened to
    // pick.  It is read from the layer's DEVICE-RESIDENT weights instead - the layer split places every
    // non-expert tensor of layer L on L's device, so their buffer type identifies the owner.  This is a
    // pure scheduling decision: no arithmetic changes.
    int layer_dev[512];
    for (int i = 0; i < 512; i++) {
        layer_dev[i] = -1;
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * t = graph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * w = t->src[j];
            if (w == NULL || w->buffer == NULL || w->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                continue;
            }
            if (ggml_backend_buffer_is_host(w->buffer)) {
                continue;   // the offloaded experts themselves
            }
            const int L = moe_name_layer(w);
            if (L < 0 || L >= 512 || layer_dev[L] >= 0) {
                continue;
            }
            for (int b = 0; b < sched->n_backends; b++) {
                if (sched->bufts[b] == w->buffer->buft) {
                    layer_dev[L] = b;
                    break;
                }
            }
        }
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id < 0 || *node_backend_id == sched->n_backends - 1) {
            continue;   // unassigned (-1), or on the CPU (the last backend) - nothing to rebalance
        }
        int  layer = -1;
        bool host_weight = false;
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * s2 = node->src[j];
            if (s2 == NULL || s2->buffer == NULL || s2->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                continue;
            }
            if (!ggml_backend_buffer_is_host(s2->buffer)) {
                host_weight = false;   // a device-resident weight: leave the normal choice alone
                break;
            }
            host_weight = true;
            layer = moe_name_layer(s2);
            break;
        }
        if (!host_weight || layer < 0) {
            continue;
        }
        // The rebalance serves the decode/verify band (the cache).  At prefill widths it splits the
        // offloaded expert uploads across devices and breaks the staging pipeline: measured -42 % on
        // `-sm layer` ncmoe 40 ub8192 (4511 -> 2625) and -15..-24 % on `-sm tensor`, against pass 1's
        // all-on-device-0 assignment.  Leave prefill on the pass-1 choice.
        if (node->op == GGML_OP_MUL_MAT_ID && node->ne[2] > sched_moe_cache_band(sched->backends[*node_backend_id])) {
            continue;
        }
        const int dst = layer_dev[layer];
        if (dst < 0 || dst == *node_backend_id || dst == sched->n_backends - 1 ||
            !ggml_backend_supports_op(sched->backends[dst], node) ||
            !ggml_backend_offload_op(sched->backends[dst], node)) {
            continue;
        }
        *node_backend_id = dst;
        SET_CAUSE(node, "4.reb");
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL) {
            const int view_backend_id = tensor_backend_id(node->view_src);
            if (view_backend_id != -1 && (*cur_backend_id == -1 || !ggml_backend_sched_buffer_supported(sched, node->view_src, *cur_backend_id))) {
                // An in-place result must be written to the original buffer even if the scheduler copies its inputs.
                *cur_backend_id = -1;
                ggml_backend_sched_set_if_supported(sched, node, view_backend_id, cur_backend_id);
                for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
                    if (ggml_backend_sched_buffer_supported(sched, node->view_src, b)) {
                        ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
                    }
                }
                GGML_ASSERT(*cur_backend_id != -1);
                SET_CAUSE(node, "4.vsrc");
            }
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        const struct ggml_tensor * cur_moe_src1 = NULL;
        const struct ggml_tensor * cur_moe_src2 = NULL;
        split->n_inputs = 0;
        split->n_tokens_hc = -1;
        int cur_backend_id = split->backend_id;
        // wip/moe-expert-cache: the layer of the routed expert weights the current split already owns.
        // Used to keep the gate/up/down (and the GLU between them) of ONE layer in one split - see the
        // `need_new_split` suppression below.
        int cur_moe_layer = -1;
        // WIP STEP 6 bit 6: forced split boundary after a routed host-weight down projection.
        // Only the staging pipeline gains from the early split; a gather/serial scheduler would just pay
        // the extra split.  Issue #669 also measured a large regression on pool-backed host tables
        // (`--host-experts pool`), whose fill is the host-pool path rather than the copy-engine pinned
        // upload the split was tuned for, so the split is limited to non-pool-backed (pinned) masters.
        const bool split_after_down = sched->pipe_on && sched_split_after_moe_down();
        bool force_split_after = false;
        int n_down_splits = 0;
        // A decode-band routed op whose host expert table the backend serves from an identity arena reads that
        // arena with the raw routing ids, so the scheduler's input_cpy carries nothing and the per-layer split
        // boundary it forces buys nothing.  Such a weight is left OUT of the split inputs: the op keeps the host
        // master as src0 and the backend resolves it to the arena through the explicit moe_cache_identity_nosplit
        // hook.  The answer is cached per (weight, backend, width) for this pass so the boundary test and the
        // input loop always agree.
        sched->moe_ns_n = 0;
        const bool ns_on = sched_moe_identity_nosplit();
        struct ns_answer_t { const struct ggml_tensor * w; int bid; int64_t n_tok; bool ok; };
        std::vector<ns_answer_t> ns_seen;
        auto ns_src = [&](struct ggml_tensor * node, int j, int bid) -> bool {
            if (!ns_on || j != 0 || node->op != GGML_OP_MUL_MAT_ID || bid < 0 || bid >= sched->n_backends - 1) {
                return false;
            }
            struct ggml_tensor * w = node->src[0];
            if (w == NULL || w->view_src != NULL || w->buffer == NULL ||
                ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                !ggml_backend_buffer_is_host(w->buffer)) {
                return false;
            }
            ggml_backend_t be = sched->backends[bid];
            if (be->iface.moe_cache_identity_nosplit == NULL || node->ne[2] > sched_moe_cache_band(be) ||
                !ggml_backend_offload_op(be, node)) {
                return false;
            }
            for (const ns_answer_t & a : ns_seen) {
                if (a.w == w && a.bid == bid && a.n_tok == node->ne[2]) {
                    return a.ok;
                }
            }
            const bool ok = be->iface.moe_cache_identity_nosplit(be, w, node->ne[2], 0, 0, -1, 0, NULL, 0);
            ns_seen.push_back({ w, bid, node->ne[2], ok });
            return ok;
        };
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // WIP STEP 6 bit 6: remember a routed host-weight projection before its src0 is replaced
            // by the split's input copy below.  The split is closed after this node.  Identify the down
            // table by NAME (`ffn_down`), not by K > N: Flash-Next and Qwen4 both have n_ff < n_embd,
            // so their gate/up tables match K > N and their real down table does not (issue #669,
            // @briansp2020).  On the cache-off (streamed host-table) path close a split after EVERY
            // routed host-weight op (gate, up and down): the name rule alone merges gate+up into a
            // larger single-split set, which regresses a pinned low-VRAM shape (issue #676, @zbldr).
            // With the delivery cache active keep the name-based down split, which measured slightly
            // better there.  Skip pool-backed tables: their fill path does not gain from the split
            // and regresses there.
            const int64_t cache_band = sched_moe_cache_band(sched->backends[node_backend_id]);
            const ggml_backend_dev_t node_dev = ggml_backend_get_device(sched->backends[node_backend_id]);
            const bool split_every_host_mmid = node_dev != NULL && node_dev->iface.moe_cache_band != NULL &&
                                               ggml_backend_dev_moe_cache_band(node_dev) <= 0;
            const bool is_down_host_mmid = split_after_down &&
                    node->op == GGML_OP_MUL_MAT_ID && node->src[0] != NULL && node->src[1] != NULL &&
                    node_backend_id < sched->n_backends - 1 &&
                    ggml_backend_sched_is_host_weight(node->src[0]) &&
                    (strstr(node->src[0]->name, "ffn_down") != NULL || split_every_host_mmid) &&
                    node->ne[2] > cache_band &&
                    !(sched->backends[node_backend_id]->iface.moe_cache_pool_backed != NULL &&
                      sched->backends[node_backend_id]->iface.moe_cache_pool_backed(
                          sched->backends[node_backend_id], node->src[0]));

            // check if we should start a new split based on the sources of the current node
            // this also applies to a split without inputs, e.g. one that follows a split that only writes to a host buffer
            bool need_new_split = force_split_after;
            const bool forced_split = force_split_after;
            force_split_after = false;
            // `split->n_inputs > 0`, NOT upstream's `split_has_nodes`: the host-expert staging below is
            // only valid for a split that already has an input copy to reuse (see the issue-#129 note
            // further down), and upstream's broader test starts a new split one node earlier, which
            // changes which split stages the weights.  Measured: with `split_has_nodes` the
            // `MOE_EXPERT_CACHE_MIB=0` (streamed) arm of 35B-A3B Q8_0 reads different text from the
            // arena arm, while r327 -- which has this condition -- reads one text on both.
            // WIP STEP 6 bit 6: when a forced mid-split boundary leaves a split with no inputs, still
            // start a new split at the next host-weight op (otherwise it would merge the next up table
            // into the tail split).
            int  next_moe_layer = -1;
            if (node_backend_id == cur_backend_id &&
                    (split->n_inputs > 0 || (split_after_down && split->i_start < i))) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
                    if (src_buf != NULL && src_buf->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            if (ns_src(node, j, cur_backend_id)) {
                                continue;   // P7a: read in place from the identity arena, no copy and no boundary
                            }
                            // wip/moe-expert-cache: a cache-managed routed expert op (the decode MoE) reads
                            // the cache arena at runtime - the scheduler's `input_cpy` is never filled (the
                            // backend hook takes it over) and only exists to carry the tensor's split state.
                            // Splitting at every one of them fragments the graph into ~3 micro-splits per layer
                            // (122 vs 2 at `-ncmoe 0`), which both starves the GPU with per-op host dispatches
                            // and puts the gate and up in different child graphs so the gate+up+GLU fusion can
                            // never fire.  Keep one layer's routed ops together (the split boundary at the
                            // layer change still lets the input copies be reused across layers).
                            // `ggml_backend_offload_op` is true for a decode `MUL_MAT_ID` exactly when the
                            // cache is enabled (the CUDA offload relaxation), so it is the cache-active test.
                            const bool is_mmid = j == 0 && node->op == GGML_OP_MUL_MAT_ID;
                            const bool offload_ok = is_mmid && ggml_backend_offload_op(sched->backends[cur_backend_id], node);
                            const int L = offload_ok ? moe_name_layer(src) : -1;
                            // Fold (r96, PR #186): a second `MUL_MAT_ID` consumer of the expert weights
                            // this split already stages (qwen4exp's full-row MTP export tail next to the
                            // gathered logits tail) starts a split of its own.  The re-registration path
                            // in the input pass then stages the weights again for that consumer's own
                            // routing, which is ready by then.  This is required for correctness as well
                            // as throughput: in one merged split the second consumer reads the arena
                            // slots staged for the first consumer's routing (or a table copy that the
                            // guarded fast paths declined to prune), which silently corrupts the result
                            // on `-sm layer` + `-ncmoe` + MTP and costs a full table copy per prompt
                            // chunk on `-sm tensor`.
                            bool staged_here = false;
                            if (offload_ok && sched_moe_dup_split()) {
                                for (int k = 0; k < split->n_inputs; k++) {
                                    if (split->inputs[k].tensor == src) {
                                        staged_here = true;
                                        break;
                                    }
                                }
                            }
                            bool ids_in_split = false;
                            if (offload_ok && node->src[2] != NULL && cur_moe_layer >= 0 && L == cur_moe_layer) {
                                const struct ggml_tensor * ids_root = node->src[2];
                                while (ids_root->view_src != NULL) {
                                    ids_root = ids_root->view_src;
                                }
                                for (int k = split->i_start; k < i; k++) {
                                    if (graph->nodes[k] == ids_root) {
                                        ids_in_split = true;
                                        break;
                                    }
                                }
                            }
                            const ggml_sched_moe_split_input split_in = {
                                /* .is_mul_mat_id         = */ is_mmid,
                                /* .offload_ok            = */ offload_ok,
                                /* .prefill_merge_enabled = */ sched_prefill_moe_merge(),
                                /* .dup_split_enabled     = */ sched_moe_dup_split(),
                                /* .staged_here           = */ staged_here,
                                /* .ids_computed_in_split = */ ids_in_split,
                                /* .n_tokens              = */ node->ne[2],
                                /* .cache_band            = */ sched_moe_cache_band(sched->backends[cur_backend_id]),
                                /* .node_layer            = */ L,
                                /* .cur_moe_layer         = */ cur_moe_layer,
                                /* .node_src1             = */ node->src[1],
                                /* .node_src2             = */ node->src[2],
                                /* .cur_moe_src1          = */ cur_moe_src1,
                                /* .cur_moe_src2          = */ cur_moe_src2,
                            };
                            const ggml_sched_moe_split_decision dec = ggml_sched_decide_moe_host_weight_split(split_in);
                            if (dec.need_new_split) {
                                need_new_split = true;
                                next_moe_layer = dec.next_moe_layer;
                            }
                            break;
                        }
                    }
                }
            }

            // Issue #129: a routed op whose routing ids are computed ABOVE it in this same split
            // cannot prune its expert upload -- the ids are uninitialised when the split's inputs
            // are copied (`ggml_backend_sched_copy_input` reads them to find the used experts), and
            // a stale id that happens to be in range silently picks the wrong experts.  The pass
            // above only starts a new split for a host weight once the split already has an input to
            // reuse, which `-nkvo` defeats: the attention runs on the host, so the GPU split that
            // begins at its output has no input yet and then swallows the router chain and the
            // routed op together.  Start the split AT the op instead -- the router stays in the
            // previous split and the ids are ready, which is the shape every other config has.
            // `next_moe_layer` keeps the layer's gate/up/down in the split that starts here.
            if (!need_new_split && node_backend_id == cur_backend_id &&
                !ns_src(node, 0, cur_backend_id)) {   // P7a: an uncopied weight has no upload to prune
                const bool is_mmid = node->op == GGML_OP_MUL_MAT_ID && node->src[2] != NULL;
                // Issue #655: upstream llama_moe_cache's slot-map lookup is a GET_ROWS over a host
                // weight.  Under -nkvo the GPU split after the CPU attention has no input yet, so
                // the split pass's host-weight rule (gated on split->n_inputs > 0) never starts a
                // split at the lookup and the index chain stays in the same split; `copy()` then
                // cannot read the selected experts before the lookup's split runs.  Start the
                // split at the lookup exactly as Issue #129 does for the routed MUL_MAT_ID.
                const bool is_host_get_rows = node->op == GGML_OP_GET_ROWS && node->src[1] != NULL &&
                    sched_node_reads_host_weight(node);
                if (is_mmid || is_host_get_rows) {
                    const int L = is_mmid ? sched_host_weight_layer(node) : -1;
                    if (is_host_get_rows || L >= 0) {
                        const struct ggml_tensor * ids_root = node->src[is_mmid ? 2 : 1];
                        while (ids_root->view_src != NULL) {
                            ids_root = ids_root->view_src;
                        }
                        for (int k = split->i_start; k < i; k++) {
                            if (graph->nodes[k] == ids_root) {
                                need_new_split = true;
                                if (is_mmid) {
                                    next_moe_layer = L;
                                }
                                break;
                            }
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                if (forced_split && split->i_end > split->i_start) {
                    n_down_splits++;
                }
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                split->n_tokens_hc = -1;
                cur_backend_id = node_backend_id;
                cur_moe_layer = next_moe_layer;   // -1 unless this split starts at a routed op
                cur_moe_src1 = NULL;
                cur_moe_src2 = NULL;
            }

            // Record the first routed host-weight op's layer and pre-rewrite (src1, src2) on this split
            // so a matching same-layer up+gate partner can merge into it even when the split began via
            // Issue #129, a backend switch (-sm layer), or split 0 with no prior inputs.
            if (cur_moe_src1 == NULL && cur_backend_id < sched->n_backends - 1 &&
                node->op == GGML_OP_MUL_MAT_ID && node->src[1] != NULL && node->src[2] != NULL &&
                ggml_backend_offload_op(sched->backends[cur_backend_id], node)) {
                const int L = cur_moe_layer >= 0 ? cur_moe_layer : sched_host_weight_layer(node);
                if (L >= 0) {
                    cur_moe_layer = L;
                    cur_moe_src1  = node->src[1];
                    cur_moe_src2  = node->src[2];
                }
            }

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id) &&
                    ns_src(node, j, cur_backend_id)) {
                    sched_moe_nosplit_push(sched, node, cur_backend_id);   // P7a: no split input, src stays the master
                    continue;
                }
                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    const bool is_split_host_copy = sched->n_copies == 1 && ggml_backend_sched_is_host_weight(src);
                    bool new_copy = tensor_id_copy(src_id, cur_backend_id, 0) == NULL;
                    int split_input_id = -1;
                    // a host weight read by several splits (e.g. a looped layer) gets a new copy in each split
                    // so the copy is freed after the split and the copy callback runs for each split
                    if (!new_copy && is_split_host_copy) {
                        new_copy = true;
                        for (int k = 0; k < split->n_inputs; k++) {
                            if (split->inputs[k].tensor == src) {
                                split_input_id = k;
                                new_copy = false;
                                break;
                            }
                        }
                    }
                    // create a copy of the input in the split's backend
                    if (new_copy) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            if (is_split_host_copy) {
                                ggml_format_name(tensor_copy, "%s#%s#s%d", ggml_backend_name(backend), src->name, i_split);
                            } else {
                                ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            }
                            if (sched->n_copies > 1) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            } else if (src->flags & GGML_TENSOR_FLAG_OUTPUT) {
                                ggml_set_output(tensor_copy); // the source must stay alive for the whole graph: so must its copy
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        if (n_inputs >= split->inputs_capacity) {
                            ggml_backend_sched_split_inputs_grow(split);
                        }
                        split->inputs[n_inputs] = { src, tensor_id_copy(src_id, cur_backend_id, 0), is_split_host_copy, false };
                        split_input_id = n_inputs;
                    } else if (node->op == GGML_OP_MUL_MAT_ID && j == 0 &&
                               src->buffer != NULL && ggml_backend_buffer_get_usage(src->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        // The copy of these expert weights was created for a consumer in an earlier
                        // split.  That split staged only the experts its own routing selected (or let
                        // the expert cache take the copy over), so a second consumer in a later split
                        // (e.g. the qwen4exp unmasked MTP export, which recomputes the last layer's FFN
                        // on every row) would read experts that were never staged.  Register the
                        // weights as an input of this split as well, so they are staged again for
                        // this split's routing before it runs.
                        bool listed = false;
                        for (int k = 0; k < split->n_inputs; k++) {
                            if (split->inputs[k].tensor == src) {
                                listed = true;
                                break;
                            }
                        }
                        if (!listed) {
                            int n_inputs = split->n_inputs++;
                            if (n_inputs >= split->inputs_capacity) {
                                ggml_backend_sched_split_inputs_grow(split);
                            }
                            split->inputs[n_inputs] = { src, tensor_id_copy(src_id, cur_backend_id, 0), is_split_host_copy, false };
                            split_input_id = n_inputs;
                        }
                    }
                    // inputs of nodes that are not computed (e.g. the unselected branches of ggml_build_forward_select)
                    // stay in the split so that the allocation does not change, but they do not need to be copied
                    if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                        if (is_split_host_copy) {
                            GGML_ASSERT(split_input_id >= 0);
                            split->inputs[split_input_id].requires_copy = true;
                        } else {
                            sched->hv_tensor_requires_copy[src_id] = true;
                        }
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }

            // WIP STEP 6 bit 6: the routed down projection (host weight, K > N, prefill width) ends its
            // split; the tail starts a new split so the pipeline can reuse the table buffer early.
            if (is_down_host_mmid) {
                force_split_after = true;
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
        if (split_after_down && n_down_splits > 0) {
            GGML_LOG_INFO("%s: split-after-down prefetch: %d down-table split(s) closed after the routed op; graph has %d splits\n",
                          __func__, n_down_splits, sched->n_splits);
        }
        if (sched->moe_ns_n > 0) {
            static int logged_ns = -1, logged_splits = -1;
            if (logged_ns != sched->moe_ns_n || logged_splits != sched->n_splits) {
                logged_ns = sched->moe_ns_n;
                logged_splits = sched->n_splits;
                GGML_LOG_INFO("%s: MoE identity no-split: %d routed host weight(s) uncopied, graph has %d splits\n",
                              __func__, sched->moe_ns_n, sched->n_splits);
            }
        }
    }

    // which split produced which tensor: the eager-copy mapping (a consumer input is eager-copied when its
    // producer split runs) and the pair name guard both key on it
    for (int i = 0; i < sched->n_splits; i++) {
        const struct ggml_backend_sched_split & sp = sched->splits[i];
        for (int j = sp.i_start; j < sp.i_end; j++) {
            struct ggml_tensor * node = graph->nodes[j];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            sched->hv_tensor_split_ids[hash_id(node)] = i;
        }
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // pass 6: collect all input tensors into graph_inputs
    //         this includes inputs not consumed by any node (e.g. the embeddings input of a text-only batch) so that
    //         the graph composition does not depend on which inputs are used, which would otherwise cause graph
    //         reallocations when switching between different types of batches [GGML_SCHED_DEBUG_REALLOC]
    if (sched->n_copies > 1) {
        for (int i = 0; i < graph->n_leafs; i++) {
            struct ggml_tensor * leaf = graph->leafs[i];
            if ((leaf->flags & GGML_TENSOR_FLAG_INPUT) == 0) {
                continue;
            }

            const size_t leaf_id = hash_id(leaf);
            const int leaf_backend_id = tensor_backend_id(leaf);
            GGML_ASSERT(leaf_backend_id != -1); // all leafs should be assigned by now

            if (tensor_id_copy(leaf_id, leaf_backend_id, 0) == NULL) {
                ggml_backend_t backend = sched->backends[leaf_backend_id];
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * tensor_copy;
                    if (c == sched->cur_copy) {
                        tensor_copy = leaf; // use the original tensor as the current copy
                    } else {
                        tensor_copy = ggml_dup_tensor_layout(sched->ctx, leaf);
                        ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), leaf->name, c);
                    }
                    ggml_set_input(tensor_copy);
                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                    tensor_id_copy(leaf_id, leaf_backend_id, c) = tensor_copy;
                    SET_CAUSE(tensor_copy, "6.cpy");
                }
            }

            int n_graph_inputs = sched->n_graph_inputs++;
            if (n_graph_inputs >= sched->graph_inputs_capacity) {
                ggml_backend_sched_graph_inputs_grow(sched);
            }
            sched->graph_inputs[n_graph_inputs] = leaf;
        }
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies and scratch tensors added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    struct optimize_state {
        ggml_context * ctx;
        // node -> tensors kept allocated until the node has been computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;
        // node -> scratch tensors allocated before the node is computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> scratch;
    } opt_state;
    opt_state.ctx = sched->ctx;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & state = *(optimize_state *) user_data;
            std::vector<ggml_tensor *> & keep = state.alloc_deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .add_scratch   = */ [](void * user_data, size_t nbytes, ggml_tensor * first, ggml_tensor * last) {
            auto & state = *(optimize_state *) user_data;
            GGML_ASSERT(nbytes > 0);
            ggml_tensor * t = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I8, (int64_t) nbytes);
            std::vector<ggml_tensor *> & first_scratch = state.scratch[first];
            ggml_format_name(t, "scratch-%zu (%s)", first_scratch.size(), first->name);
            first_scratch.push_back(t);
            // the scratch tensor has no other users, the dep at `last` is what frees it
            state.alloc_deps[last].push_back(t);
            return t;
        },
        /* .user_data     = */ &opt_state,
        /* .has_eval_callback = */ sched->callback_eval != nullptr,
        /* .full_graph    = */ graph,
        /* .marks_only    = */ false,
        /* .allocs_only   = */ false,
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
        // after the optimize pass, which reorders the split's nodes in place: the count reads the order the backend computes
        split->n_tokens_hc = sched_graph_has_tiny_k(&split->graph) ? sched_graph_n_tokens(&split->graph) : -1;
        if (split->n_tokens_hc >= 0) {
            sched_tiny_k_seen();
        }
    }

    const auto & alloc_deps = opt_state.alloc_deps;

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    // each scratch tensor is added to graph_copy as a GGML_OP_NONE node right before its first user
    // scratch tensors not yet added to graph_copy
    std::unordered_set<ggml_tensor *> scratch_pending;
    for (const auto & it : opt_state.scratch) {
        scratch_pending.insert(it.second.begin(), it.second.end());
    }
    const int n_scratch_nodes = (int) scratch_pending.size();

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }
    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + n_dep_nodes + n_scratch_nodes;

    // remember the actual graph_size for performing reallocation checks later
    sched->prev_graph_size = sched->graph_size;
    sched->graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;

    // eager copies (ggml_backend_sched_compute_splits) write a consumer split's input copy right after its producer
    // split, on the source stream. An input copy allocated at the consumer's position may share memory with tensors
    // of the destination splits in between, which would then overwrite it (write-after-read against the reusable
    // buffer). Allocate such copies at the producer's position instead: their live range then spans producer ->
    // consumer and nothing in between can alias them. eager_producer[c][k] is the producer split of consumer split
    // c's input k, or -1 when the copy stays at the consumer.
    std::vector<std::vector<int>> eager_producer;
    if (sched->eager_copies) {
        eager_producer.resize(sched->n_splits);
        for (int c = 0; c < sched->n_splits; c++) {
            struct ggml_backend_sched_split * cs = &sched->splits[c];
            eager_producer[c].assign(cs->n_inputs, -1);
            for (int k = 0; k < cs->n_inputs; k++) {
                struct ggml_tensor * x = cs->inputs[k].tensor;
                if (ggml_nbytes(x) == 0 || ggml_backend_sched_graph_input(x) != NULL) {
                    continue;
                }
                if (x->buffer != NULL && ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                    continue;
                }
                const int ps = sched->hv_tensor_split_ids[hash_id(x)];
                if (ps < 0 || ps >= c || sched->splits[ps].backend_id == cs->backend_id) {
                    continue;
                }
                // the same capabilities the issue loop below requires (it re-checks per copy)
                if (sched->backends[sched->splits[ps].backend_id]->iface.cpy_tensor_async == NULL ||
                        sched->backends[sched->splits[ps].backend_id]->iface.event_record == NULL ||
                        sched->backends[cs->backend_id]->iface.event_wait == NULL) {
                    continue;
                }
                eager_producer[c][k] = ps;
            }
        }
    }

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j].tensor;
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, j);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            // (eager-copied inputs were already placed after their producer split)
            if (eager_producer.empty() || eager_producer[i][j] < 0) {
                sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
            }
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            // add the scratch tensors first so that they are allocated before this node is computed
            if (!scratch_pending.empty()) {
                auto it = opt_state.scratch.find(graph->nodes[j]);
                if (it != opt_state.scratch.end()) {
                    for (ggml_tensor * t : it->second) {
                        assert(graph_copy->size > graph_copy->n_nodes);
                        sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                        graph_copy->nodes[graph_copy->n_nodes++] = t;
                        scratch_pending.erase(t);
                    }
                }
            }

            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(graph->nodes[j]);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        // a scratch tensor freed before it was allocated: its `last` comes before its `first`
                        GGML_ASSERT(scratch_pending.count(keep[k + s]) == 0 && "add_scratch: last is before first");
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }

        // input copies of later splits that this split produces and that will be eager-copied: allocate them here
        if (!eager_producer.empty()) {
            for (int c = i + 1; c < sched->n_splits; c++) {
                struct ggml_backend_sched_split * cs = &sched->splits[c];
                for (int k = 0; k < cs->n_inputs; k++) {
                    if (eager_producer[c][k] != i) {
                        continue;
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, cs, k);
                    sched->node_backend_ids[graph_copy->n_nodes] = cs->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);
    // a scratch tensor left over means a backend passed a `first` tensor that is not a node of the optimized graph
    GGML_ASSERT(scratch_pending.empty() && "add_scratch: first is not a node of the graph");

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j].tensor;
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
    }
}

static void ggml_backend_sched_on_realloc(ggml_backend_sched_t sched, bool backend_ids_changed, bool graph_size_changed) {
    if (sched->callback_realloc != NULL) {
        sched->callback_realloc(sched, &sched->graph, backend_ids_changed, graph_size_changed, sched->callback_realloc_user_data);
    }

    if (sched->debug_realloc > 0) {
        // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
        // example: https://github.com/ggml-org/llama.cpp/pull/17143
        const bool unexpected = !backend_ids_changed && !graph_size_changed;

        if (unexpected || sched->debug_realloc > 1) {
            GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                    sched->graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
        }
    }
}

static size_t ggml_backend_sched_get_buffers_size(ggml_backend_sched_t sched) {
    size_t size = 0;
    for (int i = 0; i < sched->n_backends; i++) {
        size += ggml_gallocr_get_buffer_size(sched->galloc, i);
    }
    return size;
}

// GGML_SCHED_DEFER_ALLOC_SYNC (default ON, kill switch =0; -sm layer): when no buffer grows, do not wait for every
// device before the next graph is re-pointed, so device 0 can start ubatch N+1 while device 1 finishes ubatch N.
// The re-point only rewrites host-side tensor pointers, but it can move an input copy onto memory an older graph
// still uses, and the event of the current copy slot does not cover a graph in another copy slot (pipeline
// parallelism keeps several in flight).  A blocking input upload is not ordered on the compute stream, so while the
// deferral is active it waits for every recorded copy-slot event of its destination backend before overwriting the
// slot.  Waiting ALL slot events (not a whole-backend synchronize) covers every in-flight graph without also waiting
// the cross-device event the CURRENT graph has already queued on that stream, which serialized the pipeline stages on
// 3+ devices (the r705 3-GPU Flash-Next decode regression, resolved at r721).
static bool sched_defer_alloc_sync() {
    static const bool on = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_DEFER_ALLOC_SYNC");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

static void sched_defer_sync_copy_slots(ggml_backend_sched_t sched, int backend_id) {
    for (int c = 0; c < sched->n_copies; c++) {
        if (sched->events[backend_id][c] != NULL) {
            ggml_backend_event_synchronize(sched->events[backend_id][c]);
        }
    }
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    if (backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        // a reallocation with an unchanged graph size means that the previous reservation was not sufficient
        const bool graph_size_changed = sched->prev_graph_size != sched->graph_size;

        // a scheduler that shares its buffers plans each new graph in buffers sized for the graphs of all its users,
        // so only a growth of the buffers is a reallocation
        const bool shared = ggml_gallocr_buf_pool_shared(sched->galloc);
        if (!shared) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }

        // Reserve the graph and check whether this requires growing (reallocating) one of the buffers.
        // The buffers are grow-only, so when the graph fits within the already-reserved space (e.g.
        // alternating dense/sparse ubatches of the same prompt) the reserve only recomputes the tensor
        // layout and re-points the tensors of this graph.  Skipping the synchronization is only safe
        // when a single device stream fully orders the compute: the probe/no-sync path is validated
        // for single-GPU inference (gfx1151 / gfx1100).  With more than one device (tensor/layer
        // split) a previous graph's kernels may still be in flight on other devices when the
        // re-point happens, which races cross-device (in-kernel spin / memory faults at multi-ubatch
        // prefill, reproduced on 3x R9700 gfx1201) - so the multi-device path keeps the full
        // synchronization (upstream behavior).  Count the non-CPU (async-capable) devices rather than
        // the raw backend count, so a single GPU plus a CPU backend keeps the fast path.
        // A Meta backend (tensor split) presents as a single META device here, but it wraps
        // multiple real devices and drives them on separate device streams.  Counting it as one
        // async device would wrongly allow the no-sync re-point below on a tensor-split scheduler
        // and race the previous ubatch's per-device kernels (in-kernel spin / memory faults,
        // reproduced on 3x R9700).  A Meta device is only ever created for >1 device, so treat it
        // as multi-device.
        int n_async_devices = 0;
        bool multi_device = false;
        for (int i = 0; i < sched->n_backends; i++) {
            const enum ggml_backend_dev_type dev_type = ggml_backend_dev_type(ggml_backend_get_device(sched->backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_META) {
                multi_device = true;
            } else if (dev_type != GGML_BACKEND_DEVICE_TYPE_CPU) {
                n_async_devices++;
            }
        }
        // Only when a buffer must actually be grown is a full synchronization needed regardless,
        // because the re-allocation moves the addresses of tensors that an in-flight graph may still
        // be using.
        const bool buffers_grown = ggml_gallocr_reserve_n_probe(
                sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids);
        const size_t size_prev = shared ? ggml_backend_sched_get_buffers_size(sched) : 0;

        const bool skip_sync = sched_defer_alloc_sync() && !buffers_grown && !multi_device;
        sched->defer_alloc_sync_active = skip_sync && n_async_devices > 1;

        if (buffers_grown || n_async_devices > 1 || multi_device) {
            // the re-allocation may cause the split inputs to be moved to a different address
            // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
            for (int i = 0; !skip_sync && i < sched->n_backends; i++) {
                ggml_backend_synchronize(sched->backends[i]);
            }
            if (sched->defer_alloc_sync_active) {
                static bool logged = false;
                if (!logged) {
                    logged = true;
                    GGML_LOG_INFO("%s: GGML_SCHED_DEFER_ALLOC_SYNC: skipped the multi-device sync on a non-growing "
                                  "re-point (%d async device(s))\n", __func__, n_async_devices);
                }
            }

            if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
                GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
                return false;
            }
        }

        if (shared && ggml_backend_sched_get_buffers_size(sched) > size_prev) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

static ggml_backend_event_t sched_stage_ev(ggml_backend_sched_t sched, int backend_id, int slot, bool done) {
    struct ggml_backend_event ** pev = done
        ? &sched->stage_done_ev[backend_id][slot]
        : &sched->stage_free_ev[backend_id][slot];
    if (*pev == NULL) {
        *pev = ggml_backend_event_new(sched->backends[backend_id]->device);
    }
    return *pev;
}

// wip/flash-next-prefill: the capture-safety limit for a pipeline buffer consumed IN PLACE.  A captured CUDA
// graph bakes the consumer's input pointer in, so an in-place consume is only legal ABOVE the graph-capture limit;
// the staging width floor (>= 64 tokens, `sched_stage_min_tokens`) makes that true in practice, and the width a
// split really got is re-checked at the consume so `GGML_SCHED_STAGE_MIN_TOKENS=0` cannot make it a silent wrong
// answer.
//
// The value is the BACKEND's capture limit (`GGML_CUDA_GRAPH_MAX_TOKENS`, which the CUDA backend clamps to the same
// 32 -- see `GGML_CUDA_GRAPH_MAX_TOKENS_CAP`): a captured graph holds at most that many tokens, and an in-place
// consume needs more, so the two sets cannot overlap.  Raise one and you must raise the other.
static constexpr int64_t SCHED_STAGE_CAPTURE_SAFE_TOKENS = 32;

// forward declarations: the pipeline helpers below use each other and the staging predicates, all of which are
// defined further down in this file (with the rest of the staging transport).
static bool sched_stage_is_host_weight(const struct ggml_tensor * input);
static bool sched_stage_exposure_decides(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split,
                                         ggml_backend_t backend);

// WIP NemoChonk prefill campaign (STEP 3): default-off staging/prompt-pass switches.
//   bit 0 (1): allow the staging pipeline on the FIRST wide graph (no prior wide graph to measure a
//              gather from); the slab transport region is already carved, so the first chunk stages
//              instead of serialising the whole host expert set through the compute-stream gather.
//   bit 1 (2): when a short chunk/tail declines the cache take-over, serve it with the device gather
//              (one kernel per table) instead of the scheduler's per-used-run pageable fallback
//              (hundreds of tiny copies), before the normal copy.  It honors `sched_input_gatherable()`
//              exactly like the main gather branch: at or below the decode/verify band the arena's
//              slot-remap path owns the routed op, and letting the gather take it over keeps the
//              deferred arena sizing from latching (~7.5x decode loss on a tight arena with a partial
//              host master, PR #703).
// Census: LLAMA_NEMOCHONK_STEP3_CENSUS=1 prints the per-pass staged tables/bytes/rows-per-expert
// and the per-table tail-gather census.  Never enabled by the delivery default.
static int ggml_backend_sched_step3_mode(void) {
    static const int mode = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_STEP3");
        return (e != nullptr && e[0] != '\0' && atoi(e) == 0) ? 0 : 3;
    }();
    return mode;
}

static bool ggml_backend_sched_step3_census(void) {
    static const bool on = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_STEP3_CENSUS");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    return on;
}

// WIP STEP 6 bit 6 (LLAMA_NEMOCHONK_STEP6 & 64): close a prefill split right after a routed host-weight
// DOWN projection (K > N) so the staging pipeline's free event for that table fires before the rest of
// the split (weighted reduction / shared expert / next layer attention/GDP) runs, letting the NEXT
// down-table fill overlap that long tail instead of only the short up split.  Default off.
static bool sched_split_after_moe_down(void) {
    static const bool on = [] {
        const char * e = getenv("GGML_SCHED_SPLIT_AFTER_DOWN");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

static bool sched_input_gatherable(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split,
                                   const struct ggml_tensor * input, const struct ggml_tensor * input_cpy);
static int64_t sched_stage_min_tokens(ggml_backend_sched_t sched);
static int64_t sched_stage_batch_tokens(const struct ggml_backend_sched_split * split);

// wip/flash-next-prefill: the pipeline's kill switch (`GGML_SCHED_PIPELINE=0` leaves every host weight to the
// serial whole-table upload).
static bool sched_pipe_on(void) {
    static const bool on = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_PIPELINE");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

// --bimodal: while the arena is pinned as complete identity layers, the
// transport selector should prefer staged prefill whenever we actually have the choice.  Respect the
// user's configuration: an explicit disable of staging (`GGML_SCHED_STAGE=0`, `GGML_SCHED_PIPELINE=0`,
// `GGML_SCHED_STAGE_SELECT=0`, a backend without staging slots, or no carved staging region) leaves
// the normal transport behaviour in place.
static bool sched_bimodal_force_stage(ggml_backend_sched_t sched, ggml_backend_t backend) {
    if (backend == NULL || !sched->stage_enabled) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (dev == NULL || dev->iface.moe_cache_bimodal_active == NULL ||
        !dev->iface.moe_cache_bimodal_active(dev)) {
        return false;
    }
    const bool has_slots = backend->iface.stage_buffer != NULL &&
                           backend->iface.stage_upload != NULL &&
                           backend->iface.stage_wait != NULL;
    const bool has_owned = backend->iface.stage_input != NULL;
    if (!has_slots && !has_owned) {
        return false;
    }
    if (has_slots && (!sched->pipe_on || sched->pipe_n_buf <= 0)) {
        return false;
    }
    if (ggml_backend_dev_slab_enabled(dev) && ggml_backend_dev_slab_stage_region(dev) == 0) {
        return false;
    }
    return true;
}

// The buffer COUNT.  wip/flash-next-prefill: it is NOT a free-VRAM decision.  The buffers live INSIDE the slab
// (the transport region is a carve in the slab's work band, released at every prefill -> decode transition), so
// their real cost is the hot set they take away from the DECODE arena -- and the free-VRAM figure at scheduler
// construction knows nothing about the arena, which is sized later (`MoE expert cache (auto): arena ...
// residency`).  Three buffers are ~2 % faster at prefill than two, but the third one's set hurts decode badly
// when the arena cannot hold a good working set.
//
// So: the number comes from the RESIDENCY RULE in the backend that owns the slab
// (`ggml_cuda_moe_transport_decide`, run when the expert cache's arena settles), read through the existing
// generic device hook (`slab_stage_slots`, which the CUDA backend answers with its own decided count) so this
// layer keeps no copy of it -- the SAME number sizes the transport region and the Meta backend's ring depth.
// This function only chooses the FALLBACK for a transport that is not slab-backed (plain `cudaMalloc` slots),
// where the budget still is free VRAM at startup.
//
// For slab-backed depth, this layer does not parse `GGML_SCHED_PIPELINE_BUFS=1|2|3` (or its aliases): that stays
// in the CUDA backend's transport authority and reaches this function through `slab_stage_slots`. On the non-slab
// fallback path, this layer reads `GGML_SCHED_PIPE_WDDM_CAP` and the `GGML_CUDA_*` free-VRAM floor vars below.
// W2-PIPE: cap non-slab (e.g. Windows WDDM) pipeline staging depth against live free VRAM headroom
// so the staging ring does not over-commit into the WDDM paging zone.
// Kill switch: GGML_SCHED_PIPE_WDDM_CAP=0 restores exact legacy free-VRAM tier behavior (default ON).
static bool sched_pipe_wddm_cap_enabled(void) {
    static const bool on = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_PIPE_WDDM_CAP");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

// Free-VRAM floor (bytes) preserved before non-slab staging allocations.
// Keep in sync with ggml_backend_cuda_context::optional_alloc_min_free_bytes() in ggml-cuda/common-context.cuh
// (no generic backend hook exposes this floor): 768 MiB default, or explicit GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB,
// or raised by GGML_CUDA_LOW_FREE_MIB + 256 / GGML_CUDA_MIN_FREE_MIB.
static size_t sched_pipe_wddm_min_free_bytes(void) {
    static constexpr long long k_max_mib = (long long) (SIZE_MAX >> 20);
    static const size_t min_free = []() -> size_t {
        auto parse_nonneg_mib = [](const char * name, long long & out) -> bool {
            const char * e = getenv(name);
            if (e == nullptr || e[0] == '\0') {
                return false;
            }
            char * end = nullptr;
            long long v = strtoll(e, &end, 10);
            if (end == e || *end != '\0' || v < 0) {
                return false;
            }
            if (v > k_max_mib) {
                v = k_max_mib;
            }
            out = v;
            return true;
        };

        long long explicit_mib = 0;
        if (parse_nonneg_mib("GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB", explicit_mib)) {
            return (size_t) explicit_mib << 20;
        }

        long long floor_mib = 768;
        long long low_free_mib = 0;
        if (parse_nonneg_mib("GGML_CUDA_LOW_FREE_MIB", low_free_mib)) {
            const long long padded = low_free_mib > k_max_mib - 256 ? k_max_mib : low_free_mib + 256;
            if (padded > floor_mib) {
                floor_mib = padded;
            }
        }
        long long min_free_mib = 0;
        if (parse_nonneg_mib("GGML_CUDA_MIN_FREE_MIB", min_free_mib)) {
            if (min_free_mib > floor_mib) {
                floor_mib = min_free_mib;
            }
        }
        return (size_t) floor_mib << 20;
    }();
    return min_free;
}

static size_t sched_pipe_min_free_vram(ggml_backend_sched_t sched, bool count_known_zero, bool * mem_known) {
    size_t min_free = 0;    // the SMALLEST free figure: on a split each device owns its own buffers
    bool   known    = false;
    for (int b = 0; b < sched->n_backends; b++) {
        ggml_backend_dev_t dev = ggml_backend_get_device(sched->backends[b]);
        if (dev == NULL) {
            continue;
        }
        const enum ggml_backend_dev_type t = ggml_backend_dev_type(dev);
        // Exclude META: ggml_backend_meta_device_get_memory() returns the SUM across member devices
        // rather than the per-device minimum, and the pipeline declines META backends (no stage_buffer).
        if (t != GGML_BACKEND_DEVICE_TYPE_GPU && t != GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            continue;
        }
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(dev, &fr, &tot);
        if (fr > 0 || (count_known_zero && tot > 0)) {
            if (!known || fr < min_free) {
                min_free = fr;
            }
            known = true;
        }
    }
    if (mem_known != NULL) {
        *mem_known = known;
    }
    return min_free;
}

static int sched_pipe_free_vram_tier(size_t min_free, bool mem_known) {
    const size_t GiB = (size_t) 1 << 30;
    if (!mem_known)                  { return 3; }   // unknown device: the deepest stage
    if (min_free <= 14 * GiB)        { return 1; }
    if (min_free <= 24 * GiB)        { return 2; }
    return 3;
}

// Pure headroom cap for slab-inactive (e.g. Windows WDDM) staging rings:
// returns the maximum buffer count in [0, legacy_depth] that fits in (min_free - floor_bytes)
// without over-committing beyond live free VRAM headroom.
static int sched_pipe_cap_depth_for_free_vram(
        int    legacy_depth,
        size_t min_free,
        bool   mem_known,
        size_t buf_bytes,
        size_t floor_bytes,
        bool   cap_enabled) {
    if (!cap_enabled || legacy_depth <= 0 || !mem_known || buf_bytes == 0) {
        return legacy_depth;
    }
    // Match h2d_stage_buffer()'s per-slot allocation overhead (size + 512 bytes).
    if (buf_bytes > SIZE_MAX - 512u) {
        return 0;
    }
    const size_t slot_bytes = buf_bytes + 512u;
    const size_t headroom   = min_free > floor_bytes ? (min_free - floor_bytes) : 0;
    const size_t fit        = headroom / slot_bytes;
    return fit < (size_t) legacy_depth ? (int) fit : legacy_depth;
}

// `source`, when non-NULL, receives a static string naming where the number came from -- the log line below
// prints it, and it must not claim the residency rule for a transport that is not slab-backed.
static int sched_pipe_choose_bufs(ggml_backend_sched_t sched, const char ** source) {
    // A slab-backed transport owns the number (its region is carved for exactly this many buffers, so a
    // disagreement is not a slower run, it is a refused fill: `ggml_cuda_slab_arena_alloc_transient` refuses
    // what the region was not sized for, and every staged input falls back to the serial upload).  The hook
    // already carries the user's override, so nothing here reads the environment.
    int slab_depth = 0;   // the MINIMUM across staged devices: on a split every device must own a slot
    int hook_depth = 0;   // ... and the same figure from any backend, slab-backed or not (for the fallback)
    for (int b = 0; b < sched->n_backends; b++) {
        ggml_backend_dev_t dev = ggml_backend_get_device(sched->backends[b]);
        if (dev == NULL) {
            continue;
        }
        const int n = (int) ggml_backend_dev_slab_stage_slots(dev);
        if (n <= 0) {
            continue;
        }
        if (hook_depth == 0 || n < hook_depth) {
            hook_depth = n;
        }
        if (ggml_backend_dev_slab_enabled(dev) && (slab_depth == 0 || n < slab_depth)) {
            slab_depth = n;
        }
    }
    if (slab_depth > 0) {
        if (source != NULL) {
            *source = "the transport's depth (expert-cache residency rule, or the user's override)";
        }
        return slab_depth > 3 ? 3 : slab_depth;
    }
    // No slab-backed transport: the buffers are plain `cudaMalloc` slots, so free VRAM still caps them -- but a
    // user override (already in `hook_depth`) wins when it is the smaller of the two.
    const bool   cap_on       = sched_pipe_wddm_cap_enabled();
    bool         mem_known    = false;
    const size_t min_free     = sched_pipe_min_free_vram(sched, cap_on, &mem_known);
    const int    vram         = sched_pipe_free_vram_tier(min_free, mem_known);
    const int    legacy_depth = hook_depth > 0 && hook_depth < vram ? hook_depth : vram;
    const size_t floor_bytes  = sched_pipe_wddm_min_free_bytes();
    const int    capped       = sched_pipe_cap_depth_for_free_vram(
            legacy_depth, min_free, mem_known, sched->pipe_size, floor_bytes, cap_on);
    if (capped < legacy_depth) {
        if (sched->pipe_cap_logged_legacy != legacy_depth || sched->pipe_cap_logged_chosen != capped) {
            sched->pipe_cap_logged_legacy = legacy_depth;
            sched->pipe_cap_logged_chosen = capped;
            const size_t headroom = min_free > floor_bytes ? (min_free - floor_bytes) : 0;
            GGML_LOG_INFO("%s: pipeline staging depth capped %d -> %d on slab-inactive device(s): "
                          "%.1f MiB live free VRAM, %.1f MiB floor (usable headroom %.1f MiB), "
                          "%.1f MiB per buffer%s (set GGML_SCHED_PIPE_WDDM_CAP=0 to restore legacy behavior)\n",
                          __func__, legacy_depth, capped,
                          (double) min_free / 1048576.0,
                          (double) floor_bytes / 1048576.0,
                          (double) headroom / 1048576.0,
                          (double) sched->pipe_size / 1048576.0,
                          capped == 0 ? " -> falling back to serial/gather path" : "");
        }
        if (source != NULL) {
            *source = "live free VRAM headroom cap (no slab-backed transport)";
        }
        return capped;
    }
    sched->pipe_cap_logged_legacy = -1;
    sched->pipe_cap_logged_chosen = -1;
    if (source != NULL) {
        *source = "free VRAM at startup (no slab-backed transport)";
    }
    return legacy_depth;
}

// Target device's required allocation size for a staged tensor, including any backend-specific
// row padding (e.g. CUDA/HIP MATRIX_ROW_PADDING for quantized rows whose ne[0] % 512 != 0).
// Always queries the target backend's device buffer type rather than tensor->buffer, because a
// host-resident weight tensor's own buffer is CPU/Host and reports zero padding.
static size_t sched_stage_tensor_alloc_size(ggml_backend_t backend, const struct ggml_tensor * tensor) {
    const size_t nbytes = ggml_nbytes(tensor);
    if (backend == NULL || tensor == NULL) {
        return nbytes;
    }
    if (ggml_is_quantized(tensor->type) && tensor->nb[0] != ggml_element_size(tensor)) {
        return nbytes;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (dev == NULL) {
        return nbytes;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    if (buft == NULL) {
        return nbytes;
    }
    const size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);
    return alloc_size > nbytes ? alloc_size : nbytes;
}

// Does this split carry a host-resident weight that would be STAGED (a gatherable input is left to the gather)?
static int sched_pipe_split_set(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split,
                              size_t * bytes) {
    int n = 0;
    size_t total = 0;
    ggml_backend_t split_backend = sched->backends[split->backend_id];
    const int64_t  n_tok         = sched_stage_batch_tokens(split);
    for (int i = 0; i < split->n_inputs; i++) {
        struct ggml_tensor * input = split->inputs[i].tensor;
        if (!sched_stage_is_host_weight(input)) {
            continue;
        }
        struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, i);
        if (sched_input_gatherable(sched, split, input, input_cpy)) {
            continue;
        }
        // TODO #133: an expert table the cache serves IN PLACE at this width must not be staged either -- the
        // take-over skips the `input_cpy` copy entirely and the op reads the arena, so a fill would be a
        // whole-table re-copy out of VRAM that nothing reads (measured before the guard: 61 GiB for a
        // 3049-token prompt on a 100 %-resident arena, serialised against the compute, which left 3-GPU prefill
        // SLOWER than 1-GPU).  All-or-nothing per split, exactly like the gather above: a merged routed-MoE
        // split holds a layer's gate/up/down together and they agree.
        // `moe_cache_serves_in_place` only REPORTS the decision; it is the same predicate the dispatch path
        // takes, so the two cannot disagree.
        if (split_backend->iface.moe_cache_in_place != NULL &&
            split_backend->iface.moe_cache_in_place(split_backend, input, input_cpy, n_tok)) {
            if (bytes != NULL) { *bytes = 0; }
            return 0;
        }
        const size_t alloc_size = sched_stage_tensor_alloc_size(split_backend, input);
        n++;
        total += (alloc_size + 255u) & ~(size_t) 255u;   // 256-byte aligned layout (reserves backend tail padding)
    }
    if (n == 0) {
        // Nothing to stage: return BEFORE the width gate.  `sched_stage_min_tokens()` runs the one-off H2D
        // bandwidth calibration, which cudaMallocs a large probe buffer and (on Windows) does not get that
        // memory back after `cudaFree` (issue #97) -- so a dense / fully-resident split must not ask it.
        if (bytes != NULL) { *bytes = 0; }
        return 0;
    }
    // THE STAGING WIDTH GATE: below it, whole-tensor staging cannot hide behind the split's compute and the
    // used-expert pruning / the arena serve the op instead.  Without this the pipeline would stage the whole
    // table at DECODE widths too (measured: generation 27.1 t/s against 48.4 when only prefill widths stage).
    const int64_t min_tokens = sched_stage_min_tokens(sched);
    if (!sched_bimodal_force_stage(sched, split_backend) &&
        min_tokens > 0 && sched_stage_batch_tokens(split) < min_tokens) {
        if (bytes != NULL) { *bytes = 0; }
        return 0;
    }
    if (bytes != NULL) {
        *bytes = total;
    }
    return n;
}

// issue #368: the cumulative host bytes the device gather has moved, summed over the backends that report it.
// -1 when none does, so a caller can tell "nothing measured" from "nothing read".
static int64_t sched_gather_read(ggml_backend_sched_t sched) {
    int64_t total = -1;
    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->backends[b]->iface.moe_cache_residency == nullptr) {
            continue;
        }
        int64_t c = 0, h = 0, r = 0;
        sched->backends[b]->iface.moe_cache_residency(sched->backends[b], &c, &h, &r);
        total = (total < 0 ? 0 : total) + r;
    }
    return total;
}

// Is this input one of the entries the CURRENT pipeline buffer holds?  Returns the offset, or (size_t) -1.
// `pipe_cur` is -1 for a split the pipeline does not stage, so a split that takes the serial upload can never be
// served from -- or repointed into -- a buffer a previous split filled.
static size_t sched_pipe_entry_off(ggml_backend_sched_t sched, const struct ggml_tensor * input_cpy) {
    if (sched->pipe_cur < 0) {
        return (size_t) -1;
    }
    for (int k = 0; k < sched->pipe_n_ent[sched->pipe_cur]; k++) {
        if (sched->pipe_ent[sched->pipe_cur][k].dst == input_cpy) {
            return sched->pipe_ent[sched->pipe_cur][k].off;
        }
    }
    return (size_t) -1;
}

// the entry itself, so a repoint can remember the pointer it overwrote
static auto sched_pipe_entry(ggml_backend_sched_t sched, int buf, const struct ggml_tensor * input_cpy) {
    using pipe_ent_t = std::remove_reference_t<decltype(sched->pipe_ent[0][0])>;
    if (buf < 0 || buf >= GGML_SCHED_PIPE_MAX_BUFS) {
        return (pipe_ent_t *) NULL;
    }
    for (int k = 0; k < sched->pipe_n_ent[buf]; k++) {
        if (sched->pipe_ent[buf][k].dst == input_cpy) {
            return &sched->pipe_ent[buf][k];
        }
    }
    return (pipe_ent_t *) NULL;
}

// Put back every data pointer this buffer's repointed inputs had before the split consumed them.  Called with the
// split's compute ENQUEUED: the launcher has already read `dst->data` to build its arguments, and a captured graph
// cannot have been repointed (the repoint is gated on the capture-safe width), so nothing reads the ring address
// after this point.  Without it the tensor stays pointed into the ring for every later pass (issue #427).
static void sched_pipe_unrepoint(ggml_backend_sched_t sched, int buf) {
    if (buf < 0 || buf >= GGML_SCHED_PIPE_MAX_BUFS) {
        return;
    }
    for (int k = 0; k < sched->pipe_n_ent[buf]; k++) {
        if (sched->pipe_ent[buf][k].orig != NULL) {
            sched->pipe_ent[buf][k].dst->data = sched->pipe_ent[buf][k].orig;
            sched->pipe_ent[buf][k].orig      = NULL;
        }
    }
}

// Fill one buffer with a split's host-weight set: the wait on the buffer's FREE event first (the split that
// consumed it may still be reading), then the uploads, then the DONE event the consumer waits on.
static bool sched_pipe_issue(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, int buf) {
    ggml_backend_t backend = sched->backends[split->backend_id];
    size_t  need  = 0;
    const int n = sched_pipe_split_set(sched, split, &need);
    sched->pipe_n_ent[buf] = 0;
    if (n <= 0) {
        if (getenv("GGML_SCHED_STAGE_SELECT_DEBUG") != nullptr) {
            static int warned = 0;
            if (warned++ < 4) {
                GGML_LOG_WARN("%s: pipeline: split %d has no stageable host-weight set (n=%d, need=%zu) -> "
                              "serial path\n", __func__, split->backend_id, n, need);
            }
        }
        return false;
    }
    if (n > (int) (sizeof(sched->pipe_ent[0]) / sizeof(sched->pipe_ent[0][0]))) {
        return false;   // a set too wide to lay out: leave it to the serial path
    }
    if (need > sched->pipe_size) {
        if (sched->pipe_size != 0) {
            // The graph pass sizes the buffer from its largest host-weight set BEFORE any fill, so reaching this
            // line means the two disagreed -- say so instead of resizing silently.
            static bool warned = false;
            if (!warned) {
                warned = true;
                GGML_LOG_WARN("%s: pipeline buffer grows %.1f -> %.1f MiB (a split set larger than the graph's "
                              "largest, which is what the buffer is sized from)\n",
                              __func__, (double) sched->pipe_size / (1024.0 * 1024.0),
                              (double) need / (1024.0 * 1024.0));
            }
        }
        sched->pipe_size = need;
    }
    // The previous consumer of THIS backend's slot must have finished reading it.  Each backend has its own slot
    // memory, and every split records its own backend's free event for the slot it was assigned (see the record after
    // the compute), so this backend's event covers its last reader -- also when the other device's fill was refused
    // and the chain through the other device's events is broken (a serial-path consumer never waits on a copy stream).
    backend->iface.stage_wait(backend, sched_stage_ev(sched, split->backend_id, buf, false));
    void * base = backend->iface.stage_buffer(backend, buf, sched->pipe_size);
    if (base == NULL) {
        if (getenv("GGML_SCHED_STAGE_SELECT_DEBUG") != nullptr) {
            static int warned = 0;
            if (warned++ < 4) {
                GGML_LOG_WARN("%s: pipeline: stage_buffer(%d, %.1f MiB) returned NULL -> the split takes the "
                              "serial path\n", __func__, buf, (double) sched->pipe_size / 1048576.0);
            }
        }
        return false;
    }
    sched->pipe_base[buf]    = base;
    sched->pipe_backend[buf] = split->backend_id;

    size_t off = 0;
    int    k   = 0;
    for (int i = 0; i < split->n_inputs; i++) {
        struct ggml_tensor * input = split->inputs[i].tensor;
        if (!sched_stage_is_host_weight(input)) {
            continue;
        }
        struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, i);
        if (sched_input_gatherable(sched, split, input, input_cpy)) {
            continue;
        }
        const size_t size       = ggml_nbytes(input);
        const size_t alloc_size = sched_stage_tensor_alloc_size(backend, input);
        const size_t tail_zero  = alloc_size > size ? alloc_size - size : 0;
        backend->iface.stage_upload(backend, (char *) base + off, input->data, size, tail_zero,
                                    sched_stage_ev(sched, split->backend_id, buf, true));
        sched->pipe_ent[buf][k].dst  = input_cpy;
        sched->pipe_ent[buf][k].off  = off;
        sched->pipe_ent[buf][k].size = size;
        sched->pipe_ent[buf][k].orig = NULL;
        k++;
        off += (alloc_size + 255u) & ~(size_t) 255u;
    }
    sched->pipe_n_ent[buf] = k;
    sched->pipe_held       = true;
    return k > 0;
}

// The gather/stage crossover for the BELOW-gate band and for a large table (mode 2, the A/B arm): a table this
// big selects the device gather on its own.  The numbers that originally justified the threshold came from a
// corrupted gather pass (see the note at the gather predicate), so it is an arm selector, not a win claim.
static constexpr size_t SCHED_GATHER_TABLE_MIN_BYTES = (size_t) 224 * 1024 * 1024;

static bool sched_input_gatherable(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split,
                                   const struct ggml_tensor * input, const struct ggml_tensor * input_cpy) {
    if (sched->devgather_mode == 0) {
        return false;
    }
    ggml_backend_t split_backend = sched->backends[split->backend_id];
    if (split_backend->iface.moe_cache_gather == NULL) {
        return false;
    }
    // wip/host-pool-speed (#131): a POOL-BACKED table (`--host-experts pool`) gathers at EVERY width.
    // Its whole-table staging is the slow path at every width because the source is the pageable model
    // mapping plus the pool's host alias, and it degrades as coverage rises -- measured on the 122B-A10B
    // across three RDNA4 GPUs, 5258-token prompt: staging 134.3 t/s at FRAC 80 and 12.9 at FRAC 95,
    // versus **969.3 / 1623.5** with the gather, against `pinned`'s 555.1 (`README.md` §18.2).  A PINNED
    // master keeps the staging path: the gather costs it ~47 % prefill at two devices.
    const bool pool_backed = split_backend->iface.moe_cache_pool_backed != NULL &&
                             split_backend->iface.moe_cache_pool_backed(split_backend, input);
    if (sched->devgather_mode == 1) {
        if (!pool_backed) {
            return false;
        }
        const bool bimodal_stage = sched_bimodal_force_stage(sched, split_backend);
        // PREFILL BAND ONLY.  At or below the cache's decode/verify band the routed op is served from the
        // ARENA (the slot-remap read), and taking it over with the gather costs an order of magnitude:
        // measured on the 3-GPU pool arm, decode fell to 1.2-4.1 t/s against 22-47 with staging.
        // wip/flash-next-prefill: ABOVE the band the transport is decided by the measured host-exposure test
        // (`sched_stage_exposure_decides`), which stages when the gather's per-token host read is large enough
        // to be worth the copy engine's overlap and keeps the gather when the set is resident (its costless
        // case) or the profile is unknown.
        const int64_t band = sched_moe_cache_band(split_backend);
        if (!bimodal_stage && band > 0 && sched_stage_batch_tokens(split) <= band) {
            return false;   // the decode/verify arm, unchanged
        }
        // The exposure selector answers "would staging be better than gathering at this width", but the
        // pipeline itself only stages at or above the calibrated staging width gate (`sched_pipe_split_set`).
        // A split below the gate must GATHER: if the selector says stage and the pipeline then refuses to
        // stage it, the input is neither gathered nor staged and falls to the SERIAL whole-table host upload.
        // On a pool-backed host-expert model that is the 16..gate-1 prompt band (25-67 tokens at a long
        // cached prefix): ~46 GiB copied serially for a few dozen tokens (GitHub issue #523).
        const int64_t min_tokens = sched_stage_min_tokens(sched);
        if (!bimodal_stage && min_tokens > 0 && sched_stage_batch_tokens(split) < min_tokens) {
            return true;    // below the staging width gate: gather
        }
        if (sched_stage_exposure_decides(sched, split, split_backend)) {
            return false;   // stage at this prefill width
        }
        return true;        // gather
    }
    // mode 2 (`GGML_SCHED_DEVGATHER=1|force`): the historical A/B arm -- gather below the staging width
    // gate and for a large table, in either host-expert mode.
    const bool below_gate = sched_stage_min_tokens(sched) > 0 &&
                            sched_stage_batch_tokens(split) < sched_stage_min_tokens(sched);
    const bool big_table  = ggml_nbytes(input_cpy) >= SCHED_GATHER_TABLE_MIN_BYTES;
    if (!below_gate && !big_table && !pool_backed) {
        return false;
    }
    for (int ni = 0; ni < split->graph.n_nodes; ni++) {
        const struct ggml_tensor * cand = split->graph.nodes[ni];
        if (cand->op == GGML_OP_MUL_MAT_ID && cand->src[0] == input_cpy && cand->src[2] != NULL &&
            cand->src[2]->ne[1] > sched_moe_cache_band(sched->backends[split->backend_id])) {
            return true;
        }
    }
    return false;
}

// wip/flash-next-prefill: STAGE vs GATHER at prefill width, decided from the ONE quantity that separated every
// measured arm -- the host bytes the device gather would have to pull over the link per token.  Measured, one
// card on Gen5 x8 (28.7 GB/s), 89k prompt, `-ub 8192`, 3 rotated cycles per arm, coverage = what the expert
// cache can keep of the host set:
//
//   shape             host set   coverage   exposed = (1-cov) x set   gather   staged   winner
//   35B-A3B Q8_0       16.3 GB      30 %          11.2 GB / ub        2807.7   2943.9   staged +4.9 %
//   35B-A3B Q8_0       16.3 GB      45 %           8.8 GB / ub        2966.7   2961.7   TIE
//   35B-A3B Q8_0       16.3 GB      56 %           7.0 GB / ub        3072.5   2956.3   gather +3.9 %
//   Flash-Next GSQ     40.0 GB      51 %          16.5 GB / ub        2105     2509     staged +19 %
//   Flash-Next, 2 dev  (tensor)    100 %           ~0                 3419     3029     gather +13 %
//   Flash-Next, 3 dev  (tensor)    100 %           ~0                 3205     3144     gather +1.9 %
//
// So COVERAGE alone is not the predicate (Flash-Next stages at 51 % while the 35B gathers at 56 %); the
// exposure is.  The tie sits at 8.8 GB per 8192-token ubatch = 1.07 MB/token, which at this link is
// ~38 us/token -- the point where a compute-stream host read stops being hideable behind the split, so the
// copy engine's overlap (the pipeline buffers) wins above it and the gather's used-only, copy-free read wins
// below it.  `GGML_SCHED_STAGE_EXPOSE_US` tunes the threshold; `GGML_SCHED_STAGE_SELECT=0` restores the
// gather-every-pool-backed-table rule.
//
// THE STAGING FORM DECIDES THE CROSSOVER (issue #387, TODO #387).  The 38 us/token above is the SLOT form's
// number: one backend owns the stage buffers, consumes them IN PLACE, and the pipeline fills one split ahead.
// A backend that stages per DEVICE instead (`stage_input`, the Meta backend under a `-sm tensor` split) has no
// fill-ahead -- its drain consumes every pending entry at the next `graph_compute`, so a scheduler-level
// prefetch would serialize -- and it pays one extra device-to-device copy of the same bytes.  Its fill hides
// less well, so its own crossover sits higher.  Measured at matched exposure on this box, 89k prompt,
// `-ub 8192`, one arm per coverage point, steady-state seconds per ubatch (`benchmarks/2026-12-12-stage-select-per-form.md`):
//
//   form                     shape (host set)                          crossover
//   slot (1 device)          Flash-Next IQ3_XXS                       ~38 us/token (the r375 calibration)
//   `stage_input` (2-card)   Flash-Next IQ3_XXS        40.9 GiB        ~62 us/token
//   `stage_input` (2-card)   Qwen4-35B-A3B Q8_0        28.7 GiB        ~67 us/token
//   `stage_input` (2-card)   Qwen4-35B-A3B UD-Q4_K_XL  19.9 GiB        ~70 us/token
//
// The exposure is fill BYTES per token over the link rate, which is why it is quant- and residency-independent:
// a smaller host set reaches the same microsecond figure at a HIGHER coverage -- the Q4_K_XL crosses at ~28 %
// coverage where a 40.9 GiB host set needs ~70 %.  It is not *entirely* shape-free (how much compute a split
// has to hide the fill behind moves with the VRAM:host split), which is why the three `stage_input` shapes are
// measured rather than derived, and why both thresholds stay tunable: `GGML_SCHED_STAGE_EXPOSE_US` for the slot
// form, `GGML_SCHED_STAGE_EXPOSE_US_SPLIT` for the `stage_input` one.
//
// Side effect: a wide graph that reaches the exposure test marks `pipe_wide_cur`, which is what lets the NEXT
// wide graph stage (see `pipe_wide_prev`).
static bool sched_stage_exposure_decides(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split,
                                         ggml_backend_t backend) {
    static const bool on = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_STAGE_SELECT");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    static const double thr_us = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_STAGE_EXPOSE_US");
        const double v = e != nullptr ? atof(e) : 0.0;
        return v > 0.0 ? v : 38.0;
    }();
    // The `stage_input` form's own crossover (see the measurement table above).  A mean of the three measured
    // shapes: 62 / 67 / 70 us/token.
    static const double thr_us_split = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_STAGE_EXPOSE_US_SPLIT");
        const double v = e != nullptr ? atof(e) : 0.0;
        return v > 0.0 ? v : 66.0;
    }();
    if (!on || backend->iface.moe_cache_residency == nullptr) {
        return false;   // no selector, or the backend cannot say: keep the gather
    }
    // Mark this graph WIDE before anything can decline it (issue #388).  The width gate's own answer counts as
    // wide, and so does an explicit "stage every batch" (`GGML_SCHED_STAGE_MIN_TOKENS=0`, gate <= 0) above the
    // capture limit -- otherwise that arm would never reach this selector at all and would silently gather, which
    // is not what the knob says.  This used to run AFTER the "is a region carved?" test below, so a run with NO
    // transport region (the r362 zero-carve layout, `GGML_SCHED_STAGE_SELECT=0`, and since r381 any link whose
    // fill cannot keep up) never set `pipe_wide_prev` and never logged its decision -- the reporter's note in
    // issue #388: "the line is printed only with GGML_SCHED_STAGE_SELECT_DEBUG set".
    const int64_t tok_g = sched_stage_batch_tokens(split);
    {
        const int64_t gate = sched_stage_min_tokens(sched);
        if (gate > 0 ? tok_g >= gate : tok_g > SCHED_STAGE_CAPTURE_SAFE_TOKENS) {
            sched->pipe_wide_cur = true;
        }
    }
    // STAGE ONLY WHERE SOMETHING CAN STAGE -- and keep BOTH transports reachable.  A backend may own its staged
    // transport in either of two forms:
    //
    //   * BACKEND SLOTS: `stage_buffer`/`stage_upload`/`stage_wait`.  One buffer per pipeline stage, owned by the
    //     scheduler and consumed IN PLACE (a single device, and a `-sm layer` split).  This is the form the
    //     pipeline drives, and it is the faster one.
    //   * BACKEND-OWNED: `stage_input`.  The backend stages per DEVICE itself -- the META backend under
    //     `-sm tensor` fills each device's own slot on that device's copy stream and then copies it into the
    //     split input before the consumer runs.  That copy is not laziness: the in-place redirect is NOT correct
    //     for an offloaded expert table, whose consumer does not read `simple_tensor->data` (measured: one layer
    //     is destroyed, `ggml_backend_meta_stage_input`'s drain comment keeps the receipt).
    //
    // Both are legitimate transports, and which one is FASTER is a measurement that moves as the code moves: the
    // slot form wins by ~17 % on one card, while the `stage_input` form has measured both behind the gather
    // (100 % coverage, 2 cards) and -- the reason this decision was re-keyed -- in a configuration where it had
    // never been exercised at all.  So this function must never encode "the gather always wins on that tier": it
    // only rules out a backend that has NEITHER form, and the exposure test below decides the transport.  A
    // PINNED master never reaches here (mode 1 returns `false` for it above: the gather costs it ~47 % at two
    // devices).
    const bool has_slots = backend->iface.stage_buffer != nullptr &&
                           backend->iface.stage_upload != nullptr &&
                           backend->iface.stage_wait != nullptr;
    const bool has_owned = backend->iface.stage_input  != nullptr;
    if (!has_slots && !has_owned) {
        return false;
    }
    // IS THE REGION THERE?  The transport region is carved by the WIDE compute view's placement and released at
    // every prefill -> decode transition, while the scheduler issues its first fill BEFORE that placement.  Staging
    // into an uncarved slab is refused (`h2d_stage_buffer`: "slab-only here ... per-slot capacity 0") and the split
    // then takes the SERIAL whole-table upload -- measured on the field shape, a single-ubatch 582-token prompt:
    // 12.3 s at 47 t/s against ~2 s for the gather, because 40 GB of host weights moved through the pageable path.
    // So ask first: no carved region means GATHER this graph (much the better of the two), and the NEXT ubatch
    // stages once the wide view's placement has carved the band.  This also covers the legitimate zero-carve
    // configurations (the cache keeps the whole host set, or staging is off), where the gather is the transport.
    if (ggml_backend_dev_slab_enabled(ggml_backend_get_device(backend)) &&
        ggml_backend_dev_slab_stage_region(ggml_backend_get_device(backend)) == 0) {
        // No region is carved, so there is nothing to stage INTO: the transport is the gather for this graph.
        // Say so once per prefill (issue #388: the reason must be readable at -lv 4, not only under the debug
        // variable), because "gather" here is a layout answer rather than a measurement.
        static int64_t n = 0;
        if (n++ < 8) {
            GGML_LOG_INFO("%s: transport: no H2D staging region is carved on this run, so every host table "
                          "gathers (%lld tok) -- the transport declined at load (GGML_SCHED_STAGE_SELECT=0, "
                          "GGML_SCHED_STAGE=0, or a link whose fill cannot keep up: GGML_SCHED_STAGE_FILL_GBPS)\n",
                          __func__, (long long) tok_g);
        }
        return false;
    }

    // --bimodal: the arena holds complete layers, so staged prefill is
    // preferred whenever staged prefill is available and enabled.  Bypass the width/first-graph/ratio/
    // exposure selection algorithm; user disables (stage off, pipeline off, selector off, no region)
    // returned above and keep their normal behaviour.
    if (sched_bimodal_force_stage(sched, backend)) {
        static int64_t n_bimodal = 0;
        if (n_bimodal++ < 4) {
            GGML_LOG_INFO("%s: transport: --bimodal active -> STAGE (bypassing the exposure/ratio selector; "
                          "%lld tok)\n", __func__, (long long) tok_g);
        }
        return true;
    }
    int64_t covered = 0, host_bytes = 0, gather_read = -1;
    backend->iface.moe_cache_residency(backend, &covered, &host_bytes, &gather_read);
    GGML_UNUSED(gather_read);
    const int64_t tok = tok_g;
    if (tok <= 0 || host_bytes <= covered) {
        return false;   // fully resident (or nothing to read): the gather fetches nothing
    }
    // Issue #669: the first wide graph has no prior gather measurement, and on a short first prompt
    // (e.g. a 444-token Flash-Next request) staging the whole host table set is far slower than the
    // gather: keep the gather until the graph is wide enough for the fill to pay off.
    static constexpr int64_t SCHED_STAGE_FIRST_MIN_TOKENS = 2048;
    const bool step3_first_stage = !sched->pipe_wide_prev && (ggml_backend_sched_step3_mode() & 1) != 0 &&
                                   tok_g >= SCHED_STAGE_FIRST_MIN_TOKENS;
    if (!sched->pipe_wide_prev && !step3_first_stage) {
        return false;   // the first wide ubatch has nothing to overlap the fill with: gather this one
    }
    const double exposed = (double) (host_bytes - covered);
    // THE MEASURED RULE (issue #368).  Once any wide graph has let the gather take an offloaded expert table, this
    // scheduler knows what that gather actually reads per token on THIS box, shape and prompt -- so the transport is
    // decided by comparing it against what a staged whole-table fill has to move, `(host - covered)` per ubatch:
    //
    //   * a staged fill moves every expert the arena does not hold, USED OR NOT;
    //   * the gather moves only the experts that are in neither tier AND routed by this ubatch.
    //
    // Staging's whole advantage is the copy engine's overlap, and the overlap can save at most the read the gather
    // would have done -- so a fill that moves more than about twice the gather's read has nothing left to win, and
    // it still costs the carve, the prefill-time eviction and the arena refill after the drop.  Measured on the
    // delivery's own flash-next shape (89k prompt, `-ub 8192`, `-ncmoe 47 --host-experts pool`): a ratio near 1 on
    // RDMA-class links and on the x8 box, where staging wins by 19-30 %, against ~9 on the reporter's PCIe 3.0 x16
    // box, where its routing concentrates (arena hit rate 0.97 against our 0.59-0.66) and the gather reads almost
    // nothing -- there staging loses by 38 %.  Coverage alone cannot see that difference; the measurement can.
    static const double fill_ratio = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_STAGE_FILL_RATIO");
        const double v = e != nullptr ? atof(e) : 0.0;
        return v > 0.0 ? v : 2.0;
    }();
    float bw = 0.0f;
    if (backend->iface.stage_h2d_gbps != nullptr) {
        bw = backend->iface.stage_h2d_gbps(backend);
    }
    const bool measured = sched->tr_gather_bpt > 0;
    const double fill_bpt = exposed / (double) tok;
    const double ratio    = measured ? fill_bpt / (double) sched->tr_gather_bpt : 0.0;
    const double us_per_tok = bw > 0.0f ? fill_bpt / ((double) bw * 1.0e9) * 1.0e6 : 0.0;
    // Which FORM serves this backend decides the crossover (see the measurement table at the function head):
    // the slot form's 38 us/token cannot be right for `stage_input`, which hides its fill less well.
    const bool owned_form = has_owned && !has_slots;
    const double thr_form = owned_form ? thr_us_split : thr_us;
    // The measured RATIO is the byte comparison, the exposure says whether that volume can hide at all, and the
    // two are used in their own domains (issue #387 -- the ratio alone cannot decide the tier where both the fill
    // and the gather move about the exposed set, which is every `-sm tensor` arm measured: 1.10x-1.35x):
    //
    //   ratio <= 1            the fill moves no more than the gather reads, so it cannot lose on BYTES and it has
    //                         the copy engine -- stage.  This is the one-device pool tier (measured 0.13x-0.72x,
    //                         where staging is +12.6 %/+18.7 % at 56 %/45 % coverage and the exposure test alone
    //                         would have gathered).
    //   ratio >  fill_ratio   the fill moves more than twice what the gather reads: nothing left for the overlap
    //                         to repay, and it still pays the carve and the arena refill -- gather (issue #368).
    //   in between            both transports move comparable volumes, so the ratio has no discriminating power
    //                         and the form-calibrated exposure decides.
    const bool stage = measured ? (ratio <= fill_ratio && (ratio <= 1.0 || us_per_tok >= thr_form))
                                : (us_per_tok >= thr_form);
    if (step3_first_stage && ggml_backend_sched_step3_census()) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: STEP3 stage-first: first wide graph n_tok=%lld exposed=%.1f MiB "
                          "us/tok=%.1f vs %.1f -> %s (no prior gather measurement)\n",
                          __func__, (long long) tok, exposed / (1024.0 * 1024.0), us_per_tok, thr_form,
                          stage ? "STAGE" : "gather");
        }
    }
    // The decision is INFO, not gated on `GGML_SCHED_STAGE_SELECT_DEBUG` (issue #388: the reporter's first run
    // could not read it because the line needed the debug variable, and a transport decision nobody can see is
    // not auditable).  One line per wide graph, capped so a long prefill cannot flood the log.
    {
        static int64_t n_logged = 0;
        if (n_logged++ < 64) {
            if (measured) {
                GGML_LOG_INFO("%s: transport: fill %.2f MB/tok (exposed %.1f MiB / %lld tok) against the gather's "
                              "MEASURED %.2f MB/tok = %.2fx vs %.1fx, exposure %.1f us/tok vs %.1f (%s form) -> %s "
                              "(cache band %lld tok, link %.1f GB/s)\n",
                              __func__, fill_bpt / 1e6, exposed / (1024.0 * 1024.0), (long long) tok,
                              (double) sched->tr_gather_bpt / 1e6, ratio, fill_ratio, us_per_tok, thr_form,
                              owned_form ? "stage_input" : "slot",
                              stage ? "STAGE" : "gather", (long long) sched_moe_cache_band(backend),
                              (double) bw);
            } else {
                GGML_LOG_INFO("%s: transport: exposed %.1f MiB / %lld tok at %.1f GB/s = %.1f us/tok vs %.1f "
                              "(nothing measured yet, %s form) -> %s (cache band %lld tok)\n",
                              __func__, exposed / (1024.0 * 1024.0), (long long) tok, (double) bw, us_per_tok,
                              thr_form, owned_form ? "stage_input" : "slot",
                              stage ? "STAGE" : "gather", (long long) sched_moe_cache_band(backend));
            }
        }
    }
    return stage;
}

static bool sched_stage_is_host_weight(const struct ggml_tensor * input) {
    return input->buffer != NULL &&
           ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           ggml_backend_buffer_is_host(input->buffer);
}

// r507 (issue #494): the used-expert readback tolerates a negative routing id.  Upstream's `llama_moe_cache`
// writes -1 into its `cpu_map` for every expert its CPU arm does NOT compute (`llama-moe-cache.cpp`), and the
// C API keeps that engine compiled and reachable, so a graph can carry such ids.  `GGML_SCHED_IDS_NEGATIVE=0`
// restores the pre-r507 assert: the bisect arm for this class (DIAGNOSTIC.md), never a supported mode.
static bool sched_ids_negative_allowed() {
    static const bool on = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_IDS_NEGATIVE");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

// GGML_SCHED_IDS_NEGATIVE_INJECT=N (diagnostic, default 0): feed N synthetic negative ids through the readback
// test.  The skip is otherwise unreachable from a delivery run (the engine that writes -1 is dormant from the
// command line since r507), so this is what proves the arm on a live graph: the DEFAULT run must skip them and
// count them, and `GGML_SCHED_IDS_NEGATIVE=0` must abort on them -- the same assert the pre-r507 code raised.
// It cannot move a token: the staged expert set is still the real ids' set.
static int64_t sched_ids_negative_inject() {
    static const int64_t n = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_IDS_NEGATIVE_INJECT");
        return e == nullptr ? (int64_t) 0 : (int64_t) atoll(e);
    }();
    return n;
}

// The negative-id census: per host expert table, the number of routing ids the readback skipped, reported once
// per table (cumulative) at INFO, i.e. the `-lv 4` census.  A DELIVERY graph emits no negative id (D208 in
// GREEDY-PURITY.md), so a line here is a report about a foreign graph; it exists because the skip otherwise
// hides the only host-side range check the readback performs.
static std::mutex                                 g_ids_neg_mtx;
static std::unordered_map<const void *, int64_t>  g_ids_neg_tbl;
static int64_t                                    g_ids_neg_total = 0;
static void sched_ids_negative_census(const void * table, int64_t n_skipped) {
    int64_t here  = 0;
    int64_t total = 0;
    {
        std::lock_guard<std::mutex> lock(g_ids_neg_mtx);
        int64_t & e = g_ids_neg_tbl[table];
        const bool first = e == 0;
        e += n_skipped;
        g_ids_neg_total += n_skipped;
        here  = e;
        total = g_ids_neg_total;
        if (!first) {
            return;   // one line per table; the count is cumulative, so a repeat only repeats the number
        }
    }
    GGML_LOG_INFO("%s: negative routing ids skipped: this arm owns no expert for those rows, so nothing is staged "
                  "for them (table %p: %lld so far, %lld over the graph).  Expected only for a FOREIGN graph "
                  "(issue #494): a delivery run emits no negative id, so report one if this appears without the "
                  "C API's llama_moe_cache.  GGML_SCHED_IDS_NEGATIVE=0 restores the assert.\n",
                  __func__, table, (long long) here, (long long) total);
}

// Adaptive gate (issue #50 WIP): whole-tensor staging bypasses the used-expert pruning, so it only
// wins when the batch is wide enough that pruning would not prune much.  The crossover width is
// **link-dependent** (measured: ~2048 tokens at ~14.5 GB/s PCIe5 x4, ~700 at ~25 GB/s PCIe4 x16), so
// the default threshold is calibrated from the backend's measured H2D bandwidth.  An explicit
// GGML_SCHED_STAGE_MIN_TOKENS overrides it (0 = stage for every batch).
static int64_t sched_stage_min_tokens(ggml_backend_sched_t sched) {
    const char * e = GGML_ENV_STR("GGML_SCHED_STAGE_MIN_TOKENS");
    if (e != nullptr) {
        return (int64_t) atoll(e);
    }
    if (sched->stage_min_tokens > 0) {
        return sched->stage_min_tokens;   // no calibration: its probe holds 512 MiB of VRAM on Windows (issue #97)
    }
    static int64_t calibrated = -1;
    if (calibrated < 0) {
        float bw = 0.0f;
        for (int b = 0; b < sched->n_backends; b++) {
            if (sched->backends[b]->iface.stage_h2d_gbps != NULL) {
                bw = sched->backends[b]->iface.stage_h2d_gbps(sched->backends[b]);
                break;
            }
        }
        // Two measured crossover points (issue #50 WIP): ~14.5 GB/s (PCIe5 x4) crosses between 1024
        // and 2048 tokens, ~25 GB/s (PCIe4 x16) below 1024.  Anchor at 1536 for 14.5 GB/s and take a
        // first-order slope; GGML_SCHED_STAGE_MIN_TOKENS overrides it.
        const double t = 1536.0 - 132.0*(double(bw) - 14.5);
        // Floor the gate above the widest verify batch (16), so a decode/verify batch can never stage
        // whole expert tensors even on a link fast enough to push the crossover to 0.  An unknown link
        // (bw <= 0) falls to the same conservative floor, since t is then large anyway.
        calibrated = (int64_t) (t > 64.0 ? t : 64.0);
        GGML_LOG_INFO("%s: H2D staging calibration: %.1f GB/s -> min_tokens=%lld\n",
                      __func__, double(bw), (long long) calibrated);
        if (GGML_ENV_STR("GGML_SCHED_STAGE") != nullptr) {
            // ggml's INFO level maps to TRACE verbosity, which is below llama.cpp's default threshold,
            // so a field log would not show which gate this host actually chose (only the messages
            // emitted before llama_log_set installs the filter get through by default).  An explicit
            // GGML_SCHED_STAGE=1 means the user asked for staging and wants to see the decision, so
            // that case also gets a notice at the level that survives by default.  If staging ever
            // becomes default-on this stays silent unless the variable is set.
            GGML_LOG_WARN("%s: H2D staging: %.1f GB/s link -> whole-weight uploads staged from %lld tokens\n",
                          __func__, double(bw), (long long) calibrated);
        }
    }
    return calibrated;
}

// A constant 2-D "weight" whose K is at most 16 is not a layer projection: it is a hyper-connection stream mix
// (NemoChonk: hc weights {n_stream} / [n_stream, n_stream] times streams [n_stream, n_embd*n_tokens]), whose
// src1->ne[1] is n_embd*n_tokens.  Read first, it made every NemoChonk decode a 6144-token graph.  Such a matmul is
// skipped and its width F remembered; after a skip a count is taken only where it is proven -- a MUL_MAT_ID whose
// ne[2] divides F, or a qualifying MUL_MAT whose activation holds F elements per column row (src1->ne[0]*ne[1] == F,
// an [n_embd, n_tokens] input) -- and with no proof the answer stays F (the old over-report: never a smaller count
// than before for a graph that holds such a matmul).  A graph without one takes exactly the old path.
//
// THE SAME RULE as ggml_cuda_graph_n_tokens (ggml-cuda.cu), the CUDA graph-capture width: a split that holds such a
// matmul (sched_graph_has_tiny_k) takes its count from this function over the split's graph -- the object the backend computes -- so the
// staging width (in-place consume above SCHED_STAGE_CAPTURE_SAFE_TOKENS) and the capture width are one number for one
// graph.  Change one, change the other.  (The callback_eval path computes graph views, not split->graph; it is a
// debug / imatrix path.)
static int64_t g_sched_n_tiny_k = 0;

static void sched_tiny_k_report(void) {
    fprintf(stderr, "sched_graph_n_tokens: splits that hold a tiny-K (hyper-connection) matmul: %lld\n", (long long) g_sched_n_tiny_k);
}

// a split build met a tiny-K matmul: count it (reported at exit under GGML_CUDA_GRAPH_TRACE)
static void sched_tiny_k_seen(void) {
    static const bool trace = [] {
        const char * e = getenv("GGML_CUDA_GRAPH_TRACE");
        if (e != nullptr && e[0] != '\0') {
            atexit(sched_tiny_k_report);
            return true;
        }
        return false;
    }();
    (void) trace;
    g_sched_n_tiny_k++;
}

static int64_t sched_graph_n_tokens(const struct ggml_cgraph * cgraph) {
    const int64_t tiny_k = SCHED_GRAPH_TINY_K;
    int64_t f = -1;   // src1->ne[1] of the first skipped tiny-K matmul
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const struct ggml_tensor * node = cgraph->nodes[i];

        if (node->op == GGML_OP_MUL_MAT_ID) {
            if (f < 0 || (node->ne[2] > 0 && f % node->ne[2] == 0)) {
                return node->ne[2];
            }
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT && node->src[0] != NULL && node->src[1] != NULL &&
            node->src[0]->op == GGML_OP_NONE && node->src[0]->ne[2] == 1) {
            if (node->src[0]->ne[0] <= tiny_k) {
                if (f < 0) {
                    f = node->src[1]->ne[1];
                }
                continue;
            }
            if (f < 0 || node->src[1]->ne[0]*node->src[1]->ne[1] == f) {
                return node->src[1]->ne[1];
            }
        }
    }
    if (f >= 0) {
        return f;
    }

    // No weight matmul found in this split: fall back to the first node's second dim.
    return cgraph->n_nodes > 0 ? cgraph->nodes[0]->ne[1] : 0;
}

// whether the graph holds a tiny-K matmul (the qualifier of the rule above), anywhere
static bool sched_graph_has_tiny_k(const struct ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const struct ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT && node->src[0] != NULL && node->src[1] != NULL &&
            node->src[0]->op == GGML_OP_NONE && node->src[0]->ne[2] == 1 && node->src[0]->ne[0] <= SCHED_GRAPH_TINY_K) {
            return true;
        }
    }
    return false;
}

static int64_t sched_stage_batch_tokens(const struct ggml_backend_sched_split * split) {
    if (split->graph.n_nodes == 0) {
        return 0;
    }
    if (split->n_tokens_hc >= 0) {
        return split->n_tokens_hc;
    }
    const struct ggml_tensor * node = split->graph.nodes[0];
    if (node->op == GGML_OP_MUL_MAT_ID && node->src[2] != NULL) {
        // MUL_MAT_ID: src[2] is the router's expert ids, ne[1] is the token count
        return node->src[2]->ne[1];
    }
    if (node->src[1] != NULL) {
        return node->src[1]->ne[1];
    }
    return 0;
}

// r35 (default ON; this was the r33 opt-in A/B candidate).  A split input that is (a view of) a user
// graph input is written by the host on every ubatch, so the async H2D path below - which copies
// straight from that host pointer - can read the next ubatch's value, or a torn/racing one.  The
// recurrent-state copy (`rs_s_copy`) is always consumed through such views (`ggml_view_*` does not
// propagate GGML_TENSOR_FLAG_INPUT), so it was taking the async path and racing the host overwrite.
// This forces the synchronous copy for these tensors while leaving the host-resident weight uploads
// on the async/staged path.  Issue #87; the reporter confirmed the fix.
// `GGML_SCHED_SYNC_GRAPH_INPUTS=0` restores the r26 behaviour (A/B / bisect only).
// r220: `GGML_SCHED_COPY_EVENT=shared` restores the pre-r220 behaviour, where every cross-backend
// input copy re-records the backend's shared per-device `copy_event` and the destination stream waits on
// it.  Kept as the kill switch for A/B and bisection: on HIP a queued stream wait resolves against the
// latest record, so the shared event re-binds consumers of copies still in flight and serializes
// independent copies (see the iface comment).  Default: one event per copy.
static bool sched_shared_copy_event(void) {
    static const bool shared = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_COPY_EVENT");
        return e != nullptr && strcmp(e, "shared") == 0;
    }();
    return shared;
}

static bool sched_sync_graph_inputs(void) {
    static const bool enabled = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_SYNC_GRAPH_INPUTS");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// r235: a host-resident split input above the backends' async-snapshot limit (GGML_BACKEND_ASYNC_SNAPSHOT_MAX) is
// copied synchronously instead of through the set_tensor_async branch below.  That branch hands the backend the
// caller's LIVE host pointer, and above the limit no backend snapshots it (the CUDA ring stops at the limit), so
// the copy engine reads the source when the stream reaches the copy, not when it is issued.  The input that bites
// is a CPU split's output -- the token embeddings when the table is on the CPU (`model.input_embed` / `node_1`,
// 41,943,040 bytes for a 2048-token ubatch) -- which the next ubatch's CPU split rewrites in place: a copy still
// queued behind earlier work then reads the next ubatch's bytes, or a torn mix of the two, and the prefill is
// corrupted from layer 0 on (wrong but fluent text, different from run to run).  Upstream ggml copies every host
// input synchronously; this keeps that guarantee for the large ones while the small ones keep the ring snapshot
// (r90) and a host-resident WEIGHT keeps the asynchronous copy at any size (a weight -- partial offload, a host
// expert master -- is not rewritten in place, and where the delivery does rewrite one, its own staging ring owns
// the ordering).  `GGML_SCHED_ASYNC_LARGE_HOST_INPUT=1` restores the asynchronous copy (A/B and bisection only).
static bool sched_async_large_host_input(void) {
    static const bool on = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_ASYNC_LARGE_HOST_INPUT");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// Per-scheduler state of the split loop, kept outside the loop so two schedulers can interleave their splits
// (ggml_backend_sched_graph_compute_async_pair).  The ids readback cache: consecutive expert inputs of one
// split, e.g. a merged gate/up pair, share the routing ids.
struct ggml_backend_sched_compute_state {
    ggml_tensor * prev_ids_tensor = nullptr;
    std::vector<int32_t> ids;
    std::vector<ggml_bitset_t> used_ids;
    int prev_backend_id = -1;
};

// Copy one split input to the split backend.  Expert inputs of a host-resident routed
// table are handled here (staging hand-off, the MoE expert cache take-over/gather/update,
// then used-expert pruning); upstream #29943 moved the pruning to llama_context::
// sched_copy_experts, but the delivery keeps it here so the scheduler stays cache-aware
// and upstream's llama_moe_cache (behind --moe-cache-mib) stays dormant.
// r220: the next per-copy event for a source backend.  A ring, so a wrap re-records a slot only after its
// previous record has completed: re-recording one that a consumer still has queued would re-bind that
// consumer to the new record (the very hazard per-copy events exist to remove).  Used by the general
// cross-backend copy below and by block 0019 (two-lane-prefill)'s eager copies.
static ggml_backend_event_t ggml_backend_sched_next_copy_event(ggml_backend_sched_t sched, int backend_id) {
    ggml_backend_event_t & ev = sched->copy_events[backend_id][sched->copy_event_next[backend_id]];
    sched->copy_event_next[backend_id] = (sched->copy_event_next[backend_id] + 1) % GGML_SCHED_COPY_EVENTS;
    const bool wrapped = ++sched->copy_event_used[backend_id] > GGML_SCHED_COPY_EVENTS;
    if (ev == NULL) {
        ev = ggml_backend_event_new(sched->backends[backend_id]->device);
        if (ev == NULL) {
            return NULL;
        }
    } else if (wrapped) {
        ggml_backend_event_synchronize(ev);
    }
    return ev;
}

// returns true if the copy is reading asynchronously from host memory; the caller must then synchronize the
// split backend before that host memory is reused (upstream 62d6c8cb3, D103)
static bool ggml_backend_sched_copy_input(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, int input_id, ggml_backend_sched_compute_state & st) {
    const int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];
    struct ggml_tensor * input = split->inputs[input_id].tensor;

    // block 0019: this input was already copied right after its producer (an eager copy, issued on the
    // producer's queue); only order this backend after that copy and skip the lazy one.  The `bool` contract is
    // D103's: nothing here read host memory, so no pending host read is reported.  The slot is found by TENSOR
    // because the delivery passes the tensor rather than its index (D103); the patch's base passed `input_id`.
    if (split->input_events != NULL) {
        for (int i = 0; i < split->n_inputs; i++) {
            if (split->inputs[i].tensor == input && split->input_events[i] != NULL) {
                ggml_backend_event_wait(split_backend, split->input_events[i]);
                split->input_events[i] = NULL;
                return false;
            }
        }
    }

    ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
    struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, input_id);

    // read before the previous split, wait for the copy only
    if (sched->prefetch_split >= 0 && split == &sched->splits[sched->prefetch_split]) {
        for (int i = 0; i < sched->n_prefetched; i++) {
            if (sched->prefetched[i] == input) {
                ggml_backend_event_synchronize(sched->prefetch_events[sched->prefetch_backend_id]);
                return false;
            }
        }
    }

    auto & prev_ids_tensor = st.prev_ids_tensor;
    auto & ids             = st.ids;
    auto & used_ids        = st.used_ids;

    // upstream 62d6c8cb3 (D103): the fast async host-input path, taken before the delivery's input branch.  Its
    // host source IS a per-ubatch host buffer, which is why it is the one path that reports a pending host read;
    // `events[..][..] == NULL` means no in-flight graph is using that copy slot, so it needs no synchronize here
    // (the caller synchronizes the split backend after the input pass).  With pipeline parallelism the events
    // exist, so this guard disables the path -- upstream's own contract.
    ggml_backend_buffer_t input_buf = input->view_src ? input->view_src->buffer : input->buffer;
    if (sched->fast_async_host_input[split_backend_id] && sched->events[split_backend_id][sched->cur_copy] == NULL &&
            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
            ggml_backend_buffer_is_host(input_buf) && !ggml_backend_sched_is_host_weight(input) && ggml_nbytes(input) > 0) {
        const bool snapshotted = split_backend->iface.set_tensor_async_snapshots != NULL &&
            split_backend->iface.set_tensor_async_snapshots(split_backend, input_cpy, input->data, ggml_nbytes(input));
        ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
        // The snapshot-at-issue contract: when the backend copied the host source before returning, the
        // scheduler does not need to drain the split backend for this input (the caller may reuse the
        // source immediately).  Without the contract, keep the conservative drain.
        return !snapshotted;
    }

    if ((input->flags & GGML_TENSOR_FLAG_INPUT) ||
        (sched_sync_graph_inputs() && ggml_backend_sched_graph_input(input) != nullptr)) {
        if (sched->async_inputs && input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer) &&
                split_backend->iface.set_tensor_async != NULL && split_backend->iface.event_wait != NULL) {
            // stream-ordered host input copy: wait for this backend's previous split on-stream, then enqueue the
            // H2D; the host goes on without blocking. The caller must not modify the input data until the graph has
            // been computed (ggml_backend_sched_synchronize)
            if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
            }
            ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input_cpy));
        } else {
            // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
            if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                if (sched->defer_alloc_sync_active) {
                    sched_defer_sync_copy_slots(sched, split_backend_id);
                } else {
                    ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                }
            } else {
                ggml_backend_synchronize(split_backend);
            }
            ggml_backend_tensor_copy(input, input_cpy);
        }
        return false;
    } else {
        // D103 (the `bool` contract): every path in this block reads a READ-ONLY host source -- the host expert
        // master or the model weights, never a per-ubatch host buffer -- so none of them reports a pending host
        // read (`return false`), and the caller must not serialize the split backend for them.
        // wip/flash-next-prefill: in PIPELINE mode the split input IS an offset inside the current buffer -- wait
        // for that buffer's fill, point the input at it, and consume it in place.  No lookup, no drain, and the
        // capture-safety width check below.
        if (sched->pipe_on) {
            const size_t pipe_off = sched_pipe_entry_off(sched, input_cpy);
            if (pipe_off != (size_t) -1 && sched_stage_batch_tokens(split) > SCHED_STAGE_CAPTURE_SAFE_TOKENS) {
                const int b = sched->pipe_cur;
                ggml_backend_event_wait(split_backend, sched_stage_ev(sched, sched->pipe_backend[b], b, true));
                auto ent = sched_pipe_entry(sched, b, input_cpy);
                if (ent != NULL && ent->orig == NULL) {
                    ent->orig = input_cpy->data;   // restored once this split's compute is enqueued
                }
                input_cpy->data = (char *) sched->pipe_base[b] + pipe_off;
                return false;
            }
        }
        // A backend that stages per DEVICE (the Meta backend, where the upload is spliced across devices) owns
        // its own transport: `stage_input` lands each device's chunk in that device's ring slot and takes over
        // the ordering.  `callback_eval` splits one split into several compute calls, which this hand-off does
        // not model.  Reached only for a split the gates marked stageable (`split->stage_ok`, computed in the
        // split loop above) -- NOT for the pipeline's splits, which were consumed in place before this point.
        if (!sched->pipe_on && split->stage_ok &&
            sched->callback_eval == NULL &&
            split_backend->iface.stage_input != NULL && sched_stage_is_host_weight(input)) {
            if (split_backend->iface.stage_input(split_backend, input, input_cpy)) {
                static bool logged = false;
                if (!logged) {
                    logged = true;
                    GGML_LOG_INFO("%s: transport: staging through %s's per-device ring (it has no backend "
                                  "slots, so this is its pipeline)\n", __func__,
                                  ggml_backend_name(split_backend));
                }
                return false;
            }
        }

        // wait for the split backend to finish using the input before overwriting it.  exp37:
        // the meta backend has no event_record/event_wait, so this falls through to a FULL host
        // synchronize of both devices per expert upload, which keeps the host from running ahead.
        // wip/moe-expert-cache: a cache-managed expert input is NOT overwritten - the backend hook
        // fills its own arena and skips the copy - so the wait is deferred to the copy paths below
        // (an all-resident cached decode then no longer synchronizes both devices per MoE op, which
        // measured +25%).
        auto wait_before_overwrite = [&]() {
            if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_synchronize(split_backend);
            }
        };

        // when offloading MoE weights, we can reduce the amount of data copied by copying only the experts that are used
        // wip/moe-expert-cache: find THE `MUL_MAT_ID` consumer of this input copy, not just the
        // split's first node.  A cache-merged split holds the layer's routed gate/up/down
        // together, so `nodes[0]` is the gate and only the first input would ever be hooked.
        ggml_tensor * node = nullptr;
        int node_n_consumers = 0;
        for (int ni = 0; ni < split->graph.n_nodes; ni++) {
            ggml_tensor * cand = split->graph.nodes[ni];
            if (cand->op == GGML_OP_MUL_MAT_ID && cand->src[0] == input_cpy) {
                // A split can hold more than one MUL_MAT_ID consumer of the same expert
                // weight: qwen4exp's 0-row gathered logits tail sits next to the full-row
                // unmasked MTP export.  Either consumer's routing is not enough: the tail's
                // ids are empty (nothing is staged) and the export's ids are computed by
                // this very split (not ready at staging time, so they cannot drive a pruned
                // fill and the cache must not take the copy over).  Count them and let the
                // general input path copy the whole table for every consumer.
                node_n_consumers++;
                if (node == nullptr) {
                    node = cand;
                }
            }
        }
        // wip/moe-expert-cache (session 7) takeover fast path: an identity table reads the
        // arena with its own routing ids.  Take the input over BEFORE the ids readback so the
        // readback, the full device synchronize it forces, the used-expert pruning and the copy
        // are all skipped.
        //
        // TODO #133: NO band restriction.  It used to be decode/verify only, on the assumption that
        // prefill needs the scheduler's staged copy -- but an IDENTITY table (slot == expert, every
        // expert resident) is served from the arena with the raw ids at ANY width, and the staged copy
        // was the whole per-ubatch defect: on three RDNA4 GPUs with a 100 %-resident arena it re-copied
        // 61 GiB out of VRAM for a 3049-token prompt (once per table per ubatch, serialised against the
        // compute) and left 3-GPU prefill SLOWER than 1-GPU.  `moe_cache_take_over` is identity-only by
        // construction, so a non-identity table above the band still takes the staging/upload path below.
        if (node != nullptr && node_n_consumers == 1 &&
            ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            ggml_backend_buffer_is_host(input->buffer) &&
            split_backend->iface.moe_cache_take_over != NULL) {
            if (split_backend->iface.moe_cache_take_over(split_backend, input, input_cpy, node->ne[2])) {
                return false;
            }
        }

        // The routing may be computed by THIS split, in which case it is uninitialised when the
        // split's inputs are copied: with `-nkvo` the attention runs on the host, so the GPU split
        // that begins at its output also holds the router chain (the split pass only starts a new
        // split for a host weight once the split has an input to reuse).  Every
        // routing-dependent shortcut below -- the pruned upload, the device gather and the expert
        // cache's update -- would then read the previous split's leftover memory: an id outside
        // `[0, n_expert)` aborts the `GGML_ASSERT` in the readback loop, and one inside it silently
        // selects the wrong experts.  Stand all three down and let the general input path copy the
        // whole table instead (same fallback as a split with two consumers of one expert table).
        // Issue #129.
        const bool host_expert_input = node != nullptr && input->buffer != NULL &&
            ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            ggml_backend_buffer_is_host(input->buffer);
        bool ids_computed_here = false;
        if (host_expert_input && node->op == GGML_OP_MUL_MAT_ID && node->src[2] != nullptr) {
            const ggml_tensor * ids_root = node->src[2];
            while (ids_root->view_src != nullptr) {
                ids_root = ids_root->view_src;
            }
            for (int ni = 0; ni < split->graph.n_nodes && !ids_computed_here; ni++) {
                ids_computed_here = split->graph.nodes[ni] == ids_root;
            }
        }

        if (host_expert_input && node_n_consumers == 1 && !ids_computed_here) {

            const int64_t n_expert   = node->op == GGML_OP_MUL_MAT_ID ? input->ne[2] : input->ne[1];
            const size_t expert_size = node->op == GGML_OP_MUL_MAT_ID ? input->nb[2] : input->nb[1];

            // get the ids
            ggml_tensor * ids_tensor = node->src[2];
            ggml_backend_t ids_backend = split_backend;

            if (ggml_nelements(ids_tensor) == 0) {
                return false;
            }

            // if the ids tensor is also an input of the split, it may not have been copied yet to the split backend
            // in that case, we use the original ids tensor
            for (int i = 0; i < split->n_inputs; i++) {
                if (split->inputs[i].tensor == input) {
                    continue;
                }
                if (ids_tensor == ggml_backend_sched_split_input_copy(sched, split, i)) {
                    ids_tensor = split->inputs[i].tensor;
                    ids_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[i].tensor);
                    break;
                }
            }

            // Sync-free decode device remap (GGML_MOE_DEVREMAP): the backend turns the device
            // routing into slot ids itself, so this input needs no ids readback and no synchronize.  Only when the ids
            // were not substituted from another backend (they are then ordered on this split backend's stream).
            if (node->ne[2] <= sched_moe_cache_band(split_backend) && ids_backend == split_backend &&
                ids_tensor->buffer != NULL && !ggml_backend_buffer_is_host(ids_tensor->buffer) &&
                split_backend->iface.moe_cache_remap != NULL &&
                split_backend->iface.moe_cache_remap(split_backend, input, input_cpy, ids_tensor, true) &&
                split_backend->iface.moe_cache_remap(split_backend, input, input_cpy, ids_tensor, false)) {
                return false;
            }

            // wip/moe-expert-cache (B2): device-side expert gather.  Copy only the routed
            // experts from the host master into `input_cpy`, reading the routing on the device,
            // so the host ids readback and its full device synchronize are skipped.  A backend
            // that cannot serve the layout (or the gate off) falls through to the host path.
            if (sched_input_gatherable(sched, split, input, input_cpy) &&
                ids_tensor->buffer != NULL && !ggml_backend_buffer_is_host(ids_tensor->buffer) &&
                split_backend->iface.moe_cache_gather != NULL) {
                // NO `wait_before_overwrite()`: the gather runs on the split backend's COMPUTE
                // stream (the same one that read `input_cpy` for the previous pass), so the write
                // is already ordered after that read.  The wait exists for the `set_async` copy
                // path, whose copies are on the copy stream; skipping it here is what removes the
                // per-op full device synchronize (SCHEDSYNC 1.12 -> ~0.1 ms/call on `-sm tensor`).
                if (split_backend->iface.moe_cache_gather(
                        split_backend, input, input_cpy, ids_tensor, 0, -1)) {
                    // issue #368: this graph's transport was the gather for at least one host table, so its host
                    // read is measurable at the end of the graph (see the sample in `compute_splits`).
                    sched->tr_gathered_cur = true;
                    return false;
                }
            }

            // wip/moe-expert-cache (B2): fallback host path (the gather above did not fire).
            // The input backend sync is deferred to here so the gather (which reads the static
            // host master, not the device `input_cpy`) does not pay it: on `-sm tensor` that
            // sync is a full meta synchronize (~1.5 ms/op when the pipeline is not drained).
            ggml_backend_synchronize(input_backend);
            if (ids_tensor != prev_ids_tensor) {
                ids.resize(ggml_nbytes(ids_tensor) / sizeof(int32_t));
                ggml_backend_tensor_get_async(ids_backend, ids_tensor, ids.data(), 0, ggml_nbytes(ids_tensor));
                ggml_backend_synchronize(ids_backend);

                // find the used experts
                used_ids.clear();
                used_ids.resize(ggml_bitset_size(n_expert));
                // r507 (issue #494): an id < 0 is "this expert is not this arm's to stage" (see
                // `sched_ids_negative_allowed`).  Skipping it cannot change what is staged for the experts this
                // arm DOES own; the UPPER bound stays an assert, because an id at or above `n_expert` is a
                // defect on any arm.
                const bool    neg_ok   = sched_ids_negative_allowed();
                const int64_t n_inject = sched_ids_negative_inject();
                int64_t       n_neg    = 0;
                int64_t       n_used   = 0;
                for (int64_t i1 = 0; i1 < ids_tensor->ne[1]; i1++) {
                    for (int64_t i0 = 0; i0 < ids_tensor->ne[0]; i0++) {
                        const int32_t id = ids[i1 * ids_tensor->nb[1]/sizeof(int32_t) + i0 * ids_tensor->nb[0]/sizeof(int32_t)];
                        if (id < 0 && neg_ok) {
                            n_neg++;
                            continue;
                        }
                        GGML_ASSERT(id >= 0 && id < n_expert);
                        ggml_bitset_set(used_ids.data(), id);
                        n_used++;
                    }
                }
                for (int64_t inj = 0; inj < n_inject; inj++) {
                    int32_t id = -1;   // synthetic; a real one, and the bisect arm must still abort on it
                    if (id < 0 && neg_ok) {
                        n_neg++;
                        continue;
                    }
                    GGML_ASSERT(id >= 0 && id < n_expert);
                }
                if (n_neg > 0) {
                    sched_ids_negative_census(input, n_neg);
                }

                prev_ids_tensor = ids_tensor;

                if (n_used == 0) {
                    // every id was negative, so this arm owns none of the routed experts: stage NOTHING.  The
                    // copy path below begins by scanning for the first set bit, and an empty bitset has none --
                    // the empty case has to be handled here, not left to that scan.
                    return false;
                }
            }

            // wip/moe-expert-cache: drive the backend's per-(layer, expert) residency
            // policy from the true host master (`input`) and the routing (see the iface
            // comment in ggml-backend-impl.h).  Inert unless the backend implements it and
            // MOE_EXPERT_CACHE_MIB is set.
            if (split_backend->iface.moe_cache_update != NULL) {
                const bool took = split_backend->iface.moe_cache_update(
                        split_backend, input, input_cpy, ids.data(),
                        ids_tensor->ne[0], ids_tensor->ne[1],
                        ids_tensor->nb[0], ids_tensor->nb[1], 0, -1, nullptr, 0);
                if (took) {
                    // the cache filled its compact slots and staged the slot-remapped ids; the
                    // consuming op reads the arena (see `moe_cache_get_table`), so the whole
                    // full-tensor expert copy below is skipped for this input.
                    return false;
                }
                // WIP STEP 3: a short chunk/tail whose take-over declined (a stood-down table, or a
                // residency state the decode remap cannot express) used to fall through to the
                // per-used-run copy below -- hundreds of tiny pageable/D2D ranges per ubatch.  Serve it
                // with the device gather: one kernel per table, routing read on the device, no id host
                // readback and no run fragmentation.  Same stream as update_host, so the arena state it
                // just touched is ordered.
                // Honor the normal gather predicate here too: a decode/verify-band decline must
                // use the scheduler copy path below instead of letting the gather take over the
                // routed op and hold off the deferred arena sizing (PR #703).
                if ((ggml_backend_sched_step3_mode() & 2) != 0 &&
                    sched_input_gatherable(sched, split, input, input_cpy) &&
                    ids_tensor->buffer != NULL && !ggml_backend_buffer_is_host(ids_tensor->buffer) &&
                    split_backend->iface.moe_cache_gather != NULL &&
                    split_backend->iface.moe_cache_gather(split_backend, input, input_cpy, ids_tensor, 0, -1)) {
                    if (ggml_backend_sched_step3_census()) {
                        static int64_t n_logged = 0;
                        if (n_logged++ < 64) {
                            const int64_t n_tok = ids_tensor->ne[1];
                            const int64_t n_used = ids_tensor->ne[0];
                            const int64_t n_exp = input->ne[2] > 0 ? input->ne[2] : 1;
                            GGML_LOG_INFO("%s: STEP3 tail-gather: n_tok=%lld n_used=%lld n_expert=%lld "
                                          "table=%.1f MiB rows/expert=%.2f\n",
                                          __func__, (long long) n_tok, (long long) n_used,
                                          (long long) n_exp, (double) ggml_nbytes(input) / (1024.0*1024.0),
                                          (double) (n_tok * n_used) / (double) n_exp);
                        }
                    }
                    sched->tr_gathered_cur = true;
                    return false;
                }
            }

            // wip/apu-expert-gtt P5: PREFILL STREAMING.  The backend's own store may already hold some of these
            // experts (a D2D fills them), and the rest are read COALESCED instead of one `set_tensor_async` per
            // run.  `used_ids` is the very bitset the copy below would use, so this can never disagree with it,
            // and a decline (or a fill that failed part-way) falls through to the copy, which overwrites whatever
            // was written.  It runs on the backend's compute stream -- the one that read `input_cpy` last -- so
            // it takes no `wait_before_overwrite()`, exactly like the device gather above.
            if (split_backend->iface.moe_cache_prefill_stream != NULL &&
                split_backend->iface.moe_cache_prefill_stream(split_backend, input, input_cpy, used_ids.data(),
                        n_expert, ids_tensor->ne[1])) {
                return false;
            }

            // group consecutive experts and copy them together
            auto copy_experts = [&](int32_t first_id, int32_t last_id) {
                const size_t expert_offset = first_id * expert_size;
                const size_t expert_size_copy =  (last_id - first_id + 1) * expert_size;
                const size_t padding = std::min<size_t>(expert_size, 512);
                const size_t padding_end = last_id < n_expert - 1 ? padding : 0;

                ggml_backend_tensor_set_async(split_backend,
                    input_cpy,
                    (const uint8_t *)input->data + expert_offset, expert_offset,
                    // copy a bit extra at the to ensure there are no NaNs in the padding of the last expert
                    // this is necessary for MMQ in the CUDA backend
                    expert_size_copy + padding_end);
            };

            wait_before_overwrite();
            int id = 0;
            while (!ggml_bitset_get(used_ids.data(), id)) {
                id++;
            }
            int32_t first_id = id;
            int32_t last_id = first_id;

            for (++id; id < n_expert; ++id) {
                if (!ggml_bitset_get(used_ids.data(), id)) {
                    continue;
                }

                if (id == last_id + 1) {
                    last_id = id;
                    continue;
                }

                copy_experts(first_id, last_id);

                first_id = id;
                last_id = id;
            }
            copy_experts(first_id, last_id);
        } else {
            wait_before_overwrite();
            // upstream `llama_moe_cache` (`--moe-cache-mib`): its slot map is a host weight that a
            // GET_ROWS reads, so it lands here (it has no MUL_MAT_ID consumer).  The copy callback
            // plans the slots, uploads the missing experts and fills the slot map.  Without this
            // call the map is never written (it stays 0xff = -1 over the whole tensor) and the
            // cached layer's MUL_MAT_ID indexes the expert bank with -1, i.e. reads one expert
            // below the bank: a silent wrong result where that address is mapped (gfx1201, mean
            // NMSE 4.02e-03 on test-llama-archs' `MoE cache` row) and a GPU memory fault where it
            // is not (gfx1151, async-input off).  The delivery's own host-expert staging/pruning
            // above owns every expert table, so the callback only ever answers for the slot map.
            if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&
                sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
                return false;
            }
            // A device-to-device input copy runs on the SOURCE backend's stream (cuda cpy_tensor_async), so it is
            // not ordered after work already queued on the split backend - including an outbound copy of an
            // earlier split's output, issued on this backend's stream AFTER that split's event was recorded.  With
            // the allocator reusing that output's region for this input, the copy could overwrite the output
            // before it was copied out.  Record a fresh event on the split backend and make the source wait on it.
            if (input_backend != split_backend && input_backend->iface.event_wait != NULL &&
                sched->events[split_backend_id][sched->cur_copy] != NULL &&
                !(input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer))) {
                ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
                ggml_backend_event_wait(input_backend, sched->events[split_backend_id][sched->cur_copy]);
            }
            // A host-resident split input (a graph input or a small CPU-resident
            // intermediate: `inp_pos`, `attn_inp_k_idxs`, ...) is re-copied on every split of a
            // merged routed-MoE band (hundreds per pass).  The plain fallback below blocks the
            // host on `ggml_backend_event_synchronize` for the whole previous split; enqueue the
            // 1-D H2D on the split backend's compute stream after an in-stream event wait instead.
            // A simple device backend (event_wait set) takes this; the meta backend's
            // `set_tensor_async` only understands a whole split tensor, so it keeps the copy below.
            const bool host_src = input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer);
            const bool dev_dst  = input_cpy->buffer != NULL && !ggml_backend_buffer_is_host(input_cpy->buffer);
            // ... but not for one above the snapshot limit that is not a weight: see
            // sched_async_large_host_input().  Above the limit the backend reads the caller's live pointer in
            // place, and a CPU split's output (40 MiB of token embeddings per 2048-token ubatch) is rewritten in
            // place by the next ubatch, so those take the synchronous copy below -- as upstream ggml does for
            // every host input.
            const bool host_large = ggml_nbytes(input_cpy) > GGML_BACKEND_ASYNC_SNAPSHOT_MAX &&
                input->buffer != NULL &&
                ggml_backend_buffer_get_usage(input->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                !sched_async_large_host_input();
            if (host_src && dev_dst && !host_large && split_backend->iface.set_tensor_async != NULL &&
                split_backend->iface.event_wait != NULL) {
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                } else {
                    ggml_backend_synchronize(split_backend);
                }
                ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input_cpy));
            } else {
            // r220: issue the cross-backend copy on the SOURCE stream and order this split on a PER-COPY
            // event.  The plain `cpy_tensor_async` below records the backend's shared per-device
            // `copy_event` and makes the destination stream wait on it, and a queued HIP stream wait binds
            // to the LATEST record at execution: a copy still in flight from another split (or another lane)
            // re-records the shared event and re-binds this wait to it, so independent copies serialize
            // against each other.  With an event per copy nothing is ever re-bound.  A backend without
            // events (CPU, the meta backend) keeps the old path.
            bool copied = false;
            const int input_backend_id = ggml_backend_sched_backend_id(sched, input_backend);
            if (!sched_shared_copy_event() && input_backend_id >= 0 && split_backend->iface.cpy_tensor_async_nowait != NULL &&
                input_backend->iface.event_record != NULL && split_backend->iface.event_wait != NULL) {
                ggml_backend_event_t copy_ev = ggml_backend_sched_next_copy_event(sched, input_backend_id);
                if (copy_ev != NULL && split_backend->iface.cpy_tensor_async_nowait(input_backend, split_backend, input, input_cpy, copy_ev)) {
                    ggml_backend_event_wait(split_backend, copy_ev);
                    copied = true;
                }
            }
            // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
            // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
            if (!copied && (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy))) {
                ggml_backend_synchronize(input_backend);
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    if (sched->defer_alloc_sync_active) {
                        sched_defer_sync_copy_slots(sched, split_backend_id);
                    } else {
                        ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                    }
                } else {
                    ggml_backend_synchronize(split_backend);
                }
                ggml_backend_tensor_copy(input, input_cpy);
            }
            }
        }
    }
    return false;
}

// GGML_SCHED_PREFETCH_AFTER=0 restores the pre-r458 prefetch, which declined every next-split input the current
// split produces and left it to copy_input's synchronous fallback.  The switch exists for a bisect/A-B arm (the
// change is an ordering change in the scheduler's hottest path), not as a supported configuration.
static bool sched_prefetch_after(void) {
    static const bool enabled = [] {
        const char * e = GGML_ENV_STR("GGML_SCHED_PREFETCH_AFTER");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// the inputs of the next split that are computed on the backend of this split before it, and copied to host memory,
// are copied before this split computes, so that the next split waits for these copies instead of this split
// e.g. a CPU split runs while a GPU split computes, if it reads only the results of the earlier splits
//
// Two passes since r458 (issue #434), because a copy must be ordered after the work that fills the tensor:
//   after_compute == false : the inputs this split does NOT write -- queued BEFORE its compute, so the copies
//                            overlap with it (this is the pass the block shipped, unchanged);
//   after_compute == true  : the inputs this split DOES write, i.e. its own output feeding the next split --
//                            queued AFTER its compute is enqueued (same stream, so stream-ordered) and then
//                            covered by the one prefetch event the next split waits on.
// The second pass is the fix: a CPU split's input is produced by the GPU split before it on every hosted MoE
// layer, so the old single pass declined exactly the case the prefetch exists for, and `copy_input` fell back to
// `ggml_backend_synchronize(source)` plus a blocking copy PER INPUT -- 16 full device drains per decoded token on
// an 8-layer `-ncmoe` shape.  One event and no host involvement replaces them (+11.2 % tg2000 at `-ncmoe 8` on
// Qwen3.6-35B-A3B Q4_K_M, gfx1201; `GGML_SCHED_PREFETCH_AFTER=0` reproduces the old arm).  A Meta (tensor-split)
// backend is covered too (+2.0 % tg2000 at `-ncmoe 8`, r459): its planner serves the window of a VIEW whose split
// state was never established, which is what a CPU split's input is when the graph has just computed it.
static void ggml_backend_sched_prefetch_inputs(ggml_backend_sched_t sched, int split_id, bool after_compute) {
    const bool deferred = sched_prefetch_after();
    int n_after = 0;   // inputs this pass queued after the split's compute (GGML_SCHED_PREFETCH_LOG's read)
    if (after_compute && !deferred) {
        return;
    }
    if (!after_compute) {
        sched->n_prefetched = 0;
    }
    if (split_id + 1 >= sched->n_splits) {
        return;
    }
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    struct ggml_backend_sched_split * next  = &sched->splits[split_id + 1];
    const int backend_id = split->backend_id;
    ggml_backend_t backend = sched->backends[backend_id];
    if (backend->iface.get_tensor_async == NULL) {
        return;
    }
    for (int i = 0; i < next->n_inputs && sched->n_prefetched < GGML_SCHED_MAX_SPLIT_INPUTS; i++) {
        struct ggml_tensor * input = next->inputs[i].tensor;
        // the same rules as the input loop this prefetch stands in for: an input that is kept in the split for the
        // ALLOCATION's stability (the unselected branch of a `ggml_build_forward_select`) is not read, so it is not
        // copied, and neither is a ZERO-BYTE one (a zero-row ubatch still carries the graph's shape, and a Meta
        // backend refuses to plan a 0-byte window whose split state was never established)
        if (!ggml_backend_sched_split_input_requires_copy(sched, &next->inputs[i]) || ggml_nbytes(input) == 0) {
            continue;
        }
        if ((input->flags & GGML_TENSOR_FLAG_INPUT) || tensor_backend_id(input) != backend_id) {
            continue;
        }
        struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, next, i);
        if (input_cpy->buffer == NULL || !ggml_backend_buffer_is_host(input_cpy->buffer)) {
            continue;
        }

        // only results of earlier splits, the copy callback of this split runs later and can write other tensors (e.g. the MoE cache)
        const struct ggml_tensor * base = input->view_src ? input->view_src : input;
        if (base->buffer == NULL || ggml_backend_buffer_get_usage(base->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            continue;
        }
        // a host-resident result (an APU's zero-copy split chain can run a GPU op in place on the CPU
        // compute buffer) is already CPU-readable: the backend's async device read does not apply to a
        // host buffer and the regular split-input copy below handles it (synchronize + host copy)
        if (ggml_backend_buffer_is_host(base->buffer)) {
            continue;
        }

        // which pass owns this input: the pre-compute pass copies what this split does not write (the copy then
        // overlaps its compute), the post-compute pass copies what it DOES write (the copy must follow it).  With
        // the switch off, everything is decided by the pre-compute pass as before, so a written input is declined.
        bool written = false;
        for (int j = 0; j < split->graph.n_nodes && !written; j++) {
            const struct ggml_tensor * node = split->graph.nodes[j];
            written = !ggml_is_view_op(node->op) && (node == base || node->view_src == base);
        }
        if (deferred ? (written != after_compute) : (written || after_compute)) {
            continue;
        }

        if (!sched->prefetch_tried[backend_id]) {
            sched->prefetch_tried[backend_id]  = true;
            sched->prefetch_events[backend_id] = ggml_backend_event_new(backend->device);
        }
        if (sched->prefetch_events[backend_id] == NULL) {
            return;
        }

        ggml_backend_tensor_get_async(backend, input, input_cpy->data, 0, ggml_nbytes(input));
        sched->prefetched[sched->n_prefetched++] = input;
        if (after_compute) {
            n_after++;
        }
    }

    // the event covers both passes, so it is recorded by the last one that runs
    if ((after_compute || !deferred) && sched->n_prefetched > 0) {
        sched->prefetch_split      = split_id + 1;
        sched->prefetch_backend_id = backend_id;
        ggml_backend_event_record(sched->prefetch_events[backend_id], backend);
        static const bool prefetch_log = [] {
            const char * e = GGML_ENV_STR("GGML_SCHED_PREFETCH_LOG");
            return e != nullptr && atoi(e) != 0;
        }();
        if (prefetch_log) {
            GGML_LOG_INFO("%s: split %d -> %d: prefetched %d input(s), %d of them after the split's compute\n",
                          __func__, split_id, split_id + 1, sched->n_prefetched, n_after);
        }
    }
}

// MoE expert cache: give the cache its routed host-expert table set BEFORE the first split of this graph
// computes.  Registration is geometry-only (no routing readback, no sync) and idempotent, so this is a
// pointer lookup per host table while the cache is still unarmed and a no-op after.
//
// Why it has to happen here and not in the per-op hook: the deferred arena sizing waits for the expected
// table set to be complete, and the per-op hooks only see a table when that table's op RUNS -- one split at a
// time, and under `-sm tensor` not at all above the decode band (the Meta update hook declines every prefill
// width).  The consequence was measured: a prefill-only workload never armed the arena (`tables=0`,
// `arena 0.0 MiB`) and streamed the whole host expert set over the link on every ubatch -- 438 t/s on
// 35B-A3B Q8_0 `-ncmoe 48` against 1194 with the arena armed, and 790 against 2493 on a 2-device
// `-sm tensor` arm.  With the pre-pass the arena arms before the first ubatch, so the very first pass already
// stages `1 - residency` of the bytes.
static void sched_moe_register_tables(ggml_backend_sched_t sched, struct ggml_backend_sched_split * splits) {
    bool pending = false;
    for (int b = 0; b < sched->n_backends && !pending; b++) {
        ggml_backend_t backend = sched->backends[b];
        pending = backend->iface.moe_cache_pending != NULL && backend->iface.moe_cache_pending(backend);
    }
    if (!pending) {
        return;
    }
    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        ggml_backend_t backend = sched->backends[split->backend_id];
        if (backend->iface.moe_cache_register == NULL) {
            continue;
        }
        for (int i = 0; i < split->n_inputs; i++) {
            struct ggml_tensor * in = split->inputs[i].tensor;
            if (in == NULL || in->ne[2] < 2 || !sched_stage_is_host_weight(in)) {
                continue;   // only a routed host-resident expert table is cacheable
            }
            struct ggml_tensor * in_cpy = ggml_backend_sched_split_input_copy(sched, split, i);
            if (in_cpy == NULL) {
                continue;
            }
            // The per-device slice geometry is the backend's business: a simple backend gets the unsplit
            // form (it owns the whole table), the Meta backend derives each device's slice from `in_cpy`.
            backend->iface.moe_cache_register(backend, in, in_cpy, 0, -1, NULL, 0);
        }
    }
    // Collapsed (identity no-split) routed tables have no split input; register them directly from the host
    // master so the arena can size/arm before the first ubatch of a collapsed graph too.
    for (int k = 0; k < sched->moe_ns_n; k++) {
        const struct ggml_backend_sched_moe_ns & e = sched->moe_ns[k];
        if (e.bid < 0 || e.bid >= sched->n_backends || e.master == NULL || e.master->ne[2] < 2) {
            continue;
        }
        ggml_backend_t backend = sched->backends[e.bid];
        if (backend->iface.moe_cache_register == NULL) {
            continue;
        }
        backend->iface.moe_cache_register(backend, e.master, NULL, 0, -1, NULL, 0);
    }
}

// input events are set by the eager copies at their producer and consumed (reset) by the consumer split; an
// aborted compute can leave some set, and a reused graph would then wait on a stale event and skip its copy
// - clear them at every compute entry
static void ggml_backend_sched_clear_input_events(ggml_backend_sched_t sched) {
    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split & sp = sched->splits[i];
        if (sp.input_events) {
            memset(sp.input_events, 0, sp.inputs_capacity * sizeof(ggml_backend_event_t));
        }
    }
}

// wip/flash-next-prefill: the staging PIPELINE's per-graph PROLOGUE and EPILOGUE, split out of the split loop so the
// two-lane pair path (`ggml_backend_sched_graph_compute_async_pair`, block 0019) drives a lane's splits one at
// a time through `compute_split` and still gets a filled pipeline: the prologue collects the lane's stageable splits,
// sizes the buffers once, releases the carve at a decode width and pre-fills the first buffers; the epilogue marks the
// graph executed so the NEXT wide graph may stage.  The pipeline state itself lives in the scheduler
// (`sched->pipe_host`/`pipe_n_host`), because a pair has one scheduler per lane.
static void ggml_backend_sched_pipe_begin(ggml_backend_sched_t sched) {
    // no prefetch state may survive into another graph: a pass that queues copies without recording its event
    // (an aborted split) would otherwise leave a stale match for copy_input's wait below
    sched->n_prefetched = 0;
    sched->prefetch_split = -1;
    sched->pipe_wide_cur = false;
    sched->tr_gathered_cur = false;
    // issue #368: sample the PREVIOUS graph's gather here, at the start of the next graph.  The gather-read
    // counter is mirrored asynchronously behind an event, so reading it at the END of the graph that issued the
    // gather normally sees the old value (the event has not fired yet) and records a zero delta; one graph later
    // it is complete.  Sampling the previous graph at this graph's start is the one point where the delta is
    // both complete and still attributable to one graph.  The per-token normalisation is the previous graph's own
    // widest hosted-set token count.
    const int64_t tr_read_now = sched_gather_read(sched);
    if (sched->tr_gathered_prev && sched->tr_read_prev >= 0 && sched->tr_tok_prev > 0 &&
        tr_read_now > sched->tr_read_prev) {
        const int64_t bpt = (tr_read_now - sched->tr_read_prev) / sched->tr_tok_prev;
        if (sched->tr_tok_prev > sched->tr_gather_tok) {
            sched->tr_gather_bpt = bpt;
            sched->tr_gather_tok = sched->tr_tok_prev;
        } else if (sched->tr_tok_prev == sched->tr_gather_tok && bpt < sched->tr_gather_bpt) {
            sched->tr_gather_bpt = bpt;
        }
    }
    sched->tr_read_prev    = tr_read_now;
    sched->tr_read0        = tr_read_now;
    sched->tr_gathered_prev = false;
    sched->tr_tok_prev     = 0;

    int64_t tr_tok = 0;   // the widest hosted set's token count, for the per-token normalisation
    for (int i = 0; i < sched->n_splits; i++) {
        const int64_t t = sched_stage_batch_tokens(&sched->splits[i]);
        if (t > tr_tok) {
            tr_tok = t;
        }
    }
    sched->tr_tok_prev = tr_tok;

    // ---- the staging PIPELINE, per graph execution ----
    // Collect the splits that carry a stageable host-weight set, size the buffers ONCE from the largest set,
    // fill buffer 0 with the first split and buffer 1 with the second BEFORE the first split computes, then per
    // host split k: consume buf[k % n] IN PLACE, and after its compute is enqueued record buf[k % n] free and fill
    // split k+n into it.  One to three buffers, one fill in flight per buffer, always n host sets ahead -- the
    // split's input is an offset inside its buffer, so nothing is drained.
    //
    // The list holds one entry per split that carries a stageable host-weight set, and a split is one layer's
    // routed tables, so its ceiling is ~(host-expert MoE layers x roles that do not fuse): the deepest shape
    // measured is Flash-Next at 144 (48 layers x 3) and 122B-A10B at 120.  A shape past the cap loses the pipeline
    // for its TAIL -- those splits take the serial upload, the unstaged path this transport exists to replace --
    // which is why filling it warns once instead of being silent.  The array is 2 KiB of stack in a function that
    // already had 1 KiB.
    if (getenv("GGML_SCHED_STAGE_SELECT_DEBUG") != nullptr) {
        static int64_t n = 0;
        if (n++ < 12) {
            GGML_LOG_WARN("%s: pipe_on=%d pipe_n_buf=%d n_splits=%d min_tokens=%lld\n", __func__,
                          (int) sched->pipe_on, sched->pipe_n_buf, sched->n_splits,
                          (long long) sched_stage_min_tokens(sched));
        }
    }
    if (sched->pipe_on) {
        // Size the buffers from the LARGEST set in this graph, not from the first one filled: a graph's sets are
        // not all the same size (gate/up and down of a layer land in different splits -- 231 MiB against 450 MiB on
        // the field shape), so filling from the first one would reallocate the buffer mid-graph.  One pass, one
        // size.
        // The split list is per-graph state, so rebuild it from scratch.  The narrow release below is the only
        // other reset and it runs only while `pipe_held`; a refused `stage_buffer` leaves `pipe_held` false, and
        // the previous graph's split ids would then survive for a split of THIS graph to match.
        sched->pipe_n_host = 0;
        size_t graph_max = 0;
        for (int i = 0; i < sched->n_splits && sched->pipe_n_host < (int) (GGML_SCHED_PIPE_SPLITS); i++) {
            size_t need = 0;
            if (sched_pipe_split_set(sched, &sched->splits[i], &need) > 0) {
                sched->pipe_host[sched->pipe_n_host++] = i;
                if (need > graph_max) {
                    graph_max = need;
                }
            }
        }
        if (ggml_backend_sched_step3_census() && sched->pipe_n_host > 0) {
            int n_tables = 0;
            size_t host_bytes = 0;
            int64_t n_tok = 0, n_used = 0, n_expert = 0;
            for (int h = 0; h < sched->pipe_n_host; h++) {
                const struct ggml_backend_sched_split * sp = &sched->splits[sched->pipe_host[h]];
                const int64_t tok = sched_stage_batch_tokens(sp);
                if (tok > n_tok) { n_tok = tok; }
                for (int i = 0; i < sp->n_inputs; i++) {
                    const struct ggml_tensor * input = sp->inputs[i].tensor;
                    if (!sched_stage_is_host_weight(input)) {
                        continue;
                    }
                    n_tables++;
                    host_bytes += ggml_nbytes(input);
                    if (n_used == 0) {
                        for (int ni = 0; ni < sp->graph.n_nodes; ni++) {
                            const struct ggml_tensor * nd = sp->graph.nodes[ni];
                            if (nd != NULL && nd->op == GGML_OP_MUL_MAT_ID && nd->src[2] != NULL &&
                                nd->src[0] != NULL && nd->src[2]->ne[0] > 0 && nd->src[0]->ne[2] > 0) {
                                n_used = nd->src[2]->ne[0];
                                n_expert = nd->src[0]->ne[2];
                                break;
                            }
                        }
                    }
                }
            }
            GGML_LOG_INFO("%s: STEP3 pass census: n_tok=%lld staged_tables=%d host_bytes=%.1f MiB "
                          "n_used=%lld n_expert=%lld rows_per_expert=%.2f\n",
                          __func__, (long long) n_tok, n_tables, (double) host_bytes / (1024.0*1024.0),
                          (long long) n_used, (long long) n_expert,
                          (n_used > 0 && n_expert > 0) ? (double) (n_tok * n_used) / (double) n_expert : 0.0);
        }
        const bool pipe_size_grew = graph_max > sched->pipe_size;
        if (pipe_size_grew) {
            sched->pipe_size = graph_max;
        }
        if (sched->pipe_n_host == (int) (GGML_SCHED_PIPE_SPLITS) && sched->n_splits > sched->pipe_n_host) {
            // Never silent: the splits past the cap are NOT staged, and that is a different (slower) transport for
            // those layers -- the one state in which this array's size is a behaviour, not a bookkeeping detail.
            static bool warned = false;
            if (!warned) {
                warned = true;
                GGML_LOG_WARN("%s: %d stageable splits fill the pipeline's split list (of %d in this graph); the "
                              "rest take the serial upload.  Raise the list's cap in ggml-backend.cpp if this "
                              "shape is meant to be staged\n",
                              __func__, sched->pipe_n_host, sched->n_splits);
            }
        }
        sched->pipe_cur = 0;
        // THE PREFILL -> DECODE TRANSITION, keyed on WIDTH (not on the presence of host weights: every graph,
        // decode steps included, still carries the routed expert table as a host-weight input).  The staging width
        // gate is the same predicate that decides whether a split is staged at all, so "no split in this graph is
        // wide enough to stage" IS the decode-only case.  Give the buffers back to the slab there, so the arena can
        // take their VRAM; the next prefill graph re-creates them from `pipe_size`, which is remembered.
        if (sched->pipe_held) {
            int64_t widest = 0;
            for (int i = 0; i < sched->n_splits; i++) {
                const int64_t t = sched_stage_batch_tokens(&sched->splits[i]);
                if (t > widest) { widest = t; }
            }
            const bool narrow = widest > 0 && widest <= sched_stage_min_tokens(sched);
            if (narrow) {
                // Each backend keeps its own stage slots, and on a layer split the split that consumes a buffer need
                // not be the split that fills it, so EVERY backend that implements the hook gives slots 0..n-1 back
                // (a backend whose slot is empty returns at once).  One synchronize per backend first: nothing may
                // be in flight when the VRAM is handed back.
                bool all = true;
                for (int bi = 0; bi < sched->n_backends; bi++) {
                    ggml_backend_t be_rel = sched->backends[bi];
                    if (be_rel == NULL || be_rel->iface.stage_release == NULL) {
                        continue;
                    }
                    ggml_backend_synchronize(be_rel);
                    for (int b = 0; b < sched->pipe_n_buf; b++) {
                        be_rel->iface.stage_release(be_rel, b);
                    }
                }
                for (int b = 0; b < sched->pipe_n_buf; b++) {
                    ggml_backend_t owner = sched->backends[sched->pipe_backend[b]];
                    if (owner == NULL || owner->iface.stage_release == NULL) {
                        all = false;   // this owner cannot give its slot back: keep `pipe_held`
                    }
                    sched->pipe_base[b]  = NULL;
                    sched->pipe_n_ent[b] = 0;
                }
                sched->pipe_held = !all;   // a backend without the hook keeps its slots: do not re-grow them
                if (all) {
                    static bool rel_logged = false;
                    if (!rel_logged) {
                        rel_logged = true;
                        GGML_LOG_INFO("%s: pipeline staging: %d buffer(s) released at the prefill -> decode "
                                      "transition (%lld tokens <= the %lld-token staging gate); the slab gets the "
                                      "VRAM back for the arena\n", __func__, sched->pipe_n_buf,
                                      (long long) widest, (long long) sched_stage_min_tokens(sched));
                    }
                }
                sched->pipe_n_host = 0;   // nothing to stage at this width
            }
        }
        // No fill survives a graph: drop every entry first, so a graph that stages NOTHING cannot leave a stale
        // entry that the input loop would match against this graph's copy tensors (they are allocated from one
        // reused context buffer, so an address repeats) and point at a buffer the fill never filled.
        for (int b = 0; b < GGML_SCHED_PIPE_MAX_BUFS; b++) {
            sched->pipe_n_ent[b] = 0;
        }
        // fill every buffer with its first set: with N buffers that is the first N host splits, so split 0 can
        // compute while the other N-1 sets stream in (N = 2 is the pipeline, N = 3 adds the extra stage you
        // asked for: the fill for k+2 is still running while k+1 computes).
        //
        // wip/flash-next-prefill: the depth is RE-DERIVED here, because the number it depends on arrives after
        // this scheduler was built -- the residency rule reads the expert cache's arena, which is sized at first
        // use.  Only while no buffer is held, so a shrink can never strand one.
        const char * pipe_source = NULL;
        // The growth-while-held re-cap is part of the slab-inactive headroom cap (GGML_SCHED_PIPE_WDDM_CAP=0
        // restores the exact pre-patch behaviour: the depth was only re-derived while no buffer was held).
        if (sched->pipe_n_host > 0 && (!sched->pipe_held || (pipe_size_grew && sched_pipe_wddm_cap_enabled()))) {
            const int nb = sched_pipe_choose_bufs(sched, &pipe_source);
            if (!sched->pipe_held) {
                if (nb <= 0) {
                    sched->pipe_n_buf  = 0;
                    sched->pipe_n_host = 0;   // degrade cleanly to serial/gather path (no staging ring)
                } else if (nb != sched->pipe_n_buf) {
                    sched->pipe_n_buf = nb;
                }
            } else if (nb < sched->pipe_n_buf) {
                // pipe_size grew while buffers were held: shrink/degrade to the new cap and release dropped slots
                // so narrow release cannot strand them.
                const int new_n_buf = nb > 0 ? nb : 0;
                bool all_released = true;
                for (int bi = 0; bi < sched->n_backends; bi++) {
                    ggml_backend_t be_rel = sched->backends[bi];
                    if (be_rel == NULL || be_rel->iface.stage_release == NULL) {
                        continue;
                    }
                    ggml_backend_synchronize(be_rel);
                    for (int b = new_n_buf; b < sched->pipe_n_buf; b++) {
                        be_rel->iface.stage_release(be_rel, b);
                    }
                }
                for (int b = new_n_buf; b < sched->pipe_n_buf; b++) {
                    ggml_backend_t owner = sched->backends[sched->pipe_backend[b]];
                    if (owner == NULL || owner->iface.stage_release == NULL) {
                        all_released = false;
                    }
                    sched->pipe_base[b]  = NULL;
                    sched->pipe_n_ent[b] = 0;
                }
                sched->pipe_n_buf = new_n_buf;
                if (new_n_buf == 0) {
                    if (all_released) {
                        sched->pipe_held = false;
                    }
                    sched->pipe_n_host = 0;   // degrade cleanly to serial/gather path (no staging ring)
                }
            }
        }
        for (int b = 0; b < sched->pipe_n_buf && b < sched->pipe_n_host; b++) {
            sched_pipe_issue(sched, &sched->splits[sched->pipe_host[b]], b);
        }
        if (sched->pipe_n_host > 0) {
            // Log on CHANGE, not once: the depth is re-derived per graph execution (the first graph runs while
            // the slab has VRAM at its tightest, and the residency decision that settles the arena lands after
            // the scheduler exists), and a one-shot line would print only the first choice.  A depth the user
            // forced never changes.
            static int logged_n = -1;
            if (sched->pipe_n_buf != logged_n) {
                logged_n = sched->pipe_n_buf;
                GGML_LOG_INFO("%s: pipeline staging: %d host-weight split(s), %d buffer(s) of %.1f MiB "
                              "(the largest set, sized once; %s)\n",
                              __func__, sched->pipe_n_host, sched->pipe_n_buf,
                              (double) sched->pipe_size / (1024.0 * 1024.0),
                              pipe_source != NULL ? pipe_source : "kept from the previous graph");
            }
        }
    }
}

static void ggml_backend_sched_pipe_end(ggml_backend_sched_t sched) {
    // issue #368: the gather sample is taken at the NEXT graph's start (see `ggml_backend_sched_pipe_begin`),
    // because the async mirror event behind the read counter has not fired yet when this graph returns.  Here we
    // only hand the flag over so the next prologue can sample this graph.
    sched->tr_gathered_prev = sched->tr_gathered_cur;

    // After the whole graph: a wide graph has now been executed, so the NEXT one may stage (the selector keeps
    // the gather for the first, which has nothing to overlap its fill with).
    sched->pipe_wide_prev = sched->pipe_wide_prev || sched->pipe_wide_cur;
}

static enum ggml_status ggml_backend_sched_compute_split(ggml_backend_sched_t sched, int split_id, ggml_backend_sched_compute_state & st) {
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];

    int pipe_k = -1;   // this split's index in sched->pipe_host, or -1
    split->stage_ok = false;
        if (sched->pipe_on) {
            // which pipeline buffer this split consumes (the input loop below reads `pipe_cur`; -1 = this split
            // is not staged, so it must not read or repoint a buffer that another split's set fills)
            pipe_k = -1;
            for (int h = 0; h < sched->pipe_n_host; h++) {
                if (sched->pipe_host[h] == split_id) { pipe_k = h; break; }
            }
            if (pipe_k >= 0 && sched->pipe_n_buf > 0) {
                sched->pipe_cur = pipe_k % sched->pipe_n_buf;
            } else {
                sched->pipe_cur = -1;
            }
        } else if (sched->stage_enabled && split_backend->iface.stage_input != NULL) {
            // A backend-owned staged transport (the Meta backend under `-sm tensor`): it has no pipeline and no
            // backend slots, so "is this split stageable" is asked here, through the same gates the pipeline
            // uses -- the gather (`GGML_SCHED_DEVGATHER` mode 1) and the staging width gate decide, and the
            // selector's answer for a backend that cannot run the pipeline is "gather".
            size_t need = 0;
            split->stage_ok = sched_pipe_split_set(sched, split, &need) > 0;
        }

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits
        if (split->n_inputs == 0 && st.prev_backend_id >= 0 && st.prev_backend_id != split_backend_id) {
            if (sched->events[st.prev_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_synchronize(sched->events[st.prev_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_synchronize(sched->backends[st.prev_backend_id]);
            }
        }

        // copy the input tensors to the split backend
        // the weights in host memory are copied last, so that the copy callback can read the other inputs of the split
        bool host_read_pending = false;
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id].tensor;
            if (!ggml_backend_sched_is_host_weight(input) && ggml_backend_sched_split_input_requires_copy(sched, &split->inputs[input_id])) {
                host_read_pending |= ggml_backend_sched_copy_input(sched, split, input_id, st);
            }
        }
        // the host data of async copies can be overwritten by later splits or by the user after this function returns
        if (host_read_pending) {
            ggml_backend_synchronize(split_backend);
        }
        // after the copies above, which may read host memory reused by the copies of the next split
        // before the weights, whose copy callback may queue large uploads
        ggml_backend_sched_prefetch_inputs(sched, split_id, false);
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id].tensor;
            // D10: upstream's "do not upload an input that is not read" now gates the host-weight pass too,
            // so the host-expert staging runs only for a weight the graph actually reads.
            if (ggml_backend_sched_is_host_weight(input) && ggml_backend_sched_split_input_requires_copy(sched, &split->inputs[input_id])) {
                ggml_backend_sched_copy_input(sched, split, input_id, st);
            }
        }

        // The pipeline's repointed inputs keep the ring address only until this split's compute is enqueued
        // (`sched_pipe_unrepoint` documents why that is enough); `pipe_cur` is the buffer this split consumes.
        if (!sched->callback_eval) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (sched->pipe_on) {
                sched_pipe_unrepoint(sched, sched->pipe_cur);
            }
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    if (sched->pipe_on) {
                        sched_pipe_unrepoint(sched, sched->pipe_cur);
                    }
                    return ec;
                }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                ggml_backend_synchronize(split_backend);

                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
            if (sched->pipe_on) {
                sched_pipe_unrepoint(sched, sched->pipe_cur);
            }
        }
#ifdef _WIN32
        // Windows / hybrid-CPU: pause CPU workers immediately on a CPU -> non-CPU (GPU) split
        // handoff (covering both the direct and callback_eval branches above) so spinning CPU
        // worker threads do not contend with the GPU split's synchronous input copy, kernel
        // submission, or host-staged multi-GPU AllReduce.
        {
            static const bool pause_cpu_handoff = []() {
                const char * e = GGML_ENV_STR("GGML_SCHED_PAUSE_CPU_SPLIT");
                return e == nullptr || atoi(e) != 0;
            }();
            if (pause_cpu_handoff && split_id + 1 < sched->n_splits &&
                    ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
                    ggml_backend_dev_type(ggml_backend_get_device(sched->backends[sched->splits[split_id + 1].backend_id])) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(split_backend));
                using pause_cpu_fn_t = void (*)(ggml_backend_t);
                auto * pause_cpu_fn = (pause_cpu_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_pause_threadpool");
                if (pause_cpu_fn != nullptr) {
                    pause_cpu_fn(split_backend);
                }
            }
        }
#endif

        // eager copies: push this split's outputs that later splits on other backends consume, now, on this
        // backend's queue (right behind their producer), and leave the consumer an event to wait on.
        // Without this a copy is enqueued on the producer's queue only when the consumer is submitted - in
        // ggml_backend_sched_graph_compute_async_pair, behind the other lane's split queued meanwhile -
        // which serializes the devices
        if (sched->eager_copies && split_backend->iface.cpy_tensor_async != NULL &&
                split_backend->iface.event_record != NULL) {
            for (int c = split_id + 1; c < sched->n_splits; c++) {
                struct ggml_backend_sched_split * cs = &sched->splits[c];
                if (cs->backend_id == split_backend_id) {
                    continue;
                }
                ggml_backend_t dst_backend = sched->backends[cs->backend_id];
                if (dst_backend->iface.event_wait == NULL) {
                    continue;
                }
                for (int k = 0; k < cs->n_inputs; k++) {
                    struct ggml_tensor * x = cs->inputs[k].tensor;
                    if (ggml_nbytes(x) == 0 || cs->input_events[k] != NULL) {
                        continue;
                    }
                    // a graph input (or a view of one) is copied by the host-input path, not cross-backend
                    if (ggml_backend_sched_graph_input(x) != NULL) {
                        continue;
                    }
                    if (x->buffer != NULL && ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        continue;
                    }
                    // the producer of a view is the viewed tensor's producer
                    struct ggml_tensor * root = x;
                    while (root->view_src) {
                        root = root->view_src;
                    }
                    if (sched->hv_tensor_split_ids[hash_id(root)] != split_id) {
                        continue;
                    }
                    ggml_backend_event_t ev = ggml_backend_sched_next_copy_event(sched, split_backend_id);
                    if (ev == NULL) {
                        continue;
                    }
                    struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, cs, k);
                    // nowait: the copy is issued on the source stream and `ev` is recorded there right behind it;
                    // the consumer split waits on `ev`.  The plain cpy_tensor_async instead re-records the shared
                    // per-device copy event and waits on it on the dst stream: on HIP a queued wait binds to the
                    // LATEST record at execution, so the other lane's later copies would rebind this wait to a much
                    // later record and serialize the pair (block 16, measured: 0% overlap in every layout).
                    if (split_backend->iface.cpy_tensor_async_nowait != NULL) {
                        if (!split_backend->iface.cpy_tensor_async_nowait(split_backend, dst_backend, x, input_cpy, ev)) {
                            continue;
                        }
                    } else {
                        if (!split_backend->iface.cpy_tensor_async(split_backend, dst_backend, x, input_cpy)) {
                            continue;
                        }
                        ggml_backend_event_record(ev, split_backend);
                    }
                    cs->input_events[k] = ev;
                }
            }
        }

        // the deferred half of the prefetch: the next split's host-destined inputs that THIS split produces,
        // queued stream-ordered after its compute, then the one event the next split waits on
        ggml_backend_sched_prefetch_inputs(sched, split_id, true);

        // PIPELINE: this split's buffer is released once its compute is ENQUEUED (the event fires when the
        // kernels have actually read it), and the fill for split k+2 goes into that same buffer straight away --
        // it waits on the event on the copy stream, so it cannot overtake the consumer.
        if (sched->pipe_on && pipe_k >= 0 && sched->pipe_n_buf > 0) {
            const int b = pipe_k % sched->pipe_n_buf;
            // the event must belong to the recording stream's device: the consumer's backend, not the buffer's
            // last filler (a refused fill on a layer split leaves that naming the other device -> hipEventRecord
            // "invalid resource handle")
            ggml_backend_event_record(sched_stage_ev(sched, split_backend_id, b, false), split_backend);
            if (pipe_k + sched->pipe_n_buf < sched->pipe_n_host) {
                sched_pipe_issue(sched, &sched->splits[sched->pipe_host[pipe_k + sched->pipe_n_buf]], b);
            }
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        st.prev_backend_id = split_backend_id;

        return GGML_STATUS_SUCCESS;
}

// Before EVERY compute of a graph with uncopied routed weights, re-ask the backend whether it still serves each
// one from its identity arena.  The answer can change between computes (OOM stand-down, arena release, failed fill,
// re-arm) while a reused graph keeps the collapsed shape.  Nothing is allocated or swapped: node->src[0] IS the host
// master and stays it, so there is no staged copy to free and no dangling pointer across a reset + re-alloc.  On a
// changed answer the split graph uids are renewed -- a backend caching captured graphs per uid (CUDA/HIP) then
// re-checks compatibility instead of replaying a capture that baked the arena's address, and every arena free bumps
// the graph memory generation as well.  A false answer leaves the op on its per-op staging path; a later true answer
// resumes the arena redirect.  There is no sticky disable: the next split pass re-asks the hook from scratch.
static void sched_moe_nosplit_prepare(ggml_backend_sched_t sched) {
    if (sched->moe_ns_n == 0) {
        return;
    }
    const bool force_fb = sched_moe_nosplit_force_fallback();
    bool changed = false;
    int  n_lost  = 0;
    for (int k = 0; k < sched->moe_ns_n; k++) {
        struct ggml_backend_sched_moe_ns & e = sched->moe_ns[k];
        ggml_backend_t be = sched->backends[e.bid];
        const bool ok = !force_fb && be->iface.moe_cache_identity_nosplit != NULL &&
                        be->iface.moe_cache_identity_nosplit(be, e.master, e.node->ne[2], 0, 0, -1, 0, NULL, 0);
        if (ok != e.served) {
            e.served = ok;
            changed  = true;
            n_lost  += ok ? 0 : 1;
        }
        if (e.node->src[0] != e.master) {
            e.node->src[0] = e.master;   // defensive: the split pass never replaces a collapsed src0
            changed = true;
        }
    }
    if (n_lost > 0) {
        if (force_fb) {
            GGML_LOG_INFO("%s: simulated fallback (scheduler-side only): %d collapsed weight(s) marked unserved and "
                          "the split graph uids renewed; CUDA table_serves / mm.cu staging are not exercised\n",
                          __func__, n_lost);
        } else {
            GGML_LOG_WARN("%s: %d uncopied routed weight(s) are no longer served from their identity arena; the "
                          "backend's per-op staging takes over until the next split\n", __func__, n_lost);
        }
    }
    if (changed) {
        // A reused graph keeps its split uids, and a cached CUDA/HIP graph keyed by uid would replay the old capture
        // (with the arena address baked in) without re-checking.  Fresh uids force that check.
        for (int s = 0; s < sched->n_splits; s++) {
            sched->splits[s].graph.uid = ggml_graph_next_uid();
        }
    }
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);

    sched_moe_nosplit_prepare(sched);
    sched_moe_register_tables(sched, sched->splits);
    ggml_backend_sched_clear_input_events(sched);
    ggml_backend_sched_pipe_begin(sched);
    ggml_backend_sched_compute_state st;
    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        enum ggml_status ec = ggml_backend_sched_compute_split(sched, split_id, st);
        if (ec != GGML_STATUS_SUCCESS) {
            return ec;
        }
    }
    ggml_backend_sched_pipe_end(sched);
    return GGML_STATUS_SUCCESS;
}

// the tensors already in the hash table keep their backend assignment (e.g. ggml_backend_sched_set_tensor_backend) and the backend ids of the previous graph are kept
// the tensor copies are not kept, the ones created by the split live in the context buffer freed below
static void ggml_backend_sched_set_graph_size(ggml_backend_sched_t sched, size_t graph_size) {
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph_size);

    const size_t n_copies = sched->n_backends * sched->n_copies;

    int                 * backend_ids   = (int *) malloc(hash_set.size * sizeof(int));
    struct ggml_tensor ** copies        = (ggml_tensor **) malloc(hash_set.size * n_copies * sizeof(struct ggml_tensor *));
    bool                * requires_copy = (bool *) malloc(hash_set.size * sizeof(bool));
    int                 * split_ids     = (int *) malloc(hash_set.size * sizeof(int));
    GGML_ASSERT(backend_ids != NULL && copies != NULL && requires_copy != NULL && split_ids != NULL);

    memset(backend_ids,   -1, hash_set.size * sizeof(int));
    memset(copies,         0, hash_set.size * n_copies * sizeof(struct ggml_tensor *));
    memset(requires_copy,  0, hash_set.size * sizeof(bool));
    memset(split_ids,     -1, hash_set.size * sizeof(int));

    for (size_t i = 0; i < sched->hash_set.size; i++) {
        if (!ggml_bitset_get(sched->hash_set.used, i)) {
            continue;
        }
        const size_t j = ggml_hash_insert(&hash_set, sched->hash_set.keys[i]);
        backend_ids[j]   = sched->hv_tensor_backend_ids[i];
        requires_copy[j] = sched->hv_tensor_requires_copy[i];
    }

    ggml_hash_set_free(&sched->hash_set);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_split_ids);
    free(sched->hv_tensor_copies);
    free(sched->hv_tensor_requires_copy);

    sched->hash_set                = hash_set;
    sched->hv_tensor_backend_ids   = backend_ids;
    sched->hv_tensor_split_ids     = split_ids;
    sched->hv_tensor_copies        = copies;
    sched->hv_tensor_requires_copy = requires_copy;

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    int ** ids[] = { &sched->node_backend_ids, &sched->leaf_backend_ids, &sched->prev_node_backend_ids, &sched->prev_leaf_backend_ids };
    for (int ** p : ids) {
        *p = (int *) realloc(*p, nodes_size * sizeof(int));
        GGML_ASSERT(*p != NULL);
        memset(*p + sched->nodes_capacity, 0, (nodes_size - sched->nodes_capacity) * sizeof(int));
    }
    sched->nodes_capacity = nodes_size;

    free(sched->context_buffer);
    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);
    GGML_ASSERT(sched->context_buffer != NULL);
}

static void ggml_backend_sched_fit_graph(ggml_backend_sched_t sched, const struct ggml_cgraph * graph) {
    const size_t n = graph->n_nodes + graph->n_leafs;
    if (sched->hash_set.size >= n) {
        return;
    }
    // the previous graph may still use the split inputs in the context buffer
    // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    // twice the size keeps the hash table at most half full, as the hash table of a graph
    ggml_backend_sched_set_graph_size(sched, 2*n);
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = GGML_ENV_STR("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = GGML_ENV_STR("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;

    ggml_backend_sched_set_graph_size(sched, graph_size);
    sched->graph_size      = 0;
    sched->prev_graph_size = 0;

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_get_device(backends[b]), &props);
        sched->fast_async_host_input[b] = props.caps.fast_async_host_input && backends[b]->iface.set_tensor_async != NULL && !ggml_backend_is_meta(backends[b]);

        // The per-backend events make the wait before a split's inputs are overwritten an in-stream
        // event wait instead of a FULL device synchronize.  Ported from the reporter's PR #51 and
        // defaulted ON at r26: with a single graph copy the full synchronize ran thousands of times per
        // offloaded prefill pass (5.2 s at `-ub 8192`, 861 -> 1072 t/s once the events are created).
        //
        // RETIRED 2026-11-30 (the maintainer, on the measurement): the arm went away, so the events are
        // created only where the scheduler has more than one graph copy -- upstream's own condition, and
        // the wait falls back to `ggml_backend_synchronize()`.  The reason is that the arm bought nothing
        // on the configurations where it was LIVE (`n_copies == 1`): 35B-A3B Q8_0 `-ncmoe 48` on 1 device
        // read 1707.06 +- 2.83 t/s at pp2048 with the events against **1703.81 +- 3.02** without them, and
        // `-ncmoe 24 -sm tensor` on 2 devices read 4740.92 +- 131.05 / 4754.13 +- 175.14 / 4706.10 +-
        // 250.66 t/s at pp512 (events on / off / on again), every arm inside the others' confidence
        // interval.  On the `-sm layer` + host-expert shape the original 861 -> 1072 came from,
        // `n_copies > 1` creates the events regardless, so the switch was inert there.  Losing the events
        // is the CONSERVATIVE direction -- the fallback synchronizes more, never less -- and it deletes a
        // fork-only delta (`DECISIONS.md` D103, `WORKLOG.md` 261130.014).
        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;
    {
        // Op-offload H2D staging (issue #50) is ON by default: it is what overlaps a host-resident
        // weight upload with the previous split's compute, and on `-sm tensor -ncmoe` it is worth
        // +64 % at pp8192 (3271 -> 5364).  GGML_SCHED_STAGE=0 opts out (the pre-staging behaviour);
        // the adaptive width gate (`sched_stage_min_tokens`) still decides per split, so a narrow
        // decode/verify batch never stages a whole expert tensor.  A backend that does not implement
        // staging is unaffected (see the capability check below).
        const char * stage_env = GGML_ENV_STR("GGML_SCHED_STAGE");
        const bool stage_forced = stage_env != NULL && atoi(stage_env) != 0;
        sched->stage_enabled = stage_env == NULL || atoi(stage_env) != 0;
        // wip/flash-next-prefill: the staging transport is a PIPELINE of one to three buffers, each sized once to
        // the largest split's host-weight set, one fill in flight, consumed in place.  `GGML_SCHED_PIPELINE=0` is
        // the kill switch and means NO staged transport at all (the serial whole-table upload).
        sched->pipe_on = sched_pipe_on();
        // wip/flash-next-prefill: the pipeline's buffers are BACKEND SLOTS (`stage_buffer` + `stage_upload` +
        // `stage_wait`), an interface only a single-device backend implements.  A `-sm tensor` split is served by
        // the META backend, which stages per DEVICE through `stage_input` instead, so the pipeline must DECLINE
        // there rather than call a NULL slot function (a 2-card `-sm tensor` arm with `GGML_SCHED_DEVGATHER=0`
        // took a SIGSEGV inside `sched_pipe_issue`; the split now falls through to the whole-split upload, which is
        // the transport the 2967-3141 t/s arms measured).  A backend that stages nothing at all (CPU) is not a
        // reason to decline.
        if (sched->pipe_on) {
            for (int b = 0; b < sched->n_backends; b++) {
                const ggml_backend_i * i = &sched->backends[b]->iface;
                if (i->stage_buffer == NULL && i->stage_input == NULL) {
                    continue;
                }
                if (i->stage_buffer == NULL || i->stage_upload == NULL || i->stage_wait == NULL) {
                    sched->pipe_on = false;
                    GGML_LOG_INFO("%s: pipeline staging off: %s stages per device (`stage_input`), and the "
                                  "pipeline needs backend slots -- a split uses the whole-split upload\n",
                                  __func__, ggml_backend_name(sched->backends[b]));
                    break;
                }
                // The pipeline's slots are ordered by per-buffer free/done EVENTS.  A backend that reports no
                // event support (CUDA/HIP with GGML_CUDA_NO_PEER_COPY sets caps.events = false and its
                // event_new returns null) cannot fill them: asking for an event would hand a NULL handle to
                // stage_wait/stage_upload and crash in the first staged split (issue #563).  Decline here
                // instead; the whole-split upload is the same transport a non-pipelined backend uses.
                struct ggml_backend_dev_props props;
                ggml_backend_dev_get_props(sched->backends[b]->device, &props);
                if (!props.caps.events) {
                    sched->pipe_on = false;
                    GGML_LOG_INFO("%s: pipeline staging off: %s reports no event support (`caps.events` is "
                                  "false, e.g. a GGML_CUDA_NO_PEER_COPY build) -- its slots need the per-buffer "
                                  "free/done events, so a split uses the whole-split upload\n",
                                  __func__, ggml_backend_name(sched->backends[b]));
                    break;
                }
            }
        }
        sched->pipe_size = 0;
        sched->pipe_cur  = 0;
        sched->pipe_wide_prev = false;
        sched->pipe_wide_cur  = false;
        sched->tr_gather_bpt  = 0;
        sched->tr_gather_tok  = 0;
        sched->tr_read0       = -1;
        sched->tr_read_prev   = -1;
        sched->tr_tok_prev    = 0;
        sched->tr_gathered_cur = false;
        sched->tr_gathered_prev = false;
        sched->pipe_cap_logged_legacy = -1;
        sched->pipe_cap_logged_chosen = -1;
        sched->pipe_n_buf    = sched_pipe_choose_bufs(sched, NULL);   // re-derived per graph (the arena lands later)
        sched->pipe_held     = false;
        for (int i = 0; i < GGML_SCHED_PIPE_MAX_BUFS; i++) {
            sched->pipe_n_ent[i]   = 0;
            sched->pipe_base[i]    = NULL;
            sched->pipe_backend[i] = 0;
        }
        // wip/moe-expert-cache (B2): device-side expert gather for offloaded `MUL_MAT_ID` uploads whose
        // width did not qualify for the staging ring.  **Default OFF (2026-10-03):** the gather's one-time
        // expert-head zero does not survive a multi-ubatch prefill - the graph allocator re-uses the
        // graph's `input_cpy` region between ubatches, so the MMQ's tail over-read reads stale NaN and
        // the gather's prefill numbers were corrupt (qwen4exp measured 2650-3060 t/s, which is above the
        // PCIe limit for the bytes actually copied, so it was doing less work).  The staging / host-copy
        // path copies the guard pad on every pass (`copy_experts`: `expert_size_copy + min(expert_size,
        // 512)`) and is correct; measured on the same benchmark it is also not slower: pp8192 `-ub 2048`
        // 655 vs the gather's true 683, `-ub 8192` 1398 vs 1532.  So the gather's apparent 2-4x prefill
        // win over staging was an artifact of the corruption.  `GGML_SCHED_DEVGATHER=1` re-enables it
        // (A/B only - it is not reliable for a multi-ubatch prefill until its destination is made
        // persistent/never-reused).
        // wip/host-pool-speed (#131): three-valued.  UNSET = "pool-backed tables gather" (the default: a
        // pool table's staging is the slow path at every width, measured 7x-126x behind the gather on a
        // 3-GPU split, `README.md` §18.2).  `0` is the kill switch.  `1`/`force` is the historical A/B arm
        // (gather below the staging width gate and for large tables, in either host-expert mode) -- it is
        // NOT the default because it costs a pinned master ~47 % prefill at two devices.
        const char * devgather_env = GGML_ENV_STR("GGML_SCHED_DEVGATHER");
        if (devgather_env == NULL || devgather_env[0] == '\0') {
            sched->devgather_mode = 1;
        } else if (atoi(devgather_env) == 0 && strcmp(devgather_env, "force") != 0) {
            sched->devgather_mode = 0;
        } else {
            sched->devgather_mode = 2;
        }
        if (sched->stage_enabled) {
            bool stage_capable = false;
            for (int b = 0; b < sched->n_backends; b++) {
                if (sched->backends[b]->iface.stage_buffer != NULL ||
                    sched->backends[b]->iface.stage_input  != NULL) {
                    stage_capable = true;
                    break;
                }
            }
            if (!stage_capable) {
                if (stage_forced) {
                    GGML_LOG_WARN("%s: GGML_SCHED_STAGE=1 but no backend supports it; staging inactive\n",
                                  __func__);
                }
                sched->stage_enabled = false;
            }
        }
        if (!sched->stage_enabled) {
            // `GGML_SCHED_STAGE=0`, or nothing here can stage at all: the transport is the serial upload.
            sched->pipe_on = false;
        }
    }

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
        ggml_backend_event_free(sched->prefetch_events[b]);
        for (int e = 0; e < GGML_SCHED_COPY_EVENTS; e++) {
            ggml_backend_event_free(sched->copy_events[b][e]);
        }
        for (int s = 0; s < GGML_SCHED_PIPE_MAX_BUFS; s++) {   // one done/free event per pipeline buffer
            ggml_backend_event_free(sched->stage_done_ev[b][s]);
            ggml_backend_event_free(sched->stage_free_ev[b][s]);
        }
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
        free(sched->splits[i].input_events);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_split_ids);
    free(sched->hv_tensor_copies);
    free(sched->hv_tensor_requires_copy);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched->moe_ns);
    free(sched);
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids,  -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_copies,        0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        memset(sched->hv_tensor_requires_copy, 0, sched->hash_set.size * sizeof(sched->hv_tensor_requires_copy[0]));
        memset(sched->hv_tensor_split_ids,    -1, sched->hash_set.size * sizeof(sched->hv_tensor_split_ids[0]));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
    sched->moe_ns_n = 0;   // the recorded consumers belong to the graph being dropped
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT(sizes);
    ggml_backend_sched_fit_graph(sched, measure_graph);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    ggml_backend_sched_fit_graph(sched, measure_graph);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);

    return true;
}

// WIP r42 (TODO #42): release the scheduler's compute buffers so the next alloc_graph re-reserves them
// from the graph at hand.  The buffers are otherwise grow-only, so a wide-prefill layout stays resident
// for the rest of the run and crowds out the MoE expert cache arena.  The caller must be at a graph
// boundary (the previous graph has completed); we synchronize here to be safe.
void ggml_backend_sched_drop_buffers(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    ggml_backend_sched_synchronize(sched);
    ggml_gallocr_drop_buffers(sched->galloc);
    sched->is_alloc = false;
}

ggml_backend_sched_t ggml_backend_sched_new_child(
        ggml_backend_sched_t parent,
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(parent && n_backends == parent->n_backends);

    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, n_backends, graph_size, parallel, op_offload);

    for (int i = 0; i < n_backends; i++) {
        GGML_ASSERT(ggml_backend_get_device(sched->backends[i]) == ggml_backend_get_device(parent->backends[i]));
        GGML_ASSERT(sched->bufts[i] == parent->bufts[i]);
    }

    ggml_gallocr_free(sched->galloc);
    sched->galloc = ggml_gallocr_new_child(parent->galloc);

    return sched;
}

bool ggml_backend_sched_can_reuse(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->is_alloc && ggml_gallocr_can_reuse(sched->galloc);
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    ggml_backend_sched_fit_graph(sched, graph);
    GGML_ASSERT(!sched->is_alloc);

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    ggml_backend_sched_split_graph(sched, graph);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    // wip/moe-expert-cache: the routed expert tables read the cache arena, so no calibration pass is
    // needed here.
    return ggml_backend_sched_compute_splits(sched);
}

// halo-hybrid: data hazards on the persistent state two lanes share (KV / recurrent caches: buffers that are
// neither weights nor compute - compute tensors carry GGML_BACKEND_BUFFER_USAGE_COMPUTE and never match).
// The alternating submission a0 b0 a1 b1 ... orders a's split j before b's split i only when both run on the
// same backend stream and j <= i, so every write of a to a cache tensor must reach b's reads and writes of it
// that way, and every read of a must precede b's writes the same way. Per whole cache tensor (conservative).
// Returns the number of violations, logging the first n_log. a_shift delays lane a's split indices (self-test:
// a pair that is hazard-free in lockstep must show hazards when a is delayed one split).
static int ggml_backend_sched_pair_hazards(ggml_backend_sched_t sa, ggml_backend_sched_t sb, int n_log, int * n_cross, int a_shift) {
    struct acc { int split; int backend; bool write; };
    std::unordered_map<const ggml_tensor *, std::vector<acc>> use[2];
    auto root = [](const ggml_tensor * t) {
        while (t->view_src) {
            t = t->view_src;
        }
        return t;
    };
    auto cache = [](const ggml_tensor * r) {
        return r->buffer != nullptr && ggml_backend_buffer_get_usage(r->buffer) == GGML_BACKEND_BUFFER_USAGE_ANY;
    };
    ggml_backend_sched_t lanes[2] = { sa, sb };
    for (int l = 0; l < 2; l++) {
        ggml_backend_sched_t s = lanes[l];
        for (int i = 0; i < s->n_splits; i++) {
            const struct ggml_backend_sched_split & sp = s->splits[i];
            for (int k = 0; k < sp.n_inputs; k++) {   // an input copied in from another backend: read at this split
                const ggml_tensor * r = root(sp.inputs[k].tensor);
                if (cache(r)) {
                    use[l][r].push_back({ i + (l == 0 ? a_shift : 0), sp.backend_id, false });
                }
            }
            for (int n = 0; n < sp.graph.n_nodes; n++) {
                const ggml_tensor * t = sp.graph.nodes[n];
                if (ggml_op_is_empty(t->op) || ggml_is_empty(t)) {
                    continue;
                }
                const ggml_tensor * r = root(t);
                if (cache(r)) {
                    use[l][r].push_back({ i + (l == 0 ? a_shift : 0), sp.backend_id, true });
                }
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (t->src[j] && cache(root(t->src[j]))) {
                        use[l][root(t->src[j])].push_back({ i + (l == 0 ? a_shift : 0), sp.backend_id, false });
                    }
                }
            }
        }
    }
    int n_bad = 0;
    if (n_cross) {
        *n_cross = 0;
    }
    for (const auto & it : use[0]) {
        const auto jt = use[1].find(it.first);
        if (jt == use[1].end()) {
            continue;
        }
        for (const acc & x : it.second) {
            for (const acc & y : jt->second) {
                if (!x.write && !y.write) {
                    continue;
                }
                if (x.split <= y.split && x.backend == y.backend) {
                    continue;
                }
                if (n_cross && x.backend != y.backend) {
                    (*n_cross)++;
                }
                if (n_bad++ < n_log) {
                    GGML_LOG_WARN("  pair hazard on %s: a %s at split %d (%s) | b %s at split %d (%s)\n", it.first->name,
                        x.write ? "writes" : "reads", x.split, ggml_backend_name(sa->backends[x.backend]),
                        y.write ? "writes" : "reads", y.split, ggml_backend_name(sb->backends[y.backend]));
                }
            }
        }
    }
    return n_bad;
}

enum ggml_status ggml_backend_sched_graph_compute_async_pair(ggml_backend_sched_t sched_a, ggml_backend_sched_t sched_b) {
    GGML_ASSERT(sched_a && sched_b && sched_a != sched_b);
    GGML_ASSERT(sched_a->is_alloc && sched_b->is_alloc);
    GGML_ASSERT(!sched_a->callback_eval && !sched_b->callback_eval);
    GGML_ASSERT(sched_a->n_backends == sched_b->n_backends);
    for (int i = 0; i < sched_a->n_backends; i++) {
        GGML_ASSERT(sched_a->backends[i] == sched_b->backends[i]);
    }
    sched_moe_nosplit_prepare(sched_a);   // see ggml_backend_sched_compute_splits
    sched_moe_nosplit_prepare(sched_b);
    // wip/flash-next-prefill: the staging transport's slots live on the BACKEND
    // (`stage_buffer`/`stage_upload`/`stage_wait`), ONE set per backend (0..depth-1), and a pair shares every
    // backend between its two lanes.  Two lanes therefore cannot both own slots 0..depth-1: whichever lane ran
    // its prologue last re-sizes the slot the other lane is about to fill, so the two lanes' in-place inputs
    // alias one buffer (a corrupting read) and every graph pays a free/grow of the slot -- measured as a
    // growing RSS/VRAM churn with the pair at a wide host-expert ubatch.  The pipeline is a SINGLE-lane
    // transport: on a pair both lanes keep the gather / the plain whole-table upload, which is the arm this
    // artifact has always measured here (the host-expert pair arm LOST 14.6 % to staging at `-ub 2048`, so
    // nothing is given up).  Cleared for the life of these schedulers, never restored.
    for (ggml_backend_sched_t sched : { sched_a, sched_b }) {
        if (sched->pipe_on) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                GGML_LOG_INFO("%s: the staging pipeline is off for a two-lane pair (its slots are per backend and "
                              "the lanes share every backend); both lanes use the gather / the plain whole-table "
                              "upload\n", __func__);
            }
            sched->pipe_on = false;
        }
    }
    ggml_backend_sched_clear_input_events(sched_a);
    ggml_backend_sched_clear_input_events(sched_b);

    // the interleaving below is only safe when both lanes have the same split structure (split i of a and of b
    // cover the same layers on the same backend, so a's writes to the KV / recurrent state of a layer are queued
    // before b's reads). Different structures (e.g. a different ubatch width changing placement) fall back to
    // running a completely, then b - still correct, just without overlap.
    {
        // same layers per split = same backend and the same first and last node (by name); node COUNTS may differ
        // legitimately between the two ubatches
        auto node_name = [](const struct ggml_backend_sched_split & sp, bool last) -> const char * {
            return sp.graph.n_nodes > 0 ? sp.graph.nodes[last ? sp.graph.n_nodes - 1 : 0]->name : "";
        };
        bool same = sched_a->n_splits == sched_b->n_splits;
        for (int i = 0; same && i < sched_a->n_splits; i++) {
            const struct ggml_backend_sched_split & xa = sched_a->splits[i];
            const struct ggml_backend_sched_split & xb = sched_b->splits[i];
            same = xa.backend_id == xb.backend_id && strcmp(node_name(xa, false), node_name(xb, false)) == 0 &&
                   strcmp(node_name(xa, true), node_name(xb, true)) == 0;
        }
        // a pair whose split names differ still interleaves when it has no cache hazards (a batch that starts a
        // sequence: every admitted pair has none). GGML_SCHED_PAIR_HAZARD=0 keeps the name guard alone;
        // GGML_SCHED_PAIR_DEBUG=1 logs the hazard count of every pair (accepted or not);
        // GGML_SCHED_PAIR_DEBUG>=2 also runs the self-test (lane a delayed one split must show hazards)
        static const bool  pair_debug   = GGML_ENV_FLAG("GGML_SCHED_PAIR_DEBUG", false);
        static const int   pair_dbg_lvl = GGML_ENV_INT("GGML_SCHED_PAIR_DEBUG", 0);
        static const bool  pair_hazard  = GGML_ENV_FLAG("GGML_SCHED_PAIR_HAZARD", true);
        static int  n_refused_logged = 0;
        static int  n_reorder_logged = 0;
        static int  n_admitted_logged = 0;
        if (pair_hazard) {
            int n_cross = 0;
            const int n_bad = ggml_backend_sched_pair_hazards(sched_a, sched_b, pair_debug ? 8 : 0, &n_cross, 0);
            if (pair_dbg_lvl >= 2) {
                GGML_LOG_WARN("%s: self-test, a delayed one split: %d cache hazards\n", __func__,
                    ggml_backend_sched_pair_hazards(sched_a, sched_b, 2, nullptr, 1));
            }
            if (!same && n_bad == 0) {
                // admitted by the hazard check, which models the alternating order only
                same = true;
            } else if (same && n_cross > 0) {
                // a names-match pair is refused only for a hazard that crosses backends (a CPU split, or a cache
                // reader on the other device); a same-backend reorder is what the name guard always admitted
                same = false;
                if (n_refused_logged++ < 4) {
                    GGML_LOG_WARN("%s: the lanes match but leave %d cache hazards (%d across backends): running them one after the other\n",
                        __func__, n_bad, n_cross);
                }
            } else if (same && n_bad > 0 && (pair_debug || n_reorder_logged++ < 4)) {
                GGML_LOG_WARN("%s: the lanes match with %d same-stream reorders and no cross-backend hazard: interleaving (name guard)\n",
                    __func__, n_bad);
            }
        }
        if (pair_debug && n_admitted_logged++ < 4) {
            GGML_LOG_WARN("%s: pair decided: splits a=%d b=%d, interleaved=%d\n", __func__,
                sched_a->n_splits, sched_b->n_splits, (int) same);
        }
        if (!same) {
            static int n_logged = 0;
            if (n_logged++ < 4) {
                GGML_LOG_WARN("%s: the two lanes have different split structures (%d vs %d splits): running them one after the other\n",
                    __func__, sched_a->n_splits, sched_b->n_splits);
                const int n = std::max(sched_a->n_splits, sched_b->n_splits);
                for (int i = 0; i < n; i++) {
                    const struct ggml_backend_sched_split * xa = i < sched_a->n_splits ? &sched_a->splits[i] : nullptr;
                    const struct ggml_backend_sched_split * xb = i < sched_b->n_splits ? &sched_b->splits[i] : nullptr;
                    const bool diff = !xa || !xb || xa->backend_id != xb->backend_id ||
                        (xa->graph.n_nodes && xb->graph.n_nodes && (strcmp(xa->graph.nodes[0]->name, xb->graph.nodes[0]->name) != 0 ||
                         strcmp(xa->graph.nodes[xa->graph.n_nodes-1]->name, xb->graph.nodes[xb->graph.n_nodes-1]->name) != 0));
                    if (diff) {
                        GGML_LOG_WARN("  split %d: a %s %d nodes (%s .. %s) | b %s %d nodes (%s .. %s)\n", i,
                            xa ? ggml_backend_name(sched_a->backends[xa->backend_id]) : "-", xa ? xa->i_end - xa->i_start : 0,
                            xa && xa->graph.n_nodes ? xa->graph.nodes[0]->name : "-", xa && xa->graph.n_nodes ? xa->graph.nodes[xa->graph.n_nodes-1]->name : "-",
                            xb ? ggml_backend_name(sched_b->backends[xb->backend_id]) : "-", xb ? xb->i_end - xb->i_start : 0,
                            xb && xb->graph.n_nodes ? xb->graph.nodes[0]->name : "-", xb && xb->graph.n_nodes ? xb->graph.nodes[xb->graph.n_nodes-1]->name : "-");
                    }
                }
            }
            ggml_backend_sched_compute_state st, st2;
            sched_moe_register_tables(sched_a, sched_a->splits);
            ggml_backend_sched_pipe_begin(sched_a);
            for (int split_id = 0; split_id < sched_a->n_splits; split_id++) {
                enum ggml_status ec = ggml_backend_sched_compute_split(sched_a, split_id, st);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }
            }
            ggml_backend_sched_pipe_end(sched_a);
            sched_moe_register_tables(sched_b, sched_b->splits);
            ggml_backend_sched_pipe_begin(sched_b);
            for (int split_id = 0; split_id < sched_b->n_splits; split_id++) {
                enum ggml_status ec = ggml_backend_sched_compute_split(sched_b, split_id, st2);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }
            }
            ggml_backend_sched_pipe_end(sched_b);
            return GGML_STATUS_SUCCESS;
        }
    }
    // splits are submitted alternately: a0 b0 a1 b1 ... Each backend runs its own in-order stream, so while
    // a1 (say, the experts on the second device) waits for a0, b0 already runs on the first device.
    // Cross-graph ordering (b reads the KV/recurrent state a writes at the same layer) follows from a's split i
    // being queued on the shared stream before b's split i.
    ggml_backend_sched_compute_state st_a, st_b;
    // wip/flash-next-prefill: each lane runs the staging pipeline independently (its own scheduler, its own depth),
    // so both prologues run here and both epilogues after the interleaved loop -- a lane whose prologue was skipped
    // would never be filled and would fall back to the serial whole-table upload for every split.
    sched_moe_register_tables(sched_a, sched_a->splits);
    sched_moe_register_tables(sched_b, sched_b->splits);
    ggml_backend_sched_pipe_begin(sched_a);
    ggml_backend_sched_pipe_begin(sched_b);
    const int n = std::max(sched_a->n_splits, sched_b->n_splits);
    // GGML_SCHED_PAIR_DEBUG>=3: per-split host wall times AND per-lane/per-backend GPU start/end events.
    // If every submit returns in a few ms, the host ran ahead and any serialization is device-side; the
    // event table (offsets from lane a's first record, after a debug-only full sync at pair end) shows
    // where the lanes' chunks actually start and finish on each device.
    static const bool pair_ts = GGML_ENV_INT("GGML_SCHED_PAIR_DEBUG", 0) >= 3;
    const int64_t t_pair0 = pair_ts ? ggml_time_us() : 0;
    constexpr int PAIR_TS_MAX_B = 8;
    ggml_backend_event_t ev_start[2][PAIR_TS_MAX_B] = {};
    ggml_backend_event_t ev_end[2][PAIR_TS_MAX_B]   = {};
    int first_sp[2][PAIR_TS_MAX_B] = {};
    int last_sp[2][PAIR_TS_MAX_B]  = {};
    if (pair_ts) {
        for (int l = 0; l < 2; l++) {
            ggml_backend_sched_t s = l == 0 ? sched_a : sched_b;
            for (int i = 0; i < s->n_backends; i++) {
                first_sp[l][i] = -1;
                last_sp[l][i]  = -1;
            }
            for (int sp = 0; sp < s->n_splits; sp++) {
                const int b = s->splits[sp].backend_id;
                if (first_sp[l][b] < 0) {
                    first_sp[l][b] = sp;
                }
                last_sp[l][b] = sp;
            }
        }
    }
    auto submit_ts = [&](const char * lane, ggml_backend_sched_t sched, int split_id,
                         ggml_backend_sched_compute_state & st) -> enum ggml_status {
        const int l  = (lane[0] == 'a') ? 0 : 1;
        const struct ggml_backend_sched_split * sp = &sched->splits[split_id];
        const int b = sp->backend_id;
        ggml_backend_t be = sched->backends[b];
        if (pair_ts && first_sp[l][b] == split_id) {
            // not every backend has event support (the CPU backend has no event_record)
            ev_start[l][b] = ggml_backend_event_new(be->device);
            if (ev_start[l][b] != nullptr && be->iface.event_record != NULL) {
                ggml_backend_event_record(ev_start[l][b], be);
            } else {
                ev_start[l][b] = nullptr;
            }
        }
        const int64_t t0 = ggml_time_us();
        enum ggml_status ec = ggml_backend_sched_compute_split(sched, split_id, st);
        if (pair_ts && last_sp[l][b] == split_id) {
            ev_end[l][b] = ggml_backend_event_new(be->device);
            if (ev_end[l][b] != nullptr && be->iface.event_record != NULL) {
                ggml_backend_event_record(ev_end[l][b], be);
            } else {
                ev_end[l][b] = nullptr;
            }
        }
        if (pair_ts) {
            GGML_LOG_WARN("pair-ts lane=%s split=%2d/%d backend=%s inputs=%2d host_us=%8lld cum_ms=%8.1f first=%s last=%s\n",
                lane, split_id, sched->n_splits, ggml_backend_name(be), sp->n_inputs,
                (long long) (ggml_time_us() - t0), (ggml_time_us() - t_pair0) / 1000.0,
                sp->graph.n_nodes > 0 ? sp->graph.nodes[0]->name : "-",
                sp->graph.n_nodes > 0 ? sp->graph.nodes[sp->graph.n_nodes - 1]->name : "-");
        }
        return ec;
    };
    for (int split_id = 0; split_id < n; split_id++) {
        if (split_id < sched_a->n_splits) {
            enum ggml_status ec = submit_ts("a", sched_a, split_id, st_a);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        }
        if (split_id < sched_b->n_splits) {
            enum ggml_status ec = submit_ts("b", sched_b, split_id, st_b);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        }
    }
    ggml_backend_sched_pipe_end(sched_a);
    ggml_backend_sched_pipe_end(sched_b);
    if (pair_ts) {
        for (int i = 0; i < sched_a->n_backends; i++) {
            ggml_backend_synchronize(sched_a->backends[i]);
        }
        GGML_LOG_WARN("pair-ts total host_us=%lld\n", (long long) (ggml_time_us() - t_pair0));
        // offsets in ms from the first recorded lane-a event; -1 = not recorded / not queryable
        ggml_backend_event_t ref = nullptr;
        for (int i = 0; i < sched_a->n_backends && ref == nullptr; i++) {
            ref = ev_start[0][i];
        }
        auto off = [&](ggml_backend_event_t e) -> double {
            if (ref == nullptr || e == nullptr) {
                return -1.0;
            }
            double ms = -1.0;
            if (ggml_backend_event_elapsed_time(ref, e, &ms)) {
                return ms;
            }
            return -1.0;
        };
        const char * names[PAIR_TS_MAX_B] = { "CPU", "GPU0", "GPU1", "GPU2", "GPU3", "GPU4", "GPU5", "GPU6" };
        for (int i = 0; i < sched_a->n_backends; i++) {
            names[i] = ggml_backend_name(sched_a->backends[i]);
        }
        for (int l = 0; l < 2; l++) {
            GGML_LOG_WARN("pair-ev lane=%c:", l == 0 ? 'a' : 'b');
            for (int b = 0; b < sched_a->n_backends; b++) {
                GGML_LOG_WARN("  %-8s start=%8.1f end=%8.1f", names[b],
                    off(ev_start[l][b]), off(ev_end[l][b]));
            }
            GGML_LOG_WARN("\n");
        }
        for (int l = 0; l < 2; l++) {
            for (int b = 0; b < sched_a->n_backends; b++) {
                if (ev_start[l][b] != nullptr && ev_end[l][b] != nullptr) {
                    double ms = 0;
                    if (ggml_backend_event_elapsed_time(ev_start[l][b], ev_end[l][b], &ms)) {
                        GGML_LOG_WARN("pair-ev span lane=%c %-8s = %8.1f ms\n", l == 0 ? 'a' : 'b', names[b], ms);
                    }
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_sched_set_async_inputs(ggml_backend_sched_t sched, bool enable) {
    GGML_ASSERT(sched);
    sched->async_inputs = enable;
}

void ggml_backend_sched_set_eager_copies(ggml_backend_sched_t sched, bool enable) {
    GGML_ASSERT(sched);
    sched->eager_copies = enable;
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
        // r220: every queued copy has completed, so no per-copy event can still be waited on.  Restarting
        // the rings keeps them from synchronizing on the host at every wrap in a long prefill.
        sched->copy_event_next[i] = 0;
        sched->copy_event_used[i] = 0;
    }
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

void ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_copy = callback;
    sched->callback_copy_user_data = user_data;
}

void ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_realloc = callback;
    sched->callback_realloc_user_data = user_data;
}

void ggml_backend_sched_set_stage_min_tokens(ggml_backend_sched_t sched, int64_t n_tokens) {
    GGML_ASSERT(sched);
    sched->stage_min_tokens = n_tokens;
}

void ggml_backend_sched_set_offload_all(ggml_backend_sched_t sched, bool offload_all) {
    GGML_ASSERT(sched);
    sched->offload_all = offload_all;
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_QSA:
        case GGML_OP_INDEXER_TOPK:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_ARGMAX:
        case GGML_OP_CONV_2D:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
    /* .get_tensor_split_plan = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
    /* .get_tensor_split_plan = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
            /* .get_compute_margin_pct = */ NULL,
            /* .alloc_buffer_usage  = */ NULL,
            /* .get_compute_chunk_bytes = */ NULL,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
            /* .get_compute_margin_pct = */ NULL,
            /* .alloc_buffer_usage  = */ NULL,
            /* .get_compute_chunk_bytes = */ NULL,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}

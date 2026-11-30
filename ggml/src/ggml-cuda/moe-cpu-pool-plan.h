#pragma once

// Pure-C++17 deterministic planner, dynamic pcie_frac calibrator, thread-count policy,
// pageable-RAM commit headroom guard, and miss partitioner for the Phase 1 Pageable-RAM
// AVX2/AVX-512 CPU-Miss Expert Pool (MOE_CPU_MISS_POOL).
//
// Zero CUDA/HIP headers so CPU unit tests exercise the exact production policy offline.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

// Host+device annotation for the shared B2 fallback lane-resolution helper (empty in pure C++
// unit-test translation units; defined for HIP/CUDA compilation).
#if defined(__HIP__) || defined(__CUDACC__)
#define MOE_CPU_POOL_HD __host__ __device__
#else
#define MOE_CPU_POOL_HD
#endif

// Supported quant type tags (kept decoupled from ggml.h for pure-C++ tests;
// moe-cpu-pool.cu static_asserts/maps ggml_type <-> moe_cpu_qtype).
enum moe_cpu_qtype : int {
    MOE_CPU_QTYPE_UNSUPPORTED = 0,
    MOE_CPU_QTYPE_Q4_K        = 1,
    MOE_CPU_QTYPE_Q6_K        = 2,
    MOE_CPU_QTYPE_Q8_0        = 3,
    MOE_CPU_QTYPE_IQ3_S       = 4,
    MOE_CPU_QTYPE_IQ2_S       = 5,
};

// Q4_K CPU vec-dot accumulation order selector (decoupled from GPU headers for offline tests).
enum moe_cpu_q4k_order : uint8_t {
    MOE_CPU_Q4K_ORDER_DEFAULT    = 0,  // Original CPU Q4_K vec-dot (non-RDNA4 / other builds)
    MOE_CPU_Q4K_ORDER_RDNA4_VDR4 = 1,  // RDNA4 wave32 VDR4 + 4-group K + 16->8->4->2->1 butterfly
};

// IQ3_S / IQ2_S CPU vec-dot accumulation order selector (decoupled from GPU headers for offline tests).
enum moe_cpu_iq_order : uint8_t {
    MOE_CPU_IQ_ORDER_DEFAULT    = 0,  // Original CPU IQ3_S/IQ2_S vec-dot (non-RDNA4 / other builds)
    MOE_CPU_IQ_ORDER_RDNA4_VDR2 = 1,  // RDNA4 wave32 VDR2 + 4-group K + 16->8->4->2->1 butterfly
};

// Q6_K CPU vec-dot accumulation order selector (decoupled from GPU headers for offline tests).
enum moe_cpu_q6k_order : uint8_t {
    MOE_CPU_Q6K_ORDER_DEFAULT    = 0,  // Generic CPU Q6_K vec-dot (non-RDNA4 / other builds)
    MOE_CPU_Q6K_ORDER_RDNA4_VDR2 = 1,  // RDNA4 wave32 VDR2 + 2-group K + 16->8->4->2->1 butterfly
};

// Q8_0 CPU vec-dot accumulation order selector (decoupled from GPU headers for offline tests).
enum moe_cpu_q80_order : uint8_t {
    MOE_CPU_Q80_ORDER_DEFAULT    = 0,  // Generic CPU Q8_0 vec-dot (non-RDNA4 / other builds)
    MOE_CPU_Q80_ORDER_RDNA4_VDR4 = 1,  // RDNA4 wave32 VDR4 + 16-group K + 16->8->4->2->1 butterfly
};

// Cooperative GPU-aligned CPU numerical route selector (pure-C++17, zero GPU headers).
// Deliberately uses an explicit bounded allowlist instead of global GGML_CUDA_CC_IS_RDNA4(cc)
// (which in common.cuh is an unbounded `cc >= 0x1001200` comparison and would misclassify
// unknown future architectures such as gfx1202 / gfx1250 / gfx1300 / other vendors).
// Note: the validated silicon is gfx1201 (0x1001201); gfx1200 (0x1001200) is the sibling
// Navi 44 RDNA4 target, allowlisted by the same wave32 kernels but not validated on silicon here.
// Because ggml_cuda_parse_id("gfx12-generic") also maps to 0x1001200, cooperative selection MUST
// additionally verify explicit concrete gcnArchName evidence (`exact_arch`) without altering
// global cc semantics.
static constexpr int MOE_CPU_AMD_CC_OFFSET  = 0x1000000;
static constexpr int MOE_CPU_AMD_CC_GFX1200 = MOE_CPU_AMD_CC_OFFSET + 0x1200;
static constexpr int MOE_CPU_AMD_CC_GFX1201 = MOE_CPU_AMD_CC_OFFSET + 0x1201;

enum moe_cpu_amd_exact_arch : uint8_t {
    MOE_CPU_AMD_EXACT_ARCH_UNKNOWN = 0,  // Unset, empty, generic (gfx12-generic), malformed, or non-gfx1200/1201
    MOE_CPU_AMD_EXACT_ARCH_GFX1200 = 1,  // Concrete "gfx1200" (optional ":..." feature suffix)
    MOE_CPU_AMD_EXACT_ARCH_GFX1201 = 2,  // Concrete "gfx1201" (optional ":..." feature suffix)
};

static inline moe_cpu_amd_exact_arch moe_cpu_parse_amd_exact_arch(const char * gcn_arch_name) noexcept {
    if (gcn_arch_name == nullptr) {
        return MOE_CPU_AMD_EXACT_ARCH_UNKNOWN;
    }
    if (std::strncmp(gcn_arch_name, "gfx1200", 7) == 0 &&
        (gcn_arch_name[7] == '\0' || gcn_arch_name[7] == ':')) {
        return MOE_CPU_AMD_EXACT_ARCH_GFX1200;
    }
    if (std::strncmp(gcn_arch_name, "gfx1201", 7) == 0 &&
        (gcn_arch_name[7] == '\0' || gcn_arch_name[7] == ':')) {
        return MOE_CPU_AMD_EXACT_ARCH_GFX1201;
    }
    return MOE_CPU_AMD_EXACT_ARCH_UNKNOWN;
}

static inline bool moe_cpu_exact_arch_matches_cc(moe_cpu_amd_exact_arch exact_arch, int cc) noexcept {
    if (exact_arch == MOE_CPU_AMD_EXACT_ARCH_GFX1200) {
        return cc == MOE_CPU_AMD_CC_GFX1200;
    }
    if (exact_arch == MOE_CPU_AMD_EXACT_ARCH_GFX1201) {
        return cc == MOE_CPU_AMD_CC_GFX1201;
    }
    return false;
}

enum moe_cpu_coop_route : uint8_t {
    MOE_CPU_COOP_ROUTE_GENERIC_CPU = 0,  // Unmodified generic CPU route (CPU-only, non-target, unknown, mismatch)
    MOE_CPU_COOP_ROUTE_RDNA4_V1    = 1,  // Cooperative RDNA4 (concrete gfx1200/gfx1201 wave32, matching build flags)
};

struct moe_cpu_device_route_caps {
    bool                   is_hip                 = false;
    int                    cc                     = 0;
    moe_cpu_amd_exact_arch exact_arch             = MOE_CPU_AMD_EXACT_ARCH_UNKNOWN;
    int                    warp_size              = 0;
    bool                   has_rdna4_q4k_moe_vdr4 = false;  // -DGGML_HIP_RDNA4_Q4K_MOE_VDR4
    bool                   has_warp_reduce_upstr  = false;  // -DGGML_HIP_WARP_REDUCE_UPSTREAM
    bool                   has_no_dpp_xor         = false;  // -DGGML_HIP_NO_DPP_XOR
};

struct moe_cpu_task_route {
    moe_cpu_coop_route coop_route = MOE_CPU_COOP_ROUTE_GENERIC_CPU;
    moe_cpu_q4k_order  q4k_order  = MOE_CPU_Q4K_ORDER_DEFAULT;
    moe_cpu_iq_order   iq_order   = MOE_CPU_IQ_ORDER_DEFAULT;
    moe_cpu_q6k_order  q6k_order  = MOE_CPU_Q6K_ORDER_DEFAULT;
    moe_cpu_q80_order  q80_order  = MOE_CPU_Q80_ORDER_DEFAULT;
};

static inline bool moe_cpu_cc_is_rdna4_gfx120x(int cc) noexcept {
    return cc == MOE_CPU_AMD_CC_GFX1200 || cc == MOE_CPU_AMD_CC_GFX1201;
}

static inline bool moe_cpu_build_uses_butterfly_16_8_4_2_1(
        const moe_cpu_device_route_caps & caps) noexcept {
    // common-reduce.cuh enables GGML_CUDA_WARP_REDUCE_UPSTREAM (changing reduction order)
    // only when GGML_HIP_WARP_REDUCE_UPSTREAM is defined AND GGML_HIP_NO_DPP_XOR is NOT defined.
    return !(caps.has_warp_reduce_upstr && !caps.has_no_dpp_xor);
}

static inline moe_cpu_task_route moe_cpu_pool_select_task_route(
        const moe_cpu_device_route_caps & caps,
        moe_cpu_qtype                     qtype) noexcept {
    moe_cpu_task_route r{};
    if (!caps.is_hip || caps.warp_size != 32 ||
        !moe_cpu_cc_is_rdna4_gfx120x(caps.cc) ||
        !moe_cpu_exact_arch_matches_cc(caps.exact_arch, caps.cc)) {
        return r;
    }
    if (!moe_cpu_build_uses_butterfly_16_8_4_2_1(caps)) {
        return r;
    }
    if (qtype == MOE_CPU_QTYPE_Q4_K && !caps.has_rdna4_q4k_moe_vdr4) {
        r.coop_route = MOE_CPU_COOP_ROUTE_RDNA4_V1;
        r.q4k_order  = MOE_CPU_Q4K_ORDER_RDNA4_VDR4;
        return r;
    }
    if (qtype == MOE_CPU_QTYPE_IQ3_S || qtype == MOE_CPU_QTYPE_IQ2_S) {
        r.coop_route = MOE_CPU_COOP_ROUTE_RDNA4_V1;
        r.iq_order   = MOE_CPU_IQ_ORDER_RDNA4_VDR2;
        return r;
    }
    if (qtype == MOE_CPU_QTYPE_Q6_K) {
        r.coop_route = MOE_CPU_COOP_ROUTE_RDNA4_V1;
        r.q6k_order  = MOE_CPU_Q6K_ORDER_RDNA4_VDR2;
        return r;
    }
    if (qtype == MOE_CPU_QTYPE_Q8_0) {
        r.coop_route = MOE_CPU_COOP_ROUTE_RDNA4_V1;
        r.q80_order  = MOE_CPU_Q80_ORDER_RDNA4_VDR4;
        return r;
    }
    return r;
}

struct moe_cpu_bench_cache_key {
    moe_cpu_coop_route coop_route = MOE_CPU_COOP_ROUTE_GENERIC_CPU;
    moe_cpu_qtype      qtype      = MOE_CPU_QTYPE_UNSUPPORTED;
    moe_cpu_q4k_order  q4k_order  = MOE_CPU_Q4K_ORDER_DEFAULT;
    moe_cpu_iq_order   iq_order   = MOE_CPU_IQ_ORDER_DEFAULT;
    moe_cpu_q6k_order  q6k_order  = MOE_CPU_Q6K_ORDER_DEFAULT;
    moe_cpu_q80_order  q80_order  = MOE_CPU_Q80_ORDER_DEFAULT;
    int                threads    = 0;
    int                ncols      = 0;
    bool               use_avx2   = false;
    int                nrows      = 0;
    size_t             row_stride = 0;
};

static inline bool moe_cpu_bench_cache_key_eq(
        const moe_cpu_bench_cache_key & a,
        const moe_cpu_bench_cache_key & b) noexcept {
    return a.coop_route == b.coop_route &&
           a.qtype      == b.qtype &&
           a.q4k_order  == b.q4k_order &&
           a.iq_order   == b.iq_order &&
           a.q6k_order  == b.q6k_order &&
           a.q80_order  == b.q80_order &&
           a.threads    == b.threads &&
           a.ncols      == b.ncols &&
           a.use_avx2   == b.use_avx2 &&
           a.nrows      == b.nrows &&
           a.row_stride == b.row_stride;
}

enum moe_cpu_pool_mode : int {
    MOE_CPU_POOL_AUTO  = 0,  // Active on overflow when hit_rate < 99% and commit headroom OK
    MOE_CPU_POOL_OFF   = 1,  // default (unset) and MOE_CPU_MISS_POOL=0: opt-in feature off (zero overhead)
    MOE_CPU_POOL_FORCE = 2,  // MOE_CPU_MISS_POOL=1: force ON on overflow (still dormant at 100% VRAM)
};

// wip/moe-cpu-overlap B2: diagnostic fault-injection hook (MOE_CPU_MISS_POOL_INJECT_FAULT).
// Default NONE (unset / "0" / "none" / any unrecognized value): completely inert.
enum moe_cpu_pool_inject_fault : int {
    MOE_CPU_INJECT_NONE     = 0,
    MOE_CPU_INJECT_TIMEOUT  = 1,  // host skips done_seq on first request + short wait spins -> status 6
    MOE_CPU_INJECT_INVALID  = 2,  // host forces req_valid = false on first request -> status 1
    MOE_CPU_INJECT_OVERFLOW = 3,  // publish_kernel forces status 4 (overflow, n_jobs = 0) on first non-empty request
};

// Fixed per-device mapped doorbell control page geometry: strictly < 64 KiB (65152 B total).
static constexpr uint32_t MOE_CPU_POOL_MAX_JOBS              = 16u;
static constexpr uint32_t MOE_CPU_POOL_X_BUF_BYTES           = 24576u;  // 24 KiB (682 block_q8_1)
static constexpr uint32_t MOE_CPU_POOL_LEGACY_OUT_BUF_FLOATS = 8192u;   // 32 KiB legacy planning cap (non-RDNA4_V1 routes)
static constexpr uint32_t MOE_CPU_POOL_OUT_BUF_FLOATS        = 9984u;   // 39 KiB (9984 f32; fits 7 * 1280 in Wave 0 on RDNA4_V1)
static constexpr uint32_t MOE_CPU_POOL_Q8_1_BYTES     = 36u;     // sizeof(block_q8_1)
static constexpr uint32_t MOE_CPU_POOL_QK8_1          = 32u;

// Doorbell page op_flags bits (stored in cache line 0; zero page-size growth).
static constexpr uint32_t MOE_CPU_DOORBELL_FLAG_GPU_GLU     = 1u;  // CPU emits raw [up, gate] dots; GPU wait_acc applies native GLU
static constexpr uint32_t MOE_CPU_DOORBELL_FLAG_HAS_L3_LANE = 2u;  // v8: at least one lane in this op uses L3 in-place host mmap

// v8 fallback flag semantics stored in st.fb_flags_vram[slot_idx] (4B VRAM word).
static constexpr uint32_t MOE_FB_NONE        = 0u;  // healthy: no fallback needed
static constexpr uint32_t MOE_FB_GPU_COLD    = 1u;  // L2-only fault/timeout: GPU conditional cold fallback
static constexpr uint32_t MOE_FB_HOST_RESCUE = 2u;  // v8 L3 fault/timeout: GPU MUST skip cold read; Host Sync-Rescue + latch

// v8 CPU worker error codes published in doorbell cache line 1 (cpu_err_code).
static constexpr uint32_t MOE_CPU_ERR_OK                = 0u;
static constexpr uint32_t MOE_CPU_ERR_OOB_GUARD         = 1u;
static constexpr uint32_t MOE_CPU_ERR_NULL_HOST         = 2u;
static constexpr uint32_t MOE_CPU_ERR_SLICE_UNSUPPORTED = 3u;
static constexpr uint32_t MOE_CPU_ERR_ABORT             = 4u;

// v8 worker_heartbeat MSB indicates an active mmap/NVMe page-fault lease.
static constexpr uint32_t MOE_CPU_HB_PAGE_FAULT_LEASE_BIT = 0x80000000u;

// v8 2-stage Watchdog thresholds (milliseconds). Hard cap strictly < 500 ms (WDDM TDR safe).
static constexpr uint32_t MOE_V8_WD_SOFT_MS  = 4u;
static constexpr uint32_t MOE_V8_WD_STALL_MS = 8u;
static constexpr uint32_t MOE_V8_WD_HARD_MS  = 150u;
static_assert(MOE_V8_WD_HARD_MS < 500u, "v8 watchdog hard cap must stay below Windows WDDM TDR");

// Pure-C++17 / device-shared helpers for multi-wave GPU-GLU doorbell scheduling.
// Each GPU-GLU job writes 2 * nrows_x floats ([up, gate]) into page->out_buf.
// Wave 0 holds up to wave_cap = MOE_CPU_POOL_OUT_BUF_FLOATS / (2 * nrows_x) jobs (7 jobs at nrows_x=640);
// if total_jobs > wave_cap, wait_acc_kernel drives subsequent waves reusing out_buf safely without
// silent overflow, job cutting, or CPU-GLU fallback.
struct moe_cpu_gpu_glu_wave_range {
    uint32_t begin = 0u;
    uint32_t count = 0u;
};

MOE_CPU_POOL_HD static inline uint32_t moe_cpu_pool_gpu_glu_wave_cap(uint32_t nrows_x) noexcept {
    if (nrows_x == 0u) {
        return 0u;
    }
    const uint64_t floats_per_job = 2ull * (uint64_t) nrows_x;
    if (floats_per_job > (uint64_t) MOE_CPU_POOL_OUT_BUF_FLOATS) {
        return 0u;
    }
    uint32_t cap = (uint32_t) ((uint64_t) MOE_CPU_POOL_OUT_BUF_FLOATS / floats_per_job);
    if (cap > MOE_CPU_POOL_MAX_JOBS) {
        cap = MOE_CPU_POOL_MAX_JOBS;
    }
    return cap;
}

MOE_CPU_POOL_HD static inline moe_cpu_gpu_glu_wave_range moe_cpu_pool_gpu_glu_wave_range(
        uint32_t total_jobs,
        uint32_t wave_begin,
        uint32_t nrows_x) noexcept {
    moe_cpu_gpu_glu_wave_range r{};
    const uint32_t cap = moe_cpu_pool_gpu_glu_wave_cap(nrows_x);
    if (cap == 0u || wave_begin >= total_jobs) {
        return r;
    }
    const uint32_t rem = total_jobs - wave_begin;
    r.begin = wave_begin;
    r.count = rem < cap ? rem : cap;
    return r;
}

MOE_CPU_POOL_HD static inline uint32_t moe_cpu_pool_gpu_glu_job_out_off(
        uint32_t job_idx,
        uint32_t nrows_x) noexcept {
    const uint32_t cap = moe_cpu_pool_gpu_glu_wave_cap(nrows_x);
    if (cap == 0u) {
        return 0u;
    }
    return (job_idx % cap) * (2u * nrows_x);
}

static inline bool moe_cpu_pool_can_defer_glu_to_gpu(
        uint32_t n_jobs,
        uint32_t nrows_x,
        bool     want_gpu_glu) noexcept {
    if (!want_gpu_glu || n_jobs == 0u || nrows_x == 0u) {
        return false;
    }
    return moe_cpu_pool_gpu_glu_wave_cap(nrows_x) > 0u;
}

// Returns true when an RDNA4-aligned fused GLU op requires GPU-side native activation
// (ggml_cuda_op_glu_single in wait_acc_kernel) for 0-ULP parity with mul_mat_vec_q_moe.
// Callers MUST NOT silently fall back to CPU std::exp GLU when wave_cap(nrows_x) == 0;
// instead moe_cpu_pool_max_jobs_for_shape(..., gpu_glu_multiwave=true) fails closed (returns 0).
static inline bool moe_cpu_pool_glu_requires_gpu_act(
        bool              is_glu,
        moe_cpu_qtype     qtype,
        moe_cpu_q4k_order q4k_order,
        moe_cpu_iq_order  iq_order,
        bool              glu_op_wants_gpu_act,
        moe_cpu_q6k_order q6k_order = MOE_CPU_Q6K_ORDER_DEFAULT,
        moe_cpu_q80_order q80_order = MOE_CPU_Q80_ORDER_DEFAULT) noexcept {
    if (!is_glu || !glu_op_wants_gpu_act) {
        return false;
    }
    return (qtype == MOE_CPU_QTYPE_Q4_K && q4k_order == MOE_CPU_Q4K_ORDER_RDNA4_VDR4) ||
           ((qtype == MOE_CPU_QTYPE_IQ3_S || qtype == MOE_CPU_QTYPE_IQ2_S) &&
            iq_order == MOE_CPU_IQ_ORDER_RDNA4_VDR2) ||
           (qtype == MOE_CPU_QTYPE_Q6_K && q6k_order == MOE_CPU_Q6K_ORDER_RDNA4_VDR2) ||
           (qtype == MOE_CPU_QTYPE_Q8_0 && q80_order == MOE_CPU_Q80_ORDER_RDNA4_VDR4);
}

// 31-bit packed cpu_ids_dev layout: bit 30 indicates a valid L2 pinned RAM pool slot.
static constexpr int32_t MOE_CPU_ID_POOL_BIT   = (1 << 30); // 0x40000000: L2 pinned slot valid
static constexpr int32_t MOE_CPU_ID_RAW_MASK   = 0x7FFF;    // bits [0..14]: logical expert id (0..32767)
static constexpr int32_t MOE_CPU_ID_POOL_SHIFT = 15;
static constexpr int32_t MOE_CPU_ID_POOL_MASK  = 0x7FFF;    // bits [15..29]: L2 pool slot (0..32767)

static inline int32_t moe_cpu_id_encode_pool(int32_t raw_e, int32_t pool_slot) noexcept {
    if (raw_e >= 0 && raw_e <= MOE_CPU_ID_RAW_MASK && pool_slot >= 0 && pool_slot <= MOE_CPU_ID_POOL_MASK) {
        return MOE_CPU_ID_POOL_BIT | ((pool_slot & MOE_CPU_ID_POOL_MASK) << MOE_CPU_ID_POOL_SHIFT) |
               (raw_e & MOE_CPU_ID_RAW_MASK);
    }
    return raw_e;
}

static inline bool moe_cpu_id_has_pool(int32_t v) noexcept {
    return v >= 0 && (v & MOE_CPU_ID_POOL_BIT) != 0;
}

static inline int32_t moe_cpu_id_raw_expert(int32_t v) noexcept {
    if (v < 0) {
        return -1;
    }
    return (v & MOE_CPU_ID_POOL_BIT) != 0 ? (v & MOE_CPU_ID_RAW_MASK) : v;
}

static inline int32_t moe_cpu_id_pool_slot(int32_t v) noexcept {
    return moe_cpu_id_has_pool(v) ? ((v >> MOE_CPU_ID_POOL_SHIFT) & MOE_CPU_ID_POOL_MASK) : -1;
}

// v8 L3 In-Place Sentinel encoding (zero breaking changes to moe_cpu_id_pool_slot for existing UTs):
// Reserves pool_slot == 0x7FFF (32767) as the L3 mmap sentinel when pool_slots < 32767.
static constexpr int32_t MOE_CPU_L3_SLOT_SENTINEL = 0x7FFF;

static MOE_CPU_POOL_HD inline bool moe_cpu_id_pool_slots_l3_safe(int pool_slots) noexcept {
    return pool_slots >= 0 && pool_slots < MOE_CPU_L3_SLOT_SENTINEL;
}

static MOE_CPU_POOL_HD inline int32_t moe_cpu_id_encode_l3(int32_t raw_e) noexcept {
    if (raw_e >= 0 && raw_e <= MOE_CPU_ID_RAW_MASK) {
        return MOE_CPU_ID_POOL_BIT |
               ((MOE_CPU_L3_SLOT_SENTINEL & MOE_CPU_ID_POOL_MASK) << MOE_CPU_ID_POOL_SHIFT) |
               (raw_e & MOE_CPU_ID_RAW_MASK);
    }
    return -1;
}

static MOE_CPU_POOL_HD inline bool moe_cpu_id_is_l3_sentinel(int32_t v) noexcept {
    return v >= 0 && (v & MOE_CPU_ID_POOL_BIT) != 0 &&
           (((v >> MOE_CPU_ID_POOL_SHIFT) & MOE_CPU_ID_POOL_MASK) == MOE_CPU_L3_SLOT_SENTINEL);
}

static MOE_CPU_POOL_HD inline int32_t moe_cpu_id_l2_pool_slot(int32_t v) noexcept {
    if (v < 0 || (v & MOE_CPU_ID_POOL_BIT) == 0 || moe_cpu_id_is_l3_sentinel(v)) {
        return -1;
    }
    return (v >> MOE_CPU_ID_POOL_SHIFT) & MOE_CPU_ID_POOL_MASK;
}

static MOE_CPU_POOL_HD inline bool moe_cpu_v8_gpu_fallback_allowed(uint32_t fb_flag) noexcept {
    return fb_flag == MOE_FB_GPU_COLD;
}

// wip/moe-cpu-overlap B2: decode a CPU-delegated (enc >= 0) routing entry for GPU true fallback.
// - Pool-encoded ids (MOE_CPU_ID_POOL_BIT set) index the L2 pool cold base by their pool slot.
// - Raw ids (pool bit clear) index the pinned host-master cold base by the raw expert id.
// The per-expert x_bias / gate_bias index is always the RAW expert id (never the pool slot).
struct moe_cpu_fallback_decode {
    int32_t raw_expert = -1;
    int32_t cold_idx   = -1;
    bool    is_pool    = false;
};

static MOE_CPU_POOL_HD inline moe_cpu_fallback_decode moe_cpu_fallback_decode_id(int32_t enc) noexcept {
    moe_cpu_fallback_decode d{};
    if (enc < 0) {
        return d;
    }
    d.raw_expert = enc & MOE_CPU_ID_RAW_MASK;
    d.is_pool    = (enc & MOE_CPU_ID_POOL_BIT) != 0;
    d.cold_idx   = d.is_pool ? ((enc >> MOE_CPU_ID_POOL_SHIFT) & MOE_CPU_ID_POOL_MASK) : d.raw_expert;
    return d;
}

// wip/moe-cpu-overlap B2 R2 (P0-1/P2-3): shared host+device fused-GLU lane resolver used by
// mul_mat_vec_q_moe's fallback branch and the Release unit tests. Given the two CPU-pool encoded
// entries (enc_*) and the primary remapped ids (primary_*), resolve for each side whether it reads
// the cold base (pool slot or raw host-master expert) or the primary VRAM arena slot, plus the raw
// expert index for x_bias / gate_bias:
//   - enc >= 0              -> delegated: cold read, cold idx = pool slot (POOL_BIT) or raw expert.
//   - enc <  0, partner>=0  -> not delegated: use the primary remapped id with the EXACT primary
//                             rule (cold iff cold_base != nullptr && id >= n_res_cold, else arena
//                             slot id); bias index = partner's raw expert.
//   - both < 0 (or gate off and up < 0) -> inactive: lane was already computed by primary launch.
struct moe_cpu_fallback_lane_in {
    int32_t  enc_up           = -1;
    int32_t  enc_gate         = -1;
    bool     use_gate         = false;
    int32_t  primary_up_id    = -1;
    int32_t  primary_gate_id  = -1;
    bool     has_cold_base    = false;
    bool     has_cold_gate_base = false;
    uint32_t n_res_cold       = 0u;
    uint32_t cold_gate_n_res  = 0u;
};

struct moe_cpu_fallback_lane_out {
    bool     active        = false;
    bool     up_cold       = false;
    uint32_t up_idx        = 0u;
    uint32_t up_bias_idx   = 0u;
    bool     gate_cold     = false;
    uint32_t gate_idx      = 0u;
    uint32_t gate_bias_idx = 0u;
};

static MOE_CPU_POOL_HD inline moe_cpu_fallback_lane_out moe_cpu_fallback_resolve_glu_lane(
        const moe_cpu_fallback_lane_in & in) noexcept {
    moe_cpu_fallback_lane_out out{};
    if (in.enc_up < 0 && (!in.use_gate || in.enc_gate < 0)) {
        return out;   // skipped: already computed by the primary launch
    }
    // v8 fail-closed guard: GPU cold fallback MUST NEVER decode an L3 sentinel lane.
    if ((in.enc_up >= 0 && moe_cpu_id_is_l3_sentinel(in.enc_up)) ||
        (in.use_gate && in.enc_gate >= 0 && moe_cpu_id_is_l3_sentinel(in.enc_gate))) {
        return out;
    }
    // Up side.
    if (in.enc_up >= 0) {
        const moe_cpu_fallback_decode d = moe_cpu_fallback_decode_id(in.enc_up);
        out.up_cold     = true;
        out.up_idx      = (uint32_t) d.cold_idx;
        out.up_bias_idx = (uint32_t) d.raw_expert;
    } else {
        // up was not masked to -1: read its primary remapped id (VRAM slot or cold id).
        if (in.primary_up_id < 0) {
            return out;   // defensive: invariant violation -> skip lane instead of wrapping
        }
        const uint32_t pid     = (uint32_t) in.primary_up_id;
        const bool     up_cold = in.has_cold_base && pid >= in.n_res_cold;
        out.up_cold     = up_cold;
        out.up_idx      = up_cold ? (pid - in.n_res_cold) : pid;
        out.up_bias_idx = (uint32_t) (in.enc_gate & MOE_CPU_ID_RAW_MASK);
    }
    // Gate side (fused GLU only).
    if (in.use_gate) {
        if (in.enc_gate >= 0) {
            const moe_cpu_fallback_decode d = moe_cpu_fallback_decode_id(in.enc_gate);
            out.gate_cold     = true;
            out.gate_idx      = (uint32_t) d.cold_idx;
            out.gate_bias_idx = (uint32_t) d.raw_expert;
        } else {
            // gate was not masked to -1: read its primary remapped id.
            if (in.primary_gate_id < 0) {
                return out;   // defensive: invariant violation -> skip lane instead of wrapping
            }
            const uint32_t pid       = (uint32_t) in.primary_gate_id;
            const bool     gate_cold = in.has_cold_gate_base && pid >= in.cold_gate_n_res;
            out.gate_cold     = gate_cold;
            out.gate_idx      = gate_cold ? (pid - in.cold_gate_n_res) : pid;
            out.gate_bias_idx = (uint32_t) (in.enc_up & MOE_CPU_ID_RAW_MASK);
        }
    }
    out.active = true;
    return out;
}

// wip/moe-cpu-overlap B2: pure state-machine mirrors of the device-side fallback flag logic.
// publish_kernel: abort clears; any fault/failed_flag sets fallback_needed iff a delegated lane exists
// (covers n_jobs == 0 publish-time faults such as overflow/mismatch/reentrancy); healthy stays 0.
static inline uint32_t moe_cpu_fallback_publish_flag(
        bool abort_flag,
        bool failed_flag,
        bool fault_event,
        bool has_delegated) noexcept {
    if (abort_flag) {
        return 0u;
    }
    if (failed_flag || fault_event) {
        return has_delegated ? 1u : 0u;
    }
    return 0u;
}

struct moe_cpu_fallback_wait_decision {
    uint32_t fallback_needed = 0u;
    bool     count_fallback  = false;
};

// wait_acc_kernel: healthy (s_ready) stays 0; abort stays 0; otherwise timeout (status 6),
// host invalid request (status 1) and publish fault/overflow with n_jobs == 0 all latch 1 and
// count one gpu fallback for the op. For n_jobs == 0 with failed_flag, publish_kernel's
// fallback_needed word decides (P2-1): op 2 in a faulted captured graph with ZERO delegated lanes
// keeps publish_fallback_flag == 0 and therefore neither triggers fallback nor inflates gpu_fallbacks.
static inline moe_cpu_fallback_wait_decision moe_cpu_fallback_wait_decide(
        bool     abort_flag,
        bool     s_ready,
        uint32_t n_jobs,
        bool     failed_flag,
        bool     publish_fallback_flag) noexcept {
    moe_cpu_fallback_wait_decision d{};
    if (s_ready || abort_flag) {
        return d;
    }
    if (n_jobs > 0u || (failed_flag && publish_fallback_flag)) {
        d.fallback_needed = 1u;
        d.count_fallback  = true;
    }
    return d;
}

// Resolve fused GLU doorbell job IDs from independent up/gate cpu_ids entries.
// Preserves each side's own L2 pool slot when present; falls back to plain raw id when only
// the partner delegated (so up never reads gate's pool slot and vice versa). Returns false
// (fail closed) if both sides are active with disagreeing logical expert IDs.
static inline bool moe_cpu_id_resolve_glu_job(
        int32_t   ue,
        int32_t   ge,
        bool      is_glu,
        int32_t * out_up_id,
        int32_t * out_gate_id) noexcept {
    const int32_t ue_raw = moe_cpu_id_raw_expert(ue);
    const int32_t ge_raw = moe_cpu_id_raw_expert(ge);
    if (ue_raw < 0 && ge_raw < 0) {
        *out_up_id   = -1;
        *out_gate_id = -1;
        return true;
    }
    if (ue_raw >= 0 && ge_raw >= 0 && ue_raw != ge_raw) {
        *out_up_id   = -1;
        *out_gate_id = -1;
        return false;
    }
    *out_up_id   = (ue >= 0) ? ue : ge_raw;
    *out_gate_id = is_glu ? ((ge >= 0) ? ge : ue_raw) : -1;
    return true;
}

// v7-pregate: two-tier admission classification (L3 non-GPU-readable vs L2 GPU-readable cold miss).
enum moe_cpu_pool_pregate_tier : int {
    MOE_CPU_PREGATE_TIER_NONE = 0,
    MOE_CPU_PREGATE_TIER_L2   = 1,
    MOE_CPU_PREGATE_TIER_L3   = 2,
};

static inline const char * moe_cpu_pool_pregate_tier_name(moe_cpu_pool_pregate_tier t) noexcept {
    switch (t) {
        case MOE_CPU_PREGATE_TIER_L3: return "L3";
        case MOE_CPU_PREGATE_TIER_L2: return "L2";
        default:                      return "NONE";
    }
}

struct moe_cpu_pool_pregate_config {
    bool    enabled            = true;    // false when MOE_CPU_PREGATE_DISABLE=1
    int     reserve_cores      = 1;       // cores reserved for OS / foreground tasks
    int     min_idle_cores     = 2;       // minimum idle cores required to admit / stay active
    double  l3_min_mib_per_tok = 16.0;    // L3 non-GPU-readable min cold traffic (MiB/tok)
    double  l3_min_cum_mib     = 2048.0;  // L3 min cumulative cold traffic (2 GiB)
    double  l3_min_gain        = 0.03;    // L3 min net speedup (+3%)
    double  l2_min_mib_per_tok = 64.0;    // L2 GPU-readable PCIe min cold traffic (MiB/tok)
    double  l2_min_cum_mib     = 24576.0; // L2 min cumulative cold traffic (24 GiB)
    double  l2_min_gain        = 0.05;    // L2 min net speedup (+5%, aligned with v6-r3 abba_win_ratio=0.95)
    int     contention_streak     = 2;       // consecutive ~500 ms samples < min_idle_cores before yield
    int64_t sample_interval_ms    = 500;     // OS external CPU sampler cache interval (ms)
    double  l3_excess_trigger_mib = 1024.0;  // L3 Page CUSUM excess energy trigger (1 GiB above baseline)
    double  l2_excess_trigger_mib = 4096.0;  // L2 Page CUSUM excess energy trigger (4 GiB above baseline)
};

struct moe_cpu_pool_pregate_telemetry {
    double  l2_mib_per_tok          = 0.0;   // L2 GPU-readable cold miss traffic (MiB/tok)
    double  l3_mib_per_tok          = 0.0;   // L3 non-GPU-readable miss traffic (MiB/tok)
    double  cum_l2_cold_mib         = 0.0;   // cumulative L2 cold miss traffic (MiB)
    double  cum_l3_cold_mib         = 0.0;   // cumulative L3 miss traffic (MiB)
    int64_t est_decode_tokens       = 0;     // pregate_obs_calls / max(1, n_ovf_tables)
    double  ext_cpu_busy            = 0.0;   // external host CPU busy [0, 1]
    int      total_cores             = 0;     // logical/target host cores (0 => use oracle configured)
    int      configured_pool_threads = 0;     // pool thread ceiling (0 => use oracle configured)
    uint64_t ext_cpu_sample_seq      = 0u;    // monotonic OS sample sequence (>0 enforces monotonic dedup)
    bool     ext_cpu_sampled         = false; // true iff a fresh ~500 ms OS sample arrived for this device
};

// Pure-C++ passive cold-traffic accumulator & snapshot helper (shared by moe-cpu-pool.cu
// and deterministic offline unit tests). Tracks decode-band tokens accurately by real `n_tok`
// and isolates short prefill batches (`n_tok <= 0 || n_tok > max_decode_rows`) so prefill cold
// bytes never leak into subsequent decode samples.
struct moe_cpu_pool_pregate_traffic_state {
    int64_t n_ovf_tables     = 1;
    int64_t max_decode_rows  = 4;
    int64_t obs_calls        = 0;
    int64_t l3_misses        = 0;
    int64_t l2_miss_bytes    = 0;
    int64_t l3_miss_bytes    = 0;
    int64_t recent_obs_calls = 0;
    int64_t recent_l2_bytes  = 0;
    int64_t recent_l3_bytes  = 0;
    int64_t last_l2_milli    = -1;
    int64_t last_l3_milli    = -1;
};

static inline bool moe_cpu_pool_pregate_ntok_in_decode_band(
        int64_t n_tok,
        int64_t max_decode_rows) noexcept {
    const int64_t cap = max_decode_rows > 0 ? max_decode_rows : 4;
    return n_tok >= 1 && n_tok <= cap;
}

static inline bool moe_cpu_pool_pregate_observe_batch(
        moe_cpu_pool_pregate_traffic_state & s,
        int64_t                              n_tok,
        int64_t                              l3_misses,
        int64_t                              l2_miss_bytes,
        int64_t                              l3_miss_bytes) noexcept {
    if (!moe_cpu_pool_pregate_ntok_in_decode_band(n_tok, s.max_decode_rows)) {
        return false;
    }
    s.obs_calls += n_tok;
    if (l3_misses > 0) {
        s.l3_misses += l3_misses;
    }
    if (l2_miss_bytes > 0) {
        s.l2_miss_bytes   += l2_miss_bytes;
        s.recent_l2_bytes += l2_miss_bytes;
    }
    if (l3_miss_bytes > 0) {
        s.l3_miss_bytes   += l3_miss_bytes;
        s.recent_l3_bytes += l3_miss_bytes;
    }
    const int64_t ovf      = s.n_ovf_tables > 0 ? s.n_ovf_tables : 1;
    const int64_t roll_obs = ovf * 64;
    s.recent_obs_calls += n_tok;
    if (s.recent_obs_calls >= roll_obs) {
        constexpr double kInvMiB = 1.0 / (1024.0 * 1024.0);
        const double raw_toks = (double) s.recent_obs_calls / (double) ovf;
        const double toks     = raw_toks > 1.0 ? raw_toks : 1.0;
        const double l2_m     = ((double) s.recent_l2_bytes * kInvMiB) / toks;
        const double l3_m     = ((double) s.recent_l3_bytes * kInvMiB) / toks;
        s.last_l2_milli    = (int64_t) (l2_m * 1000.0 + 0.5);
        s.last_l3_milli    = (int64_t) (l3_m * 1000.0 + 0.5);
        s.recent_obs_calls = 0;
        s.recent_l2_bytes  = 0;
        s.recent_l3_bytes  = 0;
    }
    return true;
}

static inline void moe_cpu_pool_pregate_snapshot(
        const moe_cpu_pool_pregate_traffic_state & s,
        double &                                   l2_mib_per_tok_out,
        double &                                   l3_mib_per_tok_out,
        double &                                   cum_l2_mib_out,
        double &                                   cum_l3_mib_out,
        int64_t &                                  est_tokens_out) noexcept {
    constexpr double kInvMiB = 1.0 / (1024.0 * 1024.0);
    const int64_t ovf = s.n_ovf_tables > 0 ? s.n_ovf_tables : 1;
    cum_l2_mib_out = (double) s.l2_miss_bytes * kInvMiB;
    cum_l3_mib_out = (double) s.l3_miss_bytes * kInvMiB;
    est_tokens_out = s.obs_calls / ovf;
    if (s.recent_obs_calls >= ovf * 32) {
        const double r_tok = (double) s.recent_obs_calls / (double) ovf;
        l2_mib_per_tok_out = ((double) s.recent_l2_bytes * kInvMiB) / r_tok;
        l3_mib_per_tok_out = ((double) s.recent_l3_bytes * kInvMiB) / r_tok;
    } else if (s.last_l2_milli >= 0 && s.last_l3_milli >= 0) {
        l2_mib_per_tok_out = (double) s.last_l2_milli * 1e-3;
        l3_mib_per_tok_out = (double) s.last_l3_milli * 1e-3;
    } else {
        const double raw_t = (double) s.obs_calls / (double) ovf;
        const double eff_t = raw_t > 1.0 ? raw_t : 1.0;
        l2_mib_per_tok_out = cum_l2_mib_out / eff_t;
        l3_mib_per_tok_out = cum_l3_mib_out / eff_t;
    }
}

// Optional injectable external CPU busy sampler callback for deterministic offline unit tests.
// Returns external host CPU busy fraction in [0.0, 1.0]. When `is_new_sample_out != nullptr`,
// sets it to true iff a fresh ~500 ms sample was produced (false on cached returns).
using moe_cpu_ext_cpu_sampler_fn = double (*)(int64_t now_ns, bool * is_new_sample_out, void * user_data) noexcept;

static inline double moe_cpu_pool_compute_ext_cpu_busy(
        uint64_t d_sys_busy,
        uint64_t d_sys_total,
        uint64_t d_proc_busy) noexcept {
    if (d_sys_total == 0u || d_sys_busy <= d_proc_busy) {
        return 0.0;
    }
    const double v = (double) (d_sys_busy - d_proc_busy) / (double) d_sys_total;
    if (!(v >= 0.0)) {
        return 0.0;
    }
    return v > 1.0 ? 1.0 : v;
}

// On Windows, GetSystemTimes `kernel` INCLUDES `idle`.
static inline double moe_cpu_pool_compute_win32_ext_cpu(
        uint64_t d_idle,
        uint64_t d_kernel,
        uint64_t d_user,
        uint64_t d_proc_kernel,
        uint64_t d_proc_user) noexcept {
    const uint64_t d_sys_busy  = (d_kernel >= d_idle ? (d_kernel - d_idle) : 0u) + d_user;
    const uint64_t d_sys_total = d_kernel + d_user;
    const uint64_t d_proc_busy = d_proc_kernel + d_proc_user;
    return moe_cpu_pool_compute_ext_cpu_busy(d_sys_busy, d_sys_total, d_proc_busy);
}

// Compute dynamic idle-core budget:
//   avail = floor(total_cores * (1.0 - ext_cpu_busy)) - reserve_cores, clamped to [0, configured_pool_threads].
static inline int moe_cpu_pool_compute_avail_idle_cores(
        int    total_cores,
        double ext_cpu_busy,
        int    reserve_cores,
        int    configured_pool_threads) noexcept {
    if (total_cores <= 0 || configured_pool_threads <= 0) {
        return 0;
    }
    const double busy = (ext_cpu_busy >= 0.0) ? (ext_cpu_busy > 1.0 ? 1.0 : ext_cpu_busy) : 0.0;
    const int free_cores = (int) std::floor((double) total_cores * (1.0 - busy) + 1e-9);
    const int reserve    = reserve_cores > 0 ? reserve_cores : 0;
    const int after_res  = free_cores - reserve;
    if (after_res <= 0) {
        return 0;
    }
    return after_res > configured_pool_threads ? configured_pool_threads : after_res;
}

struct moe_cpu_pool_config {
    moe_cpu_pool_mode mode               = MOE_CPU_POOL_OFF;
    int               threads            = 1;      // effective worker threads (default min(max_auto, max(1, cores - 1)))
    bool              threads_explicit   = false;
    double            explicit_pcie_frac = -1.0;   // [0.0, 1.0] when pcie_frac_explicit == true
    bool              pcie_frac_explicit = false;
    int64_t           min_commit_mib     = 2048;   // pageable-RAM commit headroom floor (2 GiB)
    bool              l2_only            = true;   // MOE_CPU_MISS_POOL_L2_ONLY (default ON: avoid NVMe page faults)
    bool              devremap           = true;   // MOE_CPU_MISS_POOL_DEVREMAP (default ON: GPU devremap L2-miss split)
    bool              low_prio           = true;   // MOE_CPU_POOL_LOW_PRIO (default ON: below-normal worker priority)
    bool              pregate_disable    = false;  // MOE_CPU_PREGATE_DISABLE (default 0: pre-gate ON in AUTO mode)
    moe_cpu_pool_pregate_config pregate{};
    moe_cpu_pool_inject_fault inject_fault = MOE_CPU_INJECT_NONE; // MOE_CPU_MISS_POOL_INJECT_FAULT (diagnostic, default OFF)
    // v8 L3 In-Place & Compute-Overlap Async Promotion knobs (inert when mode == MOE_CPU_POOL_OFF).
    bool              v8_l3_inplace                = true;   // MOE_CPU_V8_L3_INPLACE (default 1)
    bool              v8_promote                   = true;   // MOE_CPU_V8_PROMOTE (default 1)
    double            v8_promote_max_gbps          = 8.0;    // MOE_V8_PROMOTE_MAX_GBPS (default 8.0)
    int               v8_promote_max_exp_per_tok   = 4;      // MOE_V8_PROMOTE_MAX_EXPERTS_PER_TOK (default 4)
    double            pregate_v8_l3_min_mib_per_tok = 8.0;   // MOE_CPU_PREGATE_V8_L3_MIN_MIB_PER_TOK (default 8.0)
    double            pregate_v8_l3_excess_mib      = 512.0; // MOE_CPU_PREGATE_V8_L3_EXCESS_MIB (default 512.0)
};

struct moe_cpu_pool_thresholds {
    double dormant_residency_frac = 0.99;   // dormant when VRAM residency >= 99%
    double dormant_hit_rate       = 0.99;   // dormant when runtime L1 hit rate >= 99%
    int64_t min_hit_samples       = 1000;   // minimum accesses before runtime hit-rate dormancy
    double fast_link_gbs          = 20.0;   // PCIe 4/5 fast-link threshold
    double dma_off_link_gbs       = 10.0;   // minimum link speed to consider DMA-only jump
    double fast_link_ratio        = 0.80;   // jump to pcie_frac=1.0 when link >= ratio * cpu_gbs
    double share_floor            = 0.10;   // lower clamp for hybrid PCIe share
    double share_ceiling          = 0.95;   // upper clamp for hybrid PCIe share
    int    batch_dma_max_rows     = 4;      // never drop CPU on wide batches
};

struct moe_cpu_pool_activation_input {
    moe_cpu_pool_config     cfg{};
    int                     n_overflow_tables = 0;      // non-identity tables (slots < n_experts)
    double                  vram_residency_frac = 1.0;  // total_slots / total_experts in [0.0, 1.0]
    double                  runtime_hit_rate    = 1.0;  // observed L1 hit rate in [0.0, 1.0]
    int64_t                 runtime_accesses    = 0;    // total L1 accesses observed
    double                  link_gbs            = 0.0;  // measured H2D link bandwidth (GB/s; 0 = unprobed)
    double                  cpu_bench_gbs       = 0.0;  // measured startup CPU micro-bench GB/s (0 = unmeasured)
    int64_t                 commit_headroom_bytes = -1; // OS available pageable commit bytes (-1 = unknown)
    bool                    discrete_gpu        = true; // false on unified APU / GTT arena
    bool                    gtt_arena           = false;
    moe_cpu_qtype           qtype               = MOE_CPU_QTYPE_Q4_K;
    int                     active_devices      = 1;    // concurrently armed GPUs sharing host CPU pool
    int                     lockstep_devs       = 1;    // GPUs executing the same layer/host table in lockstep (>1 for tensor split)
    moe_cpu_pool_thresholds thr{};
};

struct moe_cpu_pool_activation_plan {
    bool         dormant          = true;
    bool         enabled          = false;
    bool         self_calibrate   = false;
    double       initial_pcie_frac = 1.0;
    int          worker_threads   = 0;
    const char * reason           = "dormant";
};

static inline void moe_cpu_pool_trim_span(
        const char *  s,
        const char ** out_beg,
        size_t *      out_len) noexcept {
    if (s == nullptr) {
        *out_beg = nullptr;
        *out_len = 0;
        return;
    }
    const char * beg = s;
    while (*beg != '\0' && std::isspace((unsigned char) *beg)) {
        ++beg;
    }
    const char * end = beg + std::strlen(beg);
    while (end > beg && std::isspace((unsigned char) end[-1])) {
        --end;
    }
    *out_beg = beg;
    *out_len = (size_t) (end - beg);
}

static inline bool moe_cpu_pool_ieq_n(const char * a, size_t a_len, const char * b) noexcept {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    size_t i = 0;
    while (i < a_len && b[i] != '\0') {
        if (std::tolower((unsigned char) a[i]) != std::tolower((unsigned char) b[i])) {
            return false;
        }
        ++i;
    }
    return i == a_len && b[i] == '\0';
}

static inline bool moe_cpu_pool_ieq(const char * a, const char * b) noexcept {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    return moe_cpu_pool_ieq_n(a, std::strlen(a), b);
}

static inline moe_cpu_pool_inject_fault moe_cpu_pool_parse_inject_fault(const char * env) noexcept {
    if (env == nullptr) {
        return MOE_CPU_INJECT_NONE;
    }
    const char * s = nullptr;
    size_t       n = 0;
    moe_cpu_pool_trim_span(env, &s, &n);
    if (n == 0 || moe_cpu_pool_ieq_n(s, n, "0") || moe_cpu_pool_ieq_n(s, n, "none") ||
        moe_cpu_pool_ieq_n(s, n, "off") || moe_cpu_pool_ieq_n(s, n, "false") || moe_cpu_pool_ieq_n(s, n, "no")) {
        return MOE_CPU_INJECT_NONE;
    }
    if (moe_cpu_pool_ieq_n(s, n, "timeout")) {
        return MOE_CPU_INJECT_TIMEOUT;
    }
    if (moe_cpu_pool_ieq_n(s, n, "invalid")) {
        return MOE_CPU_INJECT_INVALID;
    }
    if (moe_cpu_pool_ieq_n(s, n, "overflow")) {
        return MOE_CPU_INJECT_OVERFLOW;
    }
    return MOE_CPU_INJECT_NONE;
}

static inline double moe_cpu_pool_clamp01(double v) noexcept {
    if (!(v >= 0.0)) {
        return 0.0;
    }
    return v > 1.0 ? 1.0 : v;
}

static inline bool moe_cpu_pool_qtype_supported(moe_cpu_qtype qt) noexcept {
    return qt == MOE_CPU_QTYPE_Q4_K || qt == MOE_CPU_QTYPE_Q6_K || qt == MOE_CPU_QTYPE_Q8_0 ||
           qt == MOE_CPU_QTYPE_IQ3_S || qt == MOE_CPU_QTYPE_IQ2_S;
}

// Default thread count policy: max(1, cores - 1), capped at 12 in auto mode so hybrid/high-core
// hosts leave headroom for llama-server, HIP submission, and MTP draft (explicit env overrides up to 256).
static inline int moe_cpu_pool_default_threads(int detected_cores, int max_auto = 12) noexcept {
    if (detected_cores <= 1) {
        return 1;
    }
    int t = detected_cores - 1;
    if (max_auto > 0 && t > max_auto) {
        t = max_auto;
    }
    return t < 1 ? 1 : t;
}

static inline moe_cpu_pool_config moe_cpu_pool_parse_config(
        const char * env_enable,
        const char * env_pcie_frac,
        const char * env_threads,
        const char * env_min_commit_mib,
        int          detected_cores,
        const char * env_l2_only = nullptr,
        const char * env_devremap = nullptr,
        const char * env_inject_fault = nullptr) noexcept {
    moe_cpu_pool_config cfg{};
    cfg.mode     = MOE_CPU_POOL_OFF;
    cfg.threads  = moe_cpu_pool_default_threads(detected_cores);
    cfg.l2_only  = true;
    cfg.devremap = true;
    cfg.inject_fault = moe_cpu_pool_parse_inject_fault(env_inject_fault);

    if (env_enable != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_enable, &s, &n);
        if (moe_cpu_pool_ieq_n(s, n, "auto") || moe_cpu_pool_ieq_n(s, n, "default")) {
            cfg.mode = MOE_CPU_POOL_AUTO;
        } else if (moe_cpu_pool_ieq_n(s, n, "0") || moe_cpu_pool_ieq_n(s, n, "off") ||
                   moe_cpu_pool_ieq_n(s, n, "false") || moe_cpu_pool_ieq_n(s, n, "no")) {
            cfg.mode = MOE_CPU_POOL_OFF;
        } else if (moe_cpu_pool_ieq_n(s, n, "1") || moe_cpu_pool_ieq_n(s, n, "on") ||
                   moe_cpu_pool_ieq_n(s, n, "true") || moe_cpu_pool_ieq_n(s, n, "yes")) {
            cfg.mode = MOE_CPU_POOL_FORCE;
        } else {
            char * end = nullptr;
            const long v = std::strtol(s, &end, 10);
            if (end == s + n) {
                cfg.mode = (v <= 0) ? MOE_CPU_POOL_OFF : MOE_CPU_POOL_FORCE;
            }
        }
    }

    if (env_threads != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_threads, &s, &n);
        if (n > 0) {
            char * end = nullptr;
            const long v = std::strtol(s, &end, 10);
            if (end == s + n && v >= 1) {
                cfg.threads          = (int) (v > 256 ? 256 : v);
                cfg.threads_explicit = true;
            }
        }
    }

    if (env_pcie_frac != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_pcie_frac, &s, &n);
        if (n > 0 && !moe_cpu_pool_ieq_n(s, n, "auto")) {
            char * end = nullptr;
            const double v = std::strtod(s, &end);
            if (end == s + n && std::isfinite(v)) {
                cfg.explicit_pcie_frac = moe_cpu_pool_clamp01(v);
                cfg.pcie_frac_explicit = true;
            }
        }
    }

    if (env_min_commit_mib != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_min_commit_mib, &s, &n);
        if (n > 0) {
            char * end = nullptr;
            const long long v = std::strtoll(s, &end, 10);
            if (end == s + n && v >= 0) {
                cfg.min_commit_mib = (int64_t) v;
            }
        }
    }

    if (env_l2_only != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_l2_only, &s, &n);
        if (n > 0) {
            if (moe_cpu_pool_ieq_n(s, n, "0") || moe_cpu_pool_ieq_n(s, n, "off") ||
                moe_cpu_pool_ieq_n(s, n, "false") || moe_cpu_pool_ieq_n(s, n, "no")) {
                cfg.l2_only = false;
            } else if (moe_cpu_pool_ieq_n(s, n, "1") || moe_cpu_pool_ieq_n(s, n, "on") ||
                       moe_cpu_pool_ieq_n(s, n, "true") || moe_cpu_pool_ieq_n(s, n, "yes")) {
                cfg.l2_only = true;
            } else {
                char * end = nullptr;
                const long v = std::strtol(s, &end, 10);
                if (end == s + n) {
                    cfg.l2_only = (v > 0);
                }
            }
        }
    }

    if (env_devremap != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_devremap, &s, &n);
        if (n > 0) {
            if (moe_cpu_pool_ieq_n(s, n, "0") || moe_cpu_pool_ieq_n(s, n, "off") ||
                moe_cpu_pool_ieq_n(s, n, "false") || moe_cpu_pool_ieq_n(s, n, "no")) {
                cfg.devremap = false;
            } else if (moe_cpu_pool_ieq_n(s, n, "1") || moe_cpu_pool_ieq_n(s, n, "on") ||
                       moe_cpu_pool_ieq_n(s, n, "true") || moe_cpu_pool_ieq_n(s, n, "yes")) {
                cfg.devremap = true;
            } else {
                char * end = nullptr;
                const long v = std::strtol(s, &end, 10);
                if (end == s + n) {
                    cfg.devremap = (v > 0);
                }
            }
        }
    }

    return cfg;
}

static inline bool moe_cpu_pool_parse_v8_env_bool(const char * env, bool fallback) noexcept {
    if (env == nullptr) {
        return fallback;
    }
    const char * s = nullptr;
    size_t       n = 0;
    moe_cpu_pool_trim_span(env, &s, &n);
    if (n == 0) {
        return fallback;
    }
    if (moe_cpu_pool_ieq_n(s, n, "0") || moe_cpu_pool_ieq_n(s, n, "off") ||
        moe_cpu_pool_ieq_n(s, n, "false") || moe_cpu_pool_ieq_n(s, n, "no")) {
        return false;
    }
    if (moe_cpu_pool_ieq_n(s, n, "1") || moe_cpu_pool_ieq_n(s, n, "on") ||
        moe_cpu_pool_ieq_n(s, n, "true") || moe_cpu_pool_ieq_n(s, n, "yes")) {
        return true;
    }
    char * end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s + n) {
        return v > 0;
    }
    return fallback;
}

static inline double moe_cpu_pool_parse_v8_env_double_pos(const char * env, double fallback, double min_v, double max_v) noexcept {
    if (env == nullptr) {
        return fallback;
    }
    const char * s = nullptr;
    size_t       n = 0;
    moe_cpu_pool_trim_span(env, &s, &n);
    if (n == 0) {
        return fallback;
    }
    char * end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s + n && std::isfinite(v)) {
        if (v < min_v) {
            return min_v;
        }
        if (v > max_v) {
            return max_v;
        }
        return v;
    }
    return fallback;
}

static inline void moe_cpu_pool_parse_v8_config(
        moe_cpu_pool_config & cfg,
        const char *          env_v8_l3_inplace,
        const char *          env_v8_promote,
        const char *          env_v8_promote_max_gbps,
        const char *          env_v8_promote_max_exp_per_tok,
        const char *          env_pregate_v8_l3_min_mib_per_tok,
        const char *          env_pregate_v8_l3_excess_mib) noexcept {
    cfg.v8_l3_inplace  = moe_cpu_pool_parse_v8_env_bool(env_v8_l3_inplace, cfg.v8_l3_inplace);
    cfg.v8_promote     = moe_cpu_pool_parse_v8_env_bool(env_v8_promote, cfg.v8_promote);
    cfg.v8_promote_max_gbps = moe_cpu_pool_parse_v8_env_double_pos(
        env_v8_promote_max_gbps, cfg.v8_promote_max_gbps, 0.0, 256.0);
    if (env_v8_promote_max_exp_per_tok != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_v8_promote_max_exp_per_tok, &s, &n);
        if (n > 0) {
            char * end = nullptr;
            const long v = std::strtol(s, &end, 10);
            if (end == s + n && v >= 0) {
                cfg.v8_promote_max_exp_per_tok = (int) (v > 64 ? 64 : v);
            }
        }
    }
    cfg.pregate_v8_l3_min_mib_per_tok = moe_cpu_pool_parse_v8_env_double_pos(
        env_pregate_v8_l3_min_mib_per_tok, cfg.pregate_v8_l3_min_mib_per_tok, 0.0, 65536.0);
    cfg.pregate_v8_l3_excess_mib = moe_cpu_pool_parse_v8_env_double_pos(
        env_pregate_v8_l3_excess_mib, cfg.pregate_v8_l3_excess_mib, 0.0, 1048576.0);
}

static inline double moe_cpu_pool_parse_env_double01(const char * env, double fallback) noexcept {
    if (env == nullptr) {
        return fallback;
    }
    const char * s = nullptr;
    size_t       n = 0;
    moe_cpu_pool_trim_span(env, &s, &n);
    if (n == 0) {
        return fallback;
    }
    char * end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s + n && std::isfinite(v)) {
        return moe_cpu_pool_clamp01(v);
    }
    return fallback;
}

static inline int64_t moe_cpu_pool_parse_env_i64_nonneg(const char * env, int64_t fallback) noexcept {
    if (env == nullptr) {
        return fallback;
    }
    const char * s = nullptr;
    size_t       n = 0;
    moe_cpu_pool_trim_span(env, &s, &n);
    if (n == 0) {
        return fallback;
    }
    char * end = nullptr;
    const long long v = std::strtoll(s, &end, 10);
    if (end == s + n && v >= 0) {
        return (int64_t) v;
    }
    return fallback;
}

static inline bool moe_cpu_pool_parse_env_bool(const char * env, bool fallback) noexcept {
    if (env == nullptr) {
        return fallback;
    }
    const char * s = nullptr;
    size_t       n = 0;
    moe_cpu_pool_trim_span(env, &s, &n);
    if (n == 0) {
        return fallback;
    }
    if (moe_cpu_pool_ieq_n(s, n, "0") || moe_cpu_pool_ieq_n(s, n, "off") ||
        moe_cpu_pool_ieq_n(s, n, "false") || moe_cpu_pool_ieq_n(s, n, "no")) {
        return false;
    }
    if (moe_cpu_pool_ieq_n(s, n, "1") || moe_cpu_pool_ieq_n(s, n, "on") ||
        moe_cpu_pool_ieq_n(s, n, "true") || moe_cpu_pool_ieq_n(s, n, "yes")) {
        return true;
    }
    char * end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s + n) {
        return v > 0;
    }
    return fallback;
}

static inline double moe_cpu_pool_parse_env_double_nonneg(const char * env, double fallback) noexcept {
    if (env == nullptr) {
        return fallback;
    }
    const char * s = nullptr;
    size_t       n = 0;
    moe_cpu_pool_trim_span(env, &s, &n);
    if (n == 0) {
        return fallback;
    }
    char * end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s + n && std::isfinite(v) && v >= 0.0) {
        return v;
    }
    return fallback;
}

static inline moe_cpu_pool_pregate_config moe_cpu_pool_parse_pregate_config(
        const char * env_disable,
        const char * env_reserve_cores,
        const char * env_min_idle_cores,
        const char * env_l3_min_mib_per_tok,
        const char * env_l3_min_cum_mib,
        const char * env_l3_min_gain,
        const char * env_l2_min_mib_per_tok,
        const char * env_l2_min_cum_mib,
        const char * env_l2_min_gain,
        const char * env_l3_excess_mib = nullptr,
        const char * env_l2_excess_mib = nullptr) noexcept {
    moe_cpu_pool_pregate_config p{};
    const bool disabled = moe_cpu_pool_parse_env_bool(env_disable, false);
    p.enabled               = !disabled;
    const int64_t rc        = moe_cpu_pool_parse_env_i64_nonneg(env_reserve_cores, (int64_t) p.reserve_cores);
    p.reserve_cores         = (int) (rc > 256 ? 256 : rc);
    const int64_t mc        = moe_cpu_pool_parse_env_i64_nonneg(env_min_idle_cores, (int64_t) p.min_idle_cores);
    p.min_idle_cores        = (int) (mc < 1 ? 1 : (mc > 256 ? 256 : mc));
    p.l3_min_mib_per_tok    = moe_cpu_pool_parse_env_double_nonneg(env_l3_min_mib_per_tok, p.l3_min_mib_per_tok);
    p.l3_min_cum_mib        = moe_cpu_pool_parse_env_double_nonneg(env_l3_min_cum_mib, p.l3_min_cum_mib);
    p.l3_min_gain           = moe_cpu_pool_parse_env_double01(env_l3_min_gain, p.l3_min_gain);
    p.l2_min_mib_per_tok    = moe_cpu_pool_parse_env_double_nonneg(env_l2_min_mib_per_tok, p.l2_min_mib_per_tok);
    p.l2_min_cum_mib        = moe_cpu_pool_parse_env_double_nonneg(env_l2_min_cum_mib, p.l2_min_cum_mib);
    p.l2_min_gain           = moe_cpu_pool_parse_env_double01(env_l2_min_gain, p.l2_min_gain);
    p.l3_excess_trigger_mib = moe_cpu_pool_parse_env_double_nonneg(env_l3_excess_mib, p.l3_excess_trigger_mib);
    p.l2_excess_trigger_mib = moe_cpu_pool_parse_env_double_nonneg(env_l2_excess_mib, p.l2_excess_trigger_mib);
    return p;
}

// Share formula matching Strata's calibrated pcie_share_for(link, cpu_gbs):
// k(R) = 1.85 at R >= 30 GB/s (strong pool competing for DRAM BW), falling linearly to 0.8 at R <= 12 GB/s.
static inline double moe_cpu_pool_k_factor(double cpu_gbs) noexcept {
    if (cpu_gbs >= 30.0) {
        return 1.85;
    }
    if (cpu_gbs <= 12.0) {
        return 0.80;
    }
    return 0.80 + (cpu_gbs - 12.0) / 18.0 * (1.85 - 0.80);
}

static inline double moe_cpu_pool_pcie_share(
        double link_gbs,
        double cpu_gbs,
        double floor_v   = 0.10,
        double ceiling_v = 0.95) noexcept {
    if (!(link_gbs > 0.0)) {
        return 0.0;
    }
    if (!(cpu_gbs > 0.0)) {
        return 1.0;
    }
    const double raw     = link_gbs / (link_gbs + moe_cpu_pool_k_factor(cpu_gbs) * cpu_gbs);
    const double rounded = std::round(raw * 20.0) / 20.0;
    if (rounded < floor_v) {
        return floor_v;
    }
    if (rounded > ceiling_v) {
        return ceiling_v;
    }
    return rounded;
}

static inline double moe_cpu_pool_effective_startup_gbs(
        double cpu_bench_gbs,
        int    worker_threads,
        int    active_devices) noexcept {
    const int threads = worker_threads > 0 ? worker_threads : 1;
    const int devs    = active_devices > 1 ? active_devices : 1;
    const double r_single = (cpu_bench_gbs > 0.0)
        ? cpu_bench_gbs
        : std::min(65.0, std::max(4.0, 3.5 * (double) threads));
    return r_single / (double) devs;
}

static inline moe_cpu_pool_activation_plan moe_cpu_pool_plan_activation(
        const moe_cpu_pool_activation_input & in) noexcept {
    moe_cpu_pool_activation_plan p{};

    // 1. Default OFF (unset) and the explicit kill switch MOE_CPU_MISS_POOL=0
    if (in.cfg.mode == MOE_CPU_POOL_OFF) {
        p.dormant           = true;
        p.enabled           = false;
        p.self_calibrate    = false;
        p.initial_pcie_frac = 1.0;
        p.worker_threads    = 0;
        p.reason            = "MOE_CPU_MISS_POOL off (default / kill switch)";
        return p;
    }

    // 2. Unified/GTT arena or non-discrete GPU: host and device share memory already.
    if (!in.discrete_gpu || in.gtt_arena) {
        p.dormant           = true;
        p.enabled           = false;
        p.self_calibrate    = false;
        p.initial_pcie_frac = 1.0;
        p.worker_threads    = 0;
        p.reason            = "unified/GTT arena (dormant)";
        return p;
    }

    // 3. Unsupported quant type (supports Q4_K, Q6_K, Q8_0, IQ3_S, IQ2_S).
    if (!moe_cpu_pool_qtype_supported(in.qtype)) {
        p.dormant           = true;
        p.enabled           = false;
        p.self_calibrate    = false;
        p.initial_pcie_frac = 1.0;
        p.worker_threads    = 0;
        p.reason            = "unsupported quant type (fall through to L2/PCIe)";
        return p;
    }

    // 4. Zero-overhead dormant path on 100%-VRAM / no overflow tables / >= 99% residency.
    const double res_frac = moe_cpu_pool_clamp01(in.vram_residency_frac);
    if (in.n_overflow_tables <= 0 || res_frac >= in.thr.dormant_residency_frac) {
        p.dormant           = true;
        p.enabled           = false;
        p.self_calibrate    = false;
        p.initial_pcie_frac = 1.0;
        p.worker_threads    = 0;
        p.reason            = "all-resident/no-overflow (dormant, 0 overhead)";
        return p;
    }

    // 5. Runtime hit-rate dormancy in AUTO mode (>= 99% hit rate once warm).
    if (in.cfg.mode == MOE_CPU_POOL_AUTO &&
        in.runtime_accesses >= in.thr.min_hit_samples &&
        in.runtime_hit_rate >= in.thr.dormant_hit_rate) {
        p.dormant           = true;
        p.enabled           = false;
        p.self_calibrate    = false;
        p.initial_pcie_frac = 1.0;
        p.worker_threads    = 0;
        p.reason            = "runtime hit_rate >= 99% (dormant)";
        return p;
    }

    // 6. Bounded pageable-RAM commit headroom guard (prevents Windows pagefile thrash).
    const int64_t min_commit_bytes = in.cfg.min_commit_mib > 0 ? (in.cfg.min_commit_mib << 20) : 0;
    if (in.commit_headroom_bytes >= 0 && min_commit_bytes > 0 &&
        in.commit_headroom_bytes < min_commit_bytes) {
        p.dormant           = true;
        p.enabled           = false;
        p.self_calibrate    = false;
        p.initial_pcie_frac = 1.0;
        p.worker_threads    = 0;
        p.reason            = "low pageable commit headroom (dormant)";
        return p;
    }

    // Active overflow plan.
    p.dormant        = false;
    p.worker_threads = in.cfg.threads > 0 ? in.cfg.threads : 1;

    if (in.cfg.pcie_frac_explicit) {
        p.initial_pcie_frac = moe_cpu_pool_clamp01(in.cfg.explicit_pcie_frac);
        p.enabled           = p.initial_pcie_frac < 1.0;
        p.self_calibrate    = false;
        p.reason            = p.enabled ? "explicit MOE_CPU_MISS_POOL_PCIE_FRAC"
                                        : "explicit pcie_frac=1.0 (PCIe-only)";
        if (!p.enabled) {
            p.dormant        = true;
            p.worker_threads = 0;
        }
        return p;
    }

    p.enabled        = true;
    p.self_calibrate = true;
    if (in.link_gbs > 0.0) {
        const double r_est = moe_cpu_pool_effective_startup_gbs(
                in.cpu_bench_gbs, p.worker_threads, in.active_devices);
        p.initial_pcie_frac = moe_cpu_pool_pcie_share(
                in.link_gbs, r_est, in.thr.share_floor, in.thr.share_ceiling);
    } else {
        p.initial_pcie_frac = 0.25;
    }
    p.reason = (in.cfg.mode == MOE_CPU_POOL_FORCE) ? "MOE_CPU_MISS_POOL=1 (forced overflow)"
                                                   : "auto overflow active";
    return p;
}

// Dynamic online pcie_frac calibrator (per-device, reset on moe_cache_forget_all).
class moe_cpu_pool_calibrator {
public:
    void configure(const moe_cpu_pool_activation_plan & plan,
                   double                               link_gbs,
                   bool                                 force_cpu_on,
                   moe_cpu_pool_thresholds              thr = {}) noexcept {
        dormant_        = plan.dormant;
        enabled_        = plan.enabled;
        calib_on_       = plan.self_calibrate;
        force_cpu_on_   = force_cpu_on;
        link_gbs_       = link_gbs > 0.0 ? link_gbs : 0.0;
        cur_pcie_frac_  = moe_cpu_pool_clamp01(plan.initial_pcie_frac);
        thr_            = thr;
        acc_us_         = 0.0;
        acc_bytes_      = 0.0;
        acc_jobs_       = 0;
        acc_rows_       = 0;
        acc_windows_    = 0;
        updates_        = 0;
        last_cpu_gbs_   = 0.0;
        dma_won_        = false;
    }

    void reset() noexcept {
        dormant_        = true;
        enabled_        = false;
        calib_on_       = false;
        force_cpu_on_   = false;
        link_gbs_       = 0.0;
        cur_pcie_frac_  = 1.0;
        acc_us_         = 0.0;
        acc_bytes_      = 0.0;
        acc_jobs_       = 0;
        acc_rows_       = 0;
        acc_windows_    = 0;
        updates_        = 0;
        last_cpu_gbs_   = 0.0;
        dma_won_        = false;
    }

    void force_share(double pcie_frac) noexcept {
        calib_on_      = false;
        cur_pcie_frac_ = moe_cpu_pool_clamp01(pcie_frac);
        if (cur_pcie_frac_ >= 1.0) {
            enabled_ = false;
        }
    }

    void set_link_gbs(double gbs) noexcept {
        if (gbs > 0.0) {
            link_gbs_ = gbs;
        }
    }

    bool   dormant()           const noexcept { return dormant_; }
    bool   enabled()           const noexcept { return enabled_; }
    bool   calibrating()       const noexcept { return calib_on_; }
    bool   dma_won()           const noexcept { return dma_won_; }
    double current_pcie_frac() const noexcept { return cur_pcie_frac_; }
    double last_cpu_gbs()      const noexcept { return last_cpu_gbs_; }
    double link_gbs()          const noexcept { return link_gbs_; }
    int    updates()           const noexcept { return updates_; }

    // Record one completed CPU-miss batch (elapsed microseconds, expert weight bytes read, job count, n_tok).
    // Returns updated pcie_frac in [0.0, 1.0] if the split changed by >= 0.095 (or DMA won), or -1.0 if unchanged.
    // Prefill windows (active_rows > thr_.batch_dma_max_rows) are strictly excluded so prefill never
    // pollutes decode bandwidth calibration or consumes update budget.
    double observe(double elapsed_us, double expert_bytes, int64_t jobs, int active_rows = 1) noexcept {
        if (!calib_on_ || jobs <= 0 || !(elapsed_us > 0.0) || !(expert_bytes > 0.0)) {
            return -1.0;
        }
        const int eff_rows = active_rows > 0 ? active_rows : 1;
        if (eff_rows > thr_.batch_dma_max_rows) {
            return -1.0;
        }
        acc_us_      += elapsed_us;
        acc_bytes_   += expert_bytes;
        acc_jobs_    += jobs;
        acc_rows_    += eff_rows;
        acc_windows_ += 1;

        const int need_win  = (updates_ == 0) ? 12 : 64;
        const int need_jobs = (updates_ == 0) ? 48 : 256;
        if (acc_windows_ < need_win || acc_jobs_ < need_jobs) {
            return -1.0;
        }

        const double avg_rows    = (double) acc_rows_ / (double) acc_windows_;
        const double raw_cpu_gbs = (acc_bytes_ / (acc_us_ * 1e-6)) / 1e9;
        const double cpu_gbs     = (last_cpu_gbs_ > 0.0)
            ? (0.7 * last_cpu_gbs_ + 0.3 * raw_cpu_gbs)
            : raw_cpu_gbs;
        last_cpu_gbs_ = cpu_gbs;

        acc_us_      = 0.0;
        acc_bytes_   = 0.0;
        acc_jobs_    = 0;
        acc_rows_    = 0;
        acc_windows_ = 0;

        if (!(link_gbs_ > 0.0) || !(cpu_gbs > 0.0)) {
            return -1.0;
        }
        ++updates_;

        const bool link_beats_cpu = (link_gbs_ >= thr_.fast_link_gbs)
            ? (link_gbs_ >= thr_.fast_link_ratio * cpu_gbs && (cpu_gbs < 18.0 || link_gbs_ >= 1.35 * cpu_gbs))
            : (link_gbs_ >= cpu_gbs);
        const bool fast_dma_wins = !force_cpu_on_ &&
                                   link_gbs_ >= thr_.dma_off_link_gbs &&
                                   avg_rows <= (double) thr_.batch_dma_max_rows &&
                                   link_beats_cpu;

        const double prev = cur_pcie_frac_;
        if (fast_dma_wins) {
            cur_pcie_frac_ = 1.0;
            calib_on_      = false;
            dma_won_       = true;
            enabled_       = false;
            return prev < 1.0 ? 1.0 : -1.0;
        }

        const double next_frac = moe_cpu_pool_pcie_share(link_gbs_, cpu_gbs, thr_.share_floor, thr_.share_ceiling);
        if (std::fabs(next_frac - prev) >= 0.095) {
            cur_pcie_frac_ = next_frac;
            return next_frac;
        }
        return -1.0;
    }

private:
    bool                    dormant_       = true;
    bool                    enabled_       = false;
    bool                    calib_on_      = false;
    bool                    force_cpu_on_  = false;
    bool                    dma_won_       = false;
    double                  link_gbs_      = 0.0;
    double                  cur_pcie_frac_ = 1.0;
    double                  last_cpu_gbs_  = 0.0;
    moe_cpu_pool_thresholds thr_{};

    double  acc_us_      = 0.0;
    double  acc_bytes_   = 0.0;
    int64_t acc_jobs_    = 0;
    int64_t acc_rows_    = 0;
    int     acc_windows_ = 0;
    int     updates_     = 0;
};

// Maximum number of CPU-delegated miss jobs that fit inside the < 64 KiB doorbell control page
// for a single op launch.  For gate/up tables that may fuse under #629 mmvq_glu, callers pass
// `for_glu_pair_lane = true`, halving the per-table cap so the disjoint union (gate U up) is
// mathematically guaranteed to fit inside the control page without overflow.
// `shared_x_across_slots` MUST ONLY be true when `nchannels_y == 1` is proven; when `nchannels_y`
// is unknown or > 1 (broadcast MUL_MAT_ID or down projection), callers pass `false` so planner cap
// never exceeds what `moe_cpu_pool_publish_kernel` can copy into `x_buf`.
static inline int moe_cpu_pool_max_jobs_for_shape(
        int64_t ncols_x,
        int64_t nrows_x,
        int64_t n_tok,
        bool    shared_x_across_slots,
        bool    for_glu_pair_lane,
        bool    gpu_glu_multiwave      = false,
        bool    rdna4_extended_out_buf = false) noexcept {
    if (ncols_x <= 0 || nrows_x <= 0 || n_tok <= 0 || (ncols_x % MOE_CPU_POOL_QK8_1) != 0) {
        return 0;
    }
    const uint64_t x_row_bytes = (uint64_t) (ncols_x / MOE_CPU_POOL_QK8_1) * MOE_CPU_POOL_Q8_1_BYTES;
    if (x_row_bytes == 0 || x_row_bytes > MOE_CPU_POOL_X_BUF_BYTES) {
        return 0;
    }
    const uint64_t out_cap_floats = rdna4_extended_out_buf
        ? (uint64_t) MOE_CPU_POOL_OUT_BUF_FLOATS
        : (uint64_t) MOE_CPU_POOL_LEGACY_OUT_BUF_FLOATS;
    if ((uint64_t) nrows_x > out_cap_floats) {
        return 0;
    }
    int max_by_out = 0;
    if (gpu_glu_multiwave) {
        // Multi-wave GPU-GLU is strictly RDNA4_V1-only and reuses out_buf across waves;
        // at least 1 job (2 * nrows_x floats) must fit in out_buf, and total jobs remain
        // capped by MOE_CPU_POOL_MAX_JOBS and X-buf.
        if (!rdna4_extended_out_buf || moe_cpu_pool_gpu_glu_wave_cap((uint32_t) nrows_x) == 0u) {
            return 0;
        }
        max_by_out = (int) MOE_CPU_POOL_MAX_JOBS;
    } else {
        max_by_out = (int) (out_cap_floats / (uint64_t) nrows_x);
    }
    int max_by_x   = shared_x_across_slots
        ? (((uint64_t) n_tok * x_row_bytes <= MOE_CPU_POOL_X_BUF_BYTES)
               ? (int) MOE_CPU_POOL_MAX_JOBS
               : (int) (MOE_CPU_POOL_X_BUF_BYTES / x_row_bytes))
        : (int) (MOE_CPU_POOL_X_BUF_BYTES / x_row_bytes);

    int cap = max_by_out < max_by_x ? max_by_out : max_by_x;
    if (cap > (int) MOE_CPU_POOL_MAX_JOBS) {
        cap = (int) MOE_CPU_POOL_MAX_JOBS;
    }
    if (for_glu_pair_lane) {
        cap /= 2;
    }
    return cap;
}

// Fixed-point Q16 conversion for pcie_frac in [0.0, 1.0] -> [0, 65536].
static inline uint32_t moe_cpu_pool_pcie_frac_to_q16(double pcie_frac) noexcept {
    const double clamped = moe_cpu_pool_clamp01(pcie_frac);
    const long long q = std::llround(clamped * 65536.0);
    if (q <= 0) {
        return 0u;
    }
    return q >= 65536 ? 65536u : (uint32_t) q;
}

// Fixed-point target CPU miss count matching moe_cpu_pool_partition_misses(..., ram_only=true)
// and mirrored identically in moe_cache_remap_kernel on device.
static inline int moe_cpu_pool_target_cpu_from_q16(int n_cold, int max_cpu, uint32_t pcie_q16) noexcept {
    if (n_cold <= 0 || max_cpu <= 0 || pcie_q16 >= 65536u) {
        return 0;
    }
    const int cap = n_cold < max_cpu ? n_cold : max_cpu;
    if (pcie_q16 == 0u) {
        return cap;
    }
    int want = (int) (((uint64_t) (65536u - pcie_q16) * (uint64_t) n_cold + 32768u) >> 16);
    if (want == 0) {
        want = 1;
    }
    return want > cap ? cap : want;
}

struct moe_cpu_pool_partition_result {
    int  n_vram_hits    = 0;
    int  n_cpu_misses   = 0;
    int  n_pcie_misses  = 0;
    int  n_neg_ids      = 0;
    bool need_gpu_fill  = false;  // true if an unservable miss lacked both CPU capacity and cold_id
};

// Partition a single table's routing [n_used * n_tok] between GPU (VRAM hit + PCIe cold share)
// and CPU-miss execution:
//   - raw_ids[i] < 0             -> gpu_remap[i] = -1, cpu_ids[i] = -1 (skipped slot)
//   - vram_slots[i] >= 0         -> gpu_remap[i] = vram_slots[i], cpu_ids[i] = -1 (VRAM hit)
//   - miss delegated to CPU      -> gpu_remap[i] = -1, cpu_ids[i] = raw_ids[i]
//   - miss kept on GPU PCIe/L2   -> gpu_remap[i] = cold_ids[i], cpu_ids[i] = -1
//
// Guarantees:
//   - When !cpu_enabled || !type_supported || max_cpu_jobs <= 0 || pcie_frac >= 1.0:
//     n_cpu_misses == 0, every cpu_ids[i] == -1, and gpu_remap is unchanged from legacy L1/L2.
//   - Never double-computes any slot: !(gpu_remap[i] >= 0 && cpu_ids[i] >= 0).
//   - Never silently drops a miss: if a miss cannot go to CPU AND cold_ids[i] < 0, sets need_gpu_fill = true.
static inline moe_cpu_pool_partition_result moe_cpu_pool_partition_misses(
        const int32_t * raw_ids,
        const int32_t * vram_slots,
        const int32_t * cold_ids,
        int             n,
        bool            cpu_enabled,
        moe_cpu_qtype   qtype,
        double          pcie_frac,
        int             max_cpu_jobs,
        int32_t *       gpu_remap_out,
        int32_t *       cpu_ids_out,
        bool            ram_only = false,
        bool            allow_l3 = false) noexcept {
    moe_cpu_pool_partition_result r{};
    if (n <= 0 || raw_ids == nullptr || vram_slots == nullptr ||
        gpu_remap_out == nullptr || cpu_ids_out == nullptr) {
        return r;
    }

    const bool can_cpu_l2 = cpu_enabled && moe_cpu_pool_qtype_supported(qtype) &&
                            max_cpu_jobs > 0 && pcie_frac < 1.0;
    const bool can_cpu_l3 = cpu_enabled && allow_l3 && moe_cpu_pool_qtype_supported(qtype) &&
                            max_cpu_jobs > 0 && pcie_frac < 1.0;
    const bool can_cpu    = can_cpu_l2 || can_cpu_l3;

    // Count eligible misses first to compute the target CPU share cleanly.
    // When ram_only is true and allow_l3 is false, only misses resident in L2/pinned RAM (cold_ids[i] >= 0)
    // are eligible. When allow_l3 is true (v8), non-L2 L3 misses (cold_ids[i] < 0) are also eligible.
    int eligible_misses = 0;
    for (int i = 0; i < n; ++i) {
        if (raw_ids[i] < 0 || vram_slots[i] >= 0) {
            continue;
        }
        if (!ram_only || allow_l3 || (cold_ids != nullptr && cold_ids[i] >= 0)) {
            ++eligible_misses;
        }
    }

    int target_cpu = 0;
    if (can_cpu_l2 && eligible_misses > 0) {
        const double cpu_frac = moe_cpu_pool_clamp01(1.0 - moe_cpu_pool_clamp01(pcie_frac));
        target_cpu = (int) std::llround((double) eligible_misses * cpu_frac);
        if (target_cpu == 0 && cpu_frac > 0.0 && eligible_misses > 0) {
            target_cpu = 1;
        }
        if (target_cpu > max_cpu_jobs) {
            target_cpu = max_cpu_jobs;
        }
    }

    for (int i = 0; i < n; ++i) {
        const int32_t e = raw_ids[i];
        if (e < 0) {
            gpu_remap_out[i] = -1;
            cpu_ids_out[i]   = -1;
            ++r.n_neg_ids;
            continue;
        }
        if (vram_slots[i] >= 0) {
            gpu_remap_out[i] = vram_slots[i];
            cpu_ids_out[i]   = -1;
            ++r.n_vram_hits;
            continue;
        }
        // Miss: provisionally mark as PCIe if cold_id exists, or GPU fill / CPU candidate if not.
        gpu_remap_out[i] = (cold_ids != nullptr && cold_ids[i] >= 0) ? cold_ids[i] : -1;
        cpu_ids_out[i]   = -1;
    }

    if (can_cpu && eligible_misses > 0) {
        if (!ram_only || allow_l3) {
            // Priority 1: misses with no cold_id (L3 in-place when allow_l3, up to max_cpu_jobs).
            for (int i = 0; i < n && r.n_cpu_misses < max_cpu_jobs; ++i) {
                if (raw_ids[i] >= 0 && vram_slots[i] < 0 && gpu_remap_out[i] < 0) {
                    cpu_ids_out[i] = raw_ids[i];
                    ++r.n_cpu_misses;
                }
            }
            // Priority 2: cold-capable L2 misses up to target_cpu.
            if (can_cpu_l2) {
                for (int i = 0; i < n && r.n_cpu_misses < target_cpu; ++i) {
                    if (raw_ids[i] >= 0 && vram_slots[i] < 0 && cpu_ids_out[i] < 0) {
                        gpu_remap_out[i] = -1;
                        cpu_ids_out[i]   = raw_ids[i];
                        ++r.n_cpu_misses;
                    }
                }
            }
        } else {
            // ram_only (non-v8): delegate ONLY cold-capable (L2/pinned RAM) misses up to target_cpu.
            for (int i = 0; i < n && r.n_cpu_misses < target_cpu; ++i) {
                if (raw_ids[i] >= 0 && vram_slots[i] < 0 && gpu_remap_out[i] >= 0 && cpu_ids_out[i] < 0) {
                    gpu_remap_out[i] = -1;
                    cpu_ids_out[i]   = raw_ids[i];
                    ++r.n_cpu_misses;
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        if (raw_ids[i] >= 0 && vram_slots[i] < 0 && cpu_ids_out[i] < 0) {
            if (gpu_remap_out[i] >= 0) {
                ++r.n_pcie_misses;
            } else {
                r.need_gpu_fill = true;
            }
        }
    }

    return r;
}

// Reconcile a #629 fused mmvq_glu (gate + up) pair so GPU and CPU never diverge or double-compute:
// If EITHER up or gate masks slot i to CPU (cpu_ids >= 0), BOTH up_gpu_remap[i] and gate_gpu_remap[i]
// are masked to -1 and pair_cpu_ids[i] receives the raw expert id.
// Returns the total number of pair CPU jobs, or -1 if the union exceeds max_pair_jobs (caller declines
// fusion or falls back cleanly).
static inline int moe_cpu_pool_glu_pair_reconcile(
        const int32_t * up_cpu_ids,
        const int32_t * gate_cpu_ids,
        int32_t *       up_gpu_remap,
        int32_t *       gate_gpu_remap,
        int32_t *       pair_cpu_ids_out,
        int             n,
        int             max_pair_jobs) noexcept {
    if (n <= 0 || up_gpu_remap == nullptr || gate_gpu_remap == nullptr || pair_cpu_ids_out == nullptr) {
        return 0;
    }
    int count = 0;
    for (int i = 0; i < n; ++i) {
        const int32_t ue     = (up_cpu_ids != nullptr) ? up_cpu_ids[i] : -1;
        const int32_t ge     = (gate_cpu_ids != nullptr) ? gate_cpu_ids[i] : -1;
        const int32_t ue_raw = moe_cpu_id_raw_expert(ue);
        const int32_t ge_raw = moe_cpu_id_raw_expert(ge);
        if (ue_raw >= 0 || ge_raw >= 0) {
            if (ue_raw >= 0 && ge_raw >= 0 && ue_raw != ge_raw) {
                return -1;  // corrupted/mismatched routing invariant violation
            }
            const int32_t raw_e = ue_raw >= 0 ? ue_raw : ge_raw;
            up_gpu_remap[i]     = -1;
            gate_gpu_remap[i]   = -1;
            pair_cpu_ids_out[i] = raw_e;
            ++count;
        } else {
            pair_cpu_ids_out[i] = -1;
        }
    }
    if (count > max_pair_jobs) {
        return -1;
    }
    return count;
}

// Pure-C++ runtime dormancy threshold decision (used by moe_cpu_pool_observe_routing_hits
// and host unit tests): returns true iff AUTO mode has accumulated >= min_hit_samples accesses
// with hit rate >= dormant_hit_rate.
static inline bool moe_cpu_pool_should_enter_runtime_dormancy(
        moe_cpu_pool_mode       mode,
        int64_t                 cum_hits,
        int64_t                 cum_accesses,
        moe_cpu_pool_thresholds thr = {}) noexcept {
    if (mode != MOE_CPU_POOL_AUTO || cum_accesses < thr.min_hit_samples || cum_accesses <= 0) {
        return false;
    }
    const double hit_rate = (double) cum_hits / (double) cum_accesses;
    return hit_rate >= thr.dormant_hit_rate;
}

// Pure-C++ partition commit gate: a partitioned CPU-miss plan may ONLY mask GPU slots to -1
// and upload cpu_ids when the device remains active after observing this pass's routing hits,
// has no visible doorbell fault, and has at least one CPU-delegated miss.
static inline bool moe_cpu_pool_should_commit_partition_plan(
        bool device_active_after_observe,
        bool device_faulted,
        int  n_cpu_misses) noexcept {
    return device_active_after_observe && !device_faulted && n_cpu_misses > 0;
}

// =================================================================================================
// Startup Micro CPU Benchmark & End-to-End Wall-Step ABBA Benefit Oracle (Pure C++17)
// =================================================================================================

// Pure-C++17 startup micro CPU benchmark helper (shared by moe-cpu-pool.cu and unit tests).
// Synthesizes an L3-evicting scratch weight buffer (~48 MiB across 4 synthetic tasks) using
// byte pattern 0x24 (0x2424 = normal positive IEEE-754 fp16 ~0.01617, zero NaN/Inf/subnormals in
// Q4_K/Q6_K/Q8_0/IQ3_S/IQ2_S/Q8_1), runs 1 warmup + n_iters timed batches on `pool`, returns
// median measured GB/s, and frees all scratch buffers immediately (zero persistent RAM footprint).
template <typename GemvTaskT, typename WorkerPoolT, typename RowBytesFn>
static inline double moe_cpu_pool_micro_bench_gbs(
        WorkerPoolT &     pool,
        moe_cpu_qtype     qtype,
        int               ncols_x,
        bool              use_avx2,
        RowBytesFn        row_bytes_fn,
        size_t            target_bytes = (size_t) (48u << 20),
        int               n_iters      = 2,
        moe_cpu_q4k_order q4k_order    = MOE_CPU_Q4K_ORDER_DEFAULT,
        moe_cpu_iq_order  iq_order     = MOE_CPU_IQ_ORDER_DEFAULT,
        moe_cpu_q6k_order q6k_order    = MOE_CPU_Q6K_ORDER_DEFAULT,
        moe_cpu_q80_order q80_order    = MOE_CPU_Q80_ORDER_DEFAULT) noexcept {
    if (!moe_cpu_pool_qtype_supported(qtype)) {
        return 0.0;
    }
    int cols = ncols_x;
    if (cols < 256) {
        cols = 2048;
    } else {
        cols = (cols / 256) * 256;
        if (cols < 256) {
            cols = 256;
        } else if (cols > 8192) {
            cols = 8192;
        }
    }
    const size_t row_b = row_bytes_fn(qtype, cols);
    if (row_b == 0) {
        return 0.0;
    }
    constexpr int    kBenchTasks    = 4;
    constexpr size_t kMaxBenchBytes = (size_t) (52u << 20);
    if (target_bytes < (size_t) (1u << 20)) {
        target_bytes = (size_t) (1u << 20);
    } else if (target_bytes > kMaxBenchBytes) {
        target_bytes = kMaxBenchBytes;
    }
    size_t rows_per_task = target_bytes / ((size_t) kBenchTasks * row_b);
    rows_per_task = ((rows_per_task + 63u) / 64u) * 64u;
    const size_t max_rows = (kMaxBenchBytes / ((size_t) kBenchTasks * row_b) / 64u) * 64u;
    if (rows_per_task < 64u) {
        rows_per_task = 64u;
    } else if (max_rows >= 64u && rows_per_task > max_rows) {
        rows_per_task = max_rows;
    }

    const size_t task_bytes  = rows_per_task * row_b;
    const size_t total_bytes = (size_t) kBenchTasks * task_bytes;
    const size_t x_bytes     = (size_t) (cols / (int) MOE_CPU_POOL_QK8_1) * (size_t) MOE_CPU_POOL_Q8_1_BYTES;
    const size_t out_floats  = (size_t) kBenchTasks * rows_per_task;

    uint8_t * w_buf   = new (std::nothrow) uint8_t[total_bytes];
    uint8_t * x_buf   = new (std::nothrow) uint8_t[x_bytes];
    float *   out_buf = new (std::nothrow) float[out_floats];
    if (w_buf == nullptr || x_buf == nullptr || out_buf == nullptr) {
        delete[] w_buf;
        delete[] x_buf;
        delete[] out_buf;
        return 0.0;
    }

    std::memset(w_buf, 0x24, total_bytes);
    std::memset(x_buf, 0x24, x_bytes);
    std::memset(out_buf, 0, out_floats * sizeof(float));

    GemvTaskT tasks[kBenchTasks]{};
    for (int t = 0; t < kBenchTasks; ++t) {
        tasks[t].qtype           = qtype;
        tasks[t].up_base         = w_buf + (size_t) t * task_bytes;
        tasks[t].up_row_stride   = row_b;
        tasks[t].gate_base       = nullptr;
        tasks[t].gate_row_stride = 0;
        tasks[t].x_q8_1          = x_buf;
        tasks[t].out             = out_buf + (size_t) t * rows_per_task;
        tasks[t].ncols_x         = cols;
        tasks[t].nrows_x         = (int) rows_per_task;
        tasks[t].q4k_order       = q4k_order;
        tasks[t].iq_order        = iq_order;
        tasks[t].q6k_order       = q6k_order;
        tasks[t].q80_order       = q80_order;
    }

    const int iters = (n_iters < 1) ? 1 : (n_iters > 7 ? 7 : n_iters);
    double samples[7]{};
    try {
        // 1 warmup batch faults scratch pages into RAM and wakes helper threads.
        pool.run_batch(tasks, kBenchTasks, use_avx2);

        for (int it = 0; it < iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            pool.run_batch(tasks, kBenchTasks, use_avx2);
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            samples[it] = (us > 0.0) ? ((double) total_bytes / (us * 1e3)) : 0.0;
        }
    } catch (...) {
        delete[] w_buf;
        delete[] x_buf;
        delete[] out_buf;
        return 0.0;
    }

    delete[] w_buf;
    delete[] x_buf;
    delete[] out_buf;

    std::sort(samples, samples + iters);
    if ((iters & 1) != 0) {
        return samples[iters / 2];
    }
    return 0.5 * (samples[iters / 2 - 1] + samples[iters / 2]);
}

// Geometry-accurate small-batch / strided startup CPU micro-benchmark for lockstep multi-GPU
// sliced tables: measures actual pool.run_batch dispatch + barrier + strided row bandwidth across
// an L3-evicting working set (>= 48 MiB) using the real (ncols_x, nrows_x, row_stride) geometry.
template <typename GemvTaskT, typename WorkerPoolT, typename RowBytesFn>
static inline double moe_cpu_pool_micro_bench_geometry_gbs(
        WorkerPoolT &     pool,
        moe_cpu_qtype     qtype,
        int               ncols_x,
        int               nrows_x,
        size_t            row_stride,
        bool              use_avx2,
        RowBytesFn        row_bytes_fn,
        int               n_tasks      = 3,
        int               batch_reps   = 16,
        int               n_iters      = 3,
        moe_cpu_q4k_order q4k_order    = MOE_CPU_Q4K_ORDER_DEFAULT,
        moe_cpu_iq_order  iq_order     = MOE_CPU_IQ_ORDER_DEFAULT,
        moe_cpu_q6k_order q6k_order    = MOE_CPU_Q6K_ORDER_DEFAULT,
        moe_cpu_q80_order q80_order    = MOE_CPU_Q80_ORDER_DEFAULT) noexcept {
    if (!moe_cpu_pool_qtype_supported(qtype) || ncols_x < 256 || nrows_x <= 0) {
        return 0.0;
    }
    const int cols = std::min(8192, (ncols_x / 256) * 256);
    if (cols < 256) {
        return 0.0;
    }
    const size_t row_b = row_bytes_fn(qtype, cols);
    if (row_b == 0) {
        return 0.0;
    }
    const size_t eff_stride = (row_stride > row_b) ? row_stride : row_b;
    const int    nt         = (n_tasks < 1) ? 1 : (n_tasks > 6 ? 6 : n_tasks);
    const size_t task_alloc = (size_t) nrows_x * eff_stride;
    const size_t work_bytes = (size_t) nt * (size_t) nrows_x * row_b;
    if (task_alloc == 0 || work_bytes == 0) {
        return 0.0;
    }
    constexpr size_t kMinWorkSet = (size_t) (48u << 20);
    constexpr size_t kMaxWorkSet = (size_t) (64u << 20);
    const size_t batch_alloc = (size_t) nt * task_alloc;
    size_t n_slots = (kMinWorkSet + batch_alloc - 1u) / batch_alloc;
    if (n_slots < 4u) {
        n_slots = 4u;
    }
    while (n_slots > 1u && n_slots * batch_alloc > kMaxWorkSet) {
        --n_slots;
    }
    const size_t total_alloc = n_slots * batch_alloc;
    const size_t x_bytes     = (size_t) (cols / (int) MOE_CPU_POOL_QK8_1) * (size_t) MOE_CPU_POOL_Q8_1_BYTES;
    const size_t out_floats  = (size_t) nt * (size_t) nrows_x;

    uint8_t * w_buf   = new (std::nothrow) uint8_t[total_alloc];
    uint8_t * x_buf   = new (std::nothrow) uint8_t[x_bytes];
    float *   out_buf = new (std::nothrow) float[out_floats];
    if (w_buf == nullptr || x_buf == nullptr || out_buf == nullptr) {
        delete[] w_buf;
        delete[] x_buf;
        delete[] out_buf;
        return 0.0;
    }
    std::memset(w_buf, 0x24, total_alloc);
    std::memset(x_buf, 0x24, x_bytes);
    std::memset(out_buf, 0, out_floats * sizeof(float));

    GemvTaskT tasks[6]{};
    for (int t = 0; t < nt; ++t) {
        tasks[t].qtype           = qtype;
        tasks[t].up_row_stride   = eff_stride;
        tasks[t].gate_base       = nullptr;
        tasks[t].gate_row_stride = 0;
        tasks[t].x_q8_1          = x_buf;
        tasks[t].out             = out_buf + (size_t) t * (size_t) nrows_x;
        tasks[t].ncols_x         = cols;
        tasks[t].nrows_x         = nrows_x;
        tasks[t].q4k_order       = q4k_order;
        tasks[t].iq_order        = iq_order;
        tasks[t].q6k_order       = q6k_order;
        tasks[t].q80_order       = q80_order;
    }

    const int reps  = (batch_reps < 4) ? 4 : (batch_reps > 64 ? 64 : batch_reps);
    const int iters = (n_iters < 1) ? 1 : (n_iters > 7 ? 7 : n_iters);
    double samples[7]{};
    try {
        for (int w = 0; w < 4; ++w) {
            const size_t slot = (size_t) w % n_slots;
            for (int t = 0; t < nt; ++t) {
                tasks[t].up_base = w_buf + slot * batch_alloc + (size_t) t * task_alloc;
            }
            pool.run_batch(tasks, nt, use_avx2);
        }
        for (int it = 0; it < iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                const size_t slot = (size_t) (it * reps + r) % n_slots;
                for (int t = 0; t < nt; ++t) {
                    tasks[t].up_base = w_buf + slot * batch_alloc + (size_t) t * task_alloc;
                }
                pool.run_batch(tasks, nt, use_avx2);
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            samples[it] = (us > 0.0) ? (((double) work_bytes * (double) reps) / (us * 1e3)) : 0.0;
        }
    } catch (...) {
        delete[] w_buf;
        delete[] x_buf;
        delete[] out_buf;
        return 0.0;
    }
    delete[] w_buf;
    delete[] x_buf;
    delete[] out_buf;

    std::sort(samples, samples + iters);
    if ((iters & 1) != 0) {
        return samples[iters / 2];
    }
    return 0.5 * (samples[iters / 2 - 1] + samples[iters / 2]);
}

enum moe_cpu_pool_oracle_state : int {
    MOE_CPU_ORACLE_DISABLED          = 0,
    MOE_CPU_ORACLE_WARMUP            = 1,
    MOE_CPU_ORACLE_PROBE_ABBA        = 2,
    MOE_CPU_ORACLE_STEADY_ACTIVE     = 3,
    MOE_CPU_ORACLE_STEADY_DMA_ONLY   = 4,
    MOE_CPU_ORACLE_REPROBE_DMA       = 5,
    MOE_CPU_ORACLE_REPROBE_CPU       = 6,
    MOE_CPU_ORACLE_CLEAN_DMA_BASE    = 7,
    MOE_CPU_ORACLE_PROBE_CPU         = 8,
    MOE_CPU_ORACLE_CONFIRM_DMA       = 9,
    MOE_CPU_ORACLE_REPROBE_DMA_RETURN = 10,
    MOE_CPU_ORACLE_PREGATE_DORMANT   = 11,
};

// wip/moe-cpu-overlap B1 + dual-GPU clean-graph-first policy: capture-relevant graph topology
// transitions driven by the oracle. Clean-DMA states (PREGATE_DORMANT, WARMUP, CLEAN_DMA_BASE,
// CONFIRM_DMA, STEADY_DMA_ONLY, REPROBE_DMA) run with zero publish/wait/fallback nodes and zero mapped atomics.
enum moe_cpu_pool_graph_event : int {
    MOE_CPU_GRAPH_EVENT_NONE             = 0,
    MOE_CPU_GRAPH_EVENT_ENTER_STEADY_DMA = 1,
    MOE_CPU_GRAPH_EVENT_EXIT_STEADY_DMA  = 2,
};

static inline bool moe_cpu_pool_oracle_state_is_clean_dma(moe_cpu_pool_oracle_state s) noexcept {
    return s == MOE_CPU_ORACLE_PREGATE_DORMANT ||
           s == MOE_CPU_ORACLE_WARMUP ||
           s == MOE_CPU_ORACLE_CLEAN_DMA_BASE ||
           s == MOE_CPU_ORACLE_CONFIRM_DMA ||
           s == MOE_CPU_ORACLE_STEADY_DMA_ONLY ||
           s == MOE_CPU_ORACLE_REPROBE_DMA;
}

static inline moe_cpu_pool_graph_event moe_cpu_pool_oracle_graph_event(
        moe_cpu_pool_oracle_state prev_state,
        moe_cpu_pool_oracle_state new_state) noexcept {
    if (prev_state == MOE_CPU_ORACLE_DISABLED || new_state == MOE_CPU_ORACLE_DISABLED) {
        return MOE_CPU_GRAPH_EVENT_NONE;
    }
    const bool prev_clean = moe_cpu_pool_oracle_state_is_clean_dma(prev_state);
    const bool new_clean  = moe_cpu_pool_oracle_state_is_clean_dma(new_state);
    if (prev_clean && !new_clean) {
        return MOE_CPU_GRAPH_EVENT_EXIT_STEADY_DMA;
    }
    if (!prev_clean && new_clean) {
        return MOE_CPU_GRAPH_EVENT_ENTER_STEADY_DMA;
    }
    return MOE_CPU_GRAPH_EVENT_NONE;
}

// Parity split-contract state machine helpers (staging <-> compute consistency).
// Core invariant: every row masked to -1 in staging MUST execute once and only once
// (via CPU pool publish/wait or true GPU fallback), never silently zeroed by a mid-split
// oracle transition, cross-split sibling reuse, cohort peer commit, or mid-split fault.
enum moe_cpu_pool_transition_action : int {
    MOE_CPU_TRANSITION_NONE                      = 0,
    MOE_CPU_TRANSITION_DEFER_ENTER_DMA_TO_END    = 1,
    MOE_CPU_TRANSITION_EXIT_DMA_INVALIDATE_FIRST = 2,
    MOE_CPU_TRANSITION_UPDATE_PCIE_Q16_ONLY      = 3,
};

static inline moe_cpu_pool_transition_action moe_cpu_pool_plan_pass_begin_transition(
        moe_cpu_pool_graph_event gev,
        bool                     pcie_changed,
        bool                     enter_dma_pending) noexcept {
    if (gev == MOE_CPU_GRAPH_EVENT_ENTER_STEADY_DMA) {
        return MOE_CPU_TRANSITION_DEFER_ENTER_DMA_TO_END;
    }
    if (gev == MOE_CPU_GRAPH_EVENT_EXIT_STEADY_DMA) {
        return MOE_CPU_TRANSITION_EXIT_DMA_INVALIDATE_FIRST;
    }
    if (pcie_changed && !enter_dma_pending) {
        return MOE_CPU_TRANSITION_UPDATE_PCIE_Q16_ONLY;
    }
    return MOE_CPU_TRANSITION_NONE;
}

static inline bool moe_cpu_pool_should_commit_enter_dma_at_pass_end(
        int                       active_passes_after_dec,
        bool                      enter_dma_pending,
        bool                      dev_active,
        bool                      oracle_active,
        moe_cpu_pool_oracle_state cur_oracle_state) noexcept {
    return active_passes_after_dec == 0 &&
           enter_dma_pending &&
           dev_active &&
           oracle_active &&
           moe_cpu_pool_oracle_state_is_clean_dma(cur_oracle_state);
}

// A2 cohort pass_end peer-commit contract: after the releasing device commits its own
// deferred ENTER_STEADY_DMA at pass_end (active_passes == 0), any cohort peer in
// `peer_enter_dma_mask` that is currently idle (peer_active_passes == 0) and still holds
// `peer_enter_dma_pending` in a clean-DMA oracle state commits & invalidates immediately
// (< 1 ms phase alignment) without cross-device blocking or tearing an in-flight peer split.
// If the peer is currently mid-split (peer_active_passes > 0), returns false so the peer
// commits safely at its own pass_end (zero deadlock, zero cross-stream/multi-context tear).
static inline bool moe_cpu_pool_should_commit_peer_enter_dma_at_pass_end(
        int                       self_dev_id,
        int                       peer_dev_id,
        uint32_t                  peer_enter_dma_mask,
        int                       peer_active_passes,
        bool                      peer_enter_dma_pending,
        bool                      peer_dev_active,
        bool                      peer_oracle_active,
        moe_cpu_pool_oracle_state peer_oracle_state,
        bool                      peer_has_staged_dirty_cpu_ids = false) noexcept {
    if (peer_dev_id < 0 || peer_dev_id >= 32 || peer_dev_id == self_dev_id) {
        return false;
    }
    if ((peer_enter_dma_mask & (1u << peer_dev_id)) == 0u) {
        return false;
    }
    // Meta (-sm tensor) splits stage inputs for all devices before launching child graphs
    // sequentially. If the peer already holds staged -1 CPU-masked promises for the current
    // split, defer commit to the peer's own pass_end (~0.5-1.5 ms later) so it never hits
    // dirty_fallback_capture while serial idle peers (-sm layer) still commit in < 0.1 ms.
    if (peer_has_staged_dirty_cpu_ids) {
        return false;
    }
    return moe_cpu_pool_should_commit_enter_dma_at_pass_end(
            peer_active_passes,
            peer_enter_dma_pending,
            peer_dev_active,
            peer_oracle_active,
            peer_oracle_state);
}

// Cross-split devremap sibling guard: a sibling whose remap_dev was already masked with -1
// MUST NOT be reused once capture-active CPU delegation is off.
static inline bool moe_cpu_pool_sibling_batch_entry_valid(
        bool entry_masked_for_cpu,
        bool stream_active_for_capture) noexcept {
    return !entry_masked_for_cpu || stream_active_for_capture;
}

enum moe_cpu_pool_compute_dispatch_mode : int {
    MOE_CPU_DISPATCH_PURE_GPU           = 0,
    MOE_CPU_DISPATCH_CPU_PUBLISH_WAIT   = 1,
    MOE_CPU_DISPATCH_DIRTY_GPU_FALLBACK = 2,
    MOE_CPU_DISPATCH_FAIL_CLOSED_FAULT  = 3,
};

static inline moe_cpu_pool_compute_dispatch_mode moe_cpu_pool_resolve_compute_dispatch(
        bool publish_succeeded,
        bool any_cpu_ids_dirty,
        bool can_gpu_fallback,
        bool have_fb_ids,
        bool have_always_fb_flag) noexcept {
    if (publish_succeeded) {
        return MOE_CPU_DISPATCH_CPU_PUBLISH_WAIT;
    }
    if (!any_cpu_ids_dirty) {
        return MOE_CPU_DISPATCH_PURE_GPU;
    }
    if (can_gpu_fallback && have_fb_ids && have_always_fb_flag) {
        return MOE_CPU_DISPATCH_DIRTY_GPU_FALLBACK;
    }
    return MOE_CPU_DISPATCH_FAIL_CLOSED_FAULT;
}

// wip/moe-cpu-overlap B3 (P1-2): pure per-stream doorbell slot binding state machine.
// Slot 0 is allocated unbound (`bound = false`) at device arming; `stream == nullptr` is a real
// stream key (CUDA default stream) and is bound exactly like any non-null stream pointer.
// Lookup order:
//   1) bound slot whose `stream == s` (works identically for nullptr and non-null pointers)
//   2) first unbound slot gets bound to `s`
//   3) if allow_alloc and capacity remains: returns slot_idx == n_slots with need_alloc = true
//      (caller allocates the mapped page, then calls commit_alloc)
//   4) otherwise slot_idx = -1 (fail-soft overflow: > kMaxSlots concurrent streams run pure GPU).
template <int kMaxSlots>
struct moe_cpu_pool_stream_slot_table {
    void * stream[kMaxSlots] = {};
    bool   bound[kMaxSlots]  = {};
    int    n_slots           = 0;

    void reset() noexcept {
        for (int i = 0; i < kMaxSlots; ++i) {
            stream[i] = nullptr;
            bound[i]  = false;
        }
        n_slots = 0;
    }

    // Register the next slot (must be slot index n_slots). Arming slot 0 passes is_bound=false.
    bool add_slot(void * s, bool is_bound) noexcept {
        if (n_slots < 0 || n_slots >= kMaxSlots) {
            return false;
        }
        stream[n_slots] = s;
        bound[n_slots]  = is_bound;
        ++n_slots;
        return true;
    }

    void find_or_bind(void * s, bool allow_alloc, int & slot_idx, bool & need_alloc) noexcept {
        need_alloc = false;
        for (int i = 0; i < n_slots; ++i) {
            if (bound[i] && stream[i] == s) {
                slot_idx = i;
                return;
            }
        }
        for (int i = 0; i < n_slots; ++i) {
            if (!bound[i]) {
                bound[i]  = true;
                stream[i] = s;
                slot_idx  = i;
                return;
            }
        }
        if (!allow_alloc || n_slots >= kMaxSlots) {
            slot_idx = -1;
            return;
        }
        slot_idx   = n_slots;
        need_alloc = true;
    }

    // Finalize step (3): register the freshly allocated slot bound to `s`.
    bool commit_alloc(int slot_idx, void * s) noexcept {
        if (slot_idx != n_slots || slot_idx < 0 || slot_idx >= kMaxSlots) {
            return false;
        }
        stream[slot_idx] = s;
        bound[slot_idx]  = true;
        n_slots          = slot_idx + 1;
        return true;
    }
};

struct moe_cpu_pool_oracle_params {
    int    warmup_min_passes          = 16;
    double warmup_min_wall_us         = 500000.0;    // 500 ms post-prefill warmup (on clean DMA graph)
    int    discard_min_passes         = 4;
    double discard_min_wall_us        = 150000.0;    // 150 ms post-recapture discard
    int    block_min_passes           = 8;
    double block_min_wall_us          = 250000.0;    // 250 ms per mini-block (500 ms per arm)
    int    confirm_measure_passes     = 8;
    double confirm_measure_wall_us    = 250000.0;    // 250 ms single-GPU post-probe clean DMA A2 confirmation
    int    reprobe_min_passes         = 256;
    double reprobe_min_wall_us        = 30000000.0;  // 30 s base cooldown
    double reprobe_max_wall_us        = 600000000.0; // 600 s max DMA-only reprobe backoff
    double active_reprobe_max_wall_us = 300000000.0; // 300 s max STEADY_ACTIVE reprobe backoff
    double baseline_min_wall_us       = 500000.0;    // 500 ms rolling steady baseline
    int    reprobe_measure_passes     = 8;
    double reprobe_measure_wall_us    = 500000.0;    // 500 ms reprobe measurement (equal to A1 baseline, 17kperf v6)
    double max_step_us                = 500000.0;    // 500 ms outlier / turn-pause cap
    double abba_win_ratio             = 0.97;        // >= 3.0% speedup over clean DMA to activate
    double abba_drift_max_ratio       = 1.15;        // retry clean baseline if c1 > 1.15 * c2
    int    max_drift_retries          = 3;           // bounded clean-DMA warmup drift retries
    double reprobe_standdown_ratio    = 1.015;       // 17kperf v6: neutral hysteresis, stand down only if CPU is > 1.5% slower
    double reprobe_reactivate_ratio   = 0.95;        // >= 5.0% speedup hysteresis to reactivate
    double high_hit_standdown_rate    = 0.95;        // immediate stand-down when recent hit_rate >= 95%
    double high_hit_reactivate_rate   = 0.92;        // skip CPU probe/reprobe when recent hit_rate >= 92%
    double slow_cpu_link_ratio        = 0.85;        // skip CPU probe/reprobe in moderate/high-hit when eff_cpu_gbs < 0.85 * link
    double slow_cpu_hard_link_ratio   = 0.50;        // unconditionally slow regardless of hit rate when eff_cpu_gbs < 0.50 * link
    double slow_cpu_low_hit_probe_rate = 0.45;       // allow real ABBA probing & regime-shift recovery when recent_hit < 45% (heavy miss regime)
    double backoff_max_cand_frac      = 0.70;        // try one backoff probe if initial cand < 0.70
    double backoff_max_loss_ratio     = 1.15;        // skip backoff when CPU is >= 15% slower than clean DMA
    double clear_loss_ratio           = 1.05;        // >= 5% slower than clean DMA -> 4x cooldown backoff on initial probe
    int    max_clear_dma_losses       = 2;           // suppress further reprobes after 2 clear losses until regime shift
    double regime_shift_hit_drop      = 0.12;        // 17kperf v6: hit_rate drop >= 12pp resets/shortens loss cooldown
    double backoff_floor_frac               = 0.50;
    double backoff_ceil_frac                = 0.85;
    double multi_dev_high_hit_suppress_rate = 0.80;     // multi-GPU Amdahl break-even hit-rate gate (devs >= 2)
    double multi_dev_abba_win_ratio         = 0.95;     // >= 5.3% speedup required on multi-GPU (devs >= 2)
    double multi_dev_probe_min_wall_us      = 400000.0; // 400 ms multi-GPU probe window (17kperf v6)
    double multi_dev_confirm_measure_wall_us = 400000.0; // 400 ms multi-GPU post-probe clean DMA A2 confirmation (17kperf v6)
    double multi_dev_early_stop_ratio       = 1.02;     // stop multi-GPU PROBE_CPU early at 1*block if >= 2% slower
    double multi_dev_backoff_max_loss_ratio = 1.00;     // multi-GPU skips BACKOFF_ABBA when CPU already slower than DMA
    double multi_dev_backoff_max_hit_rate   = 0.65;     // R3: skip futile multi-GPU BACKOFF_ABBA when high hit rate leaves too few misses
    int    max_confirm_drift_retries        = 1;        // R4: bounded single/multi-GPU retry when CONFIRM_DMA sees A1 >> A2 ramp
    double confirm_drift_hit_margin         = 0.10;     // P1a: skip confirm-drift retry when hit rate is already within 10pp of suppress gate
    double steady_refine_max_upward_delta   = 0.30;     // R5: max upward pcie_frac drift from winning STEADY_ACTIVE frac
    double steady_refine_min_cpu_bench_ratio = 0.25;    // R5: block upward frac drift when fragmented cpu_gbs < 25% of cpu_bench
    double steady_refine_min_interval_us    = 5000000.0; // 17kperf: 5.0 s dwell between steady pcie_frac refinements (stops 0.3 s chatter)
    double steady_refine_min_delta          = 0.145;    // 17kperf: >= 0.15 deadband against cand_pcie_frac_ when timed (now_ns > 0)
    double reprobe_immediate_standdown_ratio = 1.25;    // 17kperf v6: symmetric avg >= 25% slower (with both A1 & A2 >= 18%) stands down on strike 1
    double reprobe_immediate_side_ratio     = 1.18;     // 17kperf v6: per-side floor for immediate catastrophic standdown
    double reprobe_return_drift_max_ratio   = 0.12;     // 17kperf v6: |A1-A2|/min(A1,A2) > 12% -> drift_inconclusive
    double reprobe_confirm_delay_us         = 5000000.0; // 17kperf v6: 5.0 s recheck delay before standing down on mild REPROBE_DMA dip
    double reprobe_mild_cooldown_us         = 15000000.0; // 17kperf v6: 15 s base cooldown for mild REPROBE_DMA standdown (1.015..1.08)
    double reprobe_clear_loss_ratio         = 1.08;     // 17kperf v6: >= 8% slower on REPROBE_DMA starts at 30 s cooldown
    double regime_shift_mild_cooldown_us    = 10000000.0; // 17kperf v6: shorten remaining mild-standdown cooldown to <= 10 s on >= 12pp hit drop
    double confirm_gray_zone_margin         = 0.02;     // 17kperf v6: gray-zone single retry band (win_ratio, win_ratio + 0.02]
    double confirm_weighted_worst_a2_cap    = 1.02;     // 17kperf v6: per-GPU worst_a2 cap for latency-weighted cohort confirm
    // v7-pregate: defaults to disabled inside raw oracle_params so legacy unit tests (T1-T19)
    // calling o.configure(true, ...) without pregate config keep exact v6-r3 WARMUP behavior.
    // Production AUTO mode (moe-cpu-pool.cu) and T20-T24 explicitly set pregate.enabled = true.
    moe_cpu_pool_pregate_config pregate     = { false, 1, 2, 16.0, 2048.0, 0.03, 64.0, 24576.0, 0.05, 2, 500, 1024.0, 4096.0 };
};

// Pure-C++ adaptive fast-skip mask for settled STEADY_DMA_ONLY splits:
// keeps cohort heartbeats well under <= 240 ms (<< 1000 ms expiry) while cutting
// host node-scans & locks 4x on high-split / fast-pass graphs (<= 2.5 ms/pass).
static inline uint32_t moe_cpu_pool_settled_skip_mask(double last_avg_gpu_us) noexcept {
    if (last_avg_gpu_us > 0.0 && last_avg_gpu_us <= 2500.0) {
        return 63u;  // sample 1 in 64 splits (<= 160 ms worst-case at 2.5 ms/pass)
    }
    return 15u;      // sample 1 in 16 splits (<= 240 ms at <= 15 ms/pass)
}

struct moe_cpu_pool_oracle_decision {
    bool                      changed             = false;
    bool                      decided             = false;
    bool                      is_reprobe          = false;
    bool                      is_backoff          = false;
    bool                      is_confirm          = false;
    bool                      high_hit_standdown  = false;
    bool                      drift_retry         = false;
    bool                      slow_cpu_suppress   = false;
    bool                      reprobe_suppressed  = false;
    bool                      probe_entered               = false;
    bool                      probe_peer_commit           = false;
    bool                      pregate_admitted            = false;
    bool                      pregate_need_cpu_bench      = false;
    bool                      pregate_busy_blocked        = false;
    bool                      no_idle_cores_yield         = false;
    bool                      insufficient_gain_standdown = false;
    bool                      active_threads_changed      = false;
    moe_cpu_pool_pregate_tier pregate_tier                = MOE_CPU_PREGATE_TIER_NONE;
    double                    pregate_min_gain            = 0.0;
    double                    pregate_l2_excess_mib       = 0.0;
    double                    pregate_l3_excess_mib       = 0.0;
    double                    ext_cpu_busy                = 0.0;
    int                       avail_idle_cores            = 0;
    int                       active_threads              = 0;
    uint32_t                  live_pcie_q16               = 65536u;
    uint32_t                  cohort_release_mask = 0u;
    uint32_t                  cohort_verdict_mask = 0u;
    uint64_t                  cohort_epoch        = 0u;
    uint64_t                  cohort_round        = 0u;
    uint32_t                  peer_live_mask      = 0u;
    int64_t                   hb_age_us           = 0;
    const char *              decision_reason     = nullptr;
    int64_t                   max_peer_hb_age_us  = -1;
    uint32_t                  reg_mask            = 0u;
    uint32_t                  members_mask        = 0u;
    uint32_t                  evicted_mask        = 0u;
    int                       diag_ntok           = 0;
    const char *              abort_source        = "none";
    double                    avg_gpu_us          = 0.0;
    double                    avg_cpu_us          = 0.0;
    double                    avg_a1_us           = 0.0;
    double                    avg_a2_us           = 0.0;
    double                    recent_hit_rate     = -1.0;
    double                    hit_gate_rate       = 0.0;
    int64_t                   gpu_passes          = 0;
    int64_t                   cpu_passes          = 0;
    int64_t                   clean_base_passes   = 0;
    int64_t                   confirm_passes      = 0;
    double                    confirm_wall_us     = 0.0;
    double                    probe_cpu_wall_us   = 0.0;
    double                    cand_pcie_frac      = 0.25;
    moe_cpu_pool_oracle_state state               = MOE_CPU_ORACLE_DISABLED;
};

static inline double cpu_oracle_clamp_cand_frac(double f) noexcept {
    if (!(f >= 0.10)) {
        return 0.10;
    }
    return f > 0.90 ? 0.90 : f;
}

// Pure-C++17 multi-device phase coordinator (zero heap allocations, liveness-guarded, epoch-synchronized).
// Synchronizes CLEAN_DMA_BASE -> PROBE_CPU, PROBE_CPU -> CONFIRM_DMA/BACKOFF/DMA_ONLY, and
// CONFIRM_DMA -> STEADY_ACTIVE/DMA_ONLY transitions across all concurrently active AUTO-oracle
// devices. Returns peer bitmasks so the caller can commit peer transitions immediately in-process
// (< 1 ms phase alignment) without nested device locks or stream serialization.
template <int kMaxDevs = 16>
class moe_cpu_pool_cohort_coordinator {
public:
    static constexpr int64_t kDefaultLivenessNs  = 1000000000LL; // 1.0 s base liveness window
    static constexpr int64_t kActivePassGapCapNs = 500000000LL;  // 500 ms max inter-pass gap within an active burst
    static constexpr int64_t kMaxSerialFactor    = 6LL;          // bounded adaptive serial-forward cap (6 * liveness_ns_)
    static constexpr int64_t kSerialPassWindow   = 64LL;         // ~60 MoE splits per device in -sm layer forward

    enum probe_verdict : int {
        VERDICT_WAIT           = 0,
        VERDICT_ACTIVATE       = 1,
        VERDICT_BACKOFF        = 2,
        VERDICT_DMA_ONLY       = 3,
        VERDICT_CONFIRM        = 4,
        VERDICT_ABORT_MISMATCH = 5,
    };

    enum entry_result : int {
        ENTRY_WAIT       = 0,
        ENTRY_RELEASED   = 1,
        ENTRY_SUPPRESSED = 2,
    };

    enum reprobe_dma_backoff_flags : uint8_t {
        REPROBE_BACKOFF_NONE         = 0u,
        REPROBE_BACKOFF_DRIFT        = 1u << 0,
        REPROBE_BACKOFF_RESTORE_FRAC = 1u << 1,
        REPROBE_BACKOFF_CONFIRM      = 1u << 2,
    };

    void reset() noexcept {
        for (int d = 0; d < kMaxDevs; ++d) {
            slots_[d] = {};
        }
        liveness_ns_          = kDefaultLivenessNs;
        round_id_             = 1u;
        cohort_epoch_         = 1u;
        round_verdict_issued_ = false;
    }

    void set_liveness_timeout_ns(int64_t ns) noexcept {
        liveness_ns_ = ns > 0 ? ns : kDefaultLivenessNs;
    }

    void register_dev(int dev, int64_t now_ns = 0) noexcept {
        if (dev < 0 || dev >= kMaxDevs) {
            return;
        }
        slots_[dev]              = {};
        slots_[dev].registered   = true;
        slots_[dev].last_seen_ns = now_ns;
    }

    void unregister_dev(int dev) noexcept {
        if (dev < 0 || dev >= kMaxDevs) {
            return;
        }
        const bool had_verdict = (slots_[dev].verdict_round == round_id_ &&
                                  slots_[dev].pending_verdict != VERDICT_WAIT);
        slots_[dev] = {};
        if (had_verdict) {
            maybe_advance_round();
        }
    }

    int registered_count() const noexcept {
        int c = 0;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (slots_[d].registered) {
                ++c;
            }
        }
        return c;
    }

    uint32_t registered_mask() const noexcept {
        uint32_t mask = 0u;
        for (int d = 0; d < kMaxDevs && d < 32; ++d) {
            if (slots_[d].registered) {
                mask |= (1u << d);
            }
        }
        return mask;
    }

    uint64_t current_epoch() const noexcept { return cohort_epoch_; }
    uint64_t current_round() const noexcept { return round_id_; }

    uint64_t slot_epoch(int dev) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return 0u;
        }
        return slots_[dev].slot_epoch;
    }

    uint64_t slot_confirm_source_round(int dev) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return 0u;
        }
        return slots_[dev].confirm_source_round;
    }

    int slot_ntok(int dev) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return 0;
        }
        return slots_[dev].slot_ntok;
    }

    uint32_t slot_members_mask(int dev) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return 0u;
        }
        if (slots_[dev].slot_members_mask != 0u) {
            return slots_[dev].slot_members_mask;
        }
        return (dev < 32) ? (1u << dev) : 0u;
    }

    bool is_probing(int dev) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return false;
        }
        return slots_[dev].probing;
    }

    bool is_confirming(int dev) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return false;
        }
        return slots_[dev].confirming;
    }

    bool is_reprobing_dma(int dev) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return false;
        }
        return slots_[dev].reprobe_dma_active;
    }

    int64_t last_seen_ns(int dev) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return 0;
        }
        return slots_[dev].last_seen_ns;
    }

    int64_t heartbeat_age_ns(int dev, int64_t now_ns) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return 0;
        }
        if (now_ns <= 0 || slots_[dev].last_seen_ns <= 0 || now_ns < slots_[dev].last_seen_ns) {
            return 0;
        }
        return now_ns - slots_[dev].last_seen_ns;
    }

    int64_t max_peer_heartbeat_age_ns(int dev, int64_t now_ns) const noexcept {
        int64_t max_age = -1;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (d == dev || !slots_[d].registered) {
                continue;
            }
            int64_t age = 0;
            if (now_ns > 0 && slots_[d].last_seen_ns > 0 && now_ns > slots_[d].last_seen_ns) {
                age = now_ns - slots_[d].last_seen_ns;
            }
            if (age > max_age) {
                max_age = age;
            }
        }
        return max_age;
    }

    uint32_t live_peer_mask(int dev, int64_t now_ns) const noexcept {
        uint32_t mask = 0u;
        for (int d = 0; d < kMaxDevs && d < 32; ++d) {
            if (d != dev && slots_[d].registered && is_live_for(dev, d, now_ns)) {
                mask |= (1u << d);
            }
        }
        return mask;
    }

    uint32_t live_mask(int64_t now_ns) const noexcept {
        uint32_t mask = 0u;
        for (int d = 0; d < kMaxDevs && d < 32; ++d) {
            if (slots_[d].registered && is_live(d, now_ns)) {
                mask |= (1u << d);
            }
        }
        return mask;
    }

    // Legacy 3-arg heartbeat (preserves direct coordinator unit-test semantics without burst tracking).
    void heartbeat(int dev, int64_t now_ns, bool settled_dma) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return;
        }
        slots_[dev].last_seen_ns = now_ns;
        slots_[dev].settled_dma  = settled_dma;
        if (settled_dma) {
            const bool had_verdict = (slots_[dev].verdict_round == round_id_ &&
                                      slots_[dev].pending_verdict != VERDICT_WAIT);
            clear_stale_slot(dev);
            if (had_verdict) {
                maybe_advance_round();
            }
        }
    }

    // Pass-aware heartbeat used by observe_pass_coordinated: tracks continuous decode burst
    // cadence and smoothed pass period so serial -sm layer forward passes or inter-request
    // idle pauses never falsely evict a live peer, while truly offline peers still unblock.
    void heartbeat_pass(int dev, int64_t now_ns, bool settled_dma, int pass_ntok, bool is_decode) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return;
        }
        const int64_t prev_ns    = slots_[dev].last_seen_ns;
        slots_[dev].last_seen_ns  = now_ns;
        slots_[dev].burst_tracked = true;
        if (pass_ntok > 0) {
            slots_[dev].last_ntok = pass_ntok;
        }
        if (is_decode) {
            slots_[dev].seen_decode = true;
            const int64_t dt = (prev_ns > 0 && now_ns >= prev_ns) ? (now_ns - prev_ns) : -1;
            if (!slots_[dev].in_decode_burst || dt < 0 || dt > kActivePassGapCapNs) {
                slots_[dev].in_decode_burst = true;
                slots_[dev].burst_start_ns  = now_ns;
                slots_[dev].burst_passes    = 1;
            } else {
                ++slots_[dev].burst_passes;
                if (dt > 0) {
                    slots_[dev].ema_pass_ns = (slots_[dev].ema_pass_ns <= 0)
                        ? dt
                        : ((slots_[dev].ema_pass_ns * 3LL + dt) / 4LL);
                }
            }
        } else {
            // Active prefill keeps peer heartbeat fresh without counting prefill time as decode burst.
            slots_[dev].in_decode_burst = false;
        }
        slots_[dev].settled_dma = settled_dma;
        if (settled_dma) {
            const bool had_verdict = (slots_[dev].verdict_round == round_id_ &&
                                      slots_[dev].pending_verdict != VERDICT_WAIT);
            clear_stale_slot(dev);
            if (had_verdict) {
                maybe_advance_round();
            }
        }
    }

    bool consume_probe_entry(int dev) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return false;
        }
        if (slots_[dev].abort_pending || slots_[dev].standdown_pending || slots_[dev].suppress_pending) {
            slots_[dev].entry_pending = false;
            return false;
        }
        if (slots_[dev].entry_pending) {
            slots_[dev].entry_pending = false;
            if (slots_[dev].probing && slots_[dev].slot_epoch == cohort_epoch_) {
                return true;
            }
            return false;
        }
        return false;
    }

    bool consume_reprobe_dma_entry(int dev) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return false;
        }
        if (slots_[dev].abort_pending || slots_[dev].standdown_pending) {
            slots_[dev].reprobe_dma_entry_pending = false;
            return false;
        }
        if (slots_[dev].reprobe_dma_entry_pending) {
            slots_[dev].reprobe_dma_entry_pending = false;
            if (slots_[dev].reprobe_dma_active && slots_[dev].slot_epoch == cohort_epoch_) {
                return true;
            }
            return false;
        }
        return false;
    }

    bool consume_pre_probe_suppress(int dev) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return false;
        }
        if (slots_[dev].suppress_pending) {
            slots_[dev].suppress_pending = false;
            slots_[dev].settled_dma      = true;
            clear_stale_slot(dev);
            return true;
        }
        return false;
    }

    bool consume_pending_standdown(
            int        dev,
            uint64_t * epoch_out      = nullptr,
            uint64_t * round_out      = nullptr,
            uint32_t * members_out    = nullptr,
            bool *     is_no_idle_out = nullptr) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return false;
        }
        if (!slots_[dev].standdown_pending) {
            return false;
        }
        if (epoch_out != nullptr) {
            *epoch_out = slots_[dev].abort_epoch;
        }
        if (round_out != nullptr) {
            *round_out = slots_[dev].abort_round;
        }
        if (members_out != nullptr) {
            *members_out = slots_[dev].slot_members_mask;
        }
        if (is_no_idle_out != nullptr) {
            *is_no_idle_out = slots_[dev].standdown_is_no_idle;
        }
        slots_[dev].settled_dma          = true;
        slots_[dev].pre_probe_suppressed = true;
        clear_stale_slot(dev);
        return true;
    }

    void set_pregate_dormant(int dev, bool dormant) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return;
        }
        slots_[dev].pregate_dormant = dormant;
        if (dormant) {
            slots_[dev].pregate_admit_pending  = false;
            slots_[dev].pregate_admit_tier     = MOE_CPU_PREGATE_TIER_NONE;
            slots_[dev].pregate_admit_min_gain = 0.0;
        }
    }

    bool request_pregate_admit(
            int                       dev,
            int64_t                   now_ns,
            moe_cpu_pool_pregate_tier tier,
            double                    min_gain,
            uint32_t *                peer_mask_out = nullptr) noexcept {
        if (peer_mask_out != nullptr) {
            *peer_mask_out = 0u;
        }
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return true;
        }
        slots_[dev].last_seen_ns           = now_ns;
        slots_[dev].pregate_dormant        = false;
        slots_[dev].pregate_admit_pending  = false;
        slots_[dev].pregate_admit_tier     = tier;
        slots_[dev].pregate_admit_min_gain = min_gain;
        uint32_t pmask = 0u;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (d == dev || !slots_[d].registered || !slots_[d].pregate_dormant) {
                continue;
            }
            if (!is_live_for(dev, d, now_ns)) {
                continue;
            }
            slots_[d].pregate_dormant        = false;
            slots_[d].pregate_admit_pending  = true;
            slots_[d].pregate_admit_tier     = tier;
            slots_[d].pregate_admit_min_gain = min_gain;
            if (d < 32) {
                pmask |= (1u << d);
            }
        }
        if (peer_mask_out != nullptr) {
            *peer_mask_out = pmask;
        }
        return true;
    }

    bool has_pregate_admit(int dev) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return false;
        }
        return slots_[dev].pregate_admit_pending;
    }

    void reject_pregate_admit(int dev) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return;
        }
        slots_[dev].pregate_admit_pending  = false;
        slots_[dev].pregate_dormant        = true;
        slots_[dev].pregate_admit_tier     = MOE_CPU_PREGATE_TIER_NONE;
        slots_[dev].pregate_admit_min_gain = 0.0;
    }

    bool consume_pregate_admit(
            int                         dev,
            moe_cpu_pool_pregate_tier * tier_out     = nullptr,
            double *                    min_gain_out = nullptr) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return false;
        }
        if (!slots_[dev].pregate_admit_pending) {
            return false;
        }
        slots_[dev].pregate_admit_pending = false;
        slots_[dev].pregate_dormant       = false;
        if (tier_out != nullptr) {
            *tier_out = slots_[dev].pregate_admit_tier;
        }
        if (min_gain_out != nullptr) {
            *min_gain_out = slots_[dev].pregate_admit_min_gain;
        }
        return true;
    }

    bool peek_pending_abort(
            int        dev,
            int *      abort_ntok_out     = nullptr,
            bool *     is_drift_abort_out = nullptr,
            uint64_t * abort_epoch_out    = nullptr,
            uint64_t * abort_round_out    = nullptr,
            uint32_t * members_out        = nullptr) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return false;
        }
        if (slots_[dev].abort_pending) {
            if (abort_ntok_out != nullptr) {
                *abort_ntok_out = slots_[dev].abort_ntok;
            }
            if (is_drift_abort_out != nullptr) {
                *is_drift_abort_out = slots_[dev].abort_is_drift;
            }
            if (abort_epoch_out != nullptr) {
                *abort_epoch_out = slots_[dev].abort_epoch;
            }
            if (abort_round_out != nullptr) {
                *abort_round_out = slots_[dev].abort_round;
            }
            if (members_out != nullptr) {
                *members_out = slots_[dev].slot_members_mask;
            }
            return true;
        }
        return false;
    }

    probe_verdict peek_pending_verdict(int dev) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return VERDICT_WAIT;
        }
        if (slots_[dev].abort_pending) {
            return VERDICT_ABORT_MISMATCH;
        }
        if (slots_[dev].verdict_round == round_id_) {
            return slots_[dev].pending_verdict;
        }
        return VERDICT_WAIT;
    }

    // Record pre-probe high-hit / slow-CPU suppression and immediately notify any live waiting
    // peers in CLEAN_DMA_BASE (or STEADY_DMA_ONLY reprobe wait) so no peer ever probes solo.
    void submit_pre_probe_suppress(
            int        dev,
            int64_t    now_ns,
            bool       is_reprobe,
            uint32_t * suppressed_peers_mask = nullptr) noexcept {
        if (suppressed_peers_mask != nullptr) {
            *suppressed_peers_mask = 0u;
        }
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return;
        }
        slots_[dev].last_seen_ns = now_ns;
        slots_[dev].settled_dma  = true;
        if (!is_reprobe) {
            slots_[dev].pre_probe_suppressed = true;
        }
        const bool had_verdict = (slots_[dev].verdict_round == round_id_ &&
                                  slots_[dev].pending_verdict != VERDICT_WAIT);
        clear_stale_slot(dev);
        if (had_verdict) {
            maybe_advance_round();
        }
        uint32_t pmask = 0u;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (d == dev || !slots_[d].registered) {
                continue;
            }
            if (!is_live_for(dev, d, now_ns)) {
                continue;
            }
            if (slots_[d].want_probe && !slots_[d].probing && !slots_[d].confirming &&
                !slots_[d].abort_pending && !slots_[d].standdown_pending) {
                slots_[d].want_probe           = false;
                slots_[d].want_suppress        = false;
                slots_[d].suppress_pending     = true;
                slots_[d].settled_dma          = true;
                if (!is_reprobe) {
                    slots_[d].pre_probe_suppressed = true;
                }
                if (d < 32) {
                    pmask |= (1u << d);
                }
            }
        }
        if (suppressed_peers_mask != nullptr) {
            *suppressed_peers_mask = pmask;
        }
    }

    // Backward-compatible 4-arg wrapper (delegates to request_probe_entry_ex).
    bool request_probe_entry(
            int        dev,
            int64_t    now_ns,
            uint32_t * released_peers_mask    = nullptr,
            bool       wait_for_settled_peers = false) noexcept {
        return request_probe_entry_ex(
                dev, now_ns, /*probe_ntok=*/0, /*want_suppress=*/false,
                released_peers_mask, /*suppressed_peers_mask=*/nullptr,
                wait_for_settled_peers, /*evicted_peers_mask=*/nullptr,
                /*members_mask_out=*/nullptr) == ENTRY_RELEASED;
    }

    // Coordinated probe/reprobe entry barrier with:
    //  1) Adaptive serial-forward + burst-progress liveness (never falsely evicts live peer in -sm layer)
    //  2) Unanimous pre-probe suppression (never leaves a peer probing solo when another hit >=80%/slow-CPU)
    //  3) Cohort ntok consensus (never pairs mismatched ntok values across peers)
    //  4) Mid-round rejoin rejection & stale slot eviction
    entry_result request_probe_entry_ex(
            int        dev,
            int64_t    now_ns,
            int        probe_ntok,
            bool       want_suppress,
            uint32_t * released_peers_mask    = nullptr,
            uint32_t * suppressed_peers_mask  = nullptr,
            bool       wait_for_settled_peers = false,
            uint32_t * evicted_peers_mask     = nullptr,
            uint32_t * members_mask_out       = nullptr) noexcept {
        if (released_peers_mask != nullptr) {
            *released_peers_mask = 0u;
        }
        if (suppressed_peers_mask != nullptr) {
            *suppressed_peers_mask = 0u;
        }
        if (evicted_peers_mask != nullptr) {
            *evicted_peers_mask = 0u;
        }
        if (members_mask_out != nullptr) {
            *members_mask_out = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
        }
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return want_suppress ? ENTRY_SUPPRESSED : ENTRY_RELEASED;
        }
        slots_[dev].last_seen_ns = now_ns;
        if (slots_[dev].abort_pending || slots_[dev].standdown_pending) {
            return ENTRY_WAIT;
        }
        if (slots_[dev].suppress_pending) {
            slots_[dev].suppress_pending = false;
            slots_[dev].settled_dma      = true;
            clear_stale_slot(dev);
            return ENTRY_SUPPRESSED;
        }
        if (slots_[dev].entry_pending) {
            if (slots_[dev].probing && slots_[dev].slot_epoch == cohort_epoch_) {
                slots_[dev].entry_pending = false;
                if (members_mask_out != nullptr) {
                    *members_mask_out = slots_[dev].slot_members_mask;
                }
                return ENTRY_RELEASED;
            }
            // Stale entry_pending from an evicted/old epoch: discard and re-enter barrier cleanly.
            slots_[dev].entry_pending = false;
            slots_[dev].probing       = false;
            slots_[dev].slot_epoch    = 0u;
        }

        // Entering a new reprobe cycle clears any prior initial-round pre-probe suppression latch on self.
        if (wait_for_settled_peers) {
            slots_[dev].pre_probe_suppressed = false;
        }

        slots_[dev].want_probe        = true;
        slots_[dev].want_ntok         = probe_ntok;
        slots_[dev].want_suppress     = want_suppress;
        slots_[dev].settled_dma       = false;
        slots_[dev].probe_done        = false;
        slots_[dev].probe_ratio       = 0.0;
        slots_[dev].probe_cpu_avg_us  = 0.0;
        slots_[dev].probe_gpu_avg_us  = 0.0;
        slots_[dev].can_backoff       = false;
        slots_[dev].confirming        = false;
        slots_[dev].confirm_done      = false;
        slots_[dev].confirm_ok        = false;
        slots_[dev].confirm_ratio_a2  = 0.0;
        slots_[dev].confirm_ratio_sym = 0.0;
        slots_[dev].verdict_round     = 0u;
        slots_[dev].pending_verdict   = VERDICT_WAIT;

        bool     any_suppressed = want_suppress;
        uint32_t evicted_mask   = 0u;

        for (int d = 0; d < kMaxDevs; ++d) {
            if (d == dev || !slots_[d].registered) {
                continue;
            }
            if (!is_live_for(dev, d, now_ns)) {
                // Truly offline peer: evict stale waiter/entry/abort/verdict state so offline peers
                // neither deadlock active devices nor leak old-round state upon later recovery.
                clear_stale_slot(d);
                slots_[d].pre_probe_suppressed = false;
                if (d < 32) {
                    evicted_mask |= (1u << d);
                }
                continue;
            }
            if (!wait_for_settled_peers && slots_[d].pre_probe_suppressed) {
                // Live peer already suppressed pre-probe in this initial cycle: suppress unanimously
                // instead of letting `dev` enter PROBE_CPU alone.
                any_suppressed = true;
                continue;
            }
            if (slots_[d].settled_dma && !wait_for_settled_peers) {
                continue;
            }
            if (slots_[d].pregate_dormant) {
                continue;
            }
            if (slots_[d].abort_pending || slots_[d].standdown_pending ||
                slots_[d].probing || slots_[d].confirming || slots_[d].reprobe_dma_active ||
                (slots_[d].verdict_round == round_id_ && slots_[d].pending_verdict != VERDICT_WAIT)) {
                if (evicted_peers_mask != nullptr) {
                    *evicted_peers_mask = evicted_mask;
                }
                return ENTRY_WAIT;
            }
            if (!slots_[d].want_probe) {
                if (evicted_peers_mask != nullptr) {
                    *evicted_peers_mask = evicted_mask;
                }
                return ENTRY_WAIT;
            }
            if (probe_ntok > 0 && slots_[d].want_ntok > 0 && slots_[d].want_ntok != probe_ntok) {
                // Wait for cohort peers to converge on the same decode batch width (ntok).
                if (evicted_peers_mask != nullptr) {
                    *evicted_peers_mask = evicted_mask;
                }
                return ENTRY_WAIT;
            }
            if (slots_[d].want_suppress) {
                any_suppressed = true;
            }
        }

        if (evicted_peers_mask != nullptr) {
            *evicted_peers_mask = evicted_mask;
        }

        if (any_suppressed) {
            slots_[dev].settled_dma = true;
            if (!wait_for_settled_peers) {
                slots_[dev].pre_probe_suppressed = true;
            }
            clear_stale_slot(dev);
            uint32_t smask = 0u;
            uint32_t mmask = (dev < 32) ? (1u << dev) : 0u;
            for (int d = 0; d < kMaxDevs; ++d) {
                if (d == dev || !slots_[d].registered) {
                    continue;
                }
                if (!is_live_for(dev, d, now_ns)) {
                    continue;
                }
                if (d < 32 && (slots_[d].want_probe || slots_[d].pre_probe_suppressed)) {
                    mmask |= (1u << d);
                }
                if (slots_[d].want_probe && !slots_[d].probing && !slots_[d].abort_pending) {
                    slots_[d].want_probe       = false;
                    slots_[d].want_suppress    = false;
                    slots_[d].suppress_pending = true;
                    slots_[d].settled_dma      = true;
                    if (!wait_for_settled_peers) {
                        slots_[d].pre_probe_suppressed = true;
                    }
                    if (d < 32) {
                        smask |= (1u << d);
                    }
                }
            }
            if (suppressed_peers_mask != nullptr) {
                *suppressed_peers_mask = smask;
            }
            if (members_mask_out != nullptr) {
                *members_mask_out = mmask;
            }
            return ENTRY_SUPPRESSED;
        }

        ++cohort_epoch_;
        if (cohort_epoch_ == 0u) {
            cohort_epoch_ = 1u;
        }
        const uint64_t entry_epoch = cohort_epoch_;
        uint32_t pmask = 0u;
        uint32_t mmask = (dev < 32) ? (1u << dev) : 0u;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (d == dev || !slots_[d].registered) {
                continue;
            }
            if (!is_live_for(dev, d, now_ns)) {
                clear_stale_slot(d);
                slots_[d].pre_probe_suppressed = false;
                continue;
            }
            if (slots_[d].settled_dma && !wait_for_settled_peers) {
                continue;
            }
            if (slots_[d].pregate_dormant) {
                continue;
            }
            if (slots_[d].want_probe && !slots_[d].probing && !slots_[d].abort_pending) {
                if (d < 32) {
                    pmask |= (1u << d);
                    mmask |= (1u << d);
                }
            }
        }
        slots_[dev].probing              = true;
        slots_[dev].entry_pending        = false;
        slots_[dev].slot_epoch           = entry_epoch;
        slots_[dev].slot_ntok            = probe_ntok;
        slots_[dev].confirm_source_round = round_id_;
        slots_[dev].slot_members_mask    = mmask;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (d == dev || !slots_[d].registered) {
                continue;
            }
            if ((d < 32) && ((pmask & (1u << d)) != 0u)) {
                slots_[d].probing              = true;
                slots_[d].entry_pending        = true;
                slots_[d].slot_epoch           = entry_epoch;
                slots_[d].slot_ntok            = probe_ntok > 0 ? probe_ntok : slots_[d].want_ntok;
                slots_[d].confirm_source_round = round_id_;
                slots_[d].slot_members_mask    = mmask;
                slots_[d].pre_probe_suppressed = false;
            }
        }
        if (released_peers_mask != nullptr) {
            *released_peers_mask = pmask;
        }
        if (members_mask_out != nullptr) {
            *members_mask_out = mmask;
        }
        return ENTRY_RELEASED;
    }

    // Coordinated STEADY_ACTIVE -> REPROBE_DMA barrier across live non-settled cohort peers.
    bool request_reprobe_dma_entry(
            int        dev,
            int64_t    now_ns,
            int        probe_ntok,
            uint32_t * released_peers_mask = nullptr,
            uint32_t * evicted_peers_mask  = nullptr,
            uint32_t * members_mask_out    = nullptr) noexcept {
        if (released_peers_mask != nullptr) {
            *released_peers_mask = 0u;
        }
        if (evicted_peers_mask != nullptr) {
            *evicted_peers_mask = 0u;
        }
        if (members_mask_out != nullptr) {
            *members_mask_out = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
        }
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return true;
        }
        slots_[dev].last_seen_ns = now_ns;
        if (slots_[dev].abort_pending || slots_[dev].standdown_pending) {
            return false;
        }
        if (slots_[dev].reprobe_dma_entry_pending) {
            if (slots_[dev].reprobe_dma_active && slots_[dev].slot_epoch == cohort_epoch_) {
                slots_[dev].reprobe_dma_entry_pending = false;
                if (members_mask_out != nullptr) {
                    *members_mask_out = slots_[dev].slot_members_mask;
                }
                return true;
            }
            slots_[dev].reprobe_dma_entry_pending = false;
            slots_[dev].reprobe_dma_active        = false;
            slots_[dev].slot_epoch                = 0u;
        }
        slots_[dev].reprobe_dma_want              = true;
        slots_[dev].want_ntok                     = probe_ntok;
        slots_[dev].reprobe_dma_done              = false;
        slots_[dev].reprobe_dma_standdown         = false;
        slots_[dev].reprobe_dma_restore_frac      = false;
        slots_[dev].reprobe_dma_want_return       = false;
        slots_[dev].reprobe_dma_backoff_flags     = REPROBE_BACKOFF_NONE;
        slots_[dev].pending_reprobe_backoff_flags = REPROBE_BACKOFF_NONE;
        slots_[dev].verdict_round                 = 0u;
        slots_[dev].pending_verdict               = VERDICT_WAIT;

        uint32_t evicted_mask = 0u;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (d == dev || !slots_[d].registered) {
                continue;
            }
            if (!is_live_for(dev, d, now_ns)) {
                clear_stale_slot(d);
                if (d < 32) {
                    evicted_mask |= (1u << d);
                }
                continue;
            }
            if (slots_[d].settled_dma) {
                continue;
            }
            if (slots_[d].pregate_dormant) {
                continue;
            }
            if (slots_[d].abort_pending || slots_[d].standdown_pending ||
                slots_[d].probing || slots_[d].confirming || slots_[d].reprobe_dma_active ||
                (slots_[d].verdict_round == round_id_ && slots_[d].pending_verdict != VERDICT_WAIT)) {
                if (evicted_peers_mask != nullptr) {
                    *evicted_peers_mask = evicted_mask;
                }
                return false;
            }
            if (!slots_[d].reprobe_dma_want) {
                if (evicted_peers_mask != nullptr) {
                    *evicted_peers_mask = evicted_mask;
                }
                return false;
            }
            if (probe_ntok > 0 && slots_[d].want_ntok > 0 && slots_[d].want_ntok != probe_ntok) {
                if (evicted_peers_mask != nullptr) {
                    *evicted_peers_mask = evicted_mask;
                }
                return false;
            }
        }
        if (evicted_peers_mask != nullptr) {
            *evicted_peers_mask = evicted_mask;
        }
        ++cohort_epoch_;
        if (cohort_epoch_ == 0u) {
            cohort_epoch_ = 1u;
        }
        const uint64_t entry_epoch = cohort_epoch_;
        uint32_t pmask = 0u;
        uint32_t mmask = (dev < 32) ? (1u << dev) : 0u;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (d == dev || !slots_[d].registered) {
                continue;
            }
            if (!is_live_for(dev, d, now_ns) || slots_[d].settled_dma) {
                continue;
            }
            if (slots_[d].reprobe_dma_want && !slots_[d].reprobe_dma_active && !slots_[d].abort_pending) {
                if (d < 32) {
                    pmask |= (1u << d);
                    mmask |= (1u << d);
                }
            }
        }
        slots_[dev].reprobe_dma_active        = true;
        slots_[dev].reprobe_dma_want          = false;
        slots_[dev].reprobe_dma_entry_pending = false;
        slots_[dev].slot_epoch                = entry_epoch;
        slots_[dev].slot_ntok                 = probe_ntok;
        slots_[dev].confirm_source_round      = round_id_;
        slots_[dev].slot_members_mask         = mmask;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (d != dev && d < 32 && ((pmask & (1u << d)) != 0u)) {
                slots_[d].reprobe_dma_active        = true;
                slots_[d].reprobe_dma_want          = false;
                slots_[d].reprobe_dma_entry_pending = true;
                slots_[d].slot_epoch                = entry_epoch;
                slots_[d].slot_ntok                 = probe_ntok > 0 ? probe_ntok : slots_[d].want_ntok;
                slots_[d].confirm_source_round      = round_id_;
                slots_[d].slot_members_mask         = mmask;
            }
        }
        if (released_peers_mask != nullptr) {
            *released_peers_mask = pmask;
        }
        if (members_mask_out != nullptr) {
            *members_mask_out = mmask;
        }
        return true;
    }

    // Coordinated REPROBE_DMA / REPROBE_DMA_RETURN exit verdict across all live reprobe_dma_active cohort peers.
    probe_verdict submit_reprobe_dma_result(
            int        dev,
            int64_t    now_ns,
            bool       want_standdown,
            bool       want_restore_frac,
            uint32_t * peer_mask_out = nullptr,
            bool       want_return   = false,
            uint8_t    backoff_flags = REPROBE_BACKOFF_NONE) noexcept {
        if (peer_mask_out != nullptr) {
            *peer_mask_out = 0u;
        }
        const bool want_backoff = want_restore_frac || (backoff_flags != REPROBE_BACKOFF_NONE);
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            if (want_return) { return VERDICT_CONFIRM; }
            return want_standdown ? VERDICT_DMA_ONLY
                                  : (want_backoff ? VERDICT_BACKOFF : VERDICT_ACTIVATE);
        }
        slots_[dev].last_seen_ns = now_ns;
        if (slots_[dev].abort_pending) {
            return VERDICT_ABORT_MISMATCH;
        }
        if (!slots_[dev].reprobe_dma_active) {
            return VERDICT_WAIT;
        }
        if (slots_[dev].slot_epoch != 0u && slots_[dev].slot_epoch != cohort_epoch_) {
            return VERDICT_ABORT_MISMATCH;
        }
        if (slots_[dev].verdict_round == round_id_ &&
            slots_[dev].pending_verdict != VERDICT_WAIT) {
            return slots_[dev].pending_verdict;
        }
        const uint64_t my_epoch = slots_[dev].slot_epoch;
        const uint8_t eff_backoff_flags = want_backoff
            ? ((backoff_flags != REPROBE_BACKOFF_NONE) ? backoff_flags : (uint8_t) REPROBE_BACKOFF_RESTORE_FRAC)
            : (uint8_t) REPROBE_BACKOFF_NONE;
        slots_[dev].reprobe_dma_done          = true;
        slots_[dev].reprobe_dma_standdown     = want_standdown;
        slots_[dev].reprobe_dma_restore_frac  = want_backoff;
        slots_[dev].reprobe_dma_want_return   = want_return;
        slots_[dev].reprobe_dma_backoff_flags = eff_backoff_flags;

        bool    any_return        = false;
        bool    any_standdown     = false;
        bool    any_restore_frac  = false;
        uint8_t agg_backoff_flags = REPROBE_BACKOFF_NONE;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (!slots_[d].registered || !slots_[d].reprobe_dma_active) {
                continue;
            }
            if (my_epoch != 0u && slots_[d].slot_epoch != 0u && slots_[d].slot_epoch != my_epoch) {
                continue;
            }
            if (d != dev && !is_live_for(dev, d, now_ns)) {
                continue;
            }
            if (!slots_[d].reprobe_dma_done) {
                return VERDICT_WAIT;
            }
            if (slots_[d].reprobe_dma_want_return) {
                any_return = true;
            }
            if (slots_[d].reprobe_dma_standdown) {
                any_standdown = true;
            }
            if (slots_[d].reprobe_dma_restore_frac) {
                any_restore_frac = true;
            }
            agg_backoff_flags = (uint8_t) (agg_backoff_flags | slots_[d].reprobe_dma_backoff_flags);
        }
        const probe_verdict v = any_return
            ? VERDICT_CONFIRM
            : (any_standdown ? VERDICT_DMA_ONLY
                             : (any_restore_frac ? VERDICT_BACKOFF : VERDICT_ACTIVATE));
        uint32_t pmask = 0u;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (!slots_[d].registered || !slots_[d].reprobe_dma_active) {
                continue;
            }
            if (my_epoch != 0u && slots_[d].slot_epoch != 0u && slots_[d].slot_epoch != my_epoch) {
                continue;
            }
            if (d != dev && !is_live_for(dev, d, now_ns)) {
                clear_stale_slot(d);
                continue;
            }
            slots_[d].pending_verdict               = v;
            slots_[d].pending_reprobe_backoff_flags = (v == VERDICT_BACKOFF) ? agg_backoff_flags : (uint8_t) REPROBE_BACKOFF_NONE;
            slots_[d].verdict_round                 = round_id_;
            if (d != dev && d < 32) {
                pmask |= (1u << d);
            }
        }
        round_verdict_issued_ = true;
        if (peer_mask_out != nullptr) {
            *peer_mask_out = pmask;
        }
        return v;
    }

    uint8_t peek_pending_reprobe_backoff_flags(int dev) const noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return REPROBE_BACKOFF_NONE;
        }
        if (slots_[dev].verdict_round != round_id_ || slots_[dev].pending_verdict != VERDICT_BACKOFF) {
            return REPROBE_BACKOFF_NONE;
        }
        return slots_[dev].pending_reprobe_backoff_flags;
    }

    void finish_reprobe_dma_return_transition(int dev) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return;
        }
        slots_[dev].reprobe_dma_done              = false;
        slots_[dev].reprobe_dma_standdown         = false;
        slots_[dev].reprobe_dma_restore_frac      = false;
        slots_[dev].reprobe_dma_want_return       = false;
        slots_[dev].reprobe_dma_backoff_flags     = REPROBE_BACKOFF_NONE;
        slots_[dev].pending_reprobe_backoff_flags = REPROBE_BACKOFF_NONE;
        slots_[dev].verdict_round                 = 0u;
        slots_[dev].pending_verdict               = VERDICT_WAIT;
        maybe_advance_round();
    }

    void finish_reprobe_dma_round(int dev, bool settled_dma) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return;
        }
        slots_[dev].reprobe_dma_want              = false;
        slots_[dev].reprobe_dma_entry_pending     = false;
        slots_[dev].reprobe_dma_active            = false;
        slots_[dev].reprobe_dma_done              = false;
        slots_[dev].reprobe_dma_standdown         = false;
        slots_[dev].reprobe_dma_restore_frac      = false;
        slots_[dev].reprobe_dma_want_return       = false;
        slots_[dev].reprobe_dma_backoff_flags     = REPROBE_BACKOFF_NONE;
        slots_[dev].pending_reprobe_backoff_flags = REPROBE_BACKOFF_NONE;
        slots_[dev].slot_epoch                    = 0u;
        slots_[dev].slot_ntok                     = 0;
        slots_[dev].confirm_source_round          = 0u;
        slots_[dev].slot_members_mask             = 0u;
        slots_[dev].verdict_round                 = 0u;
        slots_[dev].pending_verdict               = VERDICT_WAIT;
        slots_[dev].settled_dma                   = settled_dma;
        maybe_advance_round();
    }

    // Coordinated cohort-wide high-hit (95%) stand-down from any active/probe/confirm/reprobe state.
    // Assigns a single shared (epoch, round) to initiator and all live peers so graph invalidations
    // pair cleanly under 17d5 strict linkage with zero split-brain.
    bool request_standdown_abort(
            int        dev,
            int64_t    now_ns,
            uint32_t * peer_mask_out    = nullptr,
            uint64_t * epoch_out        = nullptr,
            uint64_t * round_out        = nullptr,
            uint32_t * members_mask_out = nullptr,
            bool       is_no_idle       = false) noexcept {
        if (peer_mask_out != nullptr) {
            *peer_mask_out = 0u;
        }
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return false;
        }
        slots_[dev].last_seen_ns = now_ns;
        uint64_t sd_epoch = slots_[dev].slot_epoch;
        if (sd_epoch == 0u) {
            ++cohort_epoch_;
            if (cohort_epoch_ == 0u) {
                cohort_epoch_ = 1u;
            }
            sd_epoch = cohort_epoch_;
        }
        const uint64_t sd_round = round_id_;

        uint32_t pmask = 0u;
        uint32_t mmask = (dev < 32) ? (1u << dev) : 0u;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (d == dev || !slots_[d].registered) {
                continue;
            }
            if (!is_live_for(dev, d, now_ns)) {
                clear_stale_slot(d);
                continue;
            }
            if (slots_[d].pregate_dormant) {
                continue;
            }
            if (slots_[d].settled_dma && !slots_[d].probing && !slots_[d].confirming &&
                !slots_[d].reprobe_dma_active && !slots_[d].want_probe) {
                continue;
            }
            if (d < 32) {
                pmask |= (1u << d);
                mmask |= (1u << d);
            }
        }
        slots_[dev].settled_dma          = true;
        slots_[dev].pre_probe_suppressed = true;
        clear_stale_slot(dev);
        for (int d = 0; d < kMaxDevs; ++d) {
            if (d != dev && d < 32 && ((pmask & (1u << d)) != 0u)) {
                slots_[d].settled_dma          = true;
                slots_[d].pre_probe_suppressed = true;
                clear_stale_slot(d);
                slots_[d].standdown_pending    = true;
                slots_[d].standdown_is_no_idle = is_no_idle;
                slots_[d].abort_epoch          = sd_epoch;
                slots_[d].abort_round          = sd_round;
                slots_[d].slot_members_mask    = mmask;
            }
        }
        ++cohort_epoch_;
        if (cohort_epoch_ == 0u) {
            cohort_epoch_ = 1u;
        }
        ++round_id_;
        if (round_id_ == 0u) {
            round_id_ = 1u;
        }
        round_verdict_issued_ = false;
        if (peer_mask_out != nullptr) {
            *peer_mask_out = pmask;
        }
        if (epoch_out != nullptr) {
            *epoch_out = sd_epoch;
        }
        if (round_out != nullptr) {
            *round_out = sd_round;
        }
        if (members_mask_out != nullptr) {
            *members_mask_out = mmask;
        }
        return true;
    }

    // Called when `dev` finishes measuring PROBE_CPU. Waits until all live probing peers finish,
    // then broadcasts a single unanimous cohort verdict (CONFIRM / BACKOFF / DMA_ONLY) to every
    // live probing member in the current round. Sets *peer_mask_out to peers receiving the verdict.
    probe_verdict submit_probe_result(
            int        dev,
            int64_t    now_ns,
            double     cpu_over_gpu_ratio,
            double     win_ratio,
            bool       can_backoff,
            double     backoff_max_loss_ratio,
            uint32_t * peer_mask_out = nullptr,
            double     cpu_avg_us    = 0.0,
            double     gpu_avg_us    = 0.0,
            double     worst_cap     = 1.02) noexcept {
        if (peer_mask_out != nullptr) {
            *peer_mask_out = 0u;
        }
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            if (cpu_over_gpu_ratio > 0.0 && cpu_over_gpu_ratio <= win_ratio) {
                return VERDICT_CONFIRM;
            }
            return (can_backoff && cpu_over_gpu_ratio <= backoff_max_loss_ratio)
                ? VERDICT_BACKOFF : VERDICT_DMA_ONLY;
        }
        slots_[dev].last_seen_ns = now_ns;

        if (slots_[dev].abort_pending) {
            return VERDICT_ABORT_MISMATCH;
        }
        if (!slots_[dev].probing) {
            return VERDICT_WAIT;
        }
        if (slots_[dev].slot_epoch != 0u && slots_[dev].slot_epoch != cohort_epoch_) {
            return VERDICT_ABORT_MISMATCH;
        }
        if (slots_[dev].verdict_round == round_id_ &&
            slots_[dev].pending_verdict != VERDICT_WAIT) {
            return slots_[dev].pending_verdict;
        }

        const uint64_t my_epoch = slots_[dev].slot_epoch;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (d != dev && slots_[d].registered && is_live_for(dev, d, now_ns) &&
                slots_[d].verdict_round == round_id_ &&
                slots_[d].pending_verdict != VERDICT_WAIT) {
                return VERDICT_WAIT;
            }
        }

        slots_[dev].probe_done       = true;
        slots_[dev].probe_ratio      = cpu_over_gpu_ratio;
        slots_[dev].probe_cpu_avg_us = cpu_avg_us;
        slots_[dev].probe_gpu_avg_us = gpu_avg_us;
        slots_[dev].can_backoff      = can_backoff;

        bool   all_win            = true;
        bool   all_backoff        = true;
        bool   all_have_latencies = true;
        double worst_ratio        = 0.0;
        double sum_ratio          = 0.0;
        double sum_cpu_us         = 0.0;
        double sum_gpu_us         = 0.0;
        int    n_members          = 0;

        for (int d = 0; d < kMaxDevs; ++d) {
            if (!slots_[d].registered || !slots_[d].probing) {
                continue;
            }
            if (my_epoch != 0u && slots_[d].slot_epoch != 0u && slots_[d].slot_epoch != my_epoch) {
                continue;
            }
            if (d != dev && !is_live_for(dev, d, now_ns)) {
                continue;
            }
            if (!slots_[d].probe_done) {
                return VERDICT_WAIT;
            }
            if (!(slots_[d].probe_ratio > 0.0 && slots_[d].probe_ratio <= win_ratio)) {
                all_win = false;
            }
            if (!slots_[d].can_backoff) {
                all_backoff = false;
            }
            if (slots_[d].probe_ratio > worst_ratio) {
                worst_ratio = slots_[d].probe_ratio;
            }
            if (slots_[d].probe_ratio > 0.0) {
                sum_ratio += slots_[d].probe_ratio;
            } else {
                sum_ratio += 999.0;
            }
            if (slots_[d].probe_cpu_avg_us > 0.0 && slots_[d].probe_gpu_avg_us > 0.0) {
                sum_cpu_us += slots_[d].probe_cpu_avg_us;
                sum_gpu_us += slots_[d].probe_gpu_avg_us;
            } else {
                all_have_latencies = false;
            }
            ++n_members;
        }

        const double agg_ratio = (all_have_latencies && sum_gpu_us > 0.0)
            ? (sum_cpu_us / sum_gpu_us)
            : ((n_members > 0) ? (sum_ratio / (double) n_members) : 999.0);
        const double eff_worst_cap = (all_have_latencies && worst_cap > 0.0) ? worst_cap : 1.0;
        // Multi-device cohort net win: aggregate speedup (latency-weighted when per-device
        // cpu/gpu averages are provided, else unweighted mean for legacy callers) meets the
        // full win_ratio threshold (e.g. <= 0.95) and NO individual device exceeds eff_worst_cap.
        const bool cohort_net_win = (n_members > 1) &&
                                    (agg_ratio > 0.0 && agg_ratio <= win_ratio) &&
                                    (worst_ratio > 0.0 && worst_ratio <= eff_worst_cap);

        probe_verdict v = VERDICT_DMA_ONLY;
        if (all_win || cohort_net_win) {
            v = VERDICT_CONFIRM;
        } else if (all_backoff && worst_ratio > 0.0 && worst_ratio <= backoff_max_loss_ratio) {
            v = VERDICT_BACKOFF;
        }

        uint32_t pmask = 0u;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (!slots_[d].registered || !slots_[d].probing) {
                continue;
            }
            if (my_epoch != 0u && slots_[d].slot_epoch != 0u && slots_[d].slot_epoch != my_epoch) {
                continue;
            }
            if (d != dev && !is_live_for(dev, d, now_ns)) {
                clear_stale_slot(d);
                continue;
            }
            slots_[d].pending_verdict = v;
            slots_[d].verdict_round   = round_id_;
            if (d != dev && d < 32) {
                pmask |= (1u << d);
            }
        }
        round_verdict_issued_ = true;
        if (peer_mask_out != nullptr) {
            *peer_mask_out = pmask;
        }
        return v;
    }

    // Called after a device consumes a non-WAIT probe verdict so it leaves the probing barrier cleanly.
    void finish_probe_round(
            int  dev,
            bool stay_probing_for_backoff,
            bool settled_dma,
            bool enter_confirm = false) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return;
        }
        if (enter_confirm) {
            slots_[dev].confirm_source_round = round_id_;
        }
        slots_[dev].probe_done       = false;
        slots_[dev].probe_ratio      = 0.0;
        slots_[dev].probe_cpu_avg_us = 0.0;
        slots_[dev].probe_gpu_avg_us = 0.0;
        slots_[dev].entry_pending    = false;
        slots_[dev].verdict_round   = 0u;
        slots_[dev].pending_verdict = VERDICT_WAIT;
        slots_[dev].want_probe      = stay_probing_for_backoff;
        slots_[dev].probing         = stay_probing_for_backoff;
        slots_[dev].confirming      = enter_confirm;
        slots_[dev].confirm_done    = false;
        slots_[dev].confirm_ok      = false;
        slots_[dev].settled_dma     = settled_dma;
        if (!stay_probing_for_backoff && !enter_confirm) {
            slots_[dev].slot_epoch           = 0u;
            slots_[dev].slot_ntok            = 0;
            slots_[dev].confirm_source_round = 0u;
            slots_[dev].slot_members_mask    = 0u;
        }
        maybe_advance_round();
    }

    // Called when `dev` finishes measuring CONFIRM_DMA (symmetric post-probe A2).
    // Waits until all live probing/confirming peers complete, then broadcasts a unanimous
    // VERDICT_ACTIVATE, VERDICT_BACKOFF (gray-zone single retry), or VERDICT_DMA_ONLY.
    probe_verdict submit_confirm_result(
            int        dev,
            int64_t    now_ns,
            bool       confirmed,
            uint32_t * peer_mask_out    = nullptr,
            double     ratio_a2         = 0.0,
            double     ratio_sym        = 0.0,
            double     win_ratio        = 0.0,
            double     cpu_avg_us       = 0.0,
            double     gpu_a2_avg_us    = 0.0,
            double     gpu_sym_avg_us   = 0.0,
            bool       can_gray_retry   = false,
            double     gray_zone_margin = 0.02,
            double     worst_a2_cap     = 1.02) noexcept {
        if (peer_mask_out != nullptr) {
            *peer_mask_out = 0u;
        }
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return confirmed ? VERDICT_ACTIVATE : VERDICT_DMA_ONLY;
        }
        slots_[dev].last_seen_ns = now_ns;

        if (slots_[dev].abort_pending) {
            return VERDICT_ABORT_MISMATCH;
        }
        if (!slots_[dev].confirming) {
            return VERDICT_WAIT;
        }
        if (slots_[dev].slot_epoch != 0u && slots_[dev].slot_epoch != cohort_epoch_) {
            return VERDICT_ABORT_MISMATCH;
        }
        if (slots_[dev].verdict_round == round_id_ &&
            slots_[dev].pending_verdict != VERDICT_WAIT) {
            return slots_[dev].pending_verdict;
        }

        const uint64_t my_epoch = slots_[dev].slot_epoch;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (d != dev && slots_[d].registered && is_live_for(dev, d, now_ns) &&
                slots_[d].verdict_round == round_id_ &&
                slots_[d].pending_verdict != VERDICT_WAIT) {
                return VERDICT_WAIT;
            }
        }

        slots_[dev].confirming             = true;
        slots_[dev].confirm_done           = true;
        slots_[dev].confirm_ok             = confirmed;
        slots_[dev].confirm_ratio_a2       = ratio_a2;
        slots_[dev].confirm_ratio_sym      = ratio_sym;
        slots_[dev].confirm_cpu_avg_us     = cpu_avg_us;
        slots_[dev].confirm_gpu_a2_avg_us  = gpu_a2_avg_us;
        slots_[dev].confirm_gpu_sym_avg_us = gpu_sym_avg_us;
        slots_[dev].confirm_can_gray_retry = can_gray_retry;

        bool   all_ok             = true;
        bool   all_have_ratios    = (win_ratio > 0.0);
        bool   all_have_latencies = true;
        bool   all_can_gray_retry = true;
        double sum_a2             = 0.0;
        double sum_sym            = 0.0;
        double sum_cpu_us         = 0.0;
        double sum_gpu_a2_us      = 0.0;
        double sum_gpu_sym_us     = 0.0;
        double worst_a2           = 0.0;
        double worst_sym          = 0.0;
        int    n_members          = 0;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (!slots_[d].registered) {
                continue;
            }
            if (my_epoch != 0u && slots_[d].slot_epoch != 0u && slots_[d].slot_epoch != my_epoch) {
                continue;
            }
            if (d != dev && !is_live_for(dev, d, now_ns)) {
                continue;
            }
            // Wait if a peer has not yet finished transitioning out of PROBE_CPU into CONFIRM_DMA.
            if (slots_[d].probing) {
                return VERDICT_WAIT;
            }
            if (!slots_[d].confirming) {
                continue;
            }
            if (!slots_[d].confirm_done) {
                return VERDICT_WAIT;
            }
            if (!slots_[d].confirm_ok) {
                all_ok = false;
            }
            if (!slots_[d].confirm_can_gray_retry) {
                all_can_gray_retry = false;
            }
            if (slots_[d].confirm_ratio_a2 > 0.0 && slots_[d].confirm_ratio_sym > 0.0) {
                sum_a2  += slots_[d].confirm_ratio_a2;
                sum_sym += slots_[d].confirm_ratio_sym;
                if (slots_[d].confirm_ratio_a2 > worst_a2) {
                    worst_a2 = slots_[d].confirm_ratio_a2;
                }
                if (slots_[d].confirm_ratio_sym > worst_sym) {
                    worst_sym = slots_[d].confirm_ratio_sym;
                }
            } else {
                all_have_ratios = false;
            }
            if (slots_[d].confirm_cpu_avg_us > 0.0 &&
                slots_[d].confirm_gpu_a2_avg_us > 0.0 &&
                slots_[d].confirm_gpu_sym_avg_us > 0.0) {
                sum_cpu_us     += slots_[d].confirm_cpu_avg_us;
                sum_gpu_a2_us  += slots_[d].confirm_gpu_a2_avg_us;
                sum_gpu_sym_us += slots_[d].confirm_gpu_sym_avg_us;
            } else {
                all_have_latencies = false;
            }
            ++n_members;
        }

        const double agg_a2 = (all_have_latencies && sum_gpu_a2_us > 0.0)
            ? (sum_cpu_us / sum_gpu_a2_us)
            : ((n_members > 0) ? (sum_a2 / (double) n_members) : 999.0);
        const double agg_sym = (all_have_latencies && sum_gpu_sym_us > 0.0)
            ? (sum_cpu_us / sum_gpu_sym_us)
            : ((n_members > 0) ? (sum_sym / (double) n_members) : 999.0);
        const double eff_worst_cap = all_have_latencies ? worst_a2_cap : 1.0;
        const bool cohort_net_confirm = (n_members > 1) && all_have_ratios &&
                                        (agg_a2 <= win_ratio && agg_sym <= win_ratio) &&
                                        (worst_a2 <= eff_worst_cap && worst_sym <= eff_worst_cap);
        const bool gray_zone_retry = !(all_ok || cohort_net_confirm) &&
                                     (n_members > 1) && all_have_ratios && all_can_gray_retry &&
                                     (worst_a2 <= 1.0 && worst_sym <= 1.0) &&
                                     (agg_a2 > win_ratio && agg_a2 <= win_ratio + gray_zone_margin);

        const probe_verdict v = (all_ok || cohort_net_confirm)
            ? VERDICT_ACTIVATE
            : (gray_zone_retry ? VERDICT_BACKOFF : VERDICT_DMA_ONLY);
        uint32_t pmask = 0u;
        for (int d = 0; d < kMaxDevs; ++d) {
            if (!slots_[d].registered || !slots_[d].confirming) {
                continue;
            }
            if (my_epoch != 0u && slots_[d].slot_epoch != 0u && slots_[d].slot_epoch != my_epoch) {
                continue;
            }
            if (d != dev && !is_live_for(dev, d, now_ns)) {
                clear_stale_slot(d);
                continue;
            }
            slots_[d].pending_verdict = v;
            slots_[d].verdict_round   = round_id_;
            if (d != dev && d < 32) {
                pmask |= (1u << d);
            }
        }
        round_verdict_issued_ = true;
        if (peer_mask_out != nullptr) {
            *peer_mask_out = pmask;
        }
        return v;
    }

    void finish_confirm_round(int dev, bool settled_dma, bool stay_confirming_for_retry = false) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return;
        }
        slots_[dev].confirming             = stay_confirming_for_retry;
        slots_[dev].confirm_done           = false;
        slots_[dev].confirm_ok             = false;
        slots_[dev].confirm_ratio_a2       = 0.0;
        slots_[dev].confirm_ratio_sym      = 0.0;
        slots_[dev].confirm_cpu_avg_us     = 0.0;
        slots_[dev].confirm_gpu_a2_avg_us  = 0.0;
        slots_[dev].confirm_gpu_sym_avg_us = 0.0;
        slots_[dev].confirm_can_gray_retry = false;
        slots_[dev].verdict_round          = 0u;
        slots_[dev].pending_verdict        = VERDICT_WAIT;
        if (!stay_confirming_for_retry) {
            slots_[dev].abort_pending        = false;
            slots_[dev].abort_is_drift       = false;
            slots_[dev].abort_ntok           = 0;
            slots_[dev].abort_epoch          = 0u;
            slots_[dev].abort_round          = 0u;
            slots_[dev].slot_epoch           = 0u;
            slots_[dev].slot_ntok            = 0;
            slots_[dev].confirm_source_round = 0u;
            slots_[dev].slot_members_mask    = 0u;
            slots_[dev].settled_dma          = settled_dma;
        }
        maybe_advance_round();
    }

    // Coordinated cohort-wide abort on sustained batch-size mismatch (or bounded CONFIRM_DMA
    // cold-start drift retry) during PROBE_CPU, CONFIRM_DMA, REPROBE_CPU, or REPROBE_DMA.
    // Preserves target_epoch and abort_round on all members so initiator and peers emit matching
    // (epoch, round) linkage under 17d5 strict parser before advancing cohort_epoch_ and round_id_.
    bool request_mismatch_abort(
            int        dev,
            int64_t    now_ns,
            int        new_ntok,
            uint32_t * peer_mask_out  = nullptr,
            bool       is_drift_abort = false) noexcept {
        if (peer_mask_out != nullptr) {
            *peer_mask_out = 0u;
        }
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return true;
        }
        slots_[dev].last_seen_ns = now_ns;
        if (slots_[dev].abort_pending) {
            return true;
        }
        if (!slots_[dev].probing && !slots_[dev].confirming && !slots_[dev].reprobe_dma_active) {
            return false;
        }
        if (slots_[dev].slot_epoch != 0u && slots_[dev].slot_epoch != cohort_epoch_) {
            return false;
        }

        const uint64_t target_epoch = slots_[dev].slot_epoch;
        const uint64_t target_round = round_id_;
        const uint32_t target_mmask = slots_[dev].slot_members_mask;
        const int      sanitized_nt = new_ntok > 0 ? new_ntok : 0;
        uint32_t       pmask        = 0u;

        for (int d = 0; d < kMaxDevs; ++d) {
            if (!slots_[d].registered) {
                continue;
            }
            const bool active_in_round = slots_[d].probing || slots_[d].confirming || slots_[d].reprobe_dma_active;
            const bool same_round = (d == dev) ||
                (active_in_round &&
                 (target_epoch == 0u || slots_[d].slot_epoch == 0u || slots_[d].slot_epoch == target_epoch));
            if (!same_round) {
                continue;
            }
            slots_[d].settled_dma               = false;
            slots_[d].pre_probe_suppressed      = false;
            slots_[d].want_probe                = false;
            slots_[d].want_suppress             = false;
            slots_[d].suppress_pending          = false;
            slots_[d].standdown_pending         = false;
            slots_[d].entry_pending             = false;
            slots_[d].probing                   = false;
            slots_[d].probe_done                = false;
            slots_[d].can_backoff               = false;
            slots_[d].probe_ratio               = 0.0;
            slots_[d].probe_cpu_avg_us          = 0.0;
            slots_[d].probe_gpu_avg_us          = 0.0;
            slots_[d].confirming                = false;
            slots_[d].confirm_done              = false;
            slots_[d].confirm_ok                = false;
            slots_[d].confirm_ratio_a2          = 0.0;
            slots_[d].confirm_ratio_sym         = 0.0;
            slots_[d].reprobe_dma_want              = false;
            slots_[d].reprobe_dma_entry_pending     = false;
            slots_[d].reprobe_dma_active            = false;
            slots_[d].reprobe_dma_done              = false;
            slots_[d].reprobe_dma_standdown         = false;
            slots_[d].reprobe_dma_restore_frac      = false;
            slots_[d].reprobe_dma_want_return       = false;
            slots_[d].reprobe_dma_backoff_flags     = REPROBE_BACKOFF_NONE;
            slots_[d].pending_reprobe_backoff_flags = REPROBE_BACKOFF_NONE;
            slots_[d].verdict_round                 = 0u;
            slots_[d].pending_verdict               = VERDICT_WAIT;
            slots_[d].slot_epoch                = 0u;
            slots_[d].slot_ntok                 = 0;
            slots_[d].confirm_source_round      = 0u;
            slots_[d].abort_pending             = true;
            slots_[d].abort_is_drift            = is_drift_abort;
            slots_[d].abort_ntok                = sanitized_nt;
            slots_[d].abort_epoch               = target_epoch;
            slots_[d].abort_round               = target_round;
            slots_[d].slot_members_mask         = target_mmask;
            if (d != dev && d < 32) {
                pmask |= (1u << d);
            }
        }

        ++cohort_epoch_;
        if (cohort_epoch_ == 0u) {
            cohort_epoch_ = 1u;
        }
        ++round_id_;
        if (round_id_ == 0u) {
            round_id_ = 1u;
        }
        round_verdict_issued_ = false;
        if (peer_mask_out != nullptr) {
            *peer_mask_out = pmask;
        }
        return true;
    }

    void finish_abort_round(int dev) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return;
        }
        slots_[dev].settled_dma          = false;
        slots_[dev].pre_probe_suppressed = false;
        clear_stale_slot(dev);
    }

    // Cancel a pending barrier wait when CLEAN_DMA_BASE restarts (e.g. ntok change or warmup drift)
    // so a peer cannot release this device before its fresh clean-DMA baseline completes.
    void cancel_probe_wait(int dev) noexcept {
        if (dev < 0 || dev >= kMaxDevs || !slots_[dev].registered) {
            return;
        }
        if (!slots_[dev].probing && !slots_[dev].confirming && !slots_[dev].reprobe_dma_active) {
            slots_[dev].want_probe    = false;
            slots_[dev].want_ntok     = 0;
            slots_[dev].want_suppress = false;
        }
    }

private:
    struct dev_slot {
        bool          registered                = false;
        bool          settled_dma               = false;
        bool          want_probe                = false;
        bool          want_suppress             = false;
        bool          pre_probe_suppressed      = false;
        bool          suppress_pending          = false;
        bool          standdown_pending         = false;
        bool          standdown_is_no_idle      = false;
        bool          pregate_dormant           = false;
        bool          pregate_admit_pending     = false;
        moe_cpu_pool_pregate_tier pregate_admit_tier = MOE_CPU_PREGATE_TIER_NONE;
        double        pregate_admit_min_gain    = 0.0;
        bool          entry_pending             = false;
        bool          probing                   = false;
        bool          probe_done                = false;
        bool          can_backoff               = false;
        bool          confirming                = false;
        bool          confirm_done              = false;
        bool          confirm_ok                = false;
        bool          confirm_can_gray_retry    = false;
        bool          reprobe_dma_want              = false;
        bool          reprobe_dma_entry_pending     = false;
        bool          reprobe_dma_active            = false;
        bool          reprobe_dma_done              = false;
        bool          reprobe_dma_standdown         = false;
        bool          reprobe_dma_restore_frac      = false;
        bool          reprobe_dma_want_return       = false;
        uint8_t       reprobe_dma_backoff_flags     = REPROBE_BACKOFF_NONE;
        uint8_t       pending_reprobe_backoff_flags = REPROBE_BACKOFF_NONE;
        bool          abort_pending             = false;
        bool          abort_is_drift            = false;
        bool          seen_decode               = false;
        bool          burst_tracked             = false;
        bool          in_decode_burst           = false;
        int           abort_ntok                = 0;
        int           last_ntok                 = 0;
        int           want_ntok                 = 0;
        int           slot_ntok                 = 0;
        int32_t       burst_passes              = 0;
        int64_t       last_seen_ns              = 0;
        int64_t       burst_start_ns            = 0;
        int64_t       ema_pass_ns               = 0;
        double        probe_ratio               = 0.0;
        double        probe_cpu_avg_us          = 0.0;
        double        probe_gpu_avg_us          = 0.0;
        double        confirm_ratio_a2          = 0.0;
        double        confirm_ratio_sym         = 0.0;
        double        confirm_cpu_avg_us        = 0.0;
        double        confirm_gpu_a2_avg_us     = 0.0;
        double        confirm_gpu_sym_avg_us    = 0.0;
        uint64_t      slot_epoch                = 0u;
        uint64_t      abort_epoch               = 0u;
        uint64_t      abort_round               = 0u;
        uint64_t      confirm_source_round      = 0u;
        uint64_t      verdict_round             = 0u;
        uint32_t      slot_members_mask         = 0u;
        probe_verdict pending_verdict           = VERDICT_WAIT;
    };

    void clear_stale_slot(int d) noexcept {
        slots_[d].want_probe                = false;
        slots_[d].want_suppress             = false;
        slots_[d].suppress_pending          = false;
        slots_[d].standdown_pending         = false;
        slots_[d].standdown_is_no_idle      = false;
        slots_[d].entry_pending             = false;
        slots_[d].probing                   = false;
        slots_[d].probe_done                = false;
        slots_[d].can_backoff               = false;
        slots_[d].probe_ratio               = 0.0;
        slots_[d].probe_cpu_avg_us          = 0.0;
        slots_[d].probe_gpu_avg_us          = 0.0;
        slots_[d].confirming                = false;
        slots_[d].confirm_done              = false;
        slots_[d].confirm_ok                = false;
        slots_[d].confirm_can_gray_retry    = false;
        slots_[d].confirm_ratio_a2          = 0.0;
        slots_[d].confirm_ratio_sym         = 0.0;
        slots_[d].confirm_cpu_avg_us        = 0.0;
        slots_[d].confirm_gpu_a2_avg_us     = 0.0;
        slots_[d].confirm_gpu_sym_avg_us    = 0.0;
        slots_[d].reprobe_dma_want              = false;
        slots_[d].reprobe_dma_entry_pending     = false;
        slots_[d].reprobe_dma_active            = false;
        slots_[d].reprobe_dma_done              = false;
        slots_[d].reprobe_dma_standdown         = false;
        slots_[d].reprobe_dma_restore_frac      = false;
        slots_[d].reprobe_dma_want_return       = false;
        slots_[d].reprobe_dma_backoff_flags     = REPROBE_BACKOFF_NONE;
        slots_[d].pending_reprobe_backoff_flags = REPROBE_BACKOFF_NONE;
        slots_[d].abort_pending             = false;
        slots_[d].abort_is_drift            = false;
        slots_[d].abort_ntok                = 0;
        slots_[d].want_ntok                 = 0;
        slots_[d].slot_ntok                 = 0;
        slots_[d].abort_epoch               = 0u;
        slots_[d].abort_round               = 0u;
        slots_[d].confirm_source_round      = 0u;
        slots_[d].slot_epoch                = 0u;
        slots_[d].slot_members_mask         = 0u;
        slots_[d].verdict_round             = 0u;
        slots_[d].pending_verdict           = VERDICT_WAIT;
    }

    void maybe_advance_round() noexcept {
        if (!round_verdict_issued_) {
            return;
        }
        for (int d = 0; d < kMaxDevs; ++d) {
            if (slots_[d].registered && slots_[d].verdict_round == round_id_) {
                return;
            }
        }
        round_verdict_issued_ = false;
        ++round_id_;
        if (round_id_ == 0u) {
            round_id_ = 1u;
        }
    }

    int64_t effective_liveness_ns_for(int requester) const noexcept {
        int64_t eff = liveness_ns_;
        if (requester >= 0 && requester < kMaxDevs && slots_[requester].registered &&
            slots_[requester].burst_tracked && slots_[requester].ema_pass_ns > 0) {
            const int64_t serial_win = slots_[requester].ema_pass_ns * kSerialPassWindow;
            const int64_t cap_ns     = liveness_ns_ * kMaxSerialFactor;
            if (serial_win > eff) {
                eff = serial_win < cap_ns ? serial_win : cap_ns;
            }
        }
        return eff;
    }

    bool is_live_for(int requester, int d, int64_t now_ns) const noexcept {
        if (d < 0 || d >= kMaxDevs || !slots_[d].registered) {
            return false;
        }
        if (slots_[d].last_seen_ns <= 0 || now_ns <= 0) {
            return true;
        }
        const int64_t peer_age_ns = now_ns - slots_[d].last_seen_ns;
        if (peer_age_ns <= liveness_ns_) {
            return true;
        }
        if (requester < 0 || requester >= kMaxDevs || !slots_[requester].registered ||
            !slots_[requester].burst_tracked) {
            return false;
        }
        int64_t req_win = effective_liveness_ns_for(requester);
        if (!slots_[d].seen_decode) {
            const int64_t cap_ns = liveness_ns_ * kMaxSerialFactor;
            const int64_t dbl    = req_win * 2LL;
            req_win = dbl < cap_ns ? dbl : cap_ns;
        }
        if (peer_age_ns <= req_win) {
            return true;
        }
        if (!slots_[requester].in_decode_burst || slots_[requester].burst_start_ns <= 0) {
            return true;
        }
        const int64_t active_burst_ns = now_ns - slots_[requester].burst_start_ns;
        if (active_burst_ns < req_win) {
            return true;
        }
        const int64_t ema = slots_[requester].ema_pass_ns > 1000000LL
            ? slots_[requester].ema_pass_ns : 1000000LL;
        int64_t min_passes = (req_win / ema) / 2LL;
        if (min_passes < 8LL) {
            min_passes = 8LL;
        }
        if ((int64_t) slots_[requester].burst_passes < min_passes) {
            return true;
        }
        return false;
    }

    bool is_live(int d, int64_t now_ns) const noexcept {
        if (slots_[d].last_seen_ns <= 0 || now_ns <= 0) {
            return true;
        }
        return (now_ns - slots_[d].last_seen_ns) <= liveness_ns_;
    }

    dev_slot slots_[kMaxDevs]{};
    int64_t  liveness_ns_          = kDefaultLivenessNs;
    uint64_t round_id_             = 1u;
    uint64_t cohort_epoch_         = 1u;
    bool     round_verdict_issued_ = false;
};

// Clean-graph-first, symmetric A1-B-A2 end-to-end wall-step benefit oracle for AUTO mode
// (pure C++17, zero allocations). Measures true clean-graph DMA (A1) before wiring CPU-pool
// nodes (B), keeps refreshing A1 via a rolling window while waiting at the cohort barrier,
// and requires a post-probe clean-DMA confirmation (A2) before activating STEADY_ACTIVE so
// monotonic warmup/cache-fill/graph-capture ramps never cause false activation.
class moe_cpu_pool_wallstep_oracle {
public:
    void configure(bool                       enable,
                   double                     cand_pcie_frac,
                   int                        max_decode_rows = 4,
                   double                     cpu_bench_gbs   = 0.0,
                   double                     link_gbs        = 0.0,
                   moe_cpu_pool_oracle_params params          = {},
                   int                        active_devices  = 1) noexcept {
        reset();
        params_          = params;
        max_decode_rows_ = max_decode_rows > 0 ? max_decode_rows : 4;
        cpu_bench_gbs_   = cpu_bench_gbs > 0.0 ? cpu_bench_gbs : 0.0;
        link_gbs_        = link_gbs > 0.0 ? link_gbs : 0.0;
        active_devices_  = active_devices > 1 ? active_devices : 1;
        if (!enable) {
            return;
        }
        enabled_                    = true;
        cand_pcie_frac_             = cpu_oracle_clamp_cand_frac(cand_pcie_frac);
        active_win_pcie_frac_       = cand_pcie_frac_;
        reprobe_frac_recovery_tried_ = false;
        cand_q16_                   = moe_cpu_pool_pcie_frac_to_q16(cand_pcie_frac_);
        state_                      = params_.pregate.enabled
            ? MOE_CPU_ORACLE_PREGATE_DORMANT
            : MOE_CPU_ORACLE_WARMUP;
        // Clean-graph-first: PREGATE_DORMANT & WARMUP run on clean DMA graph (zero CPU-pool nodes, live_pcie_q16=65536).
        live_pcie_q16_              = 65536u;
        dma_reprobe_cooldown_us_    = params_.reprobe_min_wall_us;
        active_reprobe_cooldown_us_ = params_.reprobe_min_wall_us;
    }

    void reset() noexcept {
        enabled_                    = false;
        state_                      = MOE_CPU_ORACLE_DISABLED;
        params_                     = {};
        max_decode_rows_            = 4;
        active_devices_             = 1;
        cpu_bench_gbs_              = 0.0;
        observed_cpu_gbs_           = 0.0;
        link_gbs_                   = 0.0;
        cand_pcie_frac_             = 0.25;
        active_win_pcie_frac_       = 0.25;
        reprobe_frac_recovery_tried_ = false;
        cand_q16_                   = 16384u;
        live_pcie_q16_              = 65536u;
        backoff_tried_              = false;
        drift_retry_used_           = false;
        drift_retries_              = 0;
        confirm_drift_retries_      = 0;
        probe_ntok_                 = 0;
        ntok_mismatch_streak_       = 0;
        has_last_decode_ts_         = false;
        last_decode_ns_             = 0;
        warmup_passes_              = 0;
        warmup_wall_us_             = 0.0;
        clean_block_idx_            = 0;
        clean_c1_passes_            = 0;
        clean_c1_wall_us_           = 0.0;
        clean_c2_passes_            = 0;
        clean_c2_wall_us_           = 0.0;
        clean_roll_passes_          = 0;
        clean_roll_wall_us_         = 0.0;
        clean_base_passes_          = 0;
        clean_base_avg_us_          = 0.0;
        clean_base_ready_           = false;
        prev_drift_a2_us_           = 0.0;
        in_discard_                 = false;
        discard_passes_             = 0;
        discard_wall_us_            = 0.0;
        probe_cpu_passes_           = 0;
        probe_cpu_wall_us_          = 0.0;
        probe_cpu_done_             = false;
        probe_cpu_avg_us_           = 0.0;
        confirm_passes_             = 0;
        confirm_wall_us_            = 0.0;
        confirm_done_                     = false;
        confirm_avg_us_                   = 0.0;
        confirm_gray_retry_used_          = false;
        steady_passes_                    = 0;
        steady_wall_us_                   = 0.0;
        pending_skipped_passes_           = 0;
        last_steady_refine_ns_            = 0;
        cur_win_passes_                   = 0;
        cur_win_wall_us_                  = 0.0;
        prev_win_passes_                  = 0;
        prev_win_wall_us_                 = 0.0;
        baseline_passes_                  = 0;
        baseline_wall_us_                 = 0.0;
        baseline_avg_us_                  = 0.0;
        reprobe_passes_                   = 0;
        reprobe_wall_us_                  = 0.0;
        reprobe_waiting_                  = false;
        reprobe_done_                     = false;
        reprobe_cpu_avg_us_               = 0.0;
        reprobe_return_passes_            = 0;
        reprobe_return_wall_us_           = 0.0;
        reprobe_return_done_              = false;
        reprobe_return_avg_us_            = 0.0;
        reprobe_last_drift_inconclusive_  = false;
        reprobe_last_slow_sym_            = false;
        reprobe_last_want_restore_        = false;
        last_avg_gpu_us_                  = 0.0;
        last_avg_cpu_us_                  = 0.0;
        decisions_                        = 0;
        reprobes_                         = 0;
        consecutive_dma_wins_             = 0;
        consecutive_clear_losses_         = 0;
        last_loss_hit_rate_               = -1.0;
        dma_reprobe_cooldown_us_          = 30000000.0;
        active_reprobe_cooldown_us_       = 30000000.0;
        reprobe_dma_slow_streak_          = 0;
        saved_active_reprobe_cooldown_us_ = 0.0;
        pregate_tier_                     = MOE_CPU_PREGATE_TIER_NONE;
        pregate_active_min_gain_          = 0.0;
        pregate_admitted_                 = false;
        pregate_admits_                   = 0;
        pregate_cpu_bench_calls_          = 0;
        no_idle_cores_yields_             = 0;
        no_idle_streak_                   = 0;
        no_idle_yield_blocked_            = false;
        pregate_has_idle_sample_          = false;
        last_ext_cpu_busy_                = 0.0;
        last_ext_cpu_sample_seq_          = 0u;
        avail_idle_cores_                 = 0;
        active_threads_                   = 0;
        pregate_total_cores_              = 0;
        pregate_configured_threads_       = 0;
        pregate_l1_slots_                 = 0;
        pregate_l2_cap_                   = 0;
        pregate_total_experts_            = 0;
        pregate_n_ovf_tables_             = 0;
        prev_pregate_est_tokens_          = 0;
        prev_pregate_cum_l2_mib_          = 0.0;
        prev_pregate_cum_l3_mib_          = 0.0;
        pregate_l2_excess_mib_            = 0.0;
        pregate_l3_excess_mib_            = 0.0;
        ext_cpu_sampler_                  = nullptr;
        ext_cpu_sampler_ud_               = nullptr;
    }

    void set_pregate_host_budget(int total_cores, int configured_pool_threads) noexcept {
        pregate_total_cores_        = total_cores > 0 ? total_cores : 0;
        pregate_configured_threads_ = configured_pool_threads > 0 ? configured_pool_threads : 0;
        if (pregate_configured_threads_ > 0 && active_threads_ > pregate_configured_threads_) {
            active_threads_ = pregate_configured_threads_;
        }
    }

    void set_pregate_static_counts(int64_t l1_slots, int64_t l2_cap, int64_t tot_experts, int n_ovf_tables) noexcept {
        pregate_l1_slots_      = l1_slots > 0 ? l1_slots : 0;
        pregate_l2_cap_        = l2_cap > 0 ? l2_cap : 0;
        pregate_total_experts_ = tot_experts > 0 ? tot_experts : 0;
        pregate_n_ovf_tables_  = n_ovf_tables > 0 ? n_ovf_tables : 0;
    }

    void set_ext_cpu_sampler(moe_cpu_ext_cpu_sampler_fn fn, void * user_data = nullptr) noexcept {
        ext_cpu_sampler_    = fn;
        ext_cpu_sampler_ud_ = user_data;
    }

    void complete_pregate_bench(double cpu_bench_gbs, double cand_pcie_frac, int active_devices = -1) noexcept {
        if (cpu_bench_gbs > 0.0) {
            cpu_bench_gbs_ = cpu_bench_gbs;
        }
        if (active_devices > 0) {
            active_devices_ = active_devices > 1 ? active_devices : 1;
        }
        if (cand_pcie_frac > 0.0) {
            cand_pcie_frac_       = cpu_oracle_clamp_cand_frac(cand_pcie_frac);
            active_win_pcie_frac_ = cand_pcie_frac_;
            cand_q16_             = moe_cpu_pool_pcie_frac_to_q16(cand_pcie_frac_);
        }
    }

    void set_link_gbs(double gbs) noexcept {
        if (gbs > 0.0) {
            link_gbs_ = gbs;
        }
    }

    void set_observed_cpu_gbs(double gbs) noexcept {
        if (gbs > 0.0) {
            observed_cpu_gbs_ = gbs;
        }
    }

    void set_active_devices(int n_devs) noexcept {
        active_devices_ = n_devs > 1 ? n_devs : 1;
    }

    double effective_cpu_gbs() const noexcept {
        if (observed_cpu_gbs_ > 0.0) {
            return observed_cpu_gbs_;
        }
        if (cpu_bench_gbs_ > 0.0) {
            return cpu_bench_gbs_ / (double) (active_devices_ > 1 ? active_devices_ : 1);
        }
        return 0.0;
    }

    bool is_slow_cpu() const noexcept {
        const double eff = effective_cpu_gbs();
        return eff > 0.0 && link_gbs_ > 0.0 && eff < link_gbs_ * params_.slow_cpu_link_ratio;
    }

    // Hit-rate-aware slow-CPU suppression (17kperf v5):
    // - Unconditionally slow when eff_cpu < slow_cpu_hard_link_ratio * link (0.50x).
    // - For marginal CPU (0.50x..0.85x link, e.g. lockstep strided multi-GPU), suppress futile
    //   probing in moderate/high-hit regimes (recent_hit >= 45%) while preserving real ABBA
    //   probing and dynamic regime-shift recovery in heavy-miss regimes (recent_hit < 45%).
    bool is_slow_cpu_for_hit(double recent_hit_rate) const noexcept {
        const double eff = effective_cpu_gbs();
        if (!(eff > 0.0 && link_gbs_ > 0.0)) {
            return false;
        }
        if (eff < link_gbs_ * params_.slow_cpu_hard_link_ratio) {
            return true;
        }
        if (eff < link_gbs_ * params_.slow_cpu_link_ratio) {
            return recent_hit_rate >= params_.slow_cpu_low_hit_probe_rate;
        }
        return false;
    }

    double effective_high_hit_reactivate_rate() const noexcept {
        return (active_devices_ > 1)
            ? std::min(params_.high_hit_reactivate_rate, params_.multi_dev_high_hit_suppress_rate)
            : params_.high_hit_reactivate_rate;
    }

    double effective_abba_win_ratio() const noexcept {
        if (pregate_tier_ != MOE_CPU_PREGATE_TIER_NONE && pregate_active_min_gain_ > 0.0) {
            return 1.0 - pregate_active_min_gain_;
        }
        return (active_devices_ > 1)
            ? std::min(params_.abba_win_ratio, params_.multi_dev_abba_win_ratio)
            : params_.abba_win_ratio;
    }

    double effective_reprobe_reactivate_ratio() const noexcept {
        if (pregate_tier_ != MOE_CPU_PREGATE_TIER_NONE && pregate_active_min_gain_ > 0.0) {
            return 1.0 - pregate_active_min_gain_;
        }
        return params_.reprobe_reactivate_ratio;
    }

    double effective_backoff_max_loss_ratio() const noexcept {
        return (active_devices_ > 1)
            ? std::min(params_.backoff_max_loss_ratio, params_.multi_dev_backoff_max_loss_ratio)
            : params_.backoff_max_loss_ratio;
    }

    double effective_probe_min_wall_us() const noexcept {
        return (active_devices_ > 1)
            ? std::min(2.0 * params_.block_min_wall_us, params_.multi_dev_probe_min_wall_us)
            : (2.0 * params_.block_min_wall_us);
    }

    double effective_confirm_measure_wall_us() const noexcept {
        if (active_devices_ > 1 && params_.multi_dev_confirm_measure_wall_us > 0.0) {
            // Preserve explicit short synthetic test overrides (< default 250 ms) unless
            // multi_dev_confirm_measure_wall_us is set even lower.
            if (params_.confirm_measure_wall_us > 0.0 && params_.confirm_measure_wall_us < 250000.0) {
                return std::min(params_.confirm_measure_wall_us, params_.multi_dev_confirm_measure_wall_us);
            }
            return std::max(params_.confirm_measure_wall_us, params_.multi_dev_confirm_measure_wall_us);
        }
        return params_.confirm_measure_wall_us;
    }

    bool                      enabled()                    const noexcept { return enabled_; }
    moe_cpu_pool_oracle_state state()                      const noexcept { return state_; }
    uint32_t                  live_pcie_q16()              const noexcept { return live_pcie_q16_; }
    double                    current_pcie_frac()          const noexcept { return (double) live_pcie_q16_ / 65536.0; }
    double                    cand_pcie_frac()             const noexcept { return cand_pcie_frac_; }
    double                    active_win_pcie_frac()       const noexcept { return active_win_pcie_frac_; }
    double                    last_avg_gpu_us()            const noexcept { return last_avg_gpu_us_; }
    double                    last_avg_cpu_us()            const noexcept { return last_avg_cpu_us_; }
    double                    clean_base_avg_us()          const noexcept { return clean_base_avg_us_; }
    double                    observed_cpu_gbs()           const noexcept { return observed_cpu_gbs_; }
    double                    dma_reprobe_cooldown_us()    const noexcept { return dma_reprobe_cooldown_us_; }
    double                    active_reprobe_cooldown_us() const noexcept { return active_reprobe_cooldown_us_; }
    int                       active_devices()             const noexcept { return active_devices_; }
    int                       decisions()                  const noexcept { return decisions_; }
    int                       reprobes()                   const noexcept { return reprobes_; }
    int                       consecutive_dma_wins()       const noexcept { return consecutive_dma_wins_; }
    int                       consecutive_clear_losses()   const noexcept { return consecutive_clear_losses_; }
    int                       drift_retries()              const noexcept { return drift_retries_; }
    int                       confirm_drift_retries()      const noexcept { return confirm_drift_retries_; }
    int                       probe_ntok()                 const noexcept { return probe_ntok_; }
    bool                      backoff_tried()              const noexcept { return backoff_tried_; }
    bool                      drift_retry_used()           const noexcept { return drift_retry_used_; }
    bool                      clean_base_ready()           const noexcept { return clean_base_ready_; }
    bool                      reprobe_waiting()            const noexcept { return reprobe_waiting_; }
    int                       reprobe_dma_slow_streak()    const noexcept { return reprobe_dma_slow_streak_; }
    double                    steady_wall_us()             const noexcept { return steady_wall_us_; }
    double                    baseline_avg_us()            const noexcept { return baseline_avg_us_; }
    moe_cpu_pool_pregate_tier pregate_tier()               const noexcept { return pregate_tier_; }
    double                    pregate_active_min_gain()    const noexcept { return pregate_active_min_gain_; }
    bool                      pregate_admitted()           const noexcept { return pregate_admitted_; }
    int                       pregate_admits()             const noexcept { return pregate_admits_; }
    int                       pregate_cpu_bench_calls()    const noexcept { return pregate_cpu_bench_calls_; }
    int                       no_idle_cores_yields()       const noexcept { return no_idle_cores_yields_; }
    bool                      no_idle_yield_blocked()      const noexcept { return no_idle_yield_blocked_; }
    double                    last_ext_cpu_busy()          const noexcept { return last_ext_cpu_busy_; }
    int                       avail_idle_cores()           const noexcept { return avail_idle_cores_; }
    int                       active_threads()             const noexcept { return active_threads_; }
    int                       pregate_total_cores()        const noexcept { return pregate_total_cores_; }
    int                       pregate_configured_threads() const noexcept { return pregate_configured_threads_; }
    double                    pregate_l2_excess_mib()      const noexcept { return pregate_l2_excess_mib_; }
    double                    pregate_l3_excess_mib()      const noexcept { return pregate_l3_excess_mib_; }
    bool                      would_suppress_reprobe_cpu(double recent_hit_rate) const noexcept {
        const bool suppress_hit     = (recent_hit_rate >= effective_high_hit_reactivate_rate());
        const bool suppress_slow    = is_slow_cpu_for_hit(recent_hit_rate);
        const bool suppress_loss    = (params_.max_clear_dma_losses > 0 &&
                                       consecutive_clear_losses_ >= params_.max_clear_dma_losses);
        const bool suppress_no_idle = params_.pregate.enabled &&
                                      (no_idle_yield_blocked_ ||
                                       (pregate_has_idle_sample_ && avail_idle_cores_ < params_.pregate.min_idle_cores));
        return suppress_hit || suppress_slow || suppress_loss || suppress_no_idle;
    }
    bool                      settled_fast_skip_eligible(double recent_hit_rate) const noexcept {
        if (state_ != MOE_CPU_ORACLE_STEADY_DMA_ONLY || reprobe_waiting_) {
            return false;
        }
        if (steady_wall_us_ + 2000000.0 < dma_reprobe_cooldown_us_) {
            return true;
        }
        // 17kperf v6: when reprobe is already suppressed by high-hit / slow-CPU / loss-cap,
        // stay in fast-skip across the cooldown tail instead of burning 2 s of unskipped locks
        // collecting a baseline that will never trigger REPROBE_CPU. Dropping hit_rate below gate
        // immediately exits fast-skip and collects a clean single-pass baseline before reprobing.
        return recent_hit_rate >= 0.0 && would_suppress_reprobe_cpu(recent_hit_rate);
    }
    void                      note_skipped_steady_passes(int64_t n) noexcept {
        if (state_ == MOE_CPU_ORACLE_STEADY_DMA_ONLY && n > 0) {
            steady_passes_          += n;
            pending_skipped_passes_ += n;
        }
    }

    bool set_cand_pcie_frac(double frac) noexcept {
        if (!enabled_) {
            return false;
        }
        const double   clamped  = cpu_oracle_clamp_cand_frac(frac);
        const uint32_t next_q16 = moe_cpu_pool_pcie_frac_to_q16(clamped);
        cand_pcie_frac_ = clamped;
        cand_q16_       = next_q16;
        if (state_ == MOE_CPU_ORACLE_STEADY_ACTIVE && live_pcie_q16_ != next_q16) {
            live_pcie_q16_ = next_q16;
            return true;
        }
        return false;
    }

    // R5: Guarded steady-state pcie_frac refinement to prevent positive-feedback fragmentation
    // collapse (e.g. pushing winning frac 0.10 -> 0.80 as tiny CPU batches report low GB/s).
    // 17kperf: When now_ns > 0 (production callers), enforce dwell interval and deadband against
    // cand_pcie_frac_ to eliminate rapid 0.3 s oscillation while preserving backward-compatible
    // unit-test semantics for now_ns == 0.
    bool refine_steady_pcie_frac(double frac, double observed_cpu_gbs = 0.0, int64_t now_ns = 0) noexcept {
        if (!enabled_ || state_ != MOE_CPU_ORACLE_STEADY_ACTIVE) {
            return false;
        }
        double target = cpu_oracle_clamp_cand_frac(frac);
        if (target > cand_pcie_frac_) {
            if (cpu_bench_gbs_ > 0.0 && observed_cpu_gbs > 0.0 &&
                params_.steady_refine_min_cpu_bench_ratio > 0.0 &&
                observed_cpu_gbs < cpu_bench_gbs_ * params_.steady_refine_min_cpu_bench_ratio) {
                return false;
            }
            if (params_.steady_refine_max_upward_delta > 0.0) {
                const double max_frac = cpu_oracle_clamp_cand_frac(
                        active_win_pcie_frac_ + params_.steady_refine_max_upward_delta);
                if (target > max_frac) {
                    target = max_frac;
                }
            }
            if (target <= cand_pcie_frac_ + 1e-6) {
                return false;
            }
        }
        if (now_ns > 0) {
            if (params_.steady_refine_min_delta > 0.0 &&
                std::fabs(target - cand_pcie_frac_) < params_.steady_refine_min_delta) {
                return false;
            }
            if (last_steady_refine_ns_ > 0 && now_ns > last_steady_refine_ns_ &&
                params_.steady_refine_min_interval_us > 0.0 &&
                (double) (now_ns - last_steady_refine_ns_) * 1e-3 < params_.steady_refine_min_interval_us) {
                return false;
            }
        }
        if (!set_cand_pcie_frac(target)) {
            return false;
        }
        if (now_ns > 0) {
            last_steady_refine_ns_ = now_ns;
        }
        return true;
    }

    // Idempotent immediate cohort transition commit for a peer device whose barrier entry or
    // unanimous verdict was just released by another GPU in the same process. Resets the peer's
    // inter-token timestamp anchor so the idle gap never contaminates the new phase.
    template <int kMaxDevs>
    moe_cpu_pool_oracle_decision commit_cohort_transition(
            int64_t                                     now_ns,
            int                                         dev_id,
            moe_cpu_pool_cohort_coordinator<kMaxDevs> * coord,
            double                                      recent_hit_rate = -1.0,
            const moe_cpu_pool_pregate_telemetry *      pregate         = nullptr) noexcept {
        const int entry_active_threads = active_threads_;
        moe_cpu_pool_oracle_decision out = commit_cohort_transition_impl(
                now_ns, dev_id, coord, recent_hit_rate, pregate);
        // Explicit normal-exit invariant enforcement (does not rely solely on optional NRVO).
        enforce_active_threads_invariant(out, entry_active_threads);
        return out;
    }

    template <int kMaxDevs>
    moe_cpu_pool_oracle_decision commit_cohort_transition_impl(
            int64_t                                     now_ns,
            int                                         dev_id,
            moe_cpu_pool_cohort_coordinator<kMaxDevs> * coord,
            double                                      recent_hit_rate = -1.0,
            const moe_cpu_pool_pregate_telemetry *      pregate         = nullptr) noexcept {
        moe_cpu_pool_oracle_decision out{};
        ActiveThreadsExitGuard exit_guard{ this, &out, active_threads_ };
        out.live_pcie_q16         = live_pcie_q16_;
        out.cand_pcie_frac        = cand_pcie_frac_;
        out.recent_hit_rate       = recent_hit_rate;
        out.hit_gate_rate         = effective_high_hit_reactivate_rate();
        out.state                 = state_;
        out.pregate_tier          = pregate_tier_;
        out.pregate_min_gain      = pregate_active_min_gain_;
        out.pregate_l2_excess_mib = pregate_l2_excess_mib_;
        out.pregate_l3_excess_mib = pregate_l3_excess_mib_;
        out.ext_cpu_busy          = last_ext_cpu_busy_;
        out.avail_idle_cores      = avail_idle_cores_;
        out.active_threads        = active_threads_;

        if (!enabled_ || coord == nullptr || dev_id < 0) {
            return out;
        }
        // Apply any fresh OS external CPU sample passed by peer commit caller before checking budget.
        if (pregate != nullptr) {
            int eff_cfg_threads = pregate_configured_threads_ > 0 ? pregate_configured_threads_ : 12;
            int eff_total_cores = pregate_total_cores_ > 0
                ? pregate_total_cores_
                : (eff_cfg_threads + params_.pregate.reserve_cores);
            (void) apply_pregate_ext_cpu_sample(pregate, eff_cfg_threads, eff_total_cores);
            out.ext_cpu_busy     = last_ext_cpu_busy_;
            out.avail_idle_cores = avail_idle_cores_;
        }
        const uint32_t prev_q16           = live_pcie_q16_;
        const double   measured_cand_frac = cand_pcie_frac_;
        const uint64_t pre_epoch          = (coord->slot_epoch(dev_id) != 0u) ? coord->slot_epoch(dev_id) : coord->current_epoch();
        const uint64_t pre_round          = coord->current_round();
        const uint32_t pre_peer_mask      = coord->live_peer_mask(dev_id, now_ns);
        const int64_t  pre_hb_age_us      = coord->heartbeat_age_ns(dev_id, now_ns) / 1000LL;
        const int64_t  pre_peer_hb_ns     = coord->max_peer_heartbeat_age_ns(dev_id, now_ns);
        int            abort_ntok         = 0;
        bool           abort_is_drift     = false;
        uint64_t       abort_epoch        = 0u;
        uint64_t       abort_round        = 0u;
        uint32_t       abort_members      = 0u;

        out.cohort_epoch       = pre_epoch;
        out.cohort_round       = pre_round;
        out.peer_live_mask     = pre_peer_mask;
        out.hb_age_us          = pre_hb_age_us;
        out.max_peer_hb_age_us = (pre_peer_hb_ns >= 0) ? (pre_peer_hb_ns / 1000LL) : -1;
        out.reg_mask           = coord->registered_mask();
        out.members_mask       = coord->slot_members_mask(dev_id);
        out.diag_ntok          = (coord->slot_ntok(dev_id) > 0) ? coord->slot_ntok(dev_id) : probe_ntok_;

        uint64_t sd_epoch      = 0u;
        uint64_t sd_round      = 0u;
        uint32_t sd_members    = 0u;
        bool     sd_is_no_idle = false;
        moe_cpu_pool_pregate_tier admit_tier = MOE_CPU_PREGATE_TIER_NONE;
        double                    admit_gain = 0.0;
        if (state_ == MOE_CPU_ORACLE_PREGATE_DORMANT && coord->has_pregate_admit(dev_id)) {
            if (!pregate_has_idle_sample_) {
                out.decision_reason  = "pregate_awaiting_cpu_sample";
                out.avail_idle_cores = 0;
                out.active_threads   = 0;
            } else if (avail_idle_cores_ < params_.pregate.min_idle_cores) {
                coord->reject_pregate_admit(dev_id);
                out.pregate_busy_blocked = true;
                out.decision_reason      = "peer_pregate_no_idle_cores";
                out.avail_idle_cores     = avail_idle_cores_;
                out.active_threads       = 0;
            } else if (coord->consume_pregate_admit(dev_id, &admit_tier, &admit_gain)) {
                const int prev_t = active_threads_;
                pregate_tier_            = admit_tier;
                pregate_active_min_gain_ = admit_gain;
                pregate_admitted_        = true;
                ++pregate_admits_;
                ++pregate_cpu_bench_calls_;
                state_                   = MOE_CPU_ORACLE_WARMUP;
                live_pcie_q16_           = 65536u;
                const int eff_cfg_t = pregate_configured_threads_ > 0 ? pregate_configured_threads_ : 1;
                active_threads_          = std::min(eff_cfg_t, avail_idle_cores_);
                out.pregate_admitted       = true;
                out.pregate_need_cpu_bench = true;
                out.pregate_tier           = admit_tier;
                out.pregate_min_gain       = admit_gain;
                out.probe_peer_commit      = true;
                out.active_threads         = active_threads_;
                out.avail_idle_cores       = avail_idle_cores_;
                out.active_threads_changed = (active_threads_ != prev_t);
                out.decision_reason        = "peer_pregate_admit";
                has_last_decode_ts_        = false;
            }
        } else if (state_ != MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
                   state_ != MOE_CPU_ORACLE_PREGATE_DORMANT &&
                   state_ != MOE_CPU_ORACLE_DISABLED &&
                   coord->consume_pending_standdown(dev_id, &sd_epoch, &sd_round, &sd_members, &sd_is_no_idle)) {
            const int prev_t = active_threads_;
            stand_down_high_hit(prev_q16, recent_hit_rate, out);
            if (sd_epoch > 0u) { out.cohort_epoch = sd_epoch; }
            if (sd_round > 0u) { out.cohort_round = sd_round; }
            if (sd_members != 0u) { out.members_mask = sd_members; }
            out.probe_peer_commit = true;
            if (sd_is_no_idle) {
                no_idle_yield_blocked_     = true;
                no_idle_streak_            = 0;
                ++no_idle_cores_yields_;
                active_threads_            = 0;
                out.high_hit_standdown     = false;
                out.no_idle_cores_yield    = true;
                out.ext_cpu_busy           = last_ext_cpu_busy_;
                out.avail_idle_cores       = avail_idle_cores_;
                out.active_threads         = 0;
                out.active_threads_changed = (prev_t != 0);
                out.decision_reason        = "peer_no_idle_cores_yield";
                out.abort_source           = "no_idle_cores_yield";
            } else {
                out.decision_reason = "peer_high_hit_standdown";
                out.abort_source    = "high_hit_standdown";
            }
            has_last_decode_ts_ = false;
        } else if (state_ == MOE_CPU_ORACLE_CLEAN_DMA_BASE && coord->consume_pre_probe_suppress(dev_id)) {
            state_           = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
            live_pcie_q16_   = 65536u;
            last_avg_gpu_us_ = clean_base_avg_us_;
            clear_active_threads(out);
            ++decisions_;
            reset_steady_window();
            out.decided            = true;
            out.high_hit_standdown = true;
            out.probe_peer_commit  = true;
            out.decision_reason    = "peer_pre_probe_suppress";
            out.abort_source       = "pre_probe_suppress";
            out.avg_gpu_us         = clean_base_avg_us_;
            out.gpu_passes         = clean_base_passes_;
            out.clean_base_passes  = clean_base_passes_;
            has_last_decode_ts_    = false;
        } else if (state_ == MOE_CPU_ORACLE_STEADY_DMA_ONLY && coord->consume_pre_probe_suppress(dev_id)) {
            reprobe_waiting_      = false;
            steady_passes_        = 0;
            steady_wall_us_       = 0.0;
            out.is_reprobe        = true;
            out.probe_peer_commit = true;
            out.decision_reason   = "peer_reprobe_suppress";
            out.abort_source      = "pre_probe_suppress";
            has_last_decode_ts_   = false;
        } else if (state_ == MOE_CPU_ORACLE_CLEAN_DMA_BASE && coord->consume_probe_entry(dev_id)) {
            const bool standdown_hit = (recent_hit_rate >= params_.high_hit_standdown_rate);
            const bool suppress_hit  = standdown_hit || (recent_hit_rate >= effective_high_hit_reactivate_rate());
            const bool suppress_slow = is_slow_cpu_for_hit(recent_hit_rate);
            if (suppress_hit || suppress_slow) {
                state_           = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
                live_pcie_q16_   = 65536u;
                last_avg_gpu_us_ = clean_base_avg_us_;
                clear_active_threads(out);
                ++decisions_;
                reset_steady_window();
                out.decided            = true;
                out.slow_cpu_suppress  = suppress_slow;
                out.high_hit_standdown = suppress_hit;
                out.probe_peer_commit  = true;
                out.decision_reason    = suppress_hit ? "peer_high_hit_standdown" : "peer_slow_cpu_suppress";
                out.abort_source       = "pre_probe_suppress";
                out.hit_gate_rate      = standdown_hit ? params_.high_hit_standdown_rate
                                                       : effective_high_hit_reactivate_rate();
                out.avg_gpu_us         = clean_base_avg_us_;
                out.gpu_passes         = clean_base_passes_;
                out.clean_base_passes  = clean_base_passes_;
                has_last_decode_ts_    = false;
                coord->finish_probe_round(dev_id, /*stay_probing_for_backoff=*/false,
                                          /*settled_dma=*/true, /*enter_confirm=*/false);
            } else {
                const int s_ntok = coord->slot_ntok(dev_id);
                if (s_ntok > 0) {
                    probe_ntok_ = s_ntok;
                    out.diag_ntok = s_ntok;
                }
                start_probe_cpu(/*need_recapture_discard=*/true);
                out.probe_entered     = true;
                out.probe_peer_commit = true;
                out.decision_reason   = "peer_probe_entry";
                has_last_decode_ts_   = false;
            }
        } else if (state_ == MOE_CPU_ORACLE_STEADY_DMA_ONLY && coord->consume_probe_entry(dev_id)) {
            reprobe_waiting_ = false;
            const bool standdown_hit = (recent_hit_rate >= params_.high_hit_standdown_rate);
            const bool suppress_hit  = standdown_hit || (recent_hit_rate >= effective_high_hit_reactivate_rate());
            const bool suppress_slow = is_slow_cpu_for_hit(recent_hit_rate);
            const bool suppress_loss = (params_.max_clear_dma_losses > 0 &&
                                        consecutive_clear_losses_ >= params_.max_clear_dma_losses);
            const bool suppress_busy = (params_.pregate.enabled &&
                                        (no_idle_yield_blocked_ ||
                                         (pregate_has_idle_sample_ && avail_idle_cores_ < params_.pregate.min_idle_cores)));
            if (suppress_hit || suppress_slow || suppress_loss || suppress_busy) {
                steady_passes_         = 0;
                steady_wall_us_        = 0.0;
                out.is_reprobe         = true;
                out.slow_cpu_suppress  = suppress_slow;
                out.high_hit_standdown = suppress_hit;
                out.probe_peer_commit  = true;
                out.decision_reason    = suppress_busy ? "peer_reprobe_no_idle_cores_suppress"
                                                       : (suppress_hit ? "peer_reprobe_high_hit_suppress"
                                                                       : (suppress_slow ? "peer_reprobe_slow_cpu_suppress"
                                                                                        : "peer_reprobe_loss_suppress"));
                out.abort_source       = "pre_probe_suppress";
                out.hit_gate_rate      = standdown_hit ? params_.high_hit_standdown_rate
                                                       : effective_high_hit_reactivate_rate();
                has_last_decode_ts_    = false;
                coord->finish_probe_round(dev_id, /*stay_probing_for_backoff=*/false,
                                          /*settled_dma=*/true, /*enter_confirm=*/false);
            } else {
                const int s_ntok = coord->slot_ntok(dev_id);
                if (s_ntok > 0) {
                    probe_ntok_   = s_ntok;
                    out.diag_ntok = s_ntok;
                }
                ntok_mismatch_streak_ = 0;
                state_              = MOE_CPU_ORACLE_REPROBE_CPU;
                restore_active_threads(out);
                in_discard_         = true;
                discard_passes_     = 0;
                discard_wall_us_    = 0.0;
                reprobe_passes_     = 0;
                reprobe_wall_us_    = 0.0;
                reprobe_done_       = false;
                reprobe_cpu_avg_us_ = 0.0;
                live_pcie_q16_      = cand_q16_;
                ++reprobes_;
                out.probe_entered     = true;
                out.is_reprobe        = true;
                out.probe_peer_commit = true;
                out.decision_reason   = "peer_reprobe_entry";
                has_last_decode_ts_   = false;
            }
        } else if (state_ == MOE_CPU_ORACLE_STEADY_ACTIVE && coord->consume_reprobe_dma_entry(dev_id)) {
            if (!capture_steady_baseline()) {
                baseline_passes_  = std::max<int64_t>(1, steady_passes_);
                baseline_avg_us_  = last_avg_cpu_us_ > 0.0 ? last_avg_cpu_us_ : 1000.0;
                baseline_wall_us_ = baseline_avg_us_ * (double) baseline_passes_;
            }
            const int s_ntok = coord->slot_ntok(dev_id);
            if (s_ntok > 0) {
                probe_ntok_   = s_ntok;
                out.diag_ntok = s_ntok;
            }
            ntok_mismatch_streak_ = 0;
            state_                = MOE_CPU_ORACLE_REPROBE_DMA;
            in_discard_           = true;
            discard_passes_       = 0;
            discard_wall_us_      = 0.0;
            reprobe_passes_                  = 0;
            reprobe_wall_us_                 = 0.0;
            reprobe_done_                    = false;
            reprobe_return_done_             = false;
            reprobe_last_drift_inconclusive_ = false;
            reprobe_last_slow_sym_           = false;
            reprobe_last_want_restore_       = false;
            live_pcie_q16_                   = 65536u;
            ++reprobes_;
            out.is_reprobe        = true;
            out.probe_peer_commit = true;
            out.decision_reason   = "peer_steady_active_reprobe_dma";
            has_last_decode_ts_   = false;
        } else if ((state_ == MOE_CPU_ORACLE_PROBE_CPU || state_ == MOE_CPU_ORACLE_CONFIRM_DMA) &&
                   coord->peek_pending_abort(dev_id, &abort_ntok, &abort_is_drift,
                                             &abort_epoch, &abort_round, &abort_members)) {
            if (abort_is_drift) {
                ++confirm_drift_retries_;
                drift_retry_used_ = true;
            }
            if (abort_epoch > 0u) { out.cohort_epoch = abort_epoch; }
            if (abort_round > 0u) { out.cohort_round = abort_round; }
            if (abort_members != 0u) { out.members_mask = abort_members; }
            if (abort_ntok > 0) { out.diag_ntok = abort_ntok; }
            abort_to_clean_dma_base(abort_ntok);
            coord->finish_abort_round(dev_id);
            out.probe_peer_commit = true;
            out.decision_reason   = abort_is_drift ? "peer_confirm_drift_abort" : "peer_mismatch_abort";
            out.abort_source      = abort_is_drift ? "confirm_drift" : "pending_abort";
        } else if (state_ == MOE_CPU_ORACLE_REPROBE_CPU &&
                   coord->peek_pending_abort(dev_id, &abort_ntok, &abort_is_drift,
                                             &abort_epoch, &abort_round, &abort_members)) {
            if (abort_epoch > 0u) { out.cohort_epoch = abort_epoch; }
            if (abort_round > 0u) { out.cohort_round = abort_round; }
            if (abort_members != 0u) { out.members_mask = abort_members; }
            if (abort_ntok > 0) { out.diag_ntok = abort_ntok; }
            state_                = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
            live_pcie_q16_        = 65536u;
            clear_active_threads(out);
            reprobe_done_         = false;
            reprobe_waiting_      = false;
            ntok_mismatch_streak_ = 0;
            reset_steady_window();
            coord->finish_abort_round(dev_id);
            coord->heartbeat(dev_id, now_ns, /*settled_dma=*/true);
            out.is_reprobe        = true;
            out.probe_peer_commit = true;
            out.decision_reason   = "peer_reprobe_mismatch_abort";
            out.abort_source      = "pending_abort";
            has_last_decode_ts_   = false;
        } else if ((state_ == MOE_CPU_ORACLE_REPROBE_DMA || state_ == MOE_CPU_ORACLE_REPROBE_DMA_RETURN) &&
                   coord->peek_pending_abort(dev_id, &abort_ntok, &abort_is_drift,
                                             &abort_epoch, &abort_round, &abort_members)) {
            if (abort_epoch > 0u) { out.cohort_epoch = abort_epoch; }
            if (abort_round > 0u) { out.cohort_round = abort_round; }
            if (abort_members != 0u) { out.members_mask = abort_members; }
            if (abort_ntok > 0) { out.diag_ntok = abort_ntok; }
            state_                = MOE_CPU_ORACLE_STEADY_ACTIVE;
            live_pcie_q16_                   = cand_q16_;
            reprobe_done_                    = false;
            reprobe_return_done_             = false;
            reprobe_last_drift_inconclusive_ = false;
            reprobe_last_slow_sym_           = false;
            reprobe_last_want_restore_       = false;
            ntok_mismatch_streak_            = 0;
            reset_steady_window();
            coord->finish_abort_round(dev_id);
            out.is_reprobe        = true;
            out.probe_peer_commit = true;
            out.decision_reason   = "peer_reprobe_dma_mismatch_abort";
            out.abort_source      = "pending_abort";
            has_last_decode_ts_   = false;
        } else if (state_ == MOE_CPU_ORACLE_CLEAN_DMA_BASE &&
                   coord->peek_pending_abort(dev_id, &abort_ntok, &abort_is_drift,
                                             &abort_epoch, &abort_round, &abort_members)) {
            if (abort_is_drift) {
                ++confirm_drift_retries_;
                drift_retry_used_ = true;
            }
            if (abort_epoch > 0u) { out.cohort_epoch = abort_epoch; }
            if (abort_round > 0u) { out.cohort_round = abort_round; }
            if (abort_members != 0u) { out.members_mask = abort_members; }
            coord->finish_abort_round(dev_id);
            out.probe_peer_commit = true;
            out.decision_reason   = abort_is_drift ? "peer_confirm_drift_abort" : "peer_mismatch_abort";
            out.abort_source      = abort_is_drift ? "confirm_drift" : "pending_abort";
        } else if (state_ == MOE_CPU_ORACLE_PROBE_CPU && probe_cpu_done_) {
            using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
            const typename coord_t::probe_verdict verdict = coord->peek_pending_verdict(dev_id);
            if (verdict != coord_t::VERDICT_WAIT && verdict != coord_t::VERDICT_ABORT_MISMATCH) {
                const double avg_gpu = clean_base_avg_us_;
                const double avg_cpu = probe_cpu_avg_us_;
                const double ratio   = (avg_gpu > 0.0 && avg_cpu > 0.0) ? (avg_cpu / avg_gpu) : 999.0;
                apply_probe_verdict(verdict, avg_gpu, avg_cpu, ratio, recent_hit_rate, dev_id, coord, out);
                out.probe_peer_commit = true;
                has_last_decode_ts_   = false;
            }
        } else if (state_ == MOE_CPU_ORACLE_CONFIRM_DMA && confirm_done_) {
            using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
            const typename coord_t::probe_verdict verdict = coord->peek_pending_verdict(dev_id);
            if (verdict != coord_t::VERDICT_WAIT && verdict != coord_t::VERDICT_ABORT_MISMATCH) {
                apply_confirm_verdict(verdict, recent_hit_rate, dev_id, coord, out);
                out.probe_peer_commit = true;
                has_last_decode_ts_   = false;
            }
        } else if (state_ == MOE_CPU_ORACLE_REPROBE_CPU && reprobe_done_) {
            using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
            const typename coord_t::probe_verdict verdict = coord->peek_pending_verdict(dev_id);
            if (verdict != coord_t::VERDICT_WAIT && verdict != coord_t::VERDICT_ABORT_MISMATCH) {
                const double avg_gpu = baseline_avg_us_;
                const double avg_cpu = reprobe_cpu_avg_us_;
                const double ratio   = (avg_gpu > 0.0 && avg_cpu > 0.0) ? (avg_cpu / avg_gpu) : 999.0;
                apply_reprobe_cpu_verdict(verdict, avg_gpu, avg_cpu, ratio, recent_hit_rate, dev_id, coord, out);
                out.probe_peer_commit = true;
                has_last_decode_ts_   = false;
            }
        } else if (state_ == MOE_CPU_ORACLE_REPROBE_DMA && reprobe_done_) {
            using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
            const typename coord_t::probe_verdict verdict = coord->peek_pending_verdict(dev_id);
            if (verdict != coord_t::VERDICT_WAIT && verdict != coord_t::VERDICT_ABORT_MISMATCH) {
                if (verdict == coord_t::VERDICT_CONFIRM) {
                    enter_reprobe_dma_return(dev_id, coord, out);
                } else {
                    apply_reprobe_dma_verdict(verdict, recent_hit_rate, dev_id, coord, out);
                }
                out.probe_peer_commit = true;
                has_last_decode_ts_   = false;
            }
        } else if (state_ == MOE_CPU_ORACLE_REPROBE_DMA_RETURN && reprobe_return_done_) {
            using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
            const typename coord_t::probe_verdict verdict = coord->peek_pending_verdict(dev_id);
            if (verdict != coord_t::VERDICT_WAIT && verdict != coord_t::VERDICT_ABORT_MISMATCH) {
                apply_reprobe_dma_verdict(verdict, recent_hit_rate, dev_id, coord, out);
                out.probe_peer_commit = true;
                has_last_decode_ts_   = false;
            }
        }

        out.changed        = (live_pcie_q16_ != prev_q16);
        out.live_pcie_q16  = live_pcie_q16_;
        out.cand_pcie_frac = out.decided ? measured_cand_frac : cand_pcie_frac_;
        out.state          = state_;
        return out;
    }

    // Single-device convenience wrapper (no external cohort coordinator).
    moe_cpu_pool_oracle_decision observe_pass(
            int64_t                                now_ns,
            int                                    pass_mmi_ntok,
            double                                 recent_hit_rate = -1.0,
            const moe_cpu_pool_pregate_telemetry * pregate         = nullptr) noexcept {
        return observe_pass_coordinated<16>(now_ns, pass_mmi_ntok, recent_hit_rate, -1, nullptr, pregate);
    }

    template <int kMaxDevs>
    moe_cpu_pool_oracle_decision observe_pass_coordinated(
            int64_t                                     now_ns,
            int                                         pass_mmi_ntok,
            double                                      recent_hit_rate,
            int                                         dev_id,
            moe_cpu_pool_cohort_coordinator<kMaxDevs> * coord,
            const moe_cpu_pool_pregate_telemetry *      pregate = nullptr) noexcept {
        const int entry_active_threads = active_threads_;
        moe_cpu_pool_oracle_decision out = observe_pass_coordinated_impl(
                now_ns, pass_mmi_ntok, recent_hit_rate, dev_id, coord, pregate);
        // Explicit normal-exit invariant enforcement (does not rely solely on optional NRVO).
        enforce_active_threads_invariant(out, entry_active_threads);
        return out;
    }

    template <int kMaxDevs>
    moe_cpu_pool_oracle_decision observe_pass_coordinated_impl(
            int64_t                                     now_ns,
            int                                         pass_mmi_ntok,
            double                                      recent_hit_rate,
            int                                         dev_id,
            moe_cpu_pool_cohort_coordinator<kMaxDevs> * coord,
            const moe_cpu_pool_pregate_telemetry *      pregate = nullptr) noexcept {
        moe_cpu_pool_oracle_decision out{};
        ActiveThreadsExitGuard exit_guard{ this, &out, active_threads_ };
        out.live_pcie_q16    = live_pcie_q16_;
        out.cand_pcie_frac   = cand_pcie_frac_;
        out.recent_hit_rate  = recent_hit_rate;
        out.hit_gate_rate    = effective_high_hit_reactivate_rate();
        out.state            = state_;
        out.pregate_tier          = pregate_tier_;
        out.pregate_min_gain      = pregate_active_min_gain_;
        out.pregate_l2_excess_mib = pregate_l2_excess_mib_;
        out.pregate_l3_excess_mib = pregate_l3_excess_mib_;
        out.ext_cpu_busy          = last_ext_cpu_busy_;
        out.avail_idle_cores = avail_idle_cores_;
        out.active_threads   = active_threads_;

        if (!enabled_) {
            return out;
        }
        if (pass_mmi_ntok <= 0) {
            return out;
        }
        out.diag_ntok = pass_mmi_ntok;
        if (pass_mmi_ntok > max_decode_rows_) {
            // R1: Prefill pass keeps coordinator heartbeat alive without advancing decode state.
            has_last_decode_ts_ = false;
            if (coord != nullptr && dev_id >= 0) {
                out.hb_age_us          = coord->heartbeat_age_ns(dev_id, now_ns) / 1000LL;
                const int64_t p_hb_ns  = coord->max_peer_heartbeat_age_ns(dev_id, now_ns);
                out.max_peer_hb_age_us = (p_hb_ns >= 0) ? (p_hb_ns / 1000LL) : -1;
                const bool is_settled  = (state_ == MOE_CPU_ORACLE_STEADY_DMA_ONLY && !reprobe_waiting_);
                coord->heartbeat_pass(dev_id, now_ns, is_settled, pass_mmi_ntok, /*is_decode=*/false);
                out.cohort_epoch       = (coord->slot_epoch(dev_id) != 0u) ? coord->slot_epoch(dev_id) : coord->current_epoch();
                out.cohort_round       = coord->current_round();
                out.peer_live_mask     = coord->live_peer_mask(dev_id, now_ns);
                out.reg_mask           = coord->registered_mask();
                out.members_mask       = coord->slot_members_mask(dev_id);
            }
            return out;
        }

        const uint32_t prev_q16 = live_pcie_q16_;

        if (coord != nullptr && dev_id >= 0) {
            out.hb_age_us          = coord->heartbeat_age_ns(dev_id, now_ns) / 1000LL;
            const int64_t p_hb_ns  = coord->max_peer_heartbeat_age_ns(dev_id, now_ns);
            out.max_peer_hb_age_us = (p_hb_ns >= 0) ? (p_hb_ns / 1000LL) : -1;
            const bool is_settled  = (state_ == MOE_CPU_ORACLE_STEADY_DMA_ONLY && !reprobe_waiting_);
            coord->heartbeat_pass(dev_id, now_ns, is_settled, pass_mmi_ntok, /*is_decode=*/true);
            out.cohort_epoch       = (coord->slot_epoch(dev_id) != 0u) ? coord->slot_epoch(dev_id) : coord->current_epoch();
            out.cohort_round       = coord->current_round();
            out.peer_live_mask     = coord->live_peer_mask(dev_id, now_ns);
            out.reg_mask           = coord->registered_mask();
            out.members_mask       = coord->slot_members_mask(dev_id);
        }

        // v7-pregate: sample OS external CPU busy & compute dynamic idle-core budget.
        bool   ext_sampled     = false;
        double ext_cpu_cur     = last_ext_cpu_busy_;
        int    eff_cfg_threads = pregate_configured_threads_ > 0 ? pregate_configured_threads_ : 12;
        int    eff_total_cores = pregate_total_cores_ > 0
            ? pregate_total_cores_
            : (eff_cfg_threads + params_.pregate.reserve_cores);
        if (pregate != nullptr) {
            ext_sampled = apply_pregate_ext_cpu_sample(pregate, eff_cfg_threads, eff_total_cores);
            ext_cpu_cur = last_ext_cpu_busy_;
        } else if (ext_cpu_sampler_ != nullptr) {
            bool is_new = false;
            ext_cpu_cur = moe_cpu_pool_clamp01(ext_cpu_sampler_(now_ns, &is_new, ext_cpu_sampler_ud_));
            ext_sampled = is_new;
            if (ext_sampled) {
                last_ext_cpu_busy_       = ext_cpu_cur;
                avail_idle_cores_        = moe_cpu_pool_compute_avail_idle_cores(
                        eff_total_cores, ext_cpu_cur, params_.pregate.reserve_cores, eff_cfg_threads);
                pregate_has_idle_sample_ = true;
            }
        }
        out.ext_cpu_busy     = last_ext_cpu_busy_;
        out.avail_idle_cores = avail_idle_cores_;
        out.active_threads   = active_threads_;

        // v7-pregate: dormant admission gate (strictly before cpu_bench() and WARMUP/PROBE).
        if (state_ == MOE_CPU_ORACLE_PREGATE_DORMANT) {
            if (coord != nullptr && dev_id >= 0 && coord->has_pregate_admit(dev_id)) {
                if (!pregate_has_idle_sample_) {
                    out.decision_reason  = "pregate_awaiting_cpu_sample";
                    out.avail_idle_cores = 0;
                    out.active_threads   = 0;
                    return out;
                }
                if (avail_idle_cores_ < params_.pregate.min_idle_cores) {
                    coord->reject_pregate_admit(dev_id);
                    out.pregate_busy_blocked = true;
                    out.decision_reason      = "peer_pregate_no_idle_cores";
                    out.avail_idle_cores     = avail_idle_cores_;
                    out.active_threads       = 0;
                    return out;
                }
                moe_cpu_pool_pregate_tier admit_tier = MOE_CPU_PREGATE_TIER_NONE;
                double                    admit_gain = 0.0;
                if (coord->consume_pregate_admit(dev_id, &admit_tier, &admit_gain)) {
                    const int prev_t = active_threads_;
                    pregate_tier_            = admit_tier;
                    pregate_active_min_gain_ = admit_gain;
                    pregate_admitted_        = true;
                    ++pregate_admits_;
                    ++pregate_cpu_bench_calls_;
                    state_                   = MOE_CPU_ORACLE_WARMUP;
                    live_pcie_q16_           = 65536u;
                    active_threads_          = std::min(eff_cfg_threads, avail_idle_cores_);
                    out.pregate_admitted       = true;
                    out.pregate_need_cpu_bench = true;
                    out.pregate_tier           = admit_tier;
                    out.pregate_min_gain       = admit_gain;
                    out.probe_peer_commit      = true;
                    out.active_threads         = active_threads_;
                    out.avail_idle_cores       = avail_idle_cores_;
                    out.active_threads_changed = (active_threads_ != prev_t);
                    out.decision_reason        = "peer_pregate_admit";
                    out.state                  = state_;
                    has_last_decode_ts_        = false;
                    return out;
                }
            }
            if (pregate == nullptr) {
                return out;
            }
            // v7.1b Bounded-Influence / Winsorized Page CUSUM elastic-window excess energy integrator
            // (O(1) state, per-token excess capped at H / K_min with K_min = 4, subnormal underflow guard
            // falls back to H when H > 0 && H / K_min == 0, lower-clamped at 0, upper-clamped at 2*H).
            if (pregate->est_decode_tokens > prev_pregate_est_tokens_) {
                constexpr double kPregateCusumMinSteps = 4.0;
                const double d_tok = (double) (pregate->est_decode_tokens - prev_pregate_est_tokens_);
                const double d_l2  = std::max(0.0, pregate->cum_l2_cold_mib - prev_pregate_cum_l2_mib_);
                const double d_l3  = std::max(0.0, pregate->cum_l3_cold_mib - prev_pregate_cum_l3_mib_);
                prev_pregate_est_tokens_ = pregate->est_decode_tokens;
                prev_pregate_cum_l2_mib_ = std::max(prev_pregate_cum_l2_mib_, pregate->cum_l2_cold_mib);
                prev_pregate_cum_l3_mib_ = std::max(prev_pregate_cum_l3_mib_, pregate->cum_l3_cold_mib);
                const double l2_cap         = 2.0 * params_.pregate.l2_excess_trigger_mib;
                const double l3_cap         = 2.0 * params_.pregate.l3_excess_trigger_mib;
                const double l2_q           = params_.pregate.l2_excess_trigger_mib / kPregateCusumMinSteps;
                const double l3_q           = params_.pregate.l3_excess_trigger_mib / kPregateCusumMinSteps;
                const double l2_per_tok_cap = (params_.pregate.l2_excess_trigger_mib > 0.0 && l2_q == 0.0)
                    ? params_.pregate.l2_excess_trigger_mib : l2_q;
                const double l3_per_tok_cap = (params_.pregate.l3_excess_trigger_mib > 0.0 && l3_q == 0.0)
                    ? params_.pregate.l3_excess_trigger_mib : l3_q;
                const double l2_step_cap    = l2_per_tok_cap * d_tok;
                const double l3_step_cap    = l3_per_tok_cap * d_tok;
                const double d_l2_exc       = std::min(d_l2 - params_.pregate.l2_min_mib_per_tok * d_tok, l2_step_cap);
                const double d_l3_exc       = std::min(d_l3 - params_.pregate.l3_min_mib_per_tok * d_tok, l3_step_cap);
                pregate_l2_excess_mib_      = std::clamp(pregate_l2_excess_mib_ + d_l2_exc, 0.0, l2_cap);
                pregate_l3_excess_mib_      = std::clamp(pregate_l3_excess_mib_ + d_l3_exc, 0.0, l3_cap);
            }
            out.pregate_l2_excess_mib = pregate_l2_excess_mib_;
            out.pregate_l3_excess_mib = pregate_l3_excess_mib_;
            if (!pregate_has_idle_sample_) {
                out.decision_reason  = "pregate_awaiting_cpu_sample";
                out.avail_idle_cores = 0;
                out.active_threads   = 0;
                return out;
            }
            const int eff_idle = avail_idle_cores_;
            if (eff_idle < params_.pregate.min_idle_cores) {
                out.pregate_busy_blocked = true;
                out.decision_reason      = "pregate_no_idle_cores";
                out.avail_idle_cores     = eff_idle;
                out.active_threads       = 0;
                return out;
            }
            moe_cpu_pool_pregate_tier admit_tier = MOE_CPU_PREGATE_TIER_NONE;
            double                    admit_gain = 0.0;
            // Strictly require est_decode_tokens > 0 so Page CUSUM governs admission (prevents
            // multi-token low-traffic batches from bypassing CUSUM while obs < ovf).
            const bool l3_trig = (pregate->est_decode_tokens > 0) &&
                                 (pregate_l3_excess_mib_ >= params_.pregate.l3_excess_trigger_mib);
            const bool l2_trig = (pregate->est_decode_tokens > 0) &&
                                 (pregate_l2_excess_mib_ >= params_.pregate.l2_excess_trigger_mib);
            if (l3_trig && pregate->cum_l3_cold_mib >= params_.pregate.l3_min_cum_mib) {
                admit_tier = MOE_CPU_PREGATE_TIER_L3;
                admit_gain = params_.pregate.l3_min_gain;
            } else if (l2_trig &&
                       pregate->cum_l2_cold_mib >= params_.pregate.l2_min_cum_mib &&
                       !(recent_hit_rate >= params_.high_hit_standdown_rate)) {
                admit_tier = MOE_CPU_PREGATE_TIER_L2;
                admit_gain = params_.pregate.l2_min_gain;
            } else {
                return out;
            }
            if (coord != nullptr && dev_id >= 0) {
                uint32_t release_peers = 0u;
                (void) coord->request_pregate_admit(dev_id, now_ns, admit_tier, admit_gain, &release_peers);
                out.cohort_release_mask |= release_peers;
            }
            const int prev_t = active_threads_;
            pregate_tier_            = admit_tier;
            pregate_active_min_gain_ = admit_gain;
            pregate_admitted_        = true;
            ++pregate_admits_;
            ++pregate_cpu_bench_calls_;
            state_                   = MOE_CPU_ORACLE_WARMUP;
            live_pcie_q16_           = 65536u;
            active_threads_          = std::min(eff_cfg_threads, eff_idle);
            out.pregate_admitted       = true;
            out.pregate_need_cpu_bench = true;
            out.pregate_tier           = admit_tier;
            out.pregate_min_gain       = admit_gain;
            out.avail_idle_cores       = eff_idle;
            out.active_threads         = active_threads_;
            out.active_threads_changed = (active_threads_ != prev_t);
            out.decision_reason        = "pregate_admit";
            out.state                  = state_;
            has_last_decode_ts_        = false;
            return out;
        }

        // v7-pregate: dynamic idle-core budget scaling & 2-sample debounced no_idle_cores_yield.
        if (params_.pregate.enabled && ext_sampled) {
            if (avail_idle_cores_ >= params_.pregate.min_idle_cores) {
                no_idle_streak_ = 0;
                if (no_idle_yield_blocked_ && avail_idle_cores_ >= params_.pregate.min_idle_cores + 1) {
                    no_idle_yield_blocked_ = false;
                }
                if (state_ != MOE_CPU_ORACLE_STEADY_DMA_ONLY && state_ != MOE_CPU_ORACLE_DISABLED) {
                    const int next_t = std::min(eff_cfg_threads, avail_idle_cores_);
                    if (next_t != active_threads_) {
                        active_threads_            = next_t;
                        out.active_threads         = next_t;
                        out.active_threads_changed = true;
                    }
                }
            } else {
                ++no_idle_streak_;
                if (state_ != MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
                    state_ != MOE_CPU_ORACLE_DISABLED &&
                    no_idle_streak_ >= params_.pregate.contention_streak) {
                    const int prev_t = active_threads_;
                    no_idle_streak_        = 0;
                    no_idle_yield_blocked_ = true;
                    ++no_idle_cores_yields_;
                    active_threads_        = 0;
                    has_last_decode_ts_    = true;
                    last_decode_ns_        = now_ns;
                    stand_down_high_hit(prev_q16, recent_hit_rate, out);
                    out.high_hit_standdown     = false;
                    out.no_idle_cores_yield    = true;
                    out.ext_cpu_busy           = last_ext_cpu_busy_;
                    out.avail_idle_cores       = avail_idle_cores_;
                    out.active_threads         = 0;
                    out.active_threads_changed = (prev_t != 0);
                    out.decision_reason        = "no_idle_cores_yield";
                    out.abort_source           = "no_idle_cores_yield";
                    if (coord != nullptr && dev_id >= 0) {
                        uint32_t sd_peers   = 0u;
                        uint64_t sd_epoch   = 0u;
                        uint64_t sd_round   = 0u;
                        uint32_t sd_members = 0u;
                        if (coord->request_standdown_abort(
                                dev_id, now_ns, &sd_peers, &sd_epoch, &sd_round, &sd_members, /*is_no_idle=*/true)) {
                            out.cohort_verdict_mask |= sd_peers;
                            if (sd_epoch > 0u) { out.cohort_epoch = sd_epoch; }
                            if (sd_round > 0u) { out.cohort_round = sd_round; }
                            if (sd_members != 0u) { out.members_mask = sd_members; }
                        }
                    }
                    return out;
                }
            }
        }
        // v7-pregate: restore active_threads if re-entering an active/probing phase from 0.
        if (params_.pregate.enabled &&
            state_ != MOE_CPU_ORACLE_PREGATE_DORMANT &&
            state_ != MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
            state_ != MOE_CPU_ORACLE_DISABLED &&
            active_threads_ == 0) {
            restore_active_threads(out);
        }

        // High-hit-rate stand-down gate everywhere in AUTO mode (coordinated across cohort peers).
        if (recent_hit_rate >= params_.high_hit_standdown_rate &&
            state_ != MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
            state_ != MOE_CPU_ORACLE_DISABLED) {
            const bool was_clean_only = (state_ == MOE_CPU_ORACLE_WARMUP ||
                                         state_ == MOE_CPU_ORACLE_CLEAN_DMA_BASE);
            has_last_decode_ts_ = true;
            last_decode_ns_     = now_ns;
            stand_down_high_hit(prev_q16, recent_hit_rate, out);
            out.decision_reason = "high_hit_standdown";
            out.abort_source    = "high_hit_standdown";
            if (coord != nullptr && dev_id >= 0) {
                if (was_clean_only) {
                    uint32_t smask = 0u;
                    coord->submit_pre_probe_suppress(dev_id, now_ns, /*is_reprobe=*/false, &smask);
                    out.cohort_verdict_mask |= smask;
                } else {
                    uint32_t sd_peers   = 0u;
                    uint64_t sd_epoch   = 0u;
                    uint64_t sd_round   = 0u;
                    uint32_t sd_members = 0u;
                    if (coord->request_standdown_abort(dev_id, now_ns, &sd_peers, &sd_epoch, &sd_round, &sd_members)) {
                        out.cohort_verdict_mask |= sd_peers;
                        if (sd_epoch > 0u) { out.cohort_epoch = sd_epoch; }
                        if (sd_round > 0u) { out.cohort_round = sd_round; }
                        if (sd_members != 0u) { out.members_mask = sd_members; }
                    }
                }
            }
            return out;
        }

        if (coord != nullptr && dev_id >= 0) {
            using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
            uint64_t sd_epoch      = 0u;
            uint64_t sd_round      = 0u;
            uint32_t sd_members    = 0u;
            bool     sd_is_no_idle = false;
            if (state_ != MOE_CPU_ORACLE_STEADY_DMA_ONLY && state_ != MOE_CPU_ORACLE_DISABLED &&
                coord->consume_pending_standdown(dev_id, &sd_epoch, &sd_round, &sd_members, &sd_is_no_idle)) {
                const int prev_t = active_threads_;
                stand_down_high_hit(prev_q16, recent_hit_rate, out);
                if (sd_epoch > 0u) { out.cohort_epoch = sd_epoch; }
                if (sd_round > 0u) { out.cohort_round = sd_round; }
                if (sd_members != 0u) { out.members_mask = sd_members; }
                if (sd_is_no_idle) {
                    no_idle_yield_blocked_     = true;
                    no_idle_streak_            = 0;
                    ++no_idle_cores_yields_;
                    active_threads_            = 0;
                    out.high_hit_standdown     = false;
                    out.no_idle_cores_yield    = true;
                    out.ext_cpu_busy           = last_ext_cpu_busy_;
                    out.avail_idle_cores       = avail_idle_cores_;
                    out.active_threads         = 0;
                    out.active_threads_changed = (prev_t != 0);
                    out.decision_reason        = "peer_no_idle_cores_yield";
                    out.abort_source           = "no_idle_cores_yield";
                } else {
                    out.decision_reason = "peer_high_hit_standdown";
                    out.abort_source    = "high_hit_standdown";
                }
                has_last_decode_ts_ = true;
                last_decode_ns_     = now_ns;
                return out;
            }
            if (state_ == MOE_CPU_ORACLE_CLEAN_DMA_BASE && coord->consume_pre_probe_suppress(dev_id)) {
                state_           = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
                live_pcie_q16_   = 65536u;
                last_avg_gpu_us_ = clean_base_avg_us_;
                clear_active_threads(out);
                ++decisions_;
                reset_steady_window();
                has_last_decode_ts_    = true;
                last_decode_ns_        = now_ns;
                out.decided            = true;
                out.high_hit_standdown = true;
                out.decision_reason    = "peer_pre_probe_suppress";
                out.abort_source       = "pre_probe_suppress";
                out.avg_gpu_us         = clean_base_avg_us_;
                out.gpu_passes         = clean_base_passes_;
                out.clean_base_passes  = clean_base_passes_;
                out.changed            = (live_pcie_q16_ != prev_q16);
                out.live_pcie_q16      = live_pcie_q16_;
                out.cand_pcie_frac     = cand_pcie_frac_;
                out.state              = state_;
                return out;
            }
            if (state_ == MOE_CPU_ORACLE_STEADY_DMA_ONLY && coord->consume_pre_probe_suppress(dev_id)) {
                reprobe_waiting_    = false;
                steady_passes_      = 0;
                steady_wall_us_     = 0.0;
                has_last_decode_ts_ = true;
                last_decode_ns_     = now_ns;
                out.is_reprobe      = true;
                out.decision_reason = "peer_reprobe_suppress";
                out.abort_source    = "pre_probe_suppress";
                return out;
            }
            int      abort_ntok     = 0;
            bool     abort_is_drift = false;
            uint64_t abort_epoch    = 0u;
            uint64_t abort_round    = 0u;
            uint32_t abort_members  = 0u;
            if ((state_ == MOE_CPU_ORACLE_PROBE_CPU || state_ == MOE_CPU_ORACLE_CONFIRM_DMA) &&
                coord->peek_pending_abort(dev_id, &abort_ntok, &abort_is_drift,
                                          &abort_epoch, &abort_round, &abort_members)) {
                if (abort_is_drift) {
                    ++confirm_drift_retries_;
                    drift_retry_used_ = true;
                }
                if (abort_epoch > 0u) { out.cohort_epoch = abort_epoch; }
                if (abort_round > 0u) { out.cohort_round = abort_round; }
                if (abort_members != 0u) { out.members_mask = abort_members; }
                abort_to_clean_dma_base(abort_ntok > 0 ? abort_ntok : pass_mmi_ntok);
                coord->finish_abort_round(dev_id);
                has_last_decode_ts_ = true;
                last_decode_ns_     = now_ns;
                out.changed         = (live_pcie_q16_ != prev_q16);
                out.live_pcie_q16   = live_pcie_q16_;
                out.cand_pcie_frac  = cand_pcie_frac_;
                out.state           = state_;
                out.decision_reason = abort_is_drift ? "confirm_drift_abort" : "mismatch_abort";
                out.abort_source    = abort_is_drift ? "confirm_drift" : "pending_abort";
                return out;
            }
            if (state_ == MOE_CPU_ORACLE_REPROBE_CPU &&
                coord->peek_pending_abort(dev_id, &abort_ntok, &abort_is_drift,
                                          &abort_epoch, &abort_round, &abort_members)) {
                if (abort_epoch > 0u) { out.cohort_epoch = abort_epoch; }
                if (abort_round > 0u) { out.cohort_round = abort_round; }
                if (abort_members != 0u) { out.members_mask = abort_members; }
                state_                = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
                live_pcie_q16_        = 65536u;
                clear_active_threads(out);
                reprobe_done_         = false;
                reprobe_waiting_      = false;
                ntok_mismatch_streak_ = 0;
                reset_steady_window();
                coord->finish_abort_round(dev_id);
                coord->heartbeat_pass(dev_id, now_ns, /*settled_dma=*/true, pass_mmi_ntok, /*is_decode=*/true);
                has_last_decode_ts_   = true;
                last_decode_ns_       = now_ns;
                out.is_reprobe        = true;
                out.changed           = (live_pcie_q16_ != prev_q16);
                out.live_pcie_q16     = live_pcie_q16_;
                out.cand_pcie_frac    = cand_pcie_frac_;
                out.state             = state_;
                out.decision_reason   = "reprobe_mismatch_abort";
                out.abort_source      = "pending_abort";
                return out;
            }
            if ((state_ == MOE_CPU_ORACLE_REPROBE_DMA || state_ == MOE_CPU_ORACLE_REPROBE_DMA_RETURN) &&
                coord->peek_pending_abort(dev_id, &abort_ntok, &abort_is_drift,
                                          &abort_epoch, &abort_round, &abort_members)) {
                if (abort_epoch > 0u) { out.cohort_epoch = abort_epoch; }
                if (abort_round > 0u) { out.cohort_round = abort_round; }
                if (abort_members != 0u) { out.members_mask = abort_members; }
                state_                = MOE_CPU_ORACLE_STEADY_ACTIVE;
                live_pcie_q16_        = cand_q16_;
                reprobe_done_         = false;
                reprobe_return_done_  = false;
                ntok_mismatch_streak_ = 0;
                reset_steady_window();
                coord->finish_abort_round(dev_id);
                has_last_decode_ts_   = true;
                last_decode_ns_       = now_ns;
                out.is_reprobe        = true;
                out.changed           = (live_pcie_q16_ != prev_q16);
                out.live_pcie_q16     = live_pcie_q16_;
                out.cand_pcie_frac    = cand_pcie_frac_;
                out.state             = state_;
                out.decision_reason   = "reprobe_dma_mismatch_abort";
                out.abort_source      = "pending_abort";
                return out;
            }
            // If this device's round was evicted while it was stale/offline, reset cleanly so
            // an old round can never hang or commit into a newer round.
            if (state_ == MOE_CPU_ORACLE_PROBE_CPU && !coord->is_probing(dev_id)) {
                abort_to_clean_dma_base(pass_mmi_ntok);
                has_last_decode_ts_ = true;
                last_decode_ns_     = now_ns;
                out.changed         = (live_pcie_q16_ != prev_q16);
                out.live_pcie_q16   = live_pcie_q16_;
                out.cand_pcie_frac  = cand_pcie_frac_;
                out.state           = state_;
                out.decision_reason = "stale_round_evicted";
                out.abort_source    = "stale_evicted";
                return out;
            }
            if (state_ == MOE_CPU_ORACLE_CONFIRM_DMA && !coord->is_confirming(dev_id)) {
                abort_to_clean_dma_base(pass_mmi_ntok);
                has_last_decode_ts_ = true;
                last_decode_ns_     = now_ns;
                out.changed         = (live_pcie_q16_ != prev_q16);
                out.live_pcie_q16   = live_pcie_q16_;
                out.cand_pcie_frac  = cand_pcie_frac_;
                out.state           = state_;
                out.decision_reason = "stale_round_evicted";
                out.abort_source    = "stale_evicted";
                return out;
            }
            if (state_ == MOE_CPU_ORACLE_REPROBE_CPU && !coord->is_probing(dev_id)) {
                state_              = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
                live_pcie_q16_      = 65536u;
                clear_active_threads(out);
                reprobe_done_       = false;
                reprobe_waiting_    = false;
                reset_steady_window();
                has_last_decode_ts_ = true;
                last_decode_ns_     = now_ns;
                out.changed         = (live_pcie_q16_ != prev_q16);
                out.live_pcie_q16   = live_pcie_q16_;
                out.cand_pcie_frac  = cand_pcie_frac_;
                out.state           = state_;
                out.decision_reason = "stale_reprobe_evicted";
                out.abort_source    = "stale_evicted";
                return out;
            }
            if ((state_ == MOE_CPU_ORACLE_REPROBE_DMA || state_ == MOE_CPU_ORACLE_REPROBE_DMA_RETURN) &&
                !coord->is_reprobing_dma(dev_id)) {
                state_               = MOE_CPU_ORACLE_STEADY_ACTIVE;
                live_pcie_q16_       = cand_q16_;
                reprobe_done_        = false;
                reprobe_return_done_ = false;
                reset_steady_window();
                has_last_decode_ts_  = true;
                last_decode_ns_      = now_ns;
                out.changed          = (live_pcie_q16_ != prev_q16);
                out.live_pcie_q16    = live_pcie_q16_;
                out.cand_pcie_frac   = cand_pcie_frac_;
                out.state            = state_;
                out.decision_reason  = "stale_reprobe_dma_evicted";
                out.abort_source     = "stale_evicted";
                return out;
            }
            if (state_ == MOE_CPU_ORACLE_PROBE_CPU && probe_cpu_done_) {
                const typename coord_t::probe_verdict pv = coord->peek_pending_verdict(dev_id);
                if (pv != coord_t::VERDICT_WAIT && pv != coord_t::VERDICT_ABORT_MISMATCH) {
                    const double avg_gpu = clean_base_avg_us_;
                    const double avg_cpu = probe_cpu_avg_us_;
                    const double ratio   = (avg_gpu > 0.0 && avg_cpu > 0.0) ? (avg_cpu / avg_gpu) : 999.0;
                    const double measured_cand = cand_pcie_frac_;
                    apply_probe_verdict(pv, avg_gpu, avg_cpu, ratio, recent_hit_rate, dev_id, coord, out);
                    has_last_decode_ts_ = false;
                    out.changed         = (live_pcie_q16_ != prev_q16);
                    out.live_pcie_q16   = live_pcie_q16_;
                    out.cand_pcie_frac  = out.decided ? measured_cand : cand_pcie_frac_;
                    out.state           = state_;
                    return out;
                }
            } else if (state_ == MOE_CPU_ORACLE_CONFIRM_DMA && confirm_done_) {
                const typename coord_t::probe_verdict cv = coord->peek_pending_verdict(dev_id);
                if (cv != coord_t::VERDICT_WAIT && cv != coord_t::VERDICT_ABORT_MISMATCH) {
                    const double measured_cand = cand_pcie_frac_;
                    apply_confirm_verdict(cv, recent_hit_rate, dev_id, coord, out);
                    has_last_decode_ts_ = false;
                    out.changed         = (live_pcie_q16_ != prev_q16);
                    out.live_pcie_q16   = live_pcie_q16_;
                    out.cand_pcie_frac  = out.decided ? measured_cand : cand_pcie_frac_;
                    out.state           = state_;
                    return out;
                }
            } else if (state_ == MOE_CPU_ORACLE_REPROBE_DMA && reprobe_done_) {
                const typename coord_t::probe_verdict rv = coord->peek_pending_verdict(dev_id);
                if (rv != coord_t::VERDICT_WAIT && rv != coord_t::VERDICT_ABORT_MISMATCH) {
                    const double measured_cand = cand_pcie_frac_;
                    if (rv == coord_t::VERDICT_CONFIRM) {
                        enter_reprobe_dma_return(dev_id, coord, out);
                    } else {
                        apply_reprobe_dma_verdict(rv, recent_hit_rate, dev_id, coord, out);
                    }
                    has_last_decode_ts_ = false;
                    out.changed         = (live_pcie_q16_ != prev_q16);
                    out.live_pcie_q16   = live_pcie_q16_;
                    out.cand_pcie_frac  = out.decided ? measured_cand : cand_pcie_frac_;
                    out.state           = state_;
                    return out;
                }
            } else if (state_ == MOE_CPU_ORACLE_REPROBE_DMA_RETURN && reprobe_return_done_) {
                const typename coord_t::probe_verdict rv = coord->peek_pending_verdict(dev_id);
                if (rv != coord_t::VERDICT_WAIT && rv != coord_t::VERDICT_ABORT_MISMATCH) {
                    const double measured_cand = cand_pcie_frac_;
                    apply_reprobe_dma_verdict(rv, recent_hit_rate, dev_id, coord, out);
                    has_last_decode_ts_ = false;
                    out.changed         = (live_pcie_q16_ != prev_q16);
                    out.live_pcie_q16   = live_pcie_q16_;
                    out.cand_pcie_frac  = out.decided ? measured_cand : cand_pcie_frac_;
                    out.state           = state_;
                    return out;
                }
            }
        }

        if (!has_last_decode_ts_) {
            has_last_decode_ts_ = true;
            last_decode_ns_     = now_ns;
            return out;
        }
        const int64_t diff_ns = now_ns - last_decode_ns_;
        last_decode_ns_       = now_ns;
        const double dt_us    = (double) diff_ns * 1e-3;
        if (!(dt_us > 0.0) || dt_us > params_.max_step_us) {
            pending_skipped_passes_ = 0;
            return out;
        }

        const double measured_cand_frac = cand_pcie_frac_;

        switch (state_) {
            case MOE_CPU_ORACLE_WARMUP: {
                ++warmup_passes_;
                warmup_wall_us_ += dt_us;
                if (warmup_passes_ >= params_.warmup_min_passes &&
                    warmup_wall_us_ >= params_.warmup_min_wall_us) {
                    start_clean_dma_base();
                }
                break;
            }
            case MOE_CPU_ORACLE_CLEAN_DMA_BASE: {
                if (probe_ntok_ == 0) {
                    probe_ntok_ = pass_mmi_ntok;
                } else if (pass_mmi_ntok != probe_ntok_) {
                    // Batch size changed (e.g. ntok=4 prompt tail -> ntok=1 decode):
                    // cancel any stale barrier wait and restart clean-DMA baseline cleanly.
                    if (coord != nullptr && dev_id >= 0) {
                        coord->cancel_probe_wait(dev_id);
                    }
                    start_clean_dma_base();
                    probe_ntok_ = pass_mmi_ntok;
                    break;
                }
                if (!clean_base_ready_) {
                    if (clean_block_idx_ == 0) {
                        ++clean_c1_passes_;
                        clean_c1_wall_us_ += dt_us;
                        if (clean_c1_passes_ >= params_.block_min_passes &&
                            clean_c1_wall_us_ >= params_.block_min_wall_us) {
                            clean_block_idx_ = 1;
                        }
                    } else {
                        ++clean_c2_passes_;
                        clean_c2_wall_us_ += dt_us;
                        if (clean_c2_passes_ >= params_.block_min_passes &&
                            clean_c2_wall_us_ >= params_.block_min_wall_us) {
                            const double avg_c1 = clean_c1_wall_us_ / (double) clean_c1_passes_;
                            const double avg_c2 = clean_c2_wall_us_ / (double) clean_c2_passes_;
                            const bool intra_drift = (avg_c1 > 0.0 && avg_c2 > 0.0 &&
                                                      avg_c1 > avg_c2 * params_.abba_drift_max_ratio);
                            const bool cross_drift = (prev_drift_a2_us_ > 0.0 && avg_c2 > 0.0 &&
                                                      prev_drift_a2_us_ > avg_c2 * params_.abba_drift_max_ratio);
                            // 17kperf v6: skip futile clean-DMA warmup drift retries when pre-probe
                            // suppression (high-hit or slow-CPU) already guarantees STEADY_DMA_ONLY.
                            const bool pre_suppressed = (recent_hit_rate >= effective_high_hit_reactivate_rate()) ||
                                                        is_slow_cpu_for_hit(recent_hit_rate);
                            if (!pre_suppressed && drift_retries_ < params_.max_drift_retries &&
                                (intra_drift || cross_drift)) {
                                ++drift_retries_;
                                drift_retry_used_ = true;
                                out.drift_retry   = true;
                                out.decision_reason = "warmup_ramp_drift_retry";
                                out.avg_a1_us     = intra_drift ? avg_c1 : prev_drift_a2_us_;
                                out.avg_a2_us     = avg_c2;
                                out.avg_gpu_us    = 0.5 * (out.avg_a1_us + avg_c2);
                                out.gpu_passes    = clean_c1_passes_ + clean_c2_passes_;
                                prev_drift_a2_us_ = avg_c2;
                                if (coord != nullptr && dev_id >= 0) {
                                    coord->cancel_probe_wait(dev_id);
                                }
                                start_clean_dma_base();
                                break;
                            }
                            prev_drift_a2_us_ = 0.0;
                            if (avg_c1 > 0.0 && avg_c2 > 0.0 &&
                                avg_c1 > avg_c2 * params_.abba_drift_max_ratio) {
                                // Retries exhausted while still ramping down: anchor to latest converged half.
                                clean_base_passes_ = clean_c2_passes_;
                                clean_base_avg_us_ = avg_c2;
                            } else {
                                clean_base_passes_ = clean_c1_passes_ + clean_c2_passes_;
                                clean_base_avg_us_ = (clean_c1_wall_us_ + clean_c2_wall_us_) / (double) clean_base_passes_;
                            }
                            clean_base_ready_   = true;
                            clean_roll_passes_  = 0;
                            clean_roll_wall_us_ = 0.0;
                        }
                    }
                } else {
                    // Rolling refresh while waiting at the cohort barrier for a slower peer
                    // (e.g., peer running drift retry): never freeze a stale early-decode baseline.
                    ++clean_roll_passes_;
                    clean_roll_wall_us_ += dt_us;
                    if (clean_roll_passes_ >= params_.block_min_passes &&
                        clean_roll_wall_us_ >= params_.block_min_wall_us) {
                        clean_c1_passes_    = clean_c2_passes_;
                        clean_c1_wall_us_   = clean_c2_wall_us_;
                        clean_c2_passes_    = clean_roll_passes_;
                        clean_c2_wall_us_   = clean_roll_wall_us_;
                        clean_roll_passes_  = 0;
                        clean_roll_wall_us_ = 0.0;
                        const double avg_c1 = clean_c1_passes_ > 0
                            ? (clean_c1_wall_us_ / (double) clean_c1_passes_) : 0.0;
                        const double avg_c2 = clean_c2_wall_us_ / (double) clean_c2_passes_;
                        if (avg_c1 > 0.0 && avg_c2 > 0.0 &&
                            avg_c1 > avg_c2 * params_.abba_drift_max_ratio) {
                            clean_base_passes_ = clean_c2_passes_;
                            clean_base_avg_us_ = avg_c2;
                        } else {
                            clean_base_passes_ = clean_c1_passes_ + clean_c2_passes_;
                            clean_base_avg_us_ = (clean_c1_wall_us_ + clean_c2_wall_us_) / (double) clean_base_passes_;
                        }
                    }
                }
                if (clean_base_ready_) {
                    // Pre-probe gate: suppress futile CPU probe on high hit rate or clearly slow CPU
                    // while still on the clean DMA graph (zero graph invalidations, zero CPU jobs).
                    // In multi-GPU cohort mode, suppression propagates unanimously so no peer probes solo.
                    const bool suppress_hit  = (recent_hit_rate >= effective_high_hit_reactivate_rate());
                    const bool suppress_slow = is_slow_cpu_for_hit(recent_hit_rate);
                    if (suppress_hit || suppress_slow) {
                        state_           = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
                        live_pcie_q16_   = 65536u;
                        last_avg_gpu_us_ = clean_base_avg_us_;
                        clear_active_threads(out);
                        ++decisions_;
                        reset_steady_window();
                        out.decided            = true;
                        out.slow_cpu_suppress  = suppress_slow;
                        out.high_hit_standdown = suppress_hit;
                        out.decision_reason    = suppress_hit ? "pre_probe_high_hit_suppress" : "pre_probe_slow_cpu_suppress";
                        out.abort_source       = "pre_probe_suppress";
                        out.avg_gpu_us         = clean_base_avg_us_;
                        out.gpu_passes         = clean_base_passes_;
                        out.clean_base_passes  = clean_base_passes_;
                        if (coord != nullptr && dev_id >= 0) {
                            uint32_t smask = 0u;
                            coord->submit_pre_probe_suppress(dev_id, now_ns, /*is_reprobe=*/false, &smask);
                            out.cohort_verdict_mask |= smask;
                        }
                        break;
                    }
                    // Wait at cohort barrier until all live peer GPUs finish their clean-DMA baseline
                    // on the same ntok and unanimously agree to probe.
                    using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
                    uint32_t released_mask   = 0u;
                    uint32_t suppressed_mask = 0u;
                    uint32_t evicted_mask    = 0u;
                    uint32_t members_mask    = (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : 0u;
                    const typename coord_t::entry_result eres = (coord == nullptr || dev_id < 0)
                        ? coord_t::ENTRY_RELEASED
                        : coord->request_probe_entry_ex(
                                dev_id, now_ns, probe_ntok_, /*want_suppress=*/false,
                                &released_mask, &suppressed_mask, /*wait_for_settled_peers=*/false,
                                &evicted_mask, &members_mask);
                    out.evicted_mask = evicted_mask;
                    if (eres == coord_t::ENTRY_SUPPRESSED) {
                        state_           = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
                        live_pcie_q16_   = 65536u;
                        last_avg_gpu_us_ = clean_base_avg_us_;
                        clear_active_threads(out);
                        ++decisions_;
                        reset_steady_window();
                        out.decided              = true;
                        out.high_hit_standdown   = true;
                        out.cohort_verdict_mask |= suppressed_mask;
                        out.members_mask         = members_mask;
                        out.decision_reason      = "cohort_pre_probe_suppress";
                        out.abort_source         = "pre_probe_suppress";
                        out.avg_gpu_us           = clean_base_avg_us_;
                        out.gpu_passes           = clean_base_passes_;
                        out.clean_base_passes    = clean_base_passes_;
                        break;
                    }
                    if (eres == coord_t::ENTRY_RELEASED) {
                        out.cohort_release_mask = released_mask;
                        out.probe_entered       = true;
                        out.decision_reason     = "probe_entry";
                        out.members_mask        = members_mask;
                        if (coord != nullptr && dev_id >= 0) {
                            out.cohort_epoch   = coord->slot_epoch(dev_id);
                            out.cohort_round   = coord->current_round();
                            out.peer_live_mask = coord->live_peer_mask(dev_id, now_ns);
                        }
                        start_probe_cpu(/*need_recapture_discard=*/true);
                    }
                }
                break;
            }
            case MOE_CPU_ORACLE_PROBE_CPU: {
                if (probe_ntok_ > 0 && pass_mmi_ntok != probe_ntok_) {
                    ++ntok_mismatch_streak_;
                    has_last_decode_ts_ = false;
                    if (ntok_mismatch_streak_ >= 4) {
                        if (coord != nullptr && dev_id >= 0) {
                            // Sustained batch-size change mid-probe across cohort (e.g. ntok 4 -> 1):
                            // invalidate the entire cohort round cleanly so no peer stalls or leaks state.
                            uint32_t abort_peers = 0u;
                            if (coord->request_mismatch_abort(dev_id, now_ns, pass_mmi_ntok, &abort_peers)) {
                                out.cohort_verdict_mask |= abort_peers;
                                out.decision_reason      = "probe_mismatch_abort";
                                out.abort_source         = "ntok_mismatch";
                                abort_to_clean_dma_base(pass_mmi_ntok);
                                coord->finish_abort_round(dev_id);
                            }
                        } else if (active_devices_ <= 1) {
                            // Sustained batch-size change mid-probe on single device:
                            // abort mismatched probe cleanly back to CLEAN_DMA_BASE.
                            out.decision_reason = "probe_mismatch_abort";
                            out.abort_source    = "ntok_mismatch";
                            abort_to_clean_dma_base(pass_mmi_ntok);
                        }
                    }
                    break;
                }
                ntok_mismatch_streak_ = 0;
                if (in_discard_) {
                    ++discard_passes_;
                    discard_wall_us_ += dt_us;
                    if (discard_passes_ >= params_.discard_min_passes &&
                        discard_wall_us_ >= params_.discard_min_wall_us) {
                        in_discard_ = false;
                    }
                    break;
                }
                if (!probe_cpu_done_) {
                    ++probe_cpu_passes_;
                    probe_cpu_wall_us_ += dt_us;
                    const double target_probe_wall = effective_probe_min_wall_us();
                    const bool full_window_done =
                        (probe_cpu_passes_ >= 2 * params_.block_min_passes &&
                         probe_cpu_wall_us_ >= target_probe_wall);
                    // Multi-GPU early stop: after one full clean-block equivalent (250 ms),
                    // if CPU is already clearly slower than clean DMA (>= multi_dev_early_stop_ratio),
                    // end the probe early to cut CPU-wired tax without altering single-GPU behavior.
                    bool early_loss_stop = false;
                    if (!full_window_done && active_devices_ > 1 && clean_base_avg_us_ > 0.0 &&
                        probe_cpu_passes_ >= params_.block_min_passes &&
                        probe_cpu_wall_us_ >= params_.block_min_wall_us) {
                        const double cur_avg = probe_cpu_wall_us_ / (double) probe_cpu_passes_;
                        if (cur_avg > clean_base_avg_us_ * params_.multi_dev_early_stop_ratio) {
                            early_loss_stop = true;
                        }
                    }
                    if (full_window_done || early_loss_stop) {
                        probe_cpu_avg_us_ = probe_cpu_wall_us_ / (double) probe_cpu_passes_;
                        probe_cpu_done_   = true;
                    }
                }
                if (probe_cpu_done_) {
                    const double avg_gpu = clean_base_avg_us_;
                    const double avg_cpu = probe_cpu_avg_us_;
                    const double ratio   = (avg_gpu > 0.0 && avg_cpu > 0.0) ? (avg_cpu / avg_gpu) : 999.0;
                    const bool   multi_bo_high_hit =
                        (active_devices_ > 1 && params_.multi_dev_backoff_max_hit_rate > 0.0 &&
                         recent_hit_rate >= params_.multi_dev_backoff_max_hit_rate);
                    const bool   multi_bo_frag_cpu =
                        (active_devices_ > 1 && observed_cpu_gbs_ > 0.0 && cpu_bench_gbs_ > 0.0 &&
                         params_.steady_refine_min_cpu_bench_ratio > 0.0 &&
                         observed_cpu_gbs_ < cpu_bench_gbs_ * params_.steady_refine_min_cpu_bench_ratio);
                    const double win_r = effective_abba_win_ratio();
                    const bool   can_bo  = !backoff_tried_ && cand_pcie_frac_ < params_.backoff_max_cand_frac &&
                                           !multi_bo_high_hit && !multi_bo_frag_cpu;
                    const double bo_cap  = effective_backoff_max_loss_ratio();

                    using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
                    typename coord_t::probe_verdict verdict = coord_t::VERDICT_DMA_ONLY;
                    if (coord != nullptr && dev_id >= 0) {
                        verdict = coord->submit_probe_result(
                                dev_id, now_ns, ratio, win_r,
                                can_bo, bo_cap, &out.cohort_verdict_mask,
                                avg_cpu, avg_gpu,
                                params_.confirm_weighted_worst_a2_cap);
                        if (verdict == coord_t::VERDICT_ABORT_MISMATCH) {
                            int      abort_ntok     = 0;
                            bool     abort_is_drift = false;
                            uint64_t abort_epoch    = 0u;
                            uint64_t abort_round    = 0u;
                            uint32_t abort_members  = 0u;
                            const bool had_pending = coord->peek_pending_abort(
                                    dev_id, &abort_ntok, &abort_is_drift,
                                    &abort_epoch, &abort_round, &abort_members);
                            if (abort_is_drift) {
                                ++confirm_drift_retries_;
                                drift_retry_used_ = true;
                            }
                            if (abort_epoch > 0u) { out.cohort_epoch = abort_epoch; }
                            if (abort_round > 0u) { out.cohort_round = abort_round; }
                            if (abort_members != 0u) { out.members_mask = abort_members; }
                            out.decision_reason = abort_is_drift ? "confirm_drift_abort" : "probe_mismatch_abort";
                            out.abort_source    = abort_is_drift ? "confirm_drift"
                                                                 : (had_pending ? "pending_abort" : "epoch_mismatch");
                            abort_to_clean_dma_base(abort_ntok > 0 ? abort_ntok : pass_mmi_ntok);
                            coord->finish_abort_round(dev_id);
                            break;
                        }
                        if (verdict == coord_t::VERDICT_WAIT) {
                            break;
                        }
                    } else {
                        if (ratio <= win_r) {
                            verdict = coord_t::VERDICT_CONFIRM;
                        } else if (can_bo && ratio <= bo_cap) {
                            verdict = coord_t::VERDICT_BACKOFF;
                        } else {
                            verdict = coord_t::VERDICT_DMA_ONLY;
                        }
                    }

                    apply_probe_verdict(verdict, avg_gpu, avg_cpu, ratio, recent_hit_rate, dev_id, coord, out);
                }
                break;
            }
            case MOE_CPU_ORACLE_CONFIRM_DMA: {
                if (probe_ntok_ > 0 && pass_mmi_ntok != probe_ntok_) {
                    ++ntok_mismatch_streak_;
                    has_last_decode_ts_ = false;
                    if (ntok_mismatch_streak_ >= 4) {
                        if (coord != nullptr && dev_id >= 0) {
                            // Sustained batch-size change during CONFIRM_DMA across cohort:
                            // invalidate the entire cohort round cleanly back to CLEAN_DMA_BASE.
                            uint32_t abort_peers = 0u;
                            if (coord->request_mismatch_abort(dev_id, now_ns, pass_mmi_ntok, &abort_peers)) {
                                out.cohort_verdict_mask |= abort_peers;
                                out.decision_reason      = "confirm_mismatch_abort";
                                out.abort_source         = "ntok_mismatch";
                                abort_to_clean_dma_base(pass_mmi_ntok);
                                coord->finish_abort_round(dev_id);
                            }
                        } else if (active_devices_ <= 1) {
                            // Already on clean DMA graph (zero graph invalidation): restart baseline
                            // on the new decode batch size.
                            out.decision_reason = "confirm_mismatch_abort";
                            out.abort_source    = "ntok_mismatch";
                            abort_to_clean_dma_base(pass_mmi_ntok);
                        }
                    }
                    break;
                }
                ntok_mismatch_streak_ = 0;
                if (in_discard_) {
                    ++discard_passes_;
                    discard_wall_us_ += dt_us;
                    if (discard_passes_ >= params_.discard_min_passes &&
                        discard_wall_us_ >= params_.discard_min_wall_us) {
                        in_discard_ = false;
                    }
                    break;
                }
                if (!confirm_done_) {
                    ++confirm_passes_;
                    confirm_wall_us_ += dt_us;
                    if (confirm_passes_ >= params_.confirm_measure_passes &&
                        confirm_wall_us_ >= effective_confirm_measure_wall_us()) {
                        confirm_avg_us_ = confirm_wall_us_ / (double) confirm_passes_;
                        confirm_done_   = true;
                    }
                }
                if (confirm_done_) {
                    const double avg_a1  = clean_base_avg_us_;
                    const double avg_a2  = confirm_avg_us_;
                    const double avg_sym = (avg_a1 > 0.0 && avg_a2 > 0.0) ? 0.5 * (avg_a1 + avg_a2) : avg_a2;
                    const double win_r   = effective_abba_win_ratio();
                    const bool confirmed = (avg_a2 > 0.0 && probe_cpu_avg_us_ > 0.0 &&
                                            probe_cpu_avg_us_ <= avg_a2 * win_r &&
                                            probe_cpu_avg_us_ <= avg_sym * win_r);

                    // R4: Bounded cold-start ramp retry when CONFIRM_DMA sees A1 >> A2 (>15% faster
                    // after warmup). Works on single-GPU (as before) and coordinates cleanly across
                    // multi-GPU cohort without relaxing 0.95/1.00 win thresholds.
                    const double confirm_drift_hit_cap =
                        effective_high_hit_reactivate_rate() - params_.confirm_drift_hit_margin;
                    const bool multi_frag_cpu =
                        (active_devices_ > 1 && observed_cpu_gbs_ > 0.0 && cpu_bench_gbs_ > 0.0 &&
                         params_.steady_refine_min_cpu_bench_ratio > 0.0 &&
                         observed_cpu_gbs_ < cpu_bench_gbs_ * params_.steady_refine_min_cpu_bench_ratio);
                    const bool confirm_ramp_detected =
                        !confirmed &&
                        confirm_drift_retries_ < params_.max_confirm_drift_retries &&
                        avg_a1 > 0.0 && avg_a2 > 0.0 &&
                        avg_a1 > avg_a2 * params_.abba_drift_max_ratio &&
                        probe_cpu_avg_us_ > avg_a2 &&
                        !(recent_hit_rate >= confirm_drift_hit_cap) &&
                        !is_slow_cpu_for_hit(recent_hit_rate) &&
                        !multi_frag_cpu;

                    if (confirm_ramp_detected && active_devices_ <= 1) {
                        ++confirm_drift_retries_;
                        drift_retry_used_     = true;
                        out.drift_retry       = true;
                        out.decision_reason   = "confirm_ramp_drift_retry";
                        out.avg_a1_us         = avg_a1;
                        out.avg_a2_us         = avg_a2;
                        out.avg_gpu_us        = avg_a2;
                        out.gpu_passes        = confirm_passes_;
                        out.clean_base_passes = clean_base_passes_;
                        out.confirm_passes    = confirm_passes_;
                        out.confirm_wall_us   = confirm_wall_us_;
                        const int64_t seed_passes  = confirm_passes_;
                        const double  seed_wall_us = confirm_wall_us_;
                        const int     keep_ntok    = probe_ntok_;
                        start_clean_dma_base();
                        probe_ntok_       = keep_ntok;
                        clean_block_idx_  = 1;
                        clean_c1_passes_  = seed_passes;
                        clean_c1_wall_us_ = seed_wall_us;
                        break;
                    }
                    if (confirm_ramp_detected && active_devices_ > 1 && coord != nullptr && dev_id >= 0) {
                        uint32_t abort_peers = 0u;
                        if (coord->request_mismatch_abort(
                                dev_id, now_ns, probe_ntok_, &abort_peers, /*is_drift_abort=*/true)) {
                            ++confirm_drift_retries_;
                            drift_retry_used_        = true;
                            out.drift_retry          = true;
                            out.decision_reason      = "confirm_ramp_drift_retry";
                            out.abort_source         = "confirm_drift";
                            out.cohort_verdict_mask |= abort_peers;
                            out.avg_a1_us            = avg_a1;
                            out.avg_a2_us            = avg_a2;
                            out.avg_gpu_us           = avg_a2;
                            out.gpu_passes           = confirm_passes_;
                            out.clean_base_passes    = clean_base_passes_;
                            out.confirm_passes       = confirm_passes_;
                            out.confirm_wall_us      = confirm_wall_us_;
                            const int64_t seed_passes  = confirm_passes_;
                            const double  seed_wall_us = confirm_wall_us_;
                            const int     keep_ntok    = probe_ntok_;
                            abort_to_clean_dma_base(keep_ntok);
                            clean_block_idx_  = 1;
                            clean_c1_passes_  = seed_passes;
                            clean_c1_wall_us_ = seed_wall_us;
                            coord->finish_abort_round(dev_id);
                            break;
                        }
                    }

                    using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
                    typename coord_t::probe_verdict verdict = confirmed
                        ? coord_t::VERDICT_ACTIVATE
                        : coord_t::VERDICT_DMA_ONLY;
                    if (coord != nullptr && dev_id >= 0) {
                        const double ratio_a2  = (avg_a2 > 0.0 && probe_cpu_avg_us_ > 0.0)
                            ? (probe_cpu_avg_us_ / avg_a2) : 999.0;
                        const double ratio_sym = (avg_sym > 0.0 && probe_cpu_avg_us_ > 0.0)
                            ? (probe_cpu_avg_us_ / avg_sym) : 999.0;
                        verdict = coord->submit_confirm_result(
                                dev_id, now_ns, confirmed, &out.cohort_verdict_mask,
                                ratio_a2, ratio_sym, win_r,
                                probe_cpu_avg_us_, avg_a2, avg_sym,
                                !confirm_gray_retry_used_,
                                params_.confirm_gray_zone_margin,
                                params_.confirm_weighted_worst_a2_cap);
                        if (verdict == coord_t::VERDICT_ABORT_MISMATCH) {
                            int      abort_ntok     = 0;
                            bool     abort_is_drift = false;
                            uint64_t abort_epoch    = 0u;
                            uint64_t abort_round    = 0u;
                            uint32_t abort_members  = 0u;
                            const bool had_pending = coord->peek_pending_abort(
                                    dev_id, &abort_ntok, &abort_is_drift,
                                    &abort_epoch, &abort_round, &abort_members);
                            if (abort_is_drift) {
                                ++confirm_drift_retries_;
                                drift_retry_used_ = true;
                            }
                            if (abort_epoch > 0u) { out.cohort_epoch = abort_epoch; }
                            if (abort_round > 0u) { out.cohort_round = abort_round; }
                            if (abort_members != 0u) { out.members_mask = abort_members; }
                            out.decision_reason = abort_is_drift ? "confirm_drift_abort" : "confirm_mismatch_abort";
                            out.abort_source    = abort_is_drift ? "confirm_drift"
                                                                 : (had_pending ? "pending_abort" : "epoch_mismatch");
                            abort_to_clean_dma_base(abort_ntok > 0 ? abort_ntok : pass_mmi_ntok);
                            coord->finish_abort_round(dev_id);
                            break;
                        }
                        if (verdict == coord_t::VERDICT_WAIT) {
                            break;
                        }
                    }

                    apply_confirm_verdict(verdict, recent_hit_rate, dev_id, coord, out);
                }
                break;
            }
            case MOE_CPU_ORACLE_STEADY_ACTIVE: {
                push_steady_sample(dt_us);
                if (steady_passes_ >= params_.reprobe_min_passes &&
                    steady_wall_us_ >= active_reprobe_cooldown_us_) {
                    if (capture_steady_baseline()) {
                        uint32_t released_mask = 0u;
                        uint32_t evicted_mask  = 0u;
                        uint32_t members_mask  = (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : 0u;
                        const bool can_enter = (coord == nullptr || dev_id < 0)
                            ? true
                            : coord->request_reprobe_dma_entry(
                                dev_id, now_ns, pass_mmi_ntok,
                                &released_mask, &evicted_mask, &members_mask);
                        out.evicted_mask = evicted_mask;
                        if (can_enter) {
                            probe_ntok_             = pass_mmi_ntok;
                            ntok_mismatch_streak_   = 0;
                            state_                  = MOE_CPU_ORACLE_REPROBE_DMA;
                            in_discard_             = true;
                            discard_passes_         = 0;
                            discard_wall_us_        = 0.0;
                            reprobe_passes_                  = 0;
                            reprobe_wall_us_                 = 0.0;
                            reprobe_done_                    = false;
                            reprobe_return_done_             = false;
                            reprobe_last_drift_inconclusive_ = false;
                            reprobe_last_slow_sym_           = false;
                            reprobe_last_want_restore_       = false;
                            live_pcie_q16_                   = 65536u;
                            ++reprobes_;
                            out.cohort_release_mask = released_mask;
                            out.is_reprobe          = true;
                            out.members_mask        = members_mask;
                            out.decision_reason     = "steady_active_reprobe_dma";
                            if (coord != nullptr && dev_id >= 0) {
                                out.cohort_epoch   = coord->slot_epoch(dev_id);
                                out.cohort_round   = coord->current_round();
                                out.peer_live_mask = coord->live_peer_mask(dev_id, now_ns);
                            }
                        }
                    }
                }
                break;
            }
            case MOE_CPU_ORACLE_STEADY_DMA_ONLY: {
                push_steady_sample(dt_us);
                // Regime-shift check (17kperf v6-r3): if hit rate dropped >= 12pp since last loss
                // (clear or mild), clear any clear-loss backoff counters and shorten remaining cooldown
                // to <= regime_shift_mild_cooldown_us (10 s) without extending it or resetting steady_wall_us_.
                if (consecutive_dma_wins_ > 0 && recent_hit_rate >= 0.0 && last_loss_hit_rate_ >= 0.0 &&
                    (last_loss_hit_rate_ - recent_hit_rate) >= params_.regime_shift_hit_drop) {
                    if (consecutive_clear_losses_ > 0) {
                        consecutive_dma_wins_     = 0;
                        consecutive_clear_losses_ = 0;
                    }
                    dma_reprobe_cooldown_us_ = std::min(
                            dma_reprobe_cooldown_us_,
                            steady_wall_us_ + params_.regime_shift_mild_cooldown_us);
                    last_loss_hit_rate_ = -1.0;
                }
                if (steady_passes_ >= params_.reprobe_min_passes &&
                    steady_wall_us_ >= dma_reprobe_cooldown_us_) {
                    const bool suppress_hit     = (recent_hit_rate >= effective_high_hit_reactivate_rate());
                    const bool suppress_slow    = is_slow_cpu_for_hit(recent_hit_rate);
                    const bool suppress_loss    = (params_.max_clear_dma_losses > 0 &&
                                                   consecutive_clear_losses_ >= params_.max_clear_dma_losses);
                    const bool suppress_no_idle = params_.pregate.enabled &&
                                                  (no_idle_yield_blocked_ ||
                                                   (pregate_has_idle_sample_ && avail_idle_cores_ < params_.pregate.min_idle_cores));
                    if (!suppress_hit && !suppress_slow && !suppress_loss && !suppress_no_idle && capture_steady_baseline()) {
                        using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
                        uint32_t released_mask   = 0u;
                        uint32_t suppressed_mask = 0u;
                        uint32_t evicted_mask    = 0u;
                        uint32_t members_mask    = (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : 0u;
                        const typename coord_t::entry_result eres = (coord == nullptr || dev_id < 0)
                            ? coord_t::ENTRY_RELEASED
                            : coord->request_probe_entry_ex(
                                dev_id, now_ns, pass_mmi_ntok, /*want_suppress=*/false,
                                &released_mask, &suppressed_mask, /*wait_for_settled_peers=*/true,
                                &evicted_mask, &members_mask);
                        out.evicted_mask = evicted_mask;
                        if (eres == coord_t::ENTRY_RELEASED) {
                            reprobe_waiting_        = false;
                            probe_ntok_             = pass_mmi_ntok;
                            ntok_mismatch_streak_   = 0;
                            restore_active_threads(out);
                            out.cohort_release_mask = released_mask;
                            out.probe_entered       = true;
                            out.is_reprobe          = true;
                            out.members_mask        = members_mask;
                            out.decision_reason     = "reprobe_entry";
                            if (coord != nullptr && dev_id >= 0) {
                                out.cohort_epoch   = coord->slot_epoch(dev_id);
                                out.cohort_round   = coord->current_round();
                                out.peer_live_mask = coord->live_peer_mask(dev_id, now_ns);
                            }
                            state_                  = MOE_CPU_ORACLE_REPROBE_CPU;
                            in_discard_             = true;
                            discard_passes_         = 0;
                            discard_wall_us_        = 0.0;
                            reprobe_passes_         = 0;
                            reprobe_wall_us_        = 0.0;
                            reprobe_done_           = false;
                            reprobe_cpu_avg_us_     = 0.0;
                            live_pcie_q16_          = cand_q16_;
                            ++reprobes_;
                        } else if (eres == coord_t::ENTRY_SUPPRESSED) {
                            reprobe_waiting_         = false;
                            steady_passes_           = 0;
                            steady_wall_us_          = 0.0;
                            out.cohort_verdict_mask |= suppressed_mask;
                            out.is_reprobe           = true;
                            out.decision_reason      = "cohort_reprobe_suppress";
                            out.abort_source         = "pre_probe_suppress";
                        } else {
                            reprobe_waiting_ = true;
                        }
                    } else {
                        reprobe_waiting_ = false;
                        if (suppress_hit || suppress_slow || suppress_loss || suppress_no_idle) {
                            if (coord != nullptr && dev_id >= 0) {
                                uint32_t smask = 0u;
                                coord->submit_pre_probe_suppress(dev_id, now_ns, /*is_reprobe=*/true, &smask);
                                out.cohort_verdict_mask |= smask;
                            }
                            out.is_reprobe         = true;
                            out.reprobe_suppressed = true;
                            out.recent_hit_rate    = recent_hit_rate;
                            out.hit_gate_rate      = effective_high_hit_reactivate_rate();
                            out.decision_reason    = suppress_hit
                                ? "reprobe_high_hit_suppress"
                                : (suppress_slow ? "reprobe_slow_cpu_suppress"
                                                 : (suppress_no_idle ? "reprobe_no_idle_cores_suppress"
                                                                     : "reprobe_loss_cap_suppress"));
                            out.abort_source       = suppress_no_idle ? "no_idle_cores_yield" : "pre_probe_suppress";
                            steady_passes_  = 0;
                            steady_wall_us_ = 0.0;
                        }
                        // Note: if !suppress_* and capture_steady_baseline() returned false (e.g. just exited
                        // fast_skip with clean cur_win not yet full), keep steady_wall_us_ intact so the next
                        // ~500 ms of unskipped passes completes a clean single-pass baseline before reprobing.
                    }
                }
                break;
            }
            case MOE_CPU_ORACLE_REPROBE_DMA: {
                if (probe_ntok_ > 0 && pass_mmi_ntok != probe_ntok_) {
                    ++ntok_mismatch_streak_;
                    has_last_decode_ts_ = false;
                    if (ntok_mismatch_streak_ >= 4) {
                        if (coord != nullptr && dev_id >= 0) {
                            uint32_t abort_peers = 0u;
                            if (coord->request_mismatch_abort(dev_id, now_ns, pass_mmi_ntok, &abort_peers)) {
                                out.cohort_verdict_mask |= abort_peers;
                                out.is_reprobe           = true;
                                out.decision_reason      = "reprobe_dma_mismatch_abort";
                                out.abort_source         = "ntok_mismatch";
                                state_                   = MOE_CPU_ORACLE_STEADY_ACTIVE;
                                live_pcie_q16_           = cand_q16_;
                                reprobe_done_            = false;
                                ntok_mismatch_streak_    = 0;
                                reset_steady_window();
                                coord->finish_abort_round(dev_id);
                            }
                        } else if (active_devices_ <= 1) {
                            out.is_reprobe        = true;
                            out.decision_reason   = "reprobe_dma_mismatch_abort";
                            out.abort_source      = "ntok_mismatch";
                            state_                = MOE_CPU_ORACLE_STEADY_ACTIVE;
                            live_pcie_q16_        = cand_q16_;
                            reprobe_done_         = false;
                            ntok_mismatch_streak_ = 0;
                            reset_steady_window();
                        }
                    }
                    break;
                }
                ntok_mismatch_streak_ = 0;
                if (in_discard_) {
                    ++discard_passes_;
                    discard_wall_us_ += dt_us;
                    if (discard_passes_ >= params_.discard_min_passes &&
                        discard_wall_us_ >= params_.discard_min_wall_us) {
                        in_discard_ = false;
                    }
                    break;
                }
                if (!reprobe_done_) {
                    ++reprobe_passes_;
                    reprobe_wall_us_ += dt_us;
                    if (reprobe_passes_ >= params_.reprobe_measure_passes &&
                        reprobe_wall_us_ >= params_.reprobe_measure_wall_us) {
                        reprobe_cpu_avg_us_ = reprobe_wall_us_ / (double) reprobe_passes_;
                        reprobe_done_       = true;
                    }
                }
                if (reprobe_done_) {
                    const double avg_gpu     = reprobe_cpu_avg_us_;
                    const double avg_cpu     = baseline_avg_us_;
                    const bool   slow        = (avg_gpu > 0.0 && avg_cpu > avg_gpu * params_.reprobe_standdown_ratio);
                    const bool   want_return = slow;

                    using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
                    typename coord_t::probe_verdict verdict = want_return
                        ? coord_t::VERDICT_CONFIRM
                        : coord_t::VERDICT_ACTIVATE;
                    if (coord != nullptr && dev_id >= 0) {
                        verdict = coord->submit_reprobe_dma_result(
                                dev_id, now_ns, /*want_standdown=*/false, /*want_restore_frac=*/false,
                                &out.cohort_verdict_mask, want_return);
                        if (verdict == coord_t::VERDICT_ABORT_MISMATCH) {
                            uint64_t abort_epoch    = 0u;
                            uint64_t abort_round    = 0u;
                            uint32_t abort_members  = 0u;
                            const bool had_pending = coord->peek_pending_abort(
                                    dev_id, nullptr, nullptr,
                                    &abort_epoch, &abort_round, &abort_members);
                            if (abort_epoch > 0u) { out.cohort_epoch = abort_epoch; }
                            if (abort_round > 0u) { out.cohort_round = abort_round; }
                            if (abort_members != 0u) { out.members_mask = abort_members; }
                            coord->finish_abort_round(dev_id);
                            state_                           = MOE_CPU_ORACLE_STEADY_ACTIVE;
                            live_pcie_q16_                   = cand_q16_;
                            reprobe_done_                    = false;
                            reprobe_return_done_             = false;
                            reprobe_last_drift_inconclusive_ = false;
                            reprobe_last_slow_sym_           = false;
                            reprobe_last_want_restore_       = false;
                            out.is_reprobe       = true;
                            out.decision_reason  = "reprobe_dma_mismatch_abort";
                            out.abort_source     = had_pending ? "pending_abort" : "epoch_mismatch";
                            reset_steady_window();
                            break;
                        }
                        if (verdict == coord_t::VERDICT_WAIT) {
                            break;
                        }
                    }
                    if (verdict == coord_t::VERDICT_CONFIRM) {
                        enter_reprobe_dma_return(dev_id, coord, out);
                    } else {
                        apply_reprobe_dma_verdict(verdict, recent_hit_rate, dev_id, coord, out);
                    }
                }
                break;
            }
            case MOE_CPU_ORACLE_REPROBE_DMA_RETURN: {
                if (probe_ntok_ > 0 && pass_mmi_ntok != probe_ntok_) {
                    ++ntok_mismatch_streak_;
                    has_last_decode_ts_ = false;
                    if (ntok_mismatch_streak_ >= 4) {
                        if (coord != nullptr && dev_id >= 0) {
                            uint32_t abort_peers = 0u;
                            if (coord->request_mismatch_abort(dev_id, now_ns, pass_mmi_ntok, &abort_peers)) {
                                out.cohort_verdict_mask |= abort_peers;
                                out.is_reprobe           = true;
                                out.decision_reason      = "reprobe_dma_mismatch_abort";
                                out.abort_source         = "ntok_mismatch";
                                state_                           = MOE_CPU_ORACLE_STEADY_ACTIVE;
                                live_pcie_q16_                   = cand_q16_;
                                reprobe_done_                    = false;
                                reprobe_return_done_             = false;
                                reprobe_last_drift_inconclusive_ = false;
                                reprobe_last_slow_sym_           = false;
                                reprobe_last_want_restore_       = false;
                                ntok_mismatch_streak_            = 0;
                                reset_steady_window();
                                coord->finish_abort_round(dev_id);
                            }
                        } else if (active_devices_ <= 1) {
                            out.is_reprobe                   = true;
                            out.decision_reason              = "reprobe_dma_mismatch_abort";
                            out.abort_source                 = "ntok_mismatch";
                            state_                           = MOE_CPU_ORACLE_STEADY_ACTIVE;
                            live_pcie_q16_                   = cand_q16_;
                            reprobe_done_                    = false;
                            reprobe_return_done_             = false;
                            reprobe_last_drift_inconclusive_ = false;
                            reprobe_last_slow_sym_           = false;
                            reprobe_last_want_restore_       = false;
                            ntok_mismatch_streak_            = 0;
                            reset_steady_window();
                        }
                    }
                    break;
                }
                ntok_mismatch_streak_ = 0;
                if (in_discard_) {
                    ++discard_passes_;
                    discard_wall_us_ += dt_us;
                    if (discard_passes_ >= params_.discard_min_passes &&
                        discard_wall_us_ >= params_.discard_min_wall_us) {
                        in_discard_ = false;
                    }
                    break;
                }
                if (!reprobe_return_done_) {
                    ++reprobe_return_passes_;
                    reprobe_return_wall_us_ += dt_us;
                    if (reprobe_return_passes_ >= params_.reprobe_measure_passes &&
                        reprobe_return_wall_us_ >= params_.reprobe_measure_wall_us) {
                        reprobe_return_avg_us_ = reprobe_return_wall_us_ / (double) reprobe_return_passes_;
                        reprobe_return_done_   = true;
                    }
                }
                if (reprobe_return_done_) {
                    const double avg_a1 = baseline_avg_us_;
                    const double avg_a2 = reprobe_return_avg_us_;
                    const double avg_gpu = reprobe_cpu_avg_us_;
                    const double min_a = (avg_a1 < avg_a2) ? avg_a1 : avg_a2;
                    const double max_a = (avg_a1 > avg_a2) ? avg_a1 : avg_a2;
                    const double drift = (min_a > 0.0) ? ((max_a - min_a) / min_a) : 0.0;
                    const bool   drift_inconclusive = (drift > params_.reprobe_return_drift_max_ratio);
                    const double avg_cpu_sym = 0.5 * (avg_a1 + avg_a2);
                    const bool   slow_sym = !drift_inconclusive &&
                                            (avg_gpu > 0.0 && avg_cpu_sym > avg_gpu * params_.reprobe_standdown_ratio);
                    const bool   catastrophic = slow_sym &&
                                                (avg_cpu_sym >= avg_gpu * params_.reprobe_immediate_standdown_ratio) &&
                                                (avg_a1 >= avg_gpu * params_.reprobe_immediate_side_ratio) &&
                                                (avg_a2 >= avg_gpu * params_.reprobe_immediate_side_ratio);
                    const bool   want_restore = slow_sym && !reprobe_frac_recovery_tried_ &&
                                                cand_pcie_frac_ > active_win_pcie_frac_ + 0.10;
                    const bool   want_confirm = slow_sym && !want_restore && !catastrophic &&
                                                reprobe_dma_slow_streak_ == 0;
                    const bool   want_sd      = slow_sym && !want_restore && !want_confirm;
                    const bool   want_backoff = drift_inconclusive || want_restore || want_confirm;
                    reprobe_last_drift_inconclusive_ = drift_inconclusive;
                    reprobe_last_slow_sym_           = slow_sym;
                    reprobe_last_want_restore_       = want_restore;

                    using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
                    const uint8_t local_backoff_flags = (uint8_t) (
                        (drift_inconclusive ? (uint8_t) coord_t::REPROBE_BACKOFF_DRIFT        : (uint8_t) 0u) |
                        (want_restore       ? (uint8_t) coord_t::REPROBE_BACKOFF_RESTORE_FRAC : (uint8_t) 0u) |
                        (want_confirm       ? (uint8_t) coord_t::REPROBE_BACKOFF_CONFIRM      : (uint8_t) 0u));
                    typename coord_t::probe_verdict verdict = want_sd
                        ? coord_t::VERDICT_DMA_ONLY
                        : (want_backoff ? coord_t::VERDICT_BACKOFF : coord_t::VERDICT_ACTIVATE);
                    if (coord != nullptr && dev_id >= 0) {
                        verdict = coord->submit_reprobe_dma_result(
                                dev_id, now_ns, want_sd, want_backoff, &out.cohort_verdict_mask,
                                /*want_return=*/false, local_backoff_flags);
                        if (verdict == coord_t::VERDICT_ABORT_MISMATCH) {
                            uint64_t abort_epoch    = 0u;
                            uint64_t abort_round    = 0u;
                            uint32_t abort_members  = 0u;
                            const bool had_pending = coord->peek_pending_abort(
                                    dev_id, nullptr, nullptr,
                                    &abort_epoch, &abort_round, &abort_members);
                            if (abort_epoch > 0u) { out.cohort_epoch = abort_epoch; }
                            if (abort_round > 0u) { out.cohort_round = abort_round; }
                            if (abort_members != 0u) { out.members_mask = abort_members; }
                            coord->finish_abort_round(dev_id);
                            state_                           = MOE_CPU_ORACLE_STEADY_ACTIVE;
                            live_pcie_q16_                   = cand_q16_;
                            reprobe_done_                    = false;
                            reprobe_return_done_             = false;
                            reprobe_last_drift_inconclusive_ = false;
                            reprobe_last_slow_sym_           = false;
                            reprobe_last_want_restore_       = false;
                            out.is_reprobe       = true;
                            out.decision_reason  = "reprobe_dma_mismatch_abort";
                            out.abort_source     = had_pending ? "pending_abort" : "epoch_mismatch";
                            reset_steady_window();
                            break;
                        }
                        if (verdict == coord_t::VERDICT_WAIT) {
                            break;
                        }
                    }
                    apply_reprobe_dma_verdict(verdict, recent_hit_rate, dev_id, coord, out);
                }
                break;
            }
            case MOE_CPU_ORACLE_REPROBE_CPU: {
                if (probe_ntok_ > 0 && pass_mmi_ntok != probe_ntok_) {
                    ++ntok_mismatch_streak_;
                    has_last_decode_ts_ = false;
                    if (ntok_mismatch_streak_ >= 4) {
                        if (coord != nullptr && dev_id >= 0) {
                            uint32_t abort_peers = 0u;
                            if (coord->request_mismatch_abort(dev_id, now_ns, pass_mmi_ntok, &abort_peers)) {
                                out.cohort_verdict_mask |= abort_peers;
                                out.is_reprobe           = true;
                                out.decision_reason      = "reprobe_mismatch_abort";
                                out.abort_source         = "ntok_mismatch";
                                state_                   = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
                                live_pcie_q16_           = 65536u;
                                clear_active_threads(out);
                                reprobe_done_            = false;
                                reprobe_waiting_         = false;
                                ntok_mismatch_streak_    = 0;
                                reset_steady_window();
                                coord->finish_abort_round(dev_id);
                                coord->heartbeat_pass(dev_id, now_ns, /*settled_dma=*/true, pass_mmi_ntok, /*is_decode=*/true);
                            }
                        } else if (active_devices_ <= 1) {
                            out.is_reprobe        = true;
                            out.decision_reason   = "reprobe_mismatch_abort";
                            out.abort_source      = "ntok_mismatch";
                            state_                = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
                            live_pcie_q16_        = 65536u;
                            clear_active_threads(out);
                            reprobe_done_         = false;
                            reprobe_waiting_      = false;
                            ntok_mismatch_streak_ = 0;
                            reset_steady_window();
                        }
                    }
                    break;
                }
                ntok_mismatch_streak_ = 0;
                if (in_discard_) {
                    ++discard_passes_;
                    discard_wall_us_ += dt_us;
                    if (discard_passes_ >= params_.discard_min_passes &&
                        discard_wall_us_ >= params_.discard_min_wall_us) {
                        in_discard_ = false;
                    }
                    break;
                }
                if (!reprobe_done_) {
                    ++reprobe_passes_;
                    reprobe_wall_us_ += dt_us;
                    if (reprobe_passes_ >= params_.reprobe_measure_passes &&
                        reprobe_wall_us_ >= params_.reprobe_measure_wall_us) {
                        reprobe_cpu_avg_us_ = reprobe_wall_us_ / (double) reprobe_passes_;
                        reprobe_done_       = true;
                    }
                }
                if (reprobe_done_) {
                    const double avg_gpu = baseline_avg_us_;
                    const double avg_cpu = reprobe_cpu_avg_us_;
                    const double ratio   = (avg_gpu > 0.0 && avg_cpu > 0.0) ? (avg_cpu / avg_gpu) : 999.0;

                    using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
                    typename coord_t::probe_verdict verdict = coord_t::VERDICT_DMA_ONLY;
                    const double reprobe_win_r = effective_reprobe_reactivate_ratio();
                    if (coord != nullptr && dev_id >= 0) {
                        verdict = coord->submit_probe_result(
                                dev_id, now_ns, ratio, reprobe_win_r,
                                /*can_backoff=*/false, 0.0, &out.cohort_verdict_mask,
                                avg_cpu, avg_gpu,
                                params_.confirm_weighted_worst_a2_cap);
                        if (verdict == coord_t::VERDICT_ABORT_MISMATCH) {
                            uint64_t abort_epoch    = 0u;
                            uint64_t abort_round    = 0u;
                            uint32_t abort_members  = 0u;
                            const bool had_pending = coord->peek_pending_abort(
                                    dev_id, nullptr, nullptr,
                                    &abort_epoch, &abort_round, &abort_members);
                            if (abort_epoch > 0u) { out.cohort_epoch = abort_epoch; }
                            if (abort_round > 0u) { out.cohort_round = abort_round; }
                            if (abort_members != 0u) { out.members_mask = abort_members; }
                            coord->finish_abort_round(dev_id);
                            state_              = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
                            live_pcie_q16_      = 65536u;
                            clear_active_threads(out);
                            reprobe_done_       = false;
                            reprobe_waiting_    = false;
                            out.is_reprobe      = true;
                            out.decision_reason = "reprobe_mismatch_abort";
                            out.abort_source    = had_pending ? "pending_abort" : "epoch_mismatch";
                            reset_steady_window();
                            break;
                        }
                        if (verdict == coord_t::VERDICT_WAIT) {
                            break;
                        }
                    } else {
                        verdict = (avg_gpu > 0.0 && avg_cpu > 0.0 &&
                                   avg_cpu <= avg_gpu * reprobe_win_r)
                            ? coord_t::VERDICT_CONFIRM
                            : coord_t::VERDICT_DMA_ONLY;
                    }

                    apply_reprobe_cpu_verdict(verdict, avg_gpu, avg_cpu, ratio, recent_hit_rate, dev_id, coord, out);
                }
                break;
            }
            case MOE_CPU_ORACLE_DISABLED:
            default:
                break;
        }

        out.changed        = (live_pcie_q16_ != prev_q16);
        out.live_pcie_q16  = live_pcie_q16_;
        out.cand_pcie_frac = out.decided ? measured_cand_frac : cand_pcie_frac_;
        out.state          = state_;
        return out;
    }

private:
    template <int kMaxDevs>
    void apply_probe_verdict(
            typename moe_cpu_pool_cohort_coordinator<kMaxDevs>::probe_verdict verdict,
            double                                                            avg_gpu,
            double                                                            avg_cpu,
            double                                                            ratio,
            double                                                            recent_hit_rate,
            int                                                               dev_id,
            moe_cpu_pool_cohort_coordinator<kMaxDevs> *                       coord,
            moe_cpu_pool_oracle_decision &                                    out) noexcept {
        using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
        if (verdict == coord_t::VERDICT_CONFIRM) {
            // CPU tentatively beat A1: return to clean DMA graph to measure symmetric A2
            // before deciding STEADY_ACTIVE vs STEADY_DMA_ONLY.
            out.decision_reason = "probe_win_confirm";
            start_confirm_dma();
            if (coord != nullptr && dev_id >= 0) {
                coord->finish_probe_round(dev_id, /*stay_probing_for_backoff=*/false,
                                          /*settled_dma=*/false, /*enter_confirm=*/true);
            }
            return;
        }

        last_avg_gpu_us_ = avg_gpu;
        last_avg_cpu_us_ = avg_cpu;
        ++decisions_;

        out.decided           = true;
        out.is_reprobe        = false;
        out.is_confirm        = false;
        out.avg_gpu_us        = avg_gpu;
        out.avg_cpu_us        = avg_cpu;
        out.gpu_passes        = clean_base_passes_;
        out.clean_base_passes = clean_base_passes_;
        out.cpu_passes        = probe_cpu_passes_;
        out.probe_cpu_wall_us = probe_cpu_wall_us_;

        if (verdict == coord_t::VERDICT_BACKOFF) {
            double cand2 = std::round(0.5 * (cand_pcie_frac_ + 1.0) * 20.0) / 20.0;
            if (cand2 < params_.backoff_floor_frac) {
                cand2 = params_.backoff_floor_frac;
            } else if (cand2 > params_.backoff_ceil_frac) {
                cand2 = params_.backoff_ceil_frac;
            }
            backoff_tried_      = true;
            cand_pcie_frac_     = cand2;
            cand_q16_           = moe_cpu_pool_pcie_frac_to_q16(cand_pcie_frac_);
            out.is_backoff      = true;
            out.decision_reason = "probe_backoff_retry";
            // Already on CPU-wired graph -> zero graph invalidation, short settle discard.
            start_probe_cpu(/*need_recapture_discard=*/false);
            if (coord != nullptr && dev_id >= 0) {
                coord->finish_probe_round(dev_id, /*stay_probing_for_backoff=*/true,
                                          /*settled_dma=*/false, /*enter_confirm=*/false);
            }
        } else {
            state_              = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
            live_pcie_q16_      = 65536u;
            clear_active_threads(out);
            if (pregate_tier_ != MOE_CPU_PREGATE_TIER_NONE && ratio > 0.0 && ratio < 1.0) {
                out.decision_reason             = "insufficient_gain_for_cpu_tax";
                out.insufficient_gain_standdown = true;
            } else {
                out.decision_reason = "probe_dma_win";
            }
            record_dma_loss(ratio, recent_hit_rate);
            reset_steady_window();
            if (coord != nullptr && dev_id >= 0) {
                coord->finish_probe_round(dev_id, /*stay_probing_for_backoff=*/false,
                                          /*settled_dma=*/true, /*enter_confirm=*/false);
            }
        }
    }

    template <int kMaxDevs>
    void apply_confirm_verdict(
            typename moe_cpu_pool_cohort_coordinator<kMaxDevs>::probe_verdict verdict,
            double                                                            recent_hit_rate,
            int                                                               dev_id,
            moe_cpu_pool_cohort_coordinator<kMaxDevs> *                       coord,
            moe_cpu_pool_oracle_decision &                                    out) noexcept {
        using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
        const double avg_a1  = clean_base_avg_us_;
        const double avg_a2  = confirm_avg_us_;
        const double avg_cpu = probe_cpu_avg_us_;
        const double ratio_a2 = (avg_a2 > 0.0 && avg_cpu > 0.0) ? (avg_cpu / avg_a2) : 999.0;

        last_avg_gpu_us_ = avg_a2;
        last_avg_cpu_us_ = avg_cpu;
        ++decisions_;

        out.decided           = true;
        out.is_reprobe        = false;
        out.is_confirm        = true;
        out.avg_gpu_us        = avg_a2;
        out.avg_cpu_us        = avg_cpu;
        out.avg_a1_us         = avg_a1;
        out.avg_a2_us         = avg_a2;
        out.gpu_passes        = confirm_passes_;
        out.clean_base_passes = clean_base_passes_;
        out.confirm_passes    = confirm_passes_;
        out.confirm_wall_us   = confirm_wall_us_;
        out.cpu_passes        = probe_cpu_passes_;
        out.probe_cpu_wall_us = probe_cpu_wall_us_;

        if (verdict == coord_t::VERDICT_ACTIVATE) {
            state_                       = MOE_CPU_ORACLE_STEADY_ACTIVE;
            live_pcie_q16_               = cand_q16_;
            restore_active_threads(out);
            active_win_pcie_frac_        = cand_pcie_frac_;
            last_steady_refine_ns_            = 0;
            reprobe_frac_recovery_tried_      = false;
            reprobe_dma_slow_streak_          = 0;
            saved_active_reprobe_cooldown_us_ = 0.0;
            confirm_gray_retry_used_          = false;
            consecutive_dma_wins_             = 0;
            consecutive_clear_losses_    = 0;
            dma_reprobe_cooldown_us_     = params_.reprobe_min_wall_us;
            out.decision_reason          = "confirm_activate";
            reset_steady_window();
            if (coord != nullptr && dev_id >= 0) {
                coord->finish_confirm_round(dev_id, /*settled_dma=*/false);
            }
        } else if (verdict == coord_t::VERDICT_BACKOFF) {
            // 17kperf v6: borderline gray-zone single re-measure on clean DMA graph (zero invalidation).
            confirm_gray_retry_used_ = true;
            confirm_passes_          = 0;
            confirm_wall_us_         = 0.0;
            confirm_done_            = false;
            confirm_avg_us_          = 0.0;
            in_discard_              = false;
            discard_passes_          = 0;
            discard_wall_us_         = 0.0;
            --decisions_;
            out.decided         = false;
            out.is_confirm      = false;
            out.decision_reason = "confirm_gray_retry";
            if (coord != nullptr && dev_id >= 0) {
                coord->finish_confirm_round(dev_id, /*settled_dma=*/false, /*stay_confirming_for_retry=*/true);
            }
        } else {
            if (coord != nullptr && dev_id >= 0) {
                const uint64_t src_r = coord->slot_confirm_source_round(dev_id);
                if (src_r > 0u) {
                    out.cohort_round = src_r;
                }
            }
            state_                   = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
            live_pcie_q16_           = 65536u;
            clear_active_threads(out);
            confirm_gray_retry_used_ = false;
            if (pregate_tier_ != MOE_CPU_PREGATE_TIER_NONE && ratio_a2 > 0.0 && ratio_a2 < 1.0) {
                out.decision_reason             = "insufficient_gain_for_cpu_tax";
                out.insufficient_gain_standdown = true;
            } else {
                out.decision_reason = "confirm_dma_win";
            }
            record_dma_loss(ratio_a2, recent_hit_rate);
            reset_steady_window();
            if (coord != nullptr && dev_id >= 0) {
                coord->finish_confirm_round(dev_id, /*settled_dma=*/true);
            }
        }
    }

    template <int kMaxDevs>
    void apply_reprobe_cpu_verdict(
            typename moe_cpu_pool_cohort_coordinator<kMaxDevs>::probe_verdict verdict,
            double                                                            avg_gpu,
            double                                                            avg_cpu,
            double                                                            ratio,
            double                                                            recent_hit_rate,
            int                                                               dev_id,
            moe_cpu_pool_cohort_coordinator<kMaxDevs> *                       coord,
            moe_cpu_pool_oracle_decision &                                    out) noexcept {
        using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
        last_avg_gpu_us_ = avg_gpu;
        last_avg_cpu_us_ = avg_cpu;
        ++decisions_;
        reprobe_waiting_ = false;
        reprobe_done_    = false;

        if (verdict == coord_t::VERDICT_CONFIRM || verdict == coord_t::VERDICT_ACTIVATE) {
            state_                       = MOE_CPU_ORACLE_STEADY_ACTIVE;
            live_pcie_q16_               = cand_q16_;
            restore_active_threads(out);
            active_win_pcie_frac_             = cand_pcie_frac_;
            reprobe_frac_recovery_tried_      = false;
            reprobe_dma_slow_streak_          = 0;
            saved_active_reprobe_cooldown_us_ = 0.0;
            consecutive_dma_wins_             = 0;
            consecutive_clear_losses_         = 0;
            dma_reprobe_cooldown_us_          = params_.reprobe_min_wall_us;
            active_reprobe_cooldown_us_       = params_.reprobe_min_wall_us;
            out.decision_reason          = "reprobe_cpu_reactivate";
            if (coord != nullptr && dev_id >= 0) {
                coord->finish_probe_round(dev_id, /*stay_probing_for_backoff=*/false,
                                          /*settled_dma=*/false, /*enter_confirm=*/false);
            }
        } else {
            state_              = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
            live_pcie_q16_      = 65536u;
            clear_active_threads(out);
            if (pregate_tier_ != MOE_CPU_PREGATE_TIER_NONE && ratio > 0.0 && ratio < 1.0) {
                out.decision_reason             = "insufficient_gain_for_cpu_tax";
                out.insufficient_gain_standdown = true;
            } else {
                out.decision_reason = "reprobe_cpu_dma_win";
            }
            record_dma_loss(ratio, recent_hit_rate);
            if (coord != nullptr && dev_id >= 0) {
                coord->finish_probe_round(dev_id, /*stay_probing_for_backoff=*/false,
                                          /*settled_dma=*/true, /*enter_confirm=*/false);
            }
        }
        reset_steady_window();

        out.decided    = true;
        out.is_reprobe = true;
        out.avg_gpu_us = avg_gpu;
        out.avg_cpu_us = avg_cpu;
        out.gpu_passes = baseline_passes_;
        out.cpu_passes = reprobe_passes_;
    }

    template <int kMaxDevs>
    void enter_reprobe_dma_return(
            int                                         dev_id,
            moe_cpu_pool_cohort_coordinator<kMaxDevs> * coord,
            moe_cpu_pool_oracle_decision &              out) noexcept {
        state_                          = MOE_CPU_ORACLE_REPROBE_DMA_RETURN;
        live_pcie_q16_                  = cand_q16_;
        in_discard_                     = true;
        discard_passes_                 = 0;
        discard_wall_us_                = 0.0;
        reprobe_return_passes_          = 0;
        reprobe_return_wall_us_         = 0.0;
        reprobe_return_done_             = false;
        reprobe_return_avg_us_           = 0.0;
        reprobe_last_drift_inconclusive_ = false;
        reprobe_last_slow_sym_           = false;
        reprobe_last_want_restore_       = false;
        out.is_reprobe                  = true;
        out.decision_reason             = "reprobe_dma_return";
        if (coord != nullptr && dev_id >= 0) {
            coord->finish_reprobe_dma_return_transition(dev_id);
        }
    }

    template <int kMaxDevs>
    void apply_reprobe_dma_verdict(
            typename moe_cpu_pool_cohort_coordinator<kMaxDevs>::probe_verdict verdict,
            double                                                            recent_hit_rate,
            int                                                               dev_id,
            moe_cpu_pool_cohort_coordinator<kMaxDevs> *                       coord,
            moe_cpu_pool_oracle_decision &                                    out) noexcept {
        using coord_t = moe_cpu_pool_cohort_coordinator<kMaxDevs>;
        const double avg_gpu = reprobe_cpu_avg_us_;
        const bool   has_a2  = reprobe_return_done_ && reprobe_return_avg_us_ > 0.0;
        const double avg_cpu = has_a2
            ? 0.5 * (baseline_avg_us_ + reprobe_return_avg_us_)
            : baseline_avg_us_;
        const int64_t cpu_passes = has_a2
            ? (baseline_passes_ + reprobe_return_passes_)
            : baseline_passes_;
        const bool    drift_inconclusive = reprobe_last_drift_inconclusive_;
        const bool    local_slow_sym     = reprobe_last_slow_sym_;
        const bool    local_want_restore = reprobe_last_want_restore_;
        const uint8_t cohort_backoff_flags = (coord != nullptr && dev_id >= 0)
            ? coord->peek_pending_reprobe_backoff_flags(dev_id)
            : (uint8_t) ((drift_inconclusive ? (uint8_t) coord_t::REPROBE_BACKOFF_DRIFT        : (uint8_t) 0u) |
                         (local_want_restore ? (uint8_t) coord_t::REPROBE_BACKOFF_RESTORE_FRAC : (uint8_t) 0u) |
                         ((local_slow_sym && !local_want_restore) ? (uint8_t) coord_t::REPROBE_BACKOFF_CONFIRM : (uint8_t) 0u));
        last_avg_gpu_us_     = avg_gpu;
        last_avg_cpu_us_     = avg_cpu;
        ++decisions_;
        reprobe_done_                    = false;
        reprobe_return_done_             = false;
        reprobe_last_drift_inconclusive_ = false;
        reprobe_last_slow_sym_           = false;
        reprobe_last_want_restore_       = false;

        bool settled_dma = false;
        if (verdict == coord_t::VERDICT_DMA_ONLY) {
            state_                            = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
            live_pcie_q16_                    = 65536u;
            clear_active_threads(out);
            settled_dma                       = true;
            reprobe_dma_slow_streak_          = 0;
            saved_active_reprobe_cooldown_us_ = 0.0;
            record_dma_loss((avg_gpu > 0.0 && avg_cpu > 0.0) ? (avg_cpu / avg_gpu) : 999.0,
                            recent_hit_rate, /*from_reprobe_dma=*/true);
            out.decision_reason               = "reprobe_dma_standdown";
        } else if (verdict == coord_t::VERDICT_BACKOFF) {
            const bool cohort_short_recheck =
                ((cohort_backoff_flags & (coord_t::REPROBE_BACKOFF_DRIFT | coord_t::REPROBE_BACKOFF_CONFIRM)) != 0u);
            const double short_cd = std::min(params_.reprobe_min_wall_us,
                                             params_.reprobe_confirm_delay_us);
            if (drift_inconclusive) {
                // Phase drift across A1 vs A2 (>12%): stay STEADY_ACTIVE without incrementing
                // slow strike or polluting saved_active_reprobe_cooldown_us_, and recheck after a short delay.
                state_                      = MOE_CPU_ORACLE_STEADY_ACTIVE;
                live_pcie_q16_              = cand_q16_;
                active_reprobe_cooldown_us_ = short_cd;
                out.decision_reason         = "reprobe_dma_drift_inconclusive";
            } else if (local_want_restore &&
                       !reprobe_frac_recovery_tried_ &&
                       cand_pcie_frac_ > active_win_pcie_frac_ + 0.10) {
                reprobe_frac_recovery_tried_      = true;
                reprobe_dma_slow_streak_          = 0;
                saved_active_reprobe_cooldown_us_ = 0.0;
                cand_pcie_frac_                   = cpu_oracle_clamp_cand_frac(active_win_pcie_frac_);
                cand_q16_                         = moe_cpu_pool_pcie_frac_to_q16(cand_pcie_frac_);
                state_                            = MOE_CPU_ORACLE_STEADY_ACTIVE;
                live_pcie_q16_                    = cand_q16_;
                active_reprobe_cooldown_us_       = cohort_short_recheck ? short_cd : params_.reprobe_min_wall_us;
                out.decision_reason               = "reprobe_dma_restore_win_frac";
            } else if (local_slow_sym) {
                // Confirmed local symmetric slowdown (neither drift_inconclusive nor want_restore):
                // increment only this device's slow strike and schedule short confirm retry.
                if (reprobe_dma_slow_streak_ == 0) {
                    saved_active_reprobe_cooldown_us_ = active_reprobe_cooldown_us_;
                }
                ++reprobe_dma_slow_streak_;
                state_                      = MOE_CPU_ORACLE_STEADY_ACTIVE;
                live_pcie_q16_              = cand_q16_;
                active_reprobe_cooldown_us_ = short_cd;
                out.decision_reason         = "reprobe_dma_confirm_retry";
            } else {
                // Peer-triggered VERDICT_BACKOFF while this device had neither drift nor slow_sym:
                // stay STEADY_ACTIVE in lockstep without incrementing reprobe_dma_slow_streak_ or
                // polluting saved_active_reprobe_cooldown_us_.
                state_                      = MOE_CPU_ORACLE_STEADY_ACTIVE;
                live_pcie_q16_              = cand_q16_;
                active_reprobe_cooldown_us_ = cohort_short_recheck ? short_cd : params_.reprobe_min_wall_us;
                if ((cohort_backoff_flags & coord_t::REPROBE_BACKOFF_CONFIRM) != 0u) {
                    out.decision_reason = "reprobe_dma_peer_confirm_retry";
                } else if ((cohort_backoff_flags & coord_t::REPROBE_BACKOFF_DRIFT) != 0u) {
                    out.decision_reason = "reprobe_dma_peer_drift_inconclusive";
                } else {
                    out.decision_reason = "reprobe_dma_peer_restore_win_frac";
                }
            }
        } else {
            const double base_cd = (reprobe_dma_slow_streak_ > 0 && saved_active_reprobe_cooldown_us_ > 0.0)
                ? saved_active_reprobe_cooldown_us_
                : active_reprobe_cooldown_us_;
            state_                            = MOE_CPU_ORACLE_STEADY_ACTIVE;
            live_pcie_q16_                    = cand_q16_;
            restore_active_threads(out);
            reprobe_frac_recovery_tried_      = false;
            reprobe_dma_slow_streak_          = 0;
            saved_active_reprobe_cooldown_us_ = 0.0;
            active_reprobe_cooldown_us_       = std::min(
                    params_.active_reprobe_max_wall_us,
                    std::max(params_.reprobe_min_wall_us, base_cd * 2.0));
            out.decision_reason               = "reprobe_dma_keep_active";
        }
        reset_steady_window();
        if (coord != nullptr && dev_id >= 0) {
            coord->finish_reprobe_dma_round(dev_id, settled_dma);
        }

        out.decided    = true;
        out.is_reprobe = true;
        out.avg_gpu_us = avg_gpu;
        out.avg_cpu_us = avg_cpu;
        out.avg_a1_us  = baseline_avg_us_;
        out.avg_a2_us  = has_a2 ? reprobe_return_avg_us_ : 0.0;
        out.gpu_passes = reprobe_passes_;
        out.cpu_passes = cpu_passes;
    }

    void record_dma_loss(double cpu_over_gpu_ratio, double recent_hit_rate, bool from_reprobe_dma = false) noexcept {
        ++consecutive_dma_wins_;
        if (recent_hit_rate >= 0.0) {
            // Always record hit rate on standdown/loss (including mild losses) so regime-shift
            // wakeup works uniformly and never traps a mild standdown for 60 s.
            last_loss_hit_rate_ = recent_hit_rate;
        }
        if (from_reprobe_dma) {
            const bool clear_sd = (cpu_over_gpu_ratio >= params_.reprobe_clear_loss_ratio);
            const double cap_cd = std::min(params_.reprobe_max_wall_us, 4.0 * params_.reprobe_min_wall_us);
            if (clear_sd) {
                ++consecutive_clear_losses_;
                const double next_cd = (consecutive_dma_wins_ <= 1)
                    ? params_.reprobe_min_wall_us
                    : std::max(params_.reprobe_min_wall_us, dma_reprobe_cooldown_us_ * 2.0);
                dma_reprobe_cooldown_us_ = std::min(cap_cd, next_cd);
            } else {
                const double mild_base = std::min(params_.reprobe_mild_cooldown_us,
                                                  0.5 * params_.reprobe_min_wall_us);
                const double next_cd = (consecutive_dma_wins_ <= 1)
                    ? mild_base
                    : std::max(mild_base, dma_reprobe_cooldown_us_ * 2.0);
                dma_reprobe_cooldown_us_ = std::min(cap_cd, next_cd);
            }
            return;
        }
        if (pregate_tier_ != MOE_CPU_PREGATE_TIER_NONE &&
            cpu_over_gpu_ratio > 0.0 && cpu_over_gpu_ratio < 1.0) {
            // Positive gain that fell short of pregate hurdle (not a regression):
            // 1st miss -> short 10 s recheck; 2nd -> 30 s; 3rd+ -> 2x backoff up to max.
            if (consecutive_dma_wins_ <= 1) {
                dma_reprobe_cooldown_us_ = std::min(params_.reprobe_mild_cooldown_us, 10.0e6);
            } else if (consecutive_dma_wins_ == 2) {
                dma_reprobe_cooldown_us_ = params_.reprobe_min_wall_us;
            } else {
                const double next_cd = std::max(params_.reprobe_min_wall_us, dma_reprobe_cooldown_us_) * 2.0;
                dma_reprobe_cooldown_us_ = std::min(params_.reprobe_max_wall_us, next_cd);
            }
            return;
        }
        const bool clear_loss = (cpu_over_gpu_ratio >= params_.clear_loss_ratio);
        if (clear_loss) {
            ++consecutive_clear_losses_;
        }
        const double mult = clear_loss ? 4.0 : 2.0;
        const double next_cd = std::max(params_.reprobe_min_wall_us, dma_reprobe_cooldown_us_) * mult;
        dma_reprobe_cooldown_us_ = std::min(params_.reprobe_max_wall_us, next_cd);
    }

    bool apply_pregate_ext_cpu_sample(const moe_cpu_pool_pregate_telemetry * pregate,
                                      int & eff_cfg_threads,
                                      int & eff_total_cores) noexcept {
        if (pregate == nullptr) {
            return false;
        }
        if (pregate->configured_pool_threads > 0) {
            eff_cfg_threads             = pregate->configured_pool_threads;
            pregate_configured_threads_ = eff_cfg_threads;
        }
        if (pregate->total_cores > 0) {
            eff_total_cores      = pregate->total_cores;
            pregate_total_cores_ = eff_total_cores;
        }
        const uint64_t seq = pregate->ext_cpu_sample_seq;
        bool ext_sampled   = pregate->ext_cpu_sampled;
        // Defense-in-depth: reject stale or duplicate sample sequences even if caller passed sampled=true.
        if (seq != 0u && seq <= last_ext_cpu_sample_seq_) {
            ext_sampled = false;
        }
        if (ext_sampled) {
            const double ext_cpu_cur = moe_cpu_pool_clamp01(pregate->ext_cpu_busy);
            last_ext_cpu_busy_       = ext_cpu_cur;
            avail_idle_cores_        = moe_cpu_pool_compute_avail_idle_cores(
                    eff_total_cores, ext_cpu_cur, params_.pregate.reserve_cores, eff_cfg_threads);
            pregate_has_idle_sample_ = true;
            if (seq != 0u) {
                last_ext_cpu_sample_seq_ = seq;
            }
        }
        return ext_sampled;
    }

    void enforce_active_threads_invariant(moe_cpu_pool_oracle_decision & out,
                                          int                            entry_active_threads) noexcept {
        if (state_ == MOE_CPU_ORACLE_PREGATE_DORMANT ||
            state_ == MOE_CPU_ORACLE_STEADY_DMA_ONLY ||
            state_ == MOE_CPU_ORACLE_DISABLED) {
            active_threads_    = 0;
            out.active_threads = 0;
            if (entry_active_threads != 0) {
                out.active_threads_changed = true;
            }
        } else {
            out.active_threads = active_threads_;
            if (active_threads_ != entry_active_threads) {
                out.active_threads_changed = true;
            }
        }
    }

    struct ActiveThreadsExitGuard {
        moe_cpu_pool_wallstep_oracle * self;
        moe_cpu_pool_oracle_decision * out;
        int                            entry_active_threads;
        ~ActiveThreadsExitGuard() noexcept {
            self->enforce_active_threads_invariant(*out, entry_active_threads);
        }
    };

    void clear_active_threads(moe_cpu_pool_oracle_decision & out) noexcept {
        const int prev_t = active_threads_;
        active_threads_            = 0;
        out.active_threads         = 0;
        out.active_threads_changed = (prev_t != 0);
    }

    void restore_active_threads(moe_cpu_pool_oracle_decision & out) noexcept {
        if (!params_.pregate.enabled) {
            return;
        }
        const int eff_cfg_threads = pregate_configured_threads_ > 0 ? pregate_configured_threads_ : 12;
        const int prev_t = active_threads_;
        const int next_t = (pregate_has_idle_sample_ && avail_idle_cores_ >= params_.pregate.min_idle_cores)
            ? std::min(eff_cfg_threads, avail_idle_cores_)
            : (pregate_has_idle_sample_ ? 0 : eff_cfg_threads);
        active_threads_            = next_t;
        out.active_threads         = active_threads_;
        out.active_threads_changed = (active_threads_ != prev_t);
    }

    void stand_down_high_hit(uint32_t prev_q16, double recent_hit_rate, moe_cpu_pool_oracle_decision & out) noexcept {
        if (!(last_avg_gpu_us_ > 0.0)) {
            if (clean_base_avg_us_ > 0.0) {
                last_avg_gpu_us_ = clean_base_avg_us_;
            } else if (clean_c2_passes_ > 0 && clean_c2_wall_us_ > 0.0) {
                last_avg_gpu_us_ = clean_c2_wall_us_ / (double) clean_c2_passes_;
            } else if (clean_c1_passes_ > 0 && clean_c1_wall_us_ > 0.0) {
                last_avg_gpu_us_ = clean_c1_wall_us_ / (double) clean_c1_passes_;
            } else if (warmup_passes_ > 0 && warmup_wall_us_ > 0.0) {
                last_avg_gpu_us_ = warmup_wall_us_ / (double) warmup_passes_;
            }
        }
        state_                          = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
        live_pcie_q16_                  = 65536u;
        clear_active_threads(out);
        warmup_passes_                  = 0;
        warmup_wall_us_                 = 0.0;
        clean_block_idx_                = 0;
        clean_c1_passes_                = 0;
        clean_c1_wall_us_               = 0.0;
        clean_c2_passes_                = 0;
        clean_c2_wall_us_               = 0.0;
        clean_roll_passes_              = 0;
        clean_roll_wall_us_             = 0.0;
        clean_base_ready_               = false;
        in_discard_                     = false;
        discard_passes_                 = 0;
        discard_wall_us_                = 0.0;
        probe_cpu_passes_               = 0;
        probe_cpu_wall_us_              = 0.0;
        probe_cpu_done_                 = false;
        confirm_passes_                 = 0;
        confirm_wall_us_                = 0.0;
        confirm_done_                   = false;
        confirm_gray_retry_used_        = false;
        reprobe_passes_                 = 0;
        reprobe_wall_us_                = 0.0;
        reprobe_waiting_                = false;
        reprobe_done_                   = false;
        reprobe_cpu_avg_us_             = 0.0;
        reprobe_return_passes_          = 0;
        reprobe_return_wall_us_         = 0.0;
        reprobe_return_done_             = false;
        reprobe_return_avg_us_           = 0.0;
        reprobe_last_drift_inconclusive_ = false;
        reprobe_last_slow_sym_           = false;
        reprobe_last_want_restore_       = false;
        reset_steady_window();

        out.changed            = (live_pcie_q16_ != prev_q16);
        out.high_hit_standdown = true;
        out.recent_hit_rate    = recent_hit_rate;
        out.hit_gate_rate      = params_.high_hit_standdown_rate;
        out.live_pcie_q16      = live_pcie_q16_;
        out.cand_pcie_frac     = cand_pcie_frac_;
        out.state              = state_;
    }

    void start_clean_dma_base() noexcept {
        state_                   = MOE_CPU_ORACLE_CLEAN_DMA_BASE;
        live_pcie_q16_           = 65536u;
        probe_ntok_              = 0;
        ntok_mismatch_streak_    = 0;
        confirm_gray_retry_used_ = false;
        clean_block_idx_         = 0;
        clean_c1_passes_         = 0;
        clean_c1_wall_us_        = 0.0;
        clean_c2_passes_         = 0;
        clean_c2_wall_us_        = 0.0;
        clean_roll_passes_       = 0;
        clean_roll_wall_us_      = 0.0;
        clean_base_passes_       = 0;
        clean_base_avg_us_       = 0.0;
        clean_base_ready_        = false;
    }

    void abort_to_clean_dma_base(int new_ntok) noexcept {
        start_clean_dma_base();
        prev_drift_a2_us_   = 0.0;
        probe_ntok_         = (new_ntok > 0) ? new_ntok : 0;
        has_last_decode_ts_ = false;
        in_discard_         = false;
        discard_passes_     = 0;
        discard_wall_us_    = 0.0;
        probe_cpu_passes_   = 0;
        probe_cpu_wall_us_  = 0.0;
        probe_cpu_done_     = false;
        probe_cpu_avg_us_   = 0.0;
        confirm_passes_     = 0;
        confirm_wall_us_    = 0.0;
        confirm_done_       = false;
        confirm_avg_us_     = 0.0;
    }

    void start_probe_cpu(bool need_recapture_discard) noexcept {
        state_                = MOE_CPU_ORACLE_PROBE_CPU;
        ntok_mismatch_streak_ = 0;
        live_pcie_q16_     = cand_q16_;
        in_discard_        = need_recapture_discard;
        discard_passes_    = 0;
        discard_wall_us_   = 0.0;
        probe_cpu_passes_  = 0;
        probe_cpu_wall_us_ = 0.0;
        probe_cpu_done_    = false;
        probe_cpu_avg_us_  = 0.0;
    }

    void start_confirm_dma() noexcept {
        state_                = MOE_CPU_ORACLE_CONFIRM_DMA;
        ntok_mismatch_streak_ = 0;
        live_pcie_q16_   = 65536u;
        in_discard_      = true;
        discard_passes_  = 0;
        discard_wall_us_ = 0.0;
        confirm_passes_  = 0;
        confirm_wall_us_ = 0.0;
        confirm_done_    = false;
        confirm_avg_us_  = 0.0;
    }

    void reset_steady_window() noexcept {
        steady_passes_          = 0;
        steady_wall_us_         = 0.0;
        pending_skipped_passes_ = 0;
        cur_win_passes_         = 0;
        cur_win_wall_us_        = 0.0;
        prev_win_passes_        = 0;
        prev_win_wall_us_       = 0.0;
    }

    void push_steady_sample(double dt_us) noexcept {
        ++steady_passes_;
        steady_wall_us_ += dt_us;
        if (state_ == MOE_CPU_ORACLE_STEADY_DMA_ONLY && pending_skipped_passes_ > 0) {
            // dt_us spans (1 + pending_skipped_passes_) splits under fast_skip; do NOT pollute
            // cur_win per-pass baseline timing. The final 2.0 s before cooldown runs unskipped
            // and populates clean single-pass samples for capture_steady_baseline().
            pending_skipped_passes_ = 0;
            return;
        }
        ++cur_win_passes_;
        cur_win_wall_us_ += dt_us;
        if (cur_win_wall_us_ >= params_.baseline_min_wall_us &&
            cur_win_passes_ >= params_.block_min_passes) {
            prev_win_passes_  = cur_win_passes_;
            prev_win_wall_us_ = cur_win_wall_us_;
            cur_win_passes_   = 0;
            cur_win_wall_us_  = 0.0;
        }
    }

    bool capture_steady_baseline() noexcept {
        // 17kperf v6: capture a single equal-length ~baseline_min_wall_us (~500 ms) bucket
        // instead of summing prev_win + cur_win (which fluctuated between 500 ms and 1000 ms).
        int64_t bp = 0;
        double  bw = 0.0;
        if (cur_win_wall_us_ >= params_.baseline_min_wall_us &&
            cur_win_passes_ >= params_.block_min_passes) {
            bp = cur_win_passes_;
            bw = cur_win_wall_us_;
        } else if (prev_win_wall_us_ >= params_.baseline_min_wall_us &&
                   prev_win_passes_ >= params_.block_min_passes) {
            bp = prev_win_passes_;
            bw = prev_win_wall_us_;
        } else {
            bp = cur_win_passes_ + prev_win_passes_;
            bw = cur_win_wall_us_ + prev_win_wall_us_;
        }
        if (bp <= 0 || bw < params_.baseline_min_wall_us) {
            return false;
        }
        baseline_passes_  = bp;
        baseline_wall_us_ = bw;
        baseline_avg_us_  = bw / (double) bp;
        return true;
    }

    bool                       enabled_                    = false;
    moe_cpu_pool_oracle_state  state_                      = MOE_CPU_ORACLE_DISABLED;
    moe_cpu_pool_oracle_params params_{};
    int                        max_decode_rows_            = 4;
    int                        active_devices_             = 1;
    double                     cpu_bench_gbs_              = 0.0;
    double                     observed_cpu_gbs_           = 0.0;
    double                     link_gbs_                   = 0.0;
    double                     cand_pcie_frac_             = 0.25;
    double                     active_win_pcie_frac_       = 0.25;
    uint32_t                   cand_q16_                   = 16384u;
    uint32_t                   live_pcie_q16_              = 65536u;
    bool                       backoff_tried_              = false;
    bool                       reprobe_frac_recovery_tried_ = false;
    bool                       drift_retry_used_           = false;
    int                        drift_retries_              = 0;
    int                        confirm_drift_retries_      = 0;
    bool                       confirm_gray_retry_used_    = false;
    int                        probe_ntok_                 = 0;
    int                        ntok_mismatch_streak_       = 0;

    bool                       has_last_decode_ts_         = false;
    int64_t                    last_decode_ns_             = 0;

    int64_t                    warmup_passes_              = 0;
    double                     warmup_wall_us_             = 0.0;
    int                        clean_block_idx_            = 0;
    int64_t                    clean_c1_passes_            = 0;
    double                     clean_c1_wall_us_           = 0.0;
    int64_t                    clean_c2_passes_            = 0;
    double                     clean_c2_wall_us_           = 0.0;
    int64_t                    clean_roll_passes_          = 0;
    double                     clean_roll_wall_us_         = 0.0;
    int64_t                    clean_base_passes_          = 0;
    double                     clean_base_avg_us_          = 0.0;
    bool                       clean_base_ready_           = false;
    double                     prev_drift_a2_us_           = 0.0;

    bool                       in_discard_                 = false;
    int64_t                    discard_passes_             = 0;
    double                     discard_wall_us_            = 0.0;
    int64_t                    probe_cpu_passes_           = 0;
    double                     probe_cpu_wall_us_          = 0.0;
    bool                       probe_cpu_done_             = false;
    double                     probe_cpu_avg_us_           = 0.0;

    int64_t                    confirm_passes_             = 0;
    double                     confirm_wall_us_            = 0.0;
    bool                       confirm_done_               = false;
    double                     confirm_avg_us_             = 0.0;

    int64_t                    steady_passes_              = 0;
    double                     steady_wall_us_             = 0.0;
    int64_t                    pending_skipped_passes_     = 0;
    int64_t                    last_steady_refine_ns_      = 0;
    int64_t                    cur_win_passes_             = 0;
    double                     cur_win_wall_us_            = 0.0;
    int64_t                    prev_win_passes_            = 0;
    double                     prev_win_wall_us_           = 0.0;
    int64_t                    baseline_passes_            = 0;
    double                     baseline_wall_us_           = 0.0;
    double                     baseline_avg_us_            = 0.0;
    int64_t                    reprobe_passes_             = 0;
    double                     reprobe_wall_us_            = 0.0;
    bool                       reprobe_waiting_            = false;
    bool                       reprobe_done_               = false;
    double                     reprobe_cpu_avg_us_         = 0.0;
    int64_t                    reprobe_return_passes_      = 0;
    double                     reprobe_return_wall_us_     = 0.0;
    bool                       reprobe_return_done_        = false;
    double                     reprobe_return_avg_us_      = 0.0;
    bool                       reprobe_last_drift_inconclusive_ = false;
    bool                       reprobe_last_slow_sym_      = false;
    bool                       reprobe_last_want_restore_  = false;

    double                     last_avg_gpu_us_            = 0.0;
    double                     last_avg_cpu_us_            = 0.0;
    int                        decisions_                  = 0;
    int                        reprobes_                   = 0;
    int                        consecutive_dma_wins_       = 0;
    int                        consecutive_clear_losses_   = 0;
    double                     last_loss_hit_rate_         = -1.0;
    double                     dma_reprobe_cooldown_us_    = 30000000.0;
    double                     active_reprobe_cooldown_us_ = 30000000.0;
    int                        reprobe_dma_slow_streak_    = 0;
    double                     saved_active_reprobe_cooldown_us_ = 0.0;

    // v7-pregate state (default disabled unless params_.pregate.enabled == true).
    moe_cpu_pool_pregate_tier  pregate_tier_               = MOE_CPU_PREGATE_TIER_NONE;
    double                     pregate_active_min_gain_    = 0.0;
    bool                       pregate_admitted_           = false;
    int                        pregate_admits_             = 0;
    int                        pregate_cpu_bench_calls_    = 0;
    int                        no_idle_cores_yields_       = 0;
    int                        no_idle_streak_             = 0;
    bool                       no_idle_yield_blocked_      = false;
    bool                       pregate_has_idle_sample_    = false;
    double                     last_ext_cpu_busy_          = 0.0;
    uint64_t                   last_ext_cpu_sample_seq_    = 0u;
    int                        avail_idle_cores_           = 0;
    int                        active_threads_             = 0;
    int                        pregate_total_cores_        = 0;
    int                        pregate_configured_threads_ = 0;
    int64_t                    pregate_l1_slots_           = 0;
    int64_t                    pregate_l2_cap_             = 0;
    int64_t                    pregate_total_experts_      = 0;
    int                        pregate_n_ovf_tables_       = 0;
    int64_t                    prev_pregate_est_tokens_    = 0;
    double                     prev_pregate_cum_l2_mib_    = 0.0;
    double                     prev_pregate_cum_l3_mib_    = 0.0;
    double                     pregate_l2_excess_mib_      = 0.0;
    double                     pregate_l3_excess_mib_      = 0.0;
    moe_cpu_ext_cpu_sampler_fn ext_cpu_sampler_            = nullptr;
    void *                     ext_cpu_sampler_ud_         = nullptr;
};

// ============================================================================
// v8 Pure-C++17 L3 In-Place & Compute-Overlap Async Promotion Policy Helpers
// ============================================================================

struct moe_cpu_v8_l3_elig_in {
    bool          v8_l3_enabled      = false;
    bool          v8_fault_latched   = false;
    bool          is_dio             = false;
    bool          is_graph_capturing = false;
    bool          layout_ok          = false;
    bool          has_host_ptr       = false;
    size_t        host_bytes         = 0;
    int           n_experts          = 0;
    int           pool_slots         = 0;
    int           n_slices           = 1;
    moe_cpu_qtype qtype              = MOE_CPU_QTYPE_UNSUPPORTED;
};

static inline bool moe_cpu_v8_table_l3_eligible(const moe_cpu_v8_l3_elig_in & in) noexcept {
    if (!in.v8_l3_enabled || in.v8_fault_latched) {
        return false;
    }
    if (in.is_dio || in.is_graph_capturing) {
        return false;
    }
    if (in.n_slices != 1) {
        return false;
    }
    if (!in.layout_ok || !in.has_host_ptr || in.host_bytes == 0) {
        return false;
    }
    if (in.n_experts <= 0 || (in.n_experts - 1) > MOE_CPU_ID_RAW_MASK) {
        return false;
    }
    if (!moe_cpu_id_pool_slots_l3_safe(in.pool_slots)) {
        return false;
    }
    if (!moe_cpu_pool_qtype_supported(in.qtype)) {
        return false;
    }
    return true;
}

// Zero-OOB Guard for L3 in-place host mmap reads (strictly prevents any out-of-bounds read).
static inline bool moe_cpu_v8_validate_l3_expert_addr(
        const void * host_base,
        size_t       host_bytes,
        size_t       expert_stride,
        int          n_experts,
        int32_t      raw_e,
        size_t       need_bytes,
        uint32_t *   out_err_code) noexcept {
    if (host_base == nullptr) {
        if (out_err_code != nullptr) {
            *out_err_code = MOE_CPU_ERR_NULL_HOST;
        }
        return false;
    }
    if (n_experts <= 0 || raw_e < 0 || raw_e >= n_experts ||
        expert_stride == 0 || need_bytes == 0 || need_bytes > expert_stride ||
        host_bytes == 0) {
        if (out_err_code != nullptr) {
            *out_err_code = MOE_CPU_ERR_OOB_GUARD;
        }
        return false;
    }
    const uint64_t idx = (uint64_t) raw_e;
    const uint64_t stride = (uint64_t) expert_stride;
    if (idx > (UINT64_MAX - (uint64_t) need_bytes) / stride) {
        if (out_err_code != nullptr) {
            *out_err_code = MOE_CPU_ERR_OOB_GUARD;
        }
        return false;
    }
    const uint64_t end_off = idx * stride + (uint64_t) need_bytes;
    if (end_off > (uint64_t) host_bytes) {
        if (out_err_code != nullptr) {
            *out_err_code = MOE_CPU_ERR_OOB_GUARD;
        }
        return false;
    }
    if (out_err_code != nullptr) {
        *out_err_code = MOE_CPU_ERR_OK;
    }
    return true;
}

// Pure-C++17 / device-shared 2-stage Watchdog (First-Heartbeat Soft + Post-Progress Stall +
// Page-Fault Lease + 150ms Hard Cap), invoked by both GPU wait_acc_kernel and offline tests.
enum moe_cpu_v8_wd_verdict : uint32_t {
    MOE_V8_WD_CONTINUE      = 0u,
    MOE_V8_WD_TIMEOUT_SOFT  = 1u,
    MOE_V8_WD_TIMEOUT_STALL = 2u,
    MOE_V8_WD_TIMEOUT_HARD  = 3u,
    MOE_V8_WD_CPU_ERR       = 4u,
};

// Calibrated spin-count fallback when monotonic wall-clock rate is unavailable (ticks_per_ms == 0):
// ~0.4 us/spin -> 2500 spins/ms (4 ms = 10,000, 8 ms = 20,000, 150 ms = 375,000; capped by max_spins).
static constexpr uint64_t MOE_V8_WD_FALLBACK_SPINS_PER_MS = 2500ull;

struct moe_cpu_v8_watchdog_budgets {
    uint64_t soft_units     = 0ull;
    uint64_t stall_units    = 0ull;
    uint64_t hard_units     = 0ull;
    bool     use_wall_clock = false;
};

MOE_CPU_POOL_HD static inline moe_cpu_v8_watchdog_budgets moe_cpu_v8_watchdog_make_budgets(
        uint64_t ticks_per_ms,
        bool     inject_timeout,
        uint32_t max_spins) noexcept {
    moe_cpu_v8_watchdog_budgets b{};
    const uint32_t soft_ms  = inject_timeout ? 1u : MOE_V8_WD_SOFT_MS;
    const uint32_t stall_ms = inject_timeout ? 2u : MOE_V8_WD_STALL_MS;
    const uint32_t hard_ms  = inject_timeout ? 4u : MOE_V8_WD_HARD_MS;
    if (ticks_per_ms > 0ull) {
        b.use_wall_clock = true;
        b.soft_units     = (uint64_t) soft_ms  * ticks_per_ms;
        b.stall_units    = (uint64_t) stall_ms * ticks_per_ms;
        b.hard_units     = (uint64_t) hard_ms  * ticks_per_ms;
    } else {
        b.use_wall_clock = false;
        const uint64_t cap = (max_spins > 0u) ? (uint64_t) max_spins : 1ull;
        if (inject_timeout) {
            b.hard_units  = cap;
            b.stall_units = (cap >= 2ull) ? (cap / 2ull) : 1ull;
            b.soft_units  = (cap >= 4ull) ? (cap / 4ull) : 1ull;
        } else {
            const uint64_t s_soft  = (uint64_t) soft_ms  * MOE_V8_WD_FALLBACK_SPINS_PER_MS;
            const uint64_t s_stall = (uint64_t) stall_ms * MOE_V8_WD_FALLBACK_SPINS_PER_MS;
            const uint64_t s_hard  = (uint64_t) hard_ms  * MOE_V8_WD_FALLBACK_SPINS_PER_MS;
            b.soft_units  = (s_soft  < cap) ? s_soft  : cap;
            b.stall_units = (s_stall < cap) ? s_stall : cap;
            b.hard_units  = (s_hard  < cap) ? s_hard  : cap;
        }
    }
    return b;
}

struct moe_cpu_v8_watchdog_state {
    uint32_t last_hb             = 0u;
    uint64_t last_progress_units = 0ull;
    bool     initialized         = false;
    bool     saw_progress        = false;
};

struct moe_cpu_v8_watchdog_out {
    moe_cpu_v8_wd_verdict verdict = MOE_V8_WD_CONTINUE;
    uint32_t              fb_flag = MOE_FB_NONE;
};

MOE_CPU_POOL_HD static inline moe_cpu_v8_watchdog_out moe_cpu_v8_watchdog_step_units(
        moe_cpu_v8_watchdog_state & st,
        uint64_t                    elapsed_units,
        uint32_t                    hb_now,
        uint32_t                    cpu_err_code,
        bool                        has_l3_lane,
        uint64_t                    soft_units,
        uint64_t                    stall_units,
        uint64_t                    hard_units) noexcept {
    moe_cpu_v8_watchdog_out out{};
    const uint32_t fault_fb = has_l3_lane ? MOE_FB_HOST_RESCUE : MOE_FB_GPU_COLD;
    if (!st.initialized) {
        st.last_hb             = hb_now;
        st.last_progress_units = elapsed_units;
        st.initialized         = true;
        st.saw_progress        = false;
    }
    if (cpu_err_code != MOE_CPU_ERR_OK) {
        out.verdict = MOE_V8_WD_CPU_ERR;
        out.fb_flag = fault_fb;
        return out;
    }
    if (elapsed_units >= hard_units) {
        out.verdict = MOE_V8_WD_TIMEOUT_HARD;
        out.fb_flag = fault_fb;
        return out;
    }
    const bool     in_pf_lease = (hb_now & MOE_CPU_HB_PAGE_FAULT_LEASE_BIT) != 0u;
    const uint32_t hb_seq_now  = hb_now & ~MOE_CPU_HB_PAGE_FAULT_LEASE_BIT;
    const uint32_t hb_seq_prev = st.last_hb & ~MOE_CPU_HB_PAGE_FAULT_LEASE_BIT;
    if (hb_seq_now != hb_seq_prev) {
        st.last_hb             = hb_now;
        st.last_progress_units = elapsed_units;
        st.saw_progress        = true;
    }
    if (in_pf_lease) {
        // Page-fault lease active: suppress soft/stall timeout; only hard_units cap applies.
        return out;
    }
    if (!has_l3_lane) {
        if (elapsed_units >= soft_units) {
            out.verdict = MOE_V8_WD_TIMEOUT_SOFT;
            out.fb_flag = MOE_FB_GPU_COLD;
        }
        return out;
    }
    const uint64_t since_progress = (elapsed_units >= st.last_progress_units)
        ? (elapsed_units - st.last_progress_units)
        : 0ull;
    if (!st.saw_progress) {
        if (since_progress >= soft_units) {
            out.verdict = MOE_V8_WD_TIMEOUT_SOFT;
            out.fb_flag = MOE_FB_HOST_RESCUE;
        }
    } else {
        if (since_progress >= stall_units) {
            out.verdict = MOE_V8_WD_TIMEOUT_STALL;
            out.fb_flag = MOE_FB_HOST_RESCUE;
        }
    }
    return out;
}

MOE_CPU_POOL_HD static inline moe_cpu_v8_watchdog_out moe_cpu_v8_watchdog_step(
        moe_cpu_v8_watchdog_state & st,
        uint32_t                    elapsed_ms,
        uint32_t                    hb_now,
        uint32_t                    cpu_err_code,
        bool                        has_l3_lane,
        uint32_t                    soft_ms  = MOE_V8_WD_SOFT_MS,
        uint32_t                    stall_ms = MOE_V8_WD_STALL_MS,
        uint32_t                    hard_ms  = MOE_V8_WD_HARD_MS) noexcept {
    return moe_cpu_v8_watchdog_step_units(
            st,
            (uint64_t) elapsed_ms,
            hb_now,
            cpu_err_code,
            has_l3_lane,
            (uint64_t) soft_ms,
            (uint64_t) stall_ms,
            (uint64_t) hard_ms);
}

// Shared production wait-loop decision helper called by moe_cpu_pool_wait_acc_kernel and offline tests:
// - Pure L2 (has_l3_lane == false): preserves original spin-cap check (spins >= max_spins).
// - L3 (has_l3_lane == true): enforces 4ms first-heartbeat, 8ms post-progress stall, page-fault lease,
//   and 150ms hard cap via wall_clock64() ticks (or calibrated spin fallback when ticks_per_ms == 0).
MOE_CPU_POOL_HD static inline moe_cpu_v8_watchdog_out moe_cpu_v8_wait_check_step(
        moe_cpu_v8_watchdog_state &         wd_st,
        const moe_cpu_v8_watchdog_budgets & wd_b,
        bool                                has_l3_lane,
        uint32_t                            spins,
        uint32_t                            max_spins,
        uint64_t                            elapsed_wall_ticks,
        uint32_t                            hb_now,
        uint32_t                            cpu_err_code) noexcept {
    moe_cpu_v8_watchdog_out out{};
    if (!has_l3_lane) {
        if (spins >= max_spins) {
            out.verdict = MOE_V8_WD_TIMEOUT_SOFT;
            out.fb_flag = MOE_FB_GPU_COLD;
        }
        return out;
    }
    const uint64_t elapsed_units = wd_b.use_wall_clock ? elapsed_wall_ticks : (uint64_t) spins;
    return moe_cpu_v8_watchdog_step_units(
            wd_st,
            elapsed_units,
            hb_now,
            cpu_err_code,
            true,
            wd_b.soft_units,
            wd_b.stall_units,
            wd_b.hard_units);
}

// v8 2-bit Frequency & Cooldown Thrash-Filter Sketch:
//   00 = Cold -> 1st miss transitions to 01 (SeenOnce), rejects promotion (filters 1-hit wonders).
//   01 = SeenOnce -> 2nd miss transitions to 10 (PromoteCandidate), admits promotion.
//   10 = PromoteCandidate -> stays 10, admits promotion.
//   11 = Cooldown (set on L2 eviction) -> next miss transitions to 00 (Cold), rejects immediate re-promotion.
struct moe_cpu_v8_2bit_sketch {
    static constexpr uint32_t kEntries = 4096u;
    static constexpr uint32_t kWords   = kEntries / 32u; // 128 * 8B = 1024 B inline
    uint64_t words[kWords]{};

    void clear() noexcept {
        std::memset(words, 0, sizeof(words));
    }

    uint8_t get_state(int32_t raw_e) const noexcept {
        if (raw_e < 0) {
            return 0u;
        }
        const uint32_t idx  = ((uint32_t) raw_e) & (kEntries - 1u);
        const uint32_t w    = idx >> 5;
        const uint32_t sh   = (idx & 31u) << 1;
        return (uint8_t) ((words[w] >> sh) & 3ull);
    }

    void set_state(int32_t raw_e, uint8_t st) noexcept {
        if (raw_e < 0) {
            return;
        }
        const uint32_t idx  = ((uint32_t) raw_e) & (kEntries - 1u);
        const uint32_t w    = idx >> 5;
        const uint32_t sh   = (idx & 31u) << 1;
        const uint64_t mask = 3ull << sh;
        words[w] = (words[w] & ~mask) | (((uint64_t) (st & 3u)) << sh);
    }

    // Returns true iff `raw_e` should be admitted for L3 -> L2 promotion.
    bool observe_miss(int32_t raw_e) noexcept {
        if (raw_e < 0) {
            return false;
        }
        const uint8_t st = get_state(raw_e);
        if (st == 0u) {
            set_state(raw_e, 1u);
            return false;
        }
        if (st == 1u) {
            set_state(raw_e, 2u);
            return true;
        }
        if (st == 2u) {
            return true;
        }
        // st == 3u (Cooldown): drop to Cold (00) and require fresh hits before re-promoting.
        set_state(raw_e, 0u);
        return false;
    }

    void mark_evicted(int32_t raw_e) noexcept {
        set_state(raw_e, 3u);
    }

    void decay_epoch() noexcept {
        for (uint32_t w = 0u; w < kWords; ++w) {
            uint64_t x = words[w];
            if (x == 0ull) {
                continue;
            }
            uint64_t out = 0ull;
            for (uint32_t i = 0u; i < 32u; ++i) {
                const uint32_t sh = i << 1;
                const uint8_t  st = (uint8_t) ((x >> sh) & 3ull);
                uint8_t next = 0u;
                if (st == 2u) {
                    next = 1u;
                } else {
                    next = 0u; // 00 -> 00, 01 -> 00, 11 -> 00
                }
                out |= ((uint64_t) next) << sh;
            }
            words[w] = out;
        }
    }
};

// v8 Promotion Bandwidth & Per-Token Cap Limiter (token bucket).
struct moe_cpu_v8_promote_budget {
    double   max_gbps            = 8.0;
    int      max_experts_per_tok = 4;
    double   bucket_bytes        = 0.0;
    uint64_t last_ns             = 0u;
    uint64_t cur_tok_id          = 0u;
    int      cur_tok_promoted    = 0;
    bool     initialized         = false;

    void reset(double gbps, int max_exp) noexcept {
        max_gbps            = gbps > 0.0 ? gbps : 0.0;
        max_experts_per_tok = max_exp > 0 ? max_exp : 0;
        bucket_bytes        = 0.0;
        last_ns             = 0u;
        cur_tok_id          = 0u;
        cur_tok_promoted    = 0;
        initialized         = false;
    }

    bool try_acquire(uint64_t now_ns, uint64_t tok_id, size_t expert_bytes) noexcept {
        if (max_gbps <= 0.0 || max_experts_per_tok <= 0 || expert_bytes == 0) {
            return false;
        }
        const double burst_cap = std::max(4.0 * (double) expert_bytes, 64.0 * 1024.0 * 1024.0);
        if (!initialized) {
            initialized      = true;
            last_ns          = now_ns;
            bucket_bytes     = burst_cap;
            cur_tok_id       = tok_id;
            cur_tok_promoted = 0;
        } else {
            if (now_ns > last_ns) {
                const double dt_s = (double) (now_ns - last_ns) * 1e-9;
                bucket_bytes += dt_s * max_gbps * 1e9;
                if (bucket_bytes > burst_cap) {
                    bucket_bytes = burst_cap;
                }
                last_ns = now_ns;
            }
            if (tok_id != cur_tok_id) {
                cur_tok_id       = tok_id;
                cur_tok_promoted = 0;
            }
        }
        if (cur_tok_promoted >= max_experts_per_tok) {
            return false;
        }
        if (bucket_bytes < (double) expert_bytes) {
            return false;
        }
        bucket_bytes -= (double) expert_bytes;
        ++cur_tok_promoted;
        return true;
    }
};

// v8 Active-cpu_lctx L3 Fault Rescue decision contract (P1-1):
// Any active L3-delegated op that observes MOE_FB_HOST_RESCUE (timeout/overflow) or
// cpu_err_code != OK MUST execute 0-ULP Host Rescue at the exact same safety point before
// K_{next} runs (never latch-only return).
enum moe_cpu_v8_fault_action : uint32_t {
    MOE_V8_FAULT_ACTION_NONE                = 0u, // healthy op (or pure L2 op with n_l3_lanes == 0)
    MOE_V8_FAULT_ACTION_RESCUE_VIA_PAGE     = 1u, // latch + 0-ULP Host Rescue using doorbell page jobs
    MOE_V8_FAULT_ACTION_RESCUE_VIA_DIRTY_L3 = 2u, // latch + active-branch fallback to dirty-L3 rescue via cpu_ids_dev
};

static inline moe_cpu_v8_fault_action moe_cpu_v8_select_active_fault_action(
        bool     has_l3_lanes,
        uint32_t cur_fb,
        uint32_t cur_err,
        bool     page_valid,
        uint32_t page_op_id,
        uint32_t lctx_op_id,
        uint32_t page_n_jobs) noexcept {
    if (!has_l3_lanes) {
        return MOE_V8_FAULT_ACTION_NONE;
    }
    const bool faulted = (cur_fb == MOE_FB_HOST_RESCUE) || (cur_err != MOE_CPU_ERR_OK);
    if (!faulted) {
        return MOE_V8_FAULT_ACTION_NONE;
    }
    const bool page_usable = page_valid &&
                             (page_op_id == lctx_op_id) &&
                             (page_n_jobs > 0u) &&
                             (page_n_jobs <= MOE_CPU_POOL_MAX_JOBS);
    return page_usable ? MOE_V8_FAULT_ACTION_RESCUE_VIA_PAGE
                       : MOE_V8_FAULT_ACTION_RESCUE_VIA_DIRTY_L3;
}

// v8 Dirty-Fallback Host L3 Rescue gate (P2-2):
// - Active-lctx fallback (rescue_all_delegated == true): always runs host dirty rescue to cover
//   all delegated rows.
// - Inactive publish-declined dirty fallback (dirty_fb_active && !rescue_all_delegated): enters
//   host dirty-L3 rescue ONLY when staging emitted >= 1 L3 sentinel lane (staged_has_l3_lanes)
//   and v8 L3 is enabled; pure-L2 dirty fallback skips host rescue (zero D2H, zero stream sync).
static inline bool moe_cpu_v8_should_run_dirty_l3_rescue(
        bool rescue_all_delegated,
        bool dirty_fb_active,
        bool has_dirty_ids,
        bool staged_has_l3_lanes,
        bool v8_l3_enabled) noexcept {
    if (!has_dirty_ids) {
        return false;
    }
    if (rescue_all_delegated) {
        return true;
    }
    if (!dirty_fb_active || !v8_l3_enabled) {
        return false;
    }
    return staged_has_l3_lanes;
}

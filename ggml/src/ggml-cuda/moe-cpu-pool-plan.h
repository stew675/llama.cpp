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

// Fixed per-device mapped doorbell control page geometry: strictly < 64 KiB (57.0 KiB total).
static constexpr uint32_t MOE_CPU_POOL_MAX_JOBS       = 16u;
static constexpr uint32_t MOE_CPU_POOL_X_BUF_BYTES    = 24576u;  // 24 KiB (682 block_q8_1)
static constexpr uint32_t MOE_CPU_POOL_OUT_BUF_FLOATS = 8192u;   // 32 KiB (8192 f32)
static constexpr uint32_t MOE_CPU_POOL_Q8_1_BYTES     = 36u;     // sizeof(block_q8_1)
static constexpr uint32_t MOE_CPU_POOL_QK8_1          = 32u;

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

struct moe_cpu_pool_config {
    moe_cpu_pool_mode mode               = MOE_CPU_POOL_OFF;
    int               threads            = 1;      // effective worker threads (default min(max_auto, max(1, cores - 1)))
    bool              threads_explicit   = false;
    double            explicit_pcie_frac = -1.0;   // [0.0, 1.0] when pcie_frac_explicit == true
    bool              pcie_frac_explicit = false;
    int64_t           min_commit_mib     = 2048;   // pageable-RAM commit headroom floor (2 GiB)
    bool              l2_only            = true;   // MOE_CPU_MISS_POOL_L2_ONLY (default ON: avoid NVMe page faults)
    bool              devremap           = true;   // MOE_CPU_MISS_POOL_DEVREMAP (default ON: GPU devremap L2-miss split)
    moe_cpu_pool_inject_fault inject_fault = MOE_CPU_INJECT_NONE; // MOE_CPU_MISS_POOL_INJECT_FAULT (diagnostic, default OFF)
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
        const double r_est = (in.cpu_bench_gbs > 0.0)
            ? in.cpu_bench_gbs
            : std::min(65.0, std::max(4.0, 3.5 * (double) p.worker_threads));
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
        bool    for_glu_pair_lane) noexcept {
    if (ncols_x <= 0 || nrows_x <= 0 || n_tok <= 0 || (ncols_x % MOE_CPU_POOL_QK8_1) != 0) {
        return 0;
    }
    const uint64_t x_row_bytes = (uint64_t) (ncols_x / MOE_CPU_POOL_QK8_1) * MOE_CPU_POOL_Q8_1_BYTES;
    if (x_row_bytes == 0 || x_row_bytes > MOE_CPU_POOL_X_BUF_BYTES) {
        return 0;
    }
    if ((uint64_t) nrows_x > MOE_CPU_POOL_OUT_BUF_FLOATS) {
        return 0;
    }
    int max_by_out = (int) (MOE_CPU_POOL_OUT_BUF_FLOATS / (uint64_t) nrows_x);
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
        bool            ram_only = false) noexcept {
    moe_cpu_pool_partition_result r{};
    if (n <= 0 || raw_ids == nullptr || vram_slots == nullptr ||
        gpu_remap_out == nullptr || cpu_ids_out == nullptr) {
        return r;
    }

    const bool can_cpu = cpu_enabled && moe_cpu_pool_qtype_supported(qtype) &&
                         max_cpu_jobs > 0 && pcie_frac < 1.0;

    // Count eligible misses first to compute the target CPU share cleanly.
    // When ram_only is true, only misses already resident in L2/pinned RAM (cold_ids[i] >= 0)
    // are eligible for CPU delegation; disk-only misses stay on GPU Pass 1.
    int eligible_misses = 0;
    for (int i = 0; i < n; ++i) {
        if (raw_ids[i] < 0 || vram_slots[i] >= 0) {
            continue;
        }
        if (!ram_only || (cold_ids != nullptr && cold_ids[i] >= 0)) {
            ++eligible_misses;
        }
    }

    int target_cpu = 0;
    if (can_cpu && eligible_misses > 0) {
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
        if (!ram_only) {
            // Priority 1: misses with no cold_id (up to max_cpu_jobs).
            for (int i = 0; i < n && r.n_cpu_misses < max_cpu_jobs; ++i) {
                if (raw_ids[i] >= 0 && vram_slots[i] < 0 && gpu_remap_out[i] < 0) {
                    cpu_ids_out[i] = raw_ids[i];
                    ++r.n_cpu_misses;
                }
            }
            // Priority 2: cold-capable misses up to target_cpu.
            for (int i = 0; i < n && r.n_cpu_misses < target_cpu; ++i) {
                if (raw_ids[i] >= 0 && vram_slots[i] < 0 && cpu_ids_out[i] < 0) {
                    gpu_remap_out[i] = -1;
                    cpu_ids_out[i]   = raw_ids[i];
                    ++r.n_cpu_misses;
                }
            }
        } else {
            // ram_only: delegate ONLY cold-capable (L2/pinned RAM) misses up to target_cpu.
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
        WorkerPoolT & pool,
        moe_cpu_qtype qtype,
        int           ncols_x,
        bool          use_avx2,
        RowBytesFn    row_bytes_fn,
        size_t        target_bytes = (size_t) (48u << 20),
        int           n_iters      = 2) noexcept {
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

enum moe_cpu_pool_oracle_state : int {
    MOE_CPU_ORACLE_DISABLED        = 0,
    MOE_CPU_ORACLE_WARMUP          = 1,
    MOE_CPU_ORACLE_PROBE_ABBA      = 2,
    MOE_CPU_ORACLE_STEADY_ACTIVE   = 3,
    MOE_CPU_ORACLE_STEADY_DMA_ONLY = 4,
    MOE_CPU_ORACLE_REPROBE_DMA     = 5,
    MOE_CPU_ORACLE_REPROBE_CPU     = 6,
};

// wip/moe-cpu-overlap B1: capture-relevant graph topology transitions driven by the oracle.
// Only crossing the STEADY_DMA_ONLY boundary changes whether captured graphs contain publish/wait
// nodes and mapped PCIe atomic reads; intra-ABBA A <-> B toggles must never recapture graphs.
enum moe_cpu_pool_graph_event : int {
    MOE_CPU_GRAPH_EVENT_NONE            = 0,
    MOE_CPU_GRAPH_EVENT_ENTER_STEADY_DMA = 1,
    MOE_CPU_GRAPH_EVENT_EXIT_STEADY_DMA  = 2,
};

static inline moe_cpu_pool_graph_event moe_cpu_pool_oracle_graph_event(
        moe_cpu_pool_oracle_state prev_state,
        moe_cpu_pool_oracle_state new_state) noexcept {
    if (prev_state == MOE_CPU_ORACLE_STEADY_DMA_ONLY && new_state != MOE_CPU_ORACLE_STEADY_DMA_ONLY) {
        return MOE_CPU_GRAPH_EVENT_EXIT_STEADY_DMA;
    }
    if (prev_state != MOE_CPU_ORACLE_STEADY_DMA_ONLY && new_state == MOE_CPU_ORACLE_STEADY_DMA_ONLY) {
        return MOE_CPU_GRAPH_EVENT_ENTER_STEADY_DMA;
    }
    return MOE_CPU_GRAPH_EVENT_NONE;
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
    int    warmup_min_passes        = 4;
    double warmup_min_wall_us       = 400000.0;    // 400 ms post-prefill warmup
    int    discard_min_passes       = 2;
    double discard_min_wall_us      = 60000.0;     // 60 ms
    int    block_min_passes         = 8;
    double block_min_wall_us        = 250000.0;    // 250 ms per mini-block (500 ms per arm)
    int    reprobe_min_passes       = 256;
    double reprobe_min_wall_us      = 30000000.0;  // 30 s active decode cooldown
    double baseline_min_wall_us     = 500000.0;    // 500 ms rolling steady baseline
    int    reprobe_measure_passes   = 8;
    double reprobe_measure_wall_us  = 300000.0;    // 300 ms reprobe measurement
    double max_step_us              = 500000.0;    // 500 ms outlier / turn-pause cap
    double abba_win_ratio           = 0.97;        // >= 3.0% speedup to activate
    double abba_drift_max_ratio     = 1.25;        // retry ABBA once if avg_a1 > 1.25 * avg_a2
    double reprobe_standdown_ratio  = 0.985;       // stand down if speedup < 1.5%
    double reprobe_reactivate_ratio = 0.95;        // >= 5.0% speedup hysteresis to reactivate
    double high_hit_standdown_rate  = 0.95;        // immediate stand-down when recent hit_rate >= 95%
    double high_hit_reactivate_rate = 0.92;        // skip CPU reprobe when recent hit_rate >= 92%
    double slow_cpu_link_ratio      = 0.85;        // skip CPU reprobe when cpu_bench < 0.85 * link
    double backoff_max_cand_frac    = 0.70;        // try one backoff ABBA if initial cand < 0.70
    double backoff_floor_frac       = 0.50;
    double backoff_ceil_frac        = 0.85;
};

struct moe_cpu_pool_oracle_decision {
    bool                      changed            = false;
    bool                      decided            = false;
    bool                      is_reprobe         = false;
    bool                      is_backoff         = false;
    bool                      high_hit_standdown = false;
    bool                      drift_retry        = false;
    uint32_t                  live_pcie_q16      = 65536u;
    double                    avg_gpu_us         = 0.0;
    double                    avg_cpu_us         = 0.0;
    double                    avg_a1_us          = 0.0;
    double                    avg_a2_us          = 0.0;
    double                    recent_hit_rate    = -1.0;
    int64_t                   gpu_passes         = 0;
    int64_t                   cpu_passes         = 0;
    double                    cand_pcie_frac     = 0.25;
    moe_cpu_pool_oracle_state state              = MOE_CPU_ORACLE_DISABLED;
};

static inline double cpu_oracle_clamp_cand_frac(double f) noexcept {
    if (!(f >= 0.10)) {
        return 0.10;
    }
    return f > 0.90 ? 0.90 : f;
}

// Time-windowed end-to-end wall-step ABBA benefit oracle for AUTO mode (pure C++17, zero allocations).
// Sums valid inter-pass decode intervals `dt_us = t_begin[k] - t_begin[k-1]` over wall-clock windows
// to measure true mean `us_per_pass = total_wall_us / measured_passes` across both single-split (S=1)
// and multi-split async graphs (e.g. S=42). Strictly ignores non-MoE passes (ntok <= 0), prefill passes
// (ntok > max_decode_rows, which also reset the inter-pass timer), and turn boundaries (> max_step_us).
class moe_cpu_pool_wallstep_oracle {
public:
    static constexpr int kAbbaBlocks = 4;  // A1, B1, B2, A2

    void configure(bool                       enable,
                   double                     cand_pcie_frac,
                   int                        max_decode_rows = 4,
                   double                     cpu_bench_gbs   = 0.0,
                   double                     link_gbs        = 0.0,
                   moe_cpu_pool_oracle_params params          = {}) noexcept {
        reset();
        params_          = params;
        max_decode_rows_ = max_decode_rows > 0 ? max_decode_rows : 4;
        cpu_bench_gbs_   = cpu_bench_gbs > 0.0 ? cpu_bench_gbs : 0.0;
        link_gbs_        = link_gbs > 0.0 ? link_gbs : 0.0;
        if (!enable) {
            return;
        }
        enabled_        = true;
        cand_pcie_frac_ = cpu_oracle_clamp_cand_frac(cand_pcie_frac);
        cand_q16_       = moe_cpu_pool_pcie_frac_to_q16(cand_pcie_frac_);
        state_          = MOE_CPU_ORACLE_WARMUP;
        live_pcie_q16_  = cand_q16_;
    }

    void reset() noexcept {
        enabled_             = false;
        state_               = MOE_CPU_ORACLE_DISABLED;
        params_              = {};
        max_decode_rows_     = 4;
        cpu_bench_gbs_       = 0.0;
        link_gbs_            = 0.0;
        cand_pcie_frac_      = 0.25;
        cand_q16_            = 16384u;
        live_pcie_q16_       = 65536u;
        backoff_tried_       = false;
        drift_retry_used_    = false;
        has_last_decode_ts_  = false;
        last_decode_ns_      = 0;
        warmup_passes_       = 0;
        warmup_wall_us_      = 0.0;
        abba_block_          = 0;
        in_discard_          = false;
        discard_passes_      = 0;
        discard_wall_us_     = 0.0;
        block_passes_        = 0;
        block_wall_us_       = 0.0;
        a_passes_            = 0;
        a_wall_us_           = 0.0;
        a1_passes_           = 0;
        a1_wall_us_          = 0.0;
        a2_passes_           = 0;
        a2_wall_us_          = 0.0;
        b_passes_            = 0;
        b_wall_us_           = 0.0;
        steady_passes_       = 0;
        steady_wall_us_      = 0.0;
        cur_win_passes_      = 0;
        cur_win_wall_us_     = 0.0;
        prev_win_passes_     = 0;
        prev_win_wall_us_    = 0.0;
        baseline_passes_     = 0;
        baseline_wall_us_    = 0.0;
        baseline_avg_us_     = 0.0;
        reprobe_passes_      = 0;
        reprobe_wall_us_     = 0.0;
        last_avg_gpu_us_     = 0.0;
        last_avg_cpu_us_     = 0.0;
        decisions_           = 0;
        reprobes_            = 0;
    }

    void set_link_gbs(double gbs) noexcept {
        if (gbs > 0.0) {
            link_gbs_ = gbs;
        }
    }

    bool                      enabled()           const noexcept { return enabled_; }
    moe_cpu_pool_oracle_state state()             const noexcept { return state_; }
    uint32_t                  live_pcie_q16()     const noexcept { return live_pcie_q16_; }
    double                    current_pcie_frac() const noexcept { return (double) live_pcie_q16_ / 65536.0; }
    double                    cand_pcie_frac()    const noexcept { return cand_pcie_frac_; }
    double                    last_avg_gpu_us()   const noexcept { return last_avg_gpu_us_; }
    double                    last_avg_cpu_us()   const noexcept { return last_avg_cpu_us_; }
    int                       decisions()         const noexcept { return decisions_; }
    int                       reprobes()          const noexcept { return reprobes_; }
    bool                      backoff_tried()     const noexcept { return backoff_tried_; }
    bool                      drift_retry_used()  const noexcept { return drift_retry_used_; }

    // Optional decode-only calibrator refinement of candidate share while in STEADY_ACTIVE.
    // Returns true iff live_pcie_q16 changed.
    bool set_cand_pcie_frac(double frac) noexcept {
        if (!enabled_) {
            return false;
        }
        const double clamped = cpu_oracle_clamp_cand_frac(frac);
        const uint32_t next_q16 = moe_cpu_pool_pcie_frac_to_q16(clamped);
        cand_pcie_frac_ = clamped;
        cand_q16_       = next_q16;
        if (state_ == MOE_CPU_ORACLE_STEADY_ACTIVE && live_pcie_q16_ != next_q16) {
            live_pcie_q16_ = next_q16;
            return true;
        }
        return false;
    }

    moe_cpu_pool_oracle_decision observe_pass(
            int64_t now_ns,
            int     pass_mmi_ntok,
            double  recent_hit_rate = -1.0) noexcept {
        moe_cpu_pool_oracle_decision out{};
        out.live_pcie_q16   = live_pcie_q16_;
        out.cand_pcie_frac  = cand_pcie_frac_;
        out.recent_hit_rate = recent_hit_rate;
        out.state           = state_;

        if (!enabled_) {
            return out;
        }
        // Non-MoE split (e.g. lm_head / norm): ignore without breaking inter-pass timer.
        if (pass_mmi_ntok <= 0) {
            return out;
        }
        // Prefill pass: strictly excluded AND resets inter-pass timer so prefill duration never
        // contaminates the next decode step's dt_us.
        if (pass_mmi_ntok > max_decode_rows_) {
            has_last_decode_ts_ = false;
            return out;
        }

        const uint32_t prev_q16 = live_pcie_q16_;

        // High-hit-rate stand-down gate everywhere in AUTO mode (negative = < 2048 samples yet).
        if (recent_hit_rate >= params_.high_hit_standdown_rate &&
            state_ != MOE_CPU_ORACLE_STEADY_DMA_ONLY &&
            state_ != MOE_CPU_ORACLE_DISABLED) {
            has_last_decode_ts_ = true;
            last_decode_ns_     = now_ns;
            stand_down_high_hit(prev_q16, recent_hit_rate, out);
            return out;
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
            return out;
        }

        double measured_cand_frac = cand_pcie_frac_;

        switch (state_) {
            case MOE_CPU_ORACLE_WARMUP: {
                ++warmup_passes_;
                warmup_wall_us_ += dt_us;
                if (warmup_passes_ >= params_.warmup_min_passes &&
                    warmup_wall_us_ >= params_.warmup_min_wall_us) {
                    start_abba_probe(/*need_initial_discard=*/true);
                }
                break;
            }
            case MOE_CPU_ORACLE_PROBE_ABBA: {
                if (in_discard_) {
                    ++discard_passes_;
                    discard_wall_us_ += dt_us;
                    if (discard_passes_ >= params_.discard_min_passes &&
                        discard_wall_us_ >= params_.discard_min_wall_us) {
                        in_discard_ = false;
                    }
                    break;
                }
                // Blocks: 0 = A1 (DMA), 1 = B1 (CPU), 2 = B2 (CPU), 3 = A2 (DMA).
                const bool is_a_block = (abba_block_ == 0 || abba_block_ == 3);
                ++block_passes_;
                block_wall_us_ += dt_us;
                if (is_a_block) {
                    ++a_passes_;
                    a_wall_us_ += dt_us;
                    if (abba_block_ == 0) {
                        ++a1_passes_;
                        a1_wall_us_ += dt_us;
                    } else {
                        ++a2_passes_;
                        a2_wall_us_ += dt_us;
                    }
                } else {
                    ++b_passes_;
                    b_wall_us_ += dt_us;
                }
                if (block_passes_ >= params_.block_min_passes &&
                    block_wall_us_ >= params_.block_min_wall_us) {
                    block_passes_  = 0;
                    block_wall_us_ = 0.0;
                    ++abba_block_;
                    if (abba_block_ < kAbbaBlocks) {
                        const bool next_is_a = (abba_block_ == 0 || abba_block_ == 3);
                        if (next_is_a != is_a_block) {
                            live_pcie_q16_   = next_is_a ? 65536u : cand_q16_;
                            in_discard_      = true;
                            discard_passes_  = 0;
                            discard_wall_us_ = 0.0;
                        }
                    } else {
                        const double avg_a1  = (a1_passes_ > 0) ? (a1_wall_us_ / (double) a1_passes_) : 0.0;
                        const double avg_a2  = (a2_passes_ > 0) ? (a2_wall_us_ / (double) a2_passes_) : 0.0;
                        const double avg_gpu = (a_passes_ > 0) ? (a_wall_us_ / (double) a_passes_) : 0.0;
                        const double avg_cpu = (b_passes_ > 0) ? (b_wall_us_ / (double) b_passes_) : 0.0;

                        if (!drift_retry_used_ && avg_a1 > 0.0 && avg_a2 > 0.0 &&
                            avg_a1 > avg_a2 * params_.abba_drift_max_ratio) {
                            drift_retry_used_ = true;
                            out.drift_retry   = true;
                            out.avg_a1_us     = avg_a1;
                            out.avg_a2_us     = avg_a2;
                            out.avg_gpu_us    = avg_gpu;
                            out.avg_cpu_us    = avg_cpu;
                            out.gpu_passes    = a_passes_;
                            out.cpu_passes    = b_passes_;
                            start_abba_probe(/*need_initial_discard=*/false);
                            break;
                        }

                        last_avg_gpu_us_     = avg_gpu;
                        last_avg_cpu_us_     = avg_cpu;
                        ++decisions_;

                        out.decided    = true;
                        out.is_reprobe = false;
                        out.avg_a1_us  = avg_a1;
                        out.avg_a2_us  = avg_a2;
                        out.avg_gpu_us = avg_gpu;
                        out.avg_cpu_us = avg_cpu;
                        out.gpu_passes = a_passes_;
                        out.cpu_passes = b_passes_;

                        if (avg_gpu > 0.0 && avg_cpu > 0.0 && avg_cpu <= avg_gpu * params_.abba_win_ratio) {
                            state_         = MOE_CPU_ORACLE_STEADY_ACTIVE;
                            live_pcie_q16_ = cand_q16_;
                            reset_steady_window();
                        } else if (!backoff_tried_ && cand_pcie_frac_ < params_.backoff_max_cand_frac) {
                            // One conservative backoff candidate quantized to 0.05 step.
                            double cand2 = std::round(0.5 * (cand_pcie_frac_ + 1.0) * 20.0) / 20.0;
                            if (cand2 < params_.backoff_floor_frac) {
                                cand2 = params_.backoff_floor_frac;
                            } else if (cand2 > params_.backoff_ceil_frac) {
                                cand2 = params_.backoff_ceil_frac;
                            }
                            backoff_tried_  = true;
                            cand_pcie_frac_ = cand2;
                            cand_q16_       = moe_cpu_pool_pcie_frac_to_q16(cand_pcie_frac_);
                            out.is_backoff  = true;
                            start_abba_probe(/*need_initial_discard=*/false);
                        } else {
                            state_         = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
                            live_pcie_q16_ = 65536u;
                            reset_steady_window();
                        }
                    }
                }
                break;
            }
            case MOE_CPU_ORACLE_STEADY_ACTIVE: {
                push_steady_sample(dt_us);
                if (steady_passes_ >= params_.reprobe_min_passes &&
                    steady_wall_us_ >= params_.reprobe_min_wall_us) {
                    if (capture_steady_baseline()) {
                        state_           = MOE_CPU_ORACLE_REPROBE_DMA;
                        in_discard_      = true;
                        discard_passes_  = 0;
                        discard_wall_us_ = 0.0;
                        reprobe_passes_  = 0;
                        reprobe_wall_us_ = 0.0;
                        live_pcie_q16_   = 65536u;
                        ++reprobes_;
                    }
                }
                break;
            }
            case MOE_CPU_ORACLE_STEADY_DMA_ONLY: {
                push_steady_sample(dt_us);
                if (steady_passes_ >= params_.reprobe_min_passes &&
                    steady_wall_us_ >= params_.reprobe_min_wall_us) {
                    const bool suppress_hit = (recent_hit_rate >= params_.high_hit_reactivate_rate);
                    const bool suppress_slow_cpu = (cpu_bench_gbs_ > 0.0 && link_gbs_ > 0.0 &&
                                                    cpu_bench_gbs_ < link_gbs_ * params_.slow_cpu_link_ratio);
                    if (!suppress_hit && !suppress_slow_cpu && capture_steady_baseline()) {
                        state_           = MOE_CPU_ORACLE_REPROBE_CPU;
                        in_discard_      = true;
                        discard_passes_  = 0;
                        discard_wall_us_ = 0.0;
                        reprobe_passes_  = 0;
                        reprobe_wall_us_ = 0.0;
                        live_pcie_q16_   = cand_q16_;
                        ++reprobes_;
                    } else {
                        steady_passes_  = 0;
                        steady_wall_us_ = 0.0;
                    }
                }
                break;
            }
            case MOE_CPU_ORACLE_REPROBE_DMA: {
                if (in_discard_) {
                    ++discard_passes_;
                    discard_wall_us_ += dt_us;
                    if (discard_passes_ >= params_.discard_min_passes &&
                        discard_wall_us_ >= params_.discard_min_wall_us) {
                        in_discard_ = false;
                    }
                    break;
                }
                ++reprobe_passes_;
                reprobe_wall_us_ += dt_us;
                if (reprobe_passes_ >= params_.reprobe_measure_passes &&
                    reprobe_wall_us_ >= params_.reprobe_measure_wall_us) {
                    const double avg_gpu = reprobe_wall_us_ / (double) reprobe_passes_;
                    const double avg_cpu = baseline_avg_us_;
                    last_avg_gpu_us_     = avg_gpu;
                    last_avg_cpu_us_     = avg_cpu;
                    ++decisions_;

                    if (avg_gpu > 0.0 && avg_cpu > avg_gpu * params_.reprobe_standdown_ratio) {
                        state_         = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
                        live_pcie_q16_ = 65536u;
                    } else {
                        state_         = MOE_CPU_ORACLE_STEADY_ACTIVE;
                        live_pcie_q16_ = cand_q16_;
                    }
                    reset_steady_window();

                    out.decided    = true;
                    out.is_reprobe = true;
                    out.avg_gpu_us = avg_gpu;
                    out.avg_cpu_us = avg_cpu;
                    out.gpu_passes = reprobe_passes_;
                    out.cpu_passes = baseline_passes_;
                }
                break;
            }
            case MOE_CPU_ORACLE_REPROBE_CPU: {
                if (in_discard_) {
                    ++discard_passes_;
                    discard_wall_us_ += dt_us;
                    if (discard_passes_ >= params_.discard_min_passes &&
                        discard_wall_us_ >= params_.discard_min_wall_us) {
                        in_discard_ = false;
                    }
                    break;
                }
                ++reprobe_passes_;
                reprobe_wall_us_ += dt_us;
                if (reprobe_passes_ >= params_.reprobe_measure_passes &&
                    reprobe_wall_us_ >= params_.reprobe_measure_wall_us) {
                    const double avg_gpu = baseline_avg_us_;
                    const double avg_cpu = reprobe_wall_us_ / (double) reprobe_passes_;
                    last_avg_gpu_us_     = avg_gpu;
                    last_avg_cpu_us_     = avg_cpu;
                    ++decisions_;

                    if (avg_gpu > 0.0 && avg_cpu > 0.0 && avg_cpu <= avg_gpu * params_.reprobe_reactivate_ratio) {
                        state_         = MOE_CPU_ORACLE_STEADY_ACTIVE;
                        live_pcie_q16_ = cand_q16_;
                    } else {
                        state_         = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
                        live_pcie_q16_ = 65536u;
                    }
                    reset_steady_window();

                    out.decided    = true;
                    out.is_reprobe = true;
                    out.avg_gpu_us = avg_gpu;
                    out.avg_cpu_us = avg_cpu;
                    out.gpu_passes = baseline_passes_;
                    out.cpu_passes = reprobe_passes_;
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
    void stand_down_high_hit(uint32_t prev_q16, double recent_hit_rate, moe_cpu_pool_oracle_decision & out) noexcept {
        state_           = MOE_CPU_ORACLE_STEADY_DMA_ONLY;
        live_pcie_q16_   = 65536u;
        warmup_passes_   = 0;
        warmup_wall_us_  = 0.0;
        abba_block_      = 0;
        in_discard_      = false;
        discard_passes_  = 0;
        discard_wall_us_ = 0.0;
        block_passes_    = 0;
        block_wall_us_   = 0.0;
        a_passes_        = 0;
        a_wall_us_       = 0.0;
        a1_passes_       = 0;
        a1_wall_us_      = 0.0;
        a2_passes_       = 0;
        a2_wall_us_      = 0.0;
        b_passes_        = 0;
        b_wall_us_       = 0.0;
        reprobe_passes_  = 0;
        reprobe_wall_us_ = 0.0;
        reset_steady_window();

        out.changed            = (live_pcie_q16_ != prev_q16);
        out.high_hit_standdown = true;
        out.recent_hit_rate    = recent_hit_rate;
        out.live_pcie_q16      = live_pcie_q16_;
        out.cand_pcie_frac     = cand_pcie_frac_;
        out.state              = state_;
    }

    void start_abba_probe(bool need_initial_discard) noexcept {
        state_           = MOE_CPU_ORACLE_PROBE_ABBA;
        abba_block_      = 0;  // A1 (DMA-only)
        in_discard_      = need_initial_discard;
        discard_passes_  = 0;
        discard_wall_us_ = 0.0;
        block_passes_    = 0;
        block_wall_us_   = 0.0;
        a_passes_        = 0;
        a_wall_us_       = 0.0;
        a1_passes_       = 0;
        a1_wall_us_      = 0.0;
        a2_passes_       = 0;
        a2_wall_us_      = 0.0;
        b_passes_        = 0;
        b_wall_us_       = 0.0;
        live_pcie_q16_   = 65536u;
    }

    void reset_steady_window() noexcept {
        steady_passes_    = 0;
        steady_wall_us_   = 0.0;
        cur_win_passes_   = 0;
        cur_win_wall_us_  = 0.0;
        prev_win_passes_  = 0;
        prev_win_wall_us_ = 0.0;
    }

    void push_steady_sample(double dt_us) noexcept {
        ++steady_passes_;
        steady_wall_us_ += dt_us;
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
        int64_t bp = cur_win_passes_;
        double  bw = cur_win_wall_us_;
        if (bw < params_.baseline_min_wall_us || bp < params_.block_min_passes) {
            bp += prev_win_passes_;
            bw += prev_win_wall_us_;
        }
        if (bp <= 0 || bw < params_.baseline_min_wall_us) {
            return false;
        }
        baseline_passes_  = bp;
        baseline_wall_us_ = bw;
        baseline_avg_us_  = bw / (double) bp;
        return true;
    }

    bool                       enabled_            = false;
    moe_cpu_pool_oracle_state  state_              = MOE_CPU_ORACLE_DISABLED;
    moe_cpu_pool_oracle_params params_{};
    int                        max_decode_rows_    = 4;
    double                     cpu_bench_gbs_      = 0.0;
    double                     link_gbs_           = 0.0;
    double                     cand_pcie_frac_     = 0.25;
    uint32_t                   cand_q16_           = 16384u;
    uint32_t                   live_pcie_q16_      = 65536u;
    bool                       backoff_tried_      = false;
    bool                       drift_retry_used_   = false;

    bool                       has_last_decode_ts_ = false;
    int64_t                    last_decode_ns_     = 0;

    int64_t                    warmup_passes_      = 0;
    double                     warmup_wall_us_     = 0.0;
    int                        abba_block_         = 0;
    bool                       in_discard_         = false;
    int64_t                    discard_passes_     = 0;
    double                     discard_wall_us_    = 0.0;
    int64_t                    block_passes_       = 0;
    double                     block_wall_us_      = 0.0;
    int64_t                    a_passes_           = 0;
    double                     a_wall_us_          = 0.0;
    int64_t                    a1_passes_          = 0;
    double                     a1_wall_us_         = 0.0;
    int64_t                    a2_passes_          = 0;
    double                     a2_wall_us_         = 0.0;
    int64_t                    b_passes_           = 0;
    double                     b_wall_us_          = 0.0;

    int64_t                    steady_passes_      = 0;
    double                     steady_wall_us_     = 0.0;
    int64_t                    cur_win_passes_     = 0;
    double                     cur_win_wall_us_    = 0.0;
    int64_t                    prev_win_passes_    = 0;
    double                     prev_win_wall_us_   = 0.0;
    int64_t                    baseline_passes_    = 0;
    double                     baseline_wall_us_   = 0.0;
    double                     baseline_avg_us_    = 0.0;

    int64_t                    reprobe_passes_     = 0;
    double                     reprobe_wall_us_    = 0.0;

    double                     last_avg_gpu_us_    = 0.0;
    double                     last_avg_cpu_us_    = 0.0;
    int                        decisions_          = 0;
    int                        reprobes_           = 0;
};

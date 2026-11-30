#pragma once

// Phase 1 Pageable-RAM AVX2/AVX-512 CPU-Miss Expert Pool (MOE_CPU_MISS_POOL; opt-in, default OFF)
//
// Device/host bridge API consumed by moe-expert-cache.cu, mmvq.cu, mmvq-moe.cu, and ggml-cuda.cu.
// Strictly zero extra WDDM pinned memory except a single < 64 KiB per-device mapped doorbell
// control page allocated lazily only when an overflow device activates CPU-miss execution.

#include "ggml.h"
#include "moe-cpu-pool-plan.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

// wip/moe-cpu-overlap B4: host-pool slot eviction fence view. The host pool publishes the raw expert
// id of every CPU-readable L2 slot in `slot_expert[s]` (release, -1 when not CPU-safe). CPU readers
// pin `cpu_readers[s]` (seq_cst), verify `slot_expert[s] == raw` (seq_cst), and unpin when done;
// eviction first stores `slot_expert[s] = -1` (seq_cst) and only overwrites when `cpu_readers[s] == 0`.
struct moe_cpu_pool_slot_fence {
    std::atomic<uint32_t> * cpu_readers = nullptr; // [n_slots] active CPU reader refcount
    std::atomic<int32_t>  * slot_expert = nullptr; // [n_slots] published raw expert id when live, else -1
    int                     n_slots     = 0;
};

// v8 Compute-Overlap Async L3 -> L2 Promotion ticket & callbacks (populated by moe-expert-cache.cu,
// invoked by moe-cpu-pool.cu without touching any hub headers).
struct moe_cpu_pool_l3_promote_ticket {
    void *  pool_ctx     = nullptr;
    void *  dst_slot_ptr = nullptr; // L2 pinned slot base for full [0, copy_bytes) write
    size_t  copy_bytes   = 0;       // FULL expert host_bytes (mandatory for dual-GPU -sm tensor)
    int32_t slot         = -1;
    int32_t raw_expert   = -1;
    bool    reserved     = false;
    bool    skipped_1hit = false;
    bool    skipped_bw   = false;
};

using moe_cpu_pool_l3_promote_reserve_fn = bool (*)(
    void *                           pool_ctx,
    int32_t                          raw_expert,
    uint64_t                         tok_id,
    moe_cpu_pool_l3_promote_ticket * out_ticket);

using moe_cpu_pool_l3_promote_finish_fn = void (*)(
    const moe_cpu_pool_l3_promote_ticket & ticket,
    bool                                   commit);

struct moe_cpu_pool_table_desc {
    const void *    arena           = nullptr;
    const void *    host            = nullptr;
    const void *    pool_base       = nullptr;
    const int32_t * cpu_ids_dev     = nullptr;
    size_t          host_bytes      = 0;
    size_t          pool_host_bytes = 0;
    size_t          src_off         = 0;
    size_t          host_pitch      = 0;   // 0 => contiguous row_bytes
    int             n_experts       = 0;
    int             pool_slots      = 0;
    int             device          = -1;
    ggml_type       wtype           = GGML_TYPE_COUNT;
    bool            layout_ok       = false;
    bool            active          = false;
    bool            cpu_ids_dirty   = false;
    // Fence view for THIS table's L2 host-pool slots (if pool-backed); a gate_desc passed to
    // moe_cpu_pool_publish carries the gate table's fence in the same up_pool_fence field.
    moe_cpu_pool_slot_fence up_pool_fence{};
    // v8 L3 In-Place + Compute-Overlap Async Promotion fields (default inert).
    bool                               l3_eligible        = false;
    bool                               cpu_ids_has_l3     = false; // true iff current cpu_ids_dev holds >= 1 L3 sentinel lane
    int                                n_slices           = 1;
    void *                             l3_promote_ctx     = nullptr;
    moe_cpu_pool_l3_promote_reserve_fn l3_promote_reserve = nullptr;
    moe_cpu_pool_l3_promote_finish_fn  l3_promote_finish  = nullptr;
};

struct moe_cpu_pool_launch_ctx {
    bool     active       = false;
    bool     is_glu       = false;
    int      device       = -1;
    int      slot_idx     = -1;    // per-stream doorbell slot bound to this launch
    uint32_t op_id        = 0;
    bool     capturing    = false;
    void *   doorbell_dev = nullptr; // device-visible mapped doorbell page of `slot_idx`
    // wip/moe-cpu-overlap B2: device-local VRAM pointer to this stream's 4-byte fallback flag word
    // (`st.fb_flags_vram[slot_idx]`). wait_acc_kernel writes it once per op; the conditional GPU
    // fallback launch of mul_mat_vec_q_moe and moe_cpu_pool_fallback_red_dst read it with a single
    // thread-0 cached VRAM load broadcast via shared memory (zero PCIe traffic, zero system atomics).
    const uint32_t * fallback_flag_dev = nullptr;
    ggml_glu_op      glu_op            = GGML_GLU_OP_SWIGLU;
    float            glu_limit         = 0.0f;
    bool             has_l3_eligible   = false; // v8: true iff up or gate table is L3 in-place eligible
    bool             has_l3_lanes      = false; // v8: true iff this op actually delegated >= 1 L3 sentinel lane
};

struct moe_cpu_pool_fusion_args {
    void *          glu_q8                = nullptr;
    uint32_t        glu_q8_stride_channel = 0;
    float *         red_dst               = nullptr;
    const float *   red_w                 = nullptr;
    const float *   red_scale             = nullptr;
    const float *   red_wscale            = nullptr;
    const int32_t * red_ids               = nullptr;
    uint32_t        red_ids_stride        = 0;
    bool            red_wscale_per_expert = false;
    bool            red_contract          = false;
};

// Map ggml_type <-> CPU-pool quant type tag.
static inline moe_cpu_qtype moe_cpu_pool_qtype_from_ggml(ggml_type t) noexcept {
    switch (t) {
        case GGML_TYPE_Q4_K:  return MOE_CPU_QTYPE_Q4_K;
        case GGML_TYPE_Q6_K:  return MOE_CPU_QTYPE_Q6_K;
        case GGML_TYPE_Q8_0:  return MOE_CPU_QTYPE_Q8_0;
        case GGML_TYPE_IQ3_S: return MOE_CPU_QTYPE_IQ3_S;
        case GGML_TYPE_IQ2_S: return MOE_CPU_QTYPE_IQ2_S;
        default:              return MOE_CPU_QTYPE_UNSUPPORTED;
    }
}

// Fast-path lock-free check: true iff at least one device currently has CPU-miss pool active.
// Always false when MOE_CPU_MISS_POOL is unset/0 or on 100%-VRAM (dormant) runs.
bool moe_cpu_pool_any_active();

// True iff MOE_CPU_MISS_POOL is unset/0 (default off / explicit kill switch).
bool moe_cpu_pool_disabled_by_env();

// True iff MOE_CPU_MISS_POOL_L2_ONLY is enabled (default true: delegate only L2/pinned RAM misses).
bool moe_cpu_pool_l2_only();

// True iff MOE_CPU_MISS_POOL_DEVREMAP is enabled (default true: GPU devremap L2-miss partitioning).
bool moe_cpu_pool_devremap_enabled();

// True iff CPU-miss pool is currently active (and non-faulted) on `device`.
bool moe_cpu_pool_device_active(int device);

// Resolved cooperative execution route for `(device, wtype)`. Non-RDNA4_V1 routes keep
// the legacy 8192-float single-wave planning cap so delegation scope never expands on
// generic/non-target devices.
moe_cpu_coop_route moe_cpu_pool_device_coop_route(int device, ggml_type wtype);

// True iff `device`'s mapped doorbell page has `failed_flag != 0` (also deactivates & logs once).
bool moe_cpu_pool_device_faulted(int device);

// Current dynamic pcie_frac [0.0, 1.0] for `device` (returns 1.0 if dormant/inactive).
double moe_cpu_pool_get_pcie_frac(int device);

// Device-visible mapped pointer to live_pcie_q16 ([0..65536]) in the <64 KiB doorbell page
// bound to `stream` when `device` is armed & active, or nullptr otherwise. Allows captured HIP/CUDA
// graphs to switch dynamically between CPU+GPU and DMA-only (65536u) with zero graph recapture.
const uint32_t * moe_cpu_pool_pcie_q16_dev_ptr(int device, void * stream = nullptr);

// wip/moe-cpu-overlap B3: true iff `stream` maps to a healthy (non-faulted) per-stream doorbell slot
// (lazily allocated up to 4 streams; a 5th concurrent stream fails soft to pure GPU and returns false).
bool moe_cpu_pool_stream_ready(int device, void * stream);

// wip/moe-cpu-overlap B1/B3: true iff captured graphs for `stream` may wire CPU-pool publish/wait nodes
// and cpu_ids_dev. False in STEADY_DMA_ONLY (so recaptured graphs carry zero mapped PCIe atomic reads)
// and for faulted / overflow streams.
bool moe_cpu_pool_stream_active_for_capture(int device, void * stream);

// wip/moe-cpu-overlap B1: true iff `device`'s AUTO oracle is currently on a clean-DMA graph
// (WARMUP / CLEAN_DMA_BASE / CONFIRM_DMA / REPROBE_DMA / STEADY_DMA_ONLY).
bool moe_cpu_pool_steady_dma_only(int device);

// True iff `device`'s AUTO oracle has already settled into STEADY_DMA_ONLY (post-decision cooldown,
// not waiting for reprobe), allowing unbiased low-frequency routing-hit sampling without affecting
// WARMUP / CLEAN_DMA_BASE / active probing accuracy.
bool moe_cpu_pool_settled_dma_only(int device);

// True iff `device` is currently in the zero-cost v7-pregate dormant phase (pcie_frac == 1.0,
// cpu_bench() deferred, zero worker threads awakened).
bool moe_cpu_pool_pregate_dormant(int device);

// Lock-free pass_begin fast-skip predicate for settled STEADY_DMA_ONLY splits well inside cooldown.
// Returns true iff the caller may skip scanning cg->n_nodes and calling moe_cpu_pool_pass_begin
// for this split (automatically wakes every 32 splits and within 2.0 s of reprobe cooldown).
bool moe_cpu_pool_pass_begin_fast_skip(int device);

// Device-local constant 1u VRAM fallback flag for fail-safe GPU recompute when staging
// already masked -1 rows (cpu_ids_dirty=true) but publish did not run (e.g. mid-split fault).
const uint32_t * moe_cpu_pool_always_fallback_flag_dev(int device);

// Record a dirty-table real GPU fallback launch; invalidates graph if stream is capturing.
void moe_cpu_pool_note_dirty_fallback(int device, void * stream);

// Evaluate activation policy for `device` after arena sizing or residency change.
// Never spawns threads or allocates mapped memory when dormant (e.g. 100%-VRAM / hit_rate >= 99%).
bool moe_cpu_pool_configure_device(
        int       device,
        int       n_overflow_tables,
        double    vram_residency_frac,
        double    runtime_hit_rate,
        int64_t   runtime_accesses,
        double    link_gbs,
        int64_t   commit_headroom_bytes,
        bool      discrete_gpu,
        bool      gtt_arena,
        ggml_type sample_qtype,
        int       sample_ncols_x       = 0,
        int       sample_nrows_x       = 0,
        size_t    sample_row_stride    = 0,
        int       expected_active_devs = 0,
        int       lockstep_devs        = 1,
        int64_t   l1_slots             = 0,
        int64_t   l2_cold_cap          = 0,
        int64_t   total_experts        = 0);

// Graph-pass lifecycle hooks (called by moe_cache_pass_guard in ggml-cuda.cu).
// Lock-free single atomic load no-op when dormant.
void moe_cpu_pool_pass_begin(int device, void * stream, int pass_mmi_ntok = 0);
void moe_cpu_pool_pass_after_graph_launch(int device, void * stream);
void moe_cpu_pool_pass_end(int device, void * stream);

// Observe per-device routing L1 hits / total accesses so AUTO mode transitions cleanly to
// dormant once runtime hit rate reaches >= 99% after min_hit_samples (1000) accesses.
// Returns true iff `device` remains active and non-faulted after this observation (callers
// MUST NOT commit -1 GPU masks when this returns false).
bool moe_cpu_pool_observe_routing_hits(int device, int64_t vram_hits, int64_t total_accesses);

// Extended passive telemetry observer (v7-pregate): also tracks L3 non-GPU-readable misses
// (routed experts with neither an L1 VRAM slot nor an L2 GPU-readable pinned cold slot) and
// estimated decode token count (obs_calls / max(1, n_ovf_tables)).
bool moe_cpu_pool_observe_routing_hits_ex(
        int     device,
        int64_t vram_hits,
        int64_t l3_misses,
        int64_t total_accesses,
        int64_t l2_miss_bytes = 0,
        int64_t l3_miss_bytes = 0,
        int64_t n_tok         = 1);

// Lock-free dirty `cpu_ids_dev` guards shared with the expert cache: tables whose staging holds `-1`
// CPU masks and per-device tables that also still hold a take-over promise.
void moe_cpu_pool_cpu_ids_dirty_delta(int delta);
void moe_cpu_pool_staged_dirty_delta(int device, int delta);
bool moe_cpu_pool_any_dirty_cpu_ids();
bool moe_cpu_pool_device_has_staged_dirty_cpu_ids(int device);

// Fail-closed fault hook: marks `failed_flag = 1` on `device`'s doorbell page, logs an error once,
// and deactivates CPU-miss delegation on `device` so subsequent passes fall back to GPU L2/PCIe.
void moe_cpu_pool_mark_device_fault(int device, const char * reason);

// Bracket mul_mat_vec_q_moe on `stream` for supported types (Q4_K, Q6_K, Q8_0, IQ3_S, IQ2_S).
// `publish` launches the 1-block doorbell publish kernel before mul_mat_vec_q_moe.
// `expect_glu` is true whenever `fusion.gate != nullptr`; missing `gate_desc` or unsupported
// fused-GLU bias/scale modifiers fail closed instead of silently degrading to plain non-GLU.
// `wait_and_accumulate` launches the 1-block wait-and-accumulate kernel after mul_mat_vec_q_moe.
moe_cpu_pool_launch_ctx moe_cpu_pool_publish(
        const moe_cpu_pool_table_desc & up_desc,
        const moe_cpu_pool_table_desc * gate_desc,
        bool                            expect_glu,
        bool                            has_unsupported_glu_mod,
        const void *                    src1_q8_1,
        uint32_t                        ncols_x,
        uint32_t                        nrows_x,
        uint32_t                        n_used,
        uint32_t                        n_tok,
        uint32_t                        nchannels_y,
        uint32_t                        stride_channel_y_blocks,
        uint32_t                        stride_col_y_blocks,
        ggml_glu_op                     glu_op,
        float                           glu_limit,
        void *                          stream);

void moe_cpu_pool_wait_and_accumulate(
        const moe_cpu_pool_launch_ctx &  lctx,
        float *                          dst,
        const float *                    x_bias,
        const float *                    x_scale,
        bool                             x_scale_channel_dst,
        uint32_t                         nrows_x,
        uint32_t                         nchannels_dst,
        uint32_t                         n_tok,
        uint32_t                         stride_channel_dst,
        uint32_t                         stride_col_dst,
        const moe_cpu_pool_fusion_args & fargs,
        void *                           stream);

// wip/moe-cpu-overlap B2: 1-block conditional MoE down + weighted-reduction recompute for the
// timeout/fault GPU fallback path (launched right after the conditional fallback mul_mat_vec_q_moe
// when fusion.red_dst != nullptr && n_tok == 1). Returns immediately when *fallback_flag_dev == 0;
// otherwise re-sums dst[0..nchannels_dst-1] with the exact wait_acc_kernel red_dst formula.
void moe_cpu_pool_fallback_red_dst(
        const uint32_t * fallback_flag_dev,
        float *          red_dst,
        const float *    dst,
        const float *    red_w,
        const float *    red_scale,
        const float *    red_wscale,
        const int32_t *  red_ids,
        uint32_t         red_ids_stride,
        bool             red_wscale_per_expert,
        bool             red_contract,
        uint32_t         nrows_x,
        uint32_t         nchannels_dst,
        uint32_t         stride_channel_dst,
        void *           stream);

// v8 L3 In-Place & Compute-Overlap Async Promotion control & Host Sync-Rescue APIs.
bool   moe_cpu_pool_v8_l3_enabled();
bool   moe_cpu_pool_v8_promote_enabled();
bool   moe_cpu_pool_v8_fault_latched(int device);
void   moe_cpu_pool_v8_latch_fault(int device, const char * reason);
double moe_cpu_pool_v8_promote_max_gbps();
int    moe_cpu_pool_v8_promote_max_experts_per_tok();

// v8 post-wait check / Host Sync-Rescue (zero extra sync on pure L2 ops with has_l3_lanes == false;
// on actual L3-delegated ops, always verifies at the same safety point and executes 0-ULP rescue on
// fault even under default MOE_CPU_V8_SYNC_RESCUE=0). Returns true if healthy or rescued via doorbell
// page, or false if faulted and caller must fall through to moe_cpu_pool_v8_rescue_dirty_l3.
bool moe_cpu_pool_v8_check_or_rescue(
        const moe_cpu_pool_launch_ctx &  lctx,
        float *                          dst,
        const float *                    x_bias,
        const float *                    x_scale,
        bool                             x_scale_channel_dst,
        uint32_t                         nrows_x,
        uint32_t                         nchannels_dst,
        uint32_t                         n_tok,
        uint32_t                         stride_channel_dst,
        uint32_t                         stride_col_dst,
        const moe_cpu_pool_fusion_args & fargs,
        void *                           stream);

// v8 mid-pass dirty-fallback rescue for tables whose cpu_ids_dev contains L3 sentinel lanes
// after a sibling stream fault deactivated the pool before this op published, or as active-lctx
// fallback when doorbell-page rescue cannot run (rescue_all_delegated=true).
void moe_cpu_pool_v8_rescue_dirty_l3(
        const moe_cpu_pool_table_desc &  up_desc,
        const moe_cpu_pool_table_desc *  gate_desc,
        bool                             is_glu,
        const void *                     src1_q8_1,
        uint32_t                         ncols_x,
        uint32_t                         nrows_x,
        uint32_t                         nchannels_dst,
        uint32_t                         n_tok,
        uint32_t                         stride_channel_y_blocks,
        uint32_t                         stride_col_y_blocks,
        uint32_t                         nchannels_y,
        float *                          dst,
        const float *                    x_bias,
        const float *                    x_scale,
        bool                             x_scale_channel_dst,
        uint32_t                         stride_channel_dst,
        uint32_t                         stride_col_dst,
        ggml_glu_op                      glu_op,
        float                            glu_limit,
        const moe_cpu_pool_fusion_args & fargs,
        void *                           stream,
        bool                             rescue_all_delegated = false);

// Phase 1 of teardown (call BEFORE GPU device synchronize): sets mapped `abort_flag = 1` so any
// in-flight `wait_acc_kernel` exits immediately as cancelled without reading `out_buf` or freeing
// the mapped doorbell page before the GPU is idle.
void moe_cpu_pool_abort_waits(int device);

// Clean teardown & census reset (called from moe_cache_forget_all(device) AFTER GPU sync).
// Joins dispatcher/worker threads and frees the mapped doorbell page strictly after GPU sync.
void moe_cpu_pool_forget_all(int device);

// Emit concise census line in moe_cache_report() when cpu_jobs > 0.
void moe_cpu_pool_report();

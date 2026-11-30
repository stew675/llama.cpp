#include "common-context.cuh"
#include "ggml-host-alloc.h"
#include "common-reduce.cuh"
#include "ggml-cuda-moe-cache-hooks.cuh"
#include "moe-cpu-pool.h"
#include "moe-cpu-pool-kernels.h"
#include "moe-expert-cache.h"
#include "quantize-types.cuh"
#include "unary.cuh"

#if !defined(GGML_IS_DEVICE_COMPILE) && !defined(__HIP_DEVICE_COMPILE__) && \
    (!defined(__CUDA_ARCH__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)) && \
    (defined(__x86_64__) || defined(_M_X64)) && !defined(MOE_CPU_POOL_FORCE_SCALAR) && \
    (defined(__clang__) || defined(__GNUC__) || defined(__AVX2__))
static_assert(MOE_CPU_POOL_COMPILED_AVX2 == 1,
              "moe-cpu-pool.cu host pass must compile AVX2+FMA on x86-64 (check vendors/hip.h __CUDA_ARCH__ leakage)");
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#if defined(_WIN32) && defined(GGML_USE_HIP)
void ggml_cuda_win32_flush_active_comm(int kind);
#endif

// Verify wire-format parity between moe-cpu-pool-kernels.h and ggml-common.h.
static_assert(sizeof(moe_cpu_block_q8_0)  == sizeof(block_q8_0),  "block_q8_0 size mismatch");
static_assert(sizeof(moe_cpu_block_q8_1)  == sizeof(block_q8_1),  "block_q8_1 size mismatch");
static_assert(sizeof(moe_cpu_block_q4_K)  == sizeof(block_q4_K),  "block_q4_K size mismatch");
static_assert(sizeof(moe_cpu_block_q6_K)  == sizeof(block_q6_K),  "block_q6_K size mismatch");
static_assert(sizeof(moe_cpu_block_iq3_s) == sizeof(block_iq3_s), "block_iq3_s size mismatch");
static_assert(sizeof(moe_cpu_block_iq2_s) == sizeof(block_iq2_s), "block_iq2_s size mismatch");
static_assert(MOE_CPU_POOL_Q8_1_BYTES     == sizeof(block_q8_1),  "MOE_CPU_POOL_Q8_1_BYTES mismatch");
static_assert(MOE_CPU_POOL_QK8_1          == QK8_1,               "MOE_CPU_POOL_QK8_1 mismatch");

// =================================================================================================
// Per-Device < 64 KiB Mapped Doorbell Control Page (cudaHostAllocMapped | cudaHostAllocPortable)
// =================================================================================================

struct alignas(32) moe_cpu_doorbell_job {
    int32_t  expert_id;
    int32_t  gate_expert_id;  // >= 0 for fused GLU, -1 for non-GLU
    uint32_t token_idx;
    uint32_t channel_dst;
    uint32_t x_byte_off;
    uint32_t out_float_off;
    uint32_t _pad[2];
};
static_assert(sizeof(moe_cpu_doorbell_job) == 32, "moe_cpu_doorbell_job must be 32 bytes");

struct alignas(64) moe_cpu_doorbell_page {
    // Cache line 0 (64 B): GPU-written -> Host-read doorbell request header
    uint32_t req_seq;
    uint32_t gpu_seq;
    uint32_t op_id;
    uint32_t n_jobs;
    uint32_t x_bytes;
    uint32_t out_floats;
    uint32_t n_tok;
    uint32_t dev_id;
    uint32_t op_flags;
    uint32_t job_begin;   // First job index in current wave (0 for Wave 0 / single-wave)
    uint32_t job_count;   // Number of jobs in current wave (<= n_jobs)
    uint32_t _pad0[5];

    // Cache line 1 (64 B): Host/GPU completion, abort, live pcie_q16 & fail-closed fault header
    uint32_t done_seq;
    uint32_t abort_flag;
    uint32_t failed_flag;
    uint32_t status;
    uint32_t gpu_timeouts;
    uint32_t gpu_overflows;
    uint32_t live_pcie_q16;
    uint32_t fallback_needed;   // B2/v8: 0=NONE, 1=GPU_COLD, 2=HOST_RESCUE
    uint32_t gpu_fallbacks;     // B2: count of ops that executed the true GPU fallback path
    uint32_t worker_heartbeat;  // v8: monotonic progress counter; MSB = page-fault lease
    uint32_t cpu_err_code;      // v8: MOE_CPU_ERR_* (0=OK, non-zero=immediate fail-closed)
    uint32_t _pad1[5];

    // Job descriptors (512 B)
    moe_cpu_doorbell_job jobs[MOE_CPU_POOL_MAX_JOBS];

    // Packed Q8_1 activations (24 KiB) + F32 CPU outputs (39 KiB)
    uint8_t x_buf[MOE_CPU_POOL_X_BUF_BYTES];
    float   out_buf[MOE_CPU_POOL_OUT_BUF_FLOATS];
};

static_assert(sizeof(moe_cpu_doorbell_page) == 65152u, "unexpected doorbell page size");
static_assert(sizeof(moe_cpu_doorbell_page) < 65536u,  "doorbell page must stay strictly < 64 KiB");

// =================================================================================================
// Device Kernels: 1-Block Publish & 1-Block Wait-and-Accumulate (HIP-Graph Capturable)
// =================================================================================================

static __device__ __forceinline__ uint32_t moe_cpu_dev_load_acquire_sys(const uint32_t * ptr) {
#if defined(GGML_USE_HIP)
    return __hip_atomic_load(const_cast<uint32_t *>(ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return atomicAdd(const_cast<uint32_t *>(ptr), 0u);
#endif
}

static __device__ __forceinline__ void moe_cpu_dev_store_release_sys(uint32_t * ptr, uint32_t val) {
#if defined(GGML_USE_HIP)
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    atomicExch(ptr, val);
#endif
}

static __device__ __forceinline__ uint64_t moe_cpu_dev_wall_clock64() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
    return (uint64_t) wall_clock64();
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ int32_t moe_cpu_dev_id_raw_expert(int32_t v) {
    if (v < 0) {
        return -1;
    }
    return (v & MOE_CPU_ID_POOL_BIT) != 0 ? (v & MOE_CPU_ID_RAW_MASK) : v;
}

// 1-block publish kernel (256 threads): compacts active CPU-miss slots from up_cpu_ids (and optional
// gate_cpu_ids for #629 fused mmvq_glu), deduplicates and copies needed Q8_1 rows into mapped x_buf,
// issues __threadfence_system(), and bumps gpu_seq + req_seq with system-scope release semantics.
// When 0 CPU misses are active in this pass, sets page->n_jobs = 0 and skips req_seq bump (zero wake).
// Fail-closed: if abort_flag/failed_flag is set, the prior host request is still busy, fused up/gate
// raw ids disagree, or active CPU jobs exceed doorbell capacity, sets failed_flag = 1 without
// overwriting an in-flight doorbell page or silently dropping delegated slots.
__launch_bounds__(256, 1)
static __global__ void moe_cpu_pool_publish_kernel(
        moe_cpu_doorbell_page * __restrict__ page,
        const uint32_t                       op_id,
        const uint32_t                       is_glu_flag,
        const int32_t * __restrict__         up_cpu_ids,
        const int32_t * __restrict__         gate_cpu_ids,
        const uint8_t * __restrict__         src1_q8_1,
        const uint32_t                       n_used,
        const uint32_t                       n_tok,
        const uint32_t                       nchannels_y,
        const uint32_t                       stride_channel_y_bytes,
        const uint32_t                       stride_col_y_bytes,
        const uint32_t                       x_row_bytes,
        const uint32_t                       nrows_x,
        const uint32_t                       max_jobs,
        const uint32_t                       inject_overflow,
        const uint32_t                       want_gpu_glu,
        const uint32_t                       out_buf_limit) {
    __shared__ moe_cpu_doorbell_job s_jobs[MOE_CPU_POOL_MAX_JOBS];
    __shared__ uint64_t             s_x_src_off[MOE_CPU_POOL_MAX_JOBS];
    __shared__ uint32_t             s_n_jobs;
    __shared__ uint32_t             s_n_uniq_x;
    __shared__ uint32_t             s_op_flags;

    if (threadIdx.x == 0) {
        s_n_jobs   = 0u;
        s_n_uniq_x = 0u;
        s_op_flags = 0u;
        page->fallback_needed = 0u;

        if (moe_cpu_dev_load_acquire_sys(&page->abort_flag) != 0u) {
            page->n_jobs = 0u;
            page->fallback_needed = 0u;
            __threadfence_system();
        } else if (moe_cpu_dev_load_acquire_sys(&page->failed_flag) != 0u) {
            // Prior op in the same captured graph faulted: n_jobs stays 0 (no host request), but if
            // any lane is delegated (>= 0) the fallback kernel must still recompute it on GPU.
            const uint32_t total = n_used * n_tok;
            bool any_delegated = false;
            for (uint32_t idx = 0u; idx < total; ++idx) {
                const int32_t ue = up_cpu_ids   != nullptr ? up_cpu_ids[idx]   : -1;
                const int32_t ge = gate_cpu_ids != nullptr ? gate_cpu_ids[idx] : -1;
                if (ue >= 0 || ge >= 0) {
                    any_delegated = true;
                    break;
                }
            }
            page->fallback_needed = any_delegated ? 1u : 0u;
            __threadfence_system();
            page->n_jobs = 0u;
        } else if (page->gpu_seq != 0u &&
                   (int32_t) (moe_cpu_dev_load_acquire_sys(&page->done_seq) - page->gpu_seq) < 0) {
            // Host dispatcher is still executing a prior request (e.g. after timeout): fail closed
            // without overwriting jobs/x_buf/out_buf.
            const uint32_t total = n_used * n_tok;
            bool any_delegated = false;
            for (uint32_t idx = 0u; idx < total; ++idx) {
                const int32_t ue = up_cpu_ids   != nullptr ? up_cpu_ids[idx]   : -1;
                const int32_t ge = gate_cpu_ids != nullptr ? gate_cpu_ids[idx] : -1;
                if (ue >= 0 || ge >= 0) {
                    any_delegated = true;
                    break;
                }
            }
            page->fallback_needed = any_delegated ? 1u : 0u;
            page->status = 2u;
            __threadfence_system();
            moe_cpu_dev_store_release_sys(&page->failed_flag, 1u);
            __threadfence_system();
            page->n_jobs = 0u;
        } else {
            const uint32_t total            = n_used * n_tok;
            const uint32_t cap              = max_jobs < MOE_CPU_POOL_MAX_JOBS ? max_jobs : MOE_CPU_POOL_MAX_JOBS;
            const uint32_t gpu_glu_wave_cap = (want_gpu_glu != 0u) ? moe_cpu_pool_gpu_glu_wave_cap(nrows_x) : 0u;
            uint32_t nj         = 0u;
            uint32_t nux        = 0u;
            uint32_t out_o      = 0u;
            bool     fault      = false;
            uint32_t fault_code = 0u;

            for (uint32_t idx = 0u; idx < total; ++idx) {
                const int32_t ue = up_cpu_ids   != nullptr ? up_cpu_ids[idx]   : -1;
                const int32_t ge = gate_cpu_ids != nullptr ? gate_cpu_ids[idx] : -1;
                if (ue < 0 && ge < 0) {
                    continue;
                }
                const int32_t ue_raw = moe_cpu_dev_id_raw_expert(ue);
                const int32_t ge_raw = moe_cpu_dev_id_raw_expert(ge);
                if (ue >= 0 && ge >= 0 && ue_raw != ge_raw) {
                    fault      = true;
                    fault_code = 3u;
                    break;
                }
                if (inject_overflow != 0u) {
                    // Diagnostic MOE_CPU_MISS_POOL_INJECT_FAULT=overflow: force a publish-time overflow
                    // (status 4, n_jobs = 0) on the first non-empty request to exercise Case 2.
                    fault      = true;
                    fault_code = 4u;
                    break;
                }
                if (want_gpu_glu != 0u) {
                    // Multi-wave GPU-GLU reuses out_buf per wave (each wave <= gpu_glu_wave_cap jobs);
                    // never cap total jobs by whole-batch out_o, but fail closed if wave_cap == 0 or nj >= cap.
                    if (nj >= cap || gpu_glu_wave_cap == 0u) {
                        fault      = true;
                        fault_code = 4u;
                        break;
                    }
                } else {
                    if (nj >= cap || (uint64_t) out_o + (uint64_t) nrows_x > (uint64_t) out_buf_limit) {
                        fault      = true;
                        fault_code = 4u;
                        break;
                    }
                }
                const uint32_t tok    = idx / n_used;
                const uint32_t ch_dst = idx % n_used;
                const uint32_t ch_y   = (nchannels_y <= 1u) ? 0u : (ch_dst % nchannels_y);
                const uint64_t x_src  = (uint64_t) ch_y * (uint64_t) stride_channel_y_bytes +
                                        (uint64_t) tok  * (uint64_t) stride_col_y_bytes;

                uint32_t x_slot = nux;
                for (uint32_t u = 0u; u < nux; ++u) {
                    if (s_x_src_off[u] == x_src) {
                        x_slot = u;
                        break;
                    }
                }
                if (x_slot == nux) {
                    if ((nux + 1u) * x_row_bytes > MOE_CPU_POOL_X_BUF_BYTES || nux >= MOE_CPU_POOL_MAX_JOBS) {
                        fault      = true;
                        fault_code = 5u;
                        break;
                    }
                    s_x_src_off[nux] = x_src;
                    ++nux;
                }

                moe_cpu_doorbell_job & jb = s_jobs[nj];
                jb.expert_id      = (ue >= 0) ? ue : ge_raw;
                jb.gate_expert_id = (is_glu_flag != 0u) ? ((ge >= 0) ? ge : ue_raw) : -1;
                jb.token_idx      = tok;
                jb.channel_dst    = ch_dst;
                jb.x_byte_off     = x_slot * x_row_bytes;
                jb.out_float_off  = (want_gpu_glu != 0u)
                    ? moe_cpu_pool_gpu_glu_job_out_off(nj, nrows_x)
                    : out_o;
                jb._pad[0]        = 0u;
                jb._pad[1]        = 0u;
                if (want_gpu_glu == 0u) {
                    out_o += nrows_x;
                }
                ++nj;
            }

            uint32_t op_flags = 0u;
            bool has_l3_lane  = false;
            for (uint32_t j = 0u; j < nj; ++j) {
                if (moe_cpu_id_is_l3_sentinel(s_jobs[j].expert_id) ||
                    (is_glu_flag != 0u && moe_cpu_id_is_l3_sentinel(s_jobs[j].gate_expert_id))) {
                    has_l3_lane = true;
                    break;
                }
            }
            if (!fault && want_gpu_glu != 0u && nj > 0u) {
                if (gpu_glu_wave_cap == 0u) {
                    // Fail closed: never silently fall back to CPU GLU or overflow out_buf.
                    fault      = true;
                    fault_code = 4u;
                } else {
                    op_flags |= MOE_CPU_DOORBELL_FLAG_GPU_GLU;
                }
            }
            if (!fault && has_l3_lane && nj > 0u) {
                op_flags |= MOE_CPU_DOORBELL_FLAG_HAS_L3_LANE;
            }

            if (fault) {
                page->gpu_overflows   = page->gpu_overflows + 1u;
                page->status          = fault_code;
                page->fallback_needed = has_l3_lane ? MOE_FB_HOST_RESCUE : MOE_FB_GPU_COLD;
                __threadfence_system();
                moe_cpu_dev_store_release_sys(&page->failed_flag, 1u);
                __threadfence_system();
                page->n_jobs    = 0u;
                page->job_begin = 0u;
                page->job_count = 0u;
            } else {
                s_n_jobs   = nj;
                s_n_uniq_x = nux;
                s_op_flags = op_flags;
            }
        }
    }
    __syncthreads();

    const uint32_t nj = s_n_jobs;
    if (nj == 0u) {
        if (threadIdx.x == 0) {
            page->n_jobs = 0u;
            __threadfence_system();
        }
        return;
    }

    // Copy job descriptors into mapped page.
    if (threadIdx.x < nj) {
        page->jobs[threadIdx.x] = s_jobs[threadIdx.x];
    }

    // Coalesced 32-bit copy of unique Q8_1 rows into mapped x_buf (x_row_bytes is a multiple of 36 B = 9 u32).
    const uint32_t words_per_row = x_row_bytes >> 2;
    const uint32_t nux           = s_n_uniq_x;
    for (uint32_t u = 0u; u < nux; ++u) {
        const uint32_t * src_w = (const uint32_t *) (src1_q8_1 + s_x_src_off[u]);
        uint32_t *       dst_w = (uint32_t *) (page->x_buf + (size_t) u * x_row_bytes);
        for (uint32_t w = threadIdx.x; w < words_per_row; w += 256u) {
            dst_w[w] = src_w[w];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint32_t op_flags = s_op_flags;
        const bool     gpu_glu  = (op_flags & MOE_CPU_DOORBELL_FLAG_GPU_GLU) != 0u;
        const uint32_t floats_per_job = gpu_glu ? (2u * nrows_x) : nrows_x;
        const uint32_t wave0_count = gpu_glu
            ? moe_cpu_pool_gpu_glu_wave_range(nj, 0u, nrows_x).count
            : nj;
        const uint32_t next_seq = page->gpu_seq + 1u;
        page->gpu_seq      = next_seq;
        page->op_id        = op_id;
        page->n_jobs       = nj;
        page->job_begin    = 0u;
        page->job_count    = wave0_count;
        page->x_bytes      = nux * x_row_bytes;
        page->out_floats   = wave0_count * floats_per_job;
        page->n_tok        = n_tok;
        page->op_flags     = op_flags;
        page->cpu_err_code = MOE_CPU_ERR_OK;
        __threadfence_system();
        moe_cpu_dev_store_release_sys(&page->req_seq, next_seq);
    }
}

// 1-block wait-and-accumulate kernel (256 threads): waits on system-scope mapped done_seq with backoff
// and bounded timeout guard (never deadlocks or trips WDDM 2s TDR), then writes CPU-computed rows into
// dst slots that mul_mat_vec_q_moe masked to 0.0f (-1 ids), applying optional x_scale / x_bias.
// Checks abort_flag and failed_flag BEFORE done_seq so an aborted or faulted pass never copies
// uncomputed out_buf values into dst; on timeout, sets failed_flag = 1 (fail-closed).
__launch_bounds__(256, 1)
static __global__ void moe_cpu_pool_wait_acc_kernel(
        moe_cpu_doorbell_page * __restrict__ page,
        float * __restrict__                 dst,
        const float * __restrict__           x_bias,
        const float * __restrict__           x_scale,
        const uint32_t                       nrows_x,
        const uint32_t                       nchannels_dst,
        const uint32_t                       n_tok,
        const uint32_t                       stride_channel_dst,
        const uint32_t                       stride_col_dst,
        const moe_cpu_pool_fusion_args       fargs,
        const uint32_t                       max_spins,
        uint32_t * __restrict__              fb_flag_vram,
        const ggml_glu_op                    glu_op,
        const float                          glu_limit,
        const uint64_t                       wall_ticks_per_ms,
        const bool                           inject_timeout) {
    __shared__ moe_cpu_doorbell_job s_jobs[MOE_CPU_POOL_MAX_JOBS];
    __shared__ uint32_t             s_n_jobs;
    __shared__ uint32_t             s_ready;
    __shared__ uint32_t             s_next_ok;
    __shared__ uint32_t             s_all_ready;
    __shared__ uint32_t             s_op_flags;
    __shared__ uint32_t             s_wave_begin;
    __shared__ uint32_t             s_wave_count;

    if (threadIdx.x == 0) {
        const uint32_t nj = page->n_jobs;
        s_n_jobs     = nj;
        s_ready      = 0u;
        s_next_ok    = 0u;
        s_all_ready  = 0u;
        s_op_flags   = nj > 0u ? page->op_flags : 0u;
        s_wave_begin = nj > 0u ? page->job_begin : 0u;
        s_wave_count = nj > 0u ? page->job_count : 0u;
    }
    __syncthreads();

    const uint32_t nj = s_n_jobs;
    if (nj > 0u && threadIdx.x < nj) {
        s_jobs[threadIdx.x] = page->jobs[threadIdx.x];
    }
    __syncthreads();

    const bool gpu_glu     = (s_op_flags & MOE_CPU_DOORBELL_FLAG_GPU_GLU) != 0u;
    const bool has_l3_lane = (s_op_flags & MOE_CPU_DOORBELL_FLAG_HAS_L3_LANE) != 0u;

    if (nj > 0u) {
        for (;;) {
            if (threadIdx.x == 0) {
                s_ready = 0u;
                const uint32_t want_seq = page->gpu_seq;
                uint32_t       spins    = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
                const uint64_t dev_ticks_per_ms = wall_ticks_per_ms;
#else
                (void) wall_ticks_per_ms;
                const uint64_t dev_ticks_per_ms = 0ull;
#endif
                moe_cpu_v8_watchdog_state wd_st{};
                const moe_cpu_v8_watchdog_budgets wd_b = has_l3_lane
                    ? moe_cpu_v8_watchdog_make_budgets(dev_ticks_per_ms, inject_timeout, max_spins)
                    : moe_cpu_v8_watchdog_budgets{};
                const uint64_t wd_t0 = (has_l3_lane && wd_b.use_wall_clock) ? moe_cpu_dev_wall_clock64() : 0ull;
                if (has_l3_lane) {
                    const uint32_t hb0 = moe_cpu_dev_load_acquire_sys(&page->worker_heartbeat);
                    (void) moe_cpu_v8_watchdog_step_units(
                            wd_st, 0ull, hb0, MOE_CPU_ERR_OK, true,
                            wd_b.soft_units, wd_b.stall_units, wd_b.hard_units);
                }
                for (;;) {
                    if (moe_cpu_dev_load_acquire_sys(&page->abort_flag) != 0u ||
                        moe_cpu_dev_load_acquire_sys(&page->failed_flag) != 0u) {
                        break;
                    }
                    if (has_l3_lane && moe_cpu_dev_load_acquire_sys(&page->cpu_err_code) != MOE_CPU_ERR_OK) {
                        page->status = 7u;
                        __threadfence_system();
                        moe_cpu_dev_store_release_sys(&page->failed_flag, 1u);
                        __threadfence_system();
                        break;
                    }
                    const uint32_t done = moe_cpu_dev_load_acquire_sys(&page->done_seq);
                    if ((int32_t) (done - want_seq) >= 0) {
                        if (moe_cpu_dev_load_acquire_sys(&page->abort_flag) == 0u &&
                            moe_cpu_dev_load_acquire_sys(&page->failed_flag) == 0u &&
                            (!has_l3_lane || moe_cpu_dev_load_acquire_sys(&page->cpu_err_code) == MOE_CPU_ERR_OK)) {
                            s_ready = 1u;
                        }
                        break;
                    }
                    ++spins;
                    const uint64_t elapsed_wall_ticks = (has_l3_lane && wd_b.use_wall_clock)
                        ? (uint64_t) (moe_cpu_dev_wall_clock64() - wd_t0)
                        : 0ull;
                    const uint32_t hb_now = has_l3_lane
                        ? moe_cpu_dev_load_acquire_sys(&page->worker_heartbeat)
                        : 0u;
                    const moe_cpu_v8_watchdog_out wd_out = moe_cpu_v8_wait_check_step(
                            wd_st, wd_b, has_l3_lane, spins, max_spins,
                            elapsed_wall_ticks, hb_now, MOE_CPU_ERR_OK);
                    if (wd_out.verdict != MOE_V8_WD_CONTINUE) {
                        page->gpu_timeouts = page->gpu_timeouts + 1u;
                        page->status       = 6u;
                        __threadfence_system();
                        moe_cpu_dev_store_release_sys(&page->failed_flag, 1u);
                        __threadfence_system();
                        break;
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_s_sleep(16);
#elif !defined(GGML_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    __nanosleep(128);
#endif
                }
            }
            __syncthreads();

            if (s_ready == 0u) {
                break;
            }

            const uint32_t wb = s_wave_begin;
            const uint32_t we = wb + s_wave_count;
            for (uint32_t j = wb; j < we; ++j) {
                const moe_cpu_doorbell_job jb = s_jobs[j];
                const float scale = (x_scale != nullptr)
                    ? x_scale[(size_t) jb.channel_dst + (size_t) jb.token_idx * (size_t) nchannels_dst]
                    : 1.0f;
                float * drow = dst + (size_t) jb.channel_dst * (size_t) stride_channel_dst +
                                     (size_t) jb.token_idx   * (size_t) stride_col_dst;
                const float * srow = page->out_buf + jb.out_float_off;
                const float * grow = gpu_glu ? (srow + nrows_x) : nullptr;
                const int32_t raw_e = moe_cpu_dev_id_raw_expert(jb.expert_id);
                const size_t  bias_base = (size_t) raw_e * (size_t) stride_channel_dst;

                for (uint32_t r = threadIdx.x; r < nrows_x; r += 256u) {
                    float v = gpu_glu ? ggml_cuda_op_glu_single(glu_op, grow[r], srow[r], glu_limit) : srow[r];
                    if (x_scale != nullptr) {
                        v *= scale;
                    }
                    if (x_bias != nullptr) {
                        v += x_bias[bias_base + r];
                    }
                    drow[r] = v;
                }
            }
            // Barrier B: all threads finish reading page->out_buf, s_wave_*, and s_ready
            // before thread 0 publishes any subsequent wave or loops to clear s_ready.
            __syncthreads();

            if (!gpu_glu || we >= nj) {
                if (threadIdx.x == 0) {
                    s_all_ready = 1u;
                }
                break;
            }

            // Use dedicated s_next_ok (never written in the wait phase above) so slow waves
            // reading s_next_ok after Barrier C can never race with thread 0 clearing s_ready
            // at the top of the next iteration (next write to s_next_ok is separated by Barrier A & B).
            if (threadIdx.x == 0) {
                const moe_cpu_gpu_glu_wave_range nxt = moe_cpu_pool_gpu_glu_wave_range(nj, we, nrows_x);
                if (nxt.count == 0u) {
                    page->status = 4u;
                    __threadfence_system();
                    moe_cpu_dev_store_release_sys(&page->failed_flag, 1u);
                    __threadfence_system();
                    s_next_ok = 0u;
                } else if (moe_cpu_dev_load_acquire_sys(&page->abort_flag) != 0u ||
                           moe_cpu_dev_load_acquire_sys(&page->failed_flag) != 0u) {
                    s_next_ok = 0u;
                } else {
                    s_wave_begin     = nxt.begin;
                    s_wave_count     = nxt.count;
                    const uint32_t next_seq = page->gpu_seq + 1u;
                    page->gpu_seq    = next_seq;
                    page->job_begin  = nxt.begin;
                    page->job_count  = nxt.count;
                    page->out_floats = nxt.count * (2u * nrows_x);
                    __threadfence_system();
                    moe_cpu_dev_store_release_sys(&page->req_seq, next_seq);
                    s_next_ok = 1u;
                }
            }
            __syncthreads();

            if (s_next_ok == 0u) {
                break;
            }
        }
    }

    if (threadIdx.x == 0) {
        // wip/moe-cpu-overlap B2: latch/clear the per-op GPU true fallback flag and count each op that
        // actually executed the fallback path. abort_flag cancels everything (teardown); healthy
        // s_all_ready clears; timeout / host invalid request / publish fault or overflow (even n_jobs == 0)
        // latches fallback_needed = 1 so the conditional fallback launch recomputes delegated rows.
        // For n_jobs == 0 with failed_flag, publish_kernel's fallback_needed word decides (P2-1): an op
        // with zero delegated lanes in a faulted graph keeps 0 (no fallback launch, no counter bump).
        // Mirrors moe_cpu_fallback_wait_decide() in moe-cpu-pool-plan.h.
        const uint32_t abort_now  = moe_cpu_dev_load_acquire_sys(&page->abort_flag);
        const uint32_t failed_now = moe_cpu_dev_load_acquire_sys(&page->failed_flag);
        const uint32_t pub_fb     = moe_cpu_dev_load_acquire_sys(&page->fallback_needed);
        bool fb_need = (abort_now == 0u) && (s_all_ready == 0u) && (nj > 0u);
        if (!fb_need && abort_now == 0u && s_all_ready == 0u && failed_now != 0u) {
            fb_need = (pub_fb != MOE_FB_NONE);
        }
        const uint32_t fb_val = fb_need
            ? ((has_l3_lane || pub_fb == MOE_FB_HOST_RESCUE) ? MOE_FB_HOST_RESCUE : MOE_FB_GPU_COLD)
            : MOE_FB_NONE;
        if (s_all_ready != 0u) {
            page->fallback_needed = MOE_FB_NONE;
            __threadfence_system();
        } else if (fb_need) {
            page->gpu_fallbacks = page->gpu_fallbacks + 1u;
            __threadfence_system();
            moe_cpu_dev_store_release_sys(&page->fallback_needed, fb_val);
        } else {
            page->fallback_needed = MOE_FB_NONE;
            __threadfence_system();
        }
        // B2 R2 (P3-1) + v8: single 4-byte write to the device-local VRAM flag word (0=NONE, 1=GPU_COLD, 2=HOST_RESCUE).
        if (fb_flag_vram != nullptr) {
            *fb_flag_vram = fb_val;
        }
    }
    __syncthreads();

    if (nj == 0u || s_all_ready == 0u) {
        return;
    }

    // 1-token fused GLU -> Q8_1 quantization for CPU-delegated lanes.
    if (fargs.glu_q8 != nullptr && n_tok == 1u && (nrows_x % QK8_1) == 0u) {
        __syncthreads();
        const uint32_t n_groups = nrows_x / QK8_1;
        const uint32_t warp_id  = threadIdx.x >> 5;
        const uint32_t lane_id  = threadIdx.x & 31u;
        block_q8_1 *   glu_q8   = (block_q8_1 *) fargs.glu_q8;

        for (uint32_t j = 0u; j < nj; ++j) {
            const uint32_t ch    = s_jobs[j].channel_dst;
            const float *  drow  = dst + (size_t) ch * (size_t) stride_channel_dst;
            block_q8_1 *   ybase = glu_q8 + (size_t) ch * (size_t) fargs.glu_q8_stride_channel;

            for (uint32_t g = warp_id; g < n_groups; g += 8u) {
                const float  xi   = drow[g * QK8_1 + lane_id];
                float        amax = fabsf(xi);
                amax              = warp_reduce_max<QK8_1>(amax);
                const float  d    = amax / 127.0f;
                const int8_t q    = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
                const float  sum  = d * warp_reduce_sum<QK8_1, true>((int) q);
                block_q8_1 * y    = ybase + g;
                y->qs[lane_id]    = q;
                if (lane_id == 0u) {
                    y->ds = make_half2(d, sum);
                }
            }
            if (fargs.glu_q8_stride_channel > n_groups) {
                char * pad0 = (char *) (ybase + n_groups);
                char * pad1 = (char *) (ybase + fargs.glu_q8_stride_channel);
                for (char * p = pad0 + threadIdx.x; p < pad1; p += 256u) {
                    *p = 0;
                }
            }
        }
    }

    // 1-token MoE down + weighted reduction recompute over all experts now that CPU rows are in dst.
    if (fargs.red_dst != nullptr && n_tok == 1u && nchannels_dst > 0u) {
        __syncthreads();
        const float   s0       = fargs.red_scale != nullptr ? fargs.red_scale[0] : 1.0f;
        const float * ws_e     = fargs.red_wscale;
        const bool    ws_by_id = fargs.red_wscale_per_expert;
        auto wscale_at = [&](uint32_t e) -> float {
            if (ws_e == nullptr) {
                return 1.0f;
            }
            if (!ws_by_id) {
                return ws_e[0];
            }
            const int32_t id = fargs.red_ids[(size_t) e * (size_t) fargs.red_ids_stride];
            return id >= 0 ? ws_e[id] : 1.0f;
        };

        for (uint32_t r = threadIdx.x; r < nrows_x; r += 256u) {
            if (!fargs.red_contract) {
#pragma clang fp contract(off)
                float sum = ((dst[r] * wscale_at(0u)) * s0) * fargs.red_w[0];
                for (uint32_t e = 1u; e < nchannels_dst; ++e) {
                    const float s = fargs.red_scale != nullptr ? fargs.red_scale[e] : 1.0f;
                    sum += ((dst[(size_t) e * (size_t) stride_channel_dst + r] * wscale_at(e)) * s) * fargs.red_w[e];
                }
                fargs.red_dst[r] = sum;
            } else {
                float sum = ((dst[r] * wscale_at(0u)) * s0) * fargs.red_w[0];
                for (uint32_t e = 1u; e < nchannels_dst; ++e) {
                    const float s = fargs.red_scale != nullptr ? fargs.red_scale[e] : 1.0f;
                    sum += ((dst[(size_t) e * (size_t) stride_channel_dst + r] * wscale_at(e)) * s) * fargs.red_w[e];
                }
                fargs.red_dst[r] = sum;
            }
        }
    }
}

// wip/moe-cpu-overlap B2: 1-block conditional MoE down + weighted-reduction recompute for the
// GPU true fallback path (red_dst fusion, 1 token). Reads *fallback_flag first: healthy passes
// (flag == 0) return immediately; when fallback_needed == 1 it re-sums dst over all channels into
// red_dst using the exact same expression/order as wait_acc_kernel's red_dst block.
__launch_bounds__(256, 1)
static __global__ void moe_cpu_pool_fallback_red_dst_kernel(
        const uint32_t * __restrict__ fallback_flag,
        float * __restrict__          red_dst,
        const float * __restrict__    dst,
        const float * __restrict__    red_w,
        const float * __restrict__    red_scale,
        const float * __restrict__    red_wscale,
        const int32_t * __restrict__  red_ids,
        const uint32_t                red_ids_stride,
        const uint32_t                red_wscale_per_expert,
        const uint32_t                red_contract,
        const uint32_t                nrows_x,
        const uint32_t                nchannels_dst,
        const uint32_t                stride_channel_dst) {
    // B2 R2 (P3-1): single cached VRAM load by thread 0 + shared broadcast (zero PCIe traffic,
    // zero system-scope atomics; same-stream ordering after wait_acc_kernel guarantees coherence).
    __shared__ uint32_t s_fb_flag;
    if (threadIdx.x == 0) {
        s_fb_flag = *fallback_flag;
    }
    __syncthreads();
    if (s_fb_flag != MOE_FB_GPU_COLD) {
        return;
    }
    const float   s0       = red_scale != nullptr ? red_scale[0] : 1.0f;
    const float * ws_e     = red_wscale;
    const bool    ws_by_id = red_wscale_per_expert != 0u;
    auto wscale_at = [&](uint32_t e) -> float {
        if (ws_e == nullptr) {
            return 1.0f;
        }
        if (!ws_by_id) {
            return ws_e[0];
        }
        const int32_t id = red_ids[(size_t) e * (size_t) red_ids_stride];
        return id >= 0 ? ws_e[id] : 1.0f;
    };

    for (uint32_t r = threadIdx.x; r < nrows_x; r += 256u) {
        if (red_contract == 0u) {
#pragma clang fp contract(off)
            float sum = ((dst[r] * wscale_at(0u)) * s0) * red_w[0];
            for (uint32_t e = 1u; e < nchannels_dst; ++e) {
                const float s = red_scale != nullptr ? red_scale[e] : 1.0f;
                sum += ((dst[(size_t) e * (size_t) stride_channel_dst + r] * wscale_at(e)) * s) * red_w[e];
            }
            red_dst[r] = sum;
        } else {
            float sum = ((dst[r] * wscale_at(0u)) * s0) * red_w[0];
            for (uint32_t e = 1u; e < nchannels_dst; ++e) {
                const float s = red_scale != nullptr ? red_scale[e] : 1.0f;
                sum += ((dst[(size_t) e * (size_t) stride_channel_dst + r] * wscale_at(e)) * s) * red_w[e];
            }
            red_dst[r] = sum;
        }
    }
}

// =================================================================================================
// Host-Side Per-Device Dispatcher, Shared Worker Pool, Registration & Teardown
// =================================================================================================

namespace {

static inline moe_cpu_glu_op map_ggml_glu(ggml_glu_op op) noexcept {
    switch (op) {
        case GGML_GLU_OP_REGLU:        return MOE_CPU_GLU_REGLU;
        case GGML_GLU_OP_GEGLU:        return MOE_CPU_GLU_GEGLU;
        case GGML_GLU_OP_SWIGLU:       return MOE_CPU_GLU_SWIGLU;
        case GGML_GLU_OP_SWIGLU_OAI:   return MOE_CPU_GLU_SWIGLU_OAI;
        case GGML_GLU_OP_SWIGLU_CLAMP: return MOE_CPU_GLU_SWIGLU_CLAMP;
        default:                       return MOE_CPU_GLU_NONE;
    }
}

static inline void host_cpu_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

static inline void wddm_flush_stream(cudaStream_t s) noexcept {
#if defined(_WIN32) && defined(GGML_USE_HIP)
    ggml_cuda_win32_flush_active_comm(/*sync=*/1);
#endif
#if defined(GGML_USE_HIP)
    const hipError_t err = hipStreamQuery(s);
    if (err != hipSuccess && err != hipErrorNotReady) {
        (void) hipGetLastError();
    }
#else
    const cudaError_t err = cudaStreamQuery(s);
    if (err != cudaSuccess && err != cudaErrorNotReady) {
        (void) cudaGetLastError();
    }
#endif
}

static inline bool stream_is_capturing(cudaStream_t s) noexcept {
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    const hipError_t err = hipStreamIsCapturing(s, &st);
    if (err != hipSuccess) {
        (void) hipGetLastError();
        return true;  // fail-closed: never issue hipStreamQuery if capture status is unknown
    }
    return st != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(s, &st);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail-closed: never issue cudaStreamQuery if capture status is unknown
    }
    return st != cudaStreamCaptureStatusNone;
#endif
}

struct moe_cpu_op_desc {
    const void *   up_arena             = nullptr;
    const void *   gate_arena           = nullptr;
    const void *   up_host              = nullptr;
    const void *   gate_host            = nullptr;
    const void *   up_pool_base         = nullptr;
    const void *   gate_pool_base       = nullptr;
    size_t         up_host_bytes        = 0;
    size_t         up_pool_host_bytes   = 0;
    size_t         up_src_off           = 0;
    size_t         up_row_stride        = 0;
    size_t         gate_host_bytes      = 0;
    size_t         gate_pool_host_bytes = 0;
    size_t         gate_src_off         = 0;
    size_t         gate_row_stride      = 0;
    int            up_n_experts         = 0;
    int            up_pool_slots        = 0;
    int            gate_n_experts       = 0;
    int            gate_pool_slots      = 0;
    moe_cpu_qtype  qtype                = MOE_CPU_QTYPE_UNSUPPORTED;
    int            ncols_x              = 0;
    int            nrows_x              = 0;
    moe_cpu_glu_op glu_op               = MOE_CPU_GLU_NONE;
    float          glu_limit            = 0.0f;
    bool               is_glu               = false;
    bool               require_gpu_glu      = false;
    moe_cpu_coop_route coop_route           = MOE_CPU_COOP_ROUTE_GENERIC_CPU;
    moe_cpu_q4k_order  q4k_order            = MOE_CPU_Q4K_ORDER_DEFAULT;
    moe_cpu_iq_order   iq_order             = MOE_CPU_IQ_ORDER_DEFAULT;
    moe_cpu_q6k_order  q6k_order            = MOE_CPU_Q6K_ORDER_DEFAULT;
    moe_cpu_q80_order  q80_order            = MOE_CPU_Q80_ORDER_DEFAULT;
    moe_cpu_pool_slot_fence up_pool_fence{};
    moe_cpu_pool_slot_fence gate_pool_fence{};
    // v8 L3 In-Place + Compute-Overlap Async Promotion descriptor fields.
    bool                               up_l3_eligible          = false;
    bool                               gate_l3_eligible        = false;
    int                                up_n_slices             = 1;
    int                                gate_n_slices           = 1;
    void *                             up_l3_promote_ctx       = nullptr;
    moe_cpu_pool_l3_promote_reserve_fn up_l3_promote_reserve   = nullptr;
    moe_cpu_pool_l3_promote_finish_fn  up_l3_promote_finish    = nullptr;
    void *                             gate_l3_promote_ctx     = nullptr;
    moe_cpu_pool_l3_promote_reserve_fn gate_l3_promote_reserve = nullptr;
    moe_cpu_pool_l3_promote_finish_fn  gate_l3_promote_finish  = nullptr;
};

static constexpr int kMaxStreamSlots = 4;

// wip/moe-cpu-overlap B3: per-stream private doorbell slot page state. Stream-key binding lives
// in `moe_cpu_pool_stream_slot_table` (moe-cpu-pool-plan.h) with an explicit `bound` flag so
// `stream == nullptr` (CUDA default stream) never collides with or steals an unbound slot.
struct moe_cpu_stream_slot {
    ggml_host_alloc_t                      page_alloc    = nullptr;
    moe_cpu_doorbell_page *                page_host     = nullptr;
    moe_cpu_doorbell_page *                page_dev      = nullptr;
    std::atomic<moe_cpu_doorbell_page *>   page_host_atomic{nullptr};
    std::atomic<moe_cpu_doorbell_page *>   page_dev_atomic{nullptr};
    std::atomic<bool>                      faulted{false};
    uint32_t                               last_seen_seq = 0u;     // dispatcher-thread only
};

struct moe_cpu_dev_state {
    std::mutex              mu;
    std::condition_variable wake_cv;
    std::thread             dispatcher;

    moe_cpu_pool_stream_slot_table<kMaxStreamSlots> slot_table;
    moe_cpu_stream_slot                    slots[kMaxStreamSlots];
    std::atomic<int>                       n_stream_slots{0};

    std::atomic<bool>       active{false};
    std::atomic<bool>       oracle_active{false};
    std::atomic<bool>       oracle_steady_dma_only{false};
    std::atomic<bool>       oracle_settled_dma_only{false};
    std::atomic<bool>       oracle_settled_fast_eligible{false};
    std::atomic<uint32_t>   settled_pass_skip_mask{15u};
    std::atomic<uint32_t>   settled_pass_skip_ctr{0u};
    std::atomic<int64_t>    settled_skipped_passes{0};
    std::atomic<bool>       oracle_enter_dma_pending{false};
    std::atomic<uint32_t>   oracle_enter_dma_peer_mask{0u};
    uint64_t                oracle_enter_dma_epoch{0u};
    uint64_t                oracle_enter_dma_round{0u};
    uint32_t                oracle_enter_dma_peer_live_mask{0u};
    int64_t                 oracle_enter_dma_hb_age_us{0};
    int64_t                 oracle_enter_dma_max_peer_hb_age_us{-1};
    uint32_t                oracle_enter_dma_reg_mask{0u};
    uint32_t                oracle_enter_dma_members_mask{0u};
    uint32_t                oracle_enter_dma_evicted_mask{0u};
    int                     oracle_enter_dma_ntok{0};
    const char *            oracle_enter_dma_reason{"none"};
    const char *            oracle_enter_dma_abort_source{"none"};
    std::atomic<bool>       dormant_pending{false};
    std::atomic<bool>       standdown_pending{false};
    std::atomic<bool>       dormant_logged{false};
    std::atomic<bool>       fault_logged{false};
    std::atomic<bool>       inject_fired{false};
    std::atomic<bool>       dispatcher_stop{false};
    std::atomic<bool>       dispatcher_started{false};
    std::atomic<bool>       dispatcher_sleeping{false};
    std::atomic<int>        active_passes{0};
    std::atomic<int64_t>    hot_until_ns{0};
    std::atomic<uint64_t>   wake_epoch{0};
    std::atomic<uint32_t>   live_pcie_q16_shadow{65536u};
    // wip/moe-cpu-overlap B2 R2 (P3-1): per-device 16-byte device-local VRAM array of per-stream
    // fallback flags (kMaxStreamSlots * uint32_t), allocated zeroed at arming and freed after GPU
    // sync in release_and_teardown_device. Never touched over PCIe by device kernels.
    uint32_t *              fb_flags_vram = nullptr;

    moe_cpu_pool_calibrator        calibrator;
    moe_cpu_pool_wallstep_oracle   oracle;

    std::vector<moe_cpu_op_desc> ops;

    // Per-device census counters (all reset in moe_cpu_pool_forget_all)
    std::atomic<int64_t>    stat_batches{0};
    std::atomic<int64_t>    stat_jobs{0};
    std::atomic<int64_t>    stat_bytes{0};
    std::atomic<int64_t>    stat_us{0};
    std::atomic<int64_t>    stat_pcie_updates{0};
    std::atomic<int64_t>    stat_gpu_timeouts{0};
    std::atomic<int64_t>    stat_gpu_overflows{0};
    std::atomic<int64_t>    stat_gpu_fallbacks{0};
    std::atomic<int64_t>    stat_dirty_fallbacks{0};
    std::atomic<int64_t>    stat_route_hits{0};
    std::atomic<int64_t>    stat_route_accesses{0};
    std::atomic<int64_t>    recent_route_hits{0};
    std::atomic<int64_t>    recent_route_accesses{0};
    std::atomic<int32_t>    last_recent_hit_rate_bps{-1};
    std::atomic<int64_t>    stat_l2_reads{0};
    std::atomic<int64_t>    stat_host_reads{0};
    std::atomic<int64_t>    stat_l2_fence_fallbacks{0};
    std::atomic<int64_t>    stat_graph_invalidations{0};

    // v7-pregate passive cold-traffic telemetry, dynamic idle-core budget, and lazy bench state.
    std::atomic<bool>       pregate_configured{false};
    std::atomic<bool>       pregate_dormant{false};
    std::atomic<bool>       pregate_busy_logged{false};
    std::atomic<int>        pregate_total_cores{0};
    std::atomic<int>        pregate_configured_threads{0};
    std::atomic<int>        pregate_n_ovf_tables{0};
    std::atomic<int>        pregate_max_decode_rows{4};
    std::atomic<int64_t>    pregate_l1_slots{0};
    std::atomic<int64_t>    pregate_l2_cap{0};
    std::atomic<int64_t>    pregate_total_experts{0};
    std::atomic<int64_t>    pregate_obs_calls{0};
    std::atomic<int64_t>    stat_route_l3_misses{0};
    std::atomic<int64_t>    stat_l2_miss_bytes{0};
    std::atomic<int64_t>    stat_l3_miss_bytes{0};
    std::atomic<int64_t>    recent_l2_miss_bytes{0};
    std::atomic<int64_t>    recent_l3_miss_bytes{0};
    std::atomic<int64_t>    recent_pregate_obs_calls{0};
    std::atomic<int64_t>    last_l2_milli_mib_per_tok{-1};
    std::atomic<int64_t>    last_l3_milli_mib_per_tok{-1};
    std::atomic<uint64_t>   last_seen_ext_cpu_seq{0u};
    std::atomic<int32_t>    last_ext_cpu_busy_bps{0};
    std::atomic<int>        last_avail_idle_cores{0};
    std::atomic<int>        last_active_threads{0};
    std::atomic<int64_t>    last_pregate_l2_excess_milli{0};
    std::atomic<int64_t>    last_pregate_l3_excess_milli{0};
    std::atomic<int64_t>    stat_pregate_admits{0};
    std::atomic<int64_t>    stat_pregate_cpu_bench_calls{0};
    std::atomic<int64_t>    stat_no_idle_cores_yields{0};
    std::atomic<int>        pregate_last_tier{(int) MOE_CPU_PREGATE_TIER_NONE};
    // Saved lazy cpu_bench() configuration (guarded by st.mu).
    bool                          pregate_bench_pending    = false;
    moe_cpu_pool_activation_input pregate_saved_in{};
    int                           pregate_saved_ncols_x    = 0;
    int                           pregate_saved_nrows_x    = 0;
    size_t                        pregate_saved_row_stride = 0;
    int                           pregate_saved_lockstep   = 1;
    double                        pregate_saved_link_gbs   = 0.0;

    // v8 L3 In-Place & Compute-Overlap Async Promotion state + telemetry (all reset in teardown).
    ggml_host_alloc_t       fb_flags_host_alloc = nullptr;
    uint32_t *              fb_flags_host       = nullptr; // lazy 16B pinned host mirror for async 4B D2H
    std::atomic<uint64_t>   wall_ticks_per_ms{0u};
    std::atomic<bool>       wall_ticks_queried{false};
    std::atomic<bool>       v8_l3_fault_latch{false};
    std::atomic<uint64_t>   v8_tok_seq{0u};
    std::atomic<int64_t>    stat_l3_inplace_jobs{0};
    std::atomic<int64_t>    stat_l3_promote_ok{0};
    std::atomic<int64_t>    stat_l3_promote_skip_1hit{0};
    std::atomic<int64_t>    stat_l3_promote_skip_bw{0};
    std::atomic<int64_t>    stat_l3_host_rescues{0};
};

// Immortal singletons avoid running std::thread::~thread() / join() under the Windows DLL
// loader lock on abnormal process exit; normal teardown (moe_cache_forget_all -> moe_cpu_pool_forget_all)
// joins all threads and frees all mapped doorbell pages cleanly.
static moe_cpu_dev_state * g_devs_ptr() {
    static moe_cpu_dev_state * p = new moe_cpu_dev_state[GGML_CUDA_MAX_DEVICES];
    return p;
}

static moe_cpu_worker_pool & g_worker_pool_ref() {
    static moe_cpu_worker_pool * p = new moe_cpu_worker_pool();
    return *p;
}

static std::atomic<int> g_active_dev_count{0};
static std::atomic<int> g_configuring_devs{0};
static std::mutex       g_init_mu;
static std::mutex       g_bench_exec_mu; // Leaf lock serializing lazy cpu_bench() outside st.mu/g_cohort_mu.
static std::mutex       g_ext_cpu_mu;    // Leaf lock for ~500 ms OS external CPU sampler.

static bool all_devices_settled_dma_or_inactive() noexcept {
    if (g_configuring_devs.load(std::memory_order_seq_cst) > 0) {
        return false;
    }
    moe_cpu_dev_state * devs = g_devs_ptr();
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        if (!devs[d].active.load(std::memory_order_acquire)) {
            continue;
        }
        if (!devs[d].oracle_settled_dma_only.load(std::memory_order_acquire) ||
            devs[d].live_pcie_q16_shadow.load(std::memory_order_acquire) < 65536u ||
            devs[d].oracle_enter_dma_pending.load(std::memory_order_acquire)) {
            return false;
        }
    }
    return true;
}

// Safely release idle shared worker-pool threads outside all device/cohort locks when
// every active device has settled into STEADY_DMA_ONLY (lazy restart on next run_batch).
static void try_release_idle_worker_pool() noexcept {
    if (!g_worker_pool_ref().is_started()) {
        return;
    }
    if (!all_devices_settled_dma_or_inactive()) {
        return;
    }
    (void) g_worker_pool_ref().release_idle_workers([]() noexcept {
        return all_devices_settled_dma_or_inactive();
    });
}
static bool             g_atexit_registered = false;
static std::mutex       g_cohort_mu;
static moe_cpu_pool_cohort_coordinator<GGML_CUDA_MAX_DEVICES> g_cohort_coord;

static constexpr int64_t kHotWindowMs = 50;

struct cpu_oracle_bench_cache_entry {
    moe_cpu_bench_cache_key key{};
    double                  gbs = 0.0;
};
static std::vector<cpu_oracle_bench_cache_entry> & g_bench_cache_ref() {
    static std::vector<cpu_oracle_bench_cache_entry> * p = new std::vector<cpu_oracle_bench_cache_entry>();
    return *p;
}

// Local drift guard against common.cuh AMD CC constants (zero edits to global GPU headers).
#if defined(GGML_USE_HIP)
static_assert(MOE_CPU_AMD_CC_OFFSET  == GGML_CUDA_CC_OFFSET_AMD, "AMD CC offset drift vs common.cuh");
static_assert(MOE_CPU_AMD_CC_GFX1200 == GGML_CUDA_CC_RDNA4,      "RDNA4 CC base drift vs common.cuh");
#endif

#if defined(GGML_USE_HIP)
// Query concrete gcnArchName directly for the target physical device (zero edits to
// ggml_cuda_device_info ABI or global cc semantics). Cached lock-free per (dev, physical_dev).
static inline moe_cpu_amd_exact_arch moe_cpu_pool_query_amd_exact_arch_cached(
        int dev, int physical_dev) noexcept {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES || physical_dev < 0) {
        return MOE_CPU_AMD_EXACT_ARCH_UNKNOWN;
    }
    static std::atomic<uint32_t> s_cache[GGML_CUDA_MAX_DEVICES]{};
    const bool cacheable = (physical_dev <= 0x007FFFFF);
    if (cacheable) {
        const uint32_t entry = s_cache[dev].load(std::memory_order_acquire);
        if ((entry & 0x80000000u) != 0u &&
            ((entry >> 8) & 0x007FFFFFu) == (uint32_t) physical_dev) {
            return (moe_cpu_amd_exact_arch) (entry & 0xFFu);
        }
    }
    cudaDeviceProp prop{};
    moe_cpu_amd_exact_arch exact = MOE_CPU_AMD_EXACT_ARCH_UNKNOWN;
    if (cudaGetDeviceProperties(&prop, physical_dev) == cudaSuccess) {
        prop.gcnArchName[sizeof(prop.gcnArchName) - 1] = '\0';
        exact = moe_cpu_parse_amd_exact_arch(prop.gcnArchName);
    } else {
        (void) cudaGetLastError();
        exact = MOE_CPU_AMD_EXACT_ARCH_UNKNOWN;
    }
    if (cacheable) {
        const uint32_t packed = 0x80000000u |
                                (((uint32_t) physical_dev & 0x007FFFFFu) << 8) |
                                ((uint32_t) exact & 0xFFu);
        s_cache[dev].store(packed, std::memory_order_release);
    }
    return exact;
}
#endif

static inline moe_cpu_device_route_caps moe_cpu_pool_device_route_caps_for_device(int dev) noexcept {
    moe_cpu_device_route_caps caps{};
#if defined(GGML_USE_HIP)
    caps.is_hip = true;
#if defined(GGML_HIP_RDNA4_Q4K_MOE_VDR4)
    caps.has_rdna4_q4k_moe_vdr4 = true;
#endif
#if defined(GGML_HIP_WARP_REDUCE_UPSTREAM)
    caps.has_warp_reduce_upstr = true;
#endif
#if defined(GGML_HIP_NO_DPP_XOR)
    caps.has_no_dpp_xor = true;
#endif
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
        const auto & cuda_info = ggml_cuda_info();
        if (dev < cuda_info.device_count) {
            const auto & info = cuda_info.devices[dev];
            caps.cc         = info.cc;
            caps.warp_size  = info.warp_size;
            caps.exact_arch = moe_cpu_pool_query_amd_exact_arch_cached(dev, info.physical_device);
        }
    }
#else
    (void) dev;
#endif
    return caps;
}

// Single source of truth for per-device, per-task cooperative RDNA4 route selection.
// Uses bounded gfx1200/gfx1201 allowlist (never unbounded GGML_CUDA_CC_IS_RDNA4).
static inline moe_cpu_task_route moe_cpu_pool_task_route_for_device(int dev, moe_cpu_qtype qtype) noexcept {
    return moe_cpu_pool_select_task_route(moe_cpu_pool_device_route_caps_for_device(dev), qtype);
}

static inline moe_cpu_q4k_order moe_cpu_pool_q4k_order_for_device(int dev) noexcept {
    return moe_cpu_pool_task_route_for_device(dev, MOE_CPU_QTYPE_Q4_K).q4k_order;
}

static inline moe_cpu_iq_order moe_cpu_pool_iq_order_for_device(int dev) noexcept {
    return moe_cpu_pool_task_route_for_device(dev, MOE_CPU_QTYPE_IQ3_S).iq_order;
}

static inline bool moe_cpu_pool_glu_wants_gpu_act(ggml_glu_op op) noexcept {
    return moe_cpu_pool_glu_op_wants_gpu_act(map_ggml_glu(op));
}

static inline int64_t steady_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline void extend_hot_window(moe_cpu_dev_state & st, int64_t ms = kHotWindowMs) noexcept {
    const int64_t deadline = steady_now_ns() + ms * 1000000LL;
    int64_t cur = st.hot_until_ns.load(std::memory_order_relaxed);
    while (cur < deadline &&
           !st.hot_until_ns.compare_exchange_weak(
               cur, deadline, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

// Dekker seq_cst lock-free fast-path wakeup: eliminates both the lost-wakeup race on wake_cv
// and the 5 ms OS sleep jitter during active decode bursts.
static inline void notify_dispatcher_hot(moe_cpu_dev_state & st, int64_t hot_ms = kHotWindowMs) noexcept {
    extend_hot_window(st, hot_ms);
    st.wake_epoch.fetch_add(1u, std::memory_order_seq_cst);
    if (st.dispatcher_sleeping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(st.mu);
        st.wake_cv.notify_one();
    }
}

// wip/moe-cpu-overlap P2-2: serialize live_pcie_q16 broadcasts with slot fault latching. Caller
// holds st.mu (shared with fault_stream_slot's marking block), so a faulted slot can never be
// reverted below 65536u by a concurrent broadcast.
static inline void store_live_pcie_q16_locked(moe_cpu_dev_state & st, uint32_t q16) noexcept {
    const uint32_t clamped = q16 >= 65536u ? 65536u : q16;
    st.live_pcie_q16_shadow.store(clamped, std::memory_order_release);
    const int n = st.slot_table.n_slots;
    for (int si = 0; si < n; ++si) {
        if (st.slots[si].faulted.load(std::memory_order_acquire)) {
            continue;   // faulted slots stay locked at 65536u (DMA-only)
        }
        moe_cpu_doorbell_page * page = st.slots[si].page_host_atomic.load(std::memory_order_acquire);
        if (page != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            __atomic_store_n(&page->live_pcie_q16, clamped, __ATOMIC_RELEASE);
        }
    }
}

static inline void store_live_pcie_q16(moe_cpu_dev_state & st, uint32_t q16) noexcept {
    std::lock_guard<std::mutex> lk(st.mu);
    store_live_pcie_q16_locked(st, q16);
}

struct moe_cpu_graph_invalidation_diag {
    uint64_t     epoch              = 0u;
    uint64_t     round              = 0u;
    uint32_t     peer_live_mask     = 0u;
    int64_t      hb_age_us          = 0;
    int64_t      max_peer_hb_age_us = -1;
    uint32_t     reg_mask           = 0u;
    uint32_t     members_mask       = 0u;
    uint32_t     evicted_mask       = 0u;
    int          ntok               = 0;
    const char * reason             = "none";
    const char * abort_source       = "none";
};

// wip/moe-cpu-overlap B1: record a capture-relevant topology change and invalidate captured graphs
// so the next launch recaptures without stale publish/wait nodes or stale cpu_ids wiring.
static void invalidate_device_graph(moe_cpu_dev_state & st, int dev, const char * phase,
                                    const moe_cpu_graph_invalidation_diag * diag = nullptr) noexcept {
    st.stat_graph_invalidations.fetch_add(1, std::memory_order_relaxed);
    const int64_t total = st.stat_graph_invalidations.load(std::memory_order_relaxed);
    if (diag != nullptr) {
        GGML_LOG_INFO("moe_cpu_pool: dev %d graph invalidated (%s); graph_invalidations=%lld "
                      "epoch=%llu round=%llu peer_live_mask=0x%x hb_age_ms=%.3f reason=%s "
                      "max_peer_hb_age_ms=%.3f reg_mask=0x%x members_mask=0x%x evicted_mask=0x%x ntok=%d abort_src=%s\n",
                      dev, phase != nullptr ? phase : "topology_change", (long long) total,
                      (unsigned long long) diag->epoch,
                      (unsigned long long) diag->round,
                      (unsigned int) diag->peer_live_mask,
                      (double) diag->hb_age_us * 1e-3,
                      diag->reason != nullptr ? diag->reason : "none",
                      diag->max_peer_hb_age_us >= 0 ? (double) diag->max_peer_hb_age_us * 1e-3 : -1.0,
                      (unsigned int) diag->reg_mask,
                      (unsigned int) diag->members_mask,
                      (unsigned int) diag->evicted_mask,
                      diag->ntok,
                      diag->abort_source != nullptr ? diag->abort_source : "none");
    } else {
        GGML_LOG_INFO("moe_cpu_pool: dev %d graph invalidated (%s); graph_invalidations=%lld\n",
                      dev, phase != nullptr ? phase : "topology_change", (long long) total);
    }
    ggml_cuda_graph_mem_freed(dev);
}

// wip/moe-cpu-overlap B3: allocate a mapped < 64 KiB doorbell page into `st.slots[si]` under st.mu.
// Does not touch the stream-slot binding table or n_stream_slots (caller commits binding/count).
static bool alloc_stream_slot_page_locked(int dev, moe_cpu_dev_state & st, int si) {
    if (si < 0 || si >= kMaxStreamSlots) {
        return false;
    }
    int prev_dev = -1;
    const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    (void) cudaSetDevice(ggml_cuda_get_physical_device(dev));
    ggml_host_alloc_desc ddesc{};
    ddesc.scope     = GGML_HOST_ALLOC_SCOPE_DEVICE;
    ddesc.size      = sizeof(moe_cpu_doorbell_page);
    ddesc.alignment = 4096;
    ddesc.portable  = true;
    ddesc.mapped    = true;
    ddesc.tag       = "moe-doorbell";
    ggml_host_alloc_t halloc = ggml_host_alloc_new(&ddesc);
    if (halloc == nullptr) {
        (void) cudaGetLastError();
        if (had_dev) { (void) cudaSetDevice(prev_dev); }
        return false;
    }
    void * h = ggml_host_alloc_host_ptr(halloc);
    void * d = ggml_host_alloc_dev_ptr(halloc);
    std::memset(h, 0, sizeof(moe_cpu_doorbell_page));
    moe_cpu_doorbell_page * ph = (moe_cpu_doorbell_page *) h;
    moe_cpu_doorbell_page * pd = (moe_cpu_doorbell_page *) d;
    const uint32_t init_q16 = st.live_pcie_q16_shadow.load(std::memory_order_acquire);
    ph->dev_id        = (uint32_t) dev;
    ph->live_pcie_q16 = init_q16;
    moe_cpu_stream_slot & slot = st.slots[si];
    slot.page_alloc  = halloc;
    slot.page_host   = ph;
    slot.page_dev    = pd;
    slot.page_host_atomic.store(ph, std::memory_order_release);
    slot.page_dev_atomic.store(pd, std::memory_order_release);
    slot.faulted.store(false, std::memory_order_release);
    slot.last_seen_seq = 0u;
    if (had_dev) { (void) cudaSetDevice(prev_dev); }
    return true;
}

// Caller holds st.mu. Returns the slot index bound to `stream` via the pure binding table in
// moe-cpu-pool-plan.h (explicit `bound` flag: `nullptr` is a real stream key). Lazily allocates a
// new slot page up to kMaxStreamSlots; returns -1 on fail-soft overflow (> 4 streams) or OOM.
static int find_or_bind_stream_slot_locked(int dev, moe_cpu_dev_state & st, void * stream, bool allow_alloc) {
    int si = -1;
    bool need_alloc = false;
    st.slot_table.find_or_bind(stream, allow_alloc, si, need_alloc);
    if (si < 0) {
        return -1;   // fail-soft: > 4 concurrent streams run pure GPU (never steal a live slot)
    }
    if (need_alloc) {
        if (!alloc_stream_slot_page_locked(dev, st, si)) {
            return -1;
        }
        if (!st.slot_table.commit_alloc(si, stream)) {
            return -1;
        }
        st.n_stream_slots.store(st.slot_table.n_slots, std::memory_order_release);
    }
    return si;
}

// Caller holds st.mu. Returns a healthy (non-faulted) slot index for `stream`, or -1 if the stream
// overflowed the 4-slot pool or its own slot faulted (isolated per stream).
static int resolve_usable_stream_slot_locked(int dev, moe_cpu_dev_state & st, void * stream, bool allow_alloc) {
    const int si = find_or_bind_stream_slot_locked(dev, st, stream, allow_alloc);
    if (si < 0) {
        return -1;
    }
    if (st.slots[si].faulted.load(std::memory_order_acquire)) {
        return -1;
    }
    if (st.slots[si].page_dev_atomic.load(std::memory_order_acquire) == nullptr) {
        return -1;
    }
    return si;
}

static void deactivate_device_atomic(moe_cpu_dev_state & st, int dev) noexcept {
    st.hot_until_ns.store(0, std::memory_order_release);
    st.dormant_pending.store(false, std::memory_order_release);
    st.standdown_pending.store(false, std::memory_order_release);
    st.oracle_active.store(false, std::memory_order_release);
    st.oracle_steady_dma_only.store(false, std::memory_order_release);
    st.oracle_settled_dma_only.store(false, std::memory_order_release);
    st.oracle_settled_fast_eligible.store(false, std::memory_order_release);
    st.pregate_dormant.store(false, std::memory_order_release);
    st.settled_pass_skip_mask.store(15u, std::memory_order_relaxed);
    st.settled_pass_skip_ctr.store(0u, std::memory_order_relaxed);
    st.settled_skipped_passes.store(0, std::memory_order_relaxed);
    st.oracle_enter_dma_pending.store(false, std::memory_order_release);
    st.oracle_enter_dma_peer_mask.store(0u, std::memory_order_release);
    {
        std::lock_guard<std::mutex> clk(g_cohort_mu);
        g_cohort_coord.unregister_dev(dev);
    }
    store_live_pcie_q16(st, 65536u);
    if (st.active.exchange(false, std::memory_order_acq_rel)) {
        // Strictly 1-to-1 paired with `if (!st.active.exchange(true)) fetch_add(1)`;
        // never issue a separate store(0) clamp that could clobber a concurrent arm.
        g_active_dev_count.fetch_sub(1, std::memory_order_acq_rel);
        invalidate_device_graph(st, dev, "deactivate");
    }
}

// wip/moe-cpu-overlap B3/P2-2/P3-4: isolate ONE faulted stream slot without clobbering sibling
// streams. Fault latching + live_pcie_q16=65536u happen under st.mu (serialized against
// store_live_pcie_q16_locked), logs once per slot (never suppressed by another slot's fault),
// invalidates captured graphs, and deactivates the device only when no healthy slot remains.
// `only_if_failed_flag`: true when polling a GPU-written failed_flag (leaves non-faulted slots alone).
static void fault_stream_slot(moe_cpu_dev_state & st, int dev, int si, bool only_if_failed_flag = false) noexcept {
    if (si < 0 || si >= kMaxStreamSlots) {
        return;
    }
    bool     first    = false;
    bool     had_page = false;
    uint32_t st_status = 0u, st_to = 0u, st_ov = 0u;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        moe_cpu_stream_slot & slot = st.slots[si];
        if (slot.faulted.load(std::memory_order_acquire)) {
            return;
        }
        moe_cpu_doorbell_page * page = slot.page_host_atomic.load(std::memory_order_acquire);
        if (only_if_failed_flag) {
            if (page == nullptr || __atomic_load_n(&page->failed_flag, __ATOMIC_ACQUIRE) == 0u) {
                return;
            }
        } else if (page != nullptr) {
            __atomic_store_n(&page->failed_flag, 1u, __ATOMIC_RELEASE);
        }
        if (page != nullptr) {
            __atomic_store_n(&page->live_pcie_q16, 65536u, __ATOMIC_RELEASE);
            had_page  = true;
            st_status = page->status;
            st_to     = page->gpu_timeouts;
            st_ov     = page->gpu_overflows;
        }
        slot.faulted.store(true, std::memory_order_release);
        first = true;
    }
    if (!first) {
        return;
    }
    if (had_page) {
        GGML_LOG_ERROR("moe_cpu_pool: dev %d slot %d doorbell failed_flag=1 "
                       "(status=%u timeouts=%u overflows=%u); isolating faulty stream slot\n",
                       dev, si, st_status, st_to, st_ov);
    } else {
        GGML_LOG_ERROR("moe_cpu_pool: dev %d slot %d fault; isolating faulty stream slot\n", dev, si);
    }
    invalidate_device_graph(st, dev, "slot_fault");
    bool any_healthy = false;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        const int n = st.slot_table.n_slots;
        for (int i = 0; i < n; ++i) {
            if (!st.slots[i].faulted.load(std::memory_order_acquire)) {
                any_healthy = true;
                break;
            }
        }
    }
    if (!any_healthy && st.active.load(std::memory_order_acquire)) {
        deactivate_device_atomic(st, dev);
    }
}

// Returns true when the device has no healthy stream slot left (fully faulted / deactivated).
static bool check_device_faulted_atomic(moe_cpu_dev_state & st, int dev) noexcept {
    const int n = st.n_stream_slots.load(std::memory_order_acquire);
    if (n <= 0) {
        return false;
    }
    bool any_faulted = false;
    for (int si = 0; si < n; ++si) {
        if (st.slots[si].faulted.load(std::memory_order_acquire)) {
            any_faulted = true;
            continue;
        }
        moe_cpu_doorbell_page * page = st.slots[si].page_host_atomic.load(std::memory_order_acquire);
        if (page != nullptr && __atomic_load_n(&page->failed_flag, __ATOMIC_ACQUIRE) != 0u) {
            fault_stream_slot(st, dev, si, /*only_if_failed_flag=*/true);
            if (st.slots[si].faulted.load(std::memory_order_acquire)) {
                any_faulted = true;
            }
        }
    }
    if (!any_faulted) {
        return false;
    }
    bool any_healthy = false;
    for (int si = 0; si < n; ++si) {
        if (!st.slots[si].faulted.load(std::memory_order_acquire)) {
            any_healthy = true;
            break;
        }
    }
    if (!any_healthy) {
        if (st.active.load(std::memory_order_acquire)) {
            deactivate_device_atomic(st, dev);
        }
        return true;
    }
    return false;
}

#if defined(_WIN32)
// Windows DLL loader-lock-safe atexit handler: atomic flag flips ONLY (zero locks, zero thread
// joins, zero HIP/CUDA API calls).  Full thread join and cudaFreeHost run in moe_cpu_pool_forget_all().
static void win32_atexit_abort_only() noexcept {
    moe_cpu_dev_state * devs = g_devs_ptr();
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        moe_cpu_dev_state & st = devs[d];
        st.active.store(false, std::memory_order_release);
        st.hot_until_ns.store(0, std::memory_order_release);
        st.dispatcher_stop.store(true, std::memory_order_release);
        st.wake_epoch.fetch_add(1u, std::memory_order_release);
        const int n = st.n_stream_slots.load(std::memory_order_acquire);
        for (int si = 0; si < n; ++si) {
            moe_cpu_doorbell_page * page = st.slots[si].page_host_atomic.load(std::memory_order_acquire);
            if (page != nullptr) {
                __atomic_store_n(&page->live_pcie_q16, 65536u, __ATOMIC_RELEASE);
                __atomic_store_n(&page->abort_flag, 1u, __ATOMIC_RELEASE);
            }
        }
    }
    g_active_dev_count.store(0, std::memory_order_release);
}
#endif

static const moe_cpu_pool_config & get_env_config() {
    static const moe_cpu_pool_config cfg = []() {
        const unsigned hc = std::thread::hardware_concurrency();
        const int cores   = hc > 0u ? (int) hc : 1;
        moe_cpu_pool_config c = moe_cpu_pool_parse_config(
                std::getenv("MOE_CPU_MISS_POOL"),
                std::getenv("MOE_CPU_MISS_POOL_PCIE_FRAC"),
                std::getenv("MOE_CPU_MISS_POOL_THREADS"),
                std::getenv("MOE_CPU_MISS_POOL_MIN_COMMIT_MIB"),
                cores,
                std::getenv("MOE_CPU_MISS_POOL_L2_ONLY"),
                std::getenv("MOE_CPU_MISS_POOL_DEVREMAP"),
                std::getenv("MOE_CPU_MISS_POOL_INJECT_FAULT"));
        c.low_prio = moe_cpu_pool_parse_env_bool(std::getenv("MOE_CPU_POOL_LOW_PRIO"), true);
        c.pregate  = moe_cpu_pool_parse_pregate_config(
                std::getenv("MOE_CPU_PREGATE_DISABLE"),
                std::getenv("MOE_CPU_PREGATE_RESERVE_CORES"),
                std::getenv("MOE_CPU_PREGATE_MIN_IDLE_CORES"),
                std::getenv("MOE_CPU_PREGATE_L3_MIN_MIB_PER_TOK"),
                std::getenv("MOE_CPU_PREGATE_L3_MIN_CUM_MIB"),
                std::getenv("MOE_CPU_PREGATE_L3_MIN_GAIN"),
                std::getenv("MOE_CPU_PREGATE_L2_MIN_MIB_PER_TOK"),
                std::getenv("MOE_CPU_PREGATE_L2_MIN_CUM_MIB"),
                std::getenv("MOE_CPU_PREGATE_L2_MIN_GAIN"),
                std::getenv("MOE_CPU_PREGATE_L3_EXCESS_MIB"),
                std::getenv("MOE_CPU_PREGATE_L2_EXCESS_MIB"));
        c.pregate_disable = !c.pregate.enabled;
        moe_cpu_pool_parse_v8_config(
                c,
                std::getenv("MOE_CPU_V8_L3_INPLACE"),
                std::getenv("MOE_CPU_V8_PROMOTE"),
                std::getenv("MOE_V8_PROMOTE_MAX_GBPS"),
                std::getenv("MOE_V8_PROMOTE_MAX_EXPERTS_PER_TOK"),
                std::getenv("MOE_CPU_PREGATE_V8_L3_MIN_MIB_PER_TOK"),
                std::getenv("MOE_CPU_PREGATE_V8_L3_EXCESS_MIB"));
        // v8 Pregate synergy: when L3 in-place is enabled, lower default L3 pregate triggers
        // unless user explicitly overrode MOE_CPU_PREGATE_L3_MIN_MIB_PER_TOK / EXCESS_MIB.
        if (c.mode != MOE_CPU_POOL_OFF && c.v8_l3_inplace) {
            if (std::getenv("MOE_CPU_PREGATE_L3_MIN_MIB_PER_TOK") == nullptr) {
                c.pregate.l3_min_mib_per_tok = c.pregate_v8_l3_min_mib_per_tok;
            }
            if (std::getenv("MOE_CPU_PREGATE_L3_EXCESS_MIB") == nullptr) {
                c.pregate.l3_excess_trigger_mib = c.pregate_v8_l3_excess_mib;
            }
        }
        return c;
    }();
    return cfg;
}

// Lower the calling CPU-pool thread below normal priority so foreground/OS tasks always preempt it.
static void apply_low_priority_current_thread(bool enable) noexcept {
    if (!enable) {
        return;
    }
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    struct sched_param sp{};
    sp.sched_priority = 0;
    (void) sched_setscheduler(0, SCHED_BATCH, &sp);
    (void) setpriority(PRIO_PROCESS, 0, 10);
#endif
}

struct moe_cpu_ext_cpu_sampler_state {
    bool     initialized = false;
    int64_t  last_ns     = 0;
    uint64_t prev_idle   = 0u;
    uint64_t prev_kernel = 0u;
    uint64_t prev_user   = 0u;
    uint64_t prev_sys_busy  = 0u;
    uint64_t prev_sys_total = 0u;
    uint64_t prev_proc_busy = 0u;
};

#if defined(_WIN32)
static inline uint64_t moe_filetime_to_u64(const FILETIME & ft) noexcept {
    return (((uint64_t) ft.dwHighDateTime) << 32) | (uint64_t) ft.dwLowDateTime;
}
#endif

#if defined(__linux__)
static bool moe_read_linux_cpu_counters(uint64_t & sys_busy_out, uint64_t & sys_total_out, uint64_t & proc_busy_out) noexcept {
    FILE * fstat = std::fopen("/proc/stat", "r");
    if (fstat == nullptr) {
        return false;
    }
    char line[512];
    const bool got_sys = (std::fgets(line, (int) sizeof(line), fstat) != nullptr);
    (void) std::fclose(fstat);
    if (!got_sys || std::strncmp(line, "cpu ", 4) != 0) {
        return false;
    }
    unsigned long long u = 0, n = 0, s = 0, id = 0, io = 0, irq = 0, sirq = 0, st = 0;
    const int nscan = std::sscanf(line + 4, "%llu %llu %llu %llu %llu %llu %llu %llu",
                                  &u, &n, &s, &id, &io, &irq, &sirq, &st);
    if (nscan < 4) {
        return false;
    }
    const uint64_t busy  = (uint64_t) (u + n + s + irq + sirq + st);
    const uint64_t idle  = (uint64_t) (id + io);
    const uint64_t total = busy + idle;

    FILE * fproc = std::fopen("/proc/self/stat", "r");
    if (fproc == nullptr) {
        return false;
    }
    char pline[1024];
    const bool got_proc = (std::fgets(pline, (int) sizeof(pline), fproc) != nullptr);
    (void) std::fclose(fproc);
    if (!got_proc) {
        return false;
    }
    const char * rparen = std::strrchr(pline, ')');
    if (rparen == nullptr) {
        return false;
    }
    // Skip fields 3..13 (state..cmajflt = 11 tokens), then read field 14 (utime) and field 15 (stime).
    const char * p = rparen + 1;
    for (int f = 3; f <= 13; ++f) {
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        while (*p != '\0' && *p != ' ' && *p != '\t') {
            ++p;
        }
    }
    unsigned long long ut = 0, stm = 0;
    if (std::sscanf(p, "%llu %llu", &ut, &stm) < 2) {
        return false;
    }
    sys_busy_out  = busy;
    sys_total_out = total;
    proc_busy_out = (uint64_t) (ut + stm);
    return true;
}
#endif

// Cached ~500 ms OS external host CPU busy sampler (< 1 us on cached fast path).
// Increments monotonic sample_seq once per fresh OS sample so multi-GPU peers each observe
// every new 500 ms sample exactly once without starving sibling devices.
static double sample_host_ext_cpu_cached(int64_t now_ns, int64_t interval_ms, uint64_t * seq_out) noexcept {
    static std::atomic<int64_t>  g_last_ns{0};
    static std::atomic<int32_t>  g_cached_bps{0};
    static std::atomic<uint64_t> g_sample_seq{0u};
    static moe_cpu_ext_cpu_sampler_state g_state{};

    const int64_t cache_ns = (interval_ms > 0 ? interval_ms : 500) * 1000000LL;
    const int64_t prev_ns  = g_last_ns.load(std::memory_order_acquire);
    if (prev_ns > 0 && now_ns >= prev_ns && (now_ns - prev_ns) < cache_ns) {
        if (seq_out != nullptr) {
            *seq_out = g_sample_seq.load(std::memory_order_acquire);
        }
        return (double) g_cached_bps.load(std::memory_order_acquire) * 1e-4;
    }

    std::unique_lock<std::mutex> lk(g_ext_cpu_mu, std::try_to_lock);
    if (!lk.owns_lock()) {
        if (seq_out != nullptr) {
            *seq_out = g_sample_seq.load(std::memory_order_acquire);
        }
        return (double) g_cached_bps.load(std::memory_order_acquire) * 1e-4;
    }

    if (g_state.initialized && now_ns >= g_state.last_ns && (now_ns - g_state.last_ns) < cache_ns) {
        if (seq_out != nullptr) {
            *seq_out = g_sample_seq.load(std::memory_order_acquire);
        }
        return (double) g_cached_bps.load(std::memory_order_acquire) * 1e-4;
    }

    constexpr int64_t kMinDeltaNs = 200000000LL; // 200 ms minimum delta for stable ratio
#if defined(_WIN32)
    FILETIME idle_ft{}, kernel_ft{}, user_ft{};
    FILETIME ct_ft{}, et_ft{}, pk_ft{}, pu_ft{};
    if (GetSystemTimes(&idle_ft, &kernel_ft, &user_ft) &&
        GetProcessTimes(GetCurrentProcess(), &ct_ft, &et_ft, &pk_ft, &pu_ft)) {
        const uint64_t idle   = moe_filetime_to_u64(idle_ft);
        const uint64_t kernel = moe_filetime_to_u64(kernel_ft);
        const uint64_t user   = moe_filetime_to_u64(user_ft);
        const uint64_t pk     = moe_filetime_to_u64(pk_ft);
        const uint64_t pu     = moe_filetime_to_u64(pu_ft);
        const uint64_t pbusy  = pk + pu;
        if (!g_state.initialized) {
            g_state.initialized    = true;
            g_state.last_ns        = now_ns;
            g_state.prev_idle      = idle;
            g_state.prev_kernel    = kernel;
            g_state.prev_user      = user;
            g_state.prev_proc_busy = pbusy;
            g_last_ns.store(now_ns, std::memory_order_release);
            g_cached_bps.store(0, std::memory_order_release);
            if (seq_out != nullptr) {
                *seq_out = g_sample_seq.load(std::memory_order_acquire);
            }
            return 0.0;
        }
        if (now_ns > g_state.last_ns && (now_ns - g_state.last_ns) >= kMinDeltaNs) {
            const uint64_t d_idle   = idle >= g_state.prev_idle ? (idle - g_state.prev_idle) : 0u;
            const uint64_t d_kernel = kernel >= g_state.prev_kernel ? (kernel - g_state.prev_kernel) : 0u;
            const uint64_t d_user   = user >= g_state.prev_user ? (user - g_state.prev_user) : 0u;
            const uint64_t d_pbusy  = pbusy >= g_state.prev_proc_busy ? (pbusy - g_state.prev_proc_busy) : 0u;
            const double   ext_busy = moe_cpu_pool_compute_win32_ext_cpu(d_idle, d_kernel, d_user, d_pbusy, 0u);
            g_state.last_ns        = now_ns;
            g_state.prev_idle      = idle;
            g_state.prev_kernel    = kernel;
            g_state.prev_user      = user;
            g_state.prev_proc_busy = pbusy;
            g_last_ns.store(now_ns, std::memory_order_release);
            g_cached_bps.store((int32_t) (ext_busy * 10000.0 + 0.5), std::memory_order_release);
            const uint64_t seq = g_sample_seq.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            if (seq_out != nullptr) {
                *seq_out = seq;
            }
            return ext_busy;
        }
    }
#elif defined(__linux__)
    uint64_t sys_busy = 0u, sys_total = 0u, proc_busy = 0u;
    if (moe_read_linux_cpu_counters(sys_busy, sys_total, proc_busy)) {
        if (!g_state.initialized) {
            g_state.initialized    = true;
            g_state.last_ns        = now_ns;
            g_state.prev_sys_busy  = sys_busy;
            g_state.prev_sys_total = sys_total;
            g_state.prev_proc_busy = proc_busy;
            g_last_ns.store(now_ns, std::memory_order_release);
            g_cached_bps.store(0, std::memory_order_release);
            if (seq_out != nullptr) {
                *seq_out = g_sample_seq.load(std::memory_order_acquire);
            }
            return 0.0;
        }
        if (now_ns > g_state.last_ns && (now_ns - g_state.last_ns) >= kMinDeltaNs) {
            const uint64_t d_sb = sys_busy >= g_state.prev_sys_busy ? (sys_busy - g_state.prev_sys_busy) : 0u;
            const uint64_t d_st = sys_total >= g_state.prev_sys_total ? (sys_total - g_state.prev_sys_total) : 0u;
            const uint64_t d_pb = proc_busy >= g_state.prev_proc_busy ? (proc_busy - g_state.prev_proc_busy) : 0u;
            const double   ext_busy = moe_cpu_pool_compute_ext_cpu_busy(d_sb, d_st, d_pb);
            g_state.last_ns        = now_ns;
            g_state.prev_sys_busy  = sys_busy;
            g_state.prev_sys_total = sys_total;
            g_state.prev_proc_busy = proc_busy;
            g_last_ns.store(now_ns, std::memory_order_release);
            g_cached_bps.store((int32_t) (ext_busy * 10000.0 + 0.5), std::memory_order_release);
            const uint64_t seq = g_sample_seq.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            if (seq_out != nullptr) {
                *seq_out = seq;
            }
            return ext_busy;
        }
    }
#else
    (void) kMinDeltaNs;
#endif
    if (seq_out != nullptr) {
        *seq_out = g_sample_seq.load(std::memory_order_acquire);
    }
    return (double) g_cached_bps.load(std::memory_order_acquire) * 1e-4;
}

static bool use_avx2_runtime() noexcept {
    static const bool avx2 = moe_cpu_host_has_avx2_fma();
    return avx2;
}

// wip/moe-cpu-overlap B4: stack-local RAII list of pinned host-pool slot reader counters.
// Every pin taken before a CPU read stays held until run_batch() has finished reading the slot bytes.
struct moe_cpu_pool_slot_pins {
    std::atomic<uint32_t> * counters[2 * MOE_CPU_POOL_MAX_JOBS];
    int                     n = 0;

    ~moe_cpu_pool_slot_pins() {
        for (int i = 0; i < n; ++i) {
            counters[i]->fetch_sub(1u, std::memory_order_release);
        }
    }

    void add(std::atomic<uint32_t> * c) noexcept {
        if (n < (int) (sizeof(counters) / sizeof(counters[0]))) {
            counters[n++] = c;
        }
    }
};

static void execute_doorbell_request(int dev, moe_cpu_dev_state & st, int si, uint32_t seq) {
    if (si < 0 || si >= kMaxStreamSlots) {
        return;
    }
    moe_cpu_doorbell_page * page = st.slots[si].page_host_atomic.load(std::memory_order_acquire);
    if (page == nullptr) {
        return;
    }
    const uint32_t op_id       = page->op_id;
    const uint32_t n_jobs      = page->n_jobs;
    const uint32_t job_begin   = page->job_begin;
    const uint32_t job_count   = page->job_count;
    const uint32_t op_flags    = page->op_flags;
    const bool     defer_glu   = (op_flags & MOE_CPU_DOORBELL_FLAG_GPU_GLU) != 0u;
    const bool     has_l3_lane = (op_flags & MOE_CPU_DOORBELL_FLAG_HAS_L3_LANE) != 0u;
    const int      active_rows = (int) (page->n_tok > 0u ? page->n_tok : 1u);

    moe_cpu_op_desc desc{};
    bool desc_ok = false;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (op_id < (uint32_t) st.ops.size()) {
            desc    = st.ops[op_id];
            desc_ok = true;
        }
    }

    const uint32_t x_row_bytes = (desc_ok && desc.ncols_x > 0 && (desc.ncols_x % (int) MOE_CPU_POOL_QK8_1) == 0)
        ? ((uint32_t) (desc.ncols_x / (int) MOE_CPU_POOL_QK8_1) * MOE_CPU_POOL_Q8_1_BYTES)
        : 0u;

    bool req_valid = desc_ok && n_jobs > 0u && n_jobs <= MOE_CPU_POOL_MAX_JOBS &&
                     job_count > 0u && job_begin < n_jobs && job_count <= (n_jobs - job_begin) &&
                     desc.up_host != nullptr && desc.nrows_x > 0 && x_row_bytes > 0u &&
                     x_row_bytes <= MOE_CPU_POOL_X_BUF_BYTES &&
                     ((op_flags & ~(MOE_CPU_DOORBELL_FLAG_GPU_GLU | MOE_CPU_DOORBELL_FLAG_HAS_L3_LANE)) == 0u) &&
                     (!desc.require_gpu_glu || defer_glu) &&
                     moe_cpu_pool_validate_host_glu_route(
                             desc.is_glu, desc.qtype, desc.q4k_order, desc.iq_order,
                             desc.glu_op, defer_glu, (uint32_t) desc.nrows_x,
                             desc.q6k_order, desc.q80_order);

    // wip/moe-cpu-overlap B2: diagnostic MOE_CPU_MISS_POOL_INJECT_FAULT=invalid forces the first
    // request to fail closed on the host (status = 1, failed_flag = 1) to verify GPU true fallback.
    if (get_env_config().inject_fault == MOE_CPU_INJECT_INVALID &&
        !st.inject_fired.exchange(true, std::memory_order_acq_rel)) {
        req_valid = false;
    }

    // RAII guard for v8 L3 -> L2 promotion tickets (rolls back slot_state 5 -> 0 on any early exit).
    struct v8_promote_item {
        moe_cpu_pool_l3_promote_ticket    ticket{};
        moe_cpu_pool_l3_promote_finish_fn finish   = nullptr;
        const void *                      src_base = nullptr;
        size_t                            src_bytes = 0;
        bool                              done     = false;
    };
    struct v8_promote_guard {
        v8_promote_item items[2 * MOE_CPU_POOL_MAX_JOBS]{};
        int             count = 0;
        ~v8_promote_guard() noexcept {
            for (int i = 0; i < count; ++i) {
                if (!items[i].done && items[i].ticket.reserved && items[i].finish != nullptr) {
                    items[i].finish(items[i].ticket, /*commit=*/false);
                    items[i].done = true;
                }
            }
        }
    } promote_guard;

    moe_cpu_gemv_task tasks[MOE_CPU_POOL_MAX_JOBS];
    int      n_tasks         = 0;
    int64_t  expert_bytes    = 0;
    int64_t  l2_reads        = 0;
    int64_t  host_reads      = 0;
    int64_t  fence_fallbacks = 0;
    int64_t  l3_inplace_jobs = 0;
    uint32_t cpu_err_code    = MOE_CPU_ERR_OK;
    moe_cpu_pool_slot_pins pins{};

    const uint64_t v8_tok_id = (has_l3_lane && job_begin == 0u)
        ? (st.v8_tok_seq.fetch_add(1u, std::memory_order_relaxed) + 1u)
        : st.v8_tok_seq.load(std::memory_order_relaxed);
    const bool allow_v8_promote = get_env_config().v8_promote &&
                                  !st.v8_l3_fault_latch.load(std::memory_order_acquire);

    if (req_valid) {
        const size_t row_b = moe_cpu_row_bytes_for_qtype(desc.qtype, desc.ncols_x);
        if (row_b == 0) {
            req_valid = false;
        }
        size_t up_span = 0;
        size_t gt_span = 0;
        if (req_valid) {
            if (desc.up_row_stride < row_b ||
                (size_t) (desc.nrows_x - 1) > (SIZE_MAX - row_b) / desc.up_row_stride) {
                cpu_err_code = MOE_CPU_ERR_OOB_GUARD;
                req_valid    = false;
            } else {
                const size_t body = (size_t) (desc.nrows_x - 1) * desc.up_row_stride + row_b;
                if (desc.up_src_off > SIZE_MAX - body) {
                    cpu_err_code = MOE_CPU_ERR_OOB_GUARD;
                    req_valid    = false;
                } else {
                    up_span = desc.up_src_off + body;
                }
            }
        }
        if (req_valid && desc.is_glu) {
            if (desc.gate_row_stride < row_b ||
                (size_t) (desc.nrows_x - 1) > (SIZE_MAX - row_b) / desc.gate_row_stride) {
                cpu_err_code = MOE_CPU_ERR_OOB_GUARD;
                req_valid    = false;
            } else {
                const size_t body = (size_t) (desc.nrows_x - 1) * desc.gate_row_stride + row_b;
                if (desc.gate_src_off > SIZE_MAX - body) {
                    cpu_err_code = MOE_CPU_ERR_OOB_GUARD;
                    req_valid    = false;
                } else {
                    gt_span = desc.gate_src_off + body;
                }
            }
        }
        const size_t up_total_host_bytes = (desc.up_n_experts > 0 && desc.up_host_bytes > 0 &&
            (uint64_t) desc.up_n_experts <= UINT64_MAX / (uint64_t) desc.up_host_bytes)
            ? (size_t) desc.up_n_experts * desc.up_host_bytes : 0;
        const size_t gt_total_host_bytes = (desc.is_glu && desc.gate_n_experts > 0 && desc.gate_host_bytes > 0 &&
            (uint64_t) desc.gate_n_experts <= UINT64_MAX / (uint64_t) desc.gate_host_bytes)
            ? (size_t) desc.gate_n_experts * desc.gate_host_bytes : 0;

        if (req_valid && desc.up_pool_base != nullptr) {
            if (desc.up_pool_slots <= 0 || desc.up_pool_host_bytes < desc.up_host_bytes ||
                up_span > desc.up_pool_host_bytes || up_span > desc.up_host_bytes) {
                req_valid = false;
            }
        }
        if (req_valid && desc.is_glu && desc.gate_pool_base != nullptr) {
            if (desc.gate_pool_slots <= 0 || desc.gate_pool_host_bytes < desc.gate_host_bytes ||
                gt_span > desc.gate_pool_host_bytes || gt_span > desc.gate_host_bytes) {
                req_valid = false;
            }
        }
        for (uint32_t j = 0u; j < job_count && req_valid; ++j) {
            const moe_cpu_doorbell_job & jb = page->jobs[job_begin + j];
            const int32_t up_raw   = moe_cpu_id_raw_expert(jb.expert_id);
            const bool    up_is_l3 = moe_cpu_id_is_l3_sentinel(jb.expert_id);
            const int32_t up_ps    = moe_cpu_id_l2_pool_slot(jb.expert_id);
            if (up_raw < 0 || up_raw >= desc.up_n_experts) {
                cpu_err_code = MOE_CPU_ERR_OOB_GUARD;
                req_valid    = false;
                break;
            }
            const uint8_t * up_ptr = nullptr;
            if (up_is_l3) {
                if (!desc.up_l3_eligible || desc.up_n_slices != 1) {
                    cpu_err_code = MOE_CPU_ERR_SLICE_UNSUPPORTED;
                    req_valid    = false;
                    break;
                }
                if (!moe_cpu_v8_validate_l3_expert_addr(
                        desc.up_host, up_total_host_bytes, desc.up_host_bytes,
                        desc.up_n_experts, up_raw, up_span, &cpu_err_code)) {
                    req_valid = false;
                    break;
                }
                up_ptr = (const uint8_t *) desc.up_host +
                         (size_t) up_raw * desc.up_host_bytes + desc.up_src_off;
                ++host_reads;
                ++l3_inplace_jobs;
                if (allow_v8_promote && desc.up_l3_promote_reserve != nullptr &&
                    desc.up_l3_promote_finish != nullptr && promote_guard.count < 2 * (int) MOE_CPU_POOL_MAX_JOBS) {
                    moe_cpu_pool_l3_promote_ticket tk{};
                    if (desc.up_l3_promote_reserve(desc.up_l3_promote_ctx, up_raw, v8_tok_id, &tk) && tk.reserved) {
                        v8_promote_item & pi = promote_guard.items[promote_guard.count++];
                        pi.ticket    = tk;
                        pi.finish    = desc.up_l3_promote_finish;
                        pi.src_base  = (const uint8_t *) desc.up_host + (size_t) up_raw * desc.up_host_bytes;
                        pi.src_bytes = desc.up_host_bytes;
                        pi.done      = false;
                    } else {
                        if (tk.skipped_1hit) {
                            st.stat_l3_promote_skip_1hit.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (tk.skipped_bw) {
                            st.stat_l3_promote_skip_bw.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            } else if (up_ps >= 0 && desc.up_pool_base != nullptr) {
                if (up_ps >= desc.up_pool_slots) {
                    req_valid = false;
                    break;
                }
                // B4 Dekker seq_cst pin -> verify raw expert -> fall back to host master on mismatch.
                bool use_l2 = true;
                const moe_cpu_pool_slot_fence & uf = desc.up_pool_fence;
                if (uf.cpu_readers != nullptr && uf.slot_expert != nullptr && up_ps < uf.n_slots) {
                    uf.cpu_readers[up_ps].fetch_add(1u, std::memory_order_seq_cst);
                    if (uf.slot_expert[up_ps].load(std::memory_order_seq_cst) == up_raw) {
                        pins.add(&uf.cpu_readers[up_ps]);
                    } else {
                        // Slot was evicted/reassigned between devremap and CPU execution: fail safe.
                        uf.cpu_readers[up_ps].fetch_sub(1u, std::memory_order_release);
                        ++fence_fallbacks;
                        use_l2 = false;
                    }
                }
                if (use_l2) {
                    up_ptr = (const uint8_t *) desc.up_pool_base +
                             (size_t) up_ps * desc.up_pool_host_bytes + desc.up_src_off;
                    ++l2_reads;
                } else {
                    up_ptr = (const uint8_t *) desc.up_host +
                             (size_t) up_raw * desc.up_host_bytes + desc.up_src_off;
                    ++host_reads;
                }
            } else {
                up_ptr = (const uint8_t *) desc.up_host +
                         (size_t) up_raw * desc.up_host_bytes + desc.up_src_off;
                ++host_reads;
            }

            const uint8_t * gate_ptr = nullptr;
            if (desc.is_glu) {
                const int32_t gate_raw   = moe_cpu_id_raw_expert(jb.gate_expert_id);
                const bool    gate_is_l3 = moe_cpu_id_is_l3_sentinel(jb.gate_expert_id);
                const int32_t gate_ps    = moe_cpu_id_l2_pool_slot(jb.gate_expert_id);
                if (desc.gate_host == nullptr || gate_raw < 0 || gate_raw >= desc.gate_n_experts) {
                    cpu_err_code = (desc.gate_host == nullptr) ? MOE_CPU_ERR_NULL_HOST : MOE_CPU_ERR_OOB_GUARD;
                    req_valid    = false;
                    break;
                }
                if (gate_is_l3) {
                    if (!desc.gate_l3_eligible || desc.gate_n_slices != 1) {
                        cpu_err_code = MOE_CPU_ERR_SLICE_UNSUPPORTED;
                        req_valid    = false;
                        break;
                    }
                    if (!moe_cpu_v8_validate_l3_expert_addr(
                            desc.gate_host, gt_total_host_bytes, desc.gate_host_bytes,
                            desc.gate_n_experts, gate_raw, gt_span, &cpu_err_code)) {
                        req_valid = false;
                        break;
                    }
                    gate_ptr = (const uint8_t *) desc.gate_host +
                               (size_t) gate_raw * desc.gate_host_bytes + desc.gate_src_off;
                    ++host_reads;
                    ++l3_inplace_jobs;
                    if (allow_v8_promote && desc.gate_l3_promote_reserve != nullptr &&
                        desc.gate_l3_promote_finish != nullptr && promote_guard.count < 2 * (int) MOE_CPU_POOL_MAX_JOBS) {
                        moe_cpu_pool_l3_promote_ticket tk{};
                        if (desc.gate_l3_promote_reserve(desc.gate_l3_promote_ctx, gate_raw, v8_tok_id, &tk) && tk.reserved) {
                            v8_promote_item & pi = promote_guard.items[promote_guard.count++];
                            pi.ticket    = tk;
                            pi.finish    = desc.gate_l3_promote_finish;
                            pi.src_base  = (const uint8_t *) desc.gate_host + (size_t) gate_raw * desc.gate_host_bytes;
                            pi.src_bytes = desc.gate_host_bytes;
                            pi.done      = false;
                        } else {
                            if (tk.skipped_1hit) {
                                st.stat_l3_promote_skip_1hit.fetch_add(1, std::memory_order_relaxed);
                            }
                            if (tk.skipped_bw) {
                                st.stat_l3_promote_skip_bw.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                } else if (gate_ps >= 0 && desc.gate_pool_base != nullptr) {
                    if (gate_ps >= desc.gate_pool_slots) {
                        req_valid = false;
                        break;
                    }
                    bool use_l2 = true;
                    const moe_cpu_pool_slot_fence & gf = desc.gate_pool_fence;
                    if (gf.cpu_readers != nullptr && gf.slot_expert != nullptr && gate_ps < gf.n_slots) {
                        gf.cpu_readers[gate_ps].fetch_add(1u, std::memory_order_seq_cst);
                        if (gf.slot_expert[gate_ps].load(std::memory_order_seq_cst) == gate_raw) {
                            pins.add(&gf.cpu_readers[gate_ps]);
                        } else {
                            gf.cpu_readers[gate_ps].fetch_sub(1u, std::memory_order_release);
                            ++fence_fallbacks;
                            use_l2 = false;
                        }
                    }
                    if (use_l2) {
                        gate_ptr = (const uint8_t *) desc.gate_pool_base +
                                   (size_t) gate_ps * desc.gate_pool_host_bytes + desc.gate_src_off;
                        ++l2_reads;
                    } else {
                        gate_ptr = (const uint8_t *) desc.gate_host +
                                   (size_t) gate_raw * desc.gate_host_bytes + desc.gate_src_off;
                        ++host_reads;
                    }
                } else {
                    gate_ptr = (const uint8_t *) desc.gate_host +
                               (size_t) gate_raw * desc.gate_host_bytes + desc.gate_src_off;
                    ++host_reads;
                }
            }

            const uint64_t job_out_floats = defer_glu
                ? (2ull * (uint64_t) desc.nrows_x)
                : (uint64_t) desc.nrows_x;
            const uint64_t out_cap_floats = (desc.coop_route == MOE_CPU_COOP_ROUTE_RDNA4_V1)
                ? (uint64_t) MOE_CPU_POOL_OUT_BUF_FLOATS
                : (uint64_t) MOE_CPU_POOL_LEGACY_OUT_BUF_FLOATS;
            if ((uint64_t) jb.x_byte_off + (uint64_t) x_row_bytes > MOE_CPU_POOL_X_BUF_BYTES ||
                (uint64_t) jb.out_float_off + job_out_floats > out_cap_floats) {
                req_valid = false;
                break;
            }

            moe_cpu_gemv_task & tk = tasks[n_tasks++];
            tk.qtype             = desc.qtype;
            tk.up_base           = up_ptr;
            tk.up_row_stride     = desc.up_row_stride;
            tk.gate_base         = gate_ptr;
            tk.gate_row_stride   = desc.gate_row_stride;
            tk.x_q8_1            = page->x_buf + jb.x_byte_off;
            tk.out               = page->out_buf + jb.out_float_off;
            tk.ncols_x           = desc.ncols_x;
            tk.nrows_x           = desc.nrows_x;
            tk.glu_op            = desc.glu_op;
            tk.glu_limit         = desc.glu_limit;
            tk.q4k_order         = desc.q4k_order;
            tk.iq_order          = desc.iq_order;
            tk.q6k_order         = desc.q6k_order;
            tk.q80_order         = desc.q80_order;
            tk.emit_raw_glu_dots = defer_glu;

            expert_bytes += (int64_t) row_b * (int64_t) desc.nrows_x * (desc.is_glu ? 2 : 1);
        }
    }

    if (!req_valid || n_tasks != (int) job_count) {
        // Fail closed: publish cpu_err_code + failed_flag = 1 on THIS stream slot and DO NOT publish done_seq.
        if (has_l3_lane) {
            if (cpu_err_code == MOE_CPU_ERR_OK) {
                cpu_err_code = MOE_CPU_ERR_ABORT;
            }
            __atomic_store_n(&page->cpu_err_code, cpu_err_code, __ATOMIC_RELEASE);
            moe_cpu_pool_v8_latch_fault(dev, "execute_doorbell_request_l3_invalid");
        }
        page->status = 1u;
        std::atomic_thread_fence(std::memory_order_release);
        __atomic_store_n(&page->failed_flag, 1u, __ATOMIC_RELEASE);
        GGML_LOG_ERROR("moe_cpu_pool: dev %d slot %d invalid doorbell request seq=%u op_id=%u n_jobs=%u err=%u; "
                       "failing closed and isolating this stream slot\n",
                       dev, si, seq, op_id, n_jobs, cpu_err_code);
        fault_stream_slot(st, dev, si);
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    // wip/moe-cpu-overlap B2: diagnostic MOE_CPU_MISS_POOL_INJECT_FAULT=timeout consumes the first
    // valid request WITHOUT publishing done_seq so wait_acc_kernel hits a real status = 6 timeout
    // (paired with shortened spins on the host side) and triggers GPU true fallback / v8 Host Rescue.
    if (get_env_config().inject_fault == MOE_CPU_INJECT_TIMEOUT &&
        !st.inject_fired.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    if (has_l3_lane) {
        const uint32_t hb_cur = (__atomic_load_n(&page->worker_heartbeat, __ATOMIC_RELAXED) + 1u) &
                                ~MOE_CPU_HB_PAGE_FAULT_LEASE_BIT;
        __atomic_store_n(&page->worker_heartbeat, hb_cur | MOE_CPU_HB_PAGE_FAULT_LEASE_BIT, __ATOMIC_RELEASE);
    }
    g_worker_pool_ref().run_batch(tasks, n_tasks, use_avx2_runtime());
    if (has_l3_lane) {
        const uint32_t hb_done = (__atomic_load_n(&page->worker_heartbeat, __ATOMIC_RELAXED) + 1u) &
                                 ~MOE_CPU_HB_PAGE_FAULT_LEASE_BIT;
        __atomic_store_n(&page->worker_heartbeat, hb_done, __ATOMIC_RELEASE);
    }
    const auto t1 = std::chrono::steady_clock::now();

    const int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    if (job_begin == 0u) {
        st.stat_batches.fetch_add(1, std::memory_order_relaxed);
    }
    st.stat_jobs.fetch_add(n_tasks, std::memory_order_relaxed);
    st.stat_bytes.fetch_add(expert_bytes, std::memory_order_relaxed);
    st.stat_us.fetch_add(us > 0 ? us : 1, std::memory_order_relaxed);
    st.stat_l2_reads.fetch_add(l2_reads, std::memory_order_relaxed);
    st.stat_host_reads.fetch_add(host_reads, std::memory_order_relaxed);
    if (l3_inplace_jobs > 0) {
        st.stat_l3_inplace_jobs.fetch_add(l3_inplace_jobs, std::memory_order_relaxed);
    }
    if (fence_fallbacks > 0) {
        st.stat_l2_fence_fallbacks.fetch_add(fence_fallbacks, std::memory_order_relaxed);
    }

    // Update online pcie_frac calibrator with actual token count (active_rows).
    bool dma_won_standdown = false;
    if (n_tasks > 0 && expert_bytes > 0) {
        std::lock_guard<std::mutex> lk(st.mu);
        if (!(st.calibrator.link_gbs() > 0.0)) {
            const double live_gbs = (double) ggml_cuda_device_h2d_gbps(dev);
            if (live_gbs > 0.0) {
                st.calibrator.set_link_gbs(live_gbs);
                st.oracle.set_link_gbs(live_gbs);
            }
        }
        const double next = st.calibrator.observe((double) (us > 0 ? us : 1),
                                                  (double) expert_bytes,
                                                  n_tasks,
                                                  active_rows);
        if (st.calibrator.last_cpu_gbs() > 0.0 && st.oracle.enabled()) {
            st.oracle.set_observed_cpu_gbs(st.calibrator.last_cpu_gbs());
        }
        if (next >= 0.0) {
            if (st.oracle.enabled()) {
                (void) next;
            } else {
                st.stat_pcie_updates.fetch_add(1, std::memory_order_relaxed);
                dma_won_standdown = st.calibrator.dma_won();
                store_live_pcie_q16_locked(st, moe_cpu_pool_pcie_frac_to_q16(next));
                GGML_LOG_INFO("moe_cpu_pool: dev %d calibrated pcie_frac=%.2f (cpu=%.1f GB/s, link=%.1f GB/s%s)\n",
                              dev, next, st.calibrator.last_cpu_gbs(), st.calibrator.link_gbs(),
                              dma_won_standdown ? ", DMA-only -> deferring stand-down to pass end" : "");
            }
        }
    }
    if (dma_won_standdown) {
        st.standdown_pending.store(true, std::memory_order_release);
    }

    // Publish completion IMMEDIATELY with full release barrier BEFORE any post-DONE L3->L2 promotion
    // so GPU wait_acc_kernel is unblocked with zero critical-path delay.
    std::atomic_thread_fence(std::memory_order_release);
    __atomic_store_n(&page->done_seq, seq, __ATOMIC_RELEASE);

    // v8 Post-DONE Cache-Warm Piggyback Promotion: copy FULL [0, host_bytes) into reserved L2 slot
    // while bytes are warm in CPU L3 cache, only when queue is not saturated (pending_jobs < 2).
    if (promote_guard.count > 0 && !st.dispatcher_stop.load(std::memory_order_acquire)) {
        int pending_jobs = 0;
        const int ns = st.n_stream_slots.load(std::memory_order_acquire);
        for (int k = 0; k < ns && k < kMaxStreamSlots; ++k) {
            if (st.slots[k].faulted.load(std::memory_order_acquire)) {
                continue;
            }
            moe_cpu_doorbell_page * p = st.slots[k].page_host_atomic.load(std::memory_order_acquire);
            if (p != nullptr && __atomic_load_n(&p->req_seq, __ATOMIC_ACQUIRE) != st.slots[k].last_seen_seq) {
                ++pending_jobs;
            }
        }
        if (pending_jobs < 2) {
            for (int i = 0; i < promote_guard.count; ++i) {
                v8_promote_item & pi = promote_guard.items[i];
                if (!pi.ticket.reserved || pi.finish == nullptr || pi.ticket.dst_slot_ptr == nullptr ||
                    pi.src_base == nullptr || pi.src_bytes == 0 || pi.src_bytes != pi.ticket.copy_bytes) {
                    continue;
                }
                std::memcpy(pi.ticket.dst_slot_ptr, pi.src_base, pi.src_bytes);
                std::atomic_thread_fence(std::memory_order_release);
                pi.finish(pi.ticket, /*commit=*/true);
                pi.done = true;
                st.stat_l3_promote_ok.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    if (!dma_won_standdown &&
        st.active.load(std::memory_order_acquire) &&
        !st.dormant_pending.load(std::memory_order_acquire) &&
        !st.standdown_pending.load(std::memory_order_acquire) &&
        (st.live_pcie_q16_shadow.load(std::memory_order_acquire) < 65536u || has_l3_lane) &&
        !check_device_faulted_atomic(st, dev)) {
        extend_hot_window(st, kHotWindowMs);
    }
}

// wip/moe-cpu-overlap B3: poll all allocated per-stream doorbell slots round-robin. Each request is
// executed against the page of the slot that raised `req_seq`; faults isolate only that slot.
static void dispatcher_loop(int dev) {
    apply_low_priority_current_thread(get_env_config().low_prio);
    moe_cpu_dev_state & st = g_devs_ptr()[dev];
    int rr = 0;
    for (;;) {
        if (st.dispatcher_stop.load(std::memory_order_acquire)) {
            return;
        }
        int n_slots = st.n_stream_slots.load(std::memory_order_acquire);
        if (n_slots <= 0) {
            std::unique_lock<std::mutex> lk(st.mu);
            st.dispatcher_sleeping.store(true, std::memory_order_seq_cst);
            st.wake_cv.wait(lk, [&]() {
                return st.dispatcher_stop.load(std::memory_order_acquire) ||
                       st.active_passes.load(std::memory_order_acquire) > 0 ||
                       st.n_stream_slots.load(std::memory_order_acquire) > 0;
            });
            st.dispatcher_sleeping.store(false, std::memory_order_seq_cst);
            continue;
        }
        if (n_slots > kMaxStreamSlots) {
            n_slots = kMaxStreamSlots;
        }

        bool handled = false;
        for (int k = 0; k < n_slots; ++k) {
            const int si = (rr + k) % n_slots;
            moe_cpu_stream_slot & slot = st.slots[si];
            if (slot.faulted.load(std::memory_order_acquire)) {
                continue;
            }
            moe_cpu_doorbell_page * page = slot.page_host_atomic.load(std::memory_order_acquire);
            if (page == nullptr) {
                continue;
            }
            const uint32_t cur_seq = __atomic_load_n(&page->req_seq, __ATOMIC_ACQUIRE);
            if (cur_seq != slot.last_seen_seq) {
                slot.last_seen_seq = cur_seq;
                rr = (si + 1) % n_slots;
                execute_doorbell_request(dev, st, si, cur_seq);
                handled = true;
                break;
            }
        }
        if (handled) {
            continue;
        }

        const bool hot = st.active_passes.load(std::memory_order_acquire) > 0 ||
                         steady_now_ns() < st.hot_until_ns.load(std::memory_order_acquire);
        if (hot) {
            // Active graph pass or 50 ms hot decode window: low-latency poll then yield (zero 5 ms sleep).
            bool got = false;
            for (int s = 0; s < 512; ++s) {
                host_cpu_pause();
                for (int k = 0; k < n_slots; ++k) {
                    const int si = (rr + k) % n_slots;
                    moe_cpu_stream_slot & slot = st.slots[si];
                    if (slot.faulted.load(std::memory_order_acquire)) {
                        continue;
                    }
                    moe_cpu_doorbell_page * page = slot.page_host_atomic.load(std::memory_order_acquire);
                    if (page == nullptr) {
                        continue;
                    }
                    const uint32_t next_seq = __atomic_load_n(&page->req_seq, __ATOMIC_ACQUIRE);
                    if (next_seq != slot.last_seen_seq) {
                        slot.last_seen_seq = next_seq;
                        rr = (si + 1) % n_slots;
                        execute_doorbell_request(dev, st, si, next_seq);
                        got = true;
                        break;
                    }
                }
                if (got) {
                    break;
                }
                if (st.dispatcher_stop.load(std::memory_order_acquire)) {
                    return;
                }
            }
            if (!got) {
                std::this_thread::yield();
            }
        } else {
            // Idle between turns: Dekker seq_cst parking protocol (0% CPU, zero lost wakeups).
            const uint64_t seen_wake = st.wake_epoch.load(std::memory_order_acquire);
            std::unique_lock<std::mutex> lk(st.mu);
            st.dispatcher_sleeping.store(true, std::memory_order_seq_cst);
            const bool clean_dma_park =
                    st.oracle_steady_dma_only.load(std::memory_order_acquire) &&
                    !st.oracle_enter_dma_pending.load(std::memory_order_acquire);
            auto wake_pred = [&]() {
                if (st.dispatcher_stop.load(std::memory_order_acquire) ||
                    st.active_passes.load(std::memory_order_acquire) > 0 ||
                    steady_now_ns() < st.hot_until_ns.load(std::memory_order_acquire) ||
                    st.wake_epoch.load(std::memory_order_seq_cst) != seen_wake ||
                    (clean_dma_park && !st.oracle_steady_dma_only.load(std::memory_order_acquire))) {
                    return true;
                }
                const int ns = st.n_stream_slots.load(std::memory_order_acquire);
                for (int si = 0; si < ns; ++si) {
                    if (st.slots[si].faulted.load(std::memory_order_acquire)) {
                        continue;
                    }
                    moe_cpu_doorbell_page * page = st.slots[si].page_host_atomic.load(std::memory_order_acquire);
                    if (page != nullptr &&
                        __atomic_load_n(&page->req_seq, __ATOMIC_ACQUIRE) != st.slots[si].last_seen_seq) {
                        return true;
                    }
                }
                return false;
            };
            if (!wake_pred()) {
                if (clean_dma_park) {
                    // Clean-DMA graph has zero publish nodes; wake immediately via notify_all on EXIT_DMA/teardown.
                    st.wake_cv.wait(lk, wake_pred);
                } else {
                    st.wake_cv.wait_for(lk, std::chrono::milliseconds(5), wake_pred);
                }
            }
            st.dispatcher_sleeping.store(false, std::memory_order_seq_cst);
        }
    }
}

static bool ensure_device_ready_locked(int dev, moe_cpu_dev_state & st, int cap_threads, int active_threads) {
    if (st.n_stream_slots.load(std::memory_order_acquire) > 0 &&
        st.dispatcher_started.load(std::memory_order_acquire)) {
        return true;
    }

    if (st.fb_flags_vram == nullptr) {
        int prev_dev = -1;
        const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        (void) cudaSetDevice(ggml_cuda_get_physical_device(dev));
        uint32_t * fb = nullptr;
        const size_t fb_words = (size_t) kMaxStreamSlots + 1u;
        const cudaError_t ferr = cudaMalloc((void **) &fb, fb_words * sizeof(uint32_t));
        if (ferr == cudaSuccess && fb != nullptr) {
            const uint32_t always_one = 1u;
            if (cudaMemset(fb, 0, (size_t) kMaxStreamSlots * sizeof(uint32_t)) == cudaSuccess &&
                cudaMemcpy(&fb[kMaxStreamSlots], &always_one, sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess) {
                st.fb_flags_vram = fb;
            } else {
                (void) cudaGetLastError();
                (void) cudaFree(fb);
            }
        } else {
            (void) cudaGetLastError();
        }
        if (had_dev) { (void) cudaSetDevice(prev_dev); }
        if (st.fb_flags_vram == nullptr) {
            return false;
        }
    }

    if (st.n_stream_slots.load(std::memory_order_acquire) == 0) {
        // Slot 0 is allocated eagerly at arming: single-stream runs allocate exactly ONE doorbell page
        // (65152 B), preserving Gate 87 and zero extra pinned RAM for sequential workloads. It stays
        // UNBOUND (`bound = false`) until a real stream (including nullptr default stream) claims it.
        st.live_pcie_q16_shadow.store(65536u, std::memory_order_release);
        st.slot_table.reset();
        if (!alloc_stream_slot_page_locked(dev, st, 0)) {
            return false;
        }
        if (!st.slot_table.add_slot(nullptr, /*is_bound=*/false)) {
            return false;
        }
        st.n_stream_slots.store(st.slot_table.n_slots, std::memory_order_release);
    }

    g_worker_pool_ref().configure_threads_ex(cap_threads, active_threads);

    if (!st.dispatcher_started.load(std::memory_order_acquire)) {
        st.dispatcher_stop.store(false, std::memory_order_release);
        st.dispatcher = std::thread(dispatcher_loop, dev);
        st.dispatcher_started.store(true, std::memory_order_release);
    }

    {
        std::lock_guard<std::mutex> ilk(g_init_mu);
        if (!g_atexit_registered) {
            g_atexit_registered = true;
#if defined(_WIN32)
            std::atexit(win32_atexit_abort_only);
#else
            std::atexit([]() { moe_cpu_pool_forget_all(-1); });
#endif
        }
    }
    return true;
}

static void abort_device_waits(int dev) noexcept {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[dev];
    const int n = st.n_stream_slots.load(std::memory_order_acquire);
    for (int si = 0; si < n; ++si) {
        moe_cpu_doorbell_page * page = st.slots[si].page_host_atomic.load(std::memory_order_acquire);
        if (page != nullptr) {
            // Set abort_flag ONLY; NEVER bump done_seq to a "ready" value so wait_acc_kernel exits
            // strictly as cancelled (s_ready = 0) and never copies uncomputed out_buf into dst.
            __atomic_store_n(&page->abort_flag, 1u, __ATOMIC_RELEASE);
        }
    }
}

static void release_and_teardown_device(int dev) {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[dev];
    std::thread to_join;
    moe_cpu_doorbell_page * pages_to_free[kMaxStreamSlots] = {};
    ggml_host_alloc_t page_allocs_to_free[kMaxStreamSlots] = {};
    uint32_t * fb_flags_to_free            = nullptr;
    ggml_host_alloc_t fb_flags_host_alloc_to_free = nullptr;
    int n_pages_to_free = 0;
    bool was_active = false;

    {
        std::lock_guard<std::mutex> lk(st.mu);
        was_active = st.active.exchange(false, std::memory_order_acq_rel);
        const int n_slots = st.n_stream_slots.load(std::memory_order_acquire);
        if (was_active || n_slots > 0) {
            // wip/moe-cpu-overlap B1: teardown changes capture topology (doorbell pages go away).
            invalidate_device_graph(st, dev, "teardown");
        }
        st.oracle_active.store(false, std::memory_order_release);
        st.oracle_steady_dma_only.store(false, std::memory_order_release);
        st.oracle_settled_dma_only.store(false, std::memory_order_release);
        st.oracle_settled_fast_eligible.store(false, std::memory_order_release);
        st.settled_pass_skip_mask.store(15u, std::memory_order_relaxed);
        st.settled_pass_skip_ctr.store(0u, std::memory_order_relaxed);
        st.settled_skipped_passes.store(0, std::memory_order_relaxed);
        st.oracle_enter_dma_pending.store(false, std::memory_order_release);
        st.oracle_enter_dma_peer_mask.store(0u, std::memory_order_release);
        {
            std::lock_guard<std::mutex> clk(g_cohort_mu);
            g_cohort_coord.unregister_dev(dev);
        }
        st.dormant_pending.store(false, std::memory_order_release);
        st.standdown_pending.store(false, std::memory_order_release);
        st.active_passes.store(0, std::memory_order_release);
        st.hot_until_ns.store(0, std::memory_order_release);
        st.live_pcie_q16_shadow.store(65536u, std::memory_order_release);

        // Release any in-flight GPU wait kernels via abort_flag (NEVER bump done_seq).
        for (int si = 0; si < n_slots; ++si) {
            moe_cpu_doorbell_page * page = st.slots[si].page_host_atomic.load(std::memory_order_acquire);
            if (page != nullptr) {
                __atomic_store_n(&page->live_pcie_q16, 65536u, __ATOMIC_RELEASE);
                __atomic_store_n(&page->abort_flag, 1u, __ATOMIC_RELEASE);
                st.stat_gpu_timeouts.fetch_add((int64_t) page->gpu_timeouts, std::memory_order_relaxed);
                st.stat_gpu_overflows.fetch_add((int64_t) page->gpu_overflows, std::memory_order_relaxed);
                st.stat_gpu_fallbacks.fetch_add((int64_t) __atomic_load_n(&page->gpu_fallbacks, __ATOMIC_RELAXED), std::memory_order_relaxed);
            }
        }

        st.dispatcher_stop.store(true, std::memory_order_seq_cst);
        st.wake_epoch.fetch_add(1u, std::memory_order_seq_cst);
        if (st.dispatcher_started.exchange(false, std::memory_order_acq_rel)) {
            to_join = std::move(st.dispatcher);
        }
        st.wake_cv.notify_all();
    }

    if (to_join.joinable()) {
        to_join.join();
    }

    {
        std::lock_guard<std::mutex> lk(st.mu);
        const int n_slots = st.n_stream_slots.load(std::memory_order_acquire);
        for (int si = 0; si < n_slots && si < kMaxStreamSlots; ++si) {
            moe_cpu_stream_slot & slot = st.slots[si];
            if (slot.page_host != nullptr) {
                page_allocs_to_free[n_pages_to_free] = slot.page_alloc;
                pages_to_free[n_pages_to_free++] = slot.page_host;
            }
            slot.page_alloc = nullptr;
            slot.page_host_atomic.store(nullptr, std::memory_order_release);
            slot.page_dev_atomic.store(nullptr, std::memory_order_release);
            slot.page_host     = nullptr;
            slot.page_dev      = nullptr;
            slot.faulted.store(false, std::memory_order_release);
            slot.last_seen_seq = 0u;
        }
        st.slot_table.reset();   // clears stream keys and bound = false for every slot
        st.n_stream_slots.store(0, std::memory_order_release);
        fb_flags_to_free = st.fb_flags_vram;
        st.fb_flags_vram = nullptr;
        fb_flags_host_alloc_to_free = st.fb_flags_host_alloc;
        st.fb_flags_host_alloc      = nullptr;
        st.fb_flags_host            = nullptr;
        st.ops.clear();
        st.calibrator.reset();
        st.oracle.reset();
        st.oracle_enter_dma_pending.store(false, std::memory_order_release);
        st.oracle_enter_dma_peer_mask.store(0u, std::memory_order_release);
        st.oracle_enter_dma_epoch          = 0u;
        st.oracle_enter_dma_round          = 0u;
        st.oracle_enter_dma_peer_live_mask     = 0u;
        st.oracle_enter_dma_hb_age_us          = 0;
        st.oracle_enter_dma_max_peer_hb_age_us = -1;
        st.oracle_enter_dma_reg_mask           = 0u;
        st.oracle_enter_dma_members_mask       = 0u;
        st.oracle_enter_dma_evicted_mask       = 0u;
        st.oracle_enter_dma_ntok               = 0;
        st.oracle_enter_dma_reason             = "none";
        st.oracle_enter_dma_abort_source       = "none";
        st.dispatcher_sleeping.store(false, std::memory_order_release);
        st.fault_logged.store(false, std::memory_order_relaxed);
        st.inject_fired.store(false, std::memory_order_release);
        st.dormant_logged.store(false, std::memory_order_relaxed);
        st.dormant_pending.store(false, std::memory_order_release);
        st.standdown_pending.store(false, std::memory_order_release);
        st.stat_batches.store(0, std::memory_order_relaxed);
        st.stat_jobs.store(0, std::memory_order_relaxed);
        st.stat_bytes.store(0, std::memory_order_relaxed);
        st.stat_us.store(0, std::memory_order_relaxed);
        st.stat_pcie_updates.store(0, std::memory_order_relaxed);
        st.stat_gpu_timeouts.store(0, std::memory_order_relaxed);
        st.stat_gpu_overflows.store(0, std::memory_order_relaxed);
        st.stat_gpu_fallbacks.store(0, std::memory_order_relaxed);
        st.stat_dirty_fallbacks.store(0, std::memory_order_relaxed);
        st.stat_route_hits.store(0, std::memory_order_relaxed);
        st.stat_route_accesses.store(0, std::memory_order_relaxed);
        st.recent_route_hits.store(0, std::memory_order_relaxed);
        st.recent_route_accesses.store(0, std::memory_order_relaxed);
        st.last_recent_hit_rate_bps.store(-1, std::memory_order_release);
        st.stat_l2_reads.store(0, std::memory_order_relaxed);
        st.stat_host_reads.store(0, std::memory_order_relaxed);
        st.stat_l2_fence_fallbacks.store(0, std::memory_order_relaxed);
        st.stat_graph_invalidations.store(0, std::memory_order_relaxed);
        st.pregate_configured.store(false, std::memory_order_release);
        st.pregate_dormant.store(false, std::memory_order_release);
        st.pregate_busy_logged.store(false, std::memory_order_relaxed);
        st.pregate_total_cores.store(0, std::memory_order_relaxed);
        st.pregate_configured_threads.store(0, std::memory_order_relaxed);
        st.pregate_n_ovf_tables.store(0, std::memory_order_relaxed);
        st.pregate_max_decode_rows.store(4, std::memory_order_relaxed);
        st.pregate_l1_slots.store(0, std::memory_order_relaxed);
        st.pregate_l2_cap.store(0, std::memory_order_relaxed);
        st.pregate_total_experts.store(0, std::memory_order_relaxed);
        st.pregate_obs_calls.store(0, std::memory_order_relaxed);
        st.stat_route_l3_misses.store(0, std::memory_order_relaxed);
        st.stat_l2_miss_bytes.store(0, std::memory_order_relaxed);
        st.stat_l3_miss_bytes.store(0, std::memory_order_relaxed);
        st.recent_l2_miss_bytes.store(0, std::memory_order_relaxed);
        st.recent_l3_miss_bytes.store(0, std::memory_order_relaxed);
        st.recent_pregate_obs_calls.store(0, std::memory_order_relaxed);
        st.last_l2_milli_mib_per_tok.store(-1, std::memory_order_release);
        st.last_l3_milli_mib_per_tok.store(-1, std::memory_order_release);
        st.last_seen_ext_cpu_seq.store(0u, std::memory_order_relaxed);
        st.last_ext_cpu_busy_bps.store(0, std::memory_order_relaxed);
        st.last_avail_idle_cores.store(0, std::memory_order_relaxed);
        st.last_active_threads.store(0, std::memory_order_relaxed);
        st.last_pregate_l2_excess_milli.store(0, std::memory_order_relaxed);
        st.last_pregate_l3_excess_milli.store(0, std::memory_order_relaxed);
        st.stat_pregate_admits.store(0, std::memory_order_relaxed);
        st.stat_pregate_cpu_bench_calls.store(0, std::memory_order_relaxed);
        st.stat_no_idle_cores_yields.store(0, std::memory_order_relaxed);
        st.pregate_last_tier.store((int) MOE_CPU_PREGATE_TIER_NONE, std::memory_order_relaxed);
        st.pregate_bench_pending    = false;
        st.pregate_saved_in         = {};
        st.pregate_saved_ncols_x    = 0;
        st.pregate_saved_nrows_x    = 0;
        st.pregate_saved_row_stride = 0u;
        st.pregate_saved_lockstep   = 1;
        st.pregate_saved_link_gbs   = 0.0;
        st.wall_ticks_per_ms.store(0u, std::memory_order_relaxed);
        st.wall_ticks_queried.store(false, std::memory_order_release);
        st.v8_l3_fault_latch.store(false, std::memory_order_release);
        st.v8_tok_seq.store(0u, std::memory_order_relaxed);
        st.stat_l3_inplace_jobs.store(0, std::memory_order_relaxed);
        st.stat_l3_promote_ok.store(0, std::memory_order_relaxed);
        st.stat_l3_promote_skip_1hit.store(0, std::memory_order_relaxed);
        st.stat_l3_promote_skip_bw.store(0, std::memory_order_relaxed);
        st.stat_l3_host_rescues.store(0, std::memory_order_relaxed);
    }

    if (n_pages_to_free > 0 || fb_flags_to_free != nullptr || fb_flags_host_alloc_to_free != nullptr) {
        int prev_dev = -1;
        const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        (void) cudaSetDevice(ggml_cuda_get_physical_device(dev));
        // Synchronize the GPU BEFORE freeing any mapped doorbell page or the 16-byte VRAM fallback
        // flag array so no in-flight publish/wait_acc/fallback kernel can ever dereference them.
        (void) cudaDeviceSynchronize();
        for (int i = 0; i < n_pages_to_free; ++i) {
            if (page_allocs_to_free[i] != nullptr) {
                ggml_host_alloc_free(page_allocs_to_free[i]);
            }
        }
        if (fb_flags_to_free != nullptr) {
            (void) cudaFree(fb_flags_to_free);
        }
        if (fb_flags_host_alloc_to_free != nullptr) {
            ggml_host_alloc_free(fb_flags_host_alloc_to_free);
        }
        (void) cudaGetLastError();
        if (had_dev) {
            (void) cudaSetDevice(prev_dev);
        }
    }

    if (was_active) {
        g_active_dev_count.fetch_sub(1, std::memory_order_acq_rel);
    }
}

}  // namespace

// =================================================================================================
// Public API
// =================================================================================================

static std::atomic<int64_t> g_pool_cpu_ids_dirty_count{0};
static std::atomic<int64_t> g_pool_dev_staged_dirty[GGML_CUDA_MAX_DEVICES]{};

void moe_cpu_pool_cpu_ids_dirty_delta(int delta) {
    if (delta > 0) {
        g_pool_cpu_ids_dirty_count.fetch_add(delta, std::memory_order_release);
    } else if (delta < 0) {
        int64_t cur = g_pool_cpu_ids_dirty_count.load(std::memory_order_acquire);
        while (cur > 0 && !g_pool_cpu_ids_dirty_count.compare_exchange_weak(
                cur, cur - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        }
    }
}

void moe_cpu_pool_staged_dirty_delta(int device, int delta) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || delta == 0) {
        return;
    }
    if (delta > 0) {
        g_pool_dev_staged_dirty[device].fetch_add(delta, std::memory_order_release);
    } else {
        int64_t cur = g_pool_dev_staged_dirty[device].load(std::memory_order_acquire);
        while (cur > 0 && !g_pool_dev_staged_dirty[device].compare_exchange_weak(
                cur, cur - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        }
    }
}

bool moe_cpu_pool_any_dirty_cpu_ids() {
    return g_pool_cpu_ids_dirty_count.load(std::memory_order_acquire) > 0;
}

bool moe_cpu_pool_device_has_staged_dirty_cpu_ids(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    return g_pool_dev_staged_dirty[device].load(std::memory_order_acquire) > 0;
}

bool moe_cpu_pool_disabled_by_env() {
    return get_env_config().mode == MOE_CPU_POOL_OFF;
}

bool moe_cpu_pool_l2_only() {
    return get_env_config().l2_only;
}

bool moe_cpu_pool_devremap_enabled() {
    return get_env_config().devremap;
}

bool moe_cpu_pool_any_active() {
    return g_active_dev_count.load(std::memory_order_acquire) > 0;
}

bool moe_cpu_pool_device_faulted(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    (void) check_device_faulted_atomic(st, device);
    const int n = st.n_stream_slots.load(std::memory_order_acquire);
    if (n <= 0) {
        return false;
    }
    for (int si = 0; si < n; ++si) {
        if (st.slots[si].faulted.load(std::memory_order_acquire)) {
            return true;
        }
    }
    return false;
}

bool moe_cpu_pool_device_active(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!st.active.load(std::memory_order_acquire)) {
        return false;
    }
    // 17kperf v6: when settled in clean STEADY_DMA_ONLY (zero CPU publish/wait nodes in graph),
    // skip polling mapped PCIe doorbell page->failed_flag on every MoE layer dispatch.
    if (st.oracle_settled_dma_only.load(std::memory_order_acquire)) {
        return true;
    }
    if (check_device_faulted_atomic(st, device)) {
        return false;
    }
    return st.active.load(std::memory_order_acquire);
}

moe_cpu_coop_route moe_cpu_pool_device_coop_route(int device, ggml_type wtype) {
    return moe_cpu_pool_task_route_for_device(device, moe_cpu_pool_qtype_from_ggml(wtype)).coop_route;
}

double moe_cpu_pool_get_pcie_frac(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 1.0;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!moe_cpu_pool_device_active(device)) {
        return 1.0;
    }
    const uint32_t q16 = st.live_pcie_q16_shadow.load(std::memory_order_acquire);
    if (q16 >= 65536u) {
        return 1.0;
    }
    return (double) q16 / 65536.0;
}

const uint32_t * moe_cpu_pool_pcie_q16_dev_ptr(int device, void * stream) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    // P2-1/P3-4: nullptr whenever inactive, settled in STEADY_DMA_ONLY, or the stream has no usable
    // (non-faulted, non-overflow) slot; page_dev_atomic is loaded under st.mu.
    if (!st.active.load(std::memory_order_acquire) ||
        st.oracle_steady_dma_only.load(std::memory_order_acquire) ||
        check_device_faulted_atomic(st, device)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    const int si = resolve_usable_stream_slot_locked(device, st, stream, /*allow_alloc=*/true);
    if (si < 0) {
        return nullptr;
    }
    moe_cpu_doorbell_page * page_dev = st.slots[si].page_dev_atomic.load(std::memory_order_acquire);
    return page_dev != nullptr ? &page_dev->live_pcie_q16 : nullptr;
}

bool moe_cpu_pool_stream_ready(int device, void * stream) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!st.active.load(std::memory_order_acquire) || check_device_faulted_atomic(st, device)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    return resolve_usable_stream_slot_locked(device, st, stream, /*allow_alloc=*/true) >= 0;
}

bool moe_cpu_pool_stream_active_for_capture(int device, void * stream) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (st.oracle_steady_dma_only.load(std::memory_order_acquire)) {
        return false;   // B1: STEADY_DMA_ONLY graphs capture zero CPU-pool nodes / mapped atomic reads
    }
    return moe_cpu_pool_stream_ready(device, stream);
}

bool moe_cpu_pool_steady_dma_only(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    return g_devs_ptr()[device].oracle_steady_dma_only.load(std::memory_order_acquire);
}

bool moe_cpu_pool_settled_dma_only(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    return g_devs_ptr()[device].oracle_settled_dma_only.load(std::memory_order_acquire);
}

bool moe_cpu_pool_pregate_dormant(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    return g_devs_ptr()[device].pregate_dormant.load(std::memory_order_acquire);
}

bool moe_cpu_pool_pass_begin_fast_skip(int device) {
    if (!moe_cpu_pool_any_active() || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return true;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!st.active.load(std::memory_order_acquire)) {
        return true;
    }
    if (st.oracle_settled_fast_eligible.load(std::memory_order_acquire) &&
        !st.oracle_enter_dma_pending.load(std::memory_order_acquire) &&
        !st.dormant_pending.load(std::memory_order_acquire) &&
        !st.standdown_pending.load(std::memory_order_acquire)) {
        const uint32_t c    = st.settled_pass_skip_ctr.fetch_add(1u, std::memory_order_relaxed);
        const uint32_t mask = st.settled_pass_skip_mask.load(std::memory_order_relaxed);
        // Adaptive stride: 1 in 64 splits for fast-pass graphs (<= 2.5 ms/pass), 1 in 16 otherwise,
        // keeping cohort heartbeats <= 240 ms while eliminating up to 98.4% of per-split node scans/locks.
        if ((c & mask) != 0u) {
            st.settled_skipped_passes.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    return false;
}

const uint32_t * moe_cpu_pool_always_fallback_flag_dev(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    std::lock_guard<std::mutex> lk(st.mu);
    return st.fb_flags_vram != nullptr ? &st.fb_flags_vram[kMaxStreamSlots] : nullptr;
}

void moe_cpu_pool_note_dirty_fallback(int device, void * stream) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    const int64_t n = st.stat_dirty_fallbacks.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1) {
        GGML_LOG_WARN("moe_cpu_pool: dev %d triggered fail-safe GPU fallback for dirty cpu_ids_dev "
                      "(staging masked -1 before compute skipped publish)\n", device);
    }
    if (stream != nullptr && stream_is_capturing((cudaStream_t) stream)) {
        invalidate_device_graph(st, device, "dirty_fallback_capture");
    }
}

static constexpr int64_t kRecentHitWindowMinSamples = 2048;
static constexpr int64_t kRecentHitWindowRollAt     = 4096;

static double get_recent_hit_rate(moe_cpu_dev_state & st, int64_t * samples_out = nullptr) noexcept {
    const int64_t r_acc = st.recent_route_accesses.load(std::memory_order_relaxed);
    if (r_acc >= kRecentHitWindowMinSamples) {
        const int64_t r_hits = st.recent_route_hits.load(std::memory_order_relaxed);
        if (samples_out != nullptr) {
            *samples_out = r_acc;
        }
        return moe_cpu_pool_clamp01((double) r_hits / (double) r_acc);
    }
    const int32_t last_bps = st.last_recent_hit_rate_bps.load(std::memory_order_acquire);
    if (last_bps >= 0) {
        if (samples_out != nullptr) {
            *samples_out = kRecentHitWindowRollAt;
        }
        return moe_cpu_pool_clamp01((double) last_bps * 1e-4);
    }
    const int64_t acc = st.stat_route_accesses.load(std::memory_order_relaxed);
    if (samples_out != nullptr) {
        *samples_out = acc;
    }
    if (acc >= kRecentHitWindowMinSamples) {
        const int64_t hits = st.stat_route_hits.load(std::memory_order_relaxed);
        return moe_cpu_pool_clamp01((double) hits / (double) acc);
    }
    return -1.0;
}

static void snapshot_pregate_traffic(
        const moe_cpu_dev_state & st,
        double &                  l2_mib_per_tok_out,
        double &                  l3_mib_per_tok_out,
        double &                  cum_l2_mib_out,
        double &                  cum_l3_mib_out,
        int64_t &                 est_tokens_out) noexcept {
    moe_cpu_pool_pregate_traffic_state s{};
    s.n_ovf_tables     = (int64_t) std::max(1, st.pregate_n_ovf_tables.load(std::memory_order_relaxed));
    s.max_decode_rows  = (int64_t) std::max(1, st.pregate_max_decode_rows.load(std::memory_order_relaxed));
    s.obs_calls        = st.pregate_obs_calls.load(std::memory_order_relaxed);
    s.l3_misses        = st.stat_route_l3_misses.load(std::memory_order_relaxed);
    s.l2_miss_bytes    = st.stat_l2_miss_bytes.load(std::memory_order_relaxed);
    s.l3_miss_bytes    = st.stat_l3_miss_bytes.load(std::memory_order_relaxed);
    s.recent_obs_calls = st.recent_pregate_obs_calls.load(std::memory_order_relaxed);
    s.recent_l2_bytes  = st.recent_l2_miss_bytes.load(std::memory_order_relaxed);
    s.recent_l3_bytes  = st.recent_l3_miss_bytes.load(std::memory_order_relaxed);
    s.last_l2_milli    = st.last_l2_milli_mib_per_tok.load(std::memory_order_acquire);
    s.last_l3_milli    = st.last_l3_milli_mib_per_tok.load(std::memory_order_acquire);
    moe_cpu_pool_pregate_snapshot(
            s, l2_mib_per_tok_out, l3_mib_per_tok_out, cum_l2_mib_out, cum_l3_mib_out, est_tokens_out);
}

bool moe_cpu_pool_observe_routing_hits_ex(
        int     device,
        int64_t vram_hits,
        int64_t l3_misses,
        int64_t total_accesses,
        int64_t l2_miss_bytes,
        int64_t l3_miss_bytes,
        int64_t n_tok) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!st.active.load(std::memory_order_acquire) || check_device_faulted_atomic(st, device)) {
        return false;
    }
    if (total_accesses > 0) {
        const int64_t hits = st.stat_route_hits.fetch_add(vram_hits, std::memory_order_relaxed) + vram_hits;
        const int64_t acc  = st.stat_route_accesses.fetch_add(total_accesses, std::memory_order_relaxed) + total_accesses;
        (void) st.recent_route_hits.fetch_add(vram_hits, std::memory_order_relaxed);
        const int64_t r_acc = st.recent_route_accesses.fetch_add(total_accesses, std::memory_order_relaxed) + total_accesses;
        if (r_acc >= kRecentHitWindowRollAt) {
            int64_t expected = r_acc;
            if (st.recent_route_accesses.compare_exchange_strong(
                    expected, 0, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                const int64_t snap_hits = st.recent_route_hits.exchange(0, std::memory_order_acq_rel);
                const double  rate      = (expected > 0)
                    ? moe_cpu_pool_clamp01((double) snap_hits / (double) expected)
                    : 0.0;
                st.last_recent_hit_rate_bps.store((int32_t) (rate * 10000.0 + 0.5), std::memory_order_release);
            }
        }

        // v7-pregate: passive physical cold-traffic bytes tracking (zero GPU sync, zero worker wakeups).
        // Strictly isolate prefill batches (`n_tok <= 0 || n_tok > max_decode_rows`) and account by real `n_tok`.
        const int64_t max_dec_rows = (int64_t) std::max(1, st.pregate_max_decode_rows.load(std::memory_order_relaxed));
        if (moe_cpu_pool_pregate_ntok_in_decode_band(n_tok, max_dec_rows)) {
            (void) st.pregate_obs_calls.fetch_add(n_tok, std::memory_order_relaxed);
            if (l3_misses > 0) {
                (void) st.stat_route_l3_misses.fetch_add(l3_misses, std::memory_order_relaxed);
            }
            if (l2_miss_bytes > 0) {
                (void) st.stat_l2_miss_bytes.fetch_add(l2_miss_bytes, std::memory_order_relaxed);
                (void) st.recent_l2_miss_bytes.fetch_add(l2_miss_bytes, std::memory_order_relaxed);
            }
            if (l3_miss_bytes > 0) {
                (void) st.stat_l3_miss_bytes.fetch_add(l3_miss_bytes, std::memory_order_relaxed);
                (void) st.recent_l3_miss_bytes.fetch_add(l3_miss_bytes, std::memory_order_relaxed);
            }
            const int64_t ovf       = (int64_t) std::max(1, st.pregate_n_ovf_tables.load(std::memory_order_relaxed));
            const int64_t roll_obs  = ovf * 64;
            const int64_t cur_r_obs = st.recent_pregate_obs_calls.fetch_add(n_tok, std::memory_order_relaxed) + n_tok;
            if (cur_r_obs >= roll_obs) {
                int64_t exp_obs = cur_r_obs;
                if (st.recent_pregate_obs_calls.compare_exchange_strong(
                        exp_obs, 0, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    const int64_t snap_l2 = st.recent_l2_miss_bytes.exchange(0, std::memory_order_acq_rel);
                    const int64_t snap_l3 = st.recent_l3_miss_bytes.exchange(0, std::memory_order_acq_rel);
                    const double  toks    = std::max(1.0, (double) exp_obs / (double) ovf);
                    constexpr double kInvMiB = 1.0 / (1024.0 * 1024.0);
                    const double  l2_m    = ((double) snap_l2 * kInvMiB) / toks;
                    const double  l3_m    = ((double) snap_l3 * kInvMiB) / toks;
                    st.last_l2_milli_mib_per_tok.store((int64_t) (l2_m * 1000.0 + 0.5), std::memory_order_release);
                    st.last_l3_milli_mib_per_tok.store((int64_t) (l3_m * 1000.0 + 0.5), std::memory_order_release);
                }
            }
        }

        if (!st.pregate_dormant.load(std::memory_order_acquire)) {
            const moe_cpu_pool_config & cfg = get_env_config();
            const moe_cpu_pool_thresholds thr{};
            if (moe_cpu_pool_should_enter_runtime_dormancy(cfg.mode, hits, acc, thr)) {
                // Defer healthy dormancy flip to moe_cpu_pool_pass_end so earlier tables in the
                // same multi-table split that already uploaded -1 GPU masks still execute their
                // publish/wait kernels consistently.
                st.dormant_pending.store(true, std::memory_order_release);
            }
        }
    }
    return st.active.load(std::memory_order_acquire) && !check_device_faulted_atomic(st, device);
}

bool moe_cpu_pool_observe_routing_hits(int device, int64_t vram_hits, int64_t total_accesses) {
    return moe_cpu_pool_observe_routing_hits_ex(device, vram_hits, 0, total_accesses, 0, 0);
}

void moe_cpu_pool_mark_device_fault(int device, const char * reason) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    {
        // P2-2: fault latch + live_pcie_q16=65536u under st.mu (serialized with broadcasts).
        std::lock_guard<std::mutex> lk(st.mu);
        const int n = st.slot_table.n_slots;
        for (int si = 0; si < n; ++si) {
            moe_cpu_stream_slot & slot = st.slots[si];
            moe_cpu_doorbell_page * page = slot.page_host_atomic.load(std::memory_order_acquire);
            if (page != nullptr) {
                __atomic_store_n(&page->live_pcie_q16, 65536u, __ATOMIC_RELEASE);
                __atomic_store_n(&page->failed_flag, 1u, __ATOMIC_RELEASE);
            }
            slot.faulted.store(true, std::memory_order_release);
        }
    }
    if (!st.fault_logged.exchange(true, std::memory_order_acq_rel)) {
        GGML_LOG_ERROR("moe_cpu_pool: dev %d fail-closed fault (%s); disabling CPU-miss pool on this device\n",
                       device, reason != nullptr ? reason : "unknown");
    }
    deactivate_device_atomic(st, device);
}

static double run_or_fetch_cpu_bench_unlocked(
        int                 device,
        moe_cpu_dev_state & st,
        moe_cpu_qtype       qtype,
        int                 worker_threads,
        int                 sample_ncols_x,
        int                 sample_nrows_x,
        size_t              sample_row_stride,
        int                 eff_lockstep) {
    const bool use_geom_bench = (eff_lockstep > 1 && sample_nrows_x > 0 && sample_ncols_x >= 256);
    const int  bench_cols = (sample_ncols_x >= 256)
        ? std::min(8192, (sample_ncols_x / 256) * 256)
        : 2048;
    const int    bench_rows   = use_geom_bench ? sample_nrows_x : 0;
    const size_t bench_stride = use_geom_bench ? sample_row_stride : 0u;
    const moe_cpu_task_route bench_route = moe_cpu_pool_task_route_for_device(device, qtype);
    const bool               bench_avx2  = use_avx2_runtime();
    const moe_cpu_bench_cache_key bench_key{
        bench_route.coop_route,
        qtype,
        bench_route.q4k_order,
        bench_route.iq_order,
        bench_route.q6k_order,
        bench_route.q80_order,
        worker_threads,
        bench_cols,
        bench_avx2,
        bench_rows,
        bench_stride,
    };
    // Serialize micro-bench execution outside st.mu/g_cohort_mu so concurrent dual-GPU lazy
    // admission runs the 48 MiB benchmark strictly once (shared via g_bench_cache_ref).
    std::lock_guard<std::mutex> blk(g_bench_exec_mu);
    {
        std::lock_guard<std::mutex> ilk(g_init_mu);
        for (const auto & e : g_bench_cache_ref()) {
            if (moe_cpu_bench_cache_key_eq(e.key, bench_key)) {
                return e.gbs;
            }
        }
    }
    double bench_gbs = 0.0;
    std::unique_ptr<moe_cpu_worker_pool> bench_pool(new (std::nothrow) moe_cpu_worker_pool());
    if (bench_pool) {
        bench_pool->configure_threads(worker_threads);
        if (use_geom_bench) {
            bench_gbs = moe_cpu_pool_micro_bench_geometry_gbs<moe_cpu_gemv_task>(
                    *bench_pool, qtype, bench_cols, bench_rows, bench_stride,
                    bench_avx2, moe_cpu_row_bytes_for_qtype, 2, 16, 3,
                    bench_route.q4k_order, bench_route.iq_order,
                    bench_route.q6k_order, bench_route.q80_order);
        } else {
            bench_gbs = moe_cpu_pool_micro_bench_gbs<moe_cpu_gemv_task>(
                    *bench_pool, qtype, bench_cols, bench_avx2,
                    moe_cpu_row_bytes_for_qtype, (size_t) (48u << 20), 2,
                    bench_route.q4k_order, bench_route.iq_order,
                    bench_route.q6k_order, bench_route.q80_order);
        }
        st.stat_pregate_cpu_bench_calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (bench_gbs > 0.0) {
        std::lock_guard<std::mutex> ilk(g_init_mu);
        g_bench_cache_ref().push_back({ bench_key, bench_gbs });
    }
    return bench_gbs;
}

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
        int       sample_ncols_x,
        int       sample_nrows_x,
        size_t    sample_row_stride,
        int       expected_active_devs,
        int       lockstep_devs,
        int64_t   l1_slots,
        int64_t   l2_cold_cap,
        int64_t   total_experts) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    struct configure_scope_guard {
        configure_scope_guard() noexcept { g_configuring_devs.fetch_add(1, std::memory_order_seq_cst); }
        ~configure_scope_guard() noexcept { g_configuring_devs.fetch_sub(1, std::memory_order_seq_cst); }
    } cfg_guard;
    const moe_cpu_pool_config & cfg = get_env_config();
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    (void) expected_active_devs;
    const int est_active = std::max(1,
            g_active_dev_count.load(std::memory_order_acquire) +
            (st.active.load(std::memory_order_acquire) ? 0 : 1));
    const int eff_lockstep = lockstep_devs > 1 ? lockstep_devs : 1;
    const unsigned hc      = std::thread::hardware_concurrency();
    const int host_cores   = hc > 0u ? (int) hc : 1;

    moe_cpu_pool_activation_input in{};
    in.cfg                   = cfg;
    in.n_overflow_tables     = n_overflow_tables;
    in.vram_residency_frac   = vram_residency_frac;
    in.runtime_hit_rate      = runtime_hit_rate;
    in.runtime_accesses      = runtime_accesses;
    in.link_gbs              = link_gbs;
    in.commit_headroom_bytes = commit_headroom_bytes;
    in.discrete_gpu          = discrete_gpu;
    in.gtt_arena             = gtt_arena;
    in.qtype                 = moe_cpu_pool_qtype_from_ggml(sample_qtype);
    in.active_devices        = est_active;
    in.lockstep_devs         = eff_lockstep;

    moe_cpu_pool_activation_plan plan = moe_cpu_pool_plan_activation(in);

    if (plan.dormant || !plan.enabled) {
        // Stay completely dormant: zero threads created, zero micro-bench, zero mapped pages allocated.
        deactivate_device_atomic(st, device);
        return false;
    }

    const bool use_oracle     = (cfg.mode == MOE_CPU_POOL_AUTO && !cfg.pcie_frac_explicit);
    const bool enable_pregate = (use_oracle && !cfg.pregate_disable && cfg.pregate.enabled);

    // v7-pregate zero-tax lazy startup: in AUTO mode (unless MOE_CPU_PREGATE_DISABLE=1), record
    // static tier counts and enter MOE_CPU_ORACLE_PREGATE_DORMANT (pcie_frac=1.0). Do NOT run
    // cpu_bench(), do NOT wake worker threads, and do NOT spawn dispatcher until cold traffic &
    // idle-core gates admit! Returns true so moe-expert-cache.cu pre-allocates cpu_ids_dev once
    // for 100% HIP-Graph stable pointer safety.
    if (enable_pregate) {
        bool newly_dormant_init = false;
        {
            std::lock_guard<std::mutex> lk(st.mu);
            const bool was_active = st.active.load(std::memory_order_acquire);
            st.pregate_configured.store(true, std::memory_order_release);
            st.pregate_n_ovf_tables.store(std::max(1, n_overflow_tables), std::memory_order_relaxed);
            st.pregate_max_decode_rows.store(std::max(1, in.thr.batch_dma_max_rows), std::memory_order_relaxed);
            st.pregate_l1_slots.store(std::max<int64_t>(0, l1_slots), std::memory_order_relaxed);
            st.pregate_l2_cap.store(std::max<int64_t>(0, l2_cold_cap), std::memory_order_relaxed);
            st.pregate_total_experts.store(std::max<int64_t>(0, total_experts), std::memory_order_relaxed);
            st.pregate_total_cores.store(host_cores, std::memory_order_relaxed);
            st.pregate_configured_threads.store(plan.worker_threads, std::memory_order_relaxed);
            if (!was_active) {
                st.pregate_bench_pending    = plan.self_calibrate;
                st.pregate_saved_in         = in;
                st.pregate_saved_ncols_x    = sample_ncols_x;
                st.pregate_saved_nrows_x    = sample_nrows_x;
                st.pregate_saved_row_stride = sample_row_stride;
                st.pregate_saved_lockstep   = eff_lockstep;
                st.pregate_saved_link_gbs   = link_gbs;
                st.fault_logged.store(false, std::memory_order_relaxed);
                st.inject_fired.store(false, std::memory_order_release);
                st.dormant_logged.store(false, std::memory_order_relaxed);
                st.dormant_pending.store(false, std::memory_order_release);
                st.standdown_pending.store(false, std::memory_order_release);
                st.live_pcie_q16_shadow.store(65536u, std::memory_order_release);
                moe_cpu_pool_oracle_params oparams{};
                oparams.pregate = cfg.pregate;
                st.oracle.configure(true, plan.initial_pcie_frac, in.thr.batch_dma_max_rows,
                                    0.0, link_gbs, oparams, est_active);
                st.oracle.set_pregate_host_budget(host_cores, plan.worker_threads);
                const int64_t l3_cap = std::max<int64_t>(0, total_experts - l1_slots - l2_cold_cap);
                st.oracle.set_pregate_static_counts(l1_slots, l2_cold_cap, total_experts, n_overflow_tables);
                (void) l3_cap;
                st.oracle_active.store(true, std::memory_order_release);
                st.oracle_steady_dma_only.store(true, std::memory_order_release);
                st.oracle_settled_dma_only.store(false, std::memory_order_release);
                st.oracle_settled_fast_eligible.store(false, std::memory_order_release);
                st.pregate_dormant.store(true, std::memory_order_release);
                st.oracle_enter_dma_pending.store(false, std::memory_order_release);
                st.oracle_enter_dma_peer_mask.store(0u, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> clk(g_cohort_mu);
                    g_cohort_coord.register_dev(device, steady_now_ns());
                    g_cohort_coord.set_pregate_dormant(device, true);
                }
                if (!st.active.exchange(true, std::memory_order_acq_rel)) {
                    (void) g_active_dev_count.fetch_add(1, std::memory_order_acq_rel);
                }
                newly_dormant_init = true;
            } else {
                if (link_gbs > 0.0) {
                    st.pregate_saved_link_gbs = link_gbs;
                    st.calibrator.set_link_gbs(link_gbs);
                    st.oracle.set_link_gbs(link_gbs);
                }
                st.oracle.set_pregate_host_budget(host_cores, plan.worker_threads);
                st.oracle.set_pregate_static_counts(l1_slots, l2_cold_cap, total_experts, n_overflow_tables);
            }
        }
        if (newly_dormant_init) {
            const int64_t l3_cap = std::max<int64_t>(0, total_experts - l1_slots - l2_cold_cap);
            GGML_LOG_INFO("moe_cpu_pool: dev %d pregate_dormant_init (l1=%lld l2_cap=%lld l3_cap=%lld tot_exp=%lld "
                          "cores=%d pool_threads=%d reserve=%d min_idle=%d low_prio=%s "
                          "l3_min=%.1fMiB/t/%.0fMiB/+%.0f%%/exc=%.0fMiB l2_min=%.1fMiB/t/%.0fMiB/+%.0f%%/exc=%.0fMiB)\n",
                          device, (long long) l1_slots, (long long) l2_cold_cap, (long long) l3_cap,
                          (long long) total_experts, host_cores, plan.worker_threads,
                          cfg.pregate.reserve_cores, cfg.pregate.min_idle_cores,
                          cfg.low_prio ? "on" : "off",
                          cfg.pregate.l3_min_mib_per_tok, cfg.pregate.l3_min_cum_mib,
                          cfg.pregate.l3_min_gain * 100.0, cfg.pregate.l3_excess_trigger_mib,
                          cfg.pregate.l2_min_mib_per_tok, cfg.pregate.l2_min_cum_mib,
                          cfg.pregate.l2_min_gain * 100.0, cfg.pregate.l2_excess_trigger_mib);
        }
        return true;
    }

    // Legacy / MOE_CPU_PREGATE_DISABLE=1 / explicit fixed-frac path: run startup cpu_bench immediately.
    double bench_gbs = 0.0;
    if (plan.self_calibrate) {
        bench_gbs = run_or_fetch_cpu_bench_unlocked(
                device, st, in.qtype, plan.worker_threads,
                sample_ncols_x, sample_nrows_x, sample_row_stride, eff_lockstep);
        if (bench_gbs > 0.0) {
            in.cpu_bench_gbs = bench_gbs;
            plan             = moe_cpu_pool_plan_activation(in);
        }
    }

    bool newly_armed  = false;
    int  total_active = est_active;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (!ensure_device_ready_locked(device, st, plan.worker_threads, plan.worker_threads)) {
            GGML_LOG_WARN("moe_cpu_pool: dev %d failed to allocate <64 KiB mapped doorbell page; staying dormant\n",
                          device);
            return false;
        }

        const bool was_active = st.active.load(std::memory_order_acquire);
        st.fault_logged.store(false, std::memory_order_relaxed);
        st.inject_fired.store(false, std::memory_order_release);
        st.dormant_logged.store(false, std::memory_order_relaxed);
        st.dormant_pending.store(false, std::memory_order_release);
        st.standdown_pending.store(false, std::memory_order_release);
        {
            // P3-2: clean (re-)arm clears abort/failed flags AND per-slot fault isolation BEFORE the
            // live_pcie_q16 broadcast, so a previously faulted slot receives the fresh init value.
            const int n_slots = st.n_stream_slots.load(std::memory_order_acquire);
            for (int si = 0; si < n_slots; ++si) {
                moe_cpu_doorbell_page * page = st.slots[si].page_host_atomic.load(std::memory_order_acquire);
                if (page != nullptr) {
                    __atomic_store_n(&page->abort_flag, 0u, __ATOMIC_RELEASE);
                    __atomic_store_n(&page->failed_flag, 0u, __ATOMIC_RELEASE);
                }
                st.slots[si].faulted.store(false, std::memory_order_release);
            }
        }
        if (!was_active) {
            // When the AUTO wall-step oracle is active, calibrator runs with force_cpu_on=true so
            // only the wall-step oracle decides DMA-only stand-down (single authority).
            // Clean-graph-first: WARMUP starts in clean-DMA mode (oracle_steady_dma_only=true).
            st.calibrator.configure(plan, link_gbs, /*force_cpu_on=*/(cfg.mode == MOE_CPU_POOL_FORCE || use_oracle));
            st.oracle.configure(use_oracle, plan.initial_pcie_frac, in.thr.batch_dma_max_rows,
                                bench_gbs, link_gbs, {}, est_active);
            st.oracle_active.store(use_oracle, std::memory_order_release);
            st.oracle_steady_dma_only.store(use_oracle, std::memory_order_release);
            st.oracle_settled_dma_only.store(false, std::memory_order_release);
            st.oracle_settled_fast_eligible.store(false, std::memory_order_release);
            st.settled_pass_skip_mask.store(15u, std::memory_order_relaxed);
            st.settled_pass_skip_ctr.store(0u, std::memory_order_relaxed);
            st.settled_skipped_passes.store(0, std::memory_order_relaxed);
            st.oracle_enter_dma_pending.store(false, std::memory_order_release);
            st.oracle_enter_dma_peer_mask.store(0u, std::memory_order_release);
            if (use_oracle) {
                std::lock_guard<std::mutex> clk(g_cohort_mu);
                g_cohort_coord.register_dev(device, steady_now_ns());
            }
            const uint32_t init_q16 = use_oracle
                ? st.oracle.live_pcie_q16()
                : moe_cpu_pool_pcie_frac_to_q16(plan.initial_pcie_frac);
            store_live_pcie_q16_locked(st, init_q16);
        } else {
            if (link_gbs > 0.0) {
                st.calibrator.set_link_gbs(link_gbs);
                st.oracle.set_link_gbs(link_gbs);
            }
            // Re-sync live_pcie_q16 on any slot just cleared from fault isolation.
            store_live_pcie_q16_locked(st, st.live_pcie_q16_shadow.load(std::memory_order_acquire));
        }
        if (!st.active.exchange(true, std::memory_order_acq_rel)) {
            newly_armed  = true;
            total_active = g_active_dev_count.fetch_add(1, std::memory_order_acq_rel) + 1;
            const double init_frac = use_oracle ? st.oracle.cand_pcie_frac() : plan.initial_pcie_frac;
            if (plan.self_calibrate && bench_gbs > 0.0) {
                GGML_LOG_INFO("moe_cpu_pool: dev %d cpu_bench=%.1f GB/s (qtype=%d, threads=%d, link=%.1f GB/s, devs=%d) -> init pcie_frac=%.2f\n",
                              device, bench_gbs, (int) in.qtype, plan.worker_threads, link_gbs, total_active, init_frac);
            }
            GGML_LOG_INFO("moe_cpu_pool: dev %d armed (%s, threads=%d, pcie_frac=%.2f, l2_only=%s, avx2=%s, doorbell=%zu B)\n",
                          device, plan.reason, plan.worker_threads, init_frac,
                          cfg.l2_only ? "on" : "off", use_avx2_runtime() ? "yes" : "scalar",
                          sizeof(moe_cpu_doorbell_page));
        }
    }
    if (newly_armed && total_active > 1) {
        // Propagate updated active_devices to already-armed peer GPUs still in clean WARMUP/BASE
        // and log real peer-rescale state transitions outside peer.mu.
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            if (d == device) {
                continue;
            }
            moe_cpu_dev_state & peer = g_devs_ptr()[d];
            bool   did_rescale = false;
            int    prev_devs   = 1;
            double prev_frac   = 0.0;
            double new_frac    = 0.0;
            double peff        = 0.0;
            double plink       = 0.0;
            {
                std::lock_guard<std::mutex> plk(peer.mu);
                if (peer.active.load(std::memory_order_acquire) && peer.oracle.enabled()) {
                    prev_devs = peer.oracle.active_devices();
                    prev_frac = peer.oracle.cand_pcie_frac();
                    peer.oracle.set_active_devices(total_active);
                    peff  = peer.oracle.effective_cpu_gbs();
                    plink = peer.calibrator.link_gbs();
                    const auto ps = peer.oracle.state();
                    if (ps == MOE_CPU_ORACLE_WARMUP || ps == MOE_CPU_ORACLE_CLEAN_DMA_BASE) {
                        if (plink > 0.0 && peff > 0.0) {
                            peer.oracle.set_cand_pcie_frac(moe_cpu_pool_pcie_share(plink, peff));
                        }
                    }
                    new_frac    = peer.oracle.cand_pcie_frac();
                    did_rescale = (total_active != prev_devs);
                }
            }
            if (did_rescale) {
                GGML_LOG_INFO("moe_cpu_pool: dev %d peer rescale (devs=%d->%d, eff_cpu=%.1f GB/s, link=%.1f GB/s) -> init pcie_frac=%.2f->%.2f\n",
                              d, prev_devs, total_active, peff, plink, prev_frac, new_frac);
            }
        }
    }
    return true;
}

static void complete_pregate_admission_unlocked(
        int                                    device,
        moe_cpu_dev_state &                    st,
        const moe_cpu_pool_oracle_decision &   dec,
        const moe_cpu_pool_pregate_telemetry & telem,
        bool                                   is_peer) {
    bool                          need_bench = false;
    moe_cpu_pool_activation_input saved_in{};
    int                           ncols_x    = 0;
    int                           nrows_x    = 0;
    size_t                        row_stride = 0u;
    int                           lockstep   = 1;
    double                        link_gbs   = 0.0;
    int                           cfg_t      = 1;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        need_bench = st.pregate_bench_pending;
        saved_in   = st.pregate_saved_in;
        ncols_x    = st.pregate_saved_ncols_x;
        nrows_x    = st.pregate_saved_nrows_x;
        row_stride = st.pregate_saved_row_stride;
        lockstep   = st.pregate_saved_lockstep;
        link_gbs   = st.pregate_saved_link_gbs;
        cfg_t      = std::max(1, st.pregate_configured_threads.load(std::memory_order_relaxed));
    }
    const int raw_eff     = dec.active_threads > 0 ? dec.active_threads : 1;
    const int eff_threads = std::max(1, std::min(cfg_t, raw_eff));
    int bench_threads     = 0;
    double bench_gbs      = 0.0;
    if (need_bench) {
        bench_threads = eff_threads;
        bench_gbs = run_or_fetch_cpu_bench_unlocked(
                device, st, saved_in.qtype, eff_threads, ncols_x, nrows_x, row_stride, lockstep);
    }
    bool ready_ok = false;
    double init_frac = 0.25;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (!st.active.load(std::memory_order_acquire)) {
            return;
        }
        ready_ok = ensure_device_ready_locked(device, st, cfg_t, eff_threads);
        if (ready_ok) {
            const int n_slots = st.n_stream_slots.load(std::memory_order_acquire);
            for (int si = 0; si < n_slots; ++si) {
                moe_cpu_doorbell_page * page = st.slots[si].page_host_atomic.load(std::memory_order_acquire);
                if (page != nullptr) {
                    __atomic_store_n(&page->abort_flag, 0u, __ATOMIC_RELEASE);
                    __atomic_store_n(&page->failed_flag, 0u, __ATOMIC_RELEASE);
                }
                st.slots[si].faulted.store(false, std::memory_order_release);
            }
            const int cur_active = std::max(1, g_active_dev_count.load(std::memory_order_acquire));
            saved_in.active_devices = cur_active;
            if (bench_gbs > 0.0) {
                saved_in.cpu_bench_gbs = bench_gbs;
            }
            const moe_cpu_pool_activation_plan plan = moe_cpu_pool_plan_activation(saved_in);
            st.calibrator.configure(plan, link_gbs, /*force_cpu_on=*/true);
            st.oracle.complete_pregate_bench(bench_gbs, plan.initial_pcie_frac, cur_active);
            init_frac = st.oracle.cand_pcie_frac();
            st.pregate_bench_pending = false;
            st.pregate_dormant.store(false, std::memory_order_release);
            st.pregate_busy_logged.store(false, std::memory_order_relaxed);
            st.pregate_last_tier.store((int) dec.pregate_tier, std::memory_order_relaxed);
            st.stat_pregate_admits.fetch_add(1, std::memory_order_relaxed);
            st.last_active_threads.store(eff_threads, std::memory_order_relaxed);
            store_live_pcie_q16_locked(st, st.oracle.live_pcie_q16());
        }
    }
    if (!ready_ok) {
        GGML_LOG_WARN("moe_cpu_pool: dev %d lazy pregate admission failed to allocate doorbell page; staying dormant\n",
                      device);
        deactivate_device_atomic(st, device);
        return;
    }
    GGML_LOG_INFO("moe_cpu_pool: dev %d pregate_admit tier=%s l2_mib_per_tok=%.1f l3_mib_per_tok=%.1f "
                  "cum_l2_cold_mib=%.1f cum_l3_cold_mib=%.1f l2_exc=%.1f l3_exc=%.1f est_tokens=%lld ext_cpu=%.3f "
                  "avail_idle_cores=%d active_threads=%d bench_threads=%d min_gain=%.3f cpu_bench=%.1f GB/s init_pcie_frac=%.2f%s\n",
                  device, moe_cpu_pool_pregate_tier_name(dec.pregate_tier),
                  telem.l2_mib_per_tok, telem.l3_mib_per_tok,
                  telem.cum_l2_cold_mib, telem.cum_l3_cold_mib,
                  dec.pregate_l2_excess_mib, dec.pregate_l3_excess_mib,
                  (long long) telem.est_decode_tokens, dec.ext_cpu_busy,
                  dec.avail_idle_cores, eff_threads, bench_threads, dec.pregate_min_gain,
                  bench_gbs, init_frac, is_peer ? " peer" : "");
}

static void apply_ext_cpu_sample_locked(
        moe_cpu_dev_state &              st,
        uint64_t                         sample_seq,
        double                           ext_cpu,
        moe_cpu_pool_pregate_telemetry * telem) noexcept {
    // Strictly monotonic sequence dedup under device mutex (st.mu / peer.mu) so a late peer
    // carrying an older OS sample N can never regress last_seen_ext_cpu_seq or overwrite N+1.
    const uint64_t prev_seq = st.last_seen_ext_cpu_seq.load(std::memory_order_relaxed);
    const bool is_new = (sample_seq != 0u && sample_seq > prev_seq);
    if (is_new) {
        st.last_seen_ext_cpu_seq.store(sample_seq, std::memory_order_relaxed);
        st.last_ext_cpu_busy_bps.store((int32_t) (ext_cpu * 10000.0 + 0.5), std::memory_order_relaxed);
    }
    if (telem != nullptr) {
        telem->ext_cpu_busy       = ext_cpu;
        telem->ext_cpu_sample_seq = sample_seq;
        telem->ext_cpu_sampled    = is_new;
    }
}

void moe_cpu_pool_pass_begin(int device, void * stream, int pass_mmi_ntok) {
    (void) stream;
    if (!moe_cpu_pool_any_active() || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!st.active.load(std::memory_order_acquire) || check_device_faulted_atomic(st, device)) {
        return;
    }

    bool pass_counted = false;
    if (st.oracle_active.load(std::memory_order_acquire)) {
        const int64_t now_ns    = steady_now_ns();
        int64_t       r_samples = 0;
        const double  r_rate    = get_recent_hit_rate(st, &r_samples);
        const moe_cpu_pool_config & env_cfg = get_env_config();
        moe_cpu_pool_pregate_telemetry pregate_telem{};
        const moe_cpu_pool_pregate_telemetry * pregate_ptr = nullptr;
        uint64_t sample_seq = 0u;
        double   ext_cpu    = 0.0;
        if (st.pregate_configured.load(std::memory_order_acquire)) {
            ext_cpu = sample_host_ext_cpu_cached(
                    now_ns, env_cfg.pregate.sample_interval_ms, &sample_seq);
            snapshot_pregate_traffic(
                    st,
                    pregate_telem.l2_mib_per_tok,
                    pregate_telem.l3_mib_per_tok,
                    pregate_telem.cum_l2_cold_mib,
                    pregate_telem.cum_l3_cold_mib,
                    pregate_telem.est_decode_tokens);
            pregate_telem.ext_cpu_busy            = ext_cpu;
            pregate_telem.ext_cpu_sample_seq      = sample_seq;
            pregate_telem.total_cores             = st.pregate_total_cores.load(std::memory_order_relaxed);
            pregate_telem.configured_pool_threads = st.pregate_configured_threads.load(std::memory_order_relaxed);
            pregate_telem.ext_cpu_sampled         = false;
            pregate_ptr = &pregate_telem;
        }
        auto log_oracle_dec = [](const moe_cpu_dev_state & dst, int dev_id,
                                 const moe_cpu_pool_oracle_decision & d,
                                 int64_t r_samp, int active_devs) {
            const char * d_reason = (d.decision_reason != nullptr) ? d.decision_reason : "none";
            const char * d_abort  = (d.abort_source != nullptr) ? d.abort_source : "none";
            const unsigned long long d_epoch = (unsigned long long) d.cohort_epoch;
            const unsigned long long d_round = (unsigned long long) d.cohort_round;
            const unsigned int d_live_mask   = (unsigned int) d.peer_live_mask;
            const unsigned int d_reg_mask    = (unsigned int) d.reg_mask;
            const unsigned int d_mem_mask    = (unsigned int) d.members_mask;
            const unsigned int d_evict_mask  = (unsigned int) d.evicted_mask;
            const double d_hb_age_ms         = (double) d.hb_age_us * 1e-3;
            const double d_peer_hb_ms        = d.max_peer_hb_age_us >= 0 ? (double) d.max_peer_hb_age_us * 1e-3 : -1.0;
            if (d.no_idle_cores_yield) {
                GGML_LOG_INFO("moe_cpu_pool: dev %d oracle no_idle_cores_yield -> STEADY_DMA_ONLY "
                              "(ext_cpu=%.3f avail_idle_cores=%d%s) "
                              "epoch=%llu round=%llu peer_live_mask=0x%x hb_age_ms=%.3f reason=%s "
                              "max_peer_hb_age_ms=%.3f reg_mask=0x%x members_mask=0x%x evicted_mask=0x%x ntok=%d abort_src=%s\n",
                              dev_id, d.ext_cpu_busy, d.avail_idle_cores,
                              d.probe_peer_commit ? " peer" : "",
                              d_epoch, d_round, d_live_mask, d_hb_age_ms, d_reason,
                              d_peer_hb_ms, d_reg_mask, d_mem_mask, d_evict_mask, d.diag_ntok, d_abort);
            } else if (d.high_hit_standdown) {
                GGML_LOG_INFO("moe_cpu_pool: dev %d oracle high hit_rate=%.2f%% -> STEADY_DMA_ONLY "
                              "(samples=%lld gate=%.2f%% devs=%d%s) "
                              "epoch=%llu round=%llu peer_live_mask=0x%x hb_age_ms=%.3f reason=%s "
                              "max_peer_hb_age_ms=%.3f reg_mask=0x%x members_mask=0x%x evicted_mask=0x%x ntok=%d abort_src=%s\n",
                              dev_id, d.recent_hit_rate * 100.0,
                              (long long) r_samp, d.hit_gate_rate * 100.0, active_devs,
                              d.probe_peer_commit ? " peer" : "",
                              d_epoch, d_round, d_live_mask, d_hb_age_ms, d_reason,
                              d_peer_hb_ms, d_reg_mask, d_mem_mask, d_evict_mask, d.diag_ntok, d_abort);
            } else if (d.slow_cpu_suppress) {
                GGML_LOG_INFO("moe_cpu_pool: dev %d oracle slow effective CPU (gpu=%.3f ms/pass) -> STEADY_DMA_ONLY "
                              "(pre-probe suppressed) "
                              "epoch=%llu round=%llu peer_live_mask=0x%x hb_age_ms=%.3f reason=%s "
                              "max_peer_hb_age_ms=%.3f reg_mask=0x%x members_mask=0x%x evicted_mask=0x%x ntok=%d abort_src=%s\n",
                              dev_id, d.avg_gpu_us * 1e-3,
                              d_epoch, d_round, d_live_mask, d_hb_age_ms, d_reason,
                              d_peer_hb_ms, d_reg_mask, d_mem_mask, d_evict_mask, d.diag_ntok, d_abort);
            } else if (d.drift_retry) {
                GGML_LOG_INFO("moe_cpu_pool: dev %d oracle ABBA warmup-ramp drift: "
                              "a1=%.3f ms/pass a2=%.3f ms/pass -> retry once "
                              "epoch=%llu round=%llu peer_live_mask=0x%x hb_age_ms=%.3f reason=%s "
                              "max_peer_hb_age_ms=%.3f reg_mask=0x%x members_mask=0x%x evicted_mask=0x%x ntok=%d abort_src=%s\n",
                              dev_id, d.avg_a1_us * 1e-3, d.avg_a2_us * 1e-3,
                              d_epoch, d_round, d_live_mask, d_hb_age_ms, d_reason,
                              d_peer_hb_ms, d_reg_mask, d_mem_mask, d_evict_mask, d.diag_ntok, d_abort);
            } else if (d.reprobe_suppressed) {
                GGML_LOG_INFO("moe_cpu_pool: dev %d oracle reprobe suppressed (recent_hit=%.2f%% gate=%.2f%% devs=%d) "
                              "epoch=%llu round=%llu peer_live_mask=0x%x hb_age_ms=%.3f reason=%s "
                              "max_peer_hb_age_ms=%.3f reg_mask=0x%x members_mask=0x%x evicted_mask=0x%x ntok=%d abort_src=%s\n",
                              dev_id, d.recent_hit_rate >= 0.0 ? d.recent_hit_rate * 100.0 : -1.0,
                              d.hit_gate_rate * 100.0, active_devs,
                              d_epoch, d_round, d_live_mask, d_hb_age_ms, d_reason,
                              d_peer_hb_ms, d_reg_mask, d_mem_mask, d_evict_mask, d.diag_ntok, d_abort);
            } else if (d.decided) {
                const double gpu_ms = d.avg_gpu_us * 1e-3;
                const double cpu_ms = d.avg_cpu_us * 1e-3;
                const double pct    = (d.avg_cpu_us > 0.0)
                    ? ((d.avg_gpu_us / d.avg_cpu_us - 1.0) * 100.0)
                    : 0.0;
                const char * outcome = (d.state == MOE_CPU_ORACLE_STEADY_ACTIVE)
                    ? "STEADY_ACTIVE"
                    : (d.is_backoff ? "BACKOFF_ABBA" : "STEADY_DMA_ONLY");
                GGML_LOG_INFO("moe_cpu_pool: dev %d oracle %s wall-step: gpu=%.3f ms/pass (%lld passes) "
                              "cpu(frac=%.2f)=%.3f ms/pass (%lld passes) (%+.1f%%) -> %s "
                              "epoch=%llu round=%llu peer_live_mask=0x%x hb_age_ms=%.3f reason=%s "
                              "max_peer_hb_age_ms=%.3f reg_mask=0x%x members_mask=0x%x evicted_mask=0x%x ntok=%d abort_src=%s\n",
                              dev_id, d.is_reprobe ? "reprobe" : "ABBA",
                              gpu_ms, (long long) d.gpu_passes,
                              d.cand_pcie_frac, cpu_ms, (long long) d.cpu_passes,
                              pct, outcome,
                              d_epoch, d_round, d_live_mask, d_hb_age_ms, d_reason,
                              d_peer_hb_ms, d_reg_mask, d_mem_mask, d_evict_mask, d.diag_ntok, d_abort);
            }
            if (d.probe_entered) {
                const int64_t cum_hits = dst.stat_route_hits.load(std::memory_order_relaxed);
                const int64_t cum_acc  = dst.stat_route_accesses.load(std::memory_order_relaxed);
                const double  cum_pct  = (cum_acc > 0) ? ((double) cum_hits / (double) cum_acc) * 100.0 : -1.0;
                GGML_LOG_INFO("moe_cpu_pool: dev %d oracle %s entry%s: recent_hit=%.2f%% (samples=%lld) "
                              "cum_hit=%.2f%% (%lld/%lld) gate=%.2f%% devs=%d "
                              "epoch=%llu round=%llu peer_live_mask=0x%x hb_age_ms=%.3f reason=%s "
                              "max_peer_hb_age_ms=%.3f reg_mask=0x%x members_mask=0x%x evicted_mask=0x%x ntok=%d abort_src=%s\n",
                              dev_id, d.is_reprobe ? "reprobe" : "probe",
                              d.probe_peer_commit ? " (peer)" : "",
                              d.recent_hit_rate >= 0.0 ? d.recent_hit_rate * 100.0 : -1.0,
                              (long long) r_samp,
                              cum_pct, (long long) cum_hits, (long long) cum_acc,
                              d.hit_gate_rate * 100.0, active_devs,
                              d_epoch, d_round, d_live_mask, d_hb_age_ms, d_reason,
                              d_peer_hb_ms, d_reg_mask, d_mem_mask, d_evict_mask, d.diag_ntok, d_abort);
            }
        };
        auto apply_graph_transition_locked = [](moe_cpu_dev_state & dst, int dev_id,
                                                moe_cpu_pool_oracle_state prev_st,
                                                const moe_cpu_pool_oracle_decision & d) -> moe_cpu_pool_transition_action {
            const moe_cpu_pool_graph_event gev =
                    moe_cpu_pool_oracle_graph_event(prev_st, dst.oracle.state());
            const moe_cpu_pool_transition_action act = moe_cpu_pool_plan_pass_begin_transition(
                    gev, d.changed, dst.oracle_enter_dma_pending.load(std::memory_order_acquire));
            if (act == MOE_CPU_TRANSITION_DEFER_ENTER_DMA_TO_END) {
                // Defer ENTER_STEADY_DMA commit to pass_end so any split already masked with -1
                // during staging completes its publish/wait (and WDDM flush) consistently.
                dst.oracle_enter_dma_pending.store(true, std::memory_order_release);
                dst.oracle_enter_dma_epoch              = d.cohort_epoch;
                dst.oracle_enter_dma_round              = d.cohort_round;
                dst.oracle_enter_dma_peer_live_mask     = d.peer_live_mask;
                dst.oracle_enter_dma_hb_age_us          = d.hb_age_us;
                dst.oracle_enter_dma_max_peer_hb_age_us = d.max_peer_hb_age_us;
                dst.oracle_enter_dma_reg_mask           = d.reg_mask;
                dst.oracle_enter_dma_members_mask       = d.members_mask;
                dst.oracle_enter_dma_evicted_mask       = d.evicted_mask;
                dst.oracle_enter_dma_ntok               = d.diag_ntok;
                dst.oracle_enter_dma_reason             = (d.decision_reason != nullptr) ? d.decision_reason : "enter_dma";
                dst.oracle_enter_dma_abort_source       = (d.abort_source != nullptr) ? d.abort_source : "none";
            } else if (act == MOE_CPU_TRANSITION_EXIT_DMA_INVALIDATE_FIRST) {
                // Invalidate captured clean-DMA graphs FIRST so no concurrent staging can mask -1
                // and replay a still-valid clean-DMA graph before mem_gen bumps.
                dst.oracle_enter_dma_pending.store(false, std::memory_order_release);
                dst.oracle_enter_dma_peer_mask.store(0u, std::memory_order_release);
                moe_cpu_graph_invalidation_diag diag;
                diag.epoch              = d.cohort_epoch;
                diag.round              = d.cohort_round;
                diag.peer_live_mask     = d.peer_live_mask;
                diag.hb_age_us          = d.hb_age_us;
                diag.max_peer_hb_age_us = d.max_peer_hb_age_us;
                diag.reg_mask           = d.reg_mask;
                diag.members_mask       = d.members_mask;
                diag.evicted_mask       = d.evicted_mask;
                diag.ntok               = d.diag_ntok;
                diag.reason             = (d.decision_reason != nullptr) ? d.decision_reason : "exit_dma";
                diag.abort_source       = (d.abort_source != nullptr) ? d.abort_source : "none";
                invalidate_device_graph(dst, dev_id, "oracle_exit_steady_dma_only", &diag);
                dst.oracle_steady_dma_only.store(false, std::memory_order_release);
                dst.oracle_settled_dma_only.store(false, std::memory_order_release);
                dst.oracle_settled_fast_eligible.store(false, std::memory_order_release);
                store_live_pcie_q16_locked(dst, d.live_pcie_q16);
                dst.stat_pcie_updates.fetch_add(1, std::memory_order_relaxed);
                dst.wake_epoch.fetch_add(1u, std::memory_order_seq_cst);
                dst.wake_cv.notify_all();
            } else if (act == MOE_CPU_TRANSITION_UPDATE_PCIE_Q16_ONLY) {
                store_live_pcie_q16_locked(dst, d.live_pcie_q16);
                dst.stat_pcie_updates.fetch_add(1, std::memory_order_relaxed);
            }
            return act;
        };
        moe_cpu_pool_oracle_decision dec{};
        uint32_t peer_commit_mask = 0u;
        int      self_active_devs = 1;
        bool     entered_settled_dma = false;
        {
            std::lock_guard<std::mutex> lk(st.mu);
            if (st.oracle.enabled()) {
                if (pregate_ptr != nullptr) {
                    apply_ext_cpu_sample_locked(st, sample_seq, ext_cpu, &pregate_telem);
                }
                const int64_t skipped = st.settled_skipped_passes.exchange(0, std::memory_order_relaxed);
                if (skipped > 0) {
                    st.oracle.note_skipped_steady_passes(skipped);
                }
                const moe_cpu_pool_oracle_state prev_state = st.oracle.state();
                {
                    std::lock_guard<std::mutex> clk(g_cohort_mu);
                    dec = st.oracle.observe_pass_coordinated(now_ns, pass_mmi_ntok, r_rate, device, &g_cohort_coord, pregate_ptr);
                }
                if (pregate_ptr != nullptr) {
                    st.last_avail_idle_cores.store(dec.avail_idle_cores, std::memory_order_relaxed);
                    st.last_pregate_l2_excess_milli.store(
                            (int64_t) (dec.pregate_l2_excess_mib * 1000.0 + 0.5), std::memory_order_relaxed);
                    st.last_pregate_l3_excess_milli.store(
                            (int64_t) (dec.pregate_l3_excess_mib * 1000.0 + 0.5), std::memory_order_relaxed);
                }
                st.last_active_threads.store(st.oracle.active_threads(), std::memory_order_relaxed);
                if (dec.no_idle_cores_yield) {
                    st.stat_no_idle_cores_yields.fetch_add(1, std::memory_order_relaxed);
                }
                (void) apply_graph_transition_locked(st, device, prev_state, dec);
                const bool is_settled =
                        (st.oracle.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY) &&
                        !st.oracle.reprobe_waiting() &&
                        !st.oracle_enter_dma_pending.load(std::memory_order_acquire);
                const bool fast_ok = is_settled &&
                        st.oracle.last_avg_gpu_us() > 0.0 && st.oracle.last_avg_gpu_us() <= 15000.0 &&
                        st.oracle.settled_fast_skip_eligible(r_rate);
                st.settled_pass_skip_mask.store(
                        moe_cpu_pool_settled_skip_mask(st.oracle.last_avg_gpu_us()), std::memory_order_relaxed);
                st.oracle_settled_dma_only.store(is_settled, std::memory_order_release);
                st.oracle_settled_fast_eligible.store(fast_ok, std::memory_order_release);
                if (prev_state != MOE_CPU_ORACLE_STEADY_DMA_ONLY && is_settled) {
                    entered_settled_dma = true;
                }
                peer_commit_mask = dec.cohort_release_mask | dec.cohort_verdict_mask;
                self_active_devs = st.oracle.active_devices();
            }
            // Increment active_passes under st.mu so no concurrent peer pass_end can observe
            // active_passes == 0 between st.mu unlock and pass_begin return.
            if (st.live_pcie_q16_shadow.load(std::memory_order_acquire) < 65536u) {
                st.active_passes.fetch_add(1, std::memory_order_acq_rel);
                pass_counted = true;
            }
        }
        if (pass_counted) {
            notify_dispatcher_hot(st, kHotWindowMs);
        }
        if (dec.pregate_busy_blocked && !st.pregate_busy_logged.exchange(true, std::memory_order_acq_rel)) {
            GGML_LOG_INFO("moe_cpu_pool: dev %d pregate_no_idle_cores ext_cpu=%.3f avail_idle_cores=%d < min_idle=%d "
                          "(l2_mib_per_tok=%.1f l3_mib_per_tok=%.1f cum_l2_cold_mib=%.1f cum_l3_cold_mib=%.1f est_tokens=%lld)\n",
                          device, dec.ext_cpu_busy, dec.avail_idle_cores, env_cfg.pregate.min_idle_cores,
                          pregate_telem.l2_mib_per_tok, pregate_telem.l3_mib_per_tok,
                          pregate_telem.cum_l2_cold_mib, pregate_telem.cum_l3_cold_mib,
                          (long long) pregate_telem.est_decode_tokens);
        } else if (!dec.pregate_busy_blocked && pregate_ptr != nullptr &&
                   dec.avail_idle_cores >= env_cfg.pregate.min_idle_cores) {
            st.pregate_busy_logged.store(false, std::memory_order_relaxed);
        }
        if (dec.pregate_admitted) {
            complete_pregate_admission_unlocked(device, st, dec, pregate_telem, /*is_peer=*/dec.probe_peer_commit);
        } else if (dec.active_threads_changed && dec.active_threads > 0 &&
                   !st.pregate_dormant.load(std::memory_order_acquire)) {
            g_worker_pool_ref().configure_threads(dec.active_threads);
        }
        log_oracle_dec(st, device, dec, r_samples, self_active_devs);
        if (peer_commit_mask != 0u) {
            // A2 immediate peer commit: lock strictly one peer.mu at a time (never nested)
            // after releasing st.mu so cohort peers transition & invalidate in < 1 ms.
            uint32_t deferred_peer_mask = 0u;
            for (int d = 0; d < GGML_CUDA_MAX_DEVICES && d < 32; ++d) {
                if (d == device || (peer_commit_mask & (1u << d)) == 0u) {
                    continue;
                }
                moe_cpu_dev_state & peer = g_devs_ptr()[d];
                if (!peer.active.load(std::memory_order_acquire) || check_device_faulted_atomic(peer, d)) {
                    continue;
                }
                int64_t      peer_r_samples = 0;
                const double peer_r_rate    = get_recent_hit_rate(peer, &peer_r_samples);
                moe_cpu_pool_pregate_telemetry peer_pregate_in{};
                const moe_cpu_pool_pregate_telemetry * peer_pregate_ptr = nullptr;
                uint64_t p_seq     = 0u;
                double   p_ext_cpu = 0.0;
                if (peer.pregate_configured.load(std::memory_order_acquire)) {
                    p_ext_cpu = sample_host_ext_cpu_cached(
                            now_ns, env_cfg.pregate.sample_interval_ms, &p_seq);
                    peer_pregate_in.ext_cpu_busy            = p_ext_cpu;
                    peer_pregate_in.ext_cpu_sample_seq      = p_seq;
                    peer_pregate_in.total_cores             = peer.pregate_total_cores.load(std::memory_order_relaxed);
                    peer_pregate_in.configured_pool_threads = peer.pregate_configured_threads.load(std::memory_order_relaxed);
                    peer_pregate_in.ext_cpu_sampled         = false;
                    peer_pregate_ptr = &peer_pregate_in;
                }
                moe_cpu_pool_oracle_decision pdec{};
                int peer_active_devs = 1;
                {
                    std::lock_guard<std::mutex> plk(peer.mu);
                    if (peer.oracle.enabled()) {
                        if (peer_pregate_ptr != nullptr) {
                            apply_ext_cpu_sample_locked(peer, p_seq, p_ext_cpu, &peer_pregate_in);
                        }
                        const moe_cpu_pool_oracle_state pprev = peer.oracle.state();
                        {
                            std::lock_guard<std::mutex> clk(g_cohort_mu);
                            pdec = peer.oracle.commit_cohort_transition(
                                    now_ns, d, &g_cohort_coord, peer_r_rate, peer_pregate_ptr);
                        }
                        const moe_cpu_pool_transition_action pact =
                                apply_graph_transition_locked(peer, d, pprev, pdec);
                        if (pact == MOE_CPU_TRANSITION_DEFER_ENTER_DMA_TO_END) {
                            deferred_peer_mask |= (1u << d);
                        }
                        const bool p_settled =
                                (peer.oracle.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY) &&
                                !peer.oracle.reprobe_waiting() &&
                                !peer.oracle_enter_dma_pending.load(std::memory_order_acquire);
                        const bool p_fast_ok = p_settled &&
                                peer.oracle.last_avg_gpu_us() > 0.0 && peer.oracle.last_avg_gpu_us() <= 15000.0 &&
                                peer.oracle.settled_fast_skip_eligible(peer_r_rate);
                        peer.settled_pass_skip_mask.store(
                                moe_cpu_pool_settled_skip_mask(peer.oracle.last_avg_gpu_us()), std::memory_order_relaxed);
                        peer.oracle_settled_dma_only.store(p_settled, std::memory_order_release);
                        peer.oracle_settled_fast_eligible.store(p_fast_ok, std::memory_order_release);
                        if (pprev != MOE_CPU_ORACLE_STEADY_DMA_ONLY && p_settled) {
                            entered_settled_dma = true;
                        }
                        if (pdec.no_idle_cores_yield) {
                            peer.stat_no_idle_cores_yields.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (peer.pregate_configured.load(std::memory_order_acquire)) {
                            peer.last_avail_idle_cores.store(pdec.avail_idle_cores, std::memory_order_relaxed);
                            peer.last_pregate_l2_excess_milli.store(
                                    (int64_t) (pdec.pregate_l2_excess_mib * 1000.0 + 0.5), std::memory_order_relaxed);
                            peer.last_pregate_l3_excess_milli.store(
                                    (int64_t) (pdec.pregate_l3_excess_mib * 1000.0 + 0.5), std::memory_order_relaxed);
                        }
                        peer.last_active_threads.store(peer.oracle.active_threads(), std::memory_order_relaxed);
                        peer_active_devs = peer.oracle.active_devices();
                    }
                }
                if (pdec.pregate_admitted) {
                    moe_cpu_pool_pregate_telemetry peer_telem{};
                    snapshot_pregate_traffic(
                            peer,
                            peer_telem.l2_mib_per_tok,
                            peer_telem.l3_mib_per_tok,
                            peer_telem.cum_l2_cold_mib,
                            peer_telem.cum_l3_cold_mib,
                            peer_telem.est_decode_tokens);
                    peer_telem.ext_cpu_busy = pdec.ext_cpu_busy;
                    complete_pregate_admission_unlocked(d, peer, pdec, peer_telem, /*is_peer=*/true);
                } else if (pdec.active_threads_changed && pdec.active_threads > 0 &&
                           !peer.pregate_dormant.load(std::memory_order_acquire)) {
                    g_worker_pool_ref().configure_threads(pdec.active_threads);
                }
                log_oracle_dec(peer, d, pdec, peer_r_samples, peer_active_devs);
            }
            if (deferred_peer_mask != 0u) {
                st.oracle_enter_dma_peer_mask.fetch_or(deferred_peer_mask, std::memory_order_acq_rel);
            }
        }
        if (entered_settled_dma) {
            try_release_idle_worker_pool();
        }
    }

    if (!pass_counted && st.live_pcie_q16_shadow.load(std::memory_order_acquire) < 65536u) {
        st.active_passes.fetch_add(1, std::memory_order_acq_rel);
        notify_dispatcher_hot(st, kHotWindowMs);
    }
}

void moe_cpu_pool_pass_after_graph_launch(int device, void * stream) {
    if (!moe_cpu_pool_any_active() || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!st.active.load(std::memory_order_acquire)) {
        return;
    }
    if (st.live_pcie_q16_shadow.load(std::memory_order_acquire) < 65536u) {
        notify_dispatcher_hot(st, kHotWindowMs);
        if (stream != nullptr) {
            wddm_flush_stream((cudaStream_t) stream);
        }
    }
}

void moe_cpu_pool_pass_end(int device, void * stream) {
    (void) stream;
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !moe_cpu_pool_any_active()) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    // Lock-free non-negative decrement via CAS loop (never clobbers a concurrent fetch_add).
    int cur = st.active_passes.load(std::memory_order_acquire);
    int after = cur;
    while (cur > 0) {
        if (st.active_passes.compare_exchange_weak(
                cur, cur - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            after = cur - 1;
            break;
        }
        after = cur;
    }
    if (after == 0 && st.oracle_enter_dma_pending.load(std::memory_order_acquire)) {
        bool     do_invalidate       = false;
        bool     entered_settled_dma = false;
        uint32_t peer_mask           = 0u;
        moe_cpu_graph_invalidation_diag self_diag;
        {
            std::lock_guard<std::mutex> lk(st.mu);
            const bool pending = st.oracle_enter_dma_pending.load(std::memory_order_acquire);
            if (moe_cpu_pool_should_commit_enter_dma_at_pass_end(
                    st.active_passes.load(std::memory_order_acquire),
                    pending,
                    st.active.load(std::memory_order_acquire),
                    st.oracle_active.load(std::memory_order_acquire),
                    st.oracle.state())) {
                st.oracle_enter_dma_pending.store(false, std::memory_order_release);
                store_live_pcie_q16_locked(st, 65536u);
                st.oracle_steady_dma_only.store(true, std::memory_order_release);
                const bool s_settled = (st.oracle.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY) && !st.oracle.reprobe_waiting();
                const bool s_fast_ok = s_settled &&
                        st.oracle.last_avg_gpu_us() > 0.0 && st.oracle.last_avg_gpu_us() <= 15000.0 &&
                        st.oracle.settled_fast_skip_eligible(get_recent_hit_rate(st, nullptr));
                st.settled_pass_skip_mask.store(
                        moe_cpu_pool_settled_skip_mask(st.oracle.last_avg_gpu_us()), std::memory_order_relaxed);
                st.oracle_settled_dma_only.store(s_settled, std::memory_order_release);
                st.oracle_settled_fast_eligible.store(s_fast_ok, std::memory_order_release);
                if (s_settled) {
                    entered_settled_dma = true;
                }
                st.stat_pcie_updates.fetch_add(1, std::memory_order_relaxed);
                peer_mask                = st.oracle_enter_dma_peer_mask.exchange(0u, std::memory_order_acq_rel);
                self_diag.epoch              = st.oracle_enter_dma_epoch;
                self_diag.round              = st.oracle_enter_dma_round;
                self_diag.peer_live_mask     = st.oracle_enter_dma_peer_live_mask;
                self_diag.hb_age_us          = st.oracle_enter_dma_hb_age_us;
                self_diag.max_peer_hb_age_us = st.oracle_enter_dma_max_peer_hb_age_us;
                self_diag.reg_mask           = st.oracle_enter_dma_reg_mask;
                self_diag.members_mask       = st.oracle_enter_dma_members_mask;
                self_diag.evicted_mask       = st.oracle_enter_dma_evicted_mask;
                self_diag.ntok               = st.oracle_enter_dma_ntok;
                self_diag.reason             = st.oracle_enter_dma_reason;
                self_diag.abort_source       = st.oracle_enter_dma_abort_source;
                do_invalidate            = true;
            }
        }
        if (do_invalidate) {
            invalidate_device_graph(st, device, "oracle_enter_steady_dma_only", &self_diag);
            // A2 immediate peer commit at pass_end: lock strictly one peer.mu at a time (never nested)
            // after releasing st.mu. Only commits peers that are currently idle (active_passes == 0);
            // any peer still mid-split commits safely at its own pass_end (F532DBE7 split contract).
            if (peer_mask != 0u) {
                for (int d = 0; d < GGML_CUDA_MAX_DEVICES && d < 32; ++d) {
                    if (d == device || (peer_mask & (1u << d)) == 0u) {
                        continue;
                    }
                    moe_cpu_dev_state & peer = g_devs_ptr()[d];
                    if (!peer.oracle_enter_dma_pending.load(std::memory_order_acquire)) {
                        continue;
                    }
                    bool peer_invalidate = false;
                    moe_cpu_graph_invalidation_diag peer_diag;
                    {
                        std::lock_guard<std::mutex> plk(peer.mu);
                        if (moe_cpu_pool_should_commit_peer_enter_dma_at_pass_end(
                                device,
                                d,
                                peer_mask,
                                peer.active_passes.load(std::memory_order_acquire),
                                peer.oracle_enter_dma_pending.load(std::memory_order_acquire),
                                peer.active.load(std::memory_order_acquire),
                                peer.oracle_active.load(std::memory_order_acquire),
                                peer.oracle.state(),
                                moe_cpu_pool_device_has_staged_dirty_cpu_ids(d))) {
                            peer.oracle_enter_dma_pending.store(false, std::memory_order_release);
                            store_live_pcie_q16_locked(peer, 65536u);
                            peer.oracle_steady_dma_only.store(true, std::memory_order_release);
                            const bool p_settled = (peer.oracle.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY) && !peer.oracle.reprobe_waiting();
                            const bool p_fast_ok = p_settled &&
                                    peer.oracle.last_avg_gpu_us() > 0.0 && peer.oracle.last_avg_gpu_us() <= 15000.0 &&
                                    peer.oracle.settled_fast_skip_eligible(get_recent_hit_rate(peer, nullptr));
                            peer.settled_pass_skip_mask.store(
                                    moe_cpu_pool_settled_skip_mask(peer.oracle.last_avg_gpu_us()), std::memory_order_relaxed);
                            peer.oracle_settled_dma_only.store(p_settled, std::memory_order_release);
                            peer.oracle_settled_fast_eligible.store(p_fast_ok, std::memory_order_release);
                            if (p_settled) {
                                entered_settled_dma = true;
                            }
                            peer.stat_pcie_updates.fetch_add(1, std::memory_order_relaxed);
                            peer_diag.epoch              = peer.oracle_enter_dma_epoch;
                            peer_diag.round              = peer.oracle_enter_dma_round;
                            peer_diag.peer_live_mask     = peer.oracle_enter_dma_peer_live_mask;
                            peer_diag.hb_age_us          = peer.oracle_enter_dma_hb_age_us;
                            peer_diag.max_peer_hb_age_us = peer.oracle_enter_dma_max_peer_hb_age_us;
                            peer_diag.reg_mask           = peer.oracle_enter_dma_reg_mask;
                            peer_diag.members_mask       = peer.oracle_enter_dma_members_mask;
                            peer_diag.evicted_mask       = peer.oracle_enter_dma_evicted_mask;
                            peer_diag.ntok               = peer.oracle_enter_dma_ntok;
                            peer_diag.reason             = peer.oracle_enter_dma_reason;
                            peer_diag.abort_source       = peer.oracle_enter_dma_abort_source;
                            peer_invalidate          = true;
                        }
                    }
                    if (peer_invalidate) {
                        invalidate_device_graph(peer, d, "oracle_enter_steady_dma_only", &peer_diag);
                    }
                }
            }
            if (entered_settled_dma) {
                try_release_idle_worker_pool();
            }
        }
    }
    if (st.dormant_pending.load(std::memory_order_acquire) &&
        st.dormant_pending.exchange(false, std::memory_order_acq_rel)) {
        const int64_t hits = st.stat_route_hits.load(std::memory_order_relaxed);
        const int64_t acc  = st.stat_route_accesses.load(std::memory_order_relaxed);
        const moe_cpu_pool_thresholds thr{};
        const double hit_rate = (acc > 0) ? ((double) hits / (double) acc) : 0.0;
        deactivate_device_atomic(st, device);
        if (!st.dormant_logged.exchange(true, std::memory_order_acq_rel)) {
            GGML_LOG_INFO("moe_cpu_pool: dev %d entering runtime dormancy "
                          "(hit_rate=%.2f%% >= %.0f%% over %lld accesses)\n",
                          device, hit_rate * 100.0, thr.dormant_hit_rate * 100.0, (long long) acc);
        }
    }
    if (st.standdown_pending.load(std::memory_order_acquire) &&
        st.standdown_pending.exchange(false, std::memory_order_acq_rel)) {
        deactivate_device_atomic(st, device);
    }
    if (!st.oracle_settled_dma_only.load(std::memory_order_acquire)) {
        (void) check_device_faulted_atomic(st, device);
    }
}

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
        void *                          stream) {
    moe_cpu_pool_launch_ctx lctx{};
    const int dev = up_desc.device;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES || stream == nullptr || src1_q8_1 == nullptr) {
        return lctx;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[dev];
    if (!st.active.load(std::memory_order_acquire) || check_device_faulted_atomic(st, dev) ||
        st.oracle_steady_dma_only.load(std::memory_order_acquire)) {
        return lctx;   // B1: STEADY_DMA_ONLY graphs carry zero publish/wait nodes and zero mapped atomics
    }

    const moe_cpu_qtype qt = moe_cpu_pool_qtype_from_ggml(up_desc.wtype);
    if (!moe_cpu_pool_qtype_supported(qt) || (ncols_x % QK8_1) != 0u || nrows_x == 0u ||
        n_used == 0u || n_tok == 0u) {
        return lctx;
    }
    const bool is_glu = expect_glu;
    if (!up_desc.layout_ok) {
        return lctx;
    }
    if (expect_glu) {
        if (has_unsupported_glu_mod || gate_desc == nullptr || gate_desc->host == nullptr ||
            !gate_desc->layout_ok || gate_desc->wtype != up_desc.wtype || gate_desc->device != dev) {
            moe_cpu_pool_mark_device_fault(
                    dev, has_unsupported_glu_mod ? "unsupported bias/scale modifier on fused GLU"
                                                 : "missing or incompatible gate_desc on fused GLU");
            return lctx;
        }
    }
    if (up_desc.host == nullptr) {
        return lctx;
    }
    if (up_desc.cpu_ids_dev == nullptr && (!is_glu || gate_desc->cpu_ids_dev == nullptr)) {
        return lctx;
    }

    const moe_cpu_task_route task_route        = moe_cpu_pool_task_route_for_device(dev, qt);
    const moe_cpu_q4k_order  q4k_order         = task_route.q4k_order;
    const moe_cpu_iq_order   iq_order          = task_route.iq_order;
    const moe_cpu_q6k_order  q6k_order         = task_route.q6k_order;
    const moe_cpu_q80_order  q80_order         = task_route.q80_order;
    const bool               use_rdna4_out_buf = (task_route.coop_route == MOE_CPU_COOP_ROUTE_RDNA4_V1);
    const uint32_t           out_buf_limit     = use_rdna4_out_buf
        ? MOE_CPU_POOL_OUT_BUF_FLOATS
        : MOE_CPU_POOL_LEGACY_OUT_BUF_FLOATS;
    const bool require_gpu_glu = moe_cpu_pool_glu_requires_gpu_act(
            is_glu, qt, q4k_order, iq_order, moe_cpu_pool_glu_wants_gpu_act(glu_op),
            q6k_order, q80_order);
    // Fail-closed: never silently drop want_gpu_glu to 0 when 2 * nrows_x > MOE_CPU_POOL_OUT_BUF_FLOATS.
    // Passing gpu_glu_multiwave = true into moe_cpu_pool_max_jobs_for_shape returns 0 when wave_cap == 0,
    // preventing silent fallback to host std::exp GLU (which diverges from gfx1201 v_exp_f32 by 1-3 ULP).
    const uint32_t want_gpu_glu = require_gpu_glu ? 1u : 0u;

    const uint32_t x_row_bytes = (ncols_x / QK8_1) * (uint32_t) sizeof(block_q8_1);
    const int max_jobs = moe_cpu_pool_max_jobs_for_shape(
            (int64_t) ncols_x, (int64_t) nrows_x, (int64_t) n_tok,
            nchannels_y <= 1u, /*for_glu_pair_lane=*/false,
            /*gpu_glu_multiwave=*/require_gpu_glu,
            /*rdna4_extended_out_buf=*/use_rdna4_out_buf);
    if (max_jobs <= 0 || x_row_bytes == 0u || x_row_bytes > MOE_CPU_POOL_X_BUF_BYTES) {
        return lctx;
    }

    const size_t row_bytes          = moe_cpu_row_bytes_for_qtype(qt, (int) ncols_x);
    const size_t up_row_stride      = up_desc.host_pitch > 0 ? up_desc.host_pitch : row_bytes;
    const size_t gt_row_stride      = is_glu ? (gate_desc->host_pitch > 0 ? gate_desc->host_pitch : row_bytes) : 0;
    const size_t gt_host_bytes      = is_glu ? gate_desc->host_bytes : 0;
    const size_t gt_src_off         = is_glu ? gate_desc->src_off : 0;
    const int    gt_n_experts       = is_glu ? gate_desc->n_experts : 0;
    const void * gt_arena           = is_glu ? gate_desc->arena : nullptr;
    const void * gt_host            = is_glu ? gate_desc->host : nullptr;
    const void * gt_pool_base       = is_glu ? gate_desc->pool_base : nullptr;
    const size_t gt_pool_host_bytes = is_glu ? gate_desc->pool_host_bytes : 0;
    const int    gt_pool_slots      = is_glu ? gate_desc->pool_slots : 0;
    const moe_cpu_glu_op mapped_glu = is_glu ? map_ggml_glu(glu_op) : MOE_CPU_GLU_NONE;
    const moe_cpu_pool_slot_fence up_fence = up_desc.up_pool_fence;
    const moe_cpu_pool_slot_fence gt_fence = (is_glu && gate_desc != nullptr) ? gate_desc->up_pool_fence
                                                                              : moe_cpu_pool_slot_fence{};

    int si = -1;
    moe_cpu_doorbell_page * page_dev = nullptr;
    const uint32_t * fb_flag_vram = nullptr;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        si = resolve_usable_stream_slot_locked(dev, st, stream, /*allow_alloc=*/true);
        if (si >= 0) {
            page_dev = st.slots[si].page_dev_atomic.load(std::memory_order_acquire);
            if (st.fb_flags_vram != nullptr) {
                fb_flag_vram = &st.fb_flags_vram[si];
            }
        }
    }
    if (si < 0 || page_dev == nullptr || fb_flag_vram == nullptr) {
        return lctx;   // faulted stream slot or > 4 concurrent streams: fail soft to pure GPU
    }

    uint32_t op_id = 0u;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        bool found = false;
        for (size_t i = 0; i < st.ops.size(); ++i) {
            const moe_cpu_op_desc & d = st.ops[i];
            if (d.up_arena == up_desc.arena &&
                d.gate_arena == gt_arena &&
                d.up_host == up_desc.host &&
                d.gate_host == gt_host &&
                d.up_pool_base == up_desc.pool_base &&
                d.gate_pool_base == gt_pool_base &&
                d.up_host_bytes == up_desc.host_bytes &&
                d.up_pool_host_bytes == up_desc.pool_host_bytes &&
                d.up_src_off == up_desc.src_off &&
                d.up_row_stride == up_row_stride &&
                d.gate_host_bytes == gt_host_bytes &&
                d.gate_pool_host_bytes == gt_pool_host_bytes &&
                d.gate_src_off == gt_src_off &&
                d.gate_row_stride == gt_row_stride &&
                d.up_n_experts == up_desc.n_experts &&
                d.up_pool_slots == up_desc.pool_slots &&
                d.gate_n_experts == gt_n_experts &&
                d.gate_pool_slots == gt_pool_slots &&
                d.up_pool_fence.cpu_readers == up_fence.cpu_readers &&
                d.up_pool_fence.slot_expert == up_fence.slot_expert &&
                d.up_pool_fence.n_slots == up_fence.n_slots &&
                d.gate_pool_fence.cpu_readers == gt_fence.cpu_readers &&
                d.gate_pool_fence.slot_expert == gt_fence.slot_expert &&
                d.gate_pool_fence.n_slots == gt_fence.n_slots &&
                d.up_l3_eligible == up_desc.l3_eligible &&
                d.gate_l3_eligible == (is_glu && gate_desc != nullptr ? gate_desc->l3_eligible : false) &&
                d.up_n_slices == up_desc.n_slices &&
                d.gate_n_slices == (is_glu && gate_desc != nullptr ? gate_desc->n_slices : 1) &&
                d.up_l3_promote_ctx == up_desc.l3_promote_ctx &&
                d.gate_l3_promote_ctx == (is_glu && gate_desc != nullptr ? gate_desc->l3_promote_ctx : nullptr) &&
                d.qtype == qt &&
                d.ncols_x == (int) ncols_x &&
                d.nrows_x == (int) nrows_x &&
                d.is_glu == is_glu &&
                d.require_gpu_glu == require_gpu_glu &&
                d.coop_route == task_route.coop_route &&
                d.q4k_order == q4k_order &&
                d.iq_order == iq_order &&
                d.q6k_order == q6k_order &&
                d.q80_order == q80_order &&
                d.glu_op == mapped_glu &&
                std::memcmp(&d.glu_limit, &glu_limit, sizeof(float)) == 0) {
                op_id = (uint32_t) i;
                found = true;
                break;
            }
        }
        if (!found) {
            moe_cpu_op_desc nd{};
            nd.up_arena             = up_desc.arena;
            nd.gate_arena           = gt_arena;
            nd.up_host              = up_desc.host;
            nd.gate_host            = gt_host;
            nd.up_pool_base         = up_desc.pool_base;
            nd.gate_pool_base       = gt_pool_base;
            nd.up_host_bytes        = up_desc.host_bytes;
            nd.up_pool_host_bytes   = up_desc.pool_host_bytes;
            nd.up_src_off           = up_desc.src_off;
            nd.up_row_stride        = up_row_stride;
            nd.gate_host_bytes      = gt_host_bytes;
            nd.gate_pool_host_bytes = gt_pool_host_bytes;
            nd.gate_src_off         = gt_src_off;
            nd.gate_row_stride      = gt_row_stride;
            nd.up_n_experts         = up_desc.n_experts;
            nd.up_pool_slots        = up_desc.pool_slots;
            nd.gate_n_experts       = gt_n_experts;
            nd.gate_pool_slots      = gt_pool_slots;
            nd.up_pool_fence        = up_fence;
            nd.gate_pool_fence      = gt_fence;
            nd.up_l3_eligible         = up_desc.l3_eligible;
            nd.gate_l3_eligible       = (is_glu && gate_desc != nullptr) ? gate_desc->l3_eligible : false;
            nd.up_n_slices            = up_desc.n_slices;
            nd.gate_n_slices          = (is_glu && gate_desc != nullptr) ? gate_desc->n_slices : 1;
            nd.up_l3_promote_ctx      = up_desc.l3_promote_ctx;
            nd.up_l3_promote_reserve  = up_desc.l3_promote_reserve;
            nd.up_l3_promote_finish   = up_desc.l3_promote_finish;
            nd.gate_l3_promote_ctx    = (is_glu && gate_desc != nullptr) ? gate_desc->l3_promote_ctx : nullptr;
            nd.gate_l3_promote_reserve = (is_glu && gate_desc != nullptr) ? gate_desc->l3_promote_reserve : nullptr;
            nd.gate_l3_promote_finish  = (is_glu && gate_desc != nullptr) ? gate_desc->l3_promote_finish : nullptr;
            nd.qtype                = qt;
            nd.ncols_x              = (int) ncols_x;
            nd.nrows_x              = (int) nrows_x;
            nd.glu_op               = mapped_glu;
            nd.glu_limit            = glu_limit;
            nd.is_glu               = is_glu;
            nd.require_gpu_glu      = require_gpu_glu;
            nd.coop_route           = task_route.coop_route;
            nd.q4k_order            = q4k_order;
            nd.iq_order             = iq_order;
            nd.q6k_order            = q6k_order;
            nd.q80_order            = q80_order;
            op_id                   = (uint32_t) st.ops.size();
            st.ops.push_back(nd);
        }
    }

    const cudaStream_t s = (cudaStream_t) stream;
    const bool capturing = stream_is_capturing(s);

    const uint32_t stride_ch_y_bytes  = stride_channel_y_blocks * (uint32_t) sizeof(block_q8_1);
    const uint32_t stride_col_y_bytes = stride_col_y_blocks     * (uint32_t) sizeof(block_q8_1);
    const uint32_t inject_overflow = (get_env_config().inject_fault == MOE_CPU_INJECT_OVERFLOW) ? 1u : 0u;

    moe_cpu_pool_publish_kernel<<<1, 256, 0, s>>>(
            page_dev,
            op_id,
            is_glu ? 1u : 0u,
            up_desc.cpu_ids_dev,
            is_glu ? gate_desc->cpu_ids_dev : nullptr,
            (const uint8_t *) src1_q8_1,
            n_used,
            n_tok,
            nchannels_y,
            stride_ch_y_bytes,
            stride_col_y_bytes,
            x_row_bytes,
            nrows_x,
            (uint32_t) max_jobs,
            inject_overflow,
            want_gpu_glu,
            out_buf_limit);

    if (!capturing && st.live_pcie_q16_shadow.load(std::memory_order_acquire) < 65536u) {
        // Keep dispatcher hot and flush WDDM user-mode command buffer immediately (Pitfall P12).
        notify_dispatcher_hot(st, kHotWindowMs);
        wddm_flush_stream(s);
    }

    lctx.active       = true;
    lctx.is_glu       = is_glu;
    lctx.device       = dev;
    lctx.slot_idx     = si;
    lctx.op_id        = op_id;
    lctx.capturing    = capturing;
    lctx.doorbell_dev      = (void *) page_dev;
    lctx.fallback_flag_dev = fb_flag_vram;
    lctx.glu_op            = glu_op;
    lctx.glu_limit         = glu_limit;
    lctx.has_l3_eligible   = up_desc.l3_eligible || (is_glu && gate_desc != nullptr && gate_desc->l3_eligible);
    lctx.has_l3_lanes      = (up_desc.l3_eligible && up_desc.cpu_ids_has_l3) ||
                             (is_glu && gate_desc != nullptr && gate_desc->l3_eligible && gate_desc->cpu_ids_has_l3);
    return lctx;
}

static uint64_t query_device_wall_ticks_per_ms(int dev) noexcept {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return 0ull;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[dev];
    if (st.wall_ticks_queried.load(std::memory_order_acquire)) {
        return st.wall_ticks_per_ms.load(std::memory_order_relaxed);
    }
    uint64_t ticks = 0ull;
#if defined(GGML_USE_HIP) && defined(__HIP_PLATFORM_AMD__)
    int wall_khz = 0;
    if (hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate,
                              ggml_cuda_get_physical_device(dev)) == hipSuccess && wall_khz > 0) {
        ticks = (uint64_t) wall_khz;
    } else {
        (void) hipGetLastError();
    }
#endif
    st.wall_ticks_per_ms.store(ticks, std::memory_order_relaxed);
    st.wall_ticks_queried.store(true, std::memory_order_release);
    return ticks;
}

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
        void *                           stream) {
    if (!lctx.active || lctx.device < 0 || lctx.device >= GGML_CUDA_MAX_DEVICES ||
        lctx.doorbell_dev == nullptr || dst == nullptr || stream == nullptr) {
        return;
    }
    moe_cpu_doorbell_page * page_dev = (moe_cpu_doorbell_page *) lctx.doorbell_dev;
    const cudaStream_t s = (cudaStream_t) stream;
    // Pure L2 spin cap: RDNA s_sleep(16) pauses ~0.35-0.5 us, so 1,000,000 spins bounds pure-L2
    // wait time below Windows WDDM 2000 ms TDR. L3-delegated ops use real wall_clock64() ticks
    // (4 ms soft / 8 ms stall / 150 ms hard) with calibrated spin fallback when ticks_per_ms == 0.
    // B2 diagnostic timeout injection shortens spin cap to 4096 and L3 watchdog to 1/2/4 ms.
    constexpr uint32_t kMaxGpuSpins = 1000000u;
    const bool     inject_timeout    = (get_env_config().inject_fault == MOE_CPU_INJECT_TIMEOUT);
    const uint32_t max_spins         = inject_timeout ? 4096u : kMaxGpuSpins;
    const uint64_t wall_ticks_per_ms = lctx.has_l3_lanes ? query_device_wall_ticks_per_ms(lctx.device) : 0ull;

    moe_cpu_pool_wait_acc_kernel<<<1, 256, 0, s>>>(
            page_dev,
            dst,
            lctx.is_glu ? nullptr : x_bias,
            (!lctx.is_glu && x_scale_channel_dst) ? x_scale : nullptr,
            nrows_x,
            nchannels_dst,
            n_tok,
            stride_channel_dst,
            stride_col_dst,
            fargs,
            max_spins,
            const_cast<uint32_t *>(lctx.fallback_flag_dev),
            lctx.glu_op,
            lctx.glu_limit,
            wall_ticks_per_ms,
            inject_timeout);
}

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
        void *           stream) {
    if (fallback_flag_dev == nullptr || red_dst == nullptr || dst == nullptr || red_w == nullptr ||
        nrows_x == 0u || nchannels_dst == 0u || stream == nullptr) {
        return;
    }
    moe_cpu_pool_fallback_red_dst_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
            fallback_flag_dev,
            red_dst,
            dst,
            red_w,
            red_scale,
            red_wscale,
            red_ids,
            red_ids_stride,
            red_wscale_per_expert ? 1u : 0u,
            red_contract ? 1u : 0u,
            nrows_x,
            nchannels_dst,
            stride_channel_dst);
}

bool moe_cpu_pool_v8_l3_enabled() {
    const moe_cpu_pool_config & cfg = get_env_config();
    return cfg.mode != MOE_CPU_POOL_OFF && cfg.v8_l3_inplace;
}

bool moe_cpu_pool_v8_promote_enabled() {
    const moe_cpu_pool_config & cfg = get_env_config();
    return cfg.mode != MOE_CPU_POOL_OFF && cfg.v8_l3_inplace && cfg.v8_promote;
}

bool moe_cpu_pool_v8_fault_latched(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return true;
    }
    return g_devs_ptr()[device].v8_l3_fault_latch.load(std::memory_order_acquire);
}

void moe_cpu_pool_v8_latch_fault(int device, const char * reason) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!st.v8_l3_fault_latch.exchange(true, std::memory_order_acq_rel)) {
        GGML_LOG_WARN("moe_cpu_pool: dev %d v8 L3 fault latched (%s); failing closed to v7.1b L2-only\n",
                      device, reason != nullptr ? reason : "unknown");
    }
}

double moe_cpu_pool_v8_promote_max_gbps() {
    return get_env_config().v8_promote_max_gbps;
}

int moe_cpu_pool_v8_promote_max_experts_per_tok() {
    return get_env_config().v8_promote_max_exp_per_tok;
}

static __global__ void moe_cpu_pool_v8_rescue_post_kernel(
        const moe_cpu_doorbell_job * jobs,
        const float *                raw_buf,
        uint32_t                     nj,
        uint32_t                     gpu_glu_u,
        uint32_t                     floats_per_job,
        float *                      dst,
        const float *                x_bias,
        const float *                x_scale,
        uint32_t                     nrows_x,
        uint32_t                     nchannels_dst,
        uint32_t                     n_tok,
        uint32_t                     stride_channel_dst,
        uint32_t                     stride_col_dst,
        moe_cpu_pool_fusion_args     fargs,
        ggml_glu_op                  glu_op,
        float                        glu_limit) {
    const bool gpu_glu = (gpu_glu_u != 0u);
    for (uint32_t j = 0u; j < nj; ++j) {
        const moe_cpu_doorbell_job jb = jobs[j];
        const float scale = (x_scale != nullptr)
            ? x_scale[(size_t) jb.channel_dst + (size_t) jb.token_idx * (size_t) nchannels_dst]
            : 1.0f;
        float * drow = dst + (size_t) jb.channel_dst * (size_t) stride_channel_dst +
                             (size_t) jb.token_idx   * (size_t) stride_col_dst;
        const float * srow = raw_buf + (size_t) j * (size_t) floats_per_job;
        const float * grow = gpu_glu ? (srow + nrows_x) : nullptr;
        const int32_t raw_e = moe_cpu_dev_id_raw_expert(jb.expert_id);
        const size_t  bias_base = (size_t) raw_e * (size_t) stride_channel_dst;

        for (uint32_t r = threadIdx.x; r < nrows_x; r += 256u) {
            float v = gpu_glu ? ggml_cuda_op_glu_single(glu_op, grow[r], srow[r], glu_limit) : srow[r];
            if (x_scale != nullptr) {
                v *= scale;
            }
            if (x_bias != nullptr) {
                v += x_bias[bias_base + r];
            }
            drow[r] = v;
        }
    }
    __syncthreads();

    if (fargs.glu_q8 != nullptr && n_tok == 1u && (nrows_x % QK8_1) == 0u) {
        const uint32_t n_groups = nrows_x / QK8_1;
        const uint32_t warp_id  = threadIdx.x >> 5;
        const uint32_t lane_id  = threadIdx.x & 31u;
        block_q8_1 *   glu_q8   = (block_q8_1 *) fargs.glu_q8;

        for (uint32_t j = 0u; j < nj; ++j) {
            const uint32_t ch    = jobs[j].channel_dst;
            const float *  drow  = dst + (size_t) ch * (size_t) stride_channel_dst;
            block_q8_1 *   ybase = glu_q8 + (size_t) ch * (size_t) fargs.glu_q8_stride_channel;

            for (uint32_t g = warp_id; g < n_groups; g += 8u) {
                const float  xi   = drow[g * QK8_1 + lane_id];
                float        amax = fabsf(xi);
                amax              = warp_reduce_max<QK8_1>(amax);
                const float  d    = amax / 127.0f;
                const int8_t q    = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
                const float  sum  = d * warp_reduce_sum<QK8_1, true>((int) q);
                block_q8_1 * y    = ybase + g;
                y->qs[lane_id]    = q;
                if (lane_id == 0u) {
                    y->ds = make_half2(d, sum);
                }
            }
            if (fargs.glu_q8_stride_channel > n_groups) {
                char * pad0 = (char *) (ybase + n_groups);
                char * pad1 = (char *) (ybase + fargs.glu_q8_stride_channel);
                for (char * p = pad0 + threadIdx.x; p < pad1; p += 256u) {
                    *p = 0;
                }
            }
        }
        __syncthreads();
    }

    if (fargs.red_dst != nullptr && n_tok == 1u && nchannels_dst > 0u) {
        const float   s0       = fargs.red_scale != nullptr ? fargs.red_scale[0] : 1.0f;
        const float * ws_e     = fargs.red_wscale;
        const bool    ws_by_id = fargs.red_wscale_per_expert;
        auto wscale_at = [&](uint32_t e) -> float {
            if (ws_e == nullptr) {
                return 1.0f;
            }
            if (!ws_by_id) {
                return ws_e[0];
            }
            const int32_t id = fargs.red_ids[(size_t) e * (size_t) fargs.red_ids_stride];
            return id >= 0 ? ws_e[id] : 1.0f;
        };

        for (uint32_t r = threadIdx.x; r < nrows_x; r += 256u) {
            if (!fargs.red_contract) {
#pragma clang fp contract(off)
                float sum = ((dst[r] * wscale_at(0u)) * s0) * fargs.red_w[0];
                for (uint32_t e = 1u; e < nchannels_dst; ++e) {
                    const float s = fargs.red_scale != nullptr ? fargs.red_scale[e] : 1.0f;
                    sum += ((dst[(size_t) e * (size_t) stride_channel_dst + r] * wscale_at(e)) * s) * fargs.red_w[e];
                }
                fargs.red_dst[r] = sum;
            } else {
                float sum = ((dst[r] * wscale_at(0u)) * s0) * fargs.red_w[0];
                for (uint32_t e = 1u; e < nchannels_dst; ++e) {
                    const float s = fargs.red_scale != nullptr ? fargs.red_scale[e] : 1.0f;
                    sum += ((dst[(size_t) e * (size_t) stride_channel_dst + r] * wscale_at(e)) * s) * fargs.red_w[e];
                }
                fargs.red_dst[r] = sum;
            }
        }
    }
}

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
        void *                           stream) {
    if (!lctx.active || !lctx.has_l3_eligible || !lctx.has_l3_lanes || lctx.capturing ||
        lctx.device < 0 || lctx.device >= GGML_CUDA_MAX_DEVICES ||
        lctx.slot_idx < 0 || lctx.slot_idx >= kMaxStreamSlots ||
        lctx.fallback_flag_dev == nullptr || stream == nullptr) {
        return true;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[lctx.device];
    const int si = lctx.slot_idx;
    uint32_t * fb_host = nullptr;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.fb_flags_host == nullptr) {
            ggml_host_alloc_desc hdesc{};
            hdesc.scope     = GGML_HOST_ALLOC_SCOPE_DEVICE;
            hdesc.size      = (size_t) kMaxStreamSlots * sizeof(uint32_t);
            hdesc.alignment = 64;
            hdesc.portable  = true;
            hdesc.mapped    = false;
            hdesc.tag       = "moe-v8-fb-flags";
            ggml_host_alloc_t halloc = ggml_host_alloc_new(&hdesc);
            if (halloc != nullptr) {
                uint32_t * p = (uint32_t *) ggml_host_alloc_host_ptr(halloc);
                if (p != nullptr) {
                    std::memset(p, 0, (size_t) kMaxStreamSlots * sizeof(uint32_t));
                    st.fb_flags_host_alloc = halloc;
                    st.fb_flags_host       = p;
                } else {
                    ggml_host_alloc_free(halloc);
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        fb_host = st.fb_flags_host;
    }

    const cudaStream_t s = (cudaStream_t) stream;
    moe_cpu_doorbell_page * page = st.slots[si].page_host_atomic.load(std::memory_order_acquire);

    // P1-1: For any actual L3-delegated op (has_l3_lanes == true), ALWAYS verify the 4-byte
    // fallback flag + cpu_err_code at the exact same safety point BEFORE K_{next} runs
    // (pure L2 ops returned above with zero sync).
    uint32_t cur_fb = MOE_FB_NONE;
    if (fb_host != nullptr) {
        (void) cudaMemcpyAsync(&fb_host[si], lctx.fallback_flag_dev, sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
        (void) cudaStreamSynchronize(s);
        cur_fb = __atomic_load_n(&fb_host[si], __ATOMIC_ACQUIRE);
    } else {
        (void) cudaStreamSynchronize(s);
        cur_fb = (page != nullptr) ? __atomic_load_n(&page->fallback_needed, __ATOMIC_ACQUIRE) : MOE_FB_HOST_RESCUE;
    }
    const uint32_t cur_err    = (page != nullptr) ? __atomic_load_n(&page->cpu_err_code, __ATOMIC_ACQUIRE) : MOE_CPU_ERR_OK;
    const bool     page_valid = (page != nullptr && lctx.doorbell_dev != nullptr && dst != nullptr && nrows_x > 0u);
    const uint32_t page_op_id = (page != nullptr) ? page->op_id : 0u;
    const uint32_t page_nj    = (page != nullptr) ? page->n_jobs : 0u;

    const moe_cpu_v8_fault_action action = moe_cpu_v8_select_active_fault_action(
            lctx.has_l3_lanes,
            cur_fb,
            cur_err,
            page_valid,
            page_op_id,
            lctx.op_id,
            page_nj);
    if (action == MOE_V8_FAULT_ACTION_NONE) {
        return true;
    }

    moe_cpu_pool_v8_latch_fault(lctx.device, cur_err != MOE_CPU_ERR_OK ? "sync_rescue_cpu_err" : "sync_rescue_fb_flag");
    st.stat_l3_host_rescues.fetch_add(1, std::memory_order_relaxed);
    if (fb_host != nullptr) {
        __atomic_store_n(&fb_host[si], MOE_FB_NONE, __ATOMIC_RELEASE);
    }
    if (action == MOE_V8_FAULT_ACTION_RESCUE_VIA_DIRTY_L3) {
        return false;
    }

    moe_cpu_op_desc desc{};
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (lctx.op_id < (uint32_t) st.ops.size()) {
            desc = st.ops[lctx.op_id];
        } else {
            return false;
        }
    }
    const uint32_t nj = page_nj;
    if (nj == 0u || nj > MOE_CPU_POOL_MAX_JOBS || desc.up_host == nullptr || desc.nrows_x != (int) nrows_x) {
        return false;
    }
    const size_t row_b = moe_cpu_row_bytes_for_qtype(desc.qtype, desc.ncols_x);
    if (row_b == 0 || desc.up_row_stride < row_b ||
        (size_t) (desc.nrows_x - 1) > (SIZE_MAX - row_b) / desc.up_row_stride) {
        return false;
    }
    const size_t up_body = (size_t) (desc.nrows_x - 1) * desc.up_row_stride + row_b;
    if (desc.up_src_off > SIZE_MAX - up_body) {
        return false;
    }
    const size_t up_need_bytes = desc.up_src_off + up_body;
    const size_t up_total_bytes = (desc.up_n_experts > 0 && desc.up_host_bytes > 0 &&
        (uint64_t) desc.up_n_experts <= UINT64_MAX / (uint64_t) desc.up_host_bytes)
        ? (size_t) desc.up_n_experts * desc.up_host_bytes : 0;
    size_t gt_need_bytes  = 0;
    size_t gt_total_bytes = 0;
    if (desc.is_glu) {
        if (desc.gate_row_stride < row_b ||
            (size_t) (desc.nrows_x - 1) > (SIZE_MAX - row_b) / desc.gate_row_stride) {
            return false;
        }
        const size_t gt_body = (size_t) (desc.nrows_x - 1) * desc.gate_row_stride + row_b;
        if (desc.gate_src_off > SIZE_MAX - gt_body) {
            return false;
        }
        gt_need_bytes = desc.gate_src_off + gt_body;
        gt_total_bytes = (desc.gate_n_experts > 0 && desc.gate_host_bytes > 0 &&
            (uint64_t) desc.gate_n_experts <= UINT64_MAX / (uint64_t) desc.gate_host_bytes)
            ? (size_t) desc.gate_n_experts * desc.gate_host_bytes : 0;
    }

    const uint32_t floats_per_job = desc.is_glu ? (2u * nrows_x) : nrows_x;
    std::vector<float> tmp_out((size_t) nj * (size_t) floats_per_job, 0.0f);
    moe_cpu_gemv_task rescue_tasks[MOE_CPU_POOL_MAX_JOBS]{};
    uint32_t n_ok = 0u;
    for (uint32_t j = 0u; j < nj; ++j) {
        const moe_cpu_doorbell_job jb = page->jobs[j];
        const int32_t up_raw = moe_cpu_id_raw_expert(jb.expert_id);
        uint32_t ec = MOE_CPU_ERR_OK;
        if (!moe_cpu_v8_validate_l3_expert_addr(desc.up_host, up_total_bytes, desc.up_host_bytes,
                                                desc.up_n_experts, up_raw, up_need_bytes, &ec)) {
            return false;
        }
        const uint8_t * up_ptr = (const uint8_t *) desc.up_host + (size_t) up_raw * desc.up_host_bytes + desc.up_src_off;
        const uint8_t * gt_ptr = nullptr;
        if (desc.is_glu) {
            const int32_t gt_raw = moe_cpu_id_raw_expert(jb.gate_expert_id);
            if (!moe_cpu_v8_validate_l3_expert_addr(desc.gate_host, gt_total_bytes, desc.gate_host_bytes,
                                                    desc.gate_n_experts, gt_raw, gt_need_bytes, &ec)) {
                return false;
            }
            gt_ptr = (const uint8_t *) desc.gate_host + (size_t) gt_raw * desc.gate_host_bytes + desc.gate_src_off;
        }
        moe_cpu_gemv_task & tk = rescue_tasks[n_ok];
        tk                   = moe_cpu_gemv_task{};
        tk.qtype             = desc.qtype;
        tk.up_base           = up_ptr;
        tk.up_row_stride     = desc.up_row_stride;
        tk.gate_base         = gt_ptr;
        tk.gate_row_stride   = desc.gate_row_stride;
        tk.x_q8_1            = page->x_buf + jb.x_byte_off;
        tk.out               = tmp_out.data() + (size_t) j * (size_t) floats_per_job;
        tk.ncols_x           = desc.ncols_x;
        tk.nrows_x           = desc.nrows_x;
        tk.glu_op            = desc.glu_op;
        tk.glu_limit         = desc.glu_limit;
        tk.q4k_order         = desc.q4k_order;
        tk.iq_order          = desc.iq_order;
        tk.q6k_order         = desc.q6k_order;
        tk.q80_order         = desc.q80_order;
        tk.emit_raw_glu_dots = desc.is_glu;
        ++n_ok;
    }
    if (n_ok != nj) {
        return false;
    }
    g_worker_pool_ref().run_batch(rescue_tasks, (int) n_ok, use_avx2_runtime());

    float * raw_dev = nullptr;
    const size_t raw_bytes = tmp_out.size() * sizeof(float);
    if (cudaMalloc((void **) &raw_dev, raw_bytes) != cudaSuccess || raw_dev == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    (void) cudaMemcpyAsync(raw_dev, tmp_out.data(), raw_bytes, cudaMemcpyHostToDevice, s);
    moe_cpu_pool_v8_rescue_post_kernel<<<1, 256, 0, s>>>(
            ((const moe_cpu_doorbell_page *) lctx.doorbell_dev)->jobs,
            raw_dev,
            nj,
            desc.is_glu ? 1u : 0u,
            floats_per_job,
            dst,
            lctx.is_glu ? nullptr : x_bias,
            (!lctx.is_glu && x_scale_channel_dst) ? x_scale : nullptr,
            nrows_x,
            nchannels_dst,
            n_tok,
            stride_channel_dst,
            stride_col_dst,
            fargs,
            lctx.glu_op,
            lctx.glu_limit);
    (void) cudaStreamSynchronize(s);
    (void) cudaFree(raw_dev);
    GGML_LOG_INFO("moe_cpu_pool: dev %d v8 sync-rescue recovered op_id=%u jobs=%u fb=%u err=%u\n",
                  lctx.device, lctx.op_id, nj, cur_fb, cur_err);
    return true;
}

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
        bool                             rescue_all_delegated) {
    if (up_desc.cpu_ids_dev == nullptr || up_desc.host == nullptr || src1_q8_1 == nullptr ||
        dst == nullptr || stream == nullptr || ncols_x == 0u || nrows_x == 0u ||
        nchannels_dst == 0u || n_tok == 0u || nchannels_y == 0u) {
        return;
    }
    if (is_glu && (gate_desc == nullptr || gate_desc->cpu_ids_dev == nullptr || gate_desc->host == nullptr)) {
        return;
    }
    if (up_desc.device < 0 || up_desc.device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    const moe_cpu_qtype qt = moe_cpu_pool_qtype_from_ggml(up_desc.wtype);
    if (!moe_cpu_pool_qtype_supported(qt)) {
        return;
    }
    const bool staged_has_l3 = up_desc.cpu_ids_has_l3 || (is_glu && gate_desc != nullptr && gate_desc->cpu_ids_has_l3);
    if (!rescue_all_delegated && !staged_has_l3) {
        return;
    }
    const size_t total_ids = (size_t) nchannels_dst * (size_t) n_tok;
    if (total_ids == 0u || total_ids > 4096u) {
        return;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    std::vector<int32_t> up_ids(total_ids, -1);
    std::vector<int32_t> gt_ids(is_glu ? total_ids : 0u, -1);
    (void) cudaMemcpyAsync(up_ids.data(), up_desc.cpu_ids_dev, total_ids * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    if (is_glu) {
        (void) cudaMemcpyAsync(gt_ids.data(), gate_desc->cpu_ids_dev, total_ids * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    }
    (void) cudaStreamSynchronize(s);

    std::vector<moe_cpu_doorbell_job> l3_jobs;
    std::vector<int32_t> l3_up_raw;
    std::vector<int32_t> l3_gt_raw;
    for (uint32_t tok = 0u; tok < n_tok; ++tok) {
        for (uint32_t ch = 0u; ch < nchannels_dst; ++ch) {
            const size_t idx = (size_t) tok * (size_t) nchannels_dst + (size_t) ch;
            const int32_t ue = up_ids[idx];
            const int32_t ge = is_glu ? gt_ids[idx] : -1;
            const bool has_l3  = moe_cpu_id_is_l3_sentinel(ue) || (is_glu && moe_cpu_id_is_l3_sentinel(ge));
            const bool has_any = (ue >= 0) || (is_glu && ge >= 0);
            if (!(rescue_all_delegated ? has_any : has_l3)) {
                continue;
            }
            const int32_t ue_raw    = (ue >= 0) ? moe_cpu_id_raw_expert(ue) : -1;
            const int32_t ge_raw    = (is_glu && ge >= 0) ? moe_cpu_id_raw_expert(ge) : -1;
            const int32_t up_id_eff = (ue >= 0) ? ue : ge_raw;
            const int32_t gt_id_eff = is_glu ? ((ge >= 0) ? ge : ue_raw) : -1;
            moe_cpu_doorbell_job jb{};
            jb.expert_id      = up_id_eff;
            jb.gate_expert_id = gt_id_eff;
            jb.token_idx      = tok;
            jb.channel_dst    = ch;
            l3_jobs.push_back(jb);
            l3_up_raw.push_back(moe_cpu_id_raw_expert(up_id_eff));
            l3_gt_raw.push_back(is_glu ? moe_cpu_id_raw_expert(gt_id_eff) : -1);
        }
    }
    if (l3_jobs.empty()) {
        return;
    }

    const size_t row_b = moe_cpu_row_bytes_for_qtype(qt, (int) ncols_x);
    const size_t up_rs = up_desc.host_pitch > 0 ? up_desc.host_pitch : row_b;
    const size_t gt_rs = (is_glu && gate_desc->host_pitch > 0) ? gate_desc->host_pitch : row_b;
    const size_t x_row_bytes = (size_t) (ncols_x / 32u) * 36u;
    if (row_b == 0 || x_row_bytes == 0 || up_rs < row_b ||
        (size_t) (nrows_x - 1u) > (SIZE_MAX - row_b) / up_rs) {
        return;
    }
    const size_t up_body = (size_t) (nrows_x - 1u) * up_rs + row_b;
    if (up_desc.src_off > SIZE_MAX - up_body) {
        return;
    }
    const size_t up_need  = up_desc.src_off + up_body;
    const size_t up_total = (up_desc.n_experts > 0 && up_desc.host_bytes > 0 &&
        (uint64_t) up_desc.n_experts <= UINT64_MAX / (uint64_t) up_desc.host_bytes)
        ? (size_t) up_desc.n_experts * up_desc.host_bytes : 0;
    size_t gt_need = 0, gt_total = 0;
    if (is_glu) {
        if (gt_rs < row_b || (size_t) (nrows_x - 1u) > (SIZE_MAX - row_b) / gt_rs) {
            return;
        }
        const size_t gt_body = (size_t) (nrows_x - 1u) * gt_rs + row_b;
        if (gate_desc->src_off > SIZE_MAX - gt_body) {
            return;
        }
        gt_need  = gate_desc->src_off + gt_body;
        gt_total = (gate_desc->n_experts > 0 && gate_desc->host_bytes > 0 &&
            (uint64_t) gate_desc->n_experts <= UINT64_MAX / (uint64_t) gate_desc->host_bytes)
            ? (size_t) gate_desc->n_experts * gate_desc->host_bytes : 0;
    }

    const uint32_t nj = (uint32_t) l3_jobs.size();
    const uint32_t floats_per_job = is_glu ? (2u * nrows_x) : nrows_x;
    std::vector<uint8_t> x_host((size_t) nj * x_row_bytes, 0u);
    std::vector<float>   tmp_out((size_t) nj * (size_t) floats_per_job, 0.0f);
    std::vector<moe_cpu_gemv_task> tasks(nj);
    const moe_cpu_glu_op     mapped_glu = is_glu ? map_ggml_glu(glu_op) : MOE_CPU_GLU_NONE;
    const moe_cpu_task_route task_route = moe_cpu_pool_task_route_for_device(up_desc.device, qt);
    const moe_cpu_q4k_order  q4k_order  = task_route.q4k_order;
    const moe_cpu_iq_order   iq_order   = task_route.iq_order;
    const moe_cpu_q6k_order  q6k_order  = task_route.q6k_order;
    const moe_cpu_q80_order  q80_order  = task_route.q80_order;

    for (uint32_t j = 0u; j < nj; ++j) {
        const moe_cpu_doorbell_job & jb = l3_jobs[j];
        const uint32_t y_ch = jb.channel_dst % nchannels_y;
        const size_t x_off = ((size_t) jb.token_idx * (size_t) stride_col_y_blocks +
                              (size_t) y_ch * (size_t) stride_channel_y_blocks) * 36u;
        (void) cudaMemcpyAsync(x_host.data() + (size_t) j * x_row_bytes,
                               (const uint8_t *) src1_q8_1 + x_off,
                               x_row_bytes, cudaMemcpyDeviceToHost, s);
    }
    (void) cudaStreamSynchronize(s);

    for (uint32_t j = 0u; j < nj; ++j) {
        uint32_t ec = MOE_CPU_ERR_OK;
        if (!moe_cpu_v8_validate_l3_expert_addr(up_desc.host, up_total, up_desc.host_bytes,
                                                up_desc.n_experts, l3_up_raw[j], up_need, &ec)) {
            return;
        }
        const uint8_t * up_ptr = (const uint8_t *) up_desc.host +
                                 (size_t) l3_up_raw[j] * up_desc.host_bytes + up_desc.src_off;
        const uint8_t * gt_ptr = nullptr;
        if (is_glu) {
            if (!moe_cpu_v8_validate_l3_expert_addr(gate_desc->host, gt_total, gate_desc->host_bytes,
                                                    gate_desc->n_experts, l3_gt_raw[j], gt_need, &ec)) {
                return;
            }
            gt_ptr = (const uint8_t *) gate_desc->host +
                     (size_t) l3_gt_raw[j] * gate_desc->host_bytes + gate_desc->src_off;
        }
        moe_cpu_gemv_task & tk = tasks[j];
        tk                   = moe_cpu_gemv_task{};
        tk.qtype             = qt;
        tk.up_base           = up_ptr;
        tk.up_row_stride     = up_rs;
        tk.gate_base         = gt_ptr;
        tk.gate_row_stride   = gt_rs;
        tk.x_q8_1            = x_host.data() + (size_t) j * x_row_bytes;
        tk.out               = tmp_out.data() + (size_t) j * (size_t) floats_per_job;
        tk.ncols_x           = (int) ncols_x;
        tk.nrows_x           = (int) nrows_x;
        tk.glu_op            = mapped_glu;
        tk.glu_limit         = glu_limit;
        tk.q4k_order         = q4k_order;
        tk.iq_order          = iq_order;
        tk.q6k_order         = q6k_order;
        tk.q80_order         = q80_order;
        tk.emit_raw_glu_dots = is_glu;
    }
    g_worker_pool_ref().run_batch(tasks.data(), (int) nj, use_avx2_runtime());

    float * raw_dev = nullptr;
    moe_cpu_doorbell_job * jobs_dev = nullptr;
    const size_t raw_bytes  = tmp_out.size() * sizeof(float);
    const size_t jobs_bytes = l3_jobs.size() * sizeof(moe_cpu_doorbell_job);
    if (cudaMalloc((void **) &raw_dev, raw_bytes) != cudaSuccess || raw_dev == nullptr) {
        (void) cudaGetLastError();
        return;
    }
    if (cudaMalloc((void **) &jobs_dev, jobs_bytes) != cudaSuccess || jobs_dev == nullptr) {
        (void) cudaGetLastError();
        (void) cudaFree(raw_dev);
        return;
    }
    (void) cudaMemcpyAsync(raw_dev, tmp_out.data(), raw_bytes, cudaMemcpyHostToDevice, s);
    (void) cudaMemcpyAsync(jobs_dev, l3_jobs.data(), jobs_bytes, cudaMemcpyHostToDevice, s);
    moe_cpu_pool_v8_rescue_post_kernel<<<1, 256, 0, s>>>(
            jobs_dev,
            raw_dev,
            nj,
            is_glu ? 1u : 0u,
            floats_per_job,
            dst,
            is_glu ? nullptr : x_bias,
            (!is_glu && x_scale_channel_dst) ? x_scale : nullptr,
            nrows_x,
            nchannels_dst,
            n_tok,
            stride_channel_dst,
            stride_col_dst,
            fargs,
            glu_op,
            glu_limit);
    (void) cudaStreamSynchronize(s);
    (void) cudaFree(jobs_dev);
    (void) cudaFree(raw_dev);
    g_devs_ptr()[up_desc.device].stat_l3_host_rescues.fetch_add(1, std::memory_order_relaxed);
    GGML_LOG_INFO("moe_cpu_pool: dev %d v8 dirty-l3 rescue recovered jobs=%u\n", up_desc.device, nj);
}

void moe_cpu_pool_abort_waits(int device) {
    if (device < 0) {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            abort_device_waits(d);
        }
    } else if (device < GGML_CUDA_MAX_DEVICES) {
        abort_device_waits(device);
    }
}

void moe_cpu_pool_forget_all(int device) {
    if (device < 0) {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            release_and_teardown_device(d);
        }
        g_worker_pool_ref().shutdown();
    } else if (device < GGML_CUDA_MAX_DEVICES) {
        release_and_teardown_device(device);
        if (g_active_dev_count.load(std::memory_order_acquire) <= 0) {
            g_worker_pool_ref().shutdown();
        }
    }
}

void moe_cpu_pool_report() {
    moe_cpu_dev_state * devs = g_devs_ptr();
    int64_t tot_batches    = 0;
    int64_t tot_jobs       = 0;
    int64_t tot_bytes      = 0;
    int64_t tot_us         = 0;
    int64_t tot_updates    = 0;
    int64_t tot_timeouts   = 0;
    int64_t tot_overflows  = 0;
    int64_t tot_gpu_fb     = 0;
    int64_t tot_dirty_fb   = 0;
    int64_t tot_l2_reads   = 0;
    int64_t tot_host_reads = 0;
    int64_t tot_fallbacks        = 0;
    int64_t tot_invalid          = 0;
    int64_t tot_pregate_cfg      = 0;
    int64_t tot_pregate_admits   = 0;
    int64_t tot_pregate_bench    = 0;
    int64_t tot_no_idle_yields   = 0;
    int64_t tot_l2_miss_bytes    = 0;
    int64_t tot_l3_miss_bytes    = 0;
    double  rep_ext_cpu          = 0.0;
    int     rep_avail_idle_cores = 0;
    int     rep_active_threads   = 0;
    double  rep_l2_mib_per_tok   = 0.0;
    double  rep_l3_mib_per_tok   = 0.0;
    double  rep_l2_exc_mib       = 0.0;
    double  rep_l3_exc_mib       = 0.0;
    moe_cpu_pool_pregate_tier rep_tier = MOE_CPU_PREGATE_TIER_NONE;
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        tot_batches        += devs[d].stat_batches.load(std::memory_order_relaxed);
        tot_jobs           += devs[d].stat_jobs.load(std::memory_order_relaxed);
        tot_bytes          += devs[d].stat_bytes.load(std::memory_order_relaxed);
        tot_us             += devs[d].stat_us.load(std::memory_order_relaxed);
        tot_updates        += devs[d].stat_pcie_updates.load(std::memory_order_relaxed);
        tot_timeouts       += devs[d].stat_gpu_timeouts.load(std::memory_order_relaxed);
        tot_overflows      += devs[d].stat_gpu_overflows.load(std::memory_order_relaxed);
        tot_gpu_fb         += devs[d].stat_gpu_fallbacks.load(std::memory_order_relaxed);
        tot_dirty_fb       += devs[d].stat_dirty_fallbacks.load(std::memory_order_relaxed);
        tot_l2_reads       += devs[d].stat_l2_reads.load(std::memory_order_relaxed);
        tot_host_reads     += devs[d].stat_host_reads.load(std::memory_order_relaxed);
        tot_fallbacks      += devs[d].stat_l2_fence_fallbacks.load(std::memory_order_relaxed);
        tot_invalid        += devs[d].stat_graph_invalidations.load(std::memory_order_relaxed);
        tot_pregate_admits += devs[d].stat_pregate_admits.load(std::memory_order_relaxed);
        tot_pregate_bench  += devs[d].stat_pregate_cpu_bench_calls.load(std::memory_order_relaxed);
        tot_no_idle_yields += devs[d].stat_no_idle_cores_yields.load(std::memory_order_relaxed);
        tot_l2_miss_bytes  += devs[d].stat_l2_miss_bytes.load(std::memory_order_relaxed);
        tot_l3_miss_bytes  += devs[d].stat_l3_miss_bytes.load(std::memory_order_relaxed);
        if (devs[d].pregate_configured.load(std::memory_order_acquire)) {
            ++tot_pregate_cfg;
            const double ec = (double) devs[d].last_ext_cpu_busy_bps.load(std::memory_order_relaxed) * 1e-4;
            if (ec > rep_ext_cpu) {
                rep_ext_cpu = ec;
            }
            rep_avail_idle_cores = devs[d].last_avail_idle_cores.load(std::memory_order_relaxed);
            rep_active_threads   = devs[d].last_active_threads.load(std::memory_order_relaxed);
            double dl2 = 0.0, dl3 = 0.0, cl2 = 0.0, cl3 = 0.0;
            int64_t et = 0;
            snapshot_pregate_traffic(devs[d], dl2, dl3, cl2, cl3, et);
            if (dl2 > rep_l2_mib_per_tok) { rep_l2_mib_per_tok = dl2; }
            if (dl3 > rep_l3_mib_per_tok) { rep_l3_mib_per_tok = dl3; }
            const double exc2 = (double) devs[d].last_pregate_l2_excess_milli.load(std::memory_order_relaxed) * 1e-3;
            const double exc3 = (double) devs[d].last_pregate_l3_excess_milli.load(std::memory_order_relaxed) * 1e-3;
            if (exc2 > rep_l2_exc_mib) { rep_l2_exc_mib = exc2; }
            if (exc3 > rep_l3_exc_mib) { rep_l3_exc_mib = exc3; }
            const moe_cpu_pool_pregate_tier dt =
                (moe_cpu_pool_pregate_tier) devs[d].pregate_last_tier.load(std::memory_order_relaxed);
            if ((int) dt > (int) rep_tier) {
                rep_tier = dt;
            }
        }
        const int n_slots = devs[d].n_stream_slots.load(std::memory_order_acquire);
        for (int si = 0; si < n_slots; ++si) {
            moe_cpu_doorbell_page * page = devs[d].slots[si].page_host_atomic.load(std::memory_order_acquire);
            if (page != nullptr) {
                tot_timeouts  += (int64_t) page->gpu_timeouts;
                tot_overflows += (int64_t) page->gpu_overflows;
                tot_gpu_fb    += (int64_t) __atomic_load_n(&page->gpu_fallbacks, __ATOMIC_RELAXED);
            }
        }
    }
    const bool has_pregate = (tot_pregate_cfg > 0 || tot_pregate_admits > 0 ||
                              tot_pregate_bench > 0 || tot_no_idle_yields > 0);
    if (tot_jobs <= 0 && tot_timeouts <= 0 && tot_overflows <= 0 && tot_gpu_fb <= 0 &&
        tot_dirty_fb <= 0 && !has_pregate) {
        return;
    }
    if (has_pregate) {
        constexpr double kInvMiB = 1.0 / (1024.0 * 1024.0);
        GGML_LOG_INFO("moe_cpu_pool: pregate_admits=%lld pregate_cpu_bench_calls=%lld "
                      "no_idle_cores_yields=%lld ext_cpu=%.3f avail_idle_cores=%d active_threads=%d "
                      "l2_mib_per_tok=%.1f l3_mib_per_tok=%.1f l2_exc=%.1f l3_exc=%.1f "
                      "cum_l2_cold_mib=%.1f cum_l3_cold_mib=%.1f tier=%s\n",
                      (long long) tot_pregate_admits,
                      (long long) tot_pregate_bench,
                      (long long) tot_no_idle_yields,
                      rep_ext_cpu,
                      rep_avail_idle_cores,
                      rep_active_threads,
                      rep_l2_mib_per_tok,
                      rep_l3_mib_per_tok,
                      rep_l2_exc_mib,
                      rep_l3_exc_mib,
                      (double) tot_l2_miss_bytes * kInvMiB,
                      (double) tot_l3_miss_bytes * kInvMiB,
                      moe_cpu_pool_pregate_tier_name(rep_tier));
    }
    if (tot_jobs <= 0 && tot_timeouts <= 0 && tot_overflows <= 0 && tot_gpu_fb <= 0 && tot_dirty_fb <= 0) {
        return;
    }
    const double  mib       = (double) tot_bytes / (1024.0 * 1024.0);
    const double  ms        = (double) tot_us / 1000.0;
    const double  gbs       = tot_us > 0 ? ((double) tot_bytes / ((double) tot_us * 1e-6)) / 1e9 : 0.0;
    const int64_t tot_reads = tot_l2_reads + tot_host_reads;
    const double  l2_pct    = tot_reads > 0 ? (100.0 * (double) tot_l2_reads / (double) tot_reads) : 0.0;
    GGML_LOG_INFO("moe_cpu_pool: batches=%lld jobs=%lld weight_read=%.1f MiB time=%.1f ms (%.1f GB/s) "
                  "l2_ram=%lld/%lld (%.1f%%) l2_only=%s pcie_frac_updates=%lld gpu_timeouts=%lld "
                  "gpu_overflows=%lld avx2=%s\n",
                  (long long) tot_batches, (long long) tot_jobs, mib, ms, gbs,
                  (long long) tot_l2_reads, (long long) tot_reads, l2_pct,
                  get_env_config().l2_only ? "on" : "off",
                  (long long) tot_updates, (long long) tot_timeouts, (long long) tot_overflows,
                  use_avx2_runtime() ? "yes" : "scalar");
    if (tot_fallbacks > 0 || tot_invalid > 0) {
        GGML_LOG_INFO("moe_cpu_pool: l2_fence_fallbacks=%lld graph_invalidations=%lld\n",
                      (long long) tot_fallbacks, (long long) tot_invalid);
    }
    if (tot_gpu_fb > 0 || tot_dirty_fb > 0) {
        GGML_LOG_INFO("moe_cpu_pool: gpu_fallbacks=%lld dirty_fallbacks=%lld\n",
                      (long long) tot_gpu_fb, (long long) tot_dirty_fb);
    }
    int64_t tot_l3_jobs       = 0;
    int64_t tot_l3_prom_ok    = 0;
    int64_t tot_l3_prom_1hit  = 0;
    int64_t tot_l3_prom_bw    = 0;
    int64_t tot_l3_rescues    = 0;
    int     any_l3_latched    = 0;
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        tot_l3_jobs      += devs[d].stat_l3_inplace_jobs.load(std::memory_order_relaxed);
        tot_l3_prom_ok   += devs[d].stat_l3_promote_ok.load(std::memory_order_relaxed);
        tot_l3_prom_1hit += devs[d].stat_l3_promote_skip_1hit.load(std::memory_order_relaxed);
        tot_l3_prom_bw   += devs[d].stat_l3_promote_skip_bw.load(std::memory_order_relaxed);
        tot_l3_rescues   += devs[d].stat_l3_host_rescues.load(std::memory_order_relaxed);
        if (devs[d].v8_l3_fault_latch.load(std::memory_order_acquire)) {
            any_l3_latched = 1;
        }
    }
    if (tot_l3_jobs > 0 || tot_l3_prom_ok > 0 || tot_l3_prom_1hit > 0 ||
        tot_l3_prom_bw > 0 || tot_l3_rescues > 0 || any_l3_latched != 0) {
        GGML_LOG_INFO("moe_cpu_pool: v8 l3_inplace_jobs=%lld l3_promote_ok=%lld "
                      "l3_promote_skip_1hit=%lld l3_promote_skip_bw=%lld "
                      "l3_host_rescues=%lld l3_fault_latched=%d\n",
                      (long long) tot_l3_jobs,
                      (long long) tot_l3_prom_ok,
                      (long long) tot_l3_prom_1hit,
                      (long long) tot_l3_prom_bw,
                      (long long) tot_l3_rescues,
                      any_l3_latched);
    }
}

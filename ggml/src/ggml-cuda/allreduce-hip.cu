#include "common-context.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "allreduce.cuh"
#include "allreduce-q8.cuh"

#if defined(GGML_USE_HIP)

#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

// ---------------------------------------------------------------------------
// HIP AllReduce for tensor-parallel inference across two GPUs.
//
// HIP-native port of the internal AllReduce pipeline (see allreduce.cu for
// the CUDA original and full design rationale).  Data is exchanged between
// the two GPUs by staging it through mapped pinned host memory over PCIe --
// no peer access required, so it works on any topology and, crucially, has
// lower per-call latency than RCCL's P2P transport for the small tensors that
// dominate token generation.  Used by the tensor-split path alongside RCCL:
// the dispatcher sends latency-bound small reductions here and bandwidth-
// bound large reductions to RCCL (P2P + BF16 round-trip).
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single HIP kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside* the kernel (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D hipMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside* the kernel, via HIP events between
//     streams.  This keeps the compute engine free while large transfers
//     are in flight, which matters for prefill-sized tensors.  Reductions
//     larger than the per-call inner cap are processed by an outer chunker
//     that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in mapped pinned host memory.  Each AR call
// writes a strictly increasing token (= the AR call number) into its own
// arrival int.  The peer spins until its read of the other's arrival int
// equals the token it expects for this call -- a mismatch means the peer
// hasn't arrived yet.  Tokens never repeat over realistic call rates (32-bit
// int wraps in tens of days at thousands of ARs/sec), so arrival ints don't
// need to be reset between calls; we initialize once at pipeline init and
// let the values accumulate.
//
// There is exactly one writer (the owning GPU) and one reader (the peer), so
// we don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached GPUs without NVLink, so the volatile path is the portable
// choice (and avoids HIP's spotty system-atomic support entirely).
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
    *(volatile int *)p = token;
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
    return *(const volatile int *)p;
}

// Fused-stage control (WIP): per-call staging parameters shared between the
// stage kernel (captured as the last node of each device's subgraph graph)
// and the reduce kernel.  Written device-side by the last reduce of each AR
// call (publishing the NEXT call's values); read via volatile so a partially
// updated struct only ever fails the reduce's validation and falls back to
// in-kernel staging.  Not for integration.
struct ggml_cuda_ar_stage_control {
    int slot;        // next call's pool slot
    int token;       // next call's arrival token
    int wire_bf16;   // 1: stage converts F32 -> BF16 wire
    int input_f32;   // 1: stage input is F32
};

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = 8;
static constexpr int    GGML_CUDA_AR_LARGE_SMALL_BLOCKS   = 8;
static constexpr int    GGML_CUDA_AR_LARGE_DEFAULT_BLOCKS = 16;
static constexpr size_t GGML_CUDA_AR_LARGE_SMALL_BYTES    = 6 * 1024 * 1024;
static constexpr int    GGML_CUDA_AR_LARGE_MAX_BLOCKS     = 64;
static constexpr size_t GGML_CUDA_AR_LARGE_STAGE_BYTES    = 2 * 1024 * 1024; // 2 MiB aggregate per full-duplex stage

// WIP tuning instrumentation: max profiled calls (ring).  ~32 tokens of the
// 27B at 2-5 ARs/layer/64 layers is plenty for a distribution.
static constexpr size_t GGML_CUDA_AR_PROF_MAX = 4096;

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, supports float, half, and bfloat16.
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine / host_other
// carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to host
//                          memory.
//   Phase 2 (thread 0):    write token to arrival_mine; spin until
//                          arrival_other == token.
//   Phase 3 (all threads): read T_wire vectors from host_other, cast
//                          each element to T_dst, and sum with the local
//                          sendbuf value (also rounded through T_wire so that
//                          both GPUs truncate identically -- this guarantees
//                          bit-equivalent results across the two devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
// WIP n>=2 generalization: these are defined at their canonical sites below,
// but the kernel needs them before that, so declare them here.
static constexpr int  GGML_CUDA_AR_POOL_SIZE = 2;
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB

static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB

// AR wire size at which the copy-engine path takes over from the chunked-
// kernel path.  Override via GGML_CUDA_AR_COPY_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB
// Spin-budget check decimation: the kernel re-reads wall_clock64() only every
// this many polls.  512 = 2x the measured typical spin count (p50 ~184
// polls, p90 ~283, p99 ~369 on 2x gfx1201 hybrid, depth-16384), rounded up
// to the next power of two — so the true fast path (arrivals in tens of us)
// never executes the wall_clock64() check at all, and the timeout overshoot
// (<= 512 polls, well under 0.1% of the default budget) is irrelevant.
static constexpr uint32_t GGML_CUDA_AR_SPIN_CHECK_DIV = 512;
// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);



template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_wire_base,  // contiguous across ranks: (rank*POOL + slot) * BUF_ELEMS
        int         *               arrival_base,    // ((slot*n + rank)*BLOCKS + bid) * ARRIVAL_INTS
        int                         rank,
        int                         n_devices,
        int                         slot,
        int                         count,
        int                         token,
        int64_t *                   prof_spin,
        int64_t *                   prof_start,  // WIP: wall_clock64 at kernel entry (block 0); NULL disables
        bool                        use_sleep,   // true: __builtin_amdgcn_s_sleep(1) poll; false: dummy asm spin
        const ggml_cuda_ar_stage_control * __restrict__ control,  // fused-stage state; NULL disables fast path
        bool                        write_next_control,           // last chunk: publish control for the next call
        int         *               poison_dev,                   // host-mapped flag; written on a HARD timeout; NULL disables
        int         *               slow_dev,                     // host-mapped flag; written on a SOFT timeout (diagnostic); NULL disables
        uint64_t                    spin_budget_cycles,           // soft wall_clock64() deadline; 0 = no soft check
        uint64_t                    spin_hard_budget_cycles,      // hard wall_clock64() deadline -> poison; 0 = unbounded
        T_wire       *              wire_write_base,              // where OUR wire data goes: == host_wire_base, or the peer's VRAM (P2P)
        int          *              arrival_write_base,           // where OUR arrival token goes: == arrival_base, or the peer's VRAM (P2P)
        bool                        p2p,                          // wire read base is this device's fine-grained VRAM, arrival read base its uncached VRAM; both written by the peer
        bool                        lite) {                       // P2P only: store-count drain + release flag, no system fences
    // `lite` (radiance's discipline for fine-grained peer VRAM): the peer scratch (wire) is fine-grained and the arrival flag uncached device VRAM, so
    // writes go straight to the fabric and reads are not served from a stale L2.  Waiting for this wave's
    // stores to post (s_wait_storecnt 0) and publishing the flag with a system-scope release store orders the
    // data before the flag (PCIe keeps posted writes to one peer in order) without the L2 write-back /
    // invalidate an all-thread __threadfence_system() emits per wavefront; the reader needs no acquire fence.
    // s_wait_storecnt is a gfx12 (RDNA4) instruction -- gfx11 and gfx9 reject it at compile time.  Compile the
    // lite mode out on every other target (the reader then takes the volatile/fenced path below), so the
    // kernel still builds for the whole CI arch list; the lite path is an RDNA4 optimization.
#if defined(RDNA4)
    const bool p2p_lite = p2p && lite;
#else
    const bool p2p_lite = false;
    GGML_UNUSED(lite);
#endif

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+/RDNA).  Each phase-1 iter writes one vector to host
    // memory; each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    // Elements per rank slot in the contiguous host wire buffer (T_wire units).
    constexpr size_t BUF_ELEMS = GGML_CUDA_AR_MAX_BYTES / sizeof(T_wire);

    // Own slot in the contiguous wire buffer; peers are found the same way.
    T_wire * host_mine = wire_write_base + (size_t)(rank * GGML_CUDA_AR_POOL_SIZE + slot) * BUF_ELEMS;

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    if (prof_start != nullptr && bid == 0 && tid == 0) {
        prof_start[0] = (int64_t) wall_clock64();
    }
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // Fused-stage fast path: if the stage kernel (the captured graph's last
    // node) already staged our shard + arrival token for this call, skip the
    // in-kernel phase 1.  Validate the control's slot/token/types AND our own
    // arrival so a stale, wrong-typed, or absent stage write falls back to
    // in-kernel staging (correct data, no benefit).
    constexpr bool input_is_f32 = std::is_same<T_dst, float>::value;
    constexpr bool wire_is_bf16 = std::is_same<T_wire, nv_bfloat16>::value;
    const int * my_arrival = arrival_base +
        ((size_t)(slot * n_devices + rank) * GGML_CUDA_AR_KERNEL_BLOCKS + bid) * ARRIVAL_INTS;
    // The control lives in DEVICE memory (only the one-time init values pass
    // through the host), so volatile reads are fast AND coherent there; the
    // arrival read is our own slot on the GTT ring, also stage-written and
    // completed on this stream.  (Plain cached loads of GTT are NOT coherent
    // -- L2 does not snoop host-mapped writes -- so they must stay volatile.)
    bool stage_done = false;
    if (control != nullptr) {
        stage_done =
            ggml_cuda_ar_signal_get(&control->slot)      == slot &&
            ggml_cuda_ar_signal_get(&control->token)     == token &&
            ggml_cuda_ar_signal_get(&control->wire_bf16) == (int) wire_is_bf16 &&
            ggml_cuda_ar_signal_get(&control->input_f32) == (int) input_is_f32 &&
            ggml_cuda_ar_signal_get(my_arrival)          == token;
    }

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    if (!stage_done) {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    // Commit this block's host writes before signalling.
    if (p2p_lite) {
#if defined(RDNA4)
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
        __threadfence_system();
#endif
    } else {
        __threadfence_system();
    }
    __syncthreads();

    // s_ar_timeout: set by thread 0 if its peer wait exceeds the HARD cap;
    // after the __syncthreads() below every thread sees it and the block skips
    // phase 3 (recvbuf keeps the local shard; the host detects the poison flag
    // and re-syncs the devices with a butterfly AllReduce).
    // s_ar_slow: set when the wait exceeds the SOFT budget but the peer does
    // arrive (a driver queue stop); the kernel keeps waiting, so the reduction
    // is correct.  The host only logs the slow flag once at the next call.
    __shared__ int s_ar_timeout;
    __shared__ int s_ar_slow;

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot from peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.  Block 0's
    // spin window is recorded when profiling (wall_clock64).
    if (tid == 0) {
        s_ar_timeout = 0;
        s_ar_slow    = 0;
        // Arrival slots are contiguous per rank: ((slot*n + rank)*BLOCKS + bid).
        const size_t arr_int = (size_t)(slot * n_devices + rank) * GGML_CUDA_AR_KERNEL_BLOCKS + bid;
        int * my_slot = arrival_write_base + arr_int * ARRIVAL_INTS;

        if (prof_spin != nullptr && bid == 0) {
            prof_spin[0] = (int64_t) wall_clock64();
        }
        if (!stage_done) {
            if (p2p_lite) {
                __hip_atomic_store(my_slot, token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            } else {
                ggml_cuda_ar_signal_set(my_slot, token);
                __threadfence_system(); // make our signal visible system-wide
            }
        }

        // Wait for EVERY peer's token for this call before reading its data.
        bool timed_out = false;
        uint32_t poll_cnt = 0;
        const uint64_t wait_t0 = wall_clock64();
        for (int j = 0; j < n_devices; ++j) {
            if (j == rank) continue;
            const int * other_slot = arrival_base +
                ((size_t)(slot * n_devices + j) * GGML_CUDA_AR_KERNEL_BLOCKS + bid) * ARRIVAL_INTS;
            // One conditional branch per poll: exit the poll loop on the
            // peer's arrival, or on a decimation tick (bit test on the poll
            // counter, every GGML_CUDA_AR_SPIN_CHECK_DIV polls) to re-check
            // the spin budget.  A tick without a timeout keeps polling the
            // SAME peer (outer loop); the arrival exits it.  (Merging the two
            // checks keeps the hot inner loop to a single branch.)
            while (true) {
                while (true) {
                    const bool arrived = ggml_cuda_ar_signal_get(other_slot) == token;
                    const bool tick = (++poll_cnt & (GGML_CUDA_AR_SPIN_CHECK_DIV - 1)) == 0;
                    if (arrived | tick) {
                        break;
                    }
                    // HIP has no __nanosleep; default to the arch sleep
                    // instruction (validated by the dual-7900xtx RCCL-fallback
                    // port: s_sleep(1) is the RDNA3 polling idiom), fall back
                    // to a bounded dummy spin when GGML_CUDA_AR_SLEEP=0.
                    if (use_sleep) {
                        __builtin_amdgcn_s_sleep(1);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            asm volatile("" ::: "memory");
                        }
                    }
                }
                if (ggml_cuda_ar_signal_get(other_slot) == token) {
                    // Arrived normally; on to the next peer.
                    break;
                }
                // Decimation tick without arrival.  A late peer during a
                // driver queue stop is not a lost peer: the SOFT budget only
                // reports it (slow_dev) and keeps waiting, so the reduction
                // still completes and no consumer ever sees a local shard.  An
                // unbounded spin makes the compute queue non-removable on
                // RDNA4 (driver REMOVE_QUEUE fails in MES -> MODE1 reset or a
                // whole-machine freeze), so the HARD cap still drops the call
                // (poison) as a last resort.
                if (spin_budget_cycles > 0) {
                    const uint64_t waited = (uint64_t) (wall_clock64() - wait_t0);
                    if (waited >= spin_budget_cycles) {
                        if (!s_ar_slow) {
                            s_ar_slow = 1;
                            if (slow_dev != nullptr) {
                                __threadfence_system();
                                *(volatile int *) slow_dev = 1;
                            }
                        }
                        if (spin_hard_budget_cycles > 0 && waited >= spin_hard_budget_cycles) {
                            timed_out = true;
                            break;
                        }
                    }
                }
                // Soft budget not expired (or hard cap not yet reached): keep
                // polling the same peer.
            }
            if (timed_out) break;
        }

        if (timed_out) {
            // Poison the host-mapped flag so the host re-syncs the devices
            // with a butterfly AllReduce; skip the next-call control publish
            // (it would be validated against a reduction that never ran).
            s_ar_timeout = 1;
            if (poison_dev != nullptr) {
                __threadfence_system();
                *(volatile int *)poison_dev = 1;
            }
        } else {
            if (prof_spin != nullptr && bid == 0) {
                prof_spin[1] = (int64_t) wall_clock64();
            }

            // Publish the stage control for the NEXT call (last chunk only).  The
            // next subgraph's stage kernel (in-graph) reads these values; the next
            // reduce validates them, so a torn/absent update is always safe.
            if (write_next_control && bid == 0 && control != nullptr) {
                ggml_cuda_ar_stage_control next;
                next.slot      = (slot + 1) % GGML_CUDA_AR_POOL_SIZE;
                next.token     = token + 1;
                next.wire_bf16 = wire_is_bf16 ? 1 : 0;
                next.input_f32 = input_is_f32 ? 1 : 0;
                volatile ggml_cuda_ar_stage_control * ctl =
                    const_cast<volatile ggml_cuda_ar_stage_control *>(control);
                ctl->slot      = next.slot;
                ctl->token     = next.token;
                ctl->wire_bf16 = next.wire_bf16;
                ctl->input_f32 = next.input_f32;
                __threadfence_system();
            }
        }
    }

    __syncthreads();

    // Hard-cap timeout: exit without phase 3 so the queue stays removable by
    // the driver; the tensor keeps the local shard and the host falls back to a
    // butterfly AllReduce to re-sync the devices.  A soft timeout does NOT
    // reach here: the kernel kept waiting and completed the reduction.
    if (s_ar_timeout != 0) {
        return;
    }

    // Acquire peer's host_other writes (this block's stripe of them).
    if (!p2p_lite) {
        __threadfence_system();
    }

    // Phase 3: read every peer's T_wire vector, cast both sides through T_wire
    // for bit-equivalence, sum in float, and write back to recvbuf.  Each rank
    // rounds its own contribution through T_wire first, then adds every peer's
    // T_wire value, so the result is bit-identical on every device (and for
    // n_devices == 2 identical to the original pairwise sum).
    {
        // Precompute peer slot bases once (per rank, per call).
        const T_wire * host_peers[GGML_CUDA_MAX_DEVICES];
        int n_peers = 0;
        for (int j = 0; j < n_devices; ++j) {
            if (j == rank) continue;
            host_peers[n_peers++] =
                host_wire_base + (size_t)(j * GGML_CUDA_AR_POOL_SIZE + slot) * BUF_ELEMS;
        }
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire own[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                own[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            T_wire peer[GGML_CUDA_MAX_DEVICES][ELEMS_PER_VEC];
            if (p2p_lite) {
                // fine-grained local VRAM: one vector load per peer, as on the host path
                for (int p = 0; p < n_peers; ++p) {
                    ggml_cuda_memcpy_1<sizeof(peer[0])>(peer[p], &host_peers[p][off]);
                }
            } else if (stage_done || p2p) {
                // P2P: the peer wrote this VRAM over the bus, behind this GPU's caches.
                // Fused path: the peer wire was written by SDMA memcpy NODES,
                // which bypass the GPU L2 -- plain cached loads hit STALE
                // lines from prior calls.  Volatile loads (glc) refetch from
                // host memory, which is where the memcpy completed.
                for (int p = 0; p < n_peers; ++p) {
                    #pragma unroll
                    for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                        peer[p][k] = *(const volatile T_wire *)&host_peers[p][off + k];
                    }
                }
            } else {
                for (int p = 0; p < n_peers; ++p) {
                    ggml_cuda_memcpy_1<sizeof(peer[0])>(peer[p], &host_peers[p][off]);
                }
            }
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                float acc = ggml_cuda_cast<float>(own[k]);
                for (int p = 0; p < n_peers; ++p) {
                    acc += ggml_cuda_cast<float>(peer[p][k]);
                }
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(acc);
            }
        }
        if (bid == 0 && tid < count - tail) {
            float acc = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(sendbuf[tail + tid]));
            for (int p = 0; p < n_peers; ++p) {
                acc += ggml_cuda_cast<float>(p2p && !p2p_lite ? *(const volatile T_wire *)&host_peers[p][tail + tid]
                                                               : host_peers[p][tail + tid]);
            }
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(acc);
        }
    }
}

// Fused-mode stage kernel (WIP): converts this device's shard (the subgraph's
// last node output) to BF16 in a DEVICE scratch buffer and writes the copy-done
// marker.  The actual host_wire + arrival writes are done by D2H memcpy NODES
// (SDMA) captured right after this kernel -- memcpy completion IS the
// host-visibility barrier, so no __threadfence_system() is needed here
// (measured ~50 us in-graph on RDNA4, which killed the compute-kernel variant).
// No GTT writes from compute kernels at all.
// v2 control-based stage kernel: converts the shard, writes the wire (GTT),
// fences (the writer fence is REQUIRED -- the peers' L2 sees only
// system-fenced writes), then signals the arrival.  Reads the control at
// replay so the baked graph params (slot/token) rotate per call.  This is the
// only captured-node design that is coherent on this platform: D2H memcpy
// nodes are NOT captured (executed once at hook time) and SDMA bypasses the
// GPU L2, so the SDMA-based v4 variant cannot work.
static __global__ void ggml_cuda_ar_stage_kernel(
        const float * __restrict__ sendbuf,   // F32 shard (the subgraph tail)
        nv_bfloat16 * __restrict__ host_wire_base, // device mapping of host_wire
        int         *               arrival_base,  // device mapping of the arrival ring
        const ggml_cuda_ar_stage_control * __restrict__ control,  // per-device stage state
        int                         rank,
        int                         n_devices,
        int                         count) {

    constexpr size_t BUF_ELEMS = GGML_CUDA_AR_MAX_BYTES / sizeof(nv_bfloat16);
    constexpr int    ARRIVAL_INTS = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int slot  = ggml_cuda_ar_signal_get(&control->slot);
    const int token = ggml_cuda_ar_signal_get(&control->token);

    nv_bfloat16 * wire = host_wire_base + (size_t)(rank * GGML_CUDA_AR_POOL_SIZE + slot) * BUF_ELEMS;

    const int gtid = bid * blockDim.x + tid;
    const int gnt  = gridDim.x * blockDim.x;
    for (int i = gtid; i < count; i += gnt) {
        wire[i] = ggml_cuda_cast<nv_bfloat16>(sendbuf[i]);
    }
    // Writer fence: make the GTT wire writes visible system-wide BEFORE the
    // arrival is signalled.  (The peers' plain loads then see the data; the
    // in-graph cost of this fence is the fusion's price -- measured ~50 us in
    // the pre-wedge session, re-measured on the healthy machine below.)
    __threadfence_system();
    __syncthreads();
    if (tid == 0 && bid == 0) {
        // Signal EVERY block's arrival slot so the reduce can launch the full
        // block grid (fast phase-3) with uniform stage_done -- not just block 0.
        int * base = arrival_base +
            ((size_t)(slot * n_devices + rank) * GGML_CUDA_AR_KERNEL_BLOCKS) * ARRIVAL_INTS;
        for (int b = 0; b < GGML_CUDA_AR_KERNEL_BLOCKS; ++b) {
            ggml_cuda_ar_signal_set(base + (size_t)b * ARRIVAL_INTS, token);
        }
        __threadfence_system();
    }
}

struct ggml_cuda_ar_event_slot {
    hipEvent_t app = nullptr;  // upstream computation complete
    hipEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    hipEvent_t ker = nullptr;  // AR-done on the compute stream (pool-wraparound)
    hipEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS];  // per-chunk H2D done
};

// One allocation, host handle + device-mapped pointer, kept together in
// one place, with the host handle preserved for hipHostFree.  Used where the
// CPU never touches the buffer -- only the device reads/writes via the mapped
// device pointer.
struct ggml_cuda_ar_host_mapping {
    ggml_host_alloc_t alloc = nullptr;   // unified DEVICE scope backing
    uint8_t * host = nullptr;   // host-side ptr for hipMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / hipMemset

    hipError_t alloc_fn(size_t bytes) {
        ggml_host_alloc_desc d{};
        d.scope     = GGML_HOST_ALLOC_SCOPE_DEVICE;
        d.size      = bytes;
        d.alignment = 4096;
        d.portable  = true;
        d.mapped    = true;
        d.tag       = "allreduce-host";
        alloc = ggml_host_alloc_new(&d);
        if (alloc == nullptr) {
            host = nullptr;
            dev  = nullptr;
            return hipErrorOutOfMemory;
        }
        host = (uint8_t *) ggml_host_alloc_host_ptr(alloc);
        dev  = (uint8_t *) ggml_host_alloc_dev_ptr(alloc);
        return hipSuccess;
    }

    void free() {
        if (alloc) {
            ggml_host_alloc_free(alloc);
            alloc = nullptr;
            host  = nullptr;
            dev   = nullptr;
        }
    }
};

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;    // bytes per rank slot in host_wire[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    uint64_t call_count;
    bool     use_sleep;      // GGML_CUDA_AR_SLEEP: s_sleep poll vs dummy spin (WIP)
    bool     fused;          // GGML_CUDA_AR_FUSED: stage captured into subgraph graphs (WIP)
    bool     pace;           // GGML_CUDA_AR_PACE: host-side lockstep -- poll peers' prev AR before enqueueing (WIP)
    ggml_cuda_ar_stage_control * stage_control_dev[GGML_CUDA_MAX_DEVICES]; // per-device stage control (hipMalloc)
    ggml_cuda_ar_stage_control stage_control_host;    // init values (one-time host copy)
    nv_bfloat16 *             stage_scratch[GGML_CUDA_MAX_DEVICES]; // per-device BF16 convert scratch

    // --- WIP tuning instrumentation (GGML_CUDA_AR_PROFILE=1) ------------
    // Device-side per-call timing around each all-reduce; a distribution is
    // printed at pipeline teardown.  Zero cost when disabled (two pointer
    // checks per call).  Not for integration.
    bool                     prof_enabled;
    // Small-message block count: a decode / verify AR is latency-bound (~10-40 KB), and every block signals and
    // polls its own arrival slot, so the call waits for the slowest of them.  Fewer blocks there cut the per-call
    // latency (8 -> 2 blocks: ~3.7 us per AR on 2 x R9700 at one token; with MTP verify batches 4 blocks measured best).  Larger messages keep the full grid for bandwidth.
    int                      small_blocks;
    bool                     p2p_lite;   // GGML_CUDA_AR_P2P_LITE (default 1): radiance-style fences on the P2P path
    size_t                   small_bytes;
    hipEvent_t               prof_t0[GGML_CUDA_AR_PROF_MAX];
    hipEvent_t               prof_t1[GGML_CUDA_AR_PROF_MAX];
    int64_t                  prof_ne[GGML_CUDA_AR_PROF_MAX];
    int64_t *                prof_spin[GGML_CUDA_MAX_DEVICES]; // dev mem: [PROF_MAX][2] wall_clock64 (start,end)
    int64_t *                prof_start[GGML_CUDA_MAX_DEVICES]; // dev mem: [PROF_MAX] wall_clock64 at kernel entry
    size_t                   prof_n;
    // --- end WIP instrumentation -----------------------------------------

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_wire;     // pinned staging (chunked kernel), contiguous across ranks: [rank*POOL + slot] * buf_bytes
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    hipStream_t              streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    // WHERE A RANK'S WORK RUNS AND WHERE ITS STAGING COMES FROM.  The DELIVERY fills both from each rank's
    // backend context once per call (`cuda_ctx->stream()`, `cuda_ctx->pool()`), so nothing about its behaviour
    // moves -- that is why the two entries below are one core with two callers.  The STANDALONE COLLECTIVE
    // MODULE (`libggml-multi-ar.so`, wip/mixed-ce-allreduce, issue #453) has no backend at all: it fills them
    // from the streams its caller hands it and from its own allocator at init, which is what lets ONE module
    // serve a split that spans per-arch libraries.
    hipStream_t              compute[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_pool *         pools[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];
    // Whether the slot's last user recorded ev_pool[*][slot].ker (acquire_slot syncs only then).  The chunked kernel
    // path records it only with ker_events (GGML_CUDA_AR_KER_EVENTS=1) or pacing: its slot reuse is already
    // ordered on the GPUs (a device enters AR N only after its peer arrived at N-1, i.e. finished N-2), and each
    // record is a marker packet the GPU processes after every AR.
    bool                     ker_recorded[GGML_CUDA_AR_POOL_SIZE];
    bool                     ker_events;
    // GGML_CUDA_AR_P2P_LARGE: the copy-engine path pulls the peer's contribution straight into dev_tmp with
    // hipMemcpyPeerAsync instead of bouncing both halves through host_large (one PCIe crossing instead of two).
    bool                     p2p_large;

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    hipEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    hipEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and hipMemset.
    // Indexed by the kernels via ((slot*n + rank)*BLOCKS + bid) * ARRIVAL_INTS.
    ggml_cuda_ar_host_mapping arrival;
    // Host-staged large-tensor full-duplex kernel state (GGML_CUDA_AR_LARGE_KERNEL, default 1).
    // Reuses host_large[rank].dev split into POOL_SIZE x (copy_bytes / POOL_SIZE) ring slots
    // across all n_devices ranks (2..GGML_CUDA_MAX_DEVICES).
    ggml_cuda_ar_host_mapping large_arrival;
    int                       large_token  = 0;
    bool                      large_kernel = true;
    int                       large_blocks = 0; // 0 = auto (8 for <=6 MiB, 16 for >6 MiB); >0 = explicit override
    uint64_t                  large_calls  = 0; // -lv 4 teardown census (non-vacuity: the path really ran)
    uint64_t                  large_chunks = 0;
    // GGML_CUDA_AR_P2P=1: per-device VRAM copies of host_wire / arrival (same layout); the peer
    // writes into them, the owner polls and reads them locally.  The wire stays fine-grained; the
    // arrival flag is uncached VRAM because on a partial-P2PDMA topology (P2P write-only, issue #621)
    // the peer-written fine-grained arrival read stealth-fails as 0 and the poll spins forever.
    bool      p2p = false;
    uint8_t * p2p_wire[GGML_CUDA_MAX_DEVICES] = {};
    uint8_t * p2p_arrival[GGML_CUDA_MAX_DEVICES] = {};

    // Soft-spin deadline and slow flag: one host-mapped (pinned) int each.
    // `poison` is written when a peer wait exceeds the HARD cap (the peer may be
    // lost); the host re-runs that call through the butterfly.  `slow` is
    // written when a wait exceeds the soft budget but the peer does arrive (a
    // driver queue stop); the kernel keeps waiting, so the reduction is still
    // correct, and the host only logs it once at the next call.  64 bytes = one
    // cache line each.
    ggml_cuda_ar_host_mapping poison;
    ggml_cuda_ar_host_mapping slow;
    uint32_t spin_timeout_ms;         // GGML_CUDA_AR_SPIN_TIMEOUT_MS (soft); 0 = no soft check
    uint32_t spin_hard_ms;            // GGML_CUDA_AR_SPIN_HARD_MS (hard); 0 = unbounded (never poison)
    uint64_t spin_budget_cycles;      // soft budget in wall_clock64() ticks
    uint64_t spin_hard_budget_cycles; // hard budget in wall_clock64() ticks
#ifdef _WIN32
    // Per-shape LRU warmup tracker for WDDM submission flushing: small shapes (call payload
    // <= win32_small_bytes, derived as buf_bytes/4 = 256 KiB at default 1 MiB staging slot)
    // flush during their first 256 AR calls (covering cold hipMalloc/workspace allocation in
    // deep multi-layer graphs) and on shape transitions, then run flush-free in steady state.
    // A 16-slot LRU avoids permanently degrading to flush-every-call when a long-lived server
    // sees more than 16 distinct small shapes.
    struct win32_shape_warm {
        int64_t  ne       = 0;
        uint32_t calls    = 0;
        uint64_t last_use = 0;
    };
    win32_shape_warm win32_warm[16]     = {};
    int              win32_warm_n       = 0;
    int64_t          win32_last_ne      = 0;
    size_t           win32_small_bytes  = 0;
    // GGML_CUDA_AR_WIN32_FLUSH=0 restores the r466 rule exactly -- queue every rank at the end of a
    // MULTI-CHUNK all-reduce and at no other point -- which is the A/B arm for the policy above.  The two
    // counters are the census and the non-vacuity check: the shape history is a heuristic, so an arm that
    // silently stopped flushing reads the same text as one that never flushed at all.
    bool     win32_flush_enabled = true;
    uint64_t win32_flush_seen    = 0;   // AR calls that reached the queueing site
    uint64_t win32_flush_done    = 0;   // ...of which this many queued every rank
    uint64_t win32_warm_evict    = 0;   // LRU evictions from the 16-slot small-shape table
#endif
};

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

// ---------------------------------------------------------------------------
// Host-staged large-tensor full-duplex AllReduce kernel (N >= 2 GPUs, non-P2P).
//
// Each workgroup owns a contiguous, 256-byte-aligned vector slice of the tensor
// split into K stages (~2 MiB aggregate per stage).  Stage 0 writes sub-slice 0
// into mapped host memory (`host_large[rank].dev`) and signals; stages 1..K-1
// run full-duplex inside each workgroup: lower half of warps (tid < 128) stream
// sub-slice s out over PCIe (D2H) while upper half (tid >= 128) wait for all
// peers' sub-slice s-1 and reduce in-place into recvbuf (H2D).  Stage K drains
// sub-slice K-1.
//
// Safe for in-place sendbuf == recvbuf because sub-slice s-1 was written to
// host_mine and fenced before stage s begins.  For N == 2 this runs the exact
// 128-bit float4 fast path; for N >= 3 all ranks sum peers in canonical rank
// order (0, 1, ..., n_devices-1) so every rank produces bit-identical results
// with zero cross-rank FP32 associativity drift.
// ---------------------------------------------------------------------------
template <typename T_wire>
struct ggml_cuda_ar_large_ring {
    T_wire * wire[GGML_CUDA_MAX_DEVICES];
    int    * arr [GGML_CUDA_MAX_DEVICES];
};

template <typename T_dst, typename T_wire>
static __device__ __forceinline__ void ggml_cuda_ar_write_vec_range(
        const T_dst * __restrict__ sendbuf,
        T_wire      * __restrict__ host_mine,
        int vec_begin, int vec_end, int lane_id, int stride) {
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    const bool aligned16 = (reinterpret_cast<uintptr_t>(sendbuf) & 15u) == 0;
    for (int i = vec_begin + lane_id; i < vec_end; i += stride) {
        const int off = i * ELEMS_PER_VEC;
        T_wire wire[ELEMS_PER_VEC];
        if constexpr (std::is_same<T_dst, float>::value && ELEMS_PER_VEC == 8) {
            if (aligned16) {
                const float4 a = *reinterpret_cast<const float4 *>(sendbuf + off);
                const float4 b = *reinterpret_cast<const float4 *>(sendbuf + off + 4);
                wire[0] = ggml_cuda_cast<T_wire>(a.x); wire[1] = ggml_cuda_cast<T_wire>(a.y);
                wire[2] = ggml_cuda_cast<T_wire>(a.z); wire[3] = ggml_cuda_cast<T_wire>(a.w);
                wire[4] = ggml_cuda_cast<T_wire>(b.x); wire[5] = ggml_cuda_cast<T_wire>(b.y);
                wire[6] = ggml_cuda_cast<T_wire>(b.z); wire[7] = ggml_cuda_cast<T_wire>(b.w);
            } else {
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
        }
        ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
    }
}

template <typename T_dst, typename T_wire>
static __device__ __forceinline__ void ggml_cuda_ar_reduce_vec_range_2(
        const T_dst  * __restrict__ sendbuf,
        T_dst        * __restrict__ recvbuf,
        const T_wire * __restrict__ host_peer,
        int vec_begin, int vec_end, int lane_id, int stride) {
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(sendbuf) | reinterpret_cast<uintptr_t>(recvbuf)) & 15u) == 0;
    for (int i = vec_begin + lane_id; i < vec_end; i += stride) {
        const int off = i * ELEMS_PER_VEC;
        T_wire peer[ELEMS_PER_VEC];
        ggml_cuda_memcpy_1<sizeof(peer)>(peer, &host_peer[off]);
        if constexpr (std::is_same<T_dst, float>::value && ELEMS_PER_VEC == 8) {
            if (aligned16) {
                const float4 a = *reinterpret_cast<const float4 *>(sendbuf + off);
                const float4 b = *reinterpret_cast<const float4 *>(sendbuf + off + 4);
                float4 ra, rb;
                ra.x = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(a.x)) + ggml_cuda_cast<float>(peer[0]);
                ra.y = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(a.y)) + ggml_cuda_cast<float>(peer[1]);
                ra.z = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(a.z)) + ggml_cuda_cast<float>(peer[2]);
                ra.w = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(a.w)) + ggml_cuda_cast<float>(peer[3]);
                rb.x = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(b.x)) + ggml_cuda_cast<float>(peer[4]);
                rb.y = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(b.y)) + ggml_cuda_cast<float>(peer[5]);
                rb.z = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(b.z)) + ggml_cuda_cast<float>(peer[6]);
                rb.w = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(b.w)) + ggml_cuda_cast<float>(peer[7]);
                *reinterpret_cast<float4 *>(recvbuf + off)     = ra;
                *reinterpret_cast<float4 *>(recvbuf + off + 4) = rb;
            } else {
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    const float acc = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(sendbuf[off + k])) +
                                      ggml_cuda_cast<float>(peer[k]);
                    recvbuf[off + k] = ggml_cuda_cast<T_dst>(acc);
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const float acc = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(sendbuf[off + k])) +
                                  ggml_cuda_cast<float>(peer[k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(acc);
            }
        }
    }
}

template <typename T_dst, typename T_wire>
static __device__ __forceinline__ void ggml_cuda_ar_reduce_vec_range_n(
        const T_dst  * __restrict__ sendbuf,
        T_dst        * __restrict__ recvbuf,
        const ggml_cuda_ar_large_ring<T_wire> & ring,
        int rank, int n_devices,
        int vec_begin, int vec_end, int lane_id, int stride) {
    if (n_devices == 2) {
        ggml_cuda_ar_reduce_vec_range_2<T_dst, T_wire>(
            sendbuf, recvbuf, ring.wire[1 - rank], vec_begin, vec_end, lane_id, stride);
        return;
    }
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(sendbuf) | reinterpret_cast<uintptr_t>(recvbuf)) & 15u) == 0;
    for (int i = vec_begin + lane_id; i < vec_end; i += stride) {
        const int off = i * ELEMS_PER_VEC;
        float acc[ELEMS_PER_VEC];
        // Sum in canonical rank order 0..n_devices-1 so every rank yields bit-identical outputs.
        for (int j = 0; j < n_devices; ++j) {
            T_wire vals[ELEMS_PER_VEC];
            if (j == rank) {
                if constexpr (std::is_same<T_dst, float>::value && ELEMS_PER_VEC == 8) {
                    if (aligned16) {
                        const float4 a = *reinterpret_cast<const float4 *>(sendbuf + off);
                        const float4 b = *reinterpret_cast<const float4 *>(sendbuf + off + 4);
                        vals[0] = ggml_cuda_cast<T_wire>(a.x); vals[1] = ggml_cuda_cast<T_wire>(a.y);
                        vals[2] = ggml_cuda_cast<T_wire>(a.z); vals[3] = ggml_cuda_cast<T_wire>(a.w);
                        vals[4] = ggml_cuda_cast<T_wire>(b.x); vals[5] = ggml_cuda_cast<T_wire>(b.y);
                        vals[6] = ggml_cuda_cast<T_wire>(b.z); vals[7] = ggml_cuda_cast<T_wire>(b.w);
                    } else {
                        #pragma unroll
                        for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                            vals[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                        vals[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                    }
                }
            } else {
                ggml_cuda_memcpy_1<sizeof(vals)>(vals, &ring.wire[j][off]);
            }
            if (j == 0) {
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    acc[k] = ggml_cuda_cast<float>(vals[k]);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    acc[k] += ggml_cuda_cast<float>(vals[k]);
                }
            }
        }
        if constexpr (std::is_same<T_dst, float>::value && ELEMS_PER_VEC == 8) {
            if (aligned16) {
                const float4 ra = make_float4(acc[0], acc[1], acc[2], acc[3]);
                const float4 rb = make_float4(acc[4], acc[5], acc[6], acc[7]);
                *reinterpret_cast<float4 *>(recvbuf + off)     = ra;
                *reinterpret_cast<float4 *>(recvbuf + off + 4) = rb;
            } else {
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    recvbuf[off + k] = acc[k];
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(acc[k]);
            }
        }
    }
}

static __device__ __forceinline__ bool ggml_cuda_ar_wait_token_ge(
        const int * arr_peer, int expect, bool use_sleep,
        int * poison_dev, int * slow_dev,
        uint64_t spin_budget_cycles, uint64_t spin_hard_budget_cycles) {
    const uint64_t t_start = (spin_budget_cycles > 0 || spin_hard_budget_cycles > 0) ? wall_clock64() : 0;
    bool warned = false;
    uint32_t poll_cnt = 0;
    while ((int)(ggml_cuda_ar_signal_get(arr_peer) - expect) < 0) {
        if ((++poll_cnt & (GGML_CUDA_AR_SPIN_CHECK_DIV - 1)) == 0 && t_start != 0) {
            const uint64_t elapsed = wall_clock64() - t_start;
            if (spin_hard_budget_cycles > 0 && elapsed > spin_hard_budget_cycles) {
                if (poison_dev != nullptr) { ggml_cuda_ar_signal_set(poison_dev, 1); __threadfence_system(); }
                return false;
            }
            if (!warned && spin_budget_cycles > 0 && elapsed > spin_budget_cycles) {
                warned = true;
                if (slow_dev != nullptr) { ggml_cuda_ar_signal_set(slow_dev, 1); __threadfence_system(); }
            }
        }
        if (use_sleep) {
            __builtin_amdgcn_s_sleep(1);
        } else {
            __asm__ __volatile__("" ::: "memory");
        }
    }
    return true;
}

template <typename T_wire>
static __device__ __forceinline__ bool ggml_cuda_ar_wait_all_peers_ge(
        const ggml_cuda_ar_large_ring<T_wire> & ring,
        int rank, int n_devices, int bid, int expect, bool use_sleep,
        int * poison_dev, int * slow_dev,
        uint64_t spin_budget_cycles, uint64_t spin_hard_budget_cycles) {
    constexpr int ARRIVAL_INTS = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    for (int j = 0; j < n_devices; ++j) {
        if (j == rank) continue;
        const int * arr_peer = ring.arr[j] + (size_t)bid * ARRIVAL_INTS;
        if (!ggml_cuda_ar_wait_token_ge(arr_peer, expect, use_sleep,
                poison_dev, slow_dev, spin_budget_cycles, spin_hard_budget_cycles)) {
            return false;
        }
    }
    return true;
}

static __device__ __forceinline__ int ggml_cuda_ar_split_aligned(int begin, int total, int idx, int parts) {
    if (idx <= 0) return begin;
    if (idx >= parts) return begin + total;
    int pos = begin + (int)(((int64_t)idx * total) / parts);
    // Align internal boundaries to 16 vectors (256 B PCIe burst / 4 cache lines)
    pos = (pos + 8) & ~15;
    if (pos < begin) pos = begin;
    if (pos > begin + total) pos = begin + total;
    return pos;
}

template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_large_kernel(
        const T_dst  *                  sendbuf,
        T_dst        *                  recvbuf,
        ggml_cuda_ar_large_ring<T_wire> ring,
        int                             rank,
        int                             n_devices,
        int                             count,
        int                             base_tok,
        int                             n_stages,
        bool                            use_sleep,
        int          *                  poison_dev,
        int          *                  slow_dev,
        uint64_t                        spin_budget_cycles,
        uint64_t                        spin_hard_budget_cycles) {
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int bid       = blockIdx.x;
    const int n_blocks  = gridDim.x;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    const int vec_start  = ggml_cuda_ar_split_aligned(0, count_vec, bid, n_blocks);
    const int vec_end    = ggml_cuda_ar_split_aligned(0, count_vec, bid + 1, n_blocks);
    const int slice_vecs = vec_end - vec_start;

    T_wire * host_mine = ring.wire[rank];
    int    * arr_mine  = ring.arr[rank] + (size_t)bid * ARRIVAL_INTS;

    __shared__ int s_timeout;
    if (tid == 0) {
        s_timeout = 0;
    }
    __syncthreads();

    const int K = (n_stages >= 2 && slice_vecs >= n_stages * 16) ? n_stages : 1;

    // Stage 0: write sub-slice 0 (plus tail for block 0)
    const int s0_end = ggml_cuda_ar_split_aligned(vec_start, slice_vecs, 1, K);
    ggml_cuda_ar_write_vec_range<T_dst, T_wire>(sendbuf, host_mine, vec_start, s0_end, tid, blockDim.x);
    if (bid == 0 && tid < count - tail) {
        host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
    }
    // Every thread fences its own stores BEFORE the block barrier; tid 0 then publishes
    // the arrival token, so a peer cannot observe the token while another thread's store
    // is still unsystem-visible (the same order the chunked kernel uses).
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        ggml_cuda_ar_signal_set(arr_mine, base_tok + 1);
    }

    // Stages 1 .. K-1: lower half of warps stream stage s (D2H) while upper half
    // wait for all peers' stage s-1 and reduce in-place into recvbuf (H2D).
    for (int s = 1; s < K; ++s) {
        const int ws = ggml_cuda_ar_split_aligned(vec_start, slice_vecs, s, K);
        const int we = ggml_cuda_ar_split_aligned(vec_start, slice_vecs, s + 1, K);
        const int rs = ggml_cuda_ar_split_aligned(vec_start, slice_vecs, s - 1, K);
        const int re = ws;
        if (tid < 128) {
            ggml_cuda_ar_write_vec_range<T_dst, T_wire>(sendbuf, host_mine, ws, we, tid, 128);
        } else {
            const int rtid = tid - 128;
            const int lane = tid % ggml_cuda_get_physical_warp_size();
            int ok = 1;
            if (lane == 0) {
                ok = ggml_cuda_ar_wait_all_peers_ge<T_wire>(ring, rank, n_devices, bid, base_tok + s,
                    use_sleep, poison_dev, slow_dev, spin_budget_cycles, spin_hard_budget_cycles) ? 1 : 0;
                if (!ok) {
                    s_timeout = 1;
                }
            }
            ok = ggml_cuda_shfl(ok, 0);
            if (ok) {
                __threadfence_system();
                ggml_cuda_ar_reduce_vec_range_n<T_dst, T_wire>(sendbuf, recvbuf, ring, rank, n_devices, rs, re, rtid, 128);
            }
        }
        // Fence the stage's writes before the barrier, then publish only after every
        // thread has passed it (see stage 0's ordering note).
        __threadfence_system();
        __syncthreads();
        if (s_timeout != 0) {
            return;
        }
        if (tid == 0) {
            ggml_cuda_ar_signal_set(arr_mine, base_tok + s + 1);
        }
    }

    // Final stage K: wait for all peers' stage K-1 and reduce
    if (tid == 0) {
        if (!ggml_cuda_ar_wait_all_peers_ge<T_wire>(ring, rank, n_devices, bid, base_tok + K,
                use_sleep, poison_dev, slow_dev, spin_budget_cycles, spin_hard_budget_cycles)) {
            s_timeout = 1;
        }
    }
    __syncthreads();
    if (s_timeout != 0) {
        return;
    }
    __threadfence_system();
    const int last_rs = ggml_cuda_ar_split_aligned(vec_start, slice_vecs, K - 1, K);
    ggml_cuda_ar_reduce_vec_range_n<T_dst, T_wire>(sendbuf, recvbuf, ring, rank, n_devices, last_rs, vec_end, tid, blockDim.x);
    if (bid == 0 && tid < count - tail) {
        float acc = 0.0f;
        for (int j = 0; j < n_devices; ++j) {
            const float v = (j == rank)
                ? ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(sendbuf[tail + tid]))
                : ggml_cuda_cast<float>(ring.wire[j][tail + tid]);
            acc = (j == 0) ? v : (acc + v);
        }
        recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(acc);
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Number of slots in the event / arrival ring.  Two slots is sufficient:
// lockstep guarantees the two GPUs are at most one AR (or chunk) apart, so
// slot[N%2] is always safe to reuse -- peer has already consumed slot[N%2]
// from AR N-2 by the time we get to AR N.  acquire_slot's
// hipEventSynchronize on ev.ker for both devices makes that consumption
// explicit before we overwrite host_buf[slot] for the new AR.


// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.

// ---------------------------------------------------------------------------
// WIP fused-stage hook table: the CUDA backend calls ggml_cuda_ar_stage_hook_run
// during graph capture so the stage kernel becomes the captured graph's last
// node.  The table is empty unless a pipeline was initialized in fused mode.
// ---------------------------------------------------------------------------
static ggml_cuda_ar_stage_fn  ggml_cuda_ar_stage_hook_fns[GGML_CUDA_MAX_DEVICES];
static void *                 ggml_cuda_ar_stage_hook_data[GGML_CUDA_MAX_DEVICES];

void ggml_cuda_ar_stage_hook_set(int device, ggml_cuda_ar_stage_fn fn, void * user_data) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    ggml_cuda_ar_stage_hook_fns[device]  = fn;
    ggml_cuda_ar_stage_hook_data[device] = user_data;
}

void ggml_cuda_ar_stage_hook_run(int device, cudaStream_t stream,
                                 const float * data, int64_t count) {
    ggml_cuda_ar_stage_fn fn = ggml_cuda_ar_stage_hook_fns[device];
    if (fn == nullptr) {
        return;
    }
    fn(device, stream, data, count, ggml_cuda_ar_stage_hook_data[device]);
}

// Hook callback: launch the stage kernel on the capturing stream.  The
// launch is recorded as the graph's last node; its args (wire/arrival/control
// addresses, rank, n) are stable across calls, and the per-call slot/token
// come from the control buffer at run time.
static void ggml_cuda_ar_stage_hook_fn(int device, cudaStream_t stream,
                                       const float * data, int64_t count, void * user_data) {
    auto * p = static_cast<ggml_cuda_ar_pipeline *>(user_data);
    int rank = -1;
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->devices[i] == device) { rank = i; break; }
    }
    if (rank < 0 || data == nullptr || count <= 0 ||
        count > (int64_t)(GGML_CUDA_AR_MAX_BYTES / sizeof(float))) {
        return;
    }
    // The v2 stage path always uses a BF16 wire (the kernel converts F32 ->
    // BF16 unconditionally); the bf16_threshold routing lives in the AR
    // dispatcher, not here.
    ggml_cuda_set_device(device);
    // v2 stage: one captured kernel does convert + wire write + writer fence +
    // arrival.  Reads the per-device control at replay for the rotating
    // slot/token.  (The SDMA/memcpy-node v4 variant is NOT captured by HIP
    // graphs on this platform and cannot work.)
    ggml_cuda_ar_stage_kernel<<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>(
        data,
        reinterpret_cast<nv_bfloat16 *>(p->host_wire.dev),
        reinterpret_cast<int *>(p->arrival.dev),
        p->stage_control_dev[rank],
        rank,
        p->n_devices,
        (int) count);
    CUDA_CHECK(hipGetLastError());
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int slot;
    int token;
};

static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p) {
    const int  slot        = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    const bool pool_lapped = p->call_count >= GGML_CUDA_AR_POOL_SIZE;
    p->call_count++;

    if (pool_lapped && p->ker_recorded[slot]) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(hipEventSynchronize(p->ev_pool[i][slot].ker));
        }
    }

    return { slot, (int) p->call_count };
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)).
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, hipStream_t compute_stream, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(hipEventRecord(ev.app, compute_stream));
    CUDA_CHECK(hipStreamWaitEvent(p->streams[rank], ev.app));
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init_raw(
        const int * devices, size_t n_devices, const cudaStream_t * compute, ggml_cuda_pool ** pools,
        uint32_t flags) {

    if (n_devices < 2 || n_devices > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_DEBUG("%s: internal AllReduce supports n_devices in [2, %d] (got %zu); "
                       "falling back\n", __func__, GGML_CUDA_MAX_DEVICES, n_devices);
        return nullptr;
    }

    // Non-RDNA4 gate: the internal/hybrid all-reduce was originally verified
    // only on RDNA4 (gfx1200/gfx1201).  It is generic HIP (host-staged over
    // mapped pinned memory, no peer access or system atomics), so it is on by
    // default on every arch since issue #86: on 2x gfx1100 behind a PCIe root
    // port without AtomicOp completer support (ROCm/ROCm#6520) it is the
    // working alternative to a broken RCCL.  GGML_CUDA_AR_ALLOW_NON_RDNA4=0
    // restores the RDNA4-only gate.
    const bool allow_non_rdna4 = ggml_cuda_ar_env_u64("GGML_CUDA_AR_ALLOW_NON_RDNA4", 1) != 0;
    for (size_t i = 0; i < n_devices; ++i) {
        hipDeviceProp_t prop;
        ggml_cuda_set_device(devices[i]);
        // `devices[]`/`p->devices[]` hold TABLE POSITIONS; the hip runtime API takes the physical ORDINAL,
        // which a per-arch variant library renumbers (issue #415).
        if (hipGetDeviceProperties(&prop, ggml_cuda_get_physical_device(devices[i])) != hipSuccess) {
            GGML_LOG_ERROR("%s: hipGetDeviceProperties failed for device %d; falling back\n",
                           __func__, devices[i]);
            return nullptr;
        }
        const char * arch = prop.gcnArchName;   // e.g. "gfx1201:xnack-"
        const bool rdna4  = strncmp(arch, "gfx1200", 7) == 0 ||
                            strncmp(arch, "gfx1201", 7) == 0;
        if (!rdna4 && !allow_non_rdna4) {
            GGML_LOG_WARN("%s: internal all-reduce disabled on non-RDNA4 %s by "
                          "GGML_CUDA_AR_ALLOW_NON_RDNA4=0; falling back to the default path\n",
                          __func__, arch);
            return nullptr;
        }
        if (!rdna4) {
            GGML_LOG_WARN("%s: internal all-reduce is UNVERIFIED on %s; "
                          "GGML_CUDA_AR_ALLOW_NON_RDNA4 defaults to 1 -- proceeding "
                          "(set =0 to fall back to the default path)\n",
                          __func__, arch);
        }
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    p->copy_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT);
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
#ifdef _WIN32
    // Windows WDDM: whether a single-chunk all-reduce queues its ranks (see the struct's win32_* block).
    // Default 1 (the fix); 0 restores the r466 rule exactly and is the A/B arm.  Read once here, not per call.
    p->win32_flush_enabled = ggml_cuda_ar_env_u64("GGML_CUDA_AR_WIN32_FLUSH", 1) != 0;
#endif
    // Default 1: BF16 round-trip is always on for F32 inputs (any non-zero
    // ne).  Set GGML_CUDA_AR_BF16_THRESHOLD=0 to disable, or to a larger
    // byte threshold to opt out for small tensors.
    p->bf16_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 1);
    p->use_sleep        = ggml_cuda_ar_env_u64("GGML_CUDA_AR_SLEEP", 1) != 0;
    p->fused            = ggml_cuda_ar_env_u64("GGML_CUDA_AR_FUSED", 0) != 0;
    if (p->fused) {
        GGML_LOG_WARN("%s: fused-stage mode enabled (GGML_CUDA_AR_FUSED=1); "
                      "stage kernel is captured into subgraph graphs (WIP)\n", __func__);
    }
    p->pace             = ggml_cuda_ar_env_u64("GGML_CUDA_AR_PACE", 0) != 0;
    p->ker_events       = ggml_cuda_ar_env_u64("GGML_CUDA_AR_KER_EVENTS", 0) != 0 || p->pace;
    // `flags` sets this caller's DEFAULT; the env still overrides in both directions (a diagnostic switch must be
    // able to turn a default-on path off as well as on).
    p->p2p_large        = ggml_cuda_ar_env_u64("GGML_CUDA_AR_P2P_LARGE",
                              (flags & GGML_CUDA_AR_INIT_P2P_LARGE) != 0 ? 1 : 0) != 0;
    for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
        p->ker_recorded[s] = true;   // pre-recorded at init
    }
    if (p->pace) {
        GGML_LOG_WARN("%s: host-side lockstep pacing enabled (GGML_CUDA_AR_PACE=1); "
                      "poll peers' prev AR before enqueueing (WIP)\n", __func__);
    }
    // devices[] must be filled before any per-device hipMalloc.  Profile
    // alloc used p->devices[] while it was still zero, so every buffer
    // landed on GPU 0 and MTP's second pipeline hung GPU 1 (gfx1201).
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }
    p->prof_enabled     = ggml_cuda_ar_env_u64("GGML_CUDA_AR_PROFILE", 0) != 0;
    p->small_blocks     = (int) std::min<uint64_t>(std::max<uint64_t>(ggml_cuda_ar_env_u64("GGML_CUDA_AR_SMALL_BLOCKS", 4), 1), GGML_CUDA_AR_KERNEL_BLOCKS);
    p->small_bytes      = (size_t) ggml_cuda_ar_env_u64("GGML_CUDA_AR_SMALL_BYTES", 64 * 1024);
    p->p2p_lite         = ggml_cuda_ar_env_u64("GGML_CUDA_AR_P2P_LITE", 1) != 0;
    p->large_kernel     = ggml_cuda_ar_env_u64("GGML_CUDA_AR_LARGE_KERNEL", 1) != 0;
    {
        const uint64_t lb_env = ggml_cuda_ar_env_u64("GGML_CUDA_AR_LARGE_BLOCKS", 0);
        p->large_blocks = lb_env > 0 ? (int) std::min<uint64_t>(lb_env, GGML_CUDA_AR_LARGE_MAX_BLOCKS) : 0;
    }
    if (p->prof_enabled) {
        GGML_LOG_WARN("%s: per-call profiling enabled (GGML_CUDA_AR_PROFILE=1); "
                      "this is WIP tuning instrumentation\n", __func__);
        for (size_t i = 0; i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (hipMalloc(reinterpret_cast<void **>(&p->prof_spin[i]),
                          GGML_CUDA_AR_PROF_MAX * 2 * sizeof(int64_t)) != hipSuccess ||
                hipMalloc(reinterpret_cast<void **>(&p->prof_start[i]),
                          GGML_CUDA_AR_PROF_MAX * sizeof(int64_t)) != hipSuccess) {
                GGML_LOG_ERROR("%s: prof alloc failed for device %d\n", __func__, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }
    }

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        hipStream_t stream = nullptr;
        if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) {
            GGML_LOG_ERROR("%s: hipStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;
        // A caller that names its own launch stream owns the ordering on that rank; one that does not gets the
        // pipeline's own stream, which is the module's case (it has no backend stream to inherit).
        p->compute[i] = compute != nullptr ? compute[i] : stream;
        p->pools[i]   = pools != nullptr ? pools[i] : nullptr;

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                hipEventCreateWithFlags(&p->ev_pool[i][s].app, hipEventDisableTiming) == hipSuccess &&
                hipEventCreateWithFlags(&p->ev_pool[i][s].h2d, hipEventDisableTiming) == hipSuccess &&
                hipEventCreateWithFlags(&p->ev_pool[i][s].ker, hipEventDisableTiming) == hipSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = hipEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], hipEventDisableTiming) == hipSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: hipEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        // Pacing: pre-record every slot's end-of-AR event so the first calls'
        // lockstep polls never spin on unrecorded events.
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            CUDA_CHECK(hipEventRecord(p->ev_pool[i][s].ker, p->streams[i]));
        }
        CUDA_CHECK(hipStreamSynchronize(p->streams[i]));

        if (hipEventCreateWithFlags(&p->host_large_read_done[i], hipEventDisableTiming) != hipSuccess) {
            GGML_LOG_ERROR("%s: hipEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (hipEventCreateWithFlags(&p->dev_tmp_kernel_done[i], hipEventDisableTiming) != hipSuccess) {
            GGML_LOG_ERROR("%s: hipEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Arrival ring: cache-line padded so each GPU's int is on its own line.
    const size_t arrival_bytes =
        (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
        GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    if (p->arrival.alloc_fn(arrival_bytes) != hipSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    ggml_cuda_set_device(p->devices[0]);
    if (hipMemset(p->arrival.dev, 0, arrival_bytes) != hipSuccess) {
        GGML_LOG_ERROR("%s: hipMemset for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    if (n_devices >= 2 && p->large_kernel && !p->p2p_large && !p->fused) {
        const size_t large_arrival_bytes =
            (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
            GGML_CUDA_AR_LARGE_MAX_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
        if (p->large_arrival.alloc_fn(large_arrival_bytes) != hipSuccess ||
            hipMemset(p->large_arrival.dev, 0, large_arrival_bytes) != hipSuccess) {
            GGML_LOG_ERROR("%s: alloc/memset for large arrival ring failed\n", __func__);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Bounded-spin deadlines, expressed in wall-clock ticks (wall_clock64(), a
    // constant-rate counter on gfx12), NOT in clock64() cycles.  On gfx1201
    // clock64() reads HW_REG_SHADER_CYCLES and can step BACKWARDS while a queue
    // is stopped (measured 1089107279 -> 1075226717 over 1.6 ms of wall time),
    // so (clock64() - wait_t0) wraps to ~2^64 and passes any budget, treating a
    // slightly-late peer as lost.  wall_clock64() is monotonic and its rate is
    // stable, so the budget is real time.  The rate is
    // hipDeviceAttributeWallClockRate (kHz); fall back to 100 MHz when the query
    // fails.
    //
    // Two deadlines (issue #139): the SOFT budget (GGML_CUDA_AR_SPIN_TIMEOUT_MS,
    // default 2000 ms) only reports a late peer (a driver queue stop) and keeps
    // waiting, so the reduction still completes; the HARD cap
    // (GGML_CUDA_AR_SPIN_HARD_MS, default 20000 ms) finally poisons so an
    // unbounded spin can never make the queue non-removable.  soft 0 = no soft
    // check (and therefore no hard cap either); hard 0 = never poison.
    p->spin_timeout_ms    = (uint32_t) ggml_cuda_ar_env_u64("GGML_CUDA_AR_SPIN_TIMEOUT_MS", 2000);
    p->spin_hard_ms       = (uint32_t) ggml_cuda_ar_env_u64("GGML_CUDA_AR_SPIN_HARD_MS", 20000);
    if (p->spin_hard_ms > 0 && p->spin_hard_ms < p->spin_timeout_ms) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_SPIN_HARD_MS=%u below the soft budget %u; using the soft budget\n",
                      __func__, p->spin_hard_ms, p->spin_timeout_ms);
        p->spin_hard_ms = p->spin_timeout_ms;
    }
    int wall_khz = 0;
    if (hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate,
                              ggml_cuda_get_physical_device(p->devices[0])) != hipSuccess || wall_khz <= 0) {
        (void) hipGetLastError();
        wall_khz = 100000;
    }
    p->spin_budget_cycles      = (uint64_t) p->spin_timeout_ms * (uint64_t) wall_khz;
    p->spin_hard_budget_cycles = (uint64_t) p->spin_hard_ms    * (uint64_t) wall_khz;
    if (p->poison.alloc_fn(64) != hipSuccess) {
        GGML_LOG_ERROR("%s: alloc for spin-timeout poison flag failed\n", __func__);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    *(int *) p->poison.host = 0;
    if (p->slow.alloc_fn(64) != hipSuccess) {
        GGML_LOG_ERROR("%s: alloc for spin-timeout slow flag failed\n", __func__);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    *(int *) p->slow.host = 0;

    // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the chunked-
    // kernel can write the next slot's data while the peer is still reading
    // the previous slot's. Indexed by (slot * buf_bytes) at the call site.
    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
    const size_t host_wire_total = (size_t) GGML_CUDA_AR_POOL_SIZE * n_devices * p->buf_bytes;
    if (p->host_wire.alloc_fn(host_wire_total) != hipSuccess) {
        GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                       __func__, host_wire_total);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    if (ggml_cuda_ar_env_u64("GGML_CUDA_AR_P2P", 0) != 0 && n_devices == 2 && !p->fused) {
        bool ok = true;
        for (size_t i = 0; i < n_devices && ok; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            const hipError_t pe = hipDeviceEnablePeerAccess(ggml_cuda_get_physical_device(p->devices[1 - i]), 0);
            if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
                ok = false;
            }
            (void) hipGetLastError();
            ok = ok &&
                 hipExtMallocWithFlags(reinterpret_cast<void **>(&p->p2p_wire[i]), host_wire_total, hipDeviceMallocFinegrained) == hipSuccess &&
                 // The arrival flag is the peer-written, locally-polled spinlock.  On a partial-P2PDMA
                 // topology (P2P write-only, e.g. Intel P2PDMA) a fine-grained arrival read stealth-fails
                 // as 0 and the poll spins forever (issue #621); uncached device VRAM keeps the peer's
                 // write visible to the owner's local read.  The wire buffer stays fine-grained.
                 hipExtMallocWithFlags(reinterpret_cast<void **>(&p->p2p_arrival[i]), arrival_bytes, hipDeviceMallocUncached) == hipSuccess &&
                 hipMemset(p->p2p_arrival[i], 0, arrival_bytes) == hipSuccess;
        }
        p->p2p = ok;
        GGML_LOG_WARN("%s: P2P push all-reduce (GGML_CUDA_AR_P2P=1): %s\n", __func__,
                      ok ? "on (wire in each device's fine-grained VRAM, arrival in uncached VRAM)" : "unavailable, staying on host staging");
        (void) hipGetLastError();
    }

    if (p->fused) {
        // Stage control: device-mapped so the stage kernel (baked into graphs)
        // and the reduce kernel share per-call slot/token/type state without
        // host-side copies.  Initial values match the first acquire_slot
        // (call_count 0 -> slot 0, token 1; F32 input, BF16 wire).
        p->stage_control_host = { 0, 1, 1, 1 };
        for (size_t i = 0; i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (hipMalloc(reinterpret_cast<void **>(&p->stage_control_dev[i]),
                          sizeof(ggml_cuda_ar_stage_control)) != hipSuccess ||
                hipMalloc(reinterpret_cast<void **>(&p->stage_scratch[i]),
                          GGML_CUDA_AR_MAX_BYTES / 2) != hipSuccess) {
                GGML_LOG_ERROR("%s: alloc for stage state failed\n", __func__);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            if (hipMemcpy(p->stage_control_dev[i], &p->stage_control_host,
                          sizeof(ggml_cuda_ar_stage_control), hipMemcpyHostToDevice) != hipSuccess) {
                GGML_LOG_ERROR("%s: failed to init stage control\n", __func__);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }
        for (size_t i = 0; i < n_devices; ++i) {
            ggml_cuda_ar_stage_hook_set(p->devices[i], ggml_cuda_ar_stage_hook_fn, p);
        }
    }

    // Copy-engine path: pinned host staging + device scratch, sized for the
    // largest tensor we accept on this path (GGML_CUDA_AR_COPY_MAX_BYTES).
    // dev_tmp is single-buffered; cross-AR safety is enforced by an explicit
    // cross-stream wait in copy_impl on the prior AR's add_kernel-done event.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->host_large[i].alloc_fn(p->copy_bytes) != hipSuccess) {
            GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                           __func__, p->copy_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        // dev_tmp is only used by the pairwise (n_devices == 2) copy-engine path; skip when
        // large_kernel owns all host-staged large ARs or when n_devices >= 3.
        const bool need_dev_tmp = (n_devices == 2) &&
                                  !(p->large_kernel && !p->p2p_large && !p->fused &&
                                    (p->copy_bytes / GGML_CUDA_AR_POOL_SIZE) >= 65536);
        if (need_dev_tmp && hipMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != hipSuccess) {
            GGML_LOG_ERROR("%s: hipMalloc for copy scratch failed (%zu bytes) on device %d\n",
                           __func__, p->copy_bytes, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    GGML_LOG_INFO("%s: initialized HIP AllReduce pipeline: %zu GPUs, "
                  "%zu KB chunked kernel staging + %zu MB copy-engine staging per GPU\n",
                  __func__, n_devices, p->buf_bytes >> 10, p->copy_bytes >> 20);
    if (n_devices >= 2 && !p->p2p_large && !p->fused) {
        GGML_LOG_INFO("%s: host-staged large-tensor path (%zu GPUs): %s\n", __func__, n_devices,
                      p->large_kernel
                        ? "full-duplex direct-mapped kernel (GGML_CUDA_AR_LARGE_KERNEL=0 restores fallback)"
                        : (n_devices == 2 ? "copy-engine (GGML_CUDA_AR_LARGE_KERNEL=0)"
                                          : "chunked kernel (GGML_CUDA_AR_LARGE_KERNEL=0)"));
    }
#ifdef _WIN32
    // Pool-relative, model-independent small-shape threshold: 1/4 of one staging slot (256 KiB at
    // default GGML_CUDA_AR_MAX_BYTES = 1 MiB, matching the prior 65536-elem F32 cutoff while scaling
    // cleanly across dtypes and staging sizes).
    p->win32_small_bytes = p->buf_bytes / 4;
    // WDDM only: name the queueing policy once, because the policy decides when a rank's launches are
    // submitted and the teardown census below only says how often it fired.
    if (p->win32_flush_enabled) {
        GGML_LOG_INFO("%s: Windows WDDM queueing: every rank at a prefill-sized (> %zu KiB, buf_bytes/4) "
                      "or transitioned shape and at the first 256 AR calls of each small shape (16-slot LRU); "
                      "steady-state decode is flush-free (GGML_CUDA_AR_WIN32_FLUSH=0 restores the "
                      "multi-chunk-only rule)\n", __func__, p->win32_small_bytes / 1024);
    } else {
        GGML_LOG_INFO("%s: Windows WDDM queueing: OFF (GGML_CUDA_AR_WIN32_FLUSH=0) -- only a multi-chunk "
                      "all-reduce queues the ranks\n", __func__);
    }
#endif

    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (p != nullptr) {
        for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
            if (p->p2p_wire[i])    { (void) hipFree(p->p2p_wire[i]);    p->p2p_wire[i] = nullptr; }
            if (p->p2p_arrival[i]) { (void) hipFree(p->p2p_arrival[i]); p->p2p_arrival[i] = nullptr; }
        }
    }
    if (!p) {
        return;
    }

    // Drain all in-flight kernels before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(hipStreamSynchronize(p->streams[i]));
        }
    }

    // --- WIP tuning instrumentation: report per-call distribution ---------
    if (p->prof_enabled && p->prof_n > 0) {
        ggml_cuda_set_device(p->devices[0]);
        std::vector<double> us; us.reserve(p->prof_n);
        double total_us = 0;
        for (size_t i = 0; i < p->prof_n; ++i) {
            float ms = 0;
            CUDA_CHECK(hipEventElapsedTime(&ms, p->prof_t0[i], p->prof_t1[i]));
            double d = (double) ms * 1e3;
            us.push_back(d);
            total_us += d;
            CUDA_CHECK(hipEventDestroy(p->prof_t0[i]));
            CUDA_CHECK(hipEventDestroy(p->prof_t1[i]));
        }
        std::sort(us.begin(), us.end());
        auto pct = [&](double q) { return us[(size_t)(q * (us.size() - 1))]; };
        fprintf(stderr, "AR-PROFILE: %zu calls, total %.1f ms, avg %.1f us/call | "
                      "min %.1f p50 %.1f p90 %.1f p99 %.1f max %.1f us | "
                      "ne range %" PRId64 "..%" PRId64 "\n",
                      us.size(), total_us / 1e3, total_us / us.size(),
                      us.front(), pct(0.50), pct(0.90), pct(0.99), us.back(),
                      *std::min_element(p->prof_ne, p->prof_ne + p->prof_n),
                      *std::max_element(p->prof_ne, p->prof_ne + p->prof_n));
        // size histogram: count of calls per distinct ne (sorted)
        std::vector<std::pair<int64_t, size_t>> hist;
        for (size_t i = 0; i < p->prof_n; ++i) {
            bool found = false;
            for (auto & h : hist) { if (h.first == p->prof_ne[i]) { h.second++; found = true; break; } }
            if (!found) hist.push_back({p->prof_ne[i], 1});
        }
        std::sort(hist.begin(), hist.end());
        for (auto & h : hist) {
            fprintf(stderr, "AR-PROFILE:   ne=%" PRId64 "  calls=%zu\n", h.first, h.second);
        }
        // Per-device spin (arrival busy-wait) stats: wall_clock64 ticks -> us.
        for (int dev = 0; dev < p->n_devices; ++dev) {
            std::vector<int64_t> spin(2 * p->prof_n);
            ggml_cuda_set_device(p->devices[dev]);
            CUDA_CHECK(hipMemcpy(spin.data(), p->prof_spin[dev], 2 * p->prof_n * sizeof(int64_t), hipMemcpyDeviceToHost));
            int rate_khz = 0;
            CUDA_CHECK(hipDeviceGetAttribute(&rate_khz, hipDeviceAttributeWallClockRate,
                                              ggml_cuda_get_physical_device(p->devices[dev])));
            std::vector<double> sp_us; sp_us.reserve(p->prof_n);
            double spin_total = 0; size_t n_spin = 0;
            for (size_t i = 0; i < p->prof_n; ++i) {
                if (spin[2*i] != 0 || spin[2*i+1] != 0) {  // kernel may not have run for late calls
                    double d = (double)(spin[2*i+1] - spin[2*i]) * 1e3 / (double)rate_khz;
                    sp_us.push_back(d); spin_total += d; n_spin++;
                }
            }
            if (n_spin > 0) {
                std::sort(sp_us.begin(), sp_us.end());
                auto pct = [&](double q) { return sp_us[(size_t)(q * (sp_us.size() - 1))]; };
                fprintf(stderr,
                    "AR-PROFILE:   dev%d spin: %zu calls, total %.1f ms, avg %.2f us | "
                    "min %.1f p50 %.1f p90 %.1f p99 %.1f max %.1f us (clock %d kHz)\n",
                    dev, n_spin, spin_total/1e3, spin_total/n_spin,
                    sp_us.front(), pct(0.50), pct(0.90), pct(0.99), sp_us.back(), rate_khz);
            }
        }
        // Phase-1 duration per device (kernel entry -> signal write), from the
        // same-GPU wall_clock64: spin_start - kernel_start.  Asymmetry here means
        // the data path (stage writes + fence) is slower on one device; equal
        // durations mean the arrival delay is pre-kernel (dispatch).
        {
            int rate_khz = 0;
            ggml_cuda_set_device(p->devices[0]);
            CUDA_CHECK(hipDeviceGetAttribute(&rate_khz, hipDeviceAttributeWallClockRate,
                                              ggml_cuda_get_physical_device(p->devices[0])));
            for (int dev = 0; dev < p->n_devices; ++dev) {
                std::vector<int64_t> start(p->prof_n), spin(2 * p->prof_n);
                ggml_cuda_set_device(p->devices[dev]);
                CUDA_CHECK(hipMemcpy(start.data(), p->prof_start[dev], p->prof_n * sizeof(int64_t), hipMemcpyDeviceToHost));
                CUDA_CHECK(hipMemcpy(spin.data(), p->prof_spin[dev], 2 * p->prof_n * sizeof(int64_t), hipMemcpyDeviceToHost));
                std::vector<double> p1_us; p1_us.reserve(p->prof_n);
                for (size_t i = 0; i < p->prof_n; ++i) {
                    if (start[i] != 0 && spin[2*i] != 0 && spin[2*i] >= start[i]) {
                        p1_us.push_back((double)(spin[2*i] - start[i]) * 1e3 / (double)rate_khz);
                    }
                }
                if (!p1_us.empty()) {
                    std::sort(p1_us.begin(), p1_us.end());
                    auto pct = [&](double q) { return p1_us[(size_t)(q * (p1_us.size() - 1))]; };
                    fprintf(stderr,
                        "AR-PROFILE:   dev%d phase1(entry->signal): p25 %.1f p50 %.1f p75 %.1f "
                        "(min %.1f max %.1f) us (clock %d kHz)\n",
                        dev, pct(0.25), pct(0.50), pct(0.75), p1_us.front(), p1_us.back(), rate_khz);
                }
            }
        }
    }
    // --- end WIP instrumentation -------------------------------------------

    if (p->fused) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_ar_stage_hook_set(p->devices[i], nullptr, nullptr);
        }
        for (int i = 0; i < p->n_devices; ++i) {
            if (p->stage_control_dev[i]) {
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(hipFree(p->stage_control_dev[i]));
            }
            if (p->stage_scratch[i]) {
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(hipFree(p->stage_scratch[i]));
            }
        }
    }
    p->host_wire.free();
    for (int i = 0; i < p->n_devices; ++i) {
        p->host_large[i].free();
        if (p->prof_start[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(hipFree(p->prof_start[i]));
        }
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(hipFree(p->dev_tmp[i]));
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(hipEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(hipEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(hipEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(hipEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(hipEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(hipEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(hipStreamDestroy(p->streams[i]));
        }
    }
    if (p->prof_enabled) {
        for (int i = 0; i < p->n_devices; ++i) {
            if (p->prof_spin[i]) {
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(hipFree(p->prof_spin[i]));
                p->prof_spin[i] = nullptr;
            }
        }
    }
#ifdef _WIN32
    // The flush census: one line, and only when the pipeline actually ran a reduction.  A Windows arm that
    // expects the queueing to fire reads its number here; `nullptr` today means two policies read one text.
    if (p->win32_flush_seen > 0) {
        GGML_LOG_INFO("%s: Windows WDDM queueing: policy=%s, %" PRIu64 " flush(es) over %" PRIu64
                      " AR call(s), %d small shape(s) tracked (%" PRIu64 " LRU eviction(s))\n",
                      __func__, p->win32_flush_enabled ? "heuristic" : "multi-chunk-only",
                      p->win32_flush_done, p->win32_flush_seen, p->win32_warm_n, p->win32_warm_evict);
    }
#endif
    if (p->large_calls > 0) {
        GGML_LOG_INFO("%s: host-staged large-tensor kernel: %" PRIu64 " call(s), %" PRIu64
                      " chunk(s) served\n", __func__, p->large_calls, p->large_chunks);
    }
    p->poison.free();
    p->slow.free();
    p->arrival.free();
    p->large_arrival.free();
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    if (p->p2p_large) {
        // 1. Each device's contribution is ready on its AR stream (after its compute, and zeroed if inactive).
        for (int i = 0; i < 2; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            ggml_cuda_ar_wait_for_compute(p, p->compute[i], i, slot);
            if (!compute[i]) {
                CUDA_CHECK(hipMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
            }
            CUDA_CHECK(hipEventRecord(p->ev_pool[i][slot].cpy[0], p->streams[i]));
        }
        // 2. Each device pulls the peer's contribution into its dev_tmp (after the previous add read dev_tmp).
        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            if (p->dev_tmp_kernel_done_valid) {
                CUDA_CHECK(hipStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
            }
            CUDA_CHECK(hipStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[0]));
            CUDA_CHECK(hipMemcpyPeerAsync(p->dev_tmp[i], ggml_cuda_get_physical_device(p->devices[i]),
                                          src_buf[peer], ggml_cuda_get_physical_device(p->devices[peer]),
                                          nbytes, p->streams[i]));
            CUDA_CHECK(hipEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        }
        // 3. Each compute stream waits for its own pull (the peer data) and the peer's pull (which reads this device's
        //    contribution, so it must finish before this device's add or later work overwrites it), then adds.
        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(hipStreamWaitEvent(p->compute[i], p->ev_pool[i][slot].h2d));
            CUDA_CHECK(hipStreamWaitEvent(p->compute[i], p->ev_pool[peer][slot].h2d));
            const int block_size = 256;
            int n_blocks = (int) ((ne + block_size - 1) / block_size);
            if (n_blocks > 1024) {
                n_blocks = 1024;
            }
            ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, p->compute[i]>>>(
                dst_buf[i], reinterpret_cast<const T_src *>(p->dev_tmp[i]), (int) ne);
            CUDA_CHECK(hipGetLastError());
            CUDA_CHECK(hipEventRecord(p->dev_tmp_kernel_done[i], p->compute[i]));
            CUDA_CHECK(hipEventRecord(p->ev_pool[i][slot].ker, p->compute[i]));
        }
        p->ker_recorded[slot] = true;
        p->dev_tmp_kernel_done_valid = true;
        return true;
    }

    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        ggml_cuda_ar_wait_for_compute(p, p->compute[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(hipStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(hipMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(hipMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                hipMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(hipEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the AR stream (copy engine)
    // and the add_kernel runs on the caller's compute stream, so the AR stream
    // stays pure-copy and avoids an in-stream copy->compute engine switch every
    // AR.  dev_tmp is single-buffered: the AR stream waits cross-stream on the
    // prior AR's add_kernel-done event before overwriting it.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        // Wait for the previous AR's add_kernel (on the compute stream) to
        // finish reading dev_tmp before our H2D overwrites it.  No-op on the
        // first copy_impl call.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(hipStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(hipStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(hipMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                hipMemcpyHostToDevice, p->streams[i]));
        }

        // Mark our reads of host_large[peer] complete so peer's next AR can
        // safely overwrite it.
        CUDA_CHECK(hipEventRecord(p->host_large_read_done[i], p->streams[i]));

        // Hand off from AR stream (copy engine) to compute stream: compute
        // stream waits for all H2Ds to finish, then runs the add_kernel.
        CUDA_CHECK(hipEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(hipStreamWaitEvent(p->compute[i], p->ev_pool[i][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, p->compute[i]>>>(
            dst_buf[i],
            reinterpret_cast<const T_src *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(hipGetLastError());

        // Record dev_tmp-released on the compute stream so the next copy_impl
        // can wait for the kernel to finish before overwriting dev_tmp.  Also
        // record AR-done as ev.ker for acquire_slot's pool-wraparound sync.
        CUDA_CHECK(hipEventRecord(p->dev_tmp_kernel_done[i], p->compute[i]));
        CUDA_CHECK(hipEventRecord(p->ev_pool[i][slot].ker, p->compute[i]));
    }
    p->ker_recorded[slot] = true;
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ok = ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(
            p, src, dst, compute, outer_ne, outer_nbytes);
    }
    return ok;
}

// THE CORE: an in-place sum over `n` device pointers.  It takes exactly what the algorithm needs -- one pointer
// per rank, the element count, the type and the per-rank COMPUTE flag -- and it launches on `p->compute[i]`
// with staging from `p->pools[i]`.  It has no backend handle and reads no backend state, so ONE compiled copy
// of it can serve every rank of a split that spans per-arch libraries; `ggml_cuda_ar_allreduce` below is the
// delivery's caller and derives those arguments from its tensors and its contexts.
bool ggml_cuda_ar_allreduce_raw(
        ggml_cuda_ar_pipeline * p,
        void **                 ptrs,
        int64_t                 ne,
        ggml_type               input_type,
        const bool *            compute_flags) {
    GGML_ASSERT(p != nullptr);
    GGML_ASSERT(ptrs != nullptr && compute_flags != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n >= 2);
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);
    GGML_ASSERT(ne > 0);
    for (int i = 0; i < n; i++) {
        GGML_ASSERT(ptrs[i] != nullptr);
        GGML_ASSERT(p->pools[i] != nullptr && "a rank's staging allocator must be set before its first collective");
    }

    // Hard-cap recovery: if a previous chunked kernel waited past the HARD cap
    // (the peer is not merely late), the kernel set the host-mapped poison flag
    // and left its tensor holding the local shard.  Run this call through the
    // meta-backend butterfly (self-contained, no two-sided protocol) to re-sync
    // both devices; the chunked path resumes on the next call.
    if (*(volatile int *) p->poison.host != 0) {
        *(volatile int *) p->poison.host = 0;
        GGML_LOG_WARN("internal AR: peer arrival not observed within the %u ms hard cap "
                      "(call %llu); falling back to butterfly AllReduce to "
                      "re-sync devices\n",
                      p->spin_hard_ms, (unsigned long long) p->call_count);
        return false;
    }

    // Soft-cap notice: the kernel kept waiting and completed the reduction, so
    // there is nothing to repair; just report the late peer once at the next
    // call.
    if (*(volatile int *) p->slow.host != 0) {
        *(volatile int *) p->slow.host = 0;
        GGML_LOG_WARN("internal AR: peer arrival exceeded the %u ms soft budget "
                      "(call %llu); the reduction still completed\n",
                      p->spin_timeout_ms, (unsigned long long) p->call_count);
    }

    const size_t   input_nbytes = (size_t) ne * ggml_type_size(input_type);

    // BF16 round-trip: F32 inputs >= bf16_threshold are converted to BF16 for
    // the reduction (chunked or copy-engine), halving on-wire bytes. Matches
    // RCCL's behaviour. The pre-conversion zeroes inactive shards so the
    // inner paths see them as already-prepared compute tensors.
    const bool use_bf16 =
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;

    const ggml_type kernel_type = use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes      = (size_t) ne * type_size;

    // --- WIP tuning instrumentation: bracket the call on device 0's compute
    // stream (the caller's stream; both paths' last work lands there).
    hipStream_t prof_stream = p->compute[0];
    const bool prof_on = p->prof_enabled && p->prof_n < GGML_CUDA_AR_PROF_MAX;
    const size_t prof_idx = p->prof_n;
    if (prof_on) {
        ggml_cuda_set_device(p->devices[0]);
        CUDA_CHECK(hipEventCreateWithFlags(&p->prof_t0[prof_idx], 0));
        CUDA_CHECK(hipEventCreateWithFlags(&p->prof_t1[prof_idx], 0));
        CUDA_CHECK(hipEventRecord(p->prof_t0[prof_idx], prof_stream));
        p->prof_ne[prof_idx] = ne;
        p->prof_n++;
    }
    // --- end WIP instrumentation ---

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = compute_flags[i];
    }

    // Decide between copy-engine and chunked kernel paths based on the working
    // type's actual byte count.  No upper bound: copy_outer slices reductions
    // larger than copy_bytes into copy_bytes-sized pieces.
    // Copy-engine path is pairwise (n_devices == 2); larger fanouts use the
    // chunked kernel, which handles any size via chunking.
    const bool use_copy_engine =
        p->n_devices == 2 &&
        p->copy_threshold > 0 &&
        nbytes >= p->copy_threshold;
    const bool use_large_kernel =
        p->n_devices >= 2 &&
        p->copy_threshold > 0 &&
        nbytes >= p->copy_threshold &&
        p->large_kernel && !p->p2p_large && !p->fused &&
        p->large_arrival.dev != nullptr &&
        (p->copy_bytes / GGML_CUDA_AR_POOL_SIZE) >= 65536;

    // BF16 inactive-shard zeroing: when use_bf16 is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(hipMemsetAsync(ptrs[i], 0, (size_t) ne * sizeof(float), p->compute[i]));
            }
        }
    }

    // Pre-convert F32 -> BF16 into bf16_tmp ONLY for the copy_engine + use_bf16
    // path; the chunked kernel path's combined kernel does the conversion
    // inline as it writes to host_buf.
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    if (use_copy_engine && !use_large_kernel && use_bf16) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            // wip/slab-transient-absorption (step 2b): this scratch is held across the copy-engine
            // sub-launches of the whole all-reduce, so it must not come from the prefill-only wide band.
            ggml_cuda_pool_wide_pin wide_pin(*p->pools[i]);
            bf16_tmp[i].pool = p->pools[i];
            bf16_tmp[i].alloc(ne);
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_bf16(ptrs[i], bf16_tmp[i].get(), ne, p->compute[i]);
                CUDA_CHECK(hipGetLastError());
            } else {
                CUDA_CHECK(hipMemsetAsync(bf16_tmp[i].get(), 0, nbytes, p->compute[i]));
            }
            copy_src_ptr[i] = bf16_tmp[i].get();
        }
    }

    bool ok = true;
    if (use_large_kernel) {
        ++p->large_calls;
        const size_t slot_bytes      = p->copy_bytes / GGML_CUDA_AR_POOL_SIZE;
        const size_t max_chunk_elems = slot_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);
        constexpr int ARRIVAL_INTS   = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t rem         = (size_t) (ne - chunk_start);
            const size_t chunk_elems = rem < max_chunk_elems ? rem : max_chunk_elems;
            const auto [slot, _tok]  = ggml_cuda_ar_acquire_slot(p);
            (void) _tok;
            ++p->large_chunks;
            const size_t chunk_wire_bytes = chunk_elems * type_size;
            const int    n_blocks         = p->large_blocks > 0 ? p->large_blocks : (chunk_wire_bytes <= GGML_CUDA_AR_LARGE_SMALL_BYTES ? GGML_CUDA_AR_LARGE_SMALL_BLOCKS : GGML_CUDA_AR_LARGE_DEFAULT_BLOCKS);
            const int n_stages = std::min<int>(std::max<int>(
                (int)((chunk_wire_bytes + GGML_CUDA_AR_LARGE_STAGE_BYTES - 1) / GGML_CUDA_AR_LARGE_STAGE_BYTES),
                2), 16);
            const int base_tok = p->large_token;
            p->large_token += (n_stages + 1);
            const bool last_chunk = chunk_start + (int64_t) chunk_elems == ne;

            for (int i = 0; i < n; ++i) {
                if (p->pace) {
                    const int prev_slot = (slot + GGML_CUDA_AR_POOL_SIZE - 1) % GGML_CUDA_AR_POOL_SIZE;
                    for (int j = 0; j < n; ++j) {
                        if (j == i) continue;
                        hipError_t e;
                        do {
                            e = hipEventQuery(p->ev_pool[j][prev_slot].ker);
                        } while (e == hipErrorNotReady);
                        GGML_ASSERT(e == hipSuccess);
                    }
                }
                ggml_cuda_set_device(p->devices[i]);
                hipStream_t stream = p->compute[i];
                char * data = static_cast<char *>(ptrs[i]) + chunk_start * (int64_t) input_type_size;
                if (!compute_flag[i] && !use_bf16) {
                    CUDA_CHECK(hipMemsetAsync(data, 0, chunk_elems * input_type_size, stream));
                }

#define LAUNCH_LARGE_AR(T_dst, T_wire) do { \
                ggml_cuda_ar_large_ring<T_wire> ring = {}; \
                for (int j = 0; j < n; ++j) { \
                    ring.wire[j] = reinterpret_cast<T_wire *>( \
                        reinterpret_cast<char *>(p->host_large[j].dev) + (size_t)slot * slot_bytes); \
                    ring.arr[j]  = reinterpret_cast<int *>(p->large_arrival.dev) + \
                        ((size_t)(slot * n + j) * GGML_CUDA_AR_LARGE_MAX_BLOCKS) * ARRIVAL_INTS; \
                } \
                ggml_cuda_ar_large_kernel<T_dst, T_wire><<<dim3(n_blocks), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), reinterpret_cast<T_dst *>(data), \
                    ring, i, n, static_cast<int>(chunk_elems), base_tok, n_stages, \
                    p->use_sleep, reinterpret_cast<int *>(p->poison.dev), reinterpret_cast<int *>(p->slow.dev), \
                    p->spin_budget_cycles, p->spin_hard_budget_cycles); \
            } while (0)

                if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_LARGE_AR(float, nv_bfloat16);
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_LARGE_AR(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_LARGE_AR(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_LARGE_AR(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }
#undef LAUNCH_LARGE_AR
                CUDA_CHECK(hipGetLastError());
                if (last_chunk && p->ker_events) {
                    CUDA_CHECK(hipEventRecord(p->ev_pool[i][slot].ker, stream));
                }
            }
#ifdef _WIN32
            if (!p->ker_events) {
                // The default policy queues every rank for each chunk's spin barrier.  With
                // GGML_CUDA_AR_WIN32_FLUSH=0 restore the r466 rule: queue only at the end of a
                // multi-chunk AR (need_flush computed per AR, not per chunk).
                const bool multi_chunk = !last_chunk || ne > (int64_t) max_chunk_elems;
                const bool need_flush  = p->win32_flush_enabled || (multi_chunk && last_chunk);
                if (need_flush) {
                    for (int i = 0; i < n; ++i) {
                        ggml_cuda_set_device(p->devices[i]);
                        const hipError_t qerr = hipStreamQuery(p->compute[i]);
                        if (qerr != hipSuccess && qerr != hipErrorNotReady && qerr != hipErrorStreamCaptureUnsupported) {
                            CUDA_CHECK(qerr);
                        }
                    }
                }
                if (last_chunk) {
                    ++p->win32_flush_seen;
                    if (need_flush) {
                        ++p->win32_flush_done;
                    }
                }
            }
#endif
            p->ker_recorded[slot] = last_chunk && p->ker_events;
        }
    } else if (use_copy_engine) {
        // After up-front BF16 conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_bf16 ? true : compute_flag[i];
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_bf16
        // is on, the wire type is BF16 (src = bf16_tmp) and the accumulator
        // is F32 (dst = ptrs[i]); the combined add kernel rounds dst
        // through BF16 for bit-equivalence and writes F32 directly, so no
        // post-conversion is needed.  Otherwise src == dst (same native type).
        if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(ptrs[i]);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                p, src, dst, inner_compute, ne);
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(ptrs[i]);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(ptrs[i]);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(ptrs[i]);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, buf, buf, inner_compute, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // host_buf carries T_wire-typed data; max_chunk_elems is the count that
        // fits in one host_buf at the wire size.
        const size_t max_chunk_elems = p->buf_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);

        // Chunked kernel path runs entirely on the caller's compute stream:
        // since AR is a barrier here, same-stream ordering subsumes any
        // cross-stream event handshake that the copy-engine path needs, and
        // skips the cross-stream scheduling overhead that was hurting the
        // small-tensor (tg) latency on the AR-stream variant.  Only ev.ker is
        // still recorded at end-of-AR for acquire_slot's pool-wraparound check.
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes  = chunk_elems * input_type_size;

            const auto [slot, token] = ggml_cuda_ar_acquire_slot(p);
            const bool last_chunk = chunk_start + (int64_t) chunk_elems == ne;

            for (int i = 0; i < n; ++i) {
                // Host-side lockstep pacing: wait for EVERY peer's PREVIOUS
                // call (prev slot) to complete before enqueueing this device's
                // kernel.  Mirrors rocprof's pacing mechanism: the per-step
                // dispatch-gap asymmetry (dev0 ends late) can only accumulate
                // if the devices' step boundaries drift apart -- this gate
                // re-aligns them every call.  Busy-poll (hipEventQuery), no
                // OS sleep; instant when the peers are already done.
                if (p->pace) {
                    const int prev_slot = (slot + GGML_CUDA_AR_POOL_SIZE - 1) % GGML_CUDA_AR_POOL_SIZE;
                    for (int j = 0; j < n; ++j) {
                        if (j == i) continue;
                        hipError_t e;
                        do {
                            e = hipEventQuery(p->ev_pool[j][prev_slot].ker);
                        } while (e == hipErrorNotReady);
                        GGML_ASSERT(e == hipSuccess);
                    }
                }
                ggml_cuda_set_device(p->devices[i]);
                hipStream_t stream = p->compute[i];

                char * data = static_cast<char *>(ptrs[i]) + chunk_start * (int64_t) input_type_size;

                // Match RCCL/meta-backend semantics: inactive shards contribute
                // zeros.  On the BF16 path the F32 tensor data was already
                // zeroed up-front (above), so per-chunk zeroing isn't needed.
                if (!compute_flag[i] && !use_bf16) {
                    CUDA_CHECK(hipMemsetAsync(data, 0, chunk_dst_bytes, stream));
                }

// the fused stage pre-writes every block's arrival slot, so it keeps the full grid
                const int ar_blocks = (!p->fused && chunk_dst_bytes <= p->small_bytes) ? p->small_blocks : GGML_CUDA_AR_KERNEL_BLOCKS;
#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(ar_blocks), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(p->p2p ? p->p2p_wire[i] : p->host_wire.dev), \
                    reinterpret_cast<int *>(p->p2p ? p->p2p_arrival[i] : p->arrival.dev), \
                    i, \
                    static_cast<int>(n), \
                    slot, \
                    static_cast<int>(chunk_elems), \
                    token, \
                    (prof_on) ? (p->prof_spin[i] + prof_idx * 2) : nullptr, \
                    (prof_on) ? (p->prof_start[i] + prof_idx) : nullptr, \
                    p->use_sleep, \
                    p->fused ? p->stage_control_dev[i] : nullptr, \
                    last_chunk && p->fused, \
                    reinterpret_cast<int *>(p->poison.dev), \
                    reinterpret_cast<int *>(p->slow.dev), \
                    p->spin_budget_cycles, \
                    p->spin_hard_budget_cycles, \
                    reinterpret_cast<T_wire *>(p->p2p ? p->p2p_wire[1 - i] : p->host_wire.dev), \
                    reinterpret_cast<int *>(p->p2p ? p->p2p_arrival[1 - i] : p->arrival.dev), \
                    p->p2p, \
                    p->p2p_lite)

                if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_AR_KERNEL(float, nv_bfloat16);
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }

#undef LAUNCH_AR_KERNEL
                CUDA_CHECK(hipGetLastError());

                if (last_chunk && p->ker_events) {
                    CUDA_CHECK(hipEventRecord(p->ev_pool[i][slot].ker, stream));
                }
            }
#ifdef _WIN32
            // Windows WDDM buffers launches in user-mode command queues until a queue fills or is
            // explicitly queried.  A mid-graph synchronous op on rank 0 (e.g. cold Tensile/hipBLASLt
            // workspace hipMalloc or an auto-flush on a deep 64-layer graph) can submit rank 0's AR
            // kernels while rank 1's single-chunk AR launches are still buffered, deadlocking both
            // ranks until spin_hard_ms.  Flush multi-chunk / prefill shapes (> win32_small_bytes),
            // shape transitions, and the first 256 calls of each small shape (tracked in a 16-slot
            // LRU); steady-state decode and small MTP verify batches remain flush-free.
            // GGML_CUDA_AR_WIN32_FLUSH=0 restores the r466 rule exactly (the multi-chunk AR and nothing else).
            if (last_chunk && !p->ker_events) {
                const size_t call_bytes = (size_t) ne * input_type_size;
                bool need_flush = ne > (int64_t) max_chunk_elems;
                if (p->win32_flush_enabled) {
                    const bool is_small = ne <= (int64_t) max_chunk_elems && call_bytes <= p->win32_small_bytes;
                    need_flush = need_flush || !is_small || ne != p->win32_last_ne;
                    if (is_small) {
                        const uint64_t stamp = p->win32_flush_seen + 1;
                        int idx = -1;
                        for (int k = 0; k < p->win32_warm_n; ++k) {
                            if (p->win32_warm[k].ne == ne) {
                                idx = k;
                                break;
                            }
                        }
                        if (idx < 0) {
                            if (p->win32_warm_n < 16) {
                                idx = p->win32_warm_n++;
                            } else {
                                idx = 0;
                                for (int k = 1; k < 16; ++k) {
                                    if (p->win32_warm[k].last_use < p->win32_warm[idx].last_use) {
                                        idx = k;
                                    }
                                }
                                ++p->win32_warm_evict;
                            }
                            p->win32_warm[idx].ne    = ne;
                            p->win32_warm[idx].calls = 0;
                        }
                        p->win32_warm[idx].last_use = stamp;
                        if (p->win32_warm[idx].calls < 256) {
                            ++p->win32_warm[idx].calls;
                            need_flush = true;
                        }
                    }
                    p->win32_last_ne = ne;
                }
                ++p->win32_flush_seen;
                if (need_flush) {
                    ++p->win32_flush_done;
                    for (int i = 0; i < n; ++i) {
                        ggml_cuda_set_device(p->devices[i]);
                        const hipError_t qerr = hipStreamQuery(p->compute[i]);
                        if (qerr != hipSuccess && qerr != hipErrorNotReady) {
                            CUDA_CHECK(qerr);
                        }
                    }
                }
            }
#endif
            p->ker_recorded[slot] = last_chunk && p->ker_events;
        }
    }

    // --- WIP tuning instrumentation: close the call bracket ---
    if (prof_on) {
        CUDA_CHECK(hipEventRecord(p->prof_t1[prof_idx], prof_stream));
    }
    // --- end WIP instrumentation ---

    return ok;
}

// ---------------------------------------------------------------------------
// The 2-rank copy-engine SINGLE-EXCHANGE form (TODO #461; `ggml_cuda_ar_ce_scratch` in allreduce.cuh).
//
// WHY IT IS HERE AND NOT IN `ggml-cuda.cu`.  It was the delivery's own arm there, and the cross-architecture
// collective module -- which compiles THIS file, for every architecture its image carries -- could not use it while
// it lived in one per-arch library.  On a fully-resident MoE that is where the whole remaining gap was: prefill is
// comm-dominated, `ce` reads 7038.51 t/s at pp2048 on Qwen4-35B-A3B Q8_0 where the pipeline this file carries
// reads 4817.19 in the SAME library, and the module read 4996.10 across the boundary (measured on `radix`,
// gfx1201 + gfx1100, `-sm tensor -ts 1/1`, ub 2048, r463 tree).  Moving the algorithm rather than copying it keeps
// ONE implementation, so the two callers cannot drift.
//
// THE ALGORITHM.  Each rank stages its whole contribution as bf16, ships that partial to the peer once, and both
// ranks form every element themselves as f32(bf16(f32(own) + f32(peer))) -- the rounding the owner's
// `ggml_cuda_ce_add_bf16` followed by the widen would give (fp32 addition is commutative, so both ranks agree bit
// for bit).  Same bytes on the link as the two-phase reduce-scatter + all-gather, ONE cross-device dependency
// instead of two, and no separate reduce / convert passes.  `GGML_CUDA_AR_CE_SINGLE=0` restores each caller's own
// fallback (the delivery's two-phase form, the module's peer-pulled copy-engine path).

// The single-exchange form's kernel.  `a` is this rank's staged partial, `b` the peer's, `o` this rank's output
// (F32).  Not static-only: the delivery's sequence-parallel reduce-scatter and its per-rank `mixedce` exchange
// keep the same rounding, and reach it through the launcher below rather than a cross-TU kernel launch.
static __global__ void ggml_cuda_ce_add_bf16_to_f32(const nv_bfloat16 * __restrict__ a,
                                                    const nv_bfloat16 * __restrict__ b,
                                                    float * __restrict__ o, long n) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) {
        o[i] = __bfloat162float(__float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i])));
    }
}

void ggml_cuda_ce_add_bf16_to_f32_launch(const void * a, const void * b, void * out, int64_t ne, cudaStream_t stream) {
    if (ne <= 0) {
        return;
    }
    ggml_cuda_ce_add_bf16_to_f32<<<256, 256, 0, stream>>>((const nv_bfloat16 *) a, (const nv_bfloat16 *) b,
                                                         (float *) out, (long) ne);
    CUDA_CHECK(hipGetLastError());
}

// The switch is a caller-independent property of the FORM (a default-on arm with a kill switch, not a tuning
// value), so it is read here rather than by each caller: `GGML_CUDA_AR_CE_SINGLE=0` must mean the same thing to
// the delivery and to the module.
static bool ggml_cuda_ar_ce_single() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AR_CE_SINGLE");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// Does the form apply to this call?  `copy_threshold` is the caller's own large-tensor boundary: the copy engine is
// a bandwidth arm (it stages the whole tensor), so it must not serve the decode-sized tensors the pipelines'
// kernels take.  A caller that has no such boundary passes 0.
bool ggml_cuda_ar_ce_single_applies(int64_t n_ranks, int64_t ne, ggml_type type, size_t copy_threshold) {
    return n_ranks == 2 && type == GGML_TYPE_F32 && ne > 0 &&
           (size_t) ne * sizeof(float) >= copy_threshold && ggml_cuda_ar_ce_single();
}

bool ggml_cuda_ar_ce_single_raw(
        const int *                     devices,
        const cudaStream_t *            streams,
        void **                         ptrs,
        int64_t                         ne,
        ggml_type                       type,
        const bool *                    compute_flags,
        const ggml_cuda_ar_ce_scratch * scratch) {
    GGML_ASSERT(scratch != nullptr);
    if (!ggml_cuda_ar_ce_single_applies(2, ne, type, 0)) {
        return false;
    }
    GGML_ASSERT(devices != nullptr && streams != nullptr && ptrs != nullptr && compute_flags != nullptr);
    for (int i = 0; i < 2; ++i) {
        GGML_ASSERT(scratch->stage[i] != nullptr && scratch->recv[i] != nullptr &&
                    scratch->send[i] != nullptr && scratch->done[i] != nullptr);
        GGML_ASSERT(ptrs[i] != nullptr && streams[i] != nullptr);
    }

    // Logged once, because a `-lv 4` census has to be able to name the form that ran (the two-phase form is silent
    // too, so this is the only marker), and because a module arm must prove it served something.
    static const bool logged = [] {
        GGML_LOG_INFO("all-reduce: copy-engine 2-rank arm -- ONE exchange, both ranks form every element "
                      "(GGML_CUDA_AR_CE_SINGLE=0 restores the caller's own fallback form)\n");
        return true;
    }();
    (void) logged;

    const size_t esz = sizeof(nv_bfloat16);

    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);

    // phase 0: stage each rank's contribution as bf16 (an inactive rank contributes zeros, the RCCL and
    // meta-backend convention)
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(devices[i]);
        if (compute_flags[i]) {
            to_bf16(ptrs[i], (nv_bfloat16 *) scratch->stage[i], ne, streams[i]);
            CUDA_CHECK(hipGetLastError());
        } else {
            CUDA_CHECK(hipMemsetAsync(scratch->stage[i], 0, (size_t) ne * esz, streams[i]));
        }
    }

    // The exchange.  recv[p] is reused across calls, so the send waits for the peer's previous read of it
    // (`done[p]`); that record is from the previous call, so the wait does not stall -- and a wait on an event that
    // has never been recorded is a no-op (the first call, and a caller that shares the events with another form).
    for (int i = 0; i < 2; ++i) {
        const int p = 1 - i;
        ggml_cuda_set_device(devices[i]);
        CUDA_CHECK(hipStreamWaitEvent(streams[i], scratch->done[p], 0));
        // `hipMemcpyPeerAsync` takes the runtime ORDINAL of a device, not this library's table position
        // (issue #415, and the module's identity map): same translation the copy-engine path above uses.
        CUDA_CHECK(hipMemcpyPeerAsync(scratch->recv[p], ggml_cuda_get_physical_device(devices[p]),
                                      scratch->stage[i], ggml_cuda_get_physical_device(devices[i]),
                                      (size_t) ne * esz, streams[i]));
        CUDA_CHECK(hipEventRecord(scratch->send[i], streams[i]));
    }
    for (int i = 0; i < 2; ++i) {
        const int p = 1 - i;
        ggml_cuda_set_device(devices[i]);
        CUDA_CHECK(hipStreamWaitEvent(streams[i], scratch->send[p], 0));
        ggml_cuda_ce_add_bf16_to_f32_launch(scratch->stage[i], scratch->recv[i], ptrs[i], ne, streams[i]);
        CUDA_CHECK(hipEventRecord(scratch->done[i], streams[i]));
    }
    return true;
}

// ---------------------------------------------------------------------------
// The N-RANK copy-engine all-reduce (N >= 3).  Declared in `allreduce.cuh` with the measurement that puts it here;
// the algorithm is the delivery's `ggml_backend_cuda_comm_allreduce_ce` (bf16 wire), unchanged, so the two callers
// cannot drift in their arithmetic.
// ---------------------------------------------------------------------------

static __global__ void ggml_cuda_ar_ce_add_bf16(const nv_bfloat16 * __restrict__ a,
                                               const nv_bfloat16 * __restrict__ b,
                                               nv_bfloat16 * __restrict__ o, long n) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) {
        o[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

// A prefill-sized staging pass wants more than 65 k threads: these three kernels are a pure elementwise walk over
// the whole tensor (twice per collective: the narrow and the widen), so the grid is sized to the work and capped.
static unsigned ggml_cuda_ar_elem_blocks(int64_t ne) {
    const int64_t b = (ne + 255) / 256;
    return (unsigned) std::max<int64_t>(1, std::min<int64_t>(b, 8192));
}

void ggml_cuda_ar_ce_add_bf16_launch(const void * a, const void * b, void * o, int64_t ne, cudaStream_t stream) {
    if (ne <= 0) {
        return;
    }
    ggml_cuda_ar_ce_add_bf16<<<ggml_cuda_ar_elem_blocks(ne), 256, 0, stream>>>(
        (const nv_bfloat16 *) a, (const nv_bfloat16 *) b, (nv_bfloat16 *) o, (long) ne);
    CUDA_CHECK(hipGetLastError());
}

static __global__ void ggml_cuda_ar_f32_to_bf16_kernel(const float * __restrict__ x, nv_bfloat16 * __restrict__ y,
                                                      long n) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) {
        y[i] = __float2bfloat16(x[i]);
    }
}

void ggml_cuda_ar_f32_to_bf16_launch(const void * src, void * out, int64_t ne, cudaStream_t stream) {
    if (ne <= 0) {
        return;
    }
    ggml_cuda_ar_f32_to_bf16_kernel<<<ggml_cuda_ar_elem_blocks(ne), 256, 0, stream>>>(
        (const float *) src, (nv_bfloat16 *) out, (long) ne);
    CUDA_CHECK(hipGetLastError());
}

bool ggml_cuda_ar_ce_multi_applies(int64_t n_ranks, int64_t ne, ggml_type type, size_t copy_threshold) {
    return n_ranks >= 3 && type == GGML_TYPE_F32 && ne > 0 &&
           (size_t) ne * sizeof(float) >= copy_threshold && ggml_cuda_ar_ce_single();
}

bool ggml_cuda_ar_ce_multi_raw(
        const int *                     devices,
        const cudaStream_t *            streams,
        void **                         ptrs,
        int64_t                         ne,
        ggml_type                       type,
        const bool *                    compute_flags,
        int                             n_ranks,
        const ggml_cuda_ar_ce_scratch * scratch,
        size_t                          tmp_bytes) {
    GGML_ASSERT(scratch != nullptr);
    if (!ggml_cuda_ar_ce_multi_applies(n_ranks, ne, type, 0)) {
        return false;
    }
    GGML_ASSERT(devices != nullptr && streams != nullptr && ptrs != nullptr && compute_flags != nullptr);
    const int n = n_ranks;

    // Chunk c covers [off[c], off[c+1]); the first `rem` chunks take one extra element when ne is not divisible by n
    // (the delivery's partition, so a caller that switches forms keeps the same chunk boundaries).
    int64_t off[GGML_CUDA_MAX_DEVICES + 1] = {};
    for (int c = 0; c <= n; ++c) {
        off[c] = (int64_t) c * (ne / n) + std::min<int64_t>(c, ne % n);
    }
    const int64_t chunk_max = (ne + n - 1) / n;
    const size_t  esz       = sizeof(nv_bfloat16);

    if (tmp_bytes < (size_t) n * (size_t) chunk_max * esz) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        GGML_ASSERT(scratch->stage[i] != nullptr && scratch->tmp1[i] != nullptr && scratch->tmp2[i] != nullptr &&
                    scratch->xsend[i] != nullptr && scratch->xdone[i] != nullptr &&
                    scratch->xrecv[i] != nullptr && scratch->xout[i] != nullptr);
        GGML_ASSERT(ptrs[i] != nullptr && streams[i] != nullptr);
    }

    // Logged once, because a `-lv 4` census has to be able to name the form that ran (and a module arm must prove it
    // served something): the two CE forms are the only marker a multi-rank module arm has.
    static const bool logged = [] {
        GGML_LOG_INFO("all-reduce: copy-engine N-rank arm -- reduce-scatter then all-gather, one direct send per peer"
                      " per phase (GGML_CUDA_AR_CE_SINGLE=0 restores the caller's own fallback form)\n");
        return true;
    }();
    (void) logged;

    // phase 0: stage each rank's contribution as bf16 (an inactive rank contributes zeros, the RCCL and
    // meta-backend convention)
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        if (compute_flags[i]) {
            ggml_cuda_ar_f32_to_bf16_launch(ptrs[i], scratch->stage[i], ne, streams[i]);
        } else {
            CUDA_CHECK(hipMemsetAsync(scratch->stage[i], 0, (size_t) ne * esz, streams[i]));
        }
    }

    // phase 1a: rank i ships its chunk c to rank c, which owns the reduced chunk c.  tmp1 is reused across calls, so
    // the sends wait for the peer's previous phase-1b reads (`xdone[c]`, recorded by the call before, so the wait
    // does not stall).
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        for (int c = 0; c < n; ++c) {
            if (c != i) {
                CUDA_CHECK(hipStreamWaitEvent(streams[i], scratch->xdone[c], 0));
            }
        }
        for (int c = 0; c < n; ++c) {
            if (c == i) {
                continue;
            }
            CUDA_CHECK(hipMemcpyPeerAsync((char *) scratch->tmp1[c] + (size_t) i * chunk_max * esz,
                                          ggml_cuda_get_physical_device(devices[c]),
                                          (char *) scratch->stage[i] + (size_t) off[c] * esz,
                                          ggml_cuda_get_physical_device(devices[i]),
                                          (size_t) (off[c + 1] - off[c]) * esz, streams[i]));
        }
        CUDA_CHECK(hipEventRecord(scratch->xsend[i], streams[i]));
    }

    // phase 1b: reduce the received slices into the own chunk, in place
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        for (int c = 0; c < n; ++c) {
            if (c != i) {
                CUDA_CHECK(hipStreamWaitEvent(streams[i], scratch->xsend[c], 0));
            }
        }
        const int64_t w = off[i + 1] - off[i];
        for (int c = 0; c < n; ++c) {
            if (c == i) {
                continue;
            }
            ggml_cuda_ar_ce_add_bf16_launch((char *) scratch->stage[i] + (size_t) off[i] * esz,
                                            (char *) scratch->tmp1[i] + (size_t) c * chunk_max * esz,
                                            (char *) scratch->stage[i] + (size_t) off[i] * esz, w, streams[i]);
        }
        CUDA_CHECK(hipEventRecord(scratch->xdone[i], streams[i]));
    }

    // phase 2a: all-gather -- rank i ships its reduced chunk i to every peer.  tmp2 is a SEPARATE region from tmp1, so
    // this needs no wait on the peers' phase-1b adds: the only dependency is the peer's previous phase-2b read
    // (`xout[p]`, also from the previous call).  That removes a full barrier between the two phases.
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        for (int p = 0; p < n; ++p) {
            if (p != i) {
                CUDA_CHECK(hipStreamWaitEvent(streams[i], scratch->xout[p], 0));
            }
        }
        for (int p = 0; p < n; ++p) {
            if (p == i) {
                continue;
            }
            CUDA_CHECK(hipMemcpyPeerAsync((char *) scratch->tmp2[p] + (size_t) i * chunk_max * esz,
                                          ggml_cuda_get_physical_device(devices[p]),
                                          (char *) scratch->stage[i] + (size_t) off[i] * esz,
                                          ggml_cuda_get_physical_device(devices[i]),
                                          (size_t) (off[i + 1] - off[i]) * esz, streams[i]));
        }
        CUDA_CHECK(hipEventRecord(scratch->xrecv[i], streams[i]));
    }

    // phase 2b: the own reduced chunk from the staging, every other chunk from tmp2, widened to F32
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        for (int c = 0; c < n; ++c) {
            if (c != i) {
                CUDA_CHECK(hipStreamWaitEvent(streams[i], scratch->xrecv[c], 0));
            }
        }
        ggml_cuda_ar_bf16_to_f32_launch((char *) scratch->stage[i] + (size_t) off[i] * esz,
                                        (char *) ptrs[i] + (size_t) off[i] * sizeof(float),
                                        off[i + 1] - off[i], streams[i]);
        for (int c = 0; c < n; ++c) {
            if (c == i) {
                continue;
            }
            ggml_cuda_ar_bf16_to_f32_launch((char *) scratch->tmp2[i] + (size_t) c * chunk_max * esz,
                                            (char *) ptrs[i] + (size_t) off[c] * sizeof(float),
                                            off[c + 1] - off[c], streams[i]);
        }
        CUDA_CHECK(hipEventRecord(scratch->xout[i], streams[i]));
    }

    return true;
}


// ---------------------------------------------------------------------------
// The 8-bit copy-engine wire (`GGML_CUDA_ALLREDUCE=q8ce`, TODO #495).  Same two forms as the bf16 copy-engine
// entries above, with q8_0 blocks of Hadamard-rotated values on the wire.  ONE implementation with TWO callers:
// the delivery's comm layer (which keeps its own scratch and budget) and the collective module.  The kernels live
// in `allreduce-q8.cuh` so neither caller carries a private copy.
// ---------------------------------------------------------------------------

size_t ggml_cuda_ar_ce_q8_min_bytes(int64_t n_ranks) {
    const int64_t min_elems = n_ranks >= 4 ? 262144 : 131072;
    return (size_t) min_elems * sizeof(float);
}

bool ggml_cuda_ar_ce_q8_single_applies(int64_t n_ranks, int64_t ne, ggml_type type, size_t copy_threshold) {
    return n_ranks == 2 && type == GGML_TYPE_F32 && ne > 0 && ne % QK8_0 == 0 &&
           n_ranks - 1 <= GGML_CUDA_CE_Q8_RANKS &&
           (size_t) ne * sizeof(float) >= copy_threshold && ggml_cuda_ar_ce_single();
}

bool ggml_cuda_ar_ce_q8_single_raw(
        const int *                     devices,
        const cudaStream_t *            streams,
        void **                         ptrs,
        int64_t                         ne,
        ggml_type                       type,
        const bool *                    compute_flags,
        const ggml_cuda_ar_ce_scratch * scratch) {
    GGML_ASSERT(scratch != nullptr);
    if (!ggml_cuda_ar_ce_q8_single_applies(2, ne, type, 0)) {
        return false;
    }
    GGML_ASSERT(devices != nullptr && streams != nullptr && ptrs != nullptr && compute_flags != nullptr);
    for (int i = 0; i < 2; ++i) {
        GGML_ASSERT(scratch->stage[i] != nullptr && scratch->recv[i] != nullptr &&
                    scratch->send[i] != nullptr && scratch->done[i] != nullptr);
        GGML_ASSERT(ptrs[i] != nullptr && streams[i] != nullptr);
    }

    static const bool logged = [] {
        GGML_LOG_INFO("all-reduce: q8ce 2-rank single-exchange arm -- ONE peer transfer and ONE "
                      "q8_0 quantization per element (GGML_CUDA_AR_CE_SINGLE=0 restores 2-phase RS+AG)\n");
        return true;
    }();
    (void) logged;

    const int64_t nblk_q8   = ne / QK8_0;
    const size_t  nbytes_q8 = (size_t) nblk_q8 * sizeof(block_q8_0);

    // phase 0: rotate & quantize each rank's full contribution once
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(devices[i]);
        cudaStream_t s = streams[i];
        if (compute_flags[i]) {
            ggml_cuda_ce_q8_quant<<<ggml_cuda_ce_q8_grid(nblk_q8), 256, 0, s>>>(
                (const float *) ptrs[i], (block_q8_0 *) scratch->stage[i], nblk_q8);
            CUDA_CHECK(hipGetLastError());
        } else {
            CUDA_CHECK(hipMemsetAsync(scratch->stage[i], 0, nbytes_q8, s));
        }
    }
    // phase 1: ONE peer exchange of the full q8_0 payload
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(devices[i]);
        cudaStream_t s = streams[i];
        CUDA_CHECK(hipStreamWaitEvent(s, scratch->done[peer], 0));
        CUDA_CHECK(hipMemcpyPeerAsync(scratch->recv[peer], ggml_cuda_get_physical_device(devices[peer]),
                                      scratch->stage[i], ggml_cuda_get_physical_device(devices[i]),
                                      nbytes_q8, s));
        CUDA_CHECK(hipEventRecord(scratch->send[i], s));
    }
    // phase 2: both ranks dequantize own + peer, sum in fp32 (commutative -> bit-identical), and
    // inverse-Hadamard straight into the output tensor
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(devices[i]);
        cudaStream_t s = streams[i];
        CUDA_CHECK(hipStreamWaitEvent(s, scratch->send[peer], 0));
        ggml_cuda_ce_q8_single_add_dequant<<<ggml_cuda_ce_q8_grid(nblk_q8), 256, 0, s>>>(
            (const block_q8_0 *) scratch->stage[i], (const block_q8_0 *) scratch->recv[i],
            (float *) ptrs[i], nblk_q8);
        CUDA_CHECK(hipGetLastError());
        CUDA_CHECK(hipEventRecord(scratch->done[i], s));
    }
    return true;
}

bool ggml_cuda_ar_ce_q8_multi_applies(int64_t n_ranks, int64_t ne, ggml_type type, size_t copy_threshold) {
    return n_ranks >= 2 && n_ranks <= GGML_CUDA_MAX_DEVICES && type == GGML_TYPE_F32 && ne > 0 &&
           ne % QK8_0 == 0 && n_ranks - 1 <= GGML_CUDA_CE_Q8_RANKS &&
           (size_t) ne * sizeof(float) >= copy_threshold;
}

bool ggml_cuda_ar_ce_q8_multi_raw(
        const int *                     devices,
        const cudaStream_t *            streams,
        void **                         ptrs,
        int64_t                         ne,
        ggml_type                       type,
        const bool *                    compute_flags,
        int                             n_ranks,
        const ggml_cuda_ar_ce_scratch * scratch,
        size_t                          tmp_bytes) {
    GGML_ASSERT(scratch != nullptr);
    if (!ggml_cuda_ar_ce_q8_multi_applies(n_ranks, ne, type, 0)) {
        return false;
    }
    GGML_ASSERT(devices != nullptr && streams != nullptr && ptrs != nullptr && compute_flags != nullptr);
    const int n = n_ranks;
    const int64_t nblk_q8 = ne / QK8_0;
    const int64_t blk_max = (nblk_q8 + n - 1) / n;
    const size_t  qbytes  = sizeof(block_q8_0);
    if (tmp_bytes < (size_t) n * (size_t) blk_max * qbytes) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        GGML_ASSERT(scratch->stage[i] != nullptr && scratch->tmp1[i] != nullptr && scratch->tmp2[i] != nullptr &&
                    scratch->xsend[i] != nullptr && scratch->xdone[i] != nullptr &&
                    scratch->xrecv[i] != nullptr && scratch->xout[i] != nullptr);
        GGML_ASSERT(ptrs[i] != nullptr && streams[i] != nullptr);
    }

    static const bool logged = [] {
        GGML_LOG_INFO("all-reduce: q8ce N-rank arm -- q8_0 blocks of Hadamard-rotated values, reduce-scatter then "
                      "all-gather\n");
        return true;
    }();
    (void) logged;

    const int64_t rem = nblk_q8 % n;
    int64_t qblk[GGML_CUDA_MAX_DEVICES] = {};   // q8_0 blocks in chunk c
    size_t  qoff[GGML_CUDA_MAX_DEVICES] = {};   // byte offset of chunk c inside a staged buffer
    int64_t qele[GGML_CUDA_MAX_DEVICES] = {};   // element offset of chunk c inside the tensor
    {
        int64_t acc = 0;
        for (int c = 0; c < n; ++c) {
            qblk[c] = nblk_q8 / n + (c < rem ? 1 : 0);
            qoff[c] = (size_t) acc * qbytes;
            qele[c] = acc * QK8_0;
            acc += qblk[c];
        }
        GGML_ASSERT(acc == nblk_q8);
    }
    auto treg = [&](int sender) -> size_t { return (size_t) sender * (size_t) blk_max * qbytes; };

    // phase 0: quantize each rank's whole contribution
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        cudaStream_t s = streams[i];
        if (compute_flags[i]) {
            ggml_cuda_ce_q8_quant<<<ggml_cuda_ce_q8_grid(nblk_q8), 256, 0, s>>>(
                (const float *) ptrs[i], (block_q8_0 *) scratch->stage[i], nblk_q8);
            CUDA_CHECK(hipGetLastError());
        } else {
            CUDA_CHECK(hipMemsetAsync(scratch->stage[i], 0, (size_t) nblk_q8 * qbytes, s));
        }
    }

    // phase 1a: rank i ships its q8 chunk c to rank c
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        cudaStream_t s = streams[i];
        for (int c = 0; c < n; ++c) {
            if (c != i) {
                CUDA_CHECK(hipStreamWaitEvent(s, scratch->xdone[c], 0));
            }
        }
        for (int c = 0; c < n; ++c) {
            if (c == i) {
                continue;
            }
            CUDA_CHECK(hipMemcpyPeerAsync((char *) scratch->tmp1[c] + treg(i),
                                          ggml_cuda_get_physical_device(devices[c]),
                                          (char *) scratch->stage[i] + qoff[c],
                                          ggml_cuda_get_physical_device(devices[i]),
                                          (size_t) qblk[c] * qbytes, s));
        }
        CUDA_CHECK(hipEventRecord(scratch->xsend[i], s));
    }

    // phase 1b: own fp32 chunk + every peer's dequantized slice -> the reduced q8 chunk
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        cudaStream_t s = streams[i];
        for (int c = 0; c < n; ++c) {
            if (c != i) {
                CUDA_CHECK(hipStreamWaitEvent(s, scratch->xsend[c], 0));
            }
        }
        ggml_cuda_ce_q8_peers peers;
        int npeers = 0;
        for (int p = 0; p < n; ++p) {
            if (p == i) {
                continue;
            }
            GGML_ASSERT(npeers < GGML_CUDA_CE_Q8_RANKS);
            peers.p[npeers++] = (const block_q8_0 *) ((const char *) scratch->tmp1[i] + treg(p));
        }
        const float * own = compute_flags[i] ? (const float *) ptrs[i] + qele[i] : nullptr;
        ggml_cuda_ce_q8_sum_requant<<<ggml_cuda_ce_q8_grid(qblk[i]), 256, 0, s>>>(
            own, peers, npeers, (block_q8_0 *) ((char *) scratch->stage[i] + qoff[i]), qblk[i]);
        CUDA_CHECK(hipGetLastError());
        CUDA_CHECK(hipEventRecord(scratch->xdone[i], s));
    }

    // phase 2a: all-gather -- rank i ships its reduced q8 chunk to every peer
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        cudaStream_t s = streams[i];
        for (int c = 0; c < n; ++c) {
            if (c != i) {
                CUDA_CHECK(hipStreamWaitEvent(s, scratch->xout[c], 0));
            }
        }
        for (int p = 0; p < n; ++p) {
            if (p == i) {
                continue;
            }
            CUDA_CHECK(hipMemcpyPeerAsync((char *) scratch->tmp2[p] + treg(i),
                                          ggml_cuda_get_physical_device(devices[p]),
                                          (char *) scratch->stage[i] + qoff[i],
                                          ggml_cuda_get_physical_device(devices[i]),
                                          (size_t) qblk[i] * qbytes, s));
        }
        CUDA_CHECK(hipEventRecord(scratch->xrecv[i], s));
    }

    // phase 2b: dequantize the own reduced chunk AND every peer's, so all ranks hold identical values
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        cudaStream_t s = streams[i];
        for (int c = 0; c < n; ++c) {
            if (c != i) {
                CUDA_CHECK(hipStreamWaitEvent(s, scratch->xrecv[c], 0));
            }
        }
        ggml_cuda_ce_q8_dequant<<<ggml_cuda_ce_q8_grid(qblk[i]), 256, 0, s>>>(
            (const block_q8_0 *) ((char *) scratch->stage[i] + qoff[i]),
            (float *) ptrs[i] + qele[i], qblk[i]);
        CUDA_CHECK(hipGetLastError());
        for (int p = 0; p < n; ++p) {
            if (p == i) {
                continue;
            }
            ggml_cuda_ce_q8_dequant<<<ggml_cuda_ce_q8_grid(qblk[p]), 256, 0, s>>>(
                (const block_q8_0 *) ((const char *) scratch->tmp2[i] + treg(p)),
                (float *) ptrs[i] + qele[p], qblk[p]);
            CUDA_CHECK(hipGetLastError());
        }
        CUDA_CHECK(hipEventRecord(scratch->xout[i], s));
    }
    return true;
}

// ---------------------------------------------------------------------------
// The SEQUENCE-PARALLEL slice collectives (LLAMA_SEQPAR), TODO #464.  Same reasoning as the single-exchange form
// above: they lived in `ggml-cuda.cu` as arms of ONE per-arch library, so a split that spans libraries could not
// reach them and the meta backend fell back to "all-reduce + local slice" (reduce-scatter) and to generic
// per-device copies (the token-axis all-gather).  On a fully-resident Qwen4-35B-A3B Q8_0 that fallback is 16 % of
// prefill -- one library 7041.56 t/s at pp2048, a mixed pair 5064.42 -- because each generic gather is a scheduler
// split with a cross-library copy (161 subgraphs against one copy-engine call per slice in one library).
//
// They are raw-pointer entries for the reason the all-reduce entries are: the caller hands its own rank devices, its
// own launch streams, its own scratch and the BYTE SIZE of its gather region (a caller that never serves the gather
// passes 0 and the form declines; nothing is enqueued then).
//
// The protocols are the delivery's, unchanged, and they are worth stating because they are what makes the two forms
// interleave with the all-reduce in any order:
//   reduce-scatter : stage (own partial as bf16) + recv (the peer's token slice) + send/done -- the 2-rank
//                    single-exchange all-reduce minus the half of the data the receiver does not keep;
//   all-gather     : stage (one chunk of the own slice) + gather (the (n-1) peer chunks of one round) + gsend/gdone.
// Neither ever writes into another device's compute buffer: a peer copy lands in the RECEIVER's scratch and the
// receiver's own stream copies it into place, so the meta allocator's reuse of a destination is ordered on that
// device's stream like any other kernel.
// ---------------------------------------------------------------------------

static __global__ void ggml_cuda_ar_bf16_to_f32_kernel(const nv_bfloat16 * __restrict__ x, float * __restrict__ y,
                                                       long n) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) {
        y[i] = __bfloat162float(x[i]);
    }
}

void ggml_cuda_ar_bf16_to_f32_launch(const void * src, void * out, int64_t ne, cudaStream_t stream) {
    if (ne <= 0) {
        return;
    }
    ggml_cuda_ar_bf16_to_f32_kernel<<<256, 256, 0, stream>>>((const nv_bfloat16 *) src, (float *) out, (long) ne);
    CUDA_CHECK(hipGetLastError());
}

bool ggml_cuda_ar_ce_reduce_scatter_raw(
        const int *                     devices,
        const cudaStream_t *            streams,
        void * const *                  src,
        void * const *                  dst,
        const int64_t *                 off,
        const int64_t *                 dst_ne,
        int64_t                         ne,
        const bool *                    compute_flags,
        const ggml_cuda_ar_ce_scratch * scratch) {
    GGML_ASSERT(scratch != nullptr);
    if (!ggml_cuda_ar_ce_single_applies(2, ne, GGML_TYPE_F32, 0)) {
        return false;
    }
    GGML_ASSERT(devices != nullptr && streams != nullptr && src != nullptr && dst != nullptr && off != nullptr &&
                dst_ne != nullptr && compute_flags != nullptr);
    for (int i = 0; i < 2; ++i) {
        GGML_ASSERT(scratch->stage[i] != nullptr && scratch->recv[i] != nullptr &&
                    scratch->send[i] != nullptr && scratch->done[i] != nullptr);
        GGML_ASSERT(src[i] != nullptr && dst[i] != nullptr && streams[i] != nullptr);
        GGML_ASSERT(off[i] >= 0 && off[i] + dst_ne[i] <= ne);
    }
    if (ne == 0) {
        return true;
    }
    static const bool logged = [] {
        GGML_LOG_INFO("sequence-parallel reduce-scatter: served by the copy engine (ONE exchange per rank, the "
                      "same rounding as the all-reduce); the meta backend all-reduces and slices otherwise\n");
        return true;
    }();
    (void) logged;

    const size_t esz = sizeof(nv_bfloat16);
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);

    // phase 0: stage the whole partial as bf16, exactly as the all-reduce does (an inactive rank stages zeros)
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(devices[i]);
        if (compute_flags[i]) {
            to_bf16(src[i], (nv_bfloat16 *) scratch->stage[i], ne, streams[i]);
            CUDA_CHECK(hipGetLastError());
        } else {
            CUDA_CHECK(hipMemsetAsync(scratch->stage[i], 0, (size_t) ne * esz, streams[i]));
        }
    }
    // phase 1: rank i ships the PEER's token slice of its partial into the peer's recv[p], guarded by the peer's
    // previous read of it (done[p], the all-reduce's own cross-call guard)
    for (int i = 0; i < 2; ++i) {
        const int p = 1 - i;
        ggml_cuda_set_device(devices[i]);
        CUDA_CHECK(hipStreamWaitEvent(streams[i], scratch->done[p], 0));
        CUDA_CHECK(hipMemcpyPeerAsync(scratch->recv[p], ggml_cuda_get_physical_device(devices[p]),
                                      (char *) scratch->stage[i] + (size_t) off[p] * esz,
                                      ggml_cuda_get_physical_device(devices[i]),
                                      (size_t) dst_ne[p] * esz, streams[i]));
        CUDA_CHECK(hipEventRecord(scratch->send[i], streams[i]));
    }
    // phase 2: own slice + the peer's slice -> this rank's output, own operand first like the all-reduce
    for (int i = 0; i < 2; ++i) {
        const int p = 1 - i;
        ggml_cuda_set_device(devices[i]);
        CUDA_CHECK(hipStreamWaitEvent(streams[i], scratch->send[p], 0));
        ggml_cuda_ce_add_bf16_to_f32_launch((const char *) scratch->stage[i] + (size_t) off[i] * esz,
                                            scratch->recv[i], dst[i], dst_ne[i], streams[i]);
        CUDA_CHECK(hipEventRecord(scratch->done[i], streams[i]));
    }
    return true;
}

// The bf16-wire gather: per round, rank i converts one chunk of its slice to bf16 in its own stage, ships that chunk
// into every peer's gather area for it, and widens its own copy into place; the receivers widen the peer chunks from
// their gather area into place.  Every rank -- own slice included -- stores f32(bf16(x)), which is the value the
// GEMMs' own src1 rounding gives.
static bool ggml_cuda_ar_ce_all_gather_bf16(
        const int *                     devices,
        const cudaStream_t *            streams,
        void * const *                  src,
        const int64_t *                 src_ne,
        void * const *                  dst,
        const int64_t *                 off,
        int64_t                         ne,
        int                             n,
        size_t                          gather_bytes,
        const ggml_cuda_ar_ce_scratch * scratch) {
    const size_t esz = sizeof(nv_bfloat16);
    int64_t n_max = 0;
    for (int i = 0; i < n; ++i) {
        n_max = std::max<int64_t>(n_max, src_ne[i]);
    }
    static const int64_t chunk_cap = [] {
        const char * e = getenv("GGML_SEQPAR_GATHER_CHUNK");
        return e != nullptr ? (int64_t) atoll(e) : (int64_t) 0;
    }();
    int64_t chunk = (int64_t) (gather_bytes / ((size_t) (n - 1) * esz));
    if (chunk_cap > 0) {
        chunk = std::min(chunk, chunk_cap);
    }
    GGML_ASSERT(chunk > 0);
    const size_t region = (size_t) chunk * esz;
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    auto stage = [&](int i) -> char * { return (char *) scratch->stage[i]; };
    auto gr    = [&](int i) -> char * { return (char *) scratch->gather[i]; };
    auto slot  = [&](int s, int d) -> size_t { return (size_t) (s < d ? s : s - 1) * region; };

    for (int64_t c0 = 0; c0 < n_max; c0 += chunk) {
        for (int i = 0; i < n; ++i) {
            ggml_cuda_set_device(devices[i]);
            cudaStream_t s = streams[i];
            const int64_t w = std::min<int64_t>(chunk, src_ne[i] - c0);
            if (w > 0) {
                to_bf16((const float *) src[i] + c0, (nv_bfloat16 *) stage(i), w, s);
                CUDA_CHECK(hipGetLastError());
            }
            for (int p = 0; p < n; ++p) {
                if (p != i) {
                    CUDA_CHECK(hipStreamWaitEvent(s, scratch->gdone[p], 0));
                }
            }
            for (int p = 0; p < n && w > 0; ++p) {
                if (p == i) {
                    continue;
                }
                CUDA_CHECK(hipMemcpyPeerAsync(gr(p) + slot(i, p), ggml_cuda_get_physical_device(devices[p]),
                                              stage(i), ggml_cuda_get_physical_device(devices[i]),
                                              (size_t) w * esz, s));
            }
            CUDA_CHECK(hipEventRecord(scratch->gsend[i], s));
            if (w > 0) {
                // own slice: the same fp32(bf16(x)) the peers store (src and dst are distinct allocations)
                ggml_cuda_ar_bf16_to_f32_launch(stage(i), (char *) dst[i] + (size_t) (off[i] + c0) * sizeof(float),
                                                w, s);
            }
        }
        for (int d = 0; d < n; ++d) {
            ggml_cuda_set_device(devices[d]);
            cudaStream_t s = streams[d];
            for (int p = 0; p < n; ++p) {
                if (p != d) {
                    CUDA_CHECK(hipStreamWaitEvent(s, scratch->gsend[p], 0));
                }
            }
            for (int p = 0; p < n; ++p) {
                const int64_t w = std::min<int64_t>(chunk, src_ne[p] - c0);
                if (p == d || w <= 0) {
                    continue;
                }
                ggml_cuda_ar_bf16_to_f32_launch(gr(d) + slot(p, d),
                                                (char *) dst[d] + (size_t) (off[p] + c0) * sizeof(float), w, s);
            }
            CUDA_CHECK(hipEventRecord(scratch->gdone[d], s));
        }
    }
    return true;
}

// Direct-write token-axis ALL_GATHER (F32): each rank writes its slice into every peer's destination slice
// directly, on the compute streams, with no receive scratch and no receiver copy.  `gfree[i]` is recorded on rank
// i's stream when its destination is safe to overwrite; every sender waits it before writing into rank i's
// destination.  `gready[i]` is recorded on rank i's stream when its writes are done; every receiver waits the
// peers' `gready` before the destination is consumed.  Same bytes, same destination offsets as the buffer form.
bool ggml_cuda_ar_ce_all_gather_direct_raw(
        const int *                     devices,
        const cudaStream_t *            streams,
        int                             n_ranks,
        void * const *                  src,
        const int64_t *                 src_ne,
        void * const *                  dst,
        const int64_t *                 off,
        int64_t                         ne,
        ggml_type                       type,
        cudaEvent_t *                   gfree,
        cudaEvent_t *                   gready) {
    if (devices == nullptr || streams == nullptr || src == nullptr || src_ne == nullptr || dst == nullptr ||
            off == nullptr || gfree == nullptr || gready == nullptr || ne <= 0) {
        return false;
    }
    const int n = n_ranks;
    if (n < 2 || n > GGML_CUDA_MAX_DEVICES || ggml_blck_size(type) != 1) {
        return false;
    }
    const size_t esz = ggml_type_size(type);
    for (int i = 0; i < n; ++i) {
        GGML_ASSERT(src[i] != nullptr && dst[i] != nullptr && streams[i] != nullptr &&
                    gfree[i] != nullptr && gready[i] != nullptr);
        GGML_ASSERT(off[i] >= 0 && off[i] + src_ne[i] <= ne);
    }
    // phase 0: publish each rank's destination as free to overwrite (ordered after its producer/consumer work)
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        CUDA_CHECK(hipEventRecord(gfree[i], streams[i]));
    }
    // phase 1: each rank writes its own slice to its own destination and to every peer's destination
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        cudaStream_t s = streams[i];
        if (src_ne[i] <= 0) {
            CUDA_CHECK(hipEventRecord(gready[i], s));
            continue;
        }
        for (int p = 0; p < n; ++p) {
            if (p != i) {
                CUDA_CHECK(hipStreamWaitEvent(s, gfree[p], 0));
            }
        }
        CUDA_CHECK(hipMemcpyAsync((char *) dst[i] + (size_t) off[i] * esz, src[i],
                                  (size_t) src_ne[i] * esz, hipMemcpyDeviceToDevice, s));
        for (int p = 0; p < n; ++p) {
            if (p == i) {
                continue;
            }
            CUDA_CHECK(hipMemcpyPeerAsync((char *) dst[p] + (size_t) off[i] * esz,
                                          ggml_cuda_get_physical_device(devices[p]),
                                          src[i], ggml_cuda_get_physical_device(devices[i]),
                                          (size_t) src_ne[i] * esz, s));
        }
        CUDA_CHECK(hipEventRecord(gready[i], s));
    }
    // phase 2: each destination waits for every peer's writes (its own slice copy is already ordered on its stream)
    for (int d = 0; d < n; ++d) {
        ggml_cuda_set_device(devices[d]);
        cudaStream_t s = streams[d];
        for (int p = 0; p < n; ++p) {
            if (p != d) {
                CUDA_CHECK(hipStreamWaitEvent(s, gready[p], 0));
            }
        }
    }
    return true;
}

bool ggml_cuda_ar_ce_all_gather_raw(
        const int *                     devices,
        const cudaStream_t *            streams,
        int                             n_ranks,
        void * const *                  src,
        const int64_t *                 src_ne,
        void * const *                  dst,
        const int64_t *                 off,
        int64_t                         ne,
        ggml_type                       type,
        int                             wire,
        size_t                          gather_bytes,
        const ggml_cuda_ar_ce_scratch * scratch) {
    GGML_ASSERT(scratch != nullptr);
    if (devices == nullptr || streams == nullptr || src == nullptr || src_ne == nullptr || dst == nullptr ||
            off == nullptr || ne <= 0) {
        return false;
    }
    const int n = n_ranks;
    if (n < 2 || n > GGML_CUDA_MAX_DEVICES || gather_bytes < sizeof(nv_bfloat16)) {
        return false;
    }
    static const bool ce_gather = [] {
        const char * e = getenv("GGML_SEQPAR_CE_GATHER");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!ce_gather) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        GGML_ASSERT(scratch->stage[i] != nullptr && scratch->gather[i] != nullptr &&
                    scratch->gsend[i] != nullptr && scratch->gdone[i] != nullptr);
        GGML_ASSERT(src[i] != nullptr && dst[i] != nullptr && streams[i] != nullptr);
        GGML_ASSERT(off[i] >= 0 && off[i] + src_ne[i] <= ne);
    }
    static const bool logged = [] {
        GGML_LOG_INFO("sequence-parallel all_gather: served by the comm backend's copy engine (chunked through the "
                      "receive region); the meta backend copies per (source, destination) pair otherwise\n");
        return true;
    }();
    (void) logged;

    if (wire == 1) {
        GGML_ASSERT(type == GGML_TYPE_F32);
        // GGML_SEQPAR_GATHER_ROUND=1 (control): F32 wire, then the same rounding in place -- the same values, no
        // link saving.
        static const bool round_only = [] {
            const char * e = getenv("GGML_SEQPAR_GATHER_ROUND");
            return e != nullptr && atoi(e) != 0;
        }();
        if (!round_only) {
            return ggml_cuda_ar_ce_all_gather_bf16(devices, streams, src, src_ne, dst, off, ne, n, gather_bytes, scratch);
        }
    }

    // The verbatim gather: own slice copied locally, every peer's slice through the receive region in rounds.
    const size_t  esz = ggml_type_size(type);
    int64_t n_max = 0;
    for (int i = 0; i < n; ++i) {
        n_max = std::max<int64_t>(n_max, src_ne[i]);
    }
    if (n_max == 0) {
        return true;
    }
    int64_t chunk = (int64_t) (gather_bytes / ((size_t) (n - 1) * esz));
    GGML_ASSERT(chunk > 0);
    const size_t region = (size_t) chunk * esz;
    auto gr   = [&](int i) -> char * { return (char *) scratch->gather[i]; };
    auto slot = [&](int s, int d) -> size_t { return (size_t) (s < d ? s : s - 1) * region; };

    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        if (src_ne[i] > 0) {
            CUDA_CHECK(hipMemcpyAsync((char *) dst[i] + (size_t) off[i] * esz, src[i], (size_t) src_ne[i] * esz,
                                      hipMemcpyDeviceToDevice, streams[i]));
        }
    }
    for (int64_t c0 = 0; c0 < n_max; c0 += chunk) {
        for (int i = 0; i < n; ++i) {
            ggml_cuda_set_device(devices[i]);
            cudaStream_t s = streams[i];
            for (int p = 0; p < n; ++p) {
                if (p != i) {
                    CUDA_CHECK(hipStreamWaitEvent(s, scratch->gdone[p], 0));
                }
            }
            const int64_t w = std::min<int64_t>(chunk, src_ne[i] - c0);
            for (int p = 0; p < n && w > 0; ++p) {
                if (p == i) {
                    continue;
                }
                CUDA_CHECK(hipMemcpyPeerAsync(gr(p) + slot(i, p), ggml_cuda_get_physical_device(devices[p]),
                                              (const char *) src[i] + (size_t) c0 * esz,
                                              ggml_cuda_get_physical_device(devices[i]), (size_t) w * esz, s));
            }
            CUDA_CHECK(hipEventRecord(scratch->gsend[i], s));
        }
        for (int d = 0; d < n; ++d) {
            ggml_cuda_set_device(devices[d]);
            cudaStream_t s = streams[d];
            for (int p = 0; p < n; ++p) {
                if (p != d) {
                    CUDA_CHECK(hipStreamWaitEvent(s, scratch->gsend[p], 0));
                }
            }
            for (int p = 0; p < n; ++p) {
                const int64_t w = std::min<int64_t>(chunk, src_ne[p] - c0);
                if (p == d || w <= 0) {
                    continue;
                }
                CUDA_CHECK(hipMemcpyAsync((char *) dst[d] + (size_t) (off[p] + c0) * esz, gr(d) + slot(p, d),
                                          (size_t) w * esz, hipMemcpyDeviceToDevice, s));
            }
            CUDA_CHECK(hipEventRecord(scratch->gdone[d], s));
        }
    }
    if (wire == 1) {
        // round_only control: fp32(bf16(x)) in place, through the own stage, rounded like the wire path
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        const int64_t rc = (int64_t) (gather_bytes / sizeof(nv_bfloat16));
        for (int i = 0; i < n; ++i) {
            ggml_cuda_set_device(devices[i]);
            cudaStream_t s = streams[i];
            for (int64_t c0 = 0; c0 < ne; c0 += rc) {
                const int64_t w = std::min<int64_t>(rc, ne - c0);
                to_bf16((const float *) dst[i] + c0, (nv_bfloat16 *) scratch->stage[i], w, s);
                ggml_cuda_ar_bf16_to_f32_launch(scratch->stage[i], (float *) dst[i] + c0, w, s);
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// The delivery's entry points.  They keep the signatures this tree has always used, derive from the caller's
// tensors and its ranks' backend contexts exactly what the core needs, and hand over.  That is what keeps the
// delivery's own path unchanged: same stream per rank, same pool per rank, same flags -- and it is why the
// module and the delivery can never drift apart in the arithmetic.
//
// The COLLECTIVE MODULE (libggml-multi-ar.so) compiles this same file with `GGML_MULTI_AR_NO_BACKEND_ENTRY`, so
// it carries the core and none of these: it has no `ggml_backend_t` to take and no backend pool to ask, and it
// must not leave a reference to either behind (a module that borrows them is the coupling it exists to remove).
// ---------------------------------------------------------------------------
void ggml_cuda_ar_set_compute_streams(ggml_cuda_ar_pipeline * p, const cudaStream_t * compute) {
    GGML_ASSERT(p != nullptr);
    for (int i = 0; i < p->n_devices; ++i) {
        p->compute[i] = compute[i] != nullptr ? compute[i] : p->streams[i];
    }
}

cudaStream_t ggml_cuda_ar_stream(const ggml_cuda_ar_pipeline * p, int rank) {
    GGML_ASSERT(p != nullptr && rank >= 0 && rank < p->n_devices);
    return p->streams[rank];
}

size_t ggml_cuda_ar_copy_threshold(const ggml_cuda_ar_pipeline * p) {
    GGML_ASSERT(p != nullptr);
    return p->copy_threshold;
}

#if !defined(GGML_MULTI_AR_NO_BACKEND_ENTRY)
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {
    return ggml_cuda_ar_pipeline_init_raw(devices, n_devices, nullptr, nullptr, 0);
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr && backends != nullptr && tensors != nullptr);

    void * ptrs [GGML_CUDA_MAX_DEVICES] = {};
    bool   flags[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < p->n_devices; ++i) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
        p->compute[i] = cuda_ctx->stream();
        p->pools[i]   = &cuda_ctx->pool();
        ptrs [i] = tensors[i]->data;
        flags[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }
    return ggml_cuda_ar_allreduce_raw(p, ptrs, ggml_nelements(tensors[0]), tensors[0]->type, flags);
}
#endif // !defined(GGML_MULTI_AR_NO_BACKEND_ENTRY)

#endif // defined(GGML_USE_HIP)

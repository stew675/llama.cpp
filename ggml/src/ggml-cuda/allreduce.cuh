#pragma once
#include "common-context.cuh"

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// The same, for a caller that owns the ranks itself -- the standalone collective module (libggml-multi-ar.so).
// `compute[i]` is the HIP stream rank i's kernels are launched on and `pools[i]` is the allocator its staging
// comes from; either may be null, and then the pipeline's own stream (for `compute`) is used.  `devices[]` holds
// runtime ORDINALS here, not backend table positions: the module has no backend table to index.
// `flags` carries the pipeline's own transport choices, which a caller that is not the backend may want different:
//   GGML_CUDA_AR_INIT_P2P_LARGE -- the copy-engine path pulls the peer's contribution straight into device
//   scratch with a peer copy (one PCIe crossing instead of two).  Measured at 2 x R9700 / 9B Q8_0 / pp512:
//   4877 t/s host-bounced against 5887 peer-pulled, on the collective module's own allocator.  It is a default
//   per CALLER, not a change to the delivery: the backend's own entry passes 0, so nothing about its numbers
//   moves, and `GGML_CUDA_AR_P2P_LARGE` still overrides in both directions.
#define GGML_CUDA_AR_INIT_P2P_LARGE (1u << 0)

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init_raw(
    const int * devices, size_t n_devices,
    const cudaStream_t * compute, ggml_cuda_pool ** pools, uint32_t flags);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

// The core the two entries above funnel into: an in-place sum over one device pointer per rank.  It takes the
// element count, the type and the per-rank COMPUTE flag, reads no backend state and launches on the pipeline's
// own per-rank stream/allocator, which is what lets one compiled copy serve every rank of a split that spans
// per-arch libraries.
bool ggml_cuda_ar_allreduce_raw(
    ggml_cuda_ar_pipeline * pipeline,
    void                  ** ptrs,
    int64_t                 ne,
    ggml_type               type,
    const bool            * compute_flags);

// Re-point every rank's launch stream for the following calls.  A rank's compute stream can move between calls
// (the backend rotates `curr_stream_no`), and a caller that launches the collective itself has to follow it.
void ggml_cuda_ar_set_compute_streams(ggml_cuda_ar_pipeline * pipeline, const cudaStream_t * compute);

// The pipeline's own per-rank launch stream (what a rank gets when its caller passes no stream) and its
// large-tensor boundary.  A caller that selects a form itself -- the collective module does -- has to match both,
// or it would stage a decode-sized tensor through the copy engine.
cudaStream_t ggml_cuda_ar_stream(const ggml_cuda_ar_pipeline * pipeline, int rank);
size_t       ggml_cuda_ar_copy_threshold(const ggml_cuda_ar_pipeline * pipeline);

// ---------------------------------------------------------------------------
// The 2-rank copy-engine SINGLE-EXCHANGE form (TODO #461).  This is the delivery's `ce` large-tensor arm -- stage
// each rank's contribution as bf16, ship the whole partial to the peer ONCE, and finish with one
// `add_bf16_to_f32` into the output -- as ONE implementation with TWO callers: the delivery's comm layer (which
// reaches it from `ggml-cuda.cu`) and the cross-architecture collective module (`libggml-multi-ar.so`), which could
// not use it at all while it lived in a per-arch library's `ggml-cuda.cu`.
//
// It is a RAW-POINTER entry in the `ggml_cuda_ar_allreduce_raw` sense: rank devices, rank launch streams, one
// device pointer per rank, an element count, a type and the per-rank COMPUTE flag.  It reads no backend state, so
// one compiled copy serves every rank of a split that spans libraries.  The SCRATCH is the caller's, because the two
// callers account for it differently (the delivery keeps its copy-engine scratch and its
// `GGML_CUDA_AR_CE_SCRATCH_MIB` budget; the module grows its own) -- the algorithm is shared, the memory policy is
// not.
//
// `type` must be F32 (the arm converts to bf16 and writes fp32).  Returns false when the form does not apply or
// its switch (`GGML_CUDA_AR_CE_SINGLE=0`) is off, and then the caller serves the call its own way; nothing has
// been enqueued in that case.
struct ggml_cuda_ar_ce_scratch {
    void *      stage[GGML_CUDA_MAX_DEVICES];   // bf16, `ne` elements: rank i's staged partial
    void *      recv [GGML_CUDA_MAX_DEVICES];   // bf16, `ne` elements: the peer's partial, as rank i receives it
    cudaEvent_t send [GGML_CUDA_MAX_DEVICES];   // rank i's peer copy is enqueued (the peer waits on it)
    cudaEvent_t done [GGML_CUDA_MAX_DEVICES];   // rank i has finished reading recv[i] (the cross-call reuse guard)
    // The token-axis ALL-GATHER's receive area and its own event pair.  A separate region and separate events, not
    // the two above: the all-gather and the reduce-scatter interleave in one graph in any order, and a shared region
    // would need the union of both guards.  `gather[i]` holds (n-1) chunks of `chunk_bytes`; null when the caller
    // does not serve the gather (the delivery allocates it only for the sequence-parallel forms).
    void *      gather[GGML_CUDA_MAX_DEVICES];
    cudaEvent_t gsend [GGML_CUDA_MAX_DEVICES];  // rank i has published the peer chunks of one round
    cudaEvent_t gdone [GGML_CUDA_MAX_DEVICES];  // rank i has finished reading gather[i] (the cross-call guard)
    // The N-RANK copy-engine all-reduce's two receive regions and their event pairs (N >= 3).  Regions and events of
    // their own, for the reason `gather[]` has its own: the reduce-scatter and the all-gather interleave in any
    // order, and `tmp1[i]` holds (n-1) chunks of `chunk_max` elements (sender-indexed), so it cannot share `recv[i]`
    // (one peer partial) or `gather[i]` (one round of the token-axis gather).  Null / never recorded when the
    // caller does not serve the form -- a wait on an unrecorded event is a no-op.
    void *      tmp1 [GGML_CUDA_MAX_DEVICES];   // bf16, n * chunk_max elements: the reduce-scatter's arrivals
    void *      tmp2 [GGML_CUDA_MAX_DEVICES];   // bf16, n * chunk_max elements: the all-gather's arrivals
    cudaEvent_t xsend[GGML_CUDA_MAX_DEVICES];   // rank i's phase-1 chunk sends are enqueued
    cudaEvent_t xdone[GGML_CUDA_MAX_DEVICES];   // rank i's phase-1 adds are done (the tmp1 cross-call guard)
    cudaEvent_t xrecv[GGML_CUDA_MAX_DEVICES];   // rank i's phase-2 chunk sends are enqueued
    cudaEvent_t xout [GGML_CUDA_MAX_DEVICES];   // rank i has finished reading tmp2 (the tmp2 cross-call guard)
};

bool ggml_cuda_ar_ce_single_applies(int64_t n_ranks, int64_t ne, ggml_type type, size_t copy_threshold);

bool ggml_cuda_ar_ce_single_raw(
    const int *                     devices,        // this library's TABLE POSITION per rank
    const cudaStream_t *            streams,        // rank i's launch stream
    void **                         ptrs,           // one device pointer per rank
    int64_t                         ne,
    ggml_type                       type,
    const bool *                    compute_flags,  // per-rank GGML_TENSOR_FLAG_COMPUTE
    const ggml_cuda_ar_ce_scratch * scratch);

// ---------------------------------------------------------------------------
// The N-RANK copy-engine all-reduce (N >= 3; 2 ranks take the single-exchange form above).
//
// WHY IT EXISTS.  The fused pipeline is a 2-device algorithm that happens to run at n ranks: every rank pulls every
// peer's whole tensor, so a call moves (n-1)*ne per rank against the copy-engine shape's 2(n-1)/n -- 1.5x the
// traffic at 3 ranks, measured at **-18 % prefill on a dense 27B** (pp2048 1937 -> 1581 t/s, 3 x R9700,
// `-sm tensor -ts 1/1/1`) and -10 % on a 35B-A3B MoE.  The module served the pipeline for n >= 3 because the
// delivery's multi-rank arm lived in a per-arch library's `ggml-cuda.cu` -- the same defect TODO #461 fixed for two
// ranks (`ggml_cuda_ar_ce_single_raw`).  This is that algorithm as a raw-pointer entry, so ONE implementation serves
// every rank count and both callers, and the pipeline is what it was always documented to be: the SMALL-tensor arm
// and the fallback (a failed allocation, `GGML_CUDA_AR_CE_SINGLE=0`).
//
// THE ALGORITHM is the delivery's own (`ggml_backend_cuda_comm_allreduce_ce`, bf16 wire), unchanged: every rank
// stages its contribution as bf16; phase 1 ships chunk c to the rank that owns it and reduces in place (n-1 sends,
// n-1 adds); phase 2 ships each reduced chunk to every peer and widens to F32 (n-1 sends, n-1 widens).  Per element
// that is the same 2n-1 bf16 roundings, so a caller keeps its values across a form change.
//
// The receive regions are the CALLER's: `scratch->tmp1[i]` / `tmp2[i]` must hold `n_ranks * chunk_max` bf16
// elements, and every peer copy lands in the RECEIVER's region (never in another rank's compute buffer).
// ---------------------------------------------------------------------------

// Does the form apply to this call?  Same shape as the single-exchange predicate: the copy engine is a bandwidth
// arm, so the caller's own large-tensor boundary decides, and the shared kill switch turns both CE forms off.
bool ggml_cuda_ar_ce_multi_applies(int64_t n_ranks, int64_t ne, ggml_type type, size_t copy_threshold);

// In-place bf16 add: `o = bf16(a + b)`, the reduce-scatter's accumulating step.  Shared with the delivery's
// multi-rank arm so the rounding of the two cannot drift (one kernel, two callers).
void ggml_cuda_ar_ce_add_bf16_launch(const void * a, const void * b, void * o, int64_t ne, cudaStream_t stream);

// F32 -> BF16, the wire's staging conversion.  Elementwise, so the bytes equal the backend's vectorized conversion
// element for element; only the launch shape differs.
void ggml_cuda_ar_f32_to_bf16_launch(const void * src, void * out, int64_t ne, cudaStream_t stream);

// Returns false when the form does not apply, its switch is off, or `tmp_bytes` cannot hold n*chunk_max; nothing is
// enqueued then and the caller serves the call its own way.
bool ggml_cuda_ar_ce_multi_raw(
    const int *                     devices,        // this library's TABLE POSITION per rank
    const cudaStream_t *            streams,        // rank i's launch stream
    void **                         ptrs,           // one device pointer per rank (F32, `ne` elements)
    int64_t                         ne,
    ggml_type                       type,
    const bool *                    compute_flags,  // per-rank GGML_TENSOR_FLAG_COMPUTE
    int                             n_ranks,
    const ggml_cuda_ar_ce_scratch * scratch,
    size_t                          tmp_bytes);     // per-rank bytes of tmp1[i] and tmp2[i]

// ---------------------------------------------------------------------------
// The 8-bit copy-engine wire (`GGML_CUDA_ALLREDUCE=q8ce`, TODO #495): the q8_0/Hadamard variant of the two copy-
// engine forms above, shared by the delivery's comm layer and the collective module.  `ne` must be a multiple of
// QK8_0 and the rank count must not exceed GGML_CUDA_CE_Q8_RANKS + 1 (one launch's peer-pointer slots); a caller
// that cannot use it is expected to downgrade to the bf16 wire, never to fail.
//
// `ggml_cuda_ar_ce_q8_single_raw` is the 2-rank single-exchange form the `q8ce` chain takes by default (one
// quantization per element, one peer transfer, commutative fp32 sum).  `ggml_cuda_ar_ce_q8_multi_raw` is the
// general reduce-scatter + all-gather wire (two quantizations per element), for 3+ ranks and for a 2-rank call
// whose caller turned `GGML_CUDA_AR_CE_SINGLE=0`.
// ---------------------------------------------------------------------------
// The minimum F32 byte size at which the q8ce wire applies on `n_ranks` ranks.  On a homogeneous set the comm layer
// filters out the decode-sized tensors before the copy-engine chain is entered (`ggml_backend_cuda_comm_is_small`:
// 131072 elements for 2-3 ranks, 262144 for 4+), so the shared q8 wire serves every tensor that reaches the chain;
// the module has no separate small-tensor dispatch, so it uses this same boundary to keep the two q8 wires in step.
size_t ggml_cuda_ar_ce_q8_min_bytes(int64_t n_ranks);
bool ggml_cuda_ar_ce_q8_single_applies(int64_t n_ranks, int64_t ne, ggml_type type, size_t copy_threshold);

bool ggml_cuda_ar_ce_q8_single_raw(
    const int *                     devices,
    const cudaStream_t *            streams,
    void **                         ptrs,
    int64_t                         ne,
    ggml_type                       type,
    const bool *                    compute_flags,
    const ggml_cuda_ar_ce_scratch * scratch);

bool ggml_cuda_ar_ce_q8_multi_applies(int64_t n_ranks, int64_t ne, ggml_type type, size_t copy_threshold);

bool ggml_cuda_ar_ce_q8_multi_raw(
    const int *                     devices,
    const cudaStream_t *            streams,
    void **                         ptrs,
    int64_t                         ne,
    ggml_type                       type,
    const bool *                    compute_flags,
    int                             n_ranks,
    const ggml_cuda_ar_ce_scratch * scratch,
    size_t                          tmp_bytes);


// The single-exchange form's `o = f32(bf16(f32(a) + f32(b)))`, for the callers that hold their own staging (the
// delivery's sequence-parallel reduce-scatter and its per-rank `mixedce` exchange use the same rounding).  `a`, `b`
// and `o` are device pointers on the CURRENT device.
void ggml_cuda_ce_add_bf16_to_f32_launch(const void * a, const void * b, void * out, int64_t ne, cudaStream_t stream);

// bf16 -> f32 in place over a staging region: the token-axis all-gather's widen.  Exact (a bf16 value is an f32
// value), so it is a bit-identical replacement for the backend's generic type-conversion kernel and it keeps the
// shared code free of a conversion table the module does not carry.
void ggml_cuda_ar_bf16_to_f32_launch(const void * src, void * out, int64_t ne, cudaStream_t stream);

// ---------------------------------------------------------------------------
// The SEQUENCE-PARALLEL slice collectives (LLAMA_SEQPAR): the token-axis reduce-scatter and all-gather of the
// meta backend, as ONE implementation with TWO callers -- the delivery's comm layer (`ggml-cuda.cu`, where these
// lived) and the cross-architecture collective module, which could not serve them while they lived in one per-arch
// library's `ggml-cuda.cu`.  That is what a MIXED domain needed: without it the meta backend falls back to
// "all-reduce + local slice" and "generic per-device copies", which measured 16 % of a fully-resident MoE's
// prefill (llama.cpp issue #453, TODO #464).
//
// Both take RAW pointers for the reason the all-reduce entry points do, plus the caller's scratch and the byte size
// of its gather region (the chunk that does not fit is streamed through it in rounds).  Both return false when the
// call cannot be served -- wrong rank count, missing scratch, a disabled test switch -- and then the caller must
// serve the call its own way.  Nothing is enqueued in that case.
// ---------------------------------------------------------------------------

// src[i]   rank i's whole partial (F32, contiguous, `ne` elements)
// dst[i]   rank i's token slice of the sum, elements [off[i], off[i] + dst_ne[i])
// Per element the result is f32(bf16(f32(bf16(own)) + f32(bf16(peer)))), the same rounding as the copy-engine
// all-reduce, so a slice is bit-identical to `all-reduce (this arm) + local slice`.  2 ranks.
bool ggml_cuda_ar_ce_reduce_scatter_raw(
    const int *                     devices,
    const cudaStream_t *            streams,
    void * const *                  src,
    void * const *                  dst,
    const int64_t *                 off,
    const int64_t *                 dst_ne,
    int64_t                         ne,
    const bool *                    compute_flags,  // per-rank GGML_TENSOR_FLAG_COMPUTE
    const ggml_cuda_ar_ce_scratch * scratch);

// src[i] rank i's slice (contiguous, `src_ne[i]` elements); dst[i] rank i's whole tensor, rank r's slice landing at
// element off[r].  `wire` == 1 stages every slice as bf16 and stores f32(bf16(x)) on every rank (the value the
// GEMMs' own src1 rounding gives); `wire` == 0 copies verbatim (any non-quantized type).  Any rank count >= 2: the
// region holds (n-1) chunks and the call is run in rounds.
bool ggml_cuda_ar_ce_all_gather_raw(
    const int *                     devices,
    const cudaStream_t *            streams,
    int                             n_ranks,
    void * const *                  src,
    const int64_t *                 src_ne,
    void * const *                  dst,
    const int64_t *                 off,
    int64_t                         ne,            // elements of the gathered (whole) tensor per rank
    ggml_type                       type,
    int                             wire,
    size_t                          gather_bytes,  // caller's receive region, per rank
    const ggml_cuda_ar_ce_scratch * scratch);

// ---------------------------------------------------------------------------
// WIP fused-stage hook: the CUDA backend's graph-capture path calls
// ggml_cuda_ar_stage_hook_run() right before cudaStreamEndCapture so the AR
// stage kernel (shard -> wire + arrival token) becomes the captured graph's
// LAST node.  With the stage inside the graph, the wire data + arrival token
// are ready at each device's subgraph-end instead of after the separate AR
// kernel's dispatch (which carries a per-device graph->kernel premium of up
// to ~12 us on the late card).  The reduce kernel validates that the stage
// actually ran and falls back to in-kernel staging otherwise, so prefill /
// warmup / graphs-off are never broken.  Not for integration.
typedef void (*ggml_cuda_ar_stage_fn)(int device, cudaStream_t stream,
                                      const float * data, int64_t count,
                                      void * user_data);

// Register (or clear, fn==nullptr) the stage hook for `device`.
void ggml_cuda_ar_stage_hook_set(int device, ggml_cuda_ar_stage_fn fn, void * user_data);

// Called by the CUDA backend during graph capture.  No-op when no hook is
// registered for `device` (the common case).
void ggml_cuda_ar_stage_hook_run(int device, cudaStream_t stream,
                                 const float * data, int64_t count);

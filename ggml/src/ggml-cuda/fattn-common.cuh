#pragma once

#include "common.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "vecdotq.cuh"
#include "fwht.cuh"
#include "fattn.cuh"

#include <cstdint>

#define FATTN_KQ_STRIDE       256
#define HALF_MAX_HALF         __float2half(65504.0f/2) // Use neg. of this instead of -INFINITY to initialize KQ max vals to avoid NaN upon subtraction.

// Fully-masked kq mask block skip (issue #48 / upstream #28495).  A unified KV cache keeps the other
// slots' cells inside the attention range; they are fully masked (-INF) for the current sequence but
// the kernels used to process every one of their FATTN_KQ_STRIDE-sized KV groups, which made a
// concurrent prefill pay up to ~2x.  The launcher classifies the groups once -- from the derived
// per-cell state (flash_attn_kq_derived_blocks, single-sequence prefill) or from the packed mask
// (flash_attn_mask_to_KV_blocks, multi-sequence prefill) -- and the kernel skips the fully-masked
// runs.  A skipped group only ever contained maximum-subtracted -INF logits, so the softmax/PV
// accumulators are unchanged and the result is bit-identical.  GGML_CUDA_FA_MASK_SKIP=0 is the
// A/B kill-switch.
static inline bool ggml_cuda_fattn_kq_block_skip_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("GGML_CUDA_FA_MASK_SKIP");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// One packed bitmap per graph evaluation (GGML_CUDA_FA_KQ_BLOCKS_REUSE=1: opt-in, off by default).  The packed
// bitmap above depends only on the mask's CONTENTS and the producer's arguments; every attention layer of one graph
// evaluation reads the same mask, so the first layer builds it into a buffer the context owns
// (ggml_backend_cuda_context::fattn_kq, 64 KiB on first use, freed with the context) and the other layers reuse it --
// on a dense 27B with 16 attention layers, 16 memset + prepass pairs per step become one.
//
// `key` IS the producer's argument list besides the mask (n_kv, n_tps, s31, s33, ntiles_x, n_streams, n_mask_streams)
// plus its template parameter ncols1; n_groups follows from n_kv and FATTN_KQ_STRIDE.  A change to the band's tile or
// KV split that reaches the producer through these arguments changes the key with it; **a change to what the producer
// computes from the same arguments must extend the key** -- re-audit that whenever the band's split moves (r319/#330
// and r322/#333 moved it without touching the producer's arguments or body).
//
// `built` is set when the caller must build the bitmap into the returned buffer; nullptr means "no reuse, build into
// the pool as before".  ggml_cuda_fattn_new_graph_eval (fattn.cuh) starts a new evaluation;
// GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1 logs, when the context is freed, how often the host built, reused or declined the
// shared bitmap and which decline it was (a replayed graph repeats the decisions it was captured with, so a replay is
// not counted).
uint32_t * ggml_cuda_fattn_kq_blocks_reuse(ggml_backend_cuda_context & ctx, const ggml_tensor * mask, const int64_t key[8],
                                           size_t n_words, cudaStream_t stream, bool & built);

// Fully-masked KV-group skip in the decode/verify band (GGML_CUDA_FA_BAND_SKIP=0: off).  With a
// unified KV cache a sequence's attention covers every cell up to its last one, including the other
// slots' cells, which are -INF for this sequence; the band (n_q <= 8) used to read all of them on
// every step.  Since LLAMA_SERVER_LAZY_IDLE_SLOTS (r130) keeps an idle slot's context resident that is
// the default case whenever a long conversation sits in front of an active one (measured 2026-10-25,
// gfx1201: an 8.6K conversation behind a resident 100K one decodes at 51.0 -> 41.5 ms/step).  The band
// keeps its tuned round-robin KV split: block i still owns the iterations i, i+P, ... and only skips
// the ones whose logits are all -INF for every query row of the tile, so each block's accumulation
// order over the remaining iterations is unchanged and the result is bit-identical.  The master
// switch is still GGML_CUDA_FA_MASK_SKIP (a skip needs both).
static inline bool ggml_cuda_fattn_band_skip_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("GGML_CUDA_FA_BAND_SKIP");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// Runtime test of the group bitmap (either producer): true when the KV block starting at cell offset
// kb0*nbatch_fa is entirely masked for every query row the bitmap was classified against.  On the
// derived path the bitmap is batch-wide (one word run); on the packed path it is already offset to
// the (stream, query tile) by the caller.  nbatch_fa must divide FATTN_KQ_STRIDE (the launcher gates
// on that).
// `kv_start` is the first KV row of the launched extent in the whole op's cell space: 0 for a
// whole-prefix launch, the chunk's first row for a KV-chunked one (wip/fa-stage-chunking).  The
// bitmap itself stays whole-op (the launcher scans it once), so the group index must be absolute.
static __device__ __forceinline__ bool fattn_kq_group_masked(const uint32_t * kq_blocks, const int kb0, const int nbatch_fa,
        const int kv_start = 0) {
    const int group = (kv_start + kb0*nbatch_fa) / FATTN_KQ_STRIDE;
    return (kq_blocks[group >> 5] >> (group & 31)) & 1u;
}
#define SOFTMAX_FTZ_THRESHOLD -20.0f                   // Softmax exp. of values smaller than this are flushed to zero to avoid NaNs.

// log(2) = 0.6931, by adding this to the KQ maximum used for the softmax the numerical range representable
//     by the VKQ accumulators is effectively being shifted up by a factor of 2.
// This reduces issues with numerical overflow but also causes larger values to be flushed to zero.
// However, as the output from FlashAttention will usually be used as an input for a matrix multiplication this should be negligible.
// Still, the value range should be shifted as much as necessary but as little as possible.
// The macro on the following line shifts it by a factor of 2**3=8, as was needed to fix https://github.com/ggml-org/llama.cpp/issues/18606 .
#define FATTN_KQ_MAX_OFFSET (3.0f*0.6931f)

// V3 derived kq mask (ggml_flash_attn_ext_add_kq_derived).  When cell_pos is not nullptr the mask
// tensor is absent and each cell's value (0 or -INFINITY) is derived from the cell's position and the
// query token's visibility window, exactly as the packed mask would hold it.  Implemented by the MMA
// and the tile kernels; the vec kernel is decode/verify-only (n_tps <= 2) and never sees a derived op
// (kq_mask_derivable() rejects n_tokens <= 8).
struct kq_derived_t {
    const int * cell_pos; // per KV cell: INT32_MIN = always dropped (empty cell, or another sequence's)
    const int * tok_lo;   // per query token: inclusive lower bound of the visible position range
    const int * tok_hi;   // per query token: inclusive upper bound
};

// upstream 94a1e4b72 typed the kernel signature (Q as float2*, mask as half*, sinks as float*) and
// renamed the strides nb* -> s*; the delivery's extra operands (the half2 Q view, the kq block map, the
// derived mask, the native-K/V selectors and the KV-chunk partial contract) ride after them.
struct fattn_bias_indexed {
    const float   * bias;
    const int32_t * bias_idxs;
    int64_t n_bins;
    int64_t n_keys;
    int64_t query_stride;

    __device__ fattn_bias_indexed for_head(int64_t first_query, int head) const {
        return {bias + first_query*query_stride + head*n_bins, bias_idxs + first_query*n_keys, n_bins, n_keys, query_stride};
    }

    __device__ float add(float mask, int query, int key) const {
        const int bin = bias_idxs[query*n_keys + key];
        return bin >= 0 && bin < n_bins ? mask + bias[query*query_stride + bin] : mask;
    }
};

// ggml-cpu returns zero for the 0/0 of a fully masked query.
static __device__ __forceinline__ float fattn_normalize(float value, float rowsum) {
    return value == 0.0f && rowsum == 0.0f ? 0.0f : value/rowsum;
}

// wip/adaptive-kv-stream-comparison (DESIGN-overlapped-kv.md §2.2/§2.5): what the launcher hands the kernel
// for this launch's overlapped KV stage, resolved by `ggml_cuda_kv_stage_resolve`.  `n_rows` is already
// clamped to the launched extent, to the stage allocation and to the SMALLER of the two operands' leads --
// the spill boundary is per tensor, and a row is only ever staged for both operands or for neither.
// Empty (nullptr / 0) on every launch with no stage, which is the whole default set.
struct fattn_kv_stage_t {
    const char * K = nullptr;
    const char * V = nullptr;
    int n_rows = 0;
};

using fattn_kernel_t = void (*)(
        const float2 * __restrict__ Q,
        const char   * __restrict__ Q_h2,
        const char   * __restrict__ K,
        const char   * __restrict__ V,
        const half   * __restrict__ mask,
        const float  * __restrict__ sinks,
        const int    * __restrict__ KV_max,
        const int    * __restrict__ KV_rows,
        // Fully-masked KV-group bitmap (issue #48; see ggml_cuda_fattn_kq_block_skip_enabled):
        // batch-wide (one word run, derived path) or per (stream, query tile) (packed path).
        const uint32_t * __restrict__ kq_blocks,
        float        * __restrict__ dst,
        float2       * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        // V3 derived kq mask (ggml_flash_attn_ext_add_kq_derived): all three are nullptr unless the
        // mask tensor is absent and each cell's value is derived from its position instead.
        const int  * __restrict__ cell_pos, const int  * __restrict__ tok_lo, const int  * __restrict__ tok_hi,
        // Native (non-F16-staged) K/V operands: the fattn_kv_native_type of each, i.e.
        // FATTN_KV_NATIVE_NONE when the launcher staged an F16 copy and FATTN_KV_NATIVE_Q8_0/BF16 when
        // the kernel reads the raw cache itself (V4 / the block-15 amendment).  Always NONE for the
        // tile and vec kernels, which stage whichever type they were compiled for.
        const int kv_native_K, const int kv_native_V,
        // wip/adaptive-kv-stream-comparison (DESIGN §2.5): the overlapped KV stage -- the device-resident
        // prefix of each operand the kernel should read instead of the region's own VA (see fattn_kv_row).
        // Empty on every launch that has no stage; the tile and vec kernels never receive one.
        const fattn_kv_stage_t kv_stage,
        // wip/fa-stage-chunking (TODO #114): per-row PARTIAL contract.  Non-null = every block
        // publishes its own rows as (unnormalized numerator, max, rowsum) instead of a final value:
        // the no-seam (whole-tile-in-one-block) case writes its meta here, element-major, and the
        // stream-K fixup hands back the same form instead of dividing.  The launcher merges KV chunks
        // with an online softmax and normalizes once.  nullptr = the shipping behaviour, bit-identical.
        float2 * __restrict__ kv_partial_meta,
        // First KV row of the launched extent in the whole op's cell space (0 unless KV-chunked): used
        // only by the two exactly-sliceable absolute-KV optimizations (the masked-group bitmap and the
        // KV_max bound), so a chunk keeps both.
        const int kv_start,
        const fattn_bias_indexed bias);

typedef float (*vec_dot_KQ_t)(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds);

template <typename T_src, typename T_dst>
using fattn_load_tile_t = void (*)(
    const T_src * __restrict__ KV, T_dst * __restrict__ tile_KV, const int D2, const int stride_KV,
    const int k_VKQ_0, const int i_sup, const int32_t * __restrict__ indices);

struct ggml_cuda_flash_attn_ext_f16_extra_data {
    uintptr_t K;
    uintptr_t V;
    uintptr_t end;
};

static inline ggml_cuda_flash_attn_ext_f16_extra_data ggml_cuda_flash_attn_ext_get_f16_extra_data(
        const ggml_tensor * dst, const bool need_f16_K, const bool need_f16_V, const bool guard_tail) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    ggml_cuda_flash_attn_ext_f16_extra_data data = {};
    data.end = (uintptr_t) dst->data + ggml_nbytes(dst);

    if (need_f16_K && K->type != GGML_TYPE_F16) {
        data.end = GGML_PAD(data.end, 128);
        data.K   = data.end;
        data.end += ggml_nelements(K)*ggml_type_size(GGML_TYPE_F16);
    }

    if (need_f16_V && V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            data.V = data.K;
        } else {
            data.end = GGML_PAD(data.end, 128);
            data.V   = data.end;
            data.end += ggml_nelements(V)*ggml_type_size(GGML_TYPE_F16);
        }
    }

    // RDNA2 only (`guard_tail` = GGML_CUDA_CC_IS_RDNA2, see the callers): the ncols2 > 1 tile branch
    // loads the KV tiles without out-of-bounds checks (the checked tail iteration doubled the code
    // and spilled registers on gfx1030), so its last tile can read past the last K/V row.  The bound:
    // nbatch_fa is a 9-bit config field, but GGML_CUDA_FATTN_TILE_CONFIG_CASE static_asserts
    // nbatch_fa <= 256 (and nbatch_K <= 256); the K tile loads I = nbatch_fa rows and each V chunk
    // loads nbatch_V rows with static_assert(nbatch_fa % nbatch_V == 0), so every unchecked load is
    // bounded by nbatch_fa and the real over-read is at most nbatch_fa - 1 <= 255 rows.  511 =
    // 2 x 256 - 1, i.e. a 2x margin.  For the staged F16 cache that slack has always existed inside
    // the KV cache allocation, but the converted buffers above are exact size and sit at the very
    // end of the node's allocation, so there it read into the next allocation (sentinel clobber /
    // illegal memory access on gfx1030): reserve the guard tail after each converted operand.
    // Since TODO 72 the last tile of that branch also takes the checked form on RDNA2, so this tail
    // is the belt-and-braces for the converted operands, not their only protection.  Every other
    // backend keeps its previous allocation sizes -- its reads have stayed inside the KV cache slack.
    if (guard_tail) {
        constexpr int64_t guard_rows = 511;
        if (need_f16_K && K->type != GGML_TYPE_F16) {
            data.end += guard_rows*K->ne[0]*ggml_type_size(GGML_TYPE_F16);
        }
        if (need_f16_V && V->type != GGML_TYPE_F16 && !V_is_K_view) {
            data.end += guard_rows*V->ne[0]*ggml_type_size(GGML_TYPE_F16);
        }
    }

    return data;
}

// V3 derived kq mask (ggml_flash_attn_ext_add_kq_derived): the mask tensor may be absent while an
// equivalent visibility still exists (the kernel derives it from compact per-cell state).  Kernel
// selection is a *policy* decision and must see both forms - a derived op that silently skipped the
// mask-enabled kernel variants would change the numerics.  Data reads keep using dst->src[3].
//
// This is the ONE predicate for "this op has a mask": the kernel chooser
// (ggml_cuda_get_best_fattn_kernel), the MMA ncols2 dispatch, the RDNA band predicate
// (ggml_cuda_fattn_band_wmma_applies) and the tile ncols2 dispatch (launch_fattn_tile_switch_ncols2)
// all ask it, so none of them can select a non-mask variant for an op that carries either compact
// form.  It lived in fattn.cu until r268, where the two launcher-side copies still asked `src[5]`
// alone (the kv_rows form) and so took the ncols2 = 1 variants for a derived op on a layout where the
// tile kernel is the chosen one (RDNA2, RDNA3_0/RDNA3_5 heads above their WMMA cap, GGML_CUDA_FA_WMMA_256=0):
// same text and logits (measured, byte-identical), but a kernel selection that depends on which mask
// form the graph happens to use - and an abort for the DKQ 320/576 tile instances, which have no
// non-GQA arm to fall back to.
static inline bool ggml_cuda_flash_attn_ext_has_mask(const ggml_tensor * dst) {
    // src[3]: packed mask; src[5]: the kv_rows form (the mask rows are the cells of `rows`);
    // the fork's derived form (no mask tensor at all) lives in the top-of-range slots
    return dst->src[3] != nullptr || dst->src[5] != nullptr ||
        dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS] != nullptr;
}

#include "fattn-rdna.cuh"

// Byte-addressed K/V rows for a native (non-F16-staged) operand.  The tile staging is unchanged
// (F16 half2 tiles); only the source of the staged values differs.  `type_K`/`type_V` is
// FATTN_KV_NATIVE_NONE when the operand is not native, i.e. the usual F16 conversion/scratch path.
struct fattn_kv_native_t {
    const char * K; // row-0 base of the K/V head (sequence/head offsets already applied)
    const char * V;
    int stride_K;   // bytes per KV cell
    int stride_V;
    int type_K;     // fattn_kv_native_type
    int type_V;
    // wip/adaptive-kv-stream-comparison (DESIGN-overlapped-kv.md §2.2/§2.5): the STAGED prefix of the SAME
    // operand, laid out with the tensor's own strides and rebased by the same (sequence, head) terms as
    // K/V.  Rows `[0, n_stage)` are a byte copy of the region's spilled leading cells, held on the device
    // by the launcher's ring; everything else is still read from the region, which is why the bytes -- and
    // therefore the result -- are identical.  nullptr / 0 is every launch with no stage (the whole default
    // set) and is exactly the pre-change row arithmetic.
    const char * K_stage  = nullptr;
    const char * V_stage  = nullptr;
    int          n_stage  = 0;
};

// The one row-fetch indirection the stage adds, used at every KV row fetch the native loaders do.  `i_KV`
// below `n_stage` is a staged row; the rest read the region's own VA, i.e. today's path.  `n_stage == 0`
// (every default run) keeps the base unchanged -- one predictable compare, against a 1-2 KiB row read.
static __device__ __forceinline__ const char * fattn_kv_row(
        const char * const __restrict__ base, const char * const __restrict__ stage,
        const int n_stage, const int64_t i_KV) {
    return (n_stage > 0 && i_KV < n_stage) ? stage : base;
}

// The per-block stage bases: the same (sequence, head) rebase the native K/V bases take in the MMA kernel,
// plus the rule that a V which is a VIEW of K shares K's stage (the launcher gives it no ring of its own).
// Called once per block, never per row.
static __device__ __forceinline__ fattn_kv_stage_t fattn_kv_stage_rebase(
        const fattn_kv_stage_t & st, const bool v_is_k_view, const int64_t k_off, const int64_t v_off) {
    fattn_kv_stage_t out;
    out.n_rows = st.n_rows;
    out.K = st.K != nullptr ? st.K + k_off : nullptr;
    out.V = v_is_k_view ? out.K : (st.V != nullptr ? st.V + v_off : nullptr);
    return out;
}

// wip/adaptive-kv-stream-comparison S3: the PREFILL half of the stage, a kill switch of its own.  `LLAMA_KV_STAGE=0`
// disables the whole stage (S2 decode + S3 prefill), which cannot separate the two arms: this variable exists so a
// prefill change is measured with the decode stage still on.  Default ON (the delivery's default-on policy).
static inline bool kv_stage_prefill_on() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_KV_STAGE_PREFILL");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

// wip/adaptive-kv-stream-comparison S3: how many leading ROWS of operand `t` the device stage holds, 0 when it
// holds none.  The ring stages one stream's prefix (the region declines a multi-stream cache, DESIGN §9.3), so a
// tensor with more than one sequence stream takes the whole-range convert, exactly as before this change.
static inline int64_t kv_stage_ns(const ggml_tensor * t, const char * stage, int64_t n_rows) {
    if (stage == nullptr || t == nullptr || t->ne[3] != 1 || n_rows <= 0) {
        return 0;
    }
    return std::min<int64_t>(n_rows, t->ne[1]);
}

// Dequantize the GGML_CUDA_FA_Q8_CHUNK elements starting at element `el` of a q8_0 row into
// GGML_CUDA_FA_Q8_CHUNK/2 half2.  `el` must be a multiple of GGML_CUDA_FA_Q8_CHUNK so the chunk
// never straddles two blocks.  Same arithmetic as convert.cu's dequantize_block_q8_0_f16.
static __device__ __forceinline__ void ggml_cuda_fattn_dequantize_q8_0_chunk(
        const char * const __restrict__ row, const int el, half2 * const __restrict__ dst) {
    static_assert(sizeof(block_q8_0) == QK8_0 + 2, "bad block_q8_0");

    const int blk = el / QK8_0;
    const int off = el % QK8_0;
    const char * bp = row + (size_t) blk*sizeof(block_q8_0);

    // The block base is 2-byte aligned (the q8_0 block is 34 bytes and the rows are 16-byte
    // aligned), so the scale and the 8 quants can be fetched with 2-byte accesses.
    half d;
    ggml_cuda_memcpy_1<sizeof(half), 2>(&d, bp);
    const half2 d2 = __half2half2(d);

    int8_t q[GGML_CUDA_FA_Q8_CHUNK];
    ggml_cuda_memcpy_1<GGML_CUDA_FA_Q8_CHUNK, 2>(q, bp + sizeof(half) + off);

#pragma unroll
    for (int l = 0; l < GGML_CUDA_FA_Q8_CHUNK/2; ++l) {
        dst[l] = d2 * make_half2(q[2*l + 0], q[2*l + 1]);
    }
}

// The same chunk in two steps, for a loader that issues the fetches of several chunks before it converts the first one
// (the RDNA4 band's q8_0 fetch-ahead, see flash_attn_ext_f16_band_fetch); same values as
// ggml_cuda_fattn_dequantize_q8_0_chunk.  The quants stay packed in 32-bit words until the conversion: as separate bytes
// the compiler unpacks them right after the fetch (to carry them through the loader's control flow), which waits for
// the fetch and needs 4x the registers.
struct ggml_cuda_fattn_q8_0_chunk_raw {
    half d;
    int  q[GGML_CUDA_FA_Q8_CHUNK/4];
};

static __device__ __forceinline__ void ggml_cuda_fattn_load_q8_0_chunk(
        const char * const __restrict__ row, const int el, ggml_cuda_fattn_q8_0_chunk_raw & raw) {
    static_assert(sizeof(block_q8_0) == QK8_0 + 2, "bad block_q8_0");

    const int blk = el / QK8_0;
    const int off = el % QK8_0;
    const char * bp = row + (size_t) blk*sizeof(block_q8_0);

    ggml_cuda_memcpy_1<sizeof(half), 2>(&raw.d, bp);
    ggml_cuda_memcpy_1<GGML_CUDA_FA_Q8_CHUNK, 2>(raw.q, bp + sizeof(half) + off);
}

static __device__ __forceinline__ void ggml_cuda_fattn_convert_q8_0_chunk(
        const ggml_cuda_fattn_q8_0_chunk_raw & raw, half2 * const __restrict__ dst) {
    const half2 d2 = __half2half2(raw.d);

#pragma unroll
    for (int l = 0; l < GGML_CUDA_FA_Q8_CHUNK/2; ++l) {
        const int8_t q0 = (int8_t) (raw.q[l/2] >> (16*(l % 2) + 0));
        const int8_t q1 = (int8_t) (raw.q[l/2] >> (16*(l % 2) + 8));
        dst[l] = d2 * make_half2(q0, q1);
    }
}

// Dequantize the GGML_CUDA_FA_Q8_CHUNK elements starting at element `el` of a q4_0 row into
// GGML_CUDA_FA_Q8_CHUNK/2 half2.  `el` must be a multiple of GGML_CUDA_FA_Q8_CHUNK.  Same arithmetic
// as convert.cu's dequantize_block_q4_0: d and dm are FP32 and each value is a single F16 rounding of
// `d * nibble + (-8*d)` (so the staged values are bit-identical to the F16 scratch the launcher
// would have built).
static __device__ __forceinline__ void ggml_cuda_fattn_dequantize_q4_0_chunk(
        const char * const __restrict__ row, const int el, half2 * const __restrict__ dst) {
    static_assert(sizeof(block_q4_0) == QK4_0/2 + 2, "bad block_q4_0");

    const int blk = el / QK4_0;
    const int off = el % QK4_0;
    const char * bp = row + (size_t) blk*sizeof(block_q4_0);

    half d_h;
    ggml_cuda_memcpy_1<sizeof(half), 2>(&d_h, bp);
    const float d  = __half2float(d_h);
    const float dm = -8.0f*d;

    // An 8-element chunk is entirely in the low half (elements 0..15) or the high half (16..31);
    // within a half, element (base + j) takes nibble j of byte j.
    const int lo   = off < QK4_0/2;
    const int base = lo ? off : off - QK4_0/2;
    const uint8_t * qs = (const uint8_t *) (bp + sizeof(half));

#pragma unroll
    for (int l = 0; l < GGML_CUDA_FA_Q8_CHUNK/2; ++l) {
        const uint8_t b0 = qs[base + 2*l + 0];
        const uint8_t b1 = qs[base + 2*l + 1];
        const float v0 = d * (lo ? (b0 & 0x0F) : (b0 >> 4)) + dm;
        const float v1 = d * (lo ? (b1 & 0x0F) : (b1 >> 4)) + dm;
        dst[l] = make_half2(__float2half(v0), __float2half(v1));
    }
}

// Dequantize the GGML_CUDA_FA_Q8_CHUNK elements starting at element `el` of a q4_1 row into
// GGML_CUDA_FA_Q8_CHUNK/2 half2.  `el` must be a multiple of GGML_CUDA_FA_Q8_CHUNK (so the chunk never
// straddles a block, and 8 divides the 32-element block).  Same arithmetic as convert.cu's
// dequantize_block_q4_1: (d, m) are FP32 and each value is a single F16 rounding of `d * nibble + m`.
static __device__ __forceinline__ void ggml_cuda_fattn_dequantize_q4_1_chunk(
        const char * const __restrict__ row, const int el, half2 * const __restrict__ dst) {
    static_assert(sizeof(block_q4_1) == 2*sizeof(half) + QK4_1/2, "bad block_q4_1");

    const int blk = el / QK4_1;
    const int off = el % QK4_1;
    const char * bp = row + (size_t) blk*sizeof(block_q4_1);

    half d_h, m_h;
    ggml_cuda_memcpy_1<sizeof(half), 2>(&d_h, bp);
    ggml_cuda_memcpy_1<sizeof(half), 2>(&m_h, bp + sizeof(half));
    const float d = __half2float(d_h);
    const float m = __half2float(m_h);

    // Elements 0..15 take the low nibble of qs[j], elements 16..31 the high nibble (interleaved).
    const int lo   = off < QK4_1/2;
    const int base = lo ? off : off - QK4_1/2;
    const uint8_t * qs = (const uint8_t *) (bp + 2*sizeof(half));

#pragma unroll
    for (int l = 0; l < GGML_CUDA_FA_Q8_CHUNK/2; ++l) {
        const uint8_t b0 = qs[base + 2*l + 0];
        const uint8_t b1 = qs[base + 2*l + 1];
        const float v0 = d * (lo ? (b0 & 0x0F) : (b0 >> 4)) + m;
        const float v1 = d * (lo ? (b1 & 0x0F) : (b1 >> 4)) + m;
        dst[l] = make_half2(__float2half(v0), __float2half(v1));
    }
}

// q5_0: as q4_1 minus the `m` term, but each element carries a 5th bit from `qh`.  The chunk at `off`
// covers elements off..off+7, and for BOTH halves the 5th bit of element e is bit e of qh (element
// e >= 16 takes bit e of qh, because its iqs = e - 16 indexes qh at iqs + 16).  Same arithmetic as
// dequantize.cuh's dequantize_q5_0 + convert.cu's cast: FP32 `(v - 16) * d`, one F16 rounding.
static __device__ __forceinline__ void ggml_cuda_fattn_dequantize_q5_0_chunk(
        const char * const __restrict__ row, const int el, half2 * const __restrict__ dst) {
    static_assert(sizeof(block_q5_0) == sizeof(half) + sizeof(uint32_t) + QK5_0/2, "bad block_q5_0");

    const int blk = el / QK5_0;
    const int off = el % QK5_0;
    const char * bp = row + (size_t) blk*sizeof(block_q5_0);

    half d_h;
    ggml_cuda_memcpy_1<sizeof(half), 2>(&d_h, bp);
    const float d = __half2float(d_h);

    uint32_t qh;
    ggml_cuda_memcpy_1<sizeof(uint32_t), 2>(&qh, bp + sizeof(half));

    const int lo   = off < QK5_0/2;
    const int base = lo ? off : off - QK5_0/2;
    // The 5th bit of element e is qh bit e in BOTH halves: the reference's low half is
    // `(qh >> j) << 4 & 0x10` (bit j) and its high half is `(qh >> (j + 12)) & 0x10`, which masks
    // bit 4 of the *shifted* value, i.e. qh bit j + 16 -- and the high half's element is j + 16.  So
    // `off + 2*l + i` (the element index within the block) is the bit index for either half; `base`
    // only selects the qs byte and the nibble.
    const uint8_t * qs = (const uint8_t *) (bp + sizeof(half) + sizeof(uint32_t));

#pragma unroll
    for (int l = 0; l < GGML_CUDA_FA_Q8_CHUNK/2; ++l) {
        const uint8_t b0 = qs[base + 2*l + 0];
        const uint8_t b1 = qs[base + 2*l + 1];
        const float f0 = (float) ((lo ? (b0 & 0x0F) : (b0 >> 4)) | (((qh >> (off + 2*l + 0)) & 1) << 4));
        const float f1 = (float) ((lo ? (b1 & 0x0F) : (b1 >> 4)) | (((qh >> (off + 2*l + 1)) & 1) << 4));
        dst[l] = make_half2(__float2half((f0 - 16.0f) * d), __float2half((f1 - 16.0f) * d));
    }
}

// q5_1: q5_0's 5th bit with q4_1's `(d, m)`: FP32 `f * d + m`, one F16 rounding (dequantize_q5_1).
static __device__ __forceinline__ void ggml_cuda_fattn_dequantize_q5_1_chunk(
        const char * const __restrict__ row, const int el, half2 * const __restrict__ dst) {
    static_assert(sizeof(block_q5_1) == 2*sizeof(half) + sizeof(uint32_t) + QK5_1/2, "bad block_q5_1");

    const int blk = el / QK5_1;
    const int off = el % QK5_1;
    const char * bp = row + (size_t) blk*sizeof(block_q5_1);

    half d_h, m_h;
    ggml_cuda_memcpy_1<sizeof(half), 2>(&d_h, bp);
    ggml_cuda_memcpy_1<sizeof(half), 2>(&m_h, bp + sizeof(half));
    const float d = __half2float(d_h);
    const float m = __half2float(m_h);

    uint32_t qh;
    ggml_cuda_memcpy_1<sizeof(uint32_t), 2>(&qh, bp + 2*sizeof(half));

    const int lo   = off < QK5_1/2;
    const int base = lo ? off : off - QK5_1/2;
    // See the q5_0 note: the 5th bit of element e is qh bit e in both halves.
    const uint8_t * qs = (const uint8_t *) (bp + 2*sizeof(half) + sizeof(uint32_t));

#pragma unroll
    for (int l = 0; l < GGML_CUDA_FA_Q8_CHUNK/2; ++l) {
        const uint8_t b0 = qs[base + 2*l + 0];
        const uint8_t b1 = qs[base + 2*l + 1];
        const float f0 = (float) ((lo ? (b0 & 0x0F) : (b0 >> 4)) | (((qh >> (off + 2*l + 0)) & 1) << 4));
        const float f1 = (float) ((lo ? (b1 & 0x0F) : (b1 >> 4)) | (((qh >> (off + 2*l + 1)) & 1) << 4));
        dst[l] = make_half2(__float2half(f0 * d + m), __float2half(f1 * d + m));
    }
}

// iq4_nl: a non-linear 16-entry codebook over the same interleaved nibble layout, `d * kvalues[i]`
// (dequantize.cuh's dequantize_iq4_nl).  Note the block is QK4_NL = 32 like the legacy types.
static __device__ __forceinline__ void ggml_cuda_fattn_dequantize_iq4_nl_chunk(
        const char * const __restrict__ row, const int el, half2 * const __restrict__ dst) {
    static_assert(sizeof(block_iq4_nl) == sizeof(half) + QK4_NL/2, "bad block_iq4_nl");

    const int blk = el / QK4_NL;
    const int off = el % QK4_NL;
    const char * bp = row + (size_t) blk*sizeof(block_iq4_nl);

    half d_h;
    ggml_cuda_memcpy_1<sizeof(half), 2>(&d_h, bp);
    const float d = __half2float(d_h);

    const int lo   = off < QK4_NL/2;
    const int base = lo ? off : off - QK4_NL/2;
    const uint8_t * qs = (const uint8_t *) (bp + sizeof(half));

#pragma unroll
    for (int l = 0; l < GGML_CUDA_FA_Q8_CHUNK/2; ++l) {
        const uint8_t b0 = qs[base + 2*l + 0];
        const uint8_t b1 = qs[base + 2*l + 1];
        const float v0 = d * (float) kvalues_iq4nl[lo ? (b0 & 0x0F) : (b0 >> 4)];
        const float v1 = d * (float) kvalues_iq4nl[lo ? (b1 & 0x0F) : (b1 >> 4)];
        dst[l] = make_half2(__float2half(v0), __float2half(v1));
    }
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f16(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds_v) {

    const half2 * K_h2 = (const half2 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) half2 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_h2 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            ggml_cuda_mad(sum,                tmp[k_KQ_1] , ((const half2  *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            ggml_cuda_mad(sum, __half22float2(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_bf16(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds_v) {

    const nv_bfloat162 * K_bf16 = (const nv_bfloat162 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) nv_bfloat162 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_bf16 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            // FIXME replace macros in vector FA kernel with templating and use FP32 for BF16
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), __half22float2(((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]));
#else
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f8_e4m3(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const uint8_t * K_f8 = (const uint8_t *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads*4) {
        uint8_t tmp[4];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_f8 + k_KQ_0 + (threadIdx.x % nthreads)*4);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < 4; ++k_KQ_1) {
            const float k = ggml_cuda_f8_e4m3_to_fp32(tmp[k_KQ_1]);
#ifdef V_DOT2_F32_F16_AVAILABLE
            sum += k * __half2float(((const half *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            sum += k * ((const float *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q4_0 * K_q4_0 = (const block_q4_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_0;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q4_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];
        sum += __half2float(K_q4_0[ib].d) * (sumi*Q_ds.x - (8/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_1(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q4_1 * K_q4_1 = (const block_q4_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q4_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q4_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q5_0 * K_q5_0 = (const block_q5_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_0;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q5_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int), 2>(&vh, K_q5_0[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += __half2float(K_q5_0[ib].d) * (sumi*Q_ds.x - (16/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_1(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q5_1 * K_q5_1 = (const block_q5_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_1;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q5_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int)>(&vh, K_q5_1[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q5_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

// K side of the vector (per-(K,V)-pair) flash-attention kernel for iq4_nl.  Same index
//   arithmetic and scale handling as q4_0, but the 4-bit codes are values in kvalues_iq4nl
//   rather than q-8, so they must be expanded through the table before the dp4a (the same
//   idiom the mmvq iq4_nl kernel uses); there is no bias term to correct for.
template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_iq4_nl(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_iq4_nl * K_iq4_nl = (const block_iq4_nl *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_0;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_iq4_nl[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        // .x holds the looked-up values of the low nibbles (the four elements this
        //   thread's int covers), .y the high ones (the +QK4_NL/2 half), which `shift`
        //   has already zeroed here - so only .x is needed, exactly as many ints as the
        //   q4_0 vector dot feeds to dp4a.
        const int vq = get_int_from_table_16(v, kvalues_iq4nl).x;

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(vq, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];
        sum += __half2float(K_iq4_nl[ib].d) * sumi * Q_ds.x;
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q8_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q8_0 * K_q8_0 = (const block_q8_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib  = k_KQ / QI8_0;
        const int iqs = k_KQ % QI8_0;

        int v;
        ggml_cuda_memcpy_1<sizeof(v), 2>(&v, K_q8_0[ib].qs + 4*iqs);

        const float2 * Q_ds = (const float2 *) Q_ds_v;
        const float Q_d = Q_ds[k_KQ_0/nthreads].x;

        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&v, &Q_q8[k_KQ_0/nthreads], K_q8_0[ib].d, Q_d);
    }

    return sum;
}

template <typename Tds, int ni>
static __device__ __forceinline__ void quantize_q8_1_to_shared(
    const float * __restrict__ x, const float scale, int * __restrict__ yq32, void * __restrict__ yds) {

    float vals[sizeof(int)] = {0.0f};
#pragma unroll
    for (int l = 0; l < int(sizeof(int)); ++l) {
        vals[l] = (ni == WARP_SIZE || threadIdx.x < ni) ? scale * x[4*threadIdx.x + l] : 0.0f;
    }

    float amax = fabsf(vals[0]);
    float sum  = vals[0];
#pragma unroll
    for (int l = 1; l < int(sizeof(int)); ++l) {
        amax = fmaxf(amax, fabsf(vals[l]));
        sum += vals[l];
    }
#pragma unroll
    for (int mask = QI8_1/2; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, mask, 32));
        sum +=             ggml_cuda_shfl_xor(sum,  mask, 32);
    }

    const float d = amax / 127;
    int q32 = 0;
    int8_t * q8 = (int8_t *) &q32;

    if (d != 0.0f) {
#pragma unroll
        for (int l = 0; l < int(sizeof(int)); ++l) {
            q8[l] = roundf(vals[l] / d);
        }
    }

    yq32[threadIdx.x] = q32;
    if (threadIdx.x % QI8_1 == 0 && (ni == WARP_SIZE || threadIdx.x < ni)) {
        if (std::is_same<Tds, half2>::value) {
            ((half2  *) yds)[threadIdx.x/QI8_1] =  make_half2(d, sum);
        } else {
            ((float2 *) yds)[threadIdx.x/QI8_1] = make_float2(d, sum);
        }
    }
}

typedef void (*dequantize_V_t)(const void *, void *, const int64_t);

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f16(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    if constexpr (std::is_same_v<T, half>) {
        ggml_cuda_memcpy_1<ne*sizeof(half)>(dst, (const half *) vx + i0);
    } else if constexpr (std::is_same_v<T, float>) {
        static_assert(ne % 2 == 0, "bad ne");
        __align__(16) half2 tmp[ne/2];
        ggml_cuda_memcpy_1<ne*sizeof(half)>(tmp, (const half *) vx + i0);
        float2 * dst_f2 = (float2 *) dst;
#pragma unroll
        for (int l = 0; l < ne/2; ++l) {
            dst_f2[l] = __half22float2(tmp[l]);
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_bf16(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    static_assert(std::is_same_v<T, float>, "BF16 V dequantization only supports float output");
    static_assert(ne % 2 == 0, "bad ne");
    __align__(16) nv_bfloat162 tmp[ne/2];
    ggml_cuda_memcpy_1<ne*sizeof(nv_bfloat16)>(tmp, (const nv_bfloat16 *) vx + i0);
    float2 * dst_f2 = (float2 *) dst;
#pragma unroll
    for (int l = 0; l < ne/2; ++l) {
        dst_f2[l] = ggml_cuda_cast<float2>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f8_e4m3(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    static_assert(ne == 2 || ne == 4, "bad ne");
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, float>, "unsupported type");
    ggml_fp8_e4m3_t tmp[ne];
    ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, (const ggml_fp8_e4m3_t *) vx + i0);

#pragma unroll
    for (int l = 0; l < ne; ++l) {
        ((T *) dst)[l] = ggml_cuda_cast<T>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const int64_t ib    =  i0          /  QK4_0;
    const int     iqs   =  i0          % (QK4_0/2);
    const int     shift = (i0 % QK4_0) / (QK4_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
#if defined(GGML_USE_HIP)
    // Keep this VMEM read close to its packed-byte dequantization. Hoisting it too far
    // increases VGPR pressure substantially in some FlashAttention vector kernels.
    __builtin_amdgcn_sched_group_barrier(0x20, 1, 0);
#endif // defined(GGML_USE_HIP)
    q >>= 4*shift;
    q &= 0x0F0F0F0F;
    q = __vsub4(q, 0x08080808);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_1(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const int64_t ib    =  i0          /  QK4_1;
    const int     iqs   =  i0          % (QK4_1/2);
    const int     shift = (i0 % QK4_1) / (QK4_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const int64_t ib    =  i0          /  QK5_0;
    const int     idq   =  i0          %  QK5_0;
    const int     iqs   =  i0          % (QK5_0/2);
    const int     shift = (i0 % QK5_0) / (QK5_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne, 2>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    q = __vsub4(q, 0x10101010);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_1(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const int64_t ib    =  i0          /  QK5_1;
    const int     idq   =  i0          %  QK5_1;
    const int     iqs   =  i0          % (QK5_1/2);
    const int     shift = (i0 % QK5_1) / (QK5_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

// iq4_nl keeps the q4_0/q5_0 nibble layout (nibble j of the block carries elements j and
//   j + QK4_NL/2) but maps each 4-bit code through kvalues_iq4nl instead of the q-8 offset
//   and stores no bias, so the index arithmetic below is q4_0's and only the value map
//   differs.  kvalues_iq4nl is a __device__ table (ggml-common.h), already read by the mmvq
//   and mmq iq4_nl kernels.
template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_iq4_nl(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_iq4_nl * x = (const block_iq4_nl *) vx;

    const int64_t ib    =  i0            /  QK4_NL;
    const int     iqs   =  i0            % (QK4_NL/2);
    const int     shift = (i0 % QK4_NL) / (QK4_NL/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    const uint8_t * q8 = (const uint8_t *) &q;

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(kvalues_iq4nl[q8[l0 + 0]], kvalues_iq4nl[q8[l0 + 1]]);
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * kvalues_iq4nl[q8[l]];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q8_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const int64_t ib  = i0 / QK8_0;
    const int     iqs = i0 % QK8_0;

    static_assert(ne % 2 == 0, "bad ne");
    int8_t qs[ne];
    ggml_cuda_memcpy_1<ne, 2>(qs, x[ib].qs + iqs);

    if constexpr (std::is_same<T, half>::value) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(qs[l0 + 0], qs[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same<T, float>::value) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * qs[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <int warp_size, int nwarps, int I, int J, int stride_tile,
              bool use_cp_async, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle,
              typename T_src, typename T_dst>
struct flash_attn_load_tile_impl;

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, true, oob_check, use_sparse, KV_indirection, use_swizzle, half2, half2> {
    static __device__ __forceinline__ void load(
            const half2 * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
        constexpr int cpy_nb = 16;
        constexpr int cpy_ne = cpy_nb / 4;

        static_assert(warp_size == 32, "bad warp_size");
        static_assert(!oob_check || use_sparse, "OOB check not compatible with cp_async");
        static_assert(!use_sparse || KV_indirection, "use_sparse requires KV_indirection");
        static_assert(J % 8 == 0, "bad J");
        static_assert((J/2) % cpy_ne == 0, "bad J");
        GGML_UNUSED(indices);

        // K/V data is loaded with decreasing granularity for D for better memory bandwidth.
        const int chunks_per_row = D2 / cpy_ne;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > I && i >= I) {
                    break;
                }

                constexpr int preload = 64;
                const unsigned int tile_KV_32 = ggml_cuda_cvta_generic_to_shared(tile_KV);

                int64_t i_KV;
                if constexpr (use_sparse) {
                    // padded slots gather row 0, the -inf mask removes their contribution
                    const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : 0;
                    i_KV = index >= 0 ? index : 0;
                } else if constexpr (KV_indirection) {
                    // K/V rows given per mask column, negative rows are padding
                    i_KV = indices ? max(indices[k_VKQ_0 + i], 0) : k_VKQ_0 + i;
                } else {
                    i_KV = k_VKQ_0 + i;
                }

#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);
                    uint32_t offset = i*stride_tile*sizeof(half2) + k*cpy_nb;
                    if constexpr (use_swizzle) {
                        offset = ggml_cuda_mma::swizzle<stride_tile*sizeof(half2), char>(offset, i);
                    }

                    cp_async_cg_16<preload>(tile_KV_32 + offset, KV + i_KV*stride_KV + k*cpy_ne);
                }
            }
        };
        ggml_cuda_unroll<7>{}(load_step);
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, false, oob_check, use_sparse, KV_indirection, use_swizzle, half2, half2> {
    static __device__ __forceinline__ void load(
            const half2 * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
        // ggml_cuda_get_max_cpy_bytes() and not a hardcoded 16: this specialisation is now also the
        // tile family's F16 loader, and the tile kernel has always staged with the target's widest
        // copy (8 B on pre-Volta NVIDIA, 16 B everywhere this box builds).  Unchanged on HIP.
        constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
        constexpr int cpy_ne = cpy_nb / 4;

        static_assert(!use_sparse || KV_indirection, "use_sparse requires KV_indirection");
        static_assert(J % 8 == 0, "bad J");
        static_assert((J/2) % cpy_ne == 0, "bad J");
        GGML_UNUSED(indices);

        // K/V data is loaded with decreasing granularity for D for better memory bandwidth.
        const int chunks_per_row = D2 / cpy_ne;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > I && i >= I) {
                    break;
                }

                const __align__(16) half2 zero[cpy_ne] = {{0.0f, 0.0f}};
                GGML_UNUSED(zero);
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const half2 * src;
                    if constexpr (use_sparse) {
                        const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                        src = index >= 0 ? KV + int64_t(index)*stride_KV + k*cpy_ne : zero;
                    } else if (!oob_check || i < i_sup) {
                        if constexpr (KV_indirection) {
                            const int64_t i_KV = indices ? max(indices[k_VKQ_0 + i], 0) : k_VKQ_0 + i;
                            src = KV + i_KV*stride_KV + k*cpy_ne;
                        } else {
                            src = KV + int64_t(k_VKQ_0 + i)*stride_KV + k*cpy_ne;
                        }
                    } else {
#ifdef RDNA2
                        // The delivery's RDNA2 (gfx1030) tile rule, now inside the matrix it belongs
                        // to: an out-of-range row is CLAMPED to the last in-bounds row instead of
                        // zero-filled.  The tail values are discarded by the k_VKQ_sup guards before
                        // the softmax, so the duplicated values never reach the result while every
                        // read stays inside the KV cache (the unchecked read past k_VKQ_max faults at
                        // a full 131k context).  The single global pointer also avoids the
                        // flat-scratch hazard a pointer-select between global data and a local zero
                        // array causes (Qwen3.8's 2051-cell gathered decode, test-backend-ops
                        // kv=113), and the per-row branch plus zero array is what pushed the
                        // checked-tail instantiation past the 256-VGPR cap, spilling 488 B of
                        // scratch through global memory in the D=256 4x8/16x2 prefill kernels.
                        //
                        // i_sup - 1 is deliberately allowed to be -1: a V chunk that lies wholly past
                        // the KV end (the tail length is an exact multiple of nbatch_V) calls this
                        // with i_sup == 0, so row -1 is the last VALID row, not a wrap. Do not "fix"
                        // this to max(i_sup - 1, 0): row 0 of that chunk is k_VKQ_max, one row past the
                        // cache.  Every weight in such a chunk is zero, so the values loaded here are
                        // unused.
                        src = KV + int64_t(k_VKQ_0 + i_sup - 1)*stride_KV + k*cpy_ne;
#else
                        src = zero;
#endif // defined(RDNA2)
                    }

                    half2 * dst;
                    if constexpr (use_swizzle) {
                        dst = ggml_cuda_mma::swizzle<stride_tile>(tile_KV, i*stride_tile + k*cpy_ne, i);
                    } else {
                        dst = tile_KV + i*stride_tile + k*cpy_ne;
                    }

                    ggml_cuda_memcpy_1<cpy_nb>(dst, src);
                }
            }
        };
        ggml_cuda_unroll<7>{}(load_step);
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, false, oob_check, use_sparse, KV_indirection, false, half2, float> {
    static __device__ __forceinline__ void load(
            const half2 * const __restrict__ KV, float * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
        constexpr int cpy_nb = 16;
        constexpr int cpy_ne = cpy_nb / 4;
        constexpr int h2_per_chunk = cpy_ne / 2;

        static_assert(!use_sparse || KV_indirection, "use_sparse requires KV_indirection");
        static_assert(J % 8 == 0, "bad J");
        static_assert(J % cpy_ne == 0, "bad J");
        GGML_UNUSED(indices);

        // K/V data is loaded with decreasing granularity for D for better memory bandwidth.
        const int chunks_per_row = D2 / h2_per_chunk;
        const half2 * const __restrict__ KV_0 = use_sparse || (KV_indirection && indices) ? KV : KV + int64_t(k_VKQ_0)*stride_KV;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > I && i >= I) {
                    break;
                }

                const __align__(16) half2 zero[h2_per_chunk] = {{0.0f, 0.0f}};
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const half2 * src;
                    if constexpr (use_sparse) {
                        const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                        src = index >= 0 ? KV + int64_t(index)*stride_KV + k*h2_per_chunk : zero;
                    } else if (!oob_check || i < i_sup) {
                        if constexpr (KV_indirection) {
                            if (indices) {
                                const int64_t i_KV = max(indices[k_VKQ_0 + i], 0);
                                src = KV_0 + i_KV*stride_KV + k*h2_per_chunk;
                            } else {
                                src = KV_0 + i*stride_KV + k*h2_per_chunk;
                            }
                        } else {
                            src = KV_0 + i*stride_KV + k*h2_per_chunk;
                        }
                    } else {
                        src = zero;
                    }

                    __align__(16) half2 tmp_h2[h2_per_chunk];
                    ggml_cuda_memcpy_1<sizeof(tmp_h2)>(tmp_h2, src);

                    __align__(16) float2 tmp_f2[h2_per_chunk];
#pragma unroll
                    for (int l = 0; l < h2_per_chunk; ++l) {
                        tmp_f2[l] = __half22float2(tmp_h2[l]);
                    }
                    ggml_cuda_memcpy_1<sizeof(tmp_f2)>(tile_KV + i*stride_tile + k*cpy_ne, tmp_f2);
                }
            }
        };
        ggml_cuda_unroll<7>{}(load_step);
    }
};

// ---------------------------------------------------------------------------------------------
// The delivery's BF16 tile arms, re-homed into this matrix (D104 port, mechanism T-32 / M2).
//
// Upstream's refactor instantiates F16 only (`TYPES_KV_TILE_MMA = [F16]`), so these are additions,
// not subsumptions: a BF16 K/V cache read natively with BF16 arithmetic is a precision requirement,
// and a BF16 cache on a target without the packed BF16 dot reads the same native rows with F16 math
// (the bf162 -> half2 conversion below).  Both are non-cp_async, which is what the tile family uses.
// ---------------------------------------------------------------------------------------------
template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, false, oob_check, use_sparse, KV_indirection, use_swizzle, nv_bfloat162, nv_bfloat162> {
    static __device__ __forceinline__ void load(
            const nv_bfloat162 * const __restrict__ KV, nv_bfloat162 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
        constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
        constexpr int cpy_ne = cpy_nb / 4;

        static_assert(!use_sparse && !use_swizzle, "bf16 tile load: indirection is not reachable");
        static_assert(J % 8 == 0, "bad J");
        static_assert((J/2) % cpy_ne == 0, "bad J");
        GGML_UNUSED(indices);

        const int chunks_per_row = D2 / cpy_ne;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > I && i >= I) {
                    break;
                }

                const __align__(16) nv_bfloat162 zero[cpy_ne] = {{0.0f, 0.0f}};
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const int64_t i_KV = KV_indirection ? (indices ? max(indices[k_VKQ_0 + i], 0) : k_VKQ_0 + i) : k_VKQ_0 + i;
                    ggml_cuda_memcpy_1<cpy_nb>(
                        tile_KV + i*stride_tile + k*cpy_ne,
                        !oob_check || i < i_sup ? KV + i_KV*stride_KV + k*cpy_ne : zero);
                }
            }
        };
        ggml_cuda_unroll<7>{}(load_step);
    }
};

// BF16 source rows with F16-math tiles: the conversion is done per 16-byte chunk, in registers, so
// the tile buffer keeps the half2 layout the rest of the kernel expects (the delivery's
// "BF16 K/V, F16 math" arm, and the compile-only BF16 instantiation on targets without the packed
// BF16 dot).
template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, false, oob_check, use_sparse, KV_indirection, use_swizzle, nv_bfloat162, half2> {
    static __device__ __forceinline__ void load(
            const nv_bfloat162 * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
        constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
        constexpr int cpy_ne = cpy_nb / 4;

        static_assert(!use_sparse && !use_swizzle, "bf16 tile load: indirection is not reachable");
        static_assert(J % 8 == 0, "bad J");
        static_assert((J/2) % cpy_ne == 0, "bad J");
        GGML_UNUSED(indices);

        const int chunks_per_row = D2 / cpy_ne;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > I && i >= I) {
                    break;
                }

#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const __align__(16) nv_bfloat162 zero[cpy_ne] = {{0.0f, 0.0f}};
                    __align__(16) nv_bfloat162 tmp[cpy_ne];
                    __align__(16) half2 tmp_h2[cpy_ne];
                    const int64_t i_KV = KV_indirection ? (indices ? max(indices[k_VKQ_0 + i], 0) : k_VKQ_0 + i) : k_VKQ_0 + i;
                    ggml_cuda_memcpy_1<cpy_nb>(tmp, !oob_check || i < i_sup ?
                        KV + i_KV*stride_KV + k*cpy_ne : zero);
#pragma unroll
                    for (int l = 0; l < cpy_ne; ++l) {
                        tmp_h2[l] = __float22half2_rn(ggml_cuda_cast<float2>(tmp[l]));
                    }
                    ggml_cuda_memcpy_1<cpy_nb>(tile_KV + i*stride_tile + k*cpy_ne, tmp_h2);
                }
            }
        };
        ggml_cuda_unroll<7>{}(load_step);
    }
};

// 2-byte source rows with FP32 tiles (the non-FAST_FP16_AVAILABLE kernel path): same chunk walk as
// the half2 -> float arm above, generalised over the source type so the BF16 instantiation (which
// that path still compiles) converts instead of reinterpreting.
template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, false, oob_check, use_sparse, KV_indirection, false, nv_bfloat162, float> {
    static __device__ __forceinline__ void load(
            const nv_bfloat162 * const __restrict__ KV, float * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
        constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
        constexpr int cpy_ne = cpy_nb / 4;
        constexpr int h2_per_chunk = cpy_ne / 2;

        static_assert(!use_sparse && !KV_indirection, "bf16 tile load: indirection is not reachable");
        static_assert(J % 8 == 0, "bad J");
        static_assert(J % cpy_ne == 0, "bad J");
        GGML_UNUSED(indices);

        const int chunks_per_row = D2 / h2_per_chunk;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > I && i >= I) {
                    break;
                }

#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    __align__(16) nv_bfloat162 tmp_in[h2_per_chunk];
                    const __align__(16) nv_bfloat162 zero[h2_per_chunk] = {{0.0f, 0.0f}};
                    ggml_cuda_memcpy_1<sizeof(tmp_in)>(
                        tmp_in, !oob_check || i < i_sup ? KV + int64_t(k_VKQ_0 + i)*stride_KV + k*h2_per_chunk : zero);

                    __align__(16) float2 tmp_f2[h2_per_chunk];
#pragma unroll
                    for (int l = 0; l < h2_per_chunk; ++l) {
                        tmp_f2[l] = ggml_cuda_cast<float2>(tmp_in[l]);
                    }
                    ggml_cuda_memcpy_1<sizeof(tmp_f2)>(tile_KV + i*stride_tile + k*cpy_ne, tmp_f2);
                }
            }
        };
        ggml_cuda_unroll<5>{}(load_step);
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool use_cp_async, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle, typename T_src, typename T_dst>
static __device__ __forceinline__ void flash_attn_load_tile(
        const T_src * const __restrict__ KV, T_dst * const __restrict__ tile_KV, const int D2, const int stride_KV,
        const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
    flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, use_sparse, KV_indirection, use_swizzle, T_src, T_dst>::load(
        KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices);
}

// Helper function to get a C++ type for calculating pointer offsets from a ggml type:
template <ggml_type type>
static __host__ __device__ auto ggml_cuda_fattn_kv_dtype() {
    if constexpr (type == GGML_TYPE_F16) {
        return half2{};
    } else {
        static_assert(type == -1, "bad type");
    }
}

template <ggml_type type_K, int D, int nthreads>
constexpr __device__ vec_dot_KQ_t get_vec_dot_KQ() {
    if constexpr (type_K == GGML_TYPE_F16) {
        return vec_dot_fattn_vec_KQ_f16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_0) {
        return vec_dot_fattn_vec_KQ_q4_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_1) {
        return vec_dot_fattn_vec_KQ_q4_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_0) {
        return vec_dot_fattn_vec_KQ_q5_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_1) {
        return vec_dot_fattn_vec_KQ_q5_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q8_0) {
        return vec_dot_fattn_vec_KQ_q8_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_IQ4_NL) {
        return vec_dot_fattn_vec_KQ_iq4_nl<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_BF16) {
        return vec_dot_fattn_vec_KQ_bf16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_F8_E4M3) {
        return vec_dot_fattn_vec_KQ_f8_e4m3<D, nthreads>;
    } else {
        static_assert(type_K == -1, "bad type");
        return nullptr;
    }
}

template <ggml_type type_V, typename T, int ne>
constexpr __device__ dequantize_V_t get_dequantize_V() {
    if constexpr (type_V == GGML_TYPE_F16) {
        return dequantize_V_f16<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_0) {
        return dequantize_V_q4_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_1) {
        return dequantize_V_q4_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_0) {
        return dequantize_V_q5_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_1) {
        return dequantize_V_q5_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q8_0) {
        return dequantize_V_q8_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_IQ4_NL) {
        return dequantize_V_iq4_nl<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_BF16) {
        return dequantize_V_bf16<float, ne>;
    } else if constexpr (type_V == GGML_TYPE_F8_E4M3) {
        return dequantize_V_f8_e4m3<T, ne>;
    } else {
        static_assert(type_V == -1, "bad type");
        return nullptr;
    }
}

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += sequence*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

// Packed-mask counterpart of flash_attn_kq_derived_blocks (issue #48, multi-sequence prefill): a
// 1 bit per (Q stream, query tile of ncols1 rows, FATTN_KQ_STRIDE-cell group) classification of
// whether every mask entry of that tile/group is -INF.  The packed path cannot use the derived form
// because a continuous-batching ubatch can hold more than one sequence; a batch-wide test would not
// help there (each sequence's cells are visible to its own rows), so the classification is per tile.
// One warp per (stream, tile, group): all rows of the tile are scanned and `all_inf` is only kept
// when every value is -INF, so a marked group contributes exact zeros to the online softmax.
template <int ncols1>
static __global__ void flash_attn_mask_to_KV_blocks(
        const half * __restrict__ mask, uint32_t * __restrict__ blocks,
        const int n_kv, const int n_tps, const int64_t s31, const int64_t s33,
        const int n_tiles, const int n_groups, const int n_streams, const int n_mask_streams) {
    const int warp = (blockIdx.x*blockDim.x + threadIdx.x) / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;

    const int total = n_streams*n_tiles*n_groups; // one warp per (stream, query tile, group)
    if (warp >= total) {
        return;
    }

    const int group  = warp % n_groups;
    const int tile   = (warp / n_groups) % n_tiles;
    const int stream = warp / (n_groups*n_tiles);

    const int j0 = tile*ncols1;
    const int j1 = min(n_tps, j0 + ncols1);
    const int k0 = group*FATTN_KQ_STRIDE;
    const int k1 = min(n_kv, k0 + FATTN_KQ_STRIDE);

    const half * m = mask + (int64_t) (stream % n_mask_streams)*s33;

    int all_inf = 1;
    for (int j = j0; j < j1; ++j) {
        for (int k = k0 + lane; k < k1; k += WARP_SIZE) {
            all_inf = all_inf && (__half2float(m[(int64_t) j*s31 + k]) == -INFINITY);
        }
    }
    all_inf = warp_reduce_all(all_inf);

    // the launcher zeroes the bitmap; distinct (tile, group) pairs can share a word, so OR the bit in
    if (lane == 0 && all_inf) {
        const int words_per_tile = (n_groups + 31)/32;
        atomicOr(blocks + (stream*n_tiles + tile)*words_per_tile + (group >> 5), 1u << (group & 31));
    }
}

// One thread per 32-bit group word: bits set in the word mark the FATTN_KQ_STRIDE-cell groups whose
// cells are all invisible to the whole batch.  A cell is invisible when it is INT32_MIN (empty or
// another sequence's) or its position is outside the batch's [lo_min, hi_max] window; that is
// exactly the derived predicate set_input_kq_derived publishes, so a marked group is a sequence of
// exact -INF logits.  The window is the batch-wide union, which is deliberately conservative for a
// multi-tile batch: a group a single query tile cannot see is not marked unless no tile can.
//
// The window is derived here, on the device, rather than on the host: the launcher must not
// dereference these tensors from the CPU.  The derived inputs are host graph inputs that the backend
// scheduler copies to the device, so `tok_lo`/`tok_hi` seen by the launcher are device pointers; a
// host read of that copy is an access violation wherever the allocation is not CPU-mapped
// (Windows/WDDM, issue #53) and a race against the in-flight copy everywhere else.
//
// The window reduction is cooperative (all threads of the block, then a shared tree), not a serial
// scan by the word-owning thread: the token count is the ubatch size and a single-thread scan would
// add up to O(n_words*n_tps) serial global loads to a prefill-path kernel that already scans only
// n_kv cells.  The reduction has to run before the early return, so it is issued first and every
// thread reaches the block barrier.
constexpr int FATTN_KQ_BLOCK_THREADS = 256;

static __global__ void flash_attn_kq_derived_blocks(
        const int * __restrict__ cell_pos,
        const int * __restrict__ tok_lo, const int * __restrict__ tok_hi, const int n_tps,
        uint32_t * __restrict__ blocks,
        const int n_kv, const int n_groups) {
    __shared__ int s_lo[FATTN_KQ_BLOCK_THREADS];
    __shared__ int s_hi[FATTN_KQ_BLOCK_THREADS];
    const int tid = threadIdx.x;

    int lo_min = INT32_MAX;
    int hi_max = INT32_MIN;
    for (int i = tid; i < n_tps; i += blockDim.x) {
        lo_min = min(lo_min, tok_lo[i]);
        hi_max = max(hi_max, tok_hi[i]);
    }
    s_lo[tid] = lo_min;
    s_hi[tid] = hi_max;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            s_lo[tid] = min(s_lo[tid], s_lo[tid + s]);
            s_hi[tid] = max(s_hi[tid], s_hi[tid + s]);
        }
        __syncthreads();
    }
    lo_min = s_lo[0];
    hi_max = s_hi[0];

    const int word = blockIdx.x*blockDim.x + tid;
    if (word >= (n_groups + 31)/32) {
        return;
    }

    uint32_t bits = 0;
#pragma unroll 1
    for (int b = 0; b < 32; ++b) {
        const int g = word*32 + b;
        if (g >= n_groups) {
            break;
        }

        const int j0 = g*FATTN_KQ_STRIDE;
        const int j1 = min(n_kv, j0 + FATTN_KQ_STRIDE);

        bool skip = true;
        for (int j = j0; j < j1; ++j) {
            const int p = cell_pos[j];
            if (p != INT32_MIN && p >= lo_min && p <= hi_max) {
                skip = false;
                break;
            }
        }
        if (skip) {
            bits |= 1u << b;
        }
    }

    blocks[word] = bits;
}

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream);

template<int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_uniform(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        // wip/fa-stage-chunking: when non-null, publish the merged result for this row as an
        // UNNORMALIZED partial plus its (max, rowsum), element-major, instead of a final value.
        float2 * __restrict__ kv_partial_meta,
        const int ne01, const int ne02,
        const int ne12, const int nblocks_stream_k,
        const int gqa_ratio,
        const int blocks_per_tile,
        const uint3 fd_iter_j_z_ne12,
        const uint3 fd_iter_j_z,
        const uint3 fd_iter_j) {
    constexpr int ncols = ncols1*ncols2;
    ggml_cuda_pdl_lc();
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;

    const int tile_idx = blockIdx.x; // One block per output tile.
    if (tile_idx * blocks_per_tile >= nblocks_stream_k) {
        // a padding block (ggml_cuda_grid_stall_pad, issue #273): nblocks_stream_k is a multiple of ntiles_dst, so
        // only the block a pad added past the last tile reaches this
        return;
    }
    const int j        = blockIdx.y;
    const int c        = blockIdx.z;
    const int jc       = j*ncols2 + c;
    const int tid      = threadIdx.x;

    // nblocks_stream_k is a multiple of ntiles_dst (== gridDim.x), so each tile gets the same number of blocks.
    const int b_first = tile_idx * blocks_per_tile;
    const int b_last  = b_first + blocks_per_tile - 1;

    const float * dst_fixup_data = ((const float *) dst_fixup) + nblocks_stream_k*(2*2*ncols);

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(tile_idx, fd_iter_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y,    fd_iter_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y,    fd_iter_j);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm2.y;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    ggml_cuda_pdl_sync();
    // Load the partial result that needs a fixup
    float dst_val = *dst;
    float max_val;
    float rowsum;
    {
        const float2 tmp = dst_fixup[b_last*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Combine with all previous blocks in this tile.
    for (int bidx = b_last - 1; bidx >= b_first; --bidx) {
        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];

        const float2 tmp = dst_fixup[(nblocks_stream_k + bidx)*ncols + jc];

        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;
    }

    // Write back final result:
    if (kv_partial_meta != nullptr) {
        // wip/fa-stage-chunking: hand the merged, still-unnormalized partial to the caller.
        const int64_t row = ((int64_t) sequence*ne01 + jt*ncols1 + j)*ne02 + zt_Q + c;
        kv_partial_meta[row] = make_float2(max_val, rowsum);
        *dst = dst_val;
    } else {
        *dst = fattn_normalize(dst_val, rowsum);
    }
}

// General fixup kernel for the case where the number of blocks per tile is not uniform across tiles
// (blocks_num.x not a multiple of ntiles_dst)
template <int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_general(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        float2 * __restrict__ kv_partial_meta,   // wip/fa-stage-chunking: see the uniform variant
        const int ne01, const int ne02,
        const int gqa_ratio,
        const int total_work,
        const uint3 fd_iter_k_j_z_ne12,
        const uint3 fd_iter_k_j_z,
        const uint3 fd_iter_k_j,
        const uint3 fd_iter_k) {
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;
    constexpr int ncols = ncols1*ncols2;

    const int bidx0 = blockIdx.x;
    const int j     = blockIdx.y;
    const int c     = blockIdx.z;
    const int jc    = j*ncols2 + c;
    const int tid   = threadIdx.x;

    const float * dst_fixup_data = ((const float *) dst_fixup) + gridDim.x*(2*2*ncols);

    const int kbc0      = int64_t(bidx0 + 0)*total_work / gridDim.x;
    const int kbc0_stop = int64_t(bidx0 + 1)*total_work / gridDim.x;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, fd_iter_k) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, fd_iter_k) == fastdiv(kbc0_stop, fd_iter_k) && fastmodulo(kbc0_stop, fd_iter_k) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(kbc0, fd_iter_k_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y, fd_iter_k_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y, fd_iter_k_j);
    const uint2 dm3 = fast_div_modulo(dm2.y, fd_iter_k);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm3.x;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    // Load the partial result that needs a fixup:
    float dst_val = 0.0f;
    float max_val = 0.0f;
    float rowsum  = 0.0f;
    ggml_cuda_pdl_sync();
    {
        dst_val = *dst;

        const float2 tmp = dst_fixup[bidx0*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Iterate over previous blocks and compute the combined results.
    // All CUDA blocks that get here must have a previous block that needs a fixup.
    const int tile_kbc0 = fastdiv(kbc0, fd_iter_k);
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while(true) {
        const int kbc = int64_t(bidx)*total_work / gridDim.x;
        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];

        const float2 tmp = dst_fixup[(gridDim.x + bidx)*ncols + jc];

        // Scale the current and new value accumulators depending on the max. values.
        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, fd_iter_k) == 0 || fastdiv(kbc, fd_iter_k) < tile_kbc0) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    // Write back final result:
    if (kv_partial_meta != nullptr) {
        // wip/fa-stage-chunking: hand the merged, still-unnormalized partial to the caller.
        const int64_t row = ((int64_t) sequence*ne01 + jt*ncols1 + j)*ne02 + zt_Q + c;
        kv_partial_meta[row] = make_float2(max_val, rowsum);
        *dst = dst_val;
    } else {
        *dst = fattn_normalize(dst_val, rowsum);
    }
}

// had_dst != nullptr: also the following Hadamard MUL_MAT (64-wide FWHT of the output rows, as fwht_cuda<64, float, true>):
// had_dst gets the rotated rows and q8 the output projection's Q8_1 input made from them (instead of from dst)
template<int D, bool has_had = false> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks,
        block_q8_1 * q8,
        float * had_dst) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }

    const float v = fattn_normalize(VKQ_numerator, VKQ_denominator);
    dst[tid] = v;

    if constexpr (has_had && !(D % 64 == 0 && ggml_cuda_get_physical_warp_size() == 32)) {
        NO_DEVICE_CODE; // the launcher only picks <D, true> for D % 64 == 0 on 32-wide warps
    } else if constexpr (has_had) {
        {
            // fwht_cuda<64, float, true> on the rows [64*w, 64*w + 64) of this output row: same in-warp FWHT (from shared
            // memory instead of global), same stores, same Q8_1 reduction and rounding
            constexpr int warp_size = 32;
            __shared__ float s_v[D];
            s_v[tid] = v;
            __syncthreads();
            const int w    = tid / warp_size;
            const int lane = tid % warp_size;
            if (w < D/64) {
                const int64_t r = ((int64_t) j_dst_unrolled*D + 64*w) / 64;
                float reg[64/warp_size];
                ggml_cuda_fwht_warp<64, warp_size>(s_v + 64*w, 1 / sqrtf(64), reg, lane);
#pragma unroll
                for (int e = 0; e < 64/warp_size; ++e) {
                    had_dst[r*64 + e*warp_size + lane] = reg[e];
                }
#pragma unroll
                for (int e = 0; e < 64/warp_size; ++e) {
                    const int64_t i_cont = r*64 + e*warp_size + lane;
                    const int64_t ib     = i_cont / QK8_1;
                    const int     iqs    = i_cont % QK8_1;

                    const float xi = reg[e];
                    float amax = fabsf(xi);
                    float sum  = xi;

                    amax = warp_reduce_max<QK8_1>(amax);
                    sum  = warp_reduce_sum<QK8_1>(sum);

                    const float  d = amax / 127.0f;
                    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

                    q8[ib].qs[iqs] = q;
                    if (iqs == 0) {
                        q8[ib].ds = make_half2(d, sum);
                    }
                }
            }
            return;
        }
    }

    if (q8 != nullptr) {
        // The following MUL_MAT's Q8_1 input, made exactly as quantize_q8_1 makes it from dst: a row of the [D*heads, tokens]
        // view is unpadded (checked at the launch), so element (head, tid) is i_cont = j_dst_unrolled*D + tid and each 32-lane
        // group of this block holds one whole Q8_1 block.
        const int64_t i_cont = (int64_t) j_dst_unrolled*D + tid;
        block_q8_1 * y = q8 + i_cont / QK8_1;
        const int iqs = i_cont % QK8_1;
        float amax = fabsf(v);
        float sum  = v;
        amax = warp_reduce_max<QK8_1>(amax);
        sum  = warp_reduce_sum<QK8_1>(sum);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
        y->qs[iqs] = q;
        if (iqs == 0) {
            y->ds = make_half2(d, sum);
        }
    }
}

// wip/fa-stage-chunking: merge one KV chunk's unnormalized partial into the running accumulator.
// One block per output row, one thread per DV element.  `acc`/`acc_meta` stay unnormalized until the
// finalize, so the next chunk can merge into them; only the finalize divides by the rowsum.  Same
// transition as flash_attn_combine_results / the fixups (scale both sides against the new max).
static __global__ void flash_attn_chunk_merge(
        float  * __restrict__ acc,             // [nrows][D], unnormalized, in/out
        float2 * __restrict__ acc_meta,        // [nrows]   (max, rowsum), in/out
        const float  * __restrict__ part,      // [nrows][D]
        const float2 * __restrict__ part_meta, // [nrows]
        const int D) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float2 m  = acc_meta[row];
    const float2 pm = part_meta[row];

    const float kqmax  = fmaxf(m.x, pm.x);
    const float s_acc  = expf(m.x  - kqmax);
    const float s_part = expf(pm.x - kqmax);

    acc[(int64_t) row*D + tid] = s_acc*acc[(int64_t) row*D + tid] + s_part*part[(int64_t) row*D + tid];

    if (tid == 0) {
        acc_meta[row] = make_float2(kqmax, s_acc*m.y + s_part*pm.y);
    }
}

// wip/fa-stage-chunking: normalize the finished accumulator into the op's output.
static __global__ void flash_attn_chunk_finalize(
        const float  * __restrict__ acc,
        const float2 * __restrict__ acc_meta,
        float  * __restrict__ out,
        const int D) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    out[(int64_t) row*D + tid] = acc[(int64_t) row*D + tid] / acc_meta[row].y;
}

// Q pre-scaled and converted to half2 pairs, contiguous as [ne03][ne02][ne01][ne00/2]. The tile
// kernel reads Q from here with warp-uniform loads through the cache instead of staging it in
// shared memory; the conversion is the one the kernel did itself (scale in fp32, then to half).
static __global__ void flash_attn_q_to_half2(
        const char * __restrict__ Q, half2 * __restrict__ Q_h2, const float scale,
        const int ne00, const int ne01, const int ne02, const int64_t nb01, const int64_t nb02, const int64_t nb03) {
    const int64_t row  = blockIdx.x; // (seq*ne02 + head)*ne01 + pos
    const int     pos  = row % ne01;
    const int     head = (row / ne01) % ne02;
    const int64_t seq  = row / ((int64_t) ne01*ne02);

    const float * q   = (const float *) (Q + seq*nb03 + head*nb02 + pos*nb01);
    half2       * out = Q_h2 + row*(ne00/2);

    for (int i = threadIdx.x; i < ne00/2; i += blockDim.x) {
        out[i] = make_half2(q[2*i + 0]*scale, q[2*i + 1]*scale);
    }
}

// T_K_stride / T_V_stride are upstream 94a1e4b72's: the strides are passed divided by the element size
// of the type the kernel reads, so a typed instance carries its own scale.  force_split (the delivery's)
// is last, defaulted, and pinned only by the padded GQA-6 tile fold.
template <int DV, int ncols1, int ncols2, typename T_K_stride, typename T_V_stride, bool force_split = false>
void launch_fattn(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel,
    const int nwarps, const size_t nbytes_shared,
    const int nbatch_fa, const bool need_f16_K, const bool need_f16_V, const bool stream_k, const bool use_sparse,
    const int kv_native_cap_K = FATTN_KV_NATIVE_PER_OPERAND, const int kv_native_cap_V = FATTN_KV_NATIVE_PER_OPERAND,
    const int warp_size = WARP_SIZE, const bool async_kv_preload = false,
    const bool q_h2 = false,
    // wip/fa-stage-chunking (TODO #114): the driven kernel supports the per-row PARTIAL contract, so
    // GGML_CUDA_FA_STAGE_CHUNK may launch this op one KV chunk at a time.  Only the MMA prefill kernel
    // passes true (the tile/vec kernels keep their single whole-prefix launch).
    const bool can_chunk = false,
    // Only the padded GQA-6 tile fold (block 05, GGML_HIP_FA_TILE_GQA6_FOLD) sets force_split: it pins the
    // decode/verify split P to the value the unfolded ncols2=2 tile kernel chooses, so the fold's KV
    // summation grouping stays the one the delivery's tile path already had.  Every ordinary launch keeps
    // force_split = false, and `if constexpr` compiles the override (and its argument) out.
    const int forced_parallel_blocks = 0
) {
    constexpr int ncols = ncols1 * ncols2;

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    const bool has_bias = ggml_flash_attn_ext_bias_is_indexed(dst);
    const ggml_tensor * bias_table   = has_bias ? dst->src[6] : nullptr;
    const ggml_tensor * bias_indices = has_bias ? dst->src[7] : nullptr;

    // with kv_rows the kernel iterates over the mask columns and reads K/V rows through kv_rows
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : K->ne[1];
    GGML_ASSERT(!kv_rows || !use_sparse);

    // V3 derived kq mask: present instead of the mask tensor above.
    const ggml_tensor * cell_pos = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS];
    const ggml_tensor * tok_lo   = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_LO];
    const ggml_tensor * tok_hi   = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_HI];

    ggml_tensor * KQV = dst;

    GGML_ASSERT(Q->type == GGML_TYPE_F32);
    GGML_ASSERT(KQV->type == GGML_TYPE_F32);

    GGML_ASSERT(Q->nb[0] == ggml_element_size(Q));
    GGML_ASSERT(K->nb[0] == ggml_element_size(K));
    GGML_ASSERT(V->nb[0] == ggml_element_size(V));

    GGML_ASSERT(!mask || mask->type == GGML_TYPE_F16);

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;

    // V4 / block 15: the MMA kernel can read a q8_0 (dequantize) or bf16 (convert) K/V cache while
    // staging its tiles, in which case the F16 staging copy (and the whole-cache conversion pass) is
    // skipped for that operand.  The predicates are shared with
    // ggml_cuda_flash_attn_ext_get_alloc_size, which sizes the node's scratch, so the two cannot
    // disagree on whether the scratch exists.
    // The kernel's own native reading capability per operand (D104: it is a property of the typed
    // instance, so the instance passes it in), intersected with the operand's PREDICATES
    // (ggml_cuda_fattn_kv_native_type: type, block-contiguous rows, head width, the env gate).  A
    // capability the operand does not qualify for is NONE, which sends that operand down the classic
    // F16 conversion -- so the node's scratch (ggml_cuda_flash_attn_ext_get_alloc_size, which asks the
    // same question through ggml_cuda_fattn_type_pair_compiled) is always reserved when it is used.
    // FATTN_KV_NATIVE_PER_OPERAND keeps the untyped caller's meaning: the operand decides.
    auto kv_native_of = [](const ggml_tensor * t, const int kv_native_cap) {
        const int asked = ggml_cuda_fattn_kv_native_type(t);
        if (kv_native_cap == FATTN_KV_NATIVE_PER_OPERAND) {
            return asked;
        }
        return asked == kv_native_cap ? kv_native_cap : FATTN_KV_NATIVE_NONE;
    };
    const int  kv_native_K  = !need_f16_K ? FATTN_KV_NATIVE_NONE : kv_native_of(K, kv_native_cap_K);
    const int  kv_native_V  = !need_f16_V ? FATTN_KV_NATIVE_NONE :
        (V_is_K_view ? kv_native_K : kv_native_of(V, kv_native_cap_V));

    // The native read is a decode/verify win: it removes the whole-cache F16 conversion that a
    // quantized source otherwise pays on *every* step (cost ~ n_kv, so it grows with depth) at the
    // price of dequantizing each tile in-kernel (cost ~ n_q * n_kv / ncols, amortised at prefill but
    // not at decode).  A prefill therefore stages instead -- the conversion is paid once for many
    // query rows and the tiles feed the cp_async pipeline -- and only the <= 8-row band reads the
    // raw cache.  The staging scratch for a native-capable operand is deliberately NOT part of the
    // node allocation (see ggml_cuda_flash_attn_ext_get_alloc_size, whose scratch is sized for the
    // reserve graph's n_kv = n_ctx), so it comes from the per-context arena instead (the captured
    // decode graph is native and needs no scratch at all; see the CAPTURE RULE below for the widths that
    // are captured AND stage).
    //
    // CAPTURE RULE (r326): the arena must never be grown from inside a graph capture -- `cudaMalloc` /
    // `cudaFree` are illegal there (CUDA returns cudaErrorStreamCaptureUnsupported; HIP's relaxed mode
    // tolerates them, which would be a per-runtime difference).  This used to be argued from "a
    // multi-token graph is never captured", which stopped being true when GGML_CUDA_GRAPH_MAX_TOKENS
    // (default 16) let 9..16-token graphs -- verifies, short prompts and prefill tails alike -- take the
    // graph path: above the <= 8-row band a native-capable operand STAGES, so such an op CAN be inside
    // a capture.  Two things make that safe: `ggml_backend_cuda_context::capturing` makes
    // `fattn_stage_try_get` return nullptr during a capture (the op reads the raw cache for that call,
    // same arithmetic and the same tokens), and a growth BETWEEN calls frees the old arena only after
    // `ggml_cuda_graph_mem_freed()`, so a capture that baked the old pointer is re-made before it is
    // read.  The arena stays outside the compute-graph reserve, the pool budget and --fit.
    //
    // A very deep prefill can bound the transient with GGML_CUDA_FA_STAGE_MAX_MB
    // (MiB per operand, 0 = unbounded); above it the native read is used.
    const size_t stage_max_bytes = ggml_cuda_fattn_stage_max_bytes();
    // Per-operand static cap: a transient larger than the cap is not staged at all (native read).
    const size_t stage_bytes_K = (size_t) ggml_nelements(K)*sizeof(half);
    const size_t stage_bytes_V = (size_t) ggml_nelements(V)*sizeof(half);
    const bool stage_cap_K = stage_max_bytes == 0 || stage_bytes_K <= stage_max_bytes;
    const bool stage_cap_V = stage_max_bytes == 0 || stage_bytes_V <= stage_max_bytes;
    // Prefill stages only where that actually wins.  On RDNA4/RDNA3_0 the whole-prefix F16 conversion
    // is paid once per ubatch and the tiles then feed the cp_async pipeline, which beats
    // re-dequantizing each tile once per query block (gfx1201 q8_0: pp150k 691 vs 661 native, pp32k
    // 1087 vs 1073).  RDNA3_5 (Strix Halo, unified LPDDR5) is the other way round at every depth, the
    // gap growing with it (gfx1151 9B q8_0 pp16k 1405 vs 1410, pp20k 1359 vs 1369, pp32k 1253 vs
    // 1266, pp65k 1043 vs 1059), so it keeps the native read at prefill too.
    const bool prefill_stages = !GGML_CUDA_CC_IS_RDNA3_5(cc);
    const bool native_width = Q->ne[1] <= 8 || !prefill_stages;

    // A native-capable operand that stages takes its scratch from the per-context, per-stream arena
    // rather than the generic CUDA pool.  The pool grows by exact fit and *retains* every distinct
    // size (the leg pool caches up to 256 buffers), and this request grows with the prefix, so a
    // long prefill would leave ~150 distinct buffers cached; the arena bounds the retained memory to
    // ~1.25x the largest requested size.  (The growth policy itself is not a performance lever --
    // measured pp150k 691.0 with an exact-fit realloc vs 691.4 with 25% growth.)
    //
    // The arena is grown on demand and its growth can fail when the device is nearly full -- e.g. a
    // llama-server --fit run whose target left less free memory than the deep-prefill transient needs
    // (the scratch is deliberately outside the compute-graph reserve, so the fit does not count it).
    // Rather than abort on that OOM, fall back to the native read for the operand(s) that would have
    // been staged: it is the same arithmetic the decode/verify band already uses, so this is a
    // prefill slowdown, never a correctness change, and it keeps the run inside the memory the fit
    // reserved.  The request covers both operands because they share the one arena buffer.
    const bool stage_wants_K = !native_width && stage_cap_K && kv_native_K != FATTN_KV_NATIVE_NONE;
    const bool stage_wants_V = !native_width && stage_cap_V && kv_native_V != FATTN_KV_NATIVE_NONE && !V_is_K_view;
    const size_t stage_req = (stage_wants_K ? stage_bytes_K : 0) + (stage_wants_V ? stage_bytes_V : 0);
    // Issue #138: the eventual full size of the staging arena is known from the F16 size of the K/V
    // view roots, capped per operand by GGML_CUDA_FA_STAGE_MAX_MB exactly as the request is.  It is
    // passed as a CEILING on the arena's growth: on Windows/WDDM every freed step of the 1.25x
    // growth ladder stays committed against the process (~5x the final arena over a deep prefill),
    // so a growth jumps towards this size instead of climbing.  It must not be treated as a target
    // for the first tiny request, though -- see `fattn_stage_try_get` and issue #237.  With an
    // unbounded cap (=0) no hint is passed: the full root can be many GiB and the ladder stays the
    // safer growth path there.
    size_t stage_hint = 0;
    if (stage_req != 0 && stage_max_bytes != 0) {
        auto full_bytes = [stage_max_bytes](const ggml_tensor * t) {
            const ggml_tensor * root = t->view_src != nullptr ? t->view_src : t;
            return std::min((size_t) ggml_nelements(root)*sizeof(half), stage_max_bytes);
        };
        stage_hint = (stage_wants_K ? full_bytes(K) : 0) + (stage_wants_V ? full_bytes(V) : 0);
    }
    // ---------------------------------------------------------------------------------------------
    // wip/fa-stage-chunking (TODO #114): KV-chunked prefill staging.
    //
    // The staging arena holds an F16 copy of the K/V rows this op reads, and a single launch whose
    // blocks walk the whole KV extent needs all of them at once -- so it is O(prefix), which is what
    // ladders, strands (issue #138) and over-commits (issue #237).  With the MMA kernel's per-row
    // PARTIAL contract (see `flash_attn_ext_f16`'s `kv_partial_meta`) the prefill can instead be
    // launched once per KV chunk over a small ring and merged here with an online softmax, so the
    // staged memory is O(chunk_rows) at any depth.
    //
    //   GGML_CUDA_FA_STAGE_CHUNK=<rows>   rows per chunk; 0/unset = off = the whole-prefix arena.
    //
    // Only the staged, non-sparse, MMA-driven prefill is chunked (`can_chunk`): the tile kernel and
    // the QSA path keep their single launch, and the decode/verify band never stages at all.
    static const int64_t chunk_rows_env = []() {
        const char * e = getenv("GGML_CUDA_FA_STAGE_CHUNK");
        return e != nullptr ? (int64_t) atoll(e) : (int64_t) 0;
    }();
    // Chunks are whole FATTN_KQ_STRIDE and nbatch_fa multiples so the two exactly-sliceable absolute-KV
    // optimizations (the masked-group bitmap index and the KV_max bound) stay exact per chunk.
    const int64_t chunk_align = [](int64_t a, int64_t b) {
        const int64_t ta = a, tb = b;
        while (b != 0) { const int64_t t = a % b; a = b; b = t; }
        return ta/a*tb;
    }(FATTN_KQ_STRIDE, nbatch_fa);
    const bool chunk_types_ok =
        K->type != GGML_TYPE_F16 && ggml_get_to_fp16_nc_cuda(K->type) != nullptr &&
        (V_is_K_view || (V->type != GGML_TYPE_F16 && ggml_get_to_fp16_nc_cuda(V->type) != nullptr));
    int64_t chunk_rows = 0;
    if (chunk_rows_env > 0 && can_chunk && chunk_types_ok && !native_width && !use_sparse &&
            stage_req != 0 && stage_cap_K && stage_cap_V) {
        chunk_rows = std::max<int64_t>(chunk_align, (chunk_rows_env/chunk_align)*chunk_align);
        chunk_rows = std::min<int64_t>(chunk_rows, K->ne[1]);
        // Only chunk when it actually bounds the arena: with one chunk the ring would be the prefix
        // anyway (and the partial contract + finalize would be pure overhead).
        if (2*chunk_rows > K->ne[1]) {
            chunk_rows = 0;
        }
    }
    bool chunk = chunk_rows > 0;
    // The ring: `chunk_slots` slots of `chunk_rows` F16 rows per staged operand, served by the SAME
    // arena call as the whole-prefix request (so the slab's wide-aux home, --fit accounting and
    // GGML_CUDA_SLAB_STATS keep working and the arena simply never needs to be larger than the ring).
    // ONE slot suffices: the conversion of chunk c+1 and the launch of chunk c are enqueued in that
    // order on the main stream, so the slot cannot be overwritten while the launch that reads it is
    // still in flight.  (A second slot is what an overlapped copy-stream conversion would need.)
    const int chunk_slots = 1;
    size_t ring_bytes = 0;
    if (chunk) {
        const size_t rows_K = (size_t) K->ne[0]*K->ne[2]*K->ne[3];
        const size_t rows_V = V_is_K_view ? 0 : (size_t) V->ne[0]*V->ne[2]*V->ne[3];
        ring_bytes = (size_t) chunk_slots * (size_t) chunk_rows * (rows_K + rows_V) * sizeof(half);
    }
    char * stage_buf = nullptr;
    if (chunk) {
        stage_buf = (char *) ctx.fattn_stage_try_get(ctx.curr_stream_no, ring_bytes, 0);
        if (stage_buf == nullptr) {
            chunk = false; // no room for the ring: fall back to the whole-prefix arena path
        }
    }
    if (!chunk && stage_req != 0) {
        stage_buf = (char *) ctx.fattn_stage_try_get(ctx.curr_stream_no, stage_req, stage_hint);
    }
    // Visibility: llama-bench installs a null log callback, so use llama-cli -v (see
    // wip/fa-stage-chunking/FINDINGS-2026-10-27-m0.md §F0).  Latched: this runs on every launch (issue #273 audit).
    static const bool chunk_debug = getenv("GGML_CUDA_FA_STAGE_CHUNK_DEBUG") != nullptr;
    if (chunk_debug && chunk && chunk_rows < K->ne[1]) {
        static int dbg = 0;
        if (dbg < 32) {
            dbg++;
            GGML_LOG_WARN("FA_CHUNK n_q=%lld n_kv=%lld rows=%lld align=%lld chunks=%lld ring=%.1f MiB chunk=%d nbatch_fa=%d\n",
                (long long) Q->ne[1], (long long) K->ne[1], (long long) chunk_rows, (long long) chunk_align,
                (long long) (chunk ? (K->ne[1] + chunk_rows - 1)/chunk_rows : 0),
                (double) ring_bytes/1048576.0, (int) chunk, nbatch_fa);
        }
    }
    const bool stage_ok = stage_buf != nullptr;
    const bool use_native_K = (native_width || !stage_ok || !stage_cap_K) && kv_native_K != FATTN_KV_NATIVE_NONE;
    // A V that is a view of K is the same cache data: it must follow K's staging decision rather than
    // take its own (stage_V below is then false and K_f16_stage is reused).
    const bool use_native_V = V_is_K_view ? use_native_K :
        ((native_width || !stage_ok || !stage_cap_V) && kv_native_V != FATTN_KV_NATIVE_NONE);
    const bool stage_K = kv_native_K != FATTN_KV_NATIVE_NONE && !use_native_K;
    const bool stage_V = kv_native_V != FATTN_KV_NATIVE_NONE && !use_native_V && !V_is_K_view;

    // The kernel reads what the launcher staged: when an operand is staged (a native-capable type
    // above the decode/verify band), it must be told FATTN_KV_NATIVE_NONE so it reads the F16 copy
    // instead of the raw cache (otherwise the staging pass is paid *and* the tiles are dequantized).
    const int kv_native_kernel_K = use_native_K ? kv_native_K : FATTN_KV_NATIVE_NONE;
    const int kv_native_kernel_V = use_native_V ? kv_native_V : FATTN_KV_NATIVE_NONE;

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(KQV,
            need_f16_K && !use_native_K && !stage_K,
            need_f16_V && !use_native_V && !stage_V,
            // Same predicate as ggml_cuda_flash_attn_ext_get_alloc_size: the guard tail exists iff
            // the node reserved it, and it is appended after both operands, so the .K/.V offsets
            // this call returns are unaffected either way.
            GGML_CUDA_CC_IS_RDNA2(cc));

    half * K_f16_stage = nullptr;
    half * V_f16_stage = nullptr;
    if (stage_K || stage_V) {
        GGML_ASSERT(stage_buf != nullptr);
        const size_t nK = stage_K ? stage_bytes_K : 0;
        K_f16_stage = (half *) stage_buf;
        V_f16_stage = (half *) (stage_buf + nK);
    }

    // The pool buffers are freed in reverse declaration order, and the VMM pool (GGML_HIP_NO_VMM=OFF / CUDA)
    // requires that to be the reverse of the allocation order: declare them in the order they are allocated
    // (KV_max, kq_blocks, then dst_tmp / dst_tmp_meta).  kq_blocks used to be declared last although it is
    // allocated before dst_tmp_meta, which asserted in ggml_cuda_pool_vmm::free (issue #76).
    ggml_cuda_pool_alloc<int>      KV_max(pool);
    ggml_cuda_pool_alloc<uint32_t> kq_blocks(pool);
    ggml_cuda_pool_alloc<float>    dst_tmp(pool);
    ggml_cuda_pool_alloc<float2>   dst_tmp_meta(pool);
    ggml_cuda_pool_alloc<half2>    Q_h2(pool);

    const char * K_data = (const char *) K->data;
    size_t nb11 = K->nb[1];
    size_t nb12 = K->nb[2];
    size_t nb13 = K->nb[3];

    const char * V_data = (const char *) V->data;
    size_t nb21 = V->nb[1];
    size_t nb22 = V->nb[2];
    size_t nb23 = V->nb[3];

    // wip/adaptive-kv-stream-comparison S3 (DESIGN §4 S3): PREFILL reads the stage too.
    //
    // At prefill neither operand is native (`native_width` is false above the 8-row band), so the launcher converts
    // the whole K/V prefix into the F16 arena -- and that convert reads the region's own VA, i.e. the spill, over
    // PCIe, unhidden, from a kernel.  The stage already holds a byte copy of the region's spilled PREFIX (filled
    // from the pinned mirror by the copy engine, one KV layer ahead), and it is laid out with the tensor's own
    // strides, so it is a drop-in source for rows [0, n_stage) and the convert is two calls per plane with
    // adjusted ne[1] -- no new kernel, no new layout.
    //
    // `begin` is called HERE rather than just before the launch because the convert below READS the slot: the wait
    // it enqueues must precede the convert, not just the kernel.  The overlap is unchanged -- the slot's fill was
    // issued at the previous FA layer's `end` -- so the wait is normally already satisfied.  A launch that reads
    // an operand NATIVELY keeps its `begin` at the launch (below), where the wait belongs.
    fattn_kv_stage_t kv_stage;
    bool kv_staged = false;
    const bool stage_prefill = !chunk && (stage_K || stage_V) && kv_stage_prefill_on();
    if (stage_prefill) {
        kv_staged = ggml_cuda_kv_stage_begin(ctx, K->data, V_is_K_view ? K->data : V->data,
                                             n_kv_cols, &kv_stage.K, &kv_stage.V, &kv_stage.n_rows);
    }

    if (need_f16_K && K->type != GGML_TYPE_F16 && !use_native_K && !chunk) {
        const size_t bs = ggml_blck_size(K->type);
        const size_t ts = ggml_type_size(K->type);

        half * K_f16;
        if (stage_K) {
            K_f16 = K_f16_stage;
        } else {
            GGML_ASSERT(f16_extra.K != 0);
            K_f16 = (half *) f16_extra.K;
        }
        if (ggml_is_contiguously_allocated(K) && kv_stage_ns(K, kv_staged ? kv_stage.K : nullptr, kv_stage.n_rows) == 0) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
            to_fp16(K_data, K_f16, ggml_nelements(K), main_stream);

            nb11 = nb11*bs*sizeof(half)/ts;
            nb12 = nb12*bs*sizeof(half)/ts;
            nb13 = nb13*bs*sizeof(half)/ts;
        } else {
            // Per (head, stream) PLANE, and within a plane one call per span: rows [0, n_stage) from the device
            // stage, rows [n_stage, ne1) from the region.  The stage holds the region's bytes verbatim for the
            // staged prefix (the copy engine copies `lead_rows * nb1` per stream), so both spans take the SAME
            // source strides and only the base and the row count differ.  The arena is dense, so a plane's rows
            // start at `y`, and the second span starts `n_stage` rows in.
            GGML_ASSERT(K->nb[0] == ts);
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
            GGML_ASSERT(to_fp16 != nullptr);
            const int64_t s01 = nb11 / ts;
            const int64_t s02 = nb12 / ts;
            const int64_t s03 = nb13 / ts;
            const int64_t ns  = kv_stage_ns(K, kv_staged ? kv_stage.K : nullptr, kv_stage.n_rows);
            const int64_t ne0 = K->ne[0], ne1 = K->ne[1], ne2 = K->ne[2], ne3 = K->ne[3];
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                for (int64_t i2 = 0; i2 < ne2; ++i2) {
                    half * y = K_f16 + (size_t) ((i3*ne2 + i2)*ne1*ne0);
                    const char * xr = (const char *) K->data + i3*K->nb[3] + i2*K->nb[2];
                    if (ns > 0) {
                        // the staged prefix: same offsets inside the row, so the plane base is the stage base
                        // plus the head's offset within the row (`nb2`), which stays inside the staged span
                        const char * xs = kv_stage.K + i3*K->nb[3] + i2*K->nb[2];
                        to_fp16(xs, y, ne0, ns, 1, 1, s01, s02, s03, main_stream);
                    }
                    if (ns < ne1) {
                        to_fp16(xr + (size_t) ns*K->nb[1], y + (size_t) ns*ne0, ne0, ne1 - ns, 1, 1,
                                s01, s02, s03, main_stream);
                    }
                }
            }

            nb11 = K->ne[0] * sizeof(half);
            nb12 = K->ne[1] * nb11;
            nb13 = K->ne[2] * nb12;
        }
        K_data = (char *) K_f16;
    }

    if (need_f16_V && V->type != GGML_TYPE_F16 && !use_native_V && !chunk) {
        if (V_is_K_view) {
            V_data = K_data;
            nb21   = nb11;
            nb22   = nb12;
            nb23   = nb13;
        } else {
            const size_t bs = ggml_blck_size(V->type);
            const size_t ts = ggml_type_size(V->type);

            half * V_f16;
            if (stage_V) {
                V_f16 = V_f16_stage;
            } else {
                GGML_ASSERT(f16_extra.V != 0);
                V_f16 = (half *) f16_extra.V;
            }
            if (ggml_is_contiguously_allocated(V) && kv_stage_ns(V, kv_staged ? kv_stage.V : nullptr, kv_stage.n_rows) == 0) {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
                to_fp16(V_data, V_f16, ggml_nelements(V), main_stream);
                V_data = (char *) V_f16;

                nb21 = nb21*bs*sizeof(half)/ts;
                nb22 = nb22*bs*sizeof(half)/ts;
                nb23 = nb23*bs*sizeof(half)/ts;
            } else {
                // Same two-span split as K above (S3): [0, n_stage) from the stage, [n_stage, ne1) from the region.
                GGML_ASSERT(V->nb[0] == ts);
                to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
                GGML_ASSERT(to_fp16 != nullptr);
                const int64_t s01 = nb21 / ts;
                const int64_t s02 = nb22 / ts;
                const int64_t s03 = nb23 / ts;
                const int64_t ns  = kv_stage_ns(V, kv_staged ? kv_stage.V : nullptr, kv_stage.n_rows);
                const int64_t ne0 = V->ne[0], ne1 = V->ne[1], ne2 = V->ne[2], ne3 = V->ne[3];
                for (int64_t i3 = 0; i3 < ne3; ++i3) {
                    for (int64_t i2 = 0; i2 < ne2; ++i2) {
                        half * y = V_f16 + (size_t) ((i3*ne2 + i2)*ne1*ne0);
                        const char * xr = (const char *) V->data + i3*V->nb[3] + i2*V->nb[2];
                        if (ns > 0) {
                            const char * xs = kv_stage.V + i3*V->nb[3] + i2*V->nb[2];
                            to_fp16(xs, y, ne0, ns, 1, 1, s01, s02, s03, main_stream);
                        }
                        if (ns < ne1) {
                            to_fp16(xr + (size_t) ns*V->nb[1], y + (size_t) ns*ne0, ne0, ne1 - ns, 1, 1,
                                    s01, s02, s03, main_stream);
                        }
                    }
                }

                nb21 = V->ne[0] * sizeof(half);
                nb22 = V->ne[1] * nb21;
                nb23 = V->ne[2] * nb22;
            }
            V_data = (char *) V_f16;
        }
    }

    GGML_ASSERT(nb11 % sizeof(T_K_stride) == 0);
    GGML_ASSERT(nb12 % sizeof(T_K_stride) == 0);
    GGML_ASSERT(nb13 % sizeof(T_K_stride) == 0);

    GGML_ASSERT(nb21 % sizeof(T_V_stride) == 0);
    GGML_ASSERT(nb22 % sizeof(T_V_stride) == 0);
    GGML_ASSERT(nb23 % sizeof(T_V_stride) == 0);

    const int ntiles_x     = ((Q->ne[1] + ncols1 - 1) / ncols1);
    const int gqa_ratio    = Q->ne[2] / K->ne[2];
    const int ntiles_z_gqa = ((gqa_ratio + ncols2 - 1) / ncols2);
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * K->ne[2] * Q->ne[3];

    // sparse: a query tile of ncols1 queries shares one index list, the union of the queries' visible columns
    int32_t n_kv_max = 0;
    if (use_sparse) {
        GGML_ASSERT(mask != nullptr);
        const int32_t n_kv_max_query = ggml_get_op_params_i32(KQV, 4);
        GGML_ASSERT(n_kv_max_query > 0);
        n_kv_max = std::min<int64_t>(K->ne[1], int64_t(ncols1)*n_kv_max_query);

        const size_t n_lists = size_t(ntiles_x) * mask->ne[3];

        KV_max.alloc(size_t(n_kv_max)*n_lists + n_lists);
        ggml_cuda_flash_attn_ext_compact_mask(mask, KV_max.ptr, KV_max.ptr + size_t(n_kv_max)*n_lists, Q->ne[1], ncols1, n_kv_max, main_stream);
    }

    // Optional optimization where the mask is scanned to determine whether part of the calculation can be skipped.
    // Only worth the overhead if there is at lease one FATTN_KQ_STRIDE x FATTN_KQ_STRIDE square to be skipped or
    //     multiple sequences of possibly different lengths, or kv_rows lists that end with padding.
    // The scan reads ncols1 mask rows per tile, including the last tile.
    const bool scan_mask = !has_bias && !use_sparse && mask && mask->ne[2] == 1 && mask->ne[1]/ncols1 >= ntiles_x &&
        n_kv_cols % FATTN_KQ_STRIDE == 0 && (Q->ne[1] >= 1024 || Q->ne[3] > 1 || kv_rows);
    if (scan_mask) {
        const int64_t s31 = mask->nb[1] / sizeof(half2);
        const int64_t s33 = mask->nb[3] / sizeof(half2);

        const dim3 blocks_num_KV_max(ntiles_x, Q->ne[3], 1);
        const dim3 block_dim_KV_max(FATTN_KQ_STRIDE/2, 1, 1);

        const int ne_KV_max = blocks_num_KV_max.x*blocks_num_KV_max.y;
        const int iter_k = n_kv_cols / FATTN_KQ_STRIDE;

        KV_max.alloc(ne_KV_max);
        ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_KV_max, block_dim_KV_max, 0, main_stream);
        ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, launch_params,
            (const half2 *) mask->data, KV_max.ptr, iter_k, s31, s33);
        CUDA_CHECK(cudaGetLastError());
    }

    // K/V are shared by all slices when read through kv_rows
    if (kv_rows) {
        nb13 = 0;
        nb23 = 0;
    }

    // Fully-masked KV-group skip (issue #48 / upstream #28495).  A unified KV cache keeps the other
    // slots' cells inside the attention range; they are all -INF for this sequence but the kernels
    // used to process every one of them, which made a concurrent prefill pay up to ~2x.  Skipping a
    // group that is fully masked for every query row of a tile is exact (it only contributes zeros to
    // the online softmax), so this is a bit-identical optimization.  There are two producers:
    //
    //  - derived mask (single-sequence prefill): the per-cell visibility is known on the host, so the
    //    launcher classifies groups into a batch-wide bitmap (flash_attn_kq_derived_blocks).
    //  - packed mask (multi-sequence prefill, e.g. continuous batching): different rows of a tile can
    //    belong to different sequences, so a batch-wide test cannot work; a GPU prepass scans the
    //    mask and classifies every (stream, query tile, group) pair (flash_attn_mask_to_KV_blocks).
    // Both layouts are consumed by the kernel through the one `kq_blocks` argument; the kernel tells
    // them apart by `mask == nullptr` (derived is batch-wide, packed is per tile).
    const bool kq_skip_ok =
        !use_sparse &&
        GGML_CUDA_CC_IS_AMD(cc) &&
        (FATTN_KQ_STRIDE % nbatch_fa) == 0 &&
        ggml_cuda_fattn_kq_block_skip_enabled();
    const bool kq_block_skip_derived =
        kq_skip_ok && cell_pos != nullptr && tok_lo != nullptr && tok_hi != nullptr;
    // The decode/verify band (ggml_cuda_fattn_band_wmma_applies) gets the packed bitmap as well
    // (GGML_CUDA_FA_BAND_SKIP): it keeps its round-robin KV split and only leaves out the iterations
    // whose logits are all -INF for every query row of its tile.  Band-only on purpose -- the
    // predicate is the band's (RDNA4, head 256, the folded GQA group), so every other decode kernel
    // keeps the pre-change behaviour.  Evaluated once: the 2-D launch below must not disagree.
    // The 128-dim half of the band's 2-D fast path is compiled only into the ncols1 <= 4 instances (see the
    // `if constexpr` in flash_attn_ext_f16), because a 128-dim head takes the band's 32-column block for every
    // query width.  The dispatch can only pick 2 or 4 today, but a 2-D launch with ncols1 = 8 would fall through
    // to the ordinary stream-k path while gridDim.y is still P > 1, so the instance is part of the gate.
    const bool band_wmma = ncols2 == 8 && ggml_cuda_fattn_band_wmma_applies(cc, KQV) &&
        (Q->ne[0] == 256 || ncols1 <= 4);
    const bool band_skip = band_wmma && ggml_cuda_fattn_band_skip_enabled();
    // prefill, and the band when band_skip: the packed mask is the only form that can serve a batch
    // holding several slots (each tile is classified against its own rows).
    const bool kq_block_skip_packed =
        kq_skip_ok && cell_pos == nullptr && mask != nullptr && (Q->ne[1] > 8 || band_skip) &&
        K->ne[1] % FATTN_KQ_STRIDE == 0;

    const uint32_t * kq_blocks_arg = nullptr;

    if (kq_block_skip_derived) {
        const int64_t n_kv = K->ne[1];
        GGML_ASSERT(cell_pos->ne[0] == n_kv);
        GGML_ASSERT(tok_lo->ne[0] == Q->ne[1]);
        GGML_ASSERT(tok_hi->ne[0] == Q->ne[1]);

        const int n_groups = (int) ((n_kv + FATTN_KQ_STRIDE - 1) / FATTN_KQ_STRIDE);
        const int n_words  = (n_groups + 31) / 32;

        const int n_blocks = (n_words + FATTN_KQ_BLOCK_THREADS - 1) / FATTN_KQ_BLOCK_THREADS;

        // The batch-wide visibility window is derived inside the kernel: `tok_lo`/`tok_hi` here are
        // device tensors (the scheduler copies the host graph inputs), so they must not be
        // dereferenced on the host (issue #53).
        kq_blocks.alloc(n_words);
        ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
            dim3(n_blocks, 1, 1), dim3(FATTN_KQ_BLOCK_THREADS, 1, 1), 0, main_stream);
        ggml_cuda_kernel_launch(flash_attn_kq_derived_blocks, launch_params,
            (const int *) cell_pos->data,
            (const int *) tok_lo->data, (const int *) tok_hi->data, (int) Q->ne[1],
            kq_blocks.ptr, (int) n_kv, n_groups);
        CUDA_CHECK(cudaGetLastError());

        kq_blocks_arg = kq_blocks.ptr;
    } else if (kq_block_skip_packed) {
        // The packed bitmap classifies the mask's own columns, which are the compacted cells of the
        // kv_rows form when it is in use (the kernel's iter_k follows the same count): `K->ne[1]` is
        // the whole cache there, so it would assert here and ask for the wrong number of groups.
        // Without kv_rows the two are the same value.
        GGML_ASSERT(mask->ne[0] == n_kv_cols);

        const int n_kv           = (int) n_kv_cols;
        const int n_groups       = n_kv / FATTN_KQ_STRIDE;
        const int words_per_tile = (n_groups + 31) / 32;
        const int n_streams      = (int) Q->ne[3];
        const int n_mask_streams = (int) mask->ne[3];
        const int64_t s31        = mask->nb[1] / sizeof(half);
        const int64_t s33        = mask->nb[3] / sizeof(half);

        const int64_t n_words_total = int64_t(n_streams)*ntiles_x*words_per_tile;
        // One bitmap per graph evaluation: the first layer builds it, the rest read it (default off, see
        // ggml_cuda_fattn_kq_blocks_reuse in fattn-common.cuh).  Anything the shared buffer cannot serve is built into
        // the pooled allocation exactly as before, so a declined site costs the pre-change launches and nothing else.
        const int64_t reuse_key[8] = { n_kv, Q->ne[1], s31, s33, ntiles_x, n_streams, n_mask_streams, ncols1 };
        bool built = true;
        uint32_t * blocks = ggml_cuda_fattn_kq_blocks_reuse(ctx, mask, reuse_key, (size_t) n_words_total, main_stream, built);
        if (blocks == nullptr) {
            kq_blocks.alloc(n_words_total);
            blocks = kq_blocks.ptr;
        }

        if (built) {
            CUDA_CHECK(cudaMemsetAsync(blocks, 0, n_words_total*sizeof(uint32_t), main_stream));

            constexpr int n_threads = 256;
            const int64_t n_warps = int64_t(n_streams)*ntiles_x*n_groups;
            const int n_blocks = (int) ((n_warps*WARP_SIZE + n_threads - 1) / n_threads);

            ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
                dim3(n_blocks, 1, 1), dim3(n_threads, 1, 1), 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_mask_to_KV_blocks<ncols1>, launch_params,
                (const half *) mask->data, blocks, n_kv, (int) Q->ne[1], s31, s33,
                ntiles_x, n_groups, n_streams, n_mask_streams);
            CUDA_CHECK(cudaGetLastError());
        }

        kq_blocks_arg = blocks;
    }

    // The fully-masked KV-group bitmap's PACKED layout is indexed per (stream, query tile) with a word
    // count derived from the launched KV length, so it cannot be sliced by a chunk start: a chunked
    // launch disables it (the derived/batch-wide layout, which is what a single-sequence prefill uses,
    // is sliced exactly by `kv_start`).  Threading the whole-op word count is the follow-up.
    if (chunk && mask != nullptr) {
        kq_blocks_arg = nullptr;
    }

    const int * kv_max_arg = KV_max.ptr;

    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1; // Max. number of active blocks limited by occupancy.
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared));
#ifdef GGML_USE_HIP
    // HIP's occupancy calculator assumes regsPerMultiprocessor = 32768 on RDNA2, a quarter of a
    // WGP's real register file (4 SIMDs x 1024 VGPRs x 32 lanes in wave32). It therefore reports 0
    // blocks for kernels above 128 VGPRs that the hardware runs, and too few blocks for the rest,
    // which starves the KV-split decode kernels of parallelism. Compute it from the kernel's
    // registers and LDS against the WGP instead.
    if (GGML_CUDA_CC_IS_RDNA2(cc) && warp_size == 32) {
        hipFuncAttributes attr;
        CUDA_CHECK(hipFuncGetAttributes(&attr, (const void *) fattn_kernel));
        const int nthreads        = block_dim.x * block_dim.y * block_dim.z;
        const int waves_per_block = (nthreads + warp_size - 1) / warp_size;
        const int vgprs           = std::max(8, (attr.numRegs + 7) / 8 * 8);
        // at most 8 waves/SIMD: measured on the split-KV decode kernels, more resident blocks than
        // that (e.g. 22 instead of 16 for a 2-wave block) choose a worse KV split and run slower
        const int waves_per_simd  = std::min(8, 1024 / vgprs);
        const size_t lds          = attr.sharedSizeBytes + nbytes_shared;
        int blocks = 4*waves_per_simd / waves_per_block;
        if (lds > 0) {
            blocks = std::min(blocks, int((128*1024) / lds));
        }
        if (attr.maxThreadsPerBlock >= nthreads && blocks > max_blocks_per_sm) {
            max_blocks_per_sm = blocks;
        }
    }
#endif // GGML_USE_HIP
    GGML_ASSERT(max_blocks_per_sm > 0);
    int parallel_blocks = max_blocks_per_sm;

    const int64_t n_kv = use_sparse ? n_kv_max : n_kv_cols;
    const int ntiles_KV = (n_kv + nbatch_fa - 1) / nbatch_fa; // Max. number of parallel blocks limited by KV cache length.

    dim3 blocks_num;
    if (chunk) {
        // wip/fa-stage-chunking: the chunk loop computes its own stream-K grid per chunk and sizes its
        // own scratch (see the chunk branch before the launch); nothing here applies.
    } else if (stream_k) {
        // Stream-K splits the work before the mask scan is applied, so skipped KV tiles make the blocks uneven.
        const bool prefer_whole_tiles = GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10 && async_kv_preload && scan_mask;

        auto should_use_stream_k = [prefer_whole_tiles](const int cc, const int ntiles_dst, const int max_blocks, const int DKQ) {
            const int tiles_nwaves             = (ntiles_dst + max_blocks - 1) / max_blocks;
            const int tiles_efficiency_percent = 100 * ntiles_dst / (max_blocks*tiles_nwaves);

            if (prefer_whole_tiles && tiles_efficiency_percent >= 75) {
                return false;
            }
            if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                return true;
            }
            if (amd_wmma_available(cc) && DKQ == 64) {
                return true; // TODO better configuration
            }
            return tiles_efficiency_percent < 75;
        };

        const int  max_blocks   = max_blocks_per_sm*nsm;
        const bool use_stream_k = should_use_stream_k(cc, ntiles_dst, max_blocks, Q->ne[0]);

        blocks_num.x = ntiles_dst;
        blocks_num.y = 1;
        blocks_num.z = 1;

        // In the decode/verify band the KV of every output tile is split over a fixed number P of
        // blocks that take the nbatch_fa-row KV iterations round-robin (block i processes iterations
        // i, i+P, i+2P, ...; launched as gridDim = (ntiles_dst, P)), like the tile kernel's
        // parallel_blocks.  P depends only on the device (nsm) or an explicit override, never on n_q
        // or on the KV length, so a given KV iteration always lands in the same block at the same
        // position of its accumulation order: a longer KV (a verify batch that crossed a 256-row
        // padding boundary) only appends iterations that are fully masked for the earlier query rows,
        // which are exact no-ops, and the uniform fixup combines the P partials in a fixed order.
        // The band is a 2-D launch whose fast path only exists for ncols2 == 8, so the template
        // parameter must be part of the gate: if the dispatcher ever picked a different ncols2 this
        // would fall back to the ordinary stream-k path instead of launching a mismatched grid.
        // band_wmma is the evaluation the group-skip gate above reads, so the two cannot disagree.

        if (band_wmma) {
            // P (the fixup period / blocks per output tile) is a device and SHAPE constant: it targets
            // ~16 warps in flight per SM, so it scales with how many output tiles this device's slice
            // of the split actually gets.  See ggml_cuda_fattn_band_wmma_split; r316's flat nsm/2 is
            // its floor (and is what the 4-tile shape it was measured on still gets).
            // benchmarks/2026-11-18-band-fixup-period.md, benchmarks/2026-11-19-band-split-blocks-per-sm.md.
            const int P = ggml_cuda_fattn_band_wmma_split(dst, ntiles_z_gqa * K->ne[2] * Q->ne[3], nwarps);
            blocks_num.x = ntiles_dst;
            blocks_num.y = P;
        } else if(use_stream_k) {
            const int nblocks_stream_k_raw = std::min(max_blocks, ntiles_KV*ntiles_dst);
            // Round down to a multiple of ntiles_dst so that each output tile gets the same number of blocks (avoids fixup).
            // Only do this if the occupancy loss from rounding is acceptable.
            const int nblocks_stream_k_rounded = (nblocks_stream_k_raw / ntiles_dst) * ntiles_dst;
            const int max_efficiency_loss_percent = 5;
            const int efficiency_loss_percent = nblocks_stream_k_rounded > 0
                ? 100 * (nblocks_stream_k_raw - nblocks_stream_k_rounded) / nblocks_stream_k_raw
                : 100;
            const int nblocks_stream_k = efficiency_loss_percent <= max_efficiency_loss_percent
                ? nblocks_stream_k_rounded
                : nblocks_stream_k_raw;

            blocks_num.x = nblocks_stream_k;
        }

        const int nblocks_total = blocks_num.x * blocks_num.y; // blocks_num.y > 1 only in the band
        if (ntiles_dst % nblocks_total != 0) { // Fixup is only needed if the SMs work on fractional tiles.
            dst_tmp_meta.alloc((size_t(nblocks_total) * ncols * (2 + DV/2)));
        }
    } else {
        // parallel_blocks must not be larger than what the tensor size allows:
        parallel_blocks = std::min(parallel_blocks, ntiles_KV);

        // Decode and speculative verify batches (n_q <= 8) must use a query-width-
        // independent KV split: ntiles_dst is a function of Q->ne[1]
        // (ntiles_x = ceil(Q->ne[1]/ncols1)), so n_q=3 and n_q=5 would otherwise
        // feed different partial sums into the online-softmax/PV combine, drift the
        // logits in the last bits and flip greedy near-ties (issue #25).  Evaluate
        // the heuristic as if n_q == 1 so every small batch agrees.
        //
        // The band must also use a KV-LENGTH-independent split (issue #330).  Block b owns the KV
        // iterations b, b+P, b+2P, ..., and flash_attn_combine_results adds the P partials in block
        // order, so P IS the summation order: changing P re-groups real iterations and moves the last
        // bits.  `ntiles_KV` is built from `K->ne[1]`, the KV cache's PADDED USED extent
        // (llama_kv_cache::get_n_kv: GGML_PAD(used, 256)), and a verify batch carries W-1 more rows than
        // the decode that produced the same state, so its padded extent steps over a 256-cell boundary
        // one step earlier -- at that one step the efficiency search below picked a different P for the
        // verify than for the plain decode of the same row, and a greedy near-tie flipped (measured on
        // 3 devices `-sm tensor`: 5630, padded 5632 against 5888).  So pin P for the band to the value
        // the search reaches at saturation (one full wave, a device/width constant) and let a shorter
        // cache only take FEWER parallel blocks: then every block owns at most one KV iteration (the
        // order is ascending KV) and the extra trailing partials are neutral, which the combine adds as
        // exactly 0.  The band's own kernel already pins its P for the same reason (a device/shape
        // constant, `ggml_cuda_fattn_band_wmma_split`, r316/r322).
        const bool decode_verify_band = Q->ne[1] <= 8;
        const int ntiles_dst_eff = decode_verify_band ? (ntiles_z_gqa * K->ne[2] * Q->ne[3]) : ntiles_dst;

        // If ntiles_total % blocks_per_wave != 0 then some efficiency is lost due to tail effects.
        // Test whether parallel_blocks can be set to a higher value for better efficiency.
        const int blocks_per_wave = nsm * max_blocks_per_sm;
        const auto pick_parallel_blocks = [&](const int limit) {
            int pb = std::min(max_blocks_per_sm, limit);
            int nwaves_best = 0;
            int efficiency_percent_best = 0;
            for (int parallel_blocks_test = pb; parallel_blocks_test <= limit; ++parallel_blocks_test) {
                const int nblocks_total = ntiles_dst_eff * parallel_blocks_test;
                const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
                const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);

                // Stop trying configurations with more waves if we already have good efficiency to avoid excessive overhead.
                if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
                    break;
                }

                if (efficiency_percent > efficiency_percent_best) {
                    nwaves_best = nwaves;
                    efficiency_percent_best = efficiency_percent;
                    pb = parallel_blocks_test;
                }
            }
            return pb;
        };
        // GGML_CUDA_FA_SPLIT_CONST=0 restores the old ntiles_KV-driven search (the A/B arm for issue #330;
        // it is the path that lets a verify batch and the same row's decode choose different splits).
        static const bool split_const = [] {
            const char * e = getenv("GGML_CUDA_FA_SPLIT_CONST");
            return e == nullptr || atoi(e) != 0;
        }();
        if constexpr (force_split) {
            // The padded GQA-6 fold: the split the unfolded ncols2=2 kernel would have chosen for this
            // shape (computed by the fold's launcher from the UNFOLDED tile geometry -- one padded block
            // per six-head group has a third of the destination tiles, so its own P would differ).
            parallel_blocks = std::min(forced_parallel_blocks, ntiles_KV);
        } else if (decode_verify_band && split_const) {
            // one full wave is the saturation point the search would reach at any depth past it
            parallel_blocks = std::min(pick_parallel_blocks(blocks_per_wave), ntiles_KV);
        } else {
            parallel_blocks = std::min(pick_parallel_blocks(ntiles_KV), ntiles_KV);
        }

        blocks_num.x = ntiles_x;
        blocks_num.y = parallel_blocks;
        blocks_num.z = ntiles_z_gqa*K->ne[2]*Q->ne[3];

        if (parallel_blocks > 1) {
            dst_tmp.alloc(parallel_blocks*ggml_nelements(KQV));
            dst_tmp_meta.alloc(parallel_blocks*ggml_nrows(KQV));
        }
    }

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (const float *) KQV->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = Q->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // TODO other tensor dimensions after removal of WMMA kernel:
    const uint3 ne01 = init_fastdiv_values(Q->ne[1]);

    GGML_ASSERT(block_dim.x % warp_size == 0);

    if (q_h2) {
        const int64_t n_rows = Q->ne[1]*Q->ne[2]*Q->ne[3];
        Q_h2.alloc(n_rows*(Q->ne[0]/2));
        const ggml_cuda_kernel_launch_params lp_q(dim3(n_rows, 1, 1), dim3(128, 1, 1), 0, main_stream);
        ggml_cuda_kernel_launch(flash_attn_q_to_half2, lp_q, (const char *) Q->data, Q_h2.ptr, scale,
            (int) Q->ne[0], (int) Q->ne[1], (int) Q->ne[2], (int64_t) Q->nb[1], (int64_t) Q->nb[2], (int64_t) Q->nb[3]);
        CUDA_CHECK(cudaGetLastError());
    }

    // wip/fa-stage-chunking (TODO #114): the stream-K fold, shared by the whole-prefix launch and the
    // KV-chunked one so the two cannot disagree.  `partial` non-null = the PARTIAL contract: publish
    // (unnormalized numerator, max, rowsum) instead of a normalized value.
    auto sk_fold = [&](const int ntiles_kv, const int nblocks_launched,
                       float * dst_d, float2 * fixup_d, float2 * partial_d) {
        if (nblocks_launched % ntiles_dst == 0 && nblocks_launched > ntiles_dst) {
            // Optimized fixup: nblocks_stream_k is a multiple of ntiles_dst, launch one block per tile.
            const int bpt = nblocks_launched / ntiles_dst;

            const uint3 fd0 = init_fastdiv_values(ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd1 = init_fastdiv_values(ntiles_x * ntiles_z_gqa);
            const uint3 fd2 = init_fastdiv_values(ntiles_x);

            const dim3 block_dim_combine(DV, 1, 1);
            dim3 blocks_num_combine = {(unsigned)ntiles_dst, ncols1, ncols2};
            if (ggml_cuda_grid_stall_pad(blocks_num_combine, block_dim_combine, "fa_stream_k_fixup")) {
                blocks_num_combine.x++;   // the kernel returns for a tile at or past nblocks_stream_k
            }

            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2>, lp,
                dst_d, fixup_d, partial_d,
                 Q->ne[1], Q->ne[2], K->ne[2], nblocks_launched,
                 gqa_ratio, bpt, fd0, fd1, fd2);
        } else if (ntiles_dst % nblocks_launched != 0) {
            // General fixup for the cases where nblocks_stream_k < ntiles_dst.
            const int total_work = ntiles_kv * ntiles_dst;

            const uint3 fd_k_j_z_ne12 = init_fastdiv_values(ntiles_kv * ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd_k_j_z      = init_fastdiv_values(ntiles_kv * ntiles_x * ntiles_z_gqa);
            const uint3 fd_k_j        = init_fastdiv_values(ntiles_kv * ntiles_x);
            const uint3 fd_k          = init_fastdiv_values(ntiles_kv);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {(unsigned)nblocks_launched, ncols1, ncols2};

            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_general<DV, ncols1, ncols2>, lp,
                dst_d, fixup_d, partial_d,
                 Q->ne[1], Q->ne[2], gqa_ratio, total_work,
                 fd_k_j_z_ne12, fd_k_j_z, fd_k_j, fd_k);
        }
        CUDA_CHECK(cudaGetLastError());
    };

    // ---------------------------------------------------------------------------------------------
    // wip/fa-stage-chunking (TODO #114): the KV-chunked prefill.
    //
    // Per KV chunk [k0, k1): convert that chunk's K/V rows into a ring slot, launch the same
    // stream-K grid/fold the whole-prefix launch uses (over `nc` rows, so the tile index is
    // chunk-local) with the PARTIAL contract, then merge the chunk's unnormalized partial into the
    // running accumulator with an online softmax.  The op's output is written once, by the finalize.
    // The staged memory is the ring, never the prefix, and the mask/`KV_max`/group-bitmap scans stay
    // whole-op: each chunk reads its slice of them (`kv_start` = its first row, an exact tile).
    // ---------------------------------------------------------------------------------------------
    if (chunk) {
        const int64_t nelem_q = ggml_nelements(KQV);
        const int64_t nrows_q = ggml_nrows(KQV);
        const int     DV_q    = (int) KQV->ne[0];

        // two slots, ping-pong: chunk 0's result IS the accumulator (no copy), every later chunk
        // writes the other slot and is merged into it.
        dst_tmp.alloc(2*nelem_q);
        dst_tmp_meta.alloc(2*nrows_q);
        float  * fbuf[2] = { dst_tmp.ptr, dst_tmp.ptr + nelem_q };
        float2 * mbuf[2] = { dst_tmp_meta.ptr, dst_tmp_meta.ptr + nrows_q };

        const size_t k_slot_bytes = (size_t) chunk_rows * (size_t) K->ne[0]*K->ne[2]*K->ne[3]*sizeof(half);
        const size_t v_slot_bytes = V_is_K_view ? 0 :
            (size_t) chunk_rows * (size_t) V->ne[0]*V->ne[2]*V->ne[3]*sizeof(half);
        const size_t slot_bytes   = k_slot_bytes + v_slot_bytes;

        const size_t  ts_K = ggml_type_size(K->type);
        const int64_t sK1  = K->nb[1] / ts_K;
        const int64_t sK2  = K->nb[2] / ts_K;
        const int64_t sK3  = K->nb[3] / ts_K;
        const size_t  ts_V = V_is_K_view ? ts_K : ggml_type_size(V->type);
        const int64_t sV1  = V_is_K_view ? sK1 : V->nb[1] / ts_V;
        const int64_t sV2  = V_is_K_view ? sK2 : V->nb[2] / ts_V;
        const int64_t sV3  = V_is_K_view ? sK3 : V->nb[3] / ts_V;

        to_fp16_nc_cuda_t to_fp16_K = ggml_get_to_fp16_nc_cuda(K->type);
        to_fp16_nc_cuda_t to_fp16_V = V_is_K_view ? nullptr : ggml_get_to_fp16_nc_cuda(V->type);
        GGML_ASSERT(to_fp16_K != nullptr && K->nb[0] == ts_K);
        GGML_ASSERT(V_is_K_view || (to_fp16_V != nullptr && V->nb[0] == ts_V));

        // the chunk-dense F16 layout the kernel reads (nb11/nb12/nb13 describe one CHUNK of rows)
        const size_t c_nb11 = (size_t) K->ne[0]*sizeof(half);
        const size_t c_nb21 = V_is_K_view ? c_nb11 : (size_t) V->ne[0]*sizeof(half);

        // stream-K fixup scratch, worst case (one slot per block; the launcher's grid never exceeds it)
        const int max_blocks = max_blocks_per_sm*nsm;
        ggml_cuda_pool_alloc<float2> chunk_fix(pool);
        chunk_fix.alloc((size_t) max_blocks*ncols*(2 + DV/2));

        const int64_t n_chunks = (K->ne[1] + chunk_rows - 1) / chunk_rows;
        for (int64_t ci = 0; ci < n_chunks; ++ci) {
            const int64_t k0 = ci*chunk_rows;
            const int64_t k1 = std::min<int64_t>(K->ne[1], k0 + chunk_rows);
            const int     nc = (int) (k1 - k0);

            // slot 0 holds the accumulator; every later chunk is published into slot 1
            float  * part      = fbuf[ci == 0 ? 0 : 1];
            float2 * part_meta = mbuf[ci == 0 ? 0 : 1];

            char * K_slot = stage_buf + (size_t) (ci % chunk_slots)*slot_bytes;
            char * V_slot = K_slot + k_slot_bytes;

            to_fp16_K((const char *) K->data + k0*K->nb[1], (half *) K_slot, K->ne[0], nc, K->ne[2], K->ne[3],
                      sK1, sK2, sK3, main_stream);
            if (!V_is_K_view) {
                to_fp16_V((const char *) V->data + k0*V->nb[1], (half *) V_slot, V->ne[0], nc, V->ne[2], V->ne[3],
                          sV1, sV2, sV3, main_stream);
            }
            CUDA_CHECK(cudaGetLastError());

            const size_t c_nb12 = (size_t) nc*c_nb11;
            const size_t c_nb13 = (size_t) K->ne[2]*c_nb12;
            const size_t c_nb22 = (size_t) nc*c_nb21;
            const size_t c_nb23 = (size_t) V->ne[2]*c_nb22;

            // The launcher's own stream-K grid rule, so a one-chunk launch reproduces it exactly.
            const int ntiles_kv_c   = (int) ((nc + nbatch_fa - 1) / nbatch_fa);
            const int nblocks_raw   = std::min(max_blocks, ntiles_kv_c*ntiles_dst);
            const int nblocks_rnd   = (nblocks_raw / ntiles_dst) * ntiles_dst;
            const int eff_loss      = nblocks_rnd > 0 ? 100*(nblocks_raw - nblocks_rnd)/nblocks_raw : 100;
            const int nblocks       = eff_loss <= 5 ? nblocks_rnd : nblocks_raw;
            GGML_ASSERT(nblocks > 0 && nblocks <= max_blocks);

            const dim3 blocks_num_c((unsigned) nblocks, 1, 1);
            const ggml_cuda_kernel_launch_params lp_c =
                ggml_cuda_kernel_launch_params(blocks_num_c, block_dim, nbytes_shared, main_stream);
            ggml_cuda_kernel_launch(fattn_kernel, lp_c,
                (const float2 *) Q->data,
                q_h2 ? (const char *) Q_h2.ptr : nullptr,
                K_slot,
                V_is_K_view ? K_slot : V_slot,
                mask ? ((const half *) mask->data + k0) : nullptr,
                // Attention sinks contribute exp(sink - max) to the ROWSUM, so they belong to exactly
                // one chunk's partial: chunk 0 carries them and the merge then combines the sink as if
                // it were one more (max, rowsum) pair.  Passing them to every chunk would count them
                // n_chunks times.
                (sinks && ci == 0) ? ((const float *) sinks->data) : nullptr,
                kv_max_arg, kv_rows ? (const int *) kv_rows->data : nullptr, kq_blocks_arg,
                part, chunk_fix.ptr,
                scale, max_bias, m0, m1, n_head_log2, logit_softcap,
                Q->ne[0], ne01,     Q->ne[2], Q->ne[3],
                int32_t(Q->nb[1] / sizeof(float2)), int32_t(Q->nb[2] / sizeof(float2)), int32_t(Q->nb[3] / sizeof(float2)),
                K->ne[0], nc, K->ne[2], K->ne[3],
                int32_t(c_nb11 / sizeof(T_K_stride)), int32_t(c_nb12 / sizeof(T_K_stride)), int64_t(c_nb13 / sizeof(T_K_stride)),
                int32_t(c_nb21 / sizeof(T_V_stride)), int32_t(c_nb22 / sizeof(T_V_stride)), int64_t(c_nb23 / sizeof(T_V_stride)),
                mask ? mask->ne[1] : 0, mask ? mask->ne[2] : 0, mask ? mask->ne[3] : 0,
                mask ? int32_t(mask->nb[1] / sizeof(half)) : 0,
                mask ? int64_t(mask->nb[2] / sizeof(half)) : 0,
                mask ? int64_t(mask->nb[3] / sizeof(half)) : 0,
                cell_pos ? ((const int *) cell_pos->data + k0) : nullptr,
                tok_lo   ? ((const int *) tok_lo  ->data) : nullptr,
                tok_hi   ? ((const int *) tok_hi  ->data) : nullptr,
                FATTN_KV_NATIVE_NONE, FATTN_KV_NATIVE_NONE,
                // A chunked launch reads its own F16 slot ring (K_slot/V_slot above), so it carries no
                // overlapped stage -- the operands it reads are not the region's rows.
                fattn_kv_stage_t{},
                part_meta, (int) k0,
                // wip/fa-stage-chunking is MMA-prefill only and an indexed-bias op is dispatched to the
                // tile or vec kernel (fused bias the MMA kernel does not implement), so a chunked launch
                // never carries a bias -- the kernel ignores it (GGML_UNUSED(bias)).
                fattn_bias_indexed{});
            CUDA_CHECK(cudaGetLastError());

            sk_fold(ntiles_kv_c, nblocks, part, chunk_fix.ptr, part_meta);
            if (ci > 0) {
                const ggml_cuda_kernel_launch_params lp_m = ggml_cuda_kernel_launch_params(
                    dim3((unsigned) nrows_q, 1, 1), dim3((unsigned) DV_q, 1, 1), 0, main_stream);
                ggml_cuda_kernel_launch(flash_attn_chunk_merge, lp_m, fbuf[0], mbuf[0], part, part_meta, DV_q);
                CUDA_CHECK(cudaGetLastError());
            }
        }

        const ggml_cuda_kernel_launch_params lp_fin = ggml_cuda_kernel_launch_params(
            dim3((unsigned) nrows_q, 1, 1), dim3((unsigned) DV_q, 1, 1), 0, main_stream);
        ggml_cuda_kernel_launch(flash_attn_chunk_finalize, lp_fin, fbuf[0], mbuf[0], (float *) KQV->data, DV_q);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // wip/adaptive-kv-stream-comparison S3 (a DIAGNOSTIC, default off): the launch side of the stage's engagement
    // question -- every input the predicate below reads, so a launch that does not engage can be explained instead
    // of guessed.  `GGML_CUDA_FA_STAGE_PROBE=1`, capped, and it changes no decision.
    static const bool stage_probe_on = getenv("GGML_CUDA_FA_STAGE_PROBE") != nullptr;
    if (stage_probe_on) {
        // One line per DISTINCT decision shape (not per launch): a prefill graph is ~48 identical launches, so a
        // count-based cap shows only the reserve graphs.  A new (n_q, n_kv, sparse, native, need_f16, stage_ok)
        // tuple is the only thing worth a line.
        static int64_t keys[24][6] = {};
        static int n_keys = 0;
        const int64_t key[6] = { Q->ne[1], n_kv_cols, (int64_t) use_sparse, (int64_t) native_width,
                                 (int64_t) need_f16_K, (int64_t) stage_ok };
        bool fresh = true;
        for (int k = 0; k < n_keys; ++k) {
            if (memcmp(keys[k], key, sizeof(key)) == 0) { fresh = false; break; }
        }
        if (fresh && n_keys < 24) {
            memcpy(keys[n_keys++], key, sizeof(key));
            {
            GGML_LOG_INFO("%s: fa-probe launch n_q=%lld n_kv_cols=%lld sparse=%d native_width=%d need_f16=%d/%d "
                          "kv_native=%d/%d cap=%d/%d stage_ok=%d stage_cap=%d/%d use_native=%d/%d "
                          "-> engage=%d\n", __func__,
                          (long long) Q->ne[1], (long long) n_kv_cols, (int) use_sparse, (int) native_width,
                          (int) need_f16_K, (int) need_f16_V, kv_native_K, kv_native_V,
                          kv_native_cap_K, kv_native_cap_V, (int) stage_ok, (int) stage_cap_K, (int) stage_cap_V,
                          (int) use_native_K, (int) use_native_V,
                          (int) (kv_native_kernel_K != FATTN_KV_NATIVE_NONE || kv_native_kernel_V != FATTN_KV_NATIVE_NONE));
            }
        }
    }

    // wip/adaptive-kv-stream-comparison (DESIGN §2.2/§2.5): the overlapped KV stage.  `begin` is deliberately
    // the LAST host work before the launch: it enqueues the compute stream's wait for this slot's fill, and
    // anything enqueued between that wait and the kernel would be ordered behind the fill too.  It declines --
    // empty, n_stage 0 -- on every launch that has no stage (every default run), on an operand the launcher
    // staged into the F16 arena (an arena read has no region rows to stage), and on any refusal inside.
    // Two launches can read a stage, and they read it in different places:
    //   * NATIVE (the <= 8-row decode/verify band): the KERNEL reads the staged rows through `fattn_kv_row`, so
    //     `begin` belongs here, last before the launch.
    //   * F16-STAGED (prefill): the LAUNCHER's whole-prefix convert reads the staged rows, so `begin` was called
    //     above, before the convert (S3).  Filling a ring for such a launch used to be pure PCIe traffic -- that is
    //     why it was declined from S2 until S3 taught the convert to read the stage -- and it is now the whole
    //     point: the convert's host reads become copy-engine fills that overlap with the previous layer's compute.
    // The stage was already begun ABOVE when this launch F16-stages (prefill, S3), because the convert reads it.
    // Only a launch that reads an operand NATIVELY begins here, which is where the wait belongs: it must be the
    // last host work before the launch, or anything enqueued between the wait and the kernel queues behind the
    // fill.  The two cases are mutually exclusive (`use_native_*` and `stage_*` cannot both be true).
    if (!stage_prefill) {
        kv_staged = (kv_native_kernel_K != FATTN_KV_NATIVE_NONE || kv_native_kernel_V != FATTN_KV_NATIVE_NONE) &&
            ggml_cuda_kv_stage_begin(ctx, K->data, V_is_K_view ? K->data : V->data,
                                     n_kv_cols, &kv_stage.K, &kv_stage.V, &kv_stage.n_rows);
    }

    ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num, block_dim, nbytes_shared, main_stream);
    ggml_cuda_kernel_launch(fattn_kernel, launch_params,
        (const float2 *) Q->data,
        q_h2 ? (const char *) Q_h2.ptr : nullptr,
        K_data,
        V_data,
        mask ? ((const half *) mask->data) : nullptr,
        sinks ? ((const float *) sinks->data) : nullptr,
        kv_max_arg,
        kv_rows ? (const int *) kv_rows->data : nullptr,
        kq_blocks_arg,

        !stream_k && parallel_blocks > 1 ? dst_tmp.ptr : (float *) KQV->data, dst_tmp_meta.ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        Q->ne[0], ne01,     Q->ne[2], Q->ne[3],
        int32_t(Q->nb[1] / sizeof(float2)), int32_t(Q->nb[2] / sizeof(float2)), int32_t(Q->nb[3] / sizeof(float2)),
        K->ne[0], n_kv, K->ne[2], K->ne[3],
        int32_t(nb11 / sizeof(T_K_stride)), int32_t(nb12 / sizeof(T_K_stride)), int64_t(nb13 / sizeof(T_K_stride)),
        int32_t(nb21 / sizeof(T_V_stride)), int32_t(nb22 / sizeof(T_V_stride)), int64_t(nb23 / sizeof(T_V_stride)),
        mask ? mask->ne[1] : 0, mask ? mask->ne[2] : 0, mask ? mask->ne[3] : 0,
        mask ? int32_t(mask->nb[1] / sizeof(half)) : 0,
        mask ? int64_t(mask->nb[2] / sizeof(half)) : 0,
        mask ? int64_t(mask->nb[3] / sizeof(half)) : 0,
        cell_pos ? (const int *) cell_pos->data : nullptr,
        tok_lo   ? (const int *) tok_lo  ->data : nullptr,
        tok_hi   ? (const int *) tok_hi  ->data : nullptr,
        kv_native_kernel_K, kv_native_kernel_V,
        kv_stage,
        // wip/fa-stage-chunking: the whole-prefix launch keeps the shipping (final, normalized)
        // contract; only the chunk loop above uses the partial one.
        nullptr, 0,
        fattn_bias_indexed{has_bias ? (const float   *) bias_table->data : nullptr,
                           has_bias ? (const int32_t *) bias_indices->data : nullptr,
                           has_bias ? bias_table->ne[0] : 0,
                           has_bias ? bias_indices->ne[0] : 0,
                           has_bias ? bias_table->ne[0]*bias_table->ne[1] : 0}
    );
    CUDA_CHECK(cudaGetLastError());

    // The slot is read as of NOW: mark it consumed and issue the fill for the NEXT KV layer, so it has the
    // whole gap between two FA layers to land (DESIGN §2.2 step 4).  Nothing waits on the copy engine from
    // inside a kernel, so there is no cycle.
    if (kv_staged) {
        ggml_cuda_kv_stage_end(ctx);
    }

    if (stream_k) {
        const int nblocks_launched = (int)(blocks_num.x * blocks_num.y); // 2-D only in the band
        sk_fold(ntiles_KV, nblocks_launched, (float *) KQV->data, dst_tmp_meta.ptr, nullptr);
    } else if (parallel_blocks > 1) {
        const dim3 block_dim_combine(DV, 1, 1);
        const dim3 blocks_num_combine(Q->ne[1], Q->ne[2], Q->ne[3]);
        const size_t nbytes_shared_combine = parallel_blocks*sizeof(float2);

        // Publish the Q8_1 copy of the output that the next quantized MUL_MAT (the attention output projection) would make
        // itself: its quantize_q8_1 launch is skipped when it finds the entry.  Only for an unpadded F32 row layout.
        // GGML_CUDA_FA_COMBINE_Q8=0: off.
        static const bool combine_q8 = [] { const char * e = getenv("GGML_CUDA_FA_COMBINE_Q8"); return e == nullptr || atoi(e) != 0; }();
        block_q8_1 * q8 = nullptr;
        float * had_dst = nullptr;
        const int64_t q8_ne10 = KQV->ne[0]*KQV->ne[1];
        // the attention output's Hadamard rotation offered by the fusion dispatcher (ggml_cuda_fa_had_try_fuse checked the
        // pattern: rotation input = this output, 64 wide, its RESHAPE feeds an mmvq projection over unpadded rows)
        const ggml_tensor * had = ggml_cuda_fa_had.had;
        if (had != nullptr && DV % 64 == 0 && ggml_cuda_info().devices[ctx.device].warp_size == 32 &&
                KQV->type == GGML_TYPE_F32 && ggml_is_contiguous(KQV) && had->src[1]->data == KQV->data &&
                ggml_nelements(had) == ggml_nelements(KQV)) {
            const ggml_tensor * rs = ggml_cuda_fa_had.reshape;
            const size_t  ts          = ggml_type_size(rs->type);
            const int64_t ne10        = rs->ne[0];
            const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
            const size_t  q8_1_size   = rs->ne[3]*rs->ne[2] * rs->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
            bool cached = false;
            void * y = ctx.q8_1_cache_get(had, ctx.curr_stream_no, q8_1_size, ne10, rs->ne[1], rs->ne[2], rs->ne[3],
                                          rs->nb[1]/ts, rs->nb[2]/ts, rs->nb[3]/ts, cached);
            if (!cached) {
                q8      = (block_q8_1 *) y;
                had_dst = (float *) had->data;
                ggml_cuda_fa_had.done = true;
            }
        }
        if (had_dst == nullptr && combine_q8 && KQV->type == GGML_TYPE_F32 && ggml_is_contiguous(KQV) && DV % QK8_1 == 0 &&
                q8_ne10 % MATRIX_ROW_PADDING == 0) {
            const int64_t q8_rows = KQV->ne[2]*KQV->ne[3];
            bool found = false;
            void * p = ctx.q8_1_cache_get(KQV, ctx.curr_stream_no, q8_rows*q8_ne10/QK8_1*sizeof(block_q8_1),
                                          q8_ne10, KQV->ne[2], KQV->ne[3], 1, q8_ne10, q8_ne10*KQV->ne[2], q8_rows*q8_ne10, found);
            q8 = found ? nullptr : (block_q8_1 *) p;
        }

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream);
        if (had_dst != nullptr) {
            ggml_cuda_kernel_launch(flash_attn_combine_results<DV, true>, launch_params,
                dst_tmp.ptr, dst_tmp_meta.ptr, (float *) KQV->data, parallel_blocks, q8, had_dst);
        } else {
            ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, launch_params,
                dst_tmp.ptr, dst_tmp_meta.ptr, (float *) KQV->data, parallel_blocks, q8, (float *) nullptr);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "convert.cuh"
#include "mmid.cuh"

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

template <bool increment_nex_prev, bool write_to_store>
static __device__ __forceinline__ void check_experts(
        mm_ids_helper_store * store, int & nex_prev, int & it_compact,
        const int expert, const int it, const int iex, const int expert_found) {
    if (increment_nex_prev) {
        nex_prev += expert_found < expert;
    }

    if (write_to_store) {
        const ggml_cuda_thread_mask_t iex_used = ggml_cuda_ballot(expert_found == expert);
        const ggml_cuda_thread_mask_t mask = (ggml_cuda_thread_mask_t(1) << threadIdx.x) - 1;
        const int it_compact_offset = ggml_cuda_popc(iex_used & mask);

        if (expert_found == expert) {
            store[it_compact + it_compact_offset] = mm_ids_helper_store(it, iex);
        }

        it_compact += ggml_cuda_popc(iex_used);
    }
}

static __device__ __forceinline__ void dump_store(
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int n_expert_used, const int nchannels_y, const int sis1, const bool write_inverse,
        const mm_ids_helper_store * __restrict__ store, const int nex_prev, int & n_dumped, const int it_compact) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const mm_ids_helper_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + n_dumped + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + n_dumped + itc;
        } else {
            ids_src1[nex_prev + n_dumped + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }
    n_dumped += it_compact;
    ggml_cuda_syncwarp(); // the caller refills the store after this
}

constexpr int n_unroll = 4; // Manually unroll this many loop iterations for better performance.

// Writes the tile_spec entries of one expert (thread 0 of its block only).
//
// Upstream (#31047, #34805) assigns one MUL_MAT_ID tile per tile_spec entry and launches exactly
//     ntj = ceil(n_tokens*n_expert_used / tile_width) + n_experts
// blocks in the grid: the entries are in column order, so the tiles of each expert are next to each
// other.  The skipped slots (id -1) are empty and come first.
static __device__ __forceinline__ void mm_ids_write_tile_spec(
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, const int expert, const int nex_prev, const int n_dumped,
        const uint3 tile_width, const int n_tokens, const int n_expert_used) {
    if (tile_spec == nullptr) {
        // callers that only want the per-expert bounds (the MMB routed path, the delivery's pair fusion)
        // pass no tile_spec
        return;
    }

    int col_low  = nex_prev;
    int col_high = nex_prev + min(int(tile_width.z), n_dumped);

    // The while loop covers all tiles at the seams containing the column with % tile_width == 0.
    // The tiles of the skipped slots are empty, no matrix multiplication is done for them.
    while (col_high > int(fastdiv(col_low + tile_width.z - 1, tile_width) * tile_width.z)) {
        tile_spec[fastdiv(col_low + tile_width.z - 1, tile_width) + max(expert, 0)]
            = {expert, col_low, expert < 0 ? col_low : col_high, /*padding =*/ 0};

        col_low  = col_high;
        col_high = min(col_high + int(tile_width.z), nex_prev + n_dumped);
    }

    if (expert < 0) {
        // the skipped slots (#26631) get no "between the seams" entry: their index would be -1
        return;
    }

    // Finally, at most one extra tile_spec between the seams per expert.
    tile_spec[fastdiv(nex_prev + n_dumped + tile_width.z - 1, tile_width) + expert]
        = {expert, col_low, col_high, /*padding =*/ 0};
}

// Helper function for mul_mat_id, converts ids to a more convenient format and zeroes the dst rows of the skipped slots.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// tile_spec has (n_tokens*n_expert_used + tile_width - 1) / tile_width + n_experts matrix multiplication tiles in column order,
//   so the tiles of each expert are next to each other. The tiles of the skipped slots (id -1) are empty and come first.
// With tiles_by_col tile_spec instead has n_tokens*n_expert_used elements, element i is the tile that starts at column i or an empty tile.
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const uint3 tile_width,
        const int si1, const int sis1, const bool write_inverse, const int ne_store, const bool tiles_by_col,
        void * __restrict__ dst, const int n_experts, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst,
        void * __restrict__ dst2, const int nrows2, const int64_t stride_channel_dst2, const int64_t stride_col_dst2,
        const ggml_type type_dst, const ggml_type type_dst2) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    // The blocks after the expert blocks zero the dst rows of the skipped slots (id -1), the tokens are dealt out to
    // them in turn.  A launcher that does not own the MUL_MAT_ID dst (the delivery's MMB routed path) passes
    // nullptr: that kernel writes its own output.  A launcher with TWO dsts under this one mapping (the routed pair
    // fusion) hands both in -- an unwritten dst is uninitialised compute memory, i.e. a NaN where the per-op chain
    // writes 0 -- and both rows are zeroed here, in the blocks this launch already starts.
    if ((dst != nullptr || dst2 != nullptr) && int(blockIdx.x) > n_experts) {
        const int nblocks = gridDim.x - n_experts - 1;
        for (int it = blockIdx.x - n_experts - 1; it < n_tokens; it += nblocks) {
            for (int iex = 0; iex < n_expert_used; ++iex) {
                if (ids[it*si1 + iex] >= 0) {
                    continue;
                }
                for (int i = threadIdx.x; i < nrows; i += blockDim.x) {
                    const int64_t idx = int64_t(it)*stride_col_dst + int64_t(iex)*stride_channel_dst + i;
                    if (dst != nullptr) {
                        if (type_dst == GGML_TYPE_BF16) ((nv_bfloat16 *) dst)[idx] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        else                        ((float *)       dst)[idx] = 0.0f;
                    }
                    if (dst2 != nullptr && i < nrows2) {
                        const int64_t idx2 = int64_t(it)*stride_col_dst2 + int64_t(iex)*stride_channel_dst2 + i;
                        if (type_dst2 == GGML_TYPE_BF16) ((nv_bfloat16 *) dst2)[idx2] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        else                             ((float *)       dst2)[idx2] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    // The expert this CUDA block handles, the block after the last expert takes the skipped slots so that they have valid indices.
    const int expert = int(blockIdx.x) == n_experts ? -1 : int(blockIdx.x);

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int n_dumped   = 0; // Number of data values that have been dumped to output buffers.
    int it_compact = 0; // Running index for the compact slice of this expert.

    // Step 1:   Iterate over n_tokens, increment nex_prev to determine the output indices, fill up store.
    // Step 1.5: If the store does not have enough space to hold all values, iterate over the rest of the tokens just to increment nex_prev.
    // Step 2:   Dump the stored values using nex_prev to get the correct output indices.
    // Step 3:   If we were not able to process all values, resume at the index up to which we were able to dump the output and re-do.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        int it = 0;
        for (; it < n_tokens && it_compact + max(warp_size, n_expert_used) <= ne_store; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it_dumped = it;
        for (; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (int it = it_dumped; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + max(warp_size, n_expert_used) >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.

        int it0 = 0;
        for (; it0 < n_tokens && it_compact + n_unroll*warp_size <= ne_store; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it0_dumped = it0;
        for (; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (it0 = it0_dumped; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + warp_size >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    }

    if (tiles_by_col) {
        // Every tile_width-th column of an expert starts a tile, counted from its first column. The other columns and the skipped slots get empty tiles.
        if (tile_spec != nullptr) {
            for (int i = threadIdx.x; i < n_dumped; i += warp_size) {
                const int col      = nex_prev + i;
                const int col_high = expert >= 0 && fastmodulo(i, tile_width) == 0 ? min(col + int(tile_width.z), nex_prev + n_dumped) : col;
                tile_spec[col] = {expert, col, col_high, /*padding =*/ 0};
            }
        }
    } else if (threadIdx.x == 0) {
        mm_ids_write_tile_spec(tile_spec, expert, nex_prev, n_dumped, tile_width, n_tokens, n_expert_used);
    }

    if (threadIdx.x != 0) {
        return;
    }

    if (expert_bounds && expert >= 0) {
        // block 06 (MMB): per-expert compact-range bounds, [n_experts + 1] int32, a second reader of this
        // pass so MMQ/MMF (tile_spec) and MMB (bounds) share one compaction.
        expert_bounds[expert] = nex_prev;
        if (expert == n_experts - 1) {
            // NOT gridDim.x: upstream's launch adds n_experts + 1 + the zeroing blocks to the grid
            expert_bounds[n_experts] = nex_prev + n_dumped;
        }
    }
}

// Replace the `n_experts` one-warp expert blocks of the helper with ONE 1024-thread block for the
// 512-experts / 10-used shape (RDNA3_5 source of record + RDNA3_0 port + RDNA4): one bucket-sort pass over
// n_tokens*n_expert_used slots with per-expert counters in shared memory, then the same tile_spec writer.
// Measured gfx1201: prefill +4.5 % pp16384 / +5.2 % pp2048, decode unaffected (the helper feeds the mmq
// prefill path only), same-seed text byte-identical.  Kill switch: GGML_CUDA_DISABLE_MMID_512.
//
// An expert id may repeat within a token's row: every occurrence is an independent destination column and
// gets its own compact row, which is why the scatter is per (token, iex) slot and not per token.
static __global__ void __launch_bounds__(1024) mm_ids_helper_512_10(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int nchannels_y,
        const uint3 tile_width, const int si1, const int sis1, const bool write_inverse, const bool tiles_by_col,
        void * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst,
        void * __restrict__ dst2, const int nrows2, const int64_t stride_channel_dst2, const int64_t stride_col_dst2,
        const ggml_type type_dst, const ggml_type type_dst2) {
    constexpr int n_experts    = 512;
    constexpr int n_expert_used = 10;

    // One extra bucket for the skipped slots (id -1, #26631).  It sorts LAST, so the real experts keep the
    // compact offsets they have without skipped slots; the shared writer gives it empty tiles, and its dst
    // rows are zeroed below -- the same contract as upstream's mm_ids_helper (tiles + zeroing blocks).
    __shared__ int counts[n_experts + 1];
    __shared__ int cursors[n_experts + 1];

    const int tid = threadIdx.x;
    if (tid <= n_experts) {
        counts[tid]  = 0;
        cursors[tid] = 0;
    }
    __syncthreads();

    const int n_slots = n_tokens * n_expert_used;
    for (int idx = tid; idx < n_slots; idx += blockDim.x) {
        const int token = idx / n_expert_used;
        const int iex   = idx - token * n_expert_used;
        const int id    = ids[token * si1 + iex];
        atomicAdd(&counts[id < 0 ? n_experts : id], 1);
    }
    __syncthreads();

    // The expert offsets are cumulative (thread 0 only: counts[] is read and rewritten in place).
    if (tid == 0) {
        int nex_prev = 0;
        for (int e = 0; e <= n_experts; ++e) {
            const int c = counts[e];
            counts[e] = nex_prev;
            nex_prev += c;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < n_slots; idx += blockDim.x) {
        const int token  = idx / n_expert_used;
        const int iex    = idx - token * n_expert_used;
        const int id     = ids[token * si1 + iex];
        const int expert = id < 0 ? n_experts : id;
        const int dst    = counts[expert] + atomicAdd(&cursors[expert], 1);
        ids_dst[dst] = idx;
        if (write_inverse) {
            ids_src1[idx] = dst;
        } else {
            ids_src1[dst] = token * sis1 + iex % nchannels_y;
        }
    }
    __syncthreads();

    if (tid <= n_experts) {
        const int expert = tid == n_experts ? -1 : tid;
        if (tiles_by_col) {
            const int nex_prev = counts[tid];
            const int n_dumped = cursors[tid];
            if (tile_spec != nullptr) {
                for (int i = 0; i < n_dumped; ++i) {
                    const int col      = nex_prev + i;
                    const int col_high = expert >= 0 && fastmodulo(i, tile_width) == 0 ? min(col + int(tile_width.z), nex_prev + n_dumped) : col;
                    tile_spec[col] = {expert, col, col_high, /*padding =*/ 0};
                }
            }
        } else {
            mm_ids_write_tile_spec(tile_spec, expert, counts[tid], cursors[tid], tile_width, n_tokens, n_expert_used);
        }
    }
    if (tid < n_experts && expert_bounds) {
        // block 06 (MMB): counts[] holds the compact-row start, cursors[] the occurrence count
        expert_bounds[tid] = counts[tid];
        if (tid == n_experts - 1) {
            expert_bounds[n_experts] = counts[n_experts - 1] + cursors[n_experts - 1];
        }
    }

    // The skipped slots' dst rows are zero (upstream zeroes them in the helper's extra blocks), for BOTH dsts when
    // the caller has two under this one mapping (the routed pair fusion).
    for (int idx = tid; (dst != nullptr || dst2 != nullptr) && idx < n_slots; idx += blockDim.x) {
        const int token = idx / n_expert_used;
        const int iex   = idx - token * n_expert_used;
        if (ids[token * si1 + iex] >= 0) {
            continue;
        }
        if (dst != nullptr) {
            const int64_t base = int64_t(token)*stride_col_dst + int64_t(iex)*stride_channel_dst;
            if (type_dst == GGML_TYPE_BF16) {
                for (int i = 0; i < nrows; ++i) ((nv_bfloat16 *) dst)[base + i] = ggml_cuda_cast<nv_bfloat16>(0.0f);
            } else {
                for (int i = 0; i < nrows; ++i) ((float *) dst)[base + i] = 0.0f;
            }
        }
        if (dst2 != nullptr) {
            const int64_t base = int64_t(token)*stride_col_dst2 + int64_t(iex)*stride_channel_dst2;
            if (type_dst2 == GGML_TYPE_BF16) {
                for (int i = 0; i < nrows2; ++i) ((nv_bfloat16 *) dst2)[base + i] = ggml_cuda_cast<nv_bfloat16>(0.0f);
            } else {
                for (int i = 0; i < nrows2; ++i) ((float *) dst2)[base + i] = 0.0f;
            }
        }
    }
}

template <int n_expert_used_template>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        void * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream,
        void * __restrict__ dst2, const int nrows2, const int64_t stride_channel_dst2, const int64_t stride_col_dst2,
        const ggml_type type_dst, const ggml_type type_dst2) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT(mm_ids_helper<n_expert_used_template>, smpbo);

    const uint3 tile_width_fd = init_fastdiv_values(tile_width);

    // at most one zeroing block per SM, beyond that a block takes several tokens.  A launcher with no dst
    // (the delivery's MMB routed path, its two-dst pair fusion) launches none: their skipped-slot rows are
    // not this call's to zero, and no graph in this tree emits an id of -1.
    const int nblocks_zero = (dst == nullptr && dst2 == nullptr) ? 0 : std::min(n_tokens, ggml_cuda_info().devices[id].nsm);
    const dim3 num_blocks(n_experts + 1 + nblocks_zero, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t ne_shared_pad = n_expert_used_template == 0 ? std::max(n_expert_used_var, warp_size) : n_unroll*warp_size;
    const size_t nbytes_store_core = std::min(smpbo - ne_shared_pad * sizeof(mm_ids_helper_store), n_tokens * sizeof(mm_ids_helper_store));
    const size_t nbytes_shared = nbytes_store_core + ne_shared_pad * sizeof(mm_ids_helper_store);
    const size_t ne_store = nbytes_shared / sizeof(mm_ids_helper_store);
    const bool tiles_by_col = ggml_cuda_mm_ids_tiles_by_col(n_experts, int64_t(n_tokens)*n_expert_used_var, tile_width);
    mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, tile_spec, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, tile_width_fd, si1, sis1, write_inverse, ne_store,
         tiles_by_col, dst, n_experts, nrows, stride_channel_dst, stride_col_dst, dst2, nrows2, stride_channel_dst2, stride_col_dst2, type_dst, type_dst2);
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        void * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream,
        void * __restrict__ dst2, const int nrows2, const int64_t stride_channel_dst2, const int64_t stride_col_dst2,
        const ggml_type type_dst, const ggml_type type_dst2) {
    // The 512-expert / 10-used fast path (block 00): one 1024-thread block instead of 512 one-warp expert
    // blocks.  RDNA3 (RDNA3_5 source of record + RDNA3_0 port) + RDNA4 -- the shape is a qwen4exp
    // host-expert model's.
    {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        static const bool mmid_512_disabled = getenv("GGML_CUDA_DISABLE_MMID_512") != nullptr;
        if (!mmid_512_disabled && (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
                n_experts == 512 && n_expert_used == 10) {
            const bool tiles_by_col = ggml_cuda_mm_ids_tiles_by_col(n_experts, int64_t(n_tokens)*n_expert_used, tile_width);
            mm_ids_helper_512_10<<<1, 1024, 0, stream>>>(
                ids, ids_src1, ids_dst, tile_spec, expert_bounds, n_tokens, nchannels_y, init_fastdiv_values(tile_width),
                si1, sis1, write_inverse, tiles_by_col, dst, nrows, stride_channel_dst, stride_col_dst,
                dst2, nrows2, stride_channel_dst2, stride_col_dst2, type_dst, type_dst2);
            return;
        }
    }

    switch (n_expert_used) {
        case  1:
            launch_mm_ids_helper< 1>(ids, ids_src1, ids_dst, tile_spec, expert_bounds,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream, dst2, nrows2, stride_channel_dst2, stride_col_dst2, type_dst, type_dst2);
            break;
        case  2:
            launch_mm_ids_helper< 2>(ids, ids_src1, ids_dst, tile_spec, expert_bounds,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream, dst2, nrows2, stride_channel_dst2, stride_col_dst2, type_dst, type_dst2);
            break;
        case  4:
            launch_mm_ids_helper< 4>(ids, ids_src1, ids_dst, tile_spec, expert_bounds,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream, dst2, nrows2, stride_channel_dst2, stride_col_dst2, type_dst, type_dst2);
            break;
        case  6:
            launch_mm_ids_helper< 6>(ids, ids_src1, ids_dst, tile_spec, expert_bounds,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream, dst2, nrows2, stride_channel_dst2, stride_col_dst2, type_dst, type_dst2);
            break;
        case  8:
            launch_mm_ids_helper< 8>(ids, ids_src1, ids_dst, tile_spec, expert_bounds,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream, dst2, nrows2, stride_channel_dst2, stride_col_dst2, type_dst, type_dst2);
            break;
        case 10:
            launch_mm_ids_helper<10>(ids, ids_src1, ids_dst, tile_spec, expert_bounds,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream, dst2, nrows2, stride_channel_dst2, stride_col_dst2, type_dst, type_dst2);
            break;
        case 16:
            launch_mm_ids_helper<16>(ids, ids_src1, ids_dst, tile_spec, expert_bounds,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream, dst2, nrows2, stride_channel_dst2, stride_col_dst2, type_dst, type_dst2);
            break;
        case 32:
            launch_mm_ids_helper<32>(ids, ids_src1, ids_dst, tile_spec, expert_bounds,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream, dst2, nrows2, stride_channel_dst2, stride_col_dst2, type_dst, type_dst2);
            break;
        default:
            launch_mm_ids_helper< 0>(ids, ids_src1, ids_dst, tile_spec, expert_bounds,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream, dst2, nrows2, stride_channel_dst2, stride_col_dst2, type_dst, type_dst2);
            break;
    }
}

// Re-seam a tile_spec for a second tile width without repeating the compaction.  `expert_bounds` is what the
// single helper launch already wrote (expert -> first compact column, with the total at [n_experts]), so one
// trivial block per expert reproduces exactly the layout the helper's own write path would have produced for
// this width -- the two-pass walk over `ids` is the only thing skipped (TODO #301).
static __global__ void mm_id_retile_kernel(
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, const int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used, const bool tiles_by_col, const uint3 tile_width) {
    if (threadIdx.x != 0) {
        return;
    }
    const int expert   = blockIdx.x;
    const int nex_prev = expert_bounds[expert];
    const int it_compact = expert_bounds[expert + 1] - nex_prev;
    if (tiles_by_col) {
        for (int i = 0; i < it_compact; ++i) {
            const int col      = nex_prev + i;
            const int col_high = fastmodulo(i, tile_width) == 0 ? min(col + int(tile_width.z), nex_prev + it_compact) : col;
            tile_spec[col] = {expert, col, col_high, /*padding =*/ 0};
        }
        return;
    }
    mm_ids_write_tile_spec(tile_spec, expert, nex_prev, it_compact, tile_width, n_tokens, n_expert_used);
}

void ggml_cuda_launch_mm_id_retile(
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, const int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int tile_width, cudaStream_t stream) {
    if (tile_spec == nullptr || expert_bounds == nullptr) {
        return;
    }
    const uint3 tile_width_fd = init_fastdiv_values(tile_width);
    const bool tiles_by_col = ggml_cuda_mm_ids_tiles_by_col(n_experts, int64_t(n_tokens)*n_expert_used, tile_width);
    mm_id_retile_kernel<<<dim3(n_experts, 1, 1), dim3(32, 1, 1), 0, stream>>>(
        tile_spec, expert_bounds, n_tokens, n_expert_used, tiles_by_col, tile_width_fd);
}

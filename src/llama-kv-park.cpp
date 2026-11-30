// The KV cache's sequence PARKING -- block 12's feature, end to end: the mechanism (park/unpark/compaction)
// and the entry points the cache, `common/` and the server call.
//
// (patch-restructure T5 moved it out of `src/llama-kv-cache.cpp`; T7 split it out of `src/llama-kv-region.cpp`,
// where T5 had parked it next to the region provider -- a park MOVES cells, but the feature is block 12's, so
// block 12's patch carries all of it.)  Moved VERBATIM -- no behaviour changed.
//
// Gate: `scripts/gate-park-idle-slots.sh`.

#include "llama-kv-cache.h"
#include "llama-context.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>

// ---------------------------------------------------------------------------------------------
// sequence parking (patch-restructure T5: moved out of src/llama-kv-cache.cpp; T7: its own TU)
// ---------------------------------------------------------------------------------------------
// A park MOVES cells and `park_bound` is the top of the CACHE -- the watermark a growable/windowed region has
// mapped -- so the mechanism sits next to the region provider in the cache, but the FEATURE is block 12's end
// to end (its mechanism, the `common_memory` wrappers and the server's idle-slot policy), so it is block 12's
// TU.  Moved VERBATIM; the group's only dependency is its own `LLAMA_KV_PARK_DEBUG` reader.
//
// The one edge out of this block is `park_move` -> `kv_pool_invalidate()` (block 14): a park rewrites cells in
// place, so the attendance pool's residency claims must be dropped.  That edge is the row in
// `patches/BLOCK-CLOSURE-ALLOW.tsv`.

// LLAMA_KV_PARK_DEBUG=1: log every park, unpark and compaction move, and why a park or an unpark is refused
static bool llama_kv_park_debug() {
    static const bool v = [] { const char * e = getenv("LLAMA_KV_PARK_DEBUG"); return e != nullptr && atoi(e) != 0; }();
    return v;
}

uint32_t llama_kv_cache::park_bound() const {
    uint32_t res = v_cells[0].size();
    for (const auto & [seq_id, range] : parked) {
        res = std::min(res, range.first);
    }
    return res;
}

void llama_kv_cache::park_refresh() {
    const auto & cells = v_cells[0];
    for (auto it = parked.begin(); it != parked.end(); ) {
        uint32_t lo = it->second.second;
        uint32_t hi = it->second.first;
        for (uint32_t i = it->second.first; i < it->second.second; ++i) {
            if (!cells.is_empty(i) && cells.seq_has(i, it->first)) {
                lo = std::min(lo, i);
                hi = i + 1;
            }
        }
        if (lo >= hi) {
            it = parked.erase(it);
        } else {
            it->second = { lo, hi };
            ++it;
        }
    }
}

// A block copy between cells costs one synchronous round trip per layer, K/V and device, whatever its length, so a move
// that would need more block copies than this goes through host memory instead (cells_move).
static constexpr uint32_t LLAMA_KV_MOVE_MAX_BLOCKS = 32;

// block copies park_move() needs: it never copies more cells at once than the distance they move
static uint32_t llama_kv_move_blocks(uint32_t src, uint32_t dst, uint32_t n) {
    const uint32_t dist = src > dst ? src - dst : dst - src;
    return n == 0 || dist == 0 ? 0 : (n + std::min(n, dist) - 1)/std::min(n, dist);
}

// move the cells src[0], src[1], ... to [dst, dst + src.size()), in any order: every row is read before one is written,
// with one write per tensor.  The target cells must be empty or among src.
void llama_kv_cache::cells_move(const std::vector<uint32_t> & src, uint32_t dst) {
    const size_t n = src.size();
    if (n == 0) {
        return;
    }

    // read the cells in few windows: a short gap is cheaper to read through than another round trip.  A window spans
    // at most max(n, 4096) cells, so a widely scattered layout does not need a whole-cache buffer
    const uint32_t max_gap  = 256;
    const size_t   max_rows = std::max<size_t>(n, 4096);

    std::vector<uint32_t> order(n); // indices into src, by source cell
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return src[a] < src[b]; });

    struct window_t { uint32_t first; uint32_t last; size_t end; }; // cells [first, last), the moved ones up to order[end)
    std::vector<window_t> windows;
    size_t n_read = 0; // rows of the largest window
    for (size_t j = 0; j < n; ++j) {
        const uint32_t i = src[order[j]];
        if (windows.empty() || i - windows.back().last > max_gap ||
                (size_t) i - windows.back().first + 1 > max_rows) {
            windows.push_back({ i, i + 1, j + 1 });
        } else {
            windows.back().last = i + 1;
            windows.back().end  = j + 1;
        }
        n_read = std::max(n_read, (size_t) (windows.back().last - windows.back().first));
    }

    // sized before the first write, so that a failed allocation leaves the cells as they were
    size_t rs_max = 0;
    for (const auto & layer : layers) {
        for (const ggml_tensor * t : { layer.k, layer.v }) {
            rs_max = std::max(rs_max, t == nullptr ? 0 : t->nb[1]);
        }
    }
    std::unique_ptr<uint8_t[]> buf_src(new uint8_t[n_read*rs_max]);
    std::unique_ptr<uint8_t[]> buf_dst(new uint8_t[n*rs_max]);

    for (const auto & layer : layers) {
        for (ggml_tensor * t : { layer.k, layer.v }) {
            if (t == nullptr) {
                continue;
            }
            const size_t rs = t->nb[1];

            size_t j = 0;
            for (const auto & w : windows) {
                ggml_backend_tensor_get(t, buf_src.get(), w.first*rs, (w.last - w.first)*rs);
                for (; j < w.end; ++j) {
                    memcpy(buf_dst.get() + order[j]*rs, buf_src.get() + (src[order[j]] - w.first)*rs, rs);
                }
            }
            ggml_backend_tensor_set(t, buf_dst.get(), dst*rs, n*rs);
        }
    }

    v_cells[0].mv(src, dst);

    kv_pool_invalidate(); // as in park_move
}

void llama_kv_cache::park_move(uint32_t src, uint32_t dst, uint32_t n) {
    if (src == dst || n == 0) {
        return;
    }

    if (llama_kv_move_blocks(src, dst, n) > LLAMA_KV_MOVE_MAX_BLOCKS) {
        std::vector<uint32_t> idxs(n);
        std::iota(idxs.begin(), idxs.end(), src);
        cells_move(idxs, dst);
        return;
    }

    auto & cells = v_cells[0];

    // copy in chunks no longer than the distance, from the end when moving up and from the start when moving down, so
    // that no chunk overwrites cells that have not been moved yet
    const uint32_t dist  = src > dst ? src - dst : dst - src;
    const uint32_t chunk = std::min(n, dist);

    ggml_init_params params = {
        /*.mem_size   =*/ 4*layers.size()*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    // The views below are created outside any graph, once per chunk, so their per-device simple tensors must not go to
    // the buffer's per-generation compute-view containers: those are reclaimed only when a graph is rebuilt, and this
    // move runs between graphs.  A long run parked into a small gap needs `n/chunk` chunks (chunk == the gap), each
    // registering 2 views per (layer, K/V), so a nearly full unified cache registered thousands of them in one move and
    // exhausted the container's fixed budget -- `ggml_new_object: not enough space in the context's memory pool`
    // (issue #232).  They go to the meta backend's scratch container instead, reset once this chunk's copies (which are
    // synchronous: a meta buffer has no `.cpy_tensor`) have completed.
    std::vector<ggml_backend_buffer_t> view_bufs;
    for (const auto & layer : layers) {
        for (ggml_tensor * t : { layer.k, layer.v }) {
            if (t != nullptr && t->buffer != nullptr) {
                view_bufs.push_back(t->buffer);
            }
        }
    }
    std::sort(view_bufs.begin(), view_bufs.end());
    view_bufs.erase(std::unique(view_bufs.begin(), view_bufs.end()), view_bufs.end());

    ggml_backend_meta_set_scratch_views(true);

    for (uint32_t done = 0; done < n; done += chunk) {
        const uint32_t len = std::min(chunk, n - done);
        const uint32_t off = dst > src ? n - done - len : done;

        ggml_context_ptr ctx { ggml_init(params) };

        for (const auto & layer : layers) {
            for (ggml_tensor * t : { layer.k, layer.v }) {
                if (t == nullptr) {
                    continue;
                }
                ggml_tensor * a = ggml_view_2d(ctx.get(), t, t->ne[0], len, t->nb[1], (size_t) (src + off)*t->nb[1]);
                ggml_tensor * b = ggml_view_2d(ctx.get(), t, t->ne[0], len, t->nb[1], (size_t) (dst + off)*t->nb[1]);
                GGML_ASSERT(ggml_backend_view_init(a) == GGML_STATUS_SUCCESS);
                GGML_ASSERT(ggml_backend_view_init(b) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_copy(a, b);
            }
        }

        if (dst > src) {
            for (uint32_t i = len; i-- > 0; ) {
                cells.mv(src + off + i, dst + off + i);
            }
        } else {
            for (uint32_t i = 0; i < len; ++i) {
                cells.mv(src + off + i, dst + off + i);
            }
        }

        // the copies are synchronous, so this chunk's views and their simple tensors are dead
        for (ggml_backend_buffer_t b : view_bufs) {
            ggml_backend_meta_reset_scratch_views(b);
        }
    }

    ggml_backend_meta_set_scratch_views(false);

    // wip/kv-residency (TODO #118) B-A: a park moves cells in place (a copy, not a writer), so the pool's
    // residency claims no longer describe the mirror.
    kv_pool_invalidate();
}

// the cells of seq_id in stream 0, when they form one run that holds no other sequence: [lo, hi); else lo == hi
static std::pair<uint32_t, uint32_t> llama_kv_cache_seq_run(const llama_kv_cells & cells, llama_seq_id seq_id);

void llama_kv_cache::park_compact() {
    std::vector<std::pair<uint32_t, llama_seq_id>> order;
    for (const auto & [seq_id, range] : parked) {
        order.emplace_back(range.first, seq_id);
    }
    std::sort(order.rbegin(), order.rend());

    const auto & cells = v_cells[0];

    uint32_t top = cells.size();
    for (const auto & [lo_old, seq_id] : order) {
        GGML_UNUSED(lo_old);
        const auto [lo, hi] = llama_kv_cache_seq_run(cells, seq_id);
        if (lo == hi) {
            break; // not one run any more: leave the rest where it is
        }
        const uint32_t n = hi - lo;
        if (hi != top) {
            // between this sequence and the ones above it there are only free cells: the region above lo up to top
            // holds no active cell (those are all below the lowest parked one) and no other parked sequence
            park_move(lo, top - n, n);
            if (llama_kv_park_debug()) {
                LLAMA_LOG_WARN("%s: seq %d [%u, %u) -> [%u, %u)\n", __func__, seq_id, lo, hi, top - n, top);
            }
        }
        parked[seq_id] = { top - n, top };
        top -= n;
    }
}

static std::pair<uint32_t, uint32_t> llama_kv_cache_seq_run(const llama_kv_cells & cells, llama_seq_id seq_id) {
    uint32_t lo = 0;
    uint32_t hi = 0;
    uint32_t n  = 0;
    for (const auto & [pos, i] : cells.seq_pos_get(seq_id)) {
        GGML_UNUSED(pos);
        if (cells.seq_count(i) != 1) {
            return { 0, 0 };
        }
        lo = n == 0 ? i : std::min(lo, i);
        hi = n == 0 ? i + 1 : std::max(hi, i + 1);
        n++;
    }
    return n == hi - lo ? std::make_pair(lo, hi) : std::make_pair(0u, 0u);
}

bool llama_kv_cache::seq_park(llama_seq_id seq_id) {
    if (!can_park()) {
        return false;
    }

    // wip/kv-residency (TODO #118): a park MOVES cells, and park_bound() is the top of the CACHE -- above the cell
    // watermark a growable/windowed region has mapped.  The move is `ggml_backend_tensor_copy` (the copy engine),
    // so a write into unmapped VA is a GPU PAGE FAULT, not an error: measured on Flash-Next (both KV caches
    // windowed, `-c 65536 -ncmoe 48`) and reproduced with the window OFF (`LLAMA_KV_REGION=1` alone) and at a
    // depth where nothing spills, so it belongs to the region provider, not to the window
    // (`../llama-cpp-rdna-boosts/wip/kv-residency/A2-MIXED-BACKING.md` §3.7.11.3).
    //
    // Growing the region to cover the park instead is not free either: on a windowed cache the parked (cold)
    // cells would take the resident window while the ACTIVE cells fall below the spill boundary, so every decode
    // step would read the running context over the link -- a per-token cost against save-and-clear's one state
    // copy per idle transition.  So this DECLINES, which leaves every cell where it is and lets the caller use its
    // fallback: the server saves the slot to the prompt cache and clears it (server-context.cpp,
    // `park_idle_slots_for_launch`: "cannot park the idle slot: saving it to the prompt cache and clearing it"),
    // i.e. exactly the behaviour the parking gate compares against.  A region-backed cache is opt-in
    // (`LLAMA_KV_REGION=1`), so the default path is unchanged.
    //
    // TODO #123: the attendance pool's mirror is grown on demand, so growing it to a park's destination would pin
    // the WHOLE context again (a park packs to `cells.size()`), which is the host-RAM cost #123 exists to remove.
    // It therefore declines for the same reason the window does, and the gate reports the save-and-clear fallback.
    if (kv_region || kv_pool_page != 0) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            LLAMA_LOG_WARN("%s: the KV is a growable/windowed REGION (LLAMA_KV_REGION) or an attendance POOL whose "
                    "mirror is grown on demand (--kv-attendance-pool): a park moves cells to the TOP of the cache, "
                    "which would map (and pin) the whole context, so idle slots are saved to the prompt cache and "
                    "cleared instead of parked (one state copy per idle transition)\n",
                    __func__);
        }
        return false;
    }
    if (seq_id < 0 || seq_id >= LLAMA_MAX_SEQ || parked.count(seq_id) > 0) {
        return seq_id >= 0 && seq_id < LLAMA_MAX_SEQ;
    }

    auto & cells = v_cells[0];

    const auto [lo, hi] = llama_kv_cache_seq_run(cells, seq_id);
    if (lo == hi) {
        if (llama_kv_park_debug() && !cells.seq_pos_get(seq_id).empty()) {
            LLAMA_LOG_WARN("%s: seq %d: its %zu cells are not one run of its own\n", __func__, seq_id, cells.seq_pos_get(seq_id).size());
        }
        return cells.seq_pos_get(seq_id).empty(); // nothing to park, or a run that cannot move
    }

    park_compact();

    const uint32_t n     = hi - lo;
    const uint32_t bound = park_bound();
    if (n > bound) {
        return false;
    }
    const uint32_t dst = bound - n;

    // the target run must hold nothing but free cells and cells of the run itself
    for (uint32_t i = dst; i < bound; ++i) {
        if (!cells.is_empty(i) && (i < lo || i >= hi)) {
            if (llama_kv_park_debug()) {
                LLAMA_LOG_WARN("%s: seq %d [%u, %u): cell %u of the target [%u, %u) is taken (seq %d)\n", __func__, seq_id, lo, hi,
                        i, dst, bound, cells.seq_count(i) == 1 ? cells.seq_get(i) : -1);
            }
            return false;
        }
    }

    park_move(lo, dst, n);
    parked[seq_id] = { dst, bound };
    if (llama_kv_park_debug()) {
        LLAMA_LOG_WARN("%s: seq %d [%u, %u) -> [%u, %u)\n", __func__, seq_id, lo, hi, dst, bound);
    }

    auto & head = v_heads[0];
    head = std::min(head, lo);

    return true;
}

bool llama_kv_cache::seq_unpark(llama_seq_id seq_id) {
    const auto it = parked.find(seq_id);
    if (it == parked.end()) {
        return true;
    }

    auto & cells = v_cells[0];

    const auto [lo, hi] = llama_kv_cache_seq_run(cells, seq_id);
    if (lo == hi) {
        return false;
    }
    const uint32_t n = hi - lo;

    const auto range = it->second;
    parked.erase(it);
    const uint32_t bound = park_bound();

    // the lowest run of n cells below the remaining parked ones that holds nothing but free cells and cells of the run
    uint32_t dst = 0;
    uint32_t len = 0;
    for (uint32_t i = 0; i < bound && len < n; ++i) {
        if (cells.is_empty(i) || (i >= lo && i < hi)) {
            if (len == 0) {
                dst = i;
            }
            len++;
        } else {
            len = 0;
        }
    }
    if (len < n) {
        if (llama_kv_park_debug()) {
            LLAMA_LOG_WARN("%s: seq %d [%u, %u): no run of %u free cells below %u\n", __func__, seq_id, lo, hi, n, bound);
        }
        parked[seq_id] = range;
        return false;
    }

    park_move(lo, dst, n);
    if (llama_kv_park_debug()) {
        LLAMA_LOG_WARN("%s: seq %d [%u, %u) -> [%u, %u)\n", __func__, seq_id, lo, hi, dst, dst + n);
    }

    park_compact();

    return true;
}

bool llama_kv_cache::seq_parked(llama_seq_id seq_id) const {
    return parked.count(seq_id) > 0;
}


bool llama_kv_cache::can_compact(llama_seq_id seq_id) const {
    if (!can_park()) {
        return false;
    }
    if (kv_region || kv_pool_page != 0) {
        return false;
    }
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size() || seq_to_stream[seq_id] != 0) {
        return false;
    }
    if (parked.count(seq_id) > 0) {
        return false;
    }

    const auto & cells = v_cells[0];
    const auto & sp    = cells.seq_pos_get(seq_id);
    const uint32_t n   = sp.size();
    if (n == 0) {
        return true;
    }

    const uint32_t bound = parked.empty() ? cells.size() : park_bound();
    if (n > bound) {
        return false;
    }

    // already compact (every launch of a solo slot checks this): the checks below all hold
    if (seq_is_compact(seq_id, n)) {
        return true;
    }

    // every cell of the sequence must belong to it alone and sit below the parked region
    for (const auto & [pos, i] : sp) {
        GGML_UNUSED(pos);
        if (i >= bound || cells.seq_count(i) != 1) {
            return false;
        }
    }

    // the low target range [0, n) must hold only this sequence's own cells or free cells
    for (uint32_t i = 0; i < n; ++i) {
        if (!cells.is_empty(i) && !cells.seq_has(i, seq_id)) {
            return false;
        }
    }

    return true;
}

bool llama_kv_cache::seq_is_compact(llama_seq_id seq_id, uint32_t n) const {
    return v_cells[0].seq_is_compact(seq_id, n);
}

bool llama_kv_cache::seq_compact(llama_seq_id seq_id) {
    if (!can_compact(seq_id)) {
        return false;
    }

    auto & cells = v_cells[0];
    const auto & sp = cells.seq_pos_get(seq_id);
    const uint32_t n = sp.size();
    if (n == 0) {
        return true;
    }

    // the identity layout: nothing to move (the general check below walks the position set)
    if (seq_is_compact(seq_id, n)) {
        return true;
    }

    std::vector<uint32_t> src;
    src.reserve(n);
    for (const auto & [pos, i] : sp) {
        GGML_UNUSED(pos);
        src.push_back(i);
    }

    // the leading cells that are in place stay there
    uint32_t k0 = 0;
    while (k0 < n && src[k0] == k0) {
        ++k0;
    }

    // cells in increasing order only move down: runs with consecutive source cells can move as blocks, in order
    struct run_t { uint32_t src0; uint32_t dst0; uint32_t len; };
    std::vector<run_t> runs;
    uint32_t n_blocks = 0;
    bool     blocks   = true;
    for (uint32_t k = k0; k < n && blocks; ) {
        uint32_t len = 1;
        while (k + len < n && src[k + len] == src[k] + len) {
            ++len;
        }
        runs.push_back({ src[k], k, len });
        n_blocks += llama_kv_move_blocks(src[k], k, len);
        blocks    = n_blocks <= LLAMA_KV_MOVE_MAX_BLOCKS && (k == k0 || src[k] > src[k - 1]);
        k += len;
    }

    if (blocks) {
        for (const auto & r : runs) {
            park_move(r.src0, r.dst0, r.len);
        }
    } else {
        // out of order (another sequence ran next to this one) or in many pieces
        src.erase(src.begin(), src.begin() + k0);
        cells_move(src, k0);
    }

    v_heads[0] = n < cells.size() ? n : 0;

    if (llama_kv_park_debug()) {
        LLAMA_LOG_WARN("%s: seq %d compacted to [0, %u)\n", __func__, seq_id, n);
    }

    return true;
}

bool llama_kv_cache::can_park() const {
    // shared cells (another cache reads them), a transposed V, or a sliding-window cache, which reuses the cells that fall
    // out of a sequence's window -- another sequence's included -- so it cannot keep cells off limits
    return n_stream == 1 && other == nullptr && v_cells_impl.use_count() == 1 && !v_trans && n_swa == 0;
}

// seq_rm's scan for one sequence, bounded by the parked region (patch-restructure T5: moved out of `seq_rm`).
// Returns the lowest freed cell, or `cells.size()` when nothing was freed.
uint32_t llama_kv_cache::seq_rm_scan(llama_kv_cells & cells, llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    // This SUPERSEDES the R09 adoption of upstream #32380's `seq_rm(seq_id, p0, p1)` for this call site:
    // that API walks the per-sequence index and has no notion of the parked region, so it would scan -- and
    // could free -- the cells a parked idle slot owns.  Block 12's scan is bounded by `park_bound()`
    // instead, which is both the correctness requirement (a parked cell belongs to no live sequence) and
    // the point of the bound (issue #273: 245760 cells scanned per speculative step for a 10.5K sequence).
    // A future upstream `seq_rm_below(seq_id, p0, p1, lim)` would be the fast form of the same thing.
    uint32_t new_head = cells.size();

    // only the used range can match: an empty cell's pos is -1 (bounds taken before the loop changes them).
    // Parked sequences (seq_park) hold the cells from park_bound() up and no other sequence has a cell there, so a
    // sequence that is not parked stops below the bound -- the range get_n_kv() decodes over.  Without that a parked
    // idle slot at the top of the cache made every removal scan the whole cache (issue #273: 245760 cells scanned
    // per speculative step while the live sequence held 10.5K).
    const bool below_park = !parked.empty() && parked.count(seq_id) == 0;
    const uint32_t i_end = below_park ? cells.used_max_p1_below(park_bound()) : cells.used_max_p1();
    for (uint32_t i = cells.used_min(); i < i_end; ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id) && cells.seq_rm(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    return new_head;
}


// parking's bookkeeping after a removal or a keep: drop the entries whose sequence is gone
// (patch-restructure T5: moved out of seq_rm/seq_keep).
void llama_kv_cache::park_refresh_if_any() {
    if (!parked.empty()) {
        park_refresh();
    }
}


// (patch-restructure T5: moved out of `seq_cp`).
void llama_kv_cache::park_give_up_copy(llama_seq_id seq_id_src, llama_seq_id seq_id_dst) {
    if (parked.count(seq_id_src) > 0 || parked.count(seq_id_dst) > 0) {
        parked.clear(); // a copy out of (or into) the parked cells: give up parking rather than hide cells from the range
    }
}


// (patch-restructure T5: moved out of `prepare`).  `func` is `prepare`'s name, see kv_region_buft_pick.
void llama_kv_cache::park_give_up_batch(const std::vector<llama_ubatch> & ubatches, const char * func) {
    // a batch for a parked sequence (the caller did not seq_unpark() it): parking is given up, so that the attention
    // range (get_n_kv) never stops below cells of a sequence in the batch.  No data move here: a decode may be in flight
    if (!parked.empty()) {
        for (const auto & ubatch : ubatches) {
            for (uint32_t s = 0; s < ubatch.n_seqs_unq && !parked.empty(); ++s) {
                if (parked.count(ubatch.seq_id_unq[s]) > 0) {
                    LLAMA_LOG_WARN("%s: a batch for parked seq %d: parking is given up\n", func, ubatch.seq_id_unq[s]);
                    parked.clear();
                }
            }
        }
    }
}

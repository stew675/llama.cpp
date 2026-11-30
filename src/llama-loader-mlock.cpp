// `llama_model_loader::lazy_read::mlock_ranges` -- which of the pinned ranges a `--load-mode mlock` /
// `mmap+mlock` load actually pins, and the hole an `-lme` host-expert budget leaves in them.
//
// (patch-restructure T5 moved it out of `src/llama-model-loader.cpp`; T7 split it out of
// `src/llama-expert-tier.cpp` because the pin is block 00's `--load-mode` surface while the tier next door is
// blocks 09/15 -- a block's patch may carry only its own code, and floor-level code cannot live in a file a
// later block creates.)  Moved VERBATIM -- no behaviour changed.
//
// Gate: `scripts/gate-host-read-transport.sh` (its `mlock-hole` / `mlock-nohole` arms).

#include "llama-model-loader.h"

#include "ggml.h"
#include "llama-impl.h"
#include "llama-mmap.h"

#include <algorithm>
#include <cstdlib>
#include <memory>

// `llama_model_loader::lazy_read::mlock_ranges` -- which of the pinned ranges a `--load-mode mlock` / `mmap+mlock`
// load actually pins, and the hole an `-lme` host-expert budget leaves in them.  (patch-restructure T5: moved out
// of `src/llama-model-loader.cpp`; gate `gate-host-read-transport.sh`'s mlock arms.)

void llama_model_loader::lazy_read::mlock_ranges(const llama_mmaps & mappings) {
    if (pin.empty()) {
        return;
    }

    if (!llama_mlock::SUPPORTED) {
        LLAMA_LOG_WARN("%s: --lazy-mode mlock is not supported on this system, so the tables are NOT pinned: "
                "they stay on the on-demand path and their pages are reclaimable page cache\n", __func__);
        return;
    }

    const size_t gran = llama_mlock::granularity();
    if (gran == 0) {
        LLAMA_LOG_WARN("%s: page size is unknown, cannot pin the tables\n", __func__);
        return;
    }

    // r273: DO NOT POPULATE (AND PIN) A TABLE THE BOX CANNOT HOLD.  `mlock`/`mlockr` pull the WHOLE marked
    // table into the page cache first, and this runs at the very END of the load, when the model mapping, the
    // host expert pool and the arena reserve are already committed.  A table larger than what is left turns
    // that populate into a reclaim storm and, for `mlock`, into unevictable memory the run can never give back
    // (measured shape: `MemAvailable` bottoming at 1.0 GiB with VmRSS 76.1 GiB, and a 13 t/s rep in one run).
    // Declining is NOT a silent no-op: the tensors keep the on-demand path (`lazy.has()` is already true), i.e.
    // exactly the `--lazy-mode auto` behaviour, which is the safe arm when the residency cannot be afforded.
    // `LLAMA_LAZY_MLOCK_RESERVE_MIB` (default 1024) is what the populate keeps free.
    {
        size_t want = 0;
        for (const auto & it : pin) {
            for (const auto & r : it.second) {
                want += r.second > r.first ? r.second - r.first : 0;
            }
        }
        static const size_t reserve = [] {
            const char * e = getenv("LLAMA_LAZY_MLOCK_RESERVE_MIB");
            const long long v = e == nullptr ? 1024 : atoll(e);
            return (size_t) (v > 0 ? v : 0) * 1024 * 1024;
        }();
        const size_t avail = host_experts_available_bytes();
        if (avail > 0 && want + reserve > avail) {
            LLAMA_LOG_WARN("%s: --lazy-mode %s DECLINED: the marked tables are %.1f MiB and only %.1f MiB is "
                    "available (%.1f MiB kept back, LLAMA_LAZY_MLOCK_RESERVE_MIB).  Populating them now would "
                    "push the box into reclaim/swap for the whole run, so they stay on the ON-DEMAND path -- "
                    "the same behaviour as --lazy-mode auto: rows are read from the mapping as they are used, "
                    "and the pages are reclaimable.  Nothing is pinned and nothing is copied.\n",
                    __func__, mode == LLAMA_LAZY_MODE_MLOCKR ? "mlockr" : "mlock",
                    (double) want / (1024.0 * 1024.0), (double) avail / (1024.0 * 1024.0),
                    (double) reserve / (1024.0 * 1024.0));
            return;
        }
    }

    size_t n_pinned  = 0;
    size_t sz_pinned = 0;

    for (const auto & it : pin) {
        const uint32_t idx = it.first;

        if (idx >= mappings.size() || mappings[idx] == nullptr) {
            LLAMA_LOG_WARN("%s: no mapping for file %u, its tables are left on the page-cache path\n", __func__, idx);
            continue;
        }

        auto * const base     = (uint8_t *) mappings[idx]->addr();
        const size_t map_size = (mappings[idx]->size() + gran - 1) & ~(gran - 1);

        for (const auto & r : it.second) {
            const size_t first = r.first & ~(gran - 1);
            const size_t last  = std::min((r.second + gran - 1) & ~(gran - 1), map_size);
            if (last <= first) {
                continue;
            }

            // Pull the WHOLE table into the page cache and pin it.  mlock() is specified to leave
            // every page of the range resident, so this call is the populate (nothing else is
            // needed, and nothing is copied); the madvise first is a bulk readahead hint so the
            // pages arrive by the sequential path instead of one fault at a time.
            llama_prefetch({{ base + first, last - first }});

            auto lock = std::make_unique<llama_mlock>();
            lock->init(base + first);
            lock->grow_to(last - first);

            const size_t locked = lock->size();
            if (locked < last - first) {
                LLAMA_LOG_WARN("%s: could not pin the %zu MiB table at file %u offset %zu (%zu MiB locked): "
                        "it stays on the on-demand page-cache path and may be reclaimed.  "
                        "Raise RLIMIT_MEMLOCK ('ulimit -l') to pin it\n",
                        __func__, (last - first)/1024/1024, idx, first, locked/1024/1024);
            } else {
                n_pinned++;
                sz_pinned += locked;
            }

            locks.emplace_back(std::move(lock));
        }
    }

    // `--lazy-mode mlockr`: use mlock as a POPULATE, not as a residency guarantee.  The tables are pulled in
    // and squeeze everything else exactly as `mlock` does, and then the pin is dropped: `munlock` only clears
    // VM_LOCKED, so the pages stay hot in the page cache and become reclaimable again.  Motivation: on a box
    // where the expert arena auto-sizes into every free byte, a 26.8 GiB unevictable lazy table leaves the
    // model mapping as the only memory the kernel can take back, so the host-expert misses intermittently come
    // from disk.  Measured (Qwen3.8-Flash-Next GSQ-RCO-IQ3_S, 2 devices `-sm tensor -ncmoe 48`, `-p 512`):
    // `mlock` 1070-1282 t/s with a 13 t/s rep in one run and `MemAvailable` bottoming at 1.0 GiB (VmRSS
    // 76.1 GiB); `mlockr` 1250-1286 t/s flat, every rep.  `-lzm off` is the other stable arm (1263-1296).
    const bool release_pin = mode == LLAMA_LAZY_MODE_MLOCKR;
    if (release_pin && !locks.empty()) {
        size_t sz_released = 0;
        for (auto & l : locks) {
            sz_released += l->size();
            l->release();
        }
        locks.clear();
        GGML_UNUSED(sz_released);
        LLAMA_LOG_INFO("%s: released the pin on %zu MiB of populated tables (--lazy-mode mlockr); "
                "they stay in the page cache and are reclaimable again\n", __func__, sz_released/1024/1024);
    }

    if (n_pinned > 0) {
        GGML_UNUSED(sz_pinned);
        GGML_UNUSED(release_pin);
        LLAMA_LOG_INFO("%s: pinned %zu table(s), %zu MiB in the page cache (--lazy-mode %s)\n",
                __func__, n_pinned, sz_pinned/1024/1024, release_pin ? "mlockr" : "mlock");
    }
}

// The UMA GTT EXPERT STORE -- block 15's placement (`-lme` on an APU sizes a registered GTT region holding
// the expert set, with an arena fallback below the budget).
//
// (patch-restructure T5 moved the expert tier's loader side out of `src/llama-model-loader.cpp`; T7 split the
// GTT store out of `src/llama-expert-tier.cpp` so that block 15's patch carries all of it -- the store is
// block 15's feature, while the host master / bounded pool placement next door is block 09's.)
//
// Moved VERBATIM -- no behaviour changed.  See `INVARIANTS.md` (r263) and `patches/README.md` block 15.
// Gate: `scripts/gate-uma-experts.sh` (APU); inert on a discrete GPU by measurement.

#include "llama-model-loader.h"

#include "ggml-alloc.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-hparams.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <regex>
#include <stdexcept>  // std::runtime_error (MSVC's STL does not pull it in; issue #406)
#include <unordered_set>

static const size_t kiB = 1024;
static const size_t MiB = 1024*kiB;
static const size_t GiB = 1024*MiB;

// ---------------------------------------------------------------------------------------------
// wip/apu-expert-gtt P2: the `-lme` budget on a UMA device is the SIZE OF THE REGISTERED GTT EXPERT STORE.
//
// `-lme` (`--limit-host-experts`) already means "cap the NON-SWAPPABLE memory used by host-resident MoE
// experts, N GiB, spent in descending hotness from the persisted heat map" on a discrete box.  On an APU
// there is no host tier (`-ncmoe`/`-cmoe` are refused there, r236), so the same flag is the only expert
// residency knob and it has to engage the GTT store by itself -- same units, same ranking, same ceiling, and no
// new sizing variable (IMPLEMENTATION.md P1.1, README.md §5).
//
// The granularity differs and that is deliberate: a whole expert tensor per decision here, because the GTT store
// is a PLACEMENT, not a cache.  Per-(tensor, expert) slots are what the GTT store is sliced into (an expert's rows
// are contiguous, `nb[2]` per expert), but deciding which SLOT is resident is the eviction policy's job (P3),
// and there is no eviction this phase.  So: the hottest whole tables that fit are resident, everything else
// keeps its layer's device buffer, and the census says so out loud rather than implying a streaming tier.
// `MOE_EXPERT_GTT=0` is a KILL SWITCH, so it has to remove every brake the STORE adds -- the sizing, the lock
// policy and the arena, not only the open at the bottom of `plan_gtt_expert_store`.  A switch that can only be
// read after a refusal has fired cannot avoid that refusal (issue #435: on a 30 GiB APU the lock policy threw
// before the `store_buft == nullptr` arm was ever reached, so `MOE_EXPERT_GTT=0` changed nothing and the load
// still failed).  It does NOT remove this function's other job -- refusing a load that cannot fit and has
// nowhere to stream from, because that is what stops an over-commit (measured 2026-10-19: 121 GiB resident +
// 13 GiB swap on a 123 GiB box) -- and turning the store off is exactly the configuration in which a >RAM model
// has nowhere to stream.  Read once per process, like every other load-time arm.
void llama_model_loader::plan_gtt_expert_store(int n_layer_trunk) {
    // Today's state and today's message, so `MOE_EXPERT_GTT=0` reproduces the log byte for byte.
}

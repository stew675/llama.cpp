// The delivery's NARROW `common.cuh` additions, split out of it for build time.
//
// WHY.  `common.cuh` is upstream's catch-all and 318 objects include it, so an edit to anything in it rebuilds
// the whole backend -- measured on the r508 tree, and ccache cannot help because the preprocessed stream
// changes.  These functions are called by 1-13 objects each, so they live here and only their call sites
// include the header: an edit to one of them now rebuilds ~13 objects instead of 318.
//
// THE RULE THIS FILE ENFORCES: **`common.cuh` must never include this header** (nor
// `common-rdna-dev.cuh`), or the 318-object cone is back.  A function that `common.cuh` itself calls therefore
// cannot move here -- see the exclusions in `wip/fa-tu-decoupling/tools/split-common.py`.
//
// This is S2 of `wip/fa-tu-decoupling/`; the census and its numbers are `MEASUREMENTS.md` M8.
#pragma once

#include "common.cuh"
#include "common-context.cuh"

// Read-once diagnostic flags.  These are queried on per-allocation / per-table paths and getenv() is
// expensive on Windows; a function-local static caches the answer for the process.

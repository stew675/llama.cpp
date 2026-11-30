// The delivery's NARROW device-side `common.cuh` additions, split out of it for build time.
//
// Same rule as `common-rdna-host.cuh` (read that header first): **`common.cuh` must never include this file**,
// and nothing here may be called from `common.cuh` itself.  These three are device helpers whose callers are
// `unary.cu` plus the two tile-kernel headers, so an edit rebuilds ~11 objects instead of 318.
#pragma once

#include "common.cuh"


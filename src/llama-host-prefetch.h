#pragma once

// Delivery-only host prefetch helpers (block 0012): kept out of the hub header
// src/llama-mmap.h so editing them costs a single narrow include cone instead
// of the 27-object llama-mmap.h cone (INVARIANTS r571/r593).

#include "llama-mmap.h"

#include <cstddef>
#include <cstdint>

// Host OS page size in bytes (0 if unavailable).
size_t llama_os_page_size();

// True when host physical memory is under reclaim pressure (or cannot be queried).
bool llama_os_memory_pressure();

// Result of submitting a batch of memory ranges to the host OS prefetch API.
struct llama_prefetch_result {
    bool     ok              = false; // true if OS accepted (or input was empty)
    uint64_t os_calls        = 0;     // OS prefetch calls that succeeded
    uint64_t submitted_pages = 0;     // distinct OS pages actually submitted and accepted
};

// Prefetch the host pages covering these memory ranges and report OS acceptance
// plus distinct page count actually submitted.
llama_prefetch_result llama_prefetch_checked_ex(llama_memory_ranges mr);

// Prefetch the host pages covering these memory ranges.
// Returns true if the OS accepted the request (or mr was empty), false otherwise.
bool llama_prefetch_checked(llama_memory_ranges mr);

bool ggml_cuda_gtt_store_wanted();

// `MOE_EXPERT_GTT_RO` (default 1): register the region ReadOnly (the 232 GB/s arm).  0 = register it
// writable (the measured 60 GB/s arm) -- the A/B that proves the flag does something on THIS region.
size_t ggml_cuda_gtt_store_lockable();

// Open the GTT store on `device` with `extent_bytes` of capacity and record the budget's source string (the
// census prints it verbatim).  Does NOT allocate or register yet: `--fit` loads with `no_alloc`, and a probe
// load must not reserve 40 GiB of non-swappable RAM.  The region is created at the first real carve.
// Returns false (and fills `err`) when the GTT store is unavailable, already open with a different extent, or
// the platform cannot give it the one address the design needs.
void * ggml_cuda_gtt_store_carve(int device, size_t size);
void   ggml_cuda_gtt_store_release(int device, void * p, size_t size);

// The largest single run still free (0 when the store is not open).  The cache's arena sizing asks this to
// avoid a failed allocation, and the census prints it.
size_t ggml_cuda_gtt_store_largest_free(int device);

// For a SECOND load in the same process: how many bytes it may still place in the live store (SIZE_MAX when no
// store is open, i.e. "size your own").  See `ggml_cuda_gtt_store_free_bytes` in the .cu.
size_t ggml_cuda_gtt_store_free_bytes(int device);

// The one `-lv 4` census line: extent requested vs realised, the budget source, the registration mode, the
// huge-page granularity, the slots and the bytes the loader read from the GGUF into the GTT store.
void ggml_cuda_gtt_store_report(int device, size_t filled_bytes, int n_tables, int64_t n_slots);

// Unregister and release every GTT store (idempotent; also runs at process exit).  The region is `mmap`ed so the
// kernel reclaims it anyway, but the registration is a HOLD (probe 09) and must be dropped explicitly.
void ggml_cuda_gtt_store_free();

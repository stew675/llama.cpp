#pragma once

// The C ABI of the cross-architecture collective module (`libggml-multi-ar.so`, `ggml-multi-ar.dll`; issue #453,
// `TODO` #456; the campaign, now `archive/work/mixed-ce-allreduce`, sec 14).  This header is what the COMM LAYER
// compiles against: it declares the shape of the calls and the version word, and NOTHING that would make the
// backend library link against the module.  The module is opened privately, through the platform shim in
// `multi-ar-dynlib.h`, and only when a split spans per-arch libraries -- so every call goes through a pointer this
// header's types describe.
//
// A module whose version word is not the one compiled here MUST be refused: both sides exchange plain HIP
// streams, device pointers, an element count and a ggml type, but the SHAPE of the calls is the module's.

#include <cstdint>
#include <cstddef>

// ABI 2 (TODO #464): the two SLICE forms -- the token-axis reduce-scatter and all-gather that sequence parallelism
// needs -- join the all-reduce.  ABI 3 (TODO #495): the 8-bit copy-engine wire (`GGML_CUDA_ALLREDUCE=q8ce`) is a
// per-handle wire selection (`ggml_multi_ar_set_wire`) rather than a separate call shape; it is part of the word
// because an ABI 2 module silently drops the q8 request to its bf16 wire.  A module and the library that hosts it
// ship together (one image, one build), so the version word is what keeps a stale pair apart: a module speaking
// another ABI is refused by this library and vice versa, and the mixed domain then keeps its per-rank exchange
// rather than calling through a struct whose layout differs.
#define GGML_MULTI_AR_ABI_VERSION 3u

// Wire selector for `ggml_multi_ar_set_wire`: 0 is the default bf16 wire (unchanged behaviour), 1 selects the
// lossy q8_0/Hadamard wire for the large-tensor copy-engine forms (`GGML_CUDA_ALLREDUCE=q8ce`).  The module itself
// never enables q8 implicitly: a handle starts on bf16 and only the caller's explicit selection moves it.
#define GGML_MULTI_AR_WIRE_BF16 0
#define GGML_MULTI_AR_WIRE_Q8   1

// The module's file name.  It is deliberately OUTSIDE the loader's `libggml-<backend>-*` pattern: a candidate
// that matches that pattern and carries no `gfx` token is selected as a backend variant and opened on every
// start (`ggml_backend_variant_serves()` returns `!has_gfx`), which is the open-and-close class r401's loader
// rule exists to prevent -- measured, the campaign README sec 14.1 finding (a).  Windows names the same library
// without the `lib` prefix (its own shared-library convention), so one macro carries both.
#if defined(_WIN32)
#define GGML_MULTI_AR_LIBRARY "ggml-multi-ar.dll"
#else
#define GGML_MULTI_AR_LIBRARY "libggml-multi-ar.so"
#endif

typedef uint32_t (*ggml_multi_ar_abi_version_fn)(void);
typedef void *   (*ggml_multi_ar_init_fn)(const int32_t * ordinals, void * const * streams, int32_t n_ranks);
typedef bool     (*ggml_multi_ar_allreduce_fn)(void * ar, void ** ptrs, int64_t ne, int32_t type,
                                               const uint8_t * compute_flags, void * const * streams);
// The sequence-parallel slice forms (ABI 2).  RAW pointers: one device pointer per rank, the element counts, the
// token-slice offsets, and the rank's launch streams.  `compute_flags` is the all-reduce's own per-rank flag (an
// inactive rank contributes zeros).  Both return false when the module cannot serve the call, and the caller then
// falls back exactly as it does for a declined all-reduce.
typedef bool     (*ggml_multi_ar_reduce_scatter_fn)(void * ar, void ** srcs, void ** dsts, const int64_t * offs,
                                                    const int64_t * dst_ne, int64_t ne, int32_t type,
                                                    const uint8_t * compute_flags, void * const * streams);
typedef bool     (*ggml_multi_ar_all_gather_fn)(void * ar, void ** srcs, const int64_t * src_ne, void ** dsts,
                                                const int64_t * offs, int64_t ne, int32_t type, int32_t wire,
                                                void * const * streams);
typedef bool     (*ggml_multi_ar_set_wire_fn)(void * ar, int32_t wire);   // ABI 3
typedef uint64_t (*ggml_multi_ar_calls_fn)(const void * ar);
typedef void     (*ggml_multi_ar_free_fn)(void * ar);

// The architecture list this module was COMPILED for, as a comma-separated string of the same form the per-arch
// libraries use ("gfx1201,gfx1100"), or "" when the build carried none.  OPTIONAL, and it does not change the ABI
// version: it answers a question about the module's BUILD, not about the shape of a call, so a caller that does
// not ask is unaffected and an older module simply does not export it (the caller then keeps its previous
// behaviour).  Why it exists (`TODO` #463, retired -- `WORKLOG.md` 261209.007): a module whose list does not
// cover a rank's architecture launches
// kernels with no code object for it, which is `invalid kernel file` and a process abort -- the transport must
// DECLINE such a rank set at init instead, so the domain falls back to the per-rank exchange (`mixedce`) and the
// run survives.  The list is the union of every architecture any rank will run on, never the local one.
typedef const char * (*ggml_multi_ar_arches_fn)(void);

struct ggml_multi_ar_api {
    void *                        lib;
    ggml_multi_ar_abi_version_fn abi_version;
    ggml_multi_ar_init_fn        init;
    ggml_multi_ar_allreduce_fn   allreduce;
    ggml_multi_ar_reduce_scatter_fn reduce_scatter;   // ABI 2
    ggml_multi_ar_all_gather_fn     all_gather;       // ABI 2
    ggml_multi_ar_set_wire_fn    set_wire;            // ABI 3
    ggml_multi_ar_calls_fn       calls;
    ggml_multi_ar_free_fn        free_fn;
    ggml_multi_ar_arches_fn      arches;   // optional; null on a module that does not answer
};

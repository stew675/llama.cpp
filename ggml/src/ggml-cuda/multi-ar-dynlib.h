#pragma once

#include <cstddef>

// A PORTABLE DYNAMIC-LIBRARY SHIM for the cross-architecture collective module (`libggml-multi-ar.so` / `.dll`,
// issue #453, `TODO` #456).  Five calls, one call site, two platforms.
//
// WHY IT IS A SEPARATE UNIT.  Issue #453 is reported on a Windows box, so the module and the code that opens it
// must exist on Windows as well -- but `<dlfcn.h>` and the kernel32 calls are different interfaces, and
// `<windows.h>` brings tens of thousands of macros (`ERROR`, `DELETE`, `IN`, `OUT`, `min`, `max`, ...) into
// whatever compiles it.  `ggml-cuda.cu` is the delivery's largest translation unit and none of that belongs in
// it.  So the platform difference lives here: <dlfcn.h> on POSIX, <windows.h> in this file only, and the call
// site in `ggml-cuda.cu` names neither.  This is the pattern `scripts/check-windows-portability.sh` prescribes
// for a POSIX-only call (the host pool's `pool_open_file`/`pool_pread`/... helpers are the model): the real call
// on the platform that has it, and a guard everywhere else.
//
// It is deliberately NOT a `ggml-` backend interface: no handle type, no state, nothing but the five operations
// the module's open path needs.

// The directory of the module this call is made FROM, without a trailing separator.  `symbol` must be an address
// inside the calling module (a function pointer is the natural choice): a compiled-in path is not an answer,
// because the module ships beside the per-arch backend library in an image (/app/lib) and beside the executable
// in a source build (bin/).  Returns false when the path cannot be resolved or does not fit `cap`.
bool ggml_cuda_dynlib_self_dir(const void * symbol, char * out, size_t cap);

// Open a library by path.  Returns null on failure; `ggml_cuda_dynlib_error()` says why.
void * ggml_cuda_dynlib_open(const char * path);

// Resolve one symbol in an opened library.  Returns null when the library does not export it.
void * ggml_cuda_dynlib_sym(void * lib, const char * name);

// The last open/symbol error, as text.  A static buffer: the caller logs it immediately.
const char * ggml_cuda_dynlib_error();

// Release a library opened by `ggml_cuda_dynlib_open`.
void ggml_cuda_dynlib_close(void * lib);

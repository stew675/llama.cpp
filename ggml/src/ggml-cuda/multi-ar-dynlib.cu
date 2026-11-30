#include "multi-ar-dynlib.h"

#include <cstdio>
#include <cstring>

// The platform halves of the shim declared in `multi-ar-dynlib.h`.  Only one of them is compiled, and the other
// platform's headers are never reached -- which is the whole point of the unit.

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

bool ggml_cuda_dynlib_self_dir(const void * symbol, char * out, size_t cap) {
    if (out == nullptr || cap < 2 || symbol == nullptr) {
        return false;
    }
    HMODULE mod = nullptr;
    // FROM_ADDRESS: the address names a function in the module we want.  UNCHANGED_REFCOUNT: this is a query, not
    // an acquisition, so it must not pin the library.
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCSTR) symbol, &mod) == 0 || mod == nullptr) {
        return false;
    }
    const DWORD n = GetModuleFileNameA(mod, out, (DWORD) cap);
    if (n == 0 || (size_t) n >= cap) {
        return false;
    }
    // Strip the file name: everything up to and including the last separator.
    for (size_t i = (size_t) n; i > 0; --i) {
        if (out[i - 1] == '\\' || out[i - 1] == '/') {
            out[i - 1] = '\0';
            return i > 1;
        }
    }
    return false;   // no separator: an unresolvable path is a refusal, not a guess
}

void * ggml_cuda_dynlib_open(const char * path) {
    return (void *) LoadLibraryA(path);
}

void * ggml_cuda_dynlib_sym(void * lib, const char * name) {
    if (lib == nullptr || name == nullptr) {
        return nullptr;
    }
    return (void *) GetProcAddress((HMODULE) lib, name);
}

const char * ggml_cuda_dynlib_error(void) {
    // A numeric code rather than FormatMessageA's text: this is a log line, and the code is what a reporter pastes
    // into an issue.  Static and overwritten by the next failure, which is why the caller logs it at once.
    static char buf[64];
    snprintf(buf, sizeof(buf), "GetLastError=%lu", (unsigned long) GetLastError());
    return buf;
}

void ggml_cuda_dynlib_close(void * lib) {
    if (lib != nullptr) {
        FreeLibrary((HMODULE) lib);
    }
}

#else   // POSIX

#include <dlfcn.h>

bool ggml_cuda_dynlib_self_dir(const void * symbol, char * out, size_t cap) {
    if (out == nullptr || cap < 2 || symbol == nullptr) {
        return false;
    }
    Dl_info info = {};
    if (dladdr((void *) symbol, &info) == 0 || info.dli_fname == nullptr) {
        return false;
    }
    const size_t len = strlen(info.dli_fname);
    if (len + 1 > cap) {
        return false;
    }
    memcpy(out, info.dli_fname, len + 1);
    // Strip the file name, keeping the directory: `/app/lib/libggml-hip-gfx1201.so` -> `/app/lib`.
    for (size_t i = len; i > 0; --i) {
        if (out[i - 1] == '/') {
            out[i - 1] = '\0';
            return i > 1;
        }
    }
    return false;
}

void * ggml_cuda_dynlib_open(const char * path) {
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}

void * ggml_cuda_dynlib_sym(void * lib, const char * name) {
    return lib != nullptr && name != nullptr ? dlsym(lib, name) : nullptr;
}

const char * ggml_cuda_dynlib_error(void) {
    const char * err = dlerror();
    return err != nullptr ? err : "dlopen failed";
}

void ggml_cuda_dynlib_close(void * lib) {
    if (lib != nullptr) {
        dlclose(lib);
    }
}

#endif

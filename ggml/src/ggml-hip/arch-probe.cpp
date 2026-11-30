// The arch probe (r401).  Answers ONE question for the backend loader: which GPU architectures are visible
// to this process?
//
// WHY IT IS A SEPARATE, TINY LIBRARY WITH NO DEVICE CODE.  The image ships one HIP backend library per
// architecture (`libggml-hip-gfx1201.so`, ...) because a fat multi-arch HIP object cannot link past ~2 GiB
// (x86-64 has no 64-bit TLS relocation; `INVARIANTS.md` r401).  `libggml.so` is backend-agnostic -- it has
// no HIP headers and must not link HIP -- so it cannot read `hipDeviceProp_t::gcnArchName` itself.  And it
// must NOT find out by opening each candidate backend and asking its score: a HIP backend library registers
// a fat binary when it is opened and unregisters it when it is closed, upstream's registry refuses to unload
// a live backend for exactly that reason ("backends cannot be safely unloaded..."), and a probe-then-close
// loop was measured to break the surviving library's kernel launches with `ROCm error: invalid device
// function` once three candidates were involved.
//
// So: this library includes HIP's *runtime API* only (no kernels, no `--offload-arch` device code, therefore
// no fat binary to register), which makes opening and closing it free of side effects.  The loader opens it,
// asks this function, closes it, and then opens ONLY the backend libraries for the arches reported here.
//
// The C ABI is deliberate: it is called through dlsym from ggml-backend-reg.cpp.
//
// Returns the number of architectures written into `out` (space-separated, de-duplicated, order of device
// id), or 0 when no device is visible or the probe cannot be performed.  `out` is always NUL-terminated.

#include <hip/hip_runtime_api.h>

#include <cstdio>
#include <cstring>

#define GGML_HIP_ARCH_MAX_DEVICES 16

// "gfx1201:sramecc+:xnack-" -> "gfx1201"
static void ggml_hip_arch_name(const char * gcn_arch_name, char * out, size_t out_len) {
    size_t n = 0;
    while (gcn_arch_name[n] != '\0' && gcn_arch_name[n] != ':' && n + 1 < out_len) {
        out[n] = gcn_arch_name[n];
        n++;
    }
    out[n] = '\0';
}

extern "C" int ggml_hip_visible_arches(char * out, int out_len) {
    if (out == nullptr || out_len <= 0) {
        return 0;
    }
    out[0] = '\0';

    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= 0) {
        return 0;
    }
    if (device_count > GGML_HIP_ARCH_MAX_DEVICES) {
        device_count = GGML_HIP_ARCH_MAX_DEVICES;
    }

    int n_arches = 0;
    for (int id = 0; id < device_count; id++) {
        hipDeviceProp_t prop;
        if (hipGetDeviceProperties(&prop, id) != hipSuccess) {
            continue;
        }
        char arch[64];
        ggml_hip_arch_name(prop.gcnArchName, arch, sizeof(arch));
        if (arch[0] == '\0') {
            continue;
        }
        // de-duplicate: a box with three identical cards reports one architecture
        bool seen = false;
        const size_t len = strlen(out);
        size_t pos = 0;
        while (pos < len) {
            size_t end = pos;
            while (end < len && out[end] != ' ') {
                end++;
            }
            if (end - pos == strlen(arch) && strncmp(out + pos, arch, end - pos) == 0) {
                seen = true;
                break;
            }
            pos = end + 1;
        }
        if (seen) {
            continue;
        }
        const int written = snprintf(out + len, (size_t) out_len - len, "%s%s", len > 0 ? " " : "", arch);
        if (written < 0 || (size_t) (len + (size_t) written) >= (size_t) out_len) {
            break;  // out of space: keep what was written
        }
        n_arches++;
    }

    return n_arches;
}

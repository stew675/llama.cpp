#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-dl.h"
#include "ggml-impl.h"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include <cctype>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#elif defined(__APPLE__)
#    include <mach-o/dyld.h>
#    include <dlfcn.h>
#else
#    include <dlfcn.h>
#    include <unistd.h>
#endif

// Backend registry
#ifdef GGML_USE_CPU
#include "ggml-cpu.h"
#endif

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#ifdef GGML_USE_HRX
#include "ggml-hrx.h"
#endif // GGML_USE_HRX

#ifdef GGML_USE_SYCL
#include "ggml-sycl.h"
#endif

#ifdef GGML_USE_VULKAN
#include "ggml-vulkan.h"
#endif

#ifdef GGML_USE_WEBGPU
#include "ggml-webgpu.h"
#endif

#ifdef GGML_USE_ZDNN
#include "ggml-zdnn.h"
#endif

#ifdef GGML_USE_OPENCL
#include "ggml-opencl.h"
#endif

#ifdef GGML_USE_HEXAGON
#include "ggml-hexagon.h"
#endif

#ifdef GGML_USE_BLAS
#include "ggml-blas.h"
#endif

#ifdef GGML_USE_RPC
#include "ggml-rpc.h"
#endif

#ifdef GGML_USE_VIRTGPU_FRONTEND
#include "ggml-virtgpu.h"
#endif

#ifdef GGML_USE_CANN
#include "ggml-cann.h"
#endif

#ifdef GGML_USE_ZENDNN
#include "ggml-zendnn.h"
#endif

#ifdef GGML_USE_OPENVINO
#include "ggml-openvino.h"
#endif

#ifdef GGML_USE_ET
#include "ggml-et.h"
#endif

namespace fs = std::filesystem;

static std::string path_str(const fs::path & path) {
    try {
#if defined(__cpp_lib_char8_t)
        // C++20 and later: u8string() returns std::u8string
        const std::u8string u8str = path.u8string();
        return std::string(reinterpret_cast<const char *>(u8str.data()), u8str.size());
#else
        // C++17: u8string() returns std::string
        return path.u8string();
#endif
    } catch (...) {
        return std::string();
    }
}

struct ggml_backend_reg_entry {
    ggml_backend_reg_t reg;
    dl_handle_ptr handle;
};

struct ggml_backend_registry {
    std::vector<ggml_backend_reg_entry> backends;
    std::vector<ggml_backend_dev_t> devices;

    ggml_backend_registry() {
#ifdef GGML_USE_CUDA
        register_backend(ggml_backend_cuda_reg());
#endif
#ifdef GGML_USE_METAL
        register_backend(ggml_backend_metal_reg());
#endif
#ifdef GGML_USE_HRX
        register_backend(ggml_backend_hrx_reg());
#endif // GGML_USE_HRX
#ifdef GGML_USE_SYCL
        register_backend(ggml_backend_sycl_reg());
#endif
#ifdef GGML_USE_VULKAN
    // Add runtime disable check
    if (getenv("GGML_DISABLE_VULKAN") == nullptr) {
        register_backend(ggml_backend_vk_reg());
    } else {
        GGML_LOG_DEBUG("Vulkan backend disabled by GGML_DISABLE_VULKAN environment variable\n");
    }
#endif
#ifdef GGML_USE_WEBGPU
        register_backend(ggml_backend_webgpu_reg());
#endif
#ifdef GGML_USE_ZDNN
        register_backend(ggml_backend_zdnn_reg());
#endif
#ifdef GGML_USE_VIRTGPU_FRONTEND
        register_backend(ggml_backend_virtgpu_reg());
#endif

#ifdef GGML_USE_OPENCL
        register_backend(ggml_backend_opencl_reg());
#endif
#ifdef GGML_USE_ZENDNN
        register_backend(ggml_backend_zendnn_reg());
#endif
#ifdef GGML_USE_HEXAGON
        register_backend(ggml_backend_hexagon_reg());
#endif
#ifdef GGML_USE_CANN
        register_backend(ggml_backend_cann_reg());
#endif
#ifdef GGML_USE_BLAS
        register_backend(ggml_backend_blas_reg());
#endif
#ifdef GGML_USE_RPC
        register_backend(ggml_backend_rpc_reg());
#endif
#ifdef GGML_USE_OPENVINO
        register_backend(ggml_backend_openvino_reg());
#endif
#ifdef GGML_USE_ET
        register_backend(ggml_backend_et_reg());
#endif
#ifdef GGML_USE_CPU
        register_backend(ggml_backend_cpu_reg());
#endif
    }

    ~ggml_backend_registry() {
        // FIXME: backends cannot be safely unloaded without a function to destroy all the backend resources,
        // since backend threads may still be running and accessing resources from the dynamic library
        for (auto & entry : backends) {
            if (entry.handle) {
                entry.handle.release(); // NOLINT
            }
        }
    }

    void register_backend(ggml_backend_reg_t reg, dl_handle_ptr handle = nullptr) {
        if (!reg) {
            return;
        }

        for (auto & entry : backends) {
            if (entry.reg == reg) {
                return;
            }
        }

#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: registered backend %s (%zu devices)\n",
            __func__, ggml_backend_reg_name(reg), ggml_backend_reg_dev_count(reg));
#endif
        backends.push_back({ reg, std::move(handle) });
        for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); i++) {
            register_device(ggml_backend_reg_dev_get(reg, i));
        }
    }

    void register_device(ggml_backend_dev_t device) {
        for (auto & dev : devices) {
            if (dev == device) {
                return;
            }
        }

#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: registered device %s (%s)\n", __func__, ggml_backend_dev_name(device), ggml_backend_dev_description(device));
#endif
        devices.push_back(device);
    }

    ggml_backend_reg_t load_backend(const fs::path & path, bool silent) {
        dl_handle_ptr handle { dl_load_library(path) };
        if (!handle) {
            if (!silent) {
                GGML_LOG_ERROR("%s: failed to load %s: %s\n", __func__, path_str(path).c_str(), dl_error());
            }
            return nullptr;
        }

        auto score_fn = (ggml_backend_score_t) dl_get_sym(handle.get(), "ggml_backend_score");
        if (score_fn && score_fn() == 0) {
            if (!silent) {
                GGML_LOG_INFO("%s: backend %s is not supported on this system\n", __func__, path_str(path).c_str());
            }
            return nullptr;
        }

        auto backend_init_fn = (ggml_backend_init_t) dl_get_sym(handle.get(), "ggml_backend_init");
        if (!backend_init_fn) {
            if (!silent) {
                GGML_LOG_ERROR("%s: failed to find ggml_backend_init in %s\n", __func__, path_str(path).c_str());
            }
            return nullptr;
        }

        ggml_backend_reg_t reg = backend_init_fn();
        if (!reg || reg->api_version != GGML_BACKEND_API_VERSION) {
            if (!silent) {
                if (!reg) {
                    GGML_LOG_ERROR("%s: failed to initialize backend from %s: ggml_backend_init returned NULL\n",
                        __func__, path_str(path).c_str());
                } else {
                    GGML_LOG_ERROR("%s: failed to initialize backend from %s: incompatible API version (backend: %d, current: %d)\n",
                        __func__, path_str(path).c_str(), reg->api_version, GGML_BACKEND_API_VERSION);
                }
            }
            return nullptr;
        }

        GGML_LOG_INFO("%s: loaded %s backend from %s\n", __func__, ggml_backend_reg_name(reg), path_str(path).c_str());

        register_backend(reg, std::move(handle));

        return reg;
    }

    void unload_backend(ggml_backend_reg_t reg, bool silent) {
        auto it = std::find_if(backends.begin(), backends.end(),
                               [reg](const ggml_backend_reg_entry & entry) { return entry.reg == reg; });

        if (it == backends.end()) {
            if (!silent) {
                GGML_LOG_ERROR("%s: backend not found\n", __func__);
            }
            return;
        }

        if (!silent) {
            GGML_LOG_DEBUG("%s: unloading %s backend\n", __func__, ggml_backend_reg_name(reg));
        }

        // remove devices
        devices.erase(
            std::remove_if(devices.begin(), devices.end(),
                            [reg](ggml_backend_dev_t dev) { return ggml_backend_dev_backend_reg(dev) == reg; }),
            devices.end());

        // remove backend
        backends.erase(it);
    }
};

static ggml_backend_registry & get_reg() {
    static ggml_backend_registry reg;
    return reg;
}

// Internal API
void ggml_backend_register(ggml_backend_reg_t reg) {
    get_reg().register_backend(reg);
}

void ggml_backend_device_register(ggml_backend_dev_t device) {
    get_reg().register_device(device);
}

// Backend (reg) enumeration
static bool striequals(const char * a, const char * b) {
    for (; *a && *b; a++, b++) {
        if (std::tolower(*a) != std::tolower(*b)) {
            return false;
        }
    }
    return *a == *b;
}

size_t ggml_backend_reg_count() {
    return get_reg().backends.size();
}

ggml_backend_reg_t ggml_backend_reg_get(size_t index) {
    GGML_ASSERT(index < ggml_backend_reg_count());
    return get_reg().backends[index].reg;
}

ggml_backend_reg_t ggml_backend_reg_by_name(const char * name) {
    for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        if (striequals(ggml_backend_reg_name(reg), name)) {
            return reg;
        }
    }
    return nullptr;
}

// Device enumeration
size_t ggml_backend_dev_count() {
    return get_reg().devices.size();
}

ggml_backend_dev_t ggml_backend_dev_get(size_t index) {
    GGML_ASSERT(index < ggml_backend_dev_count());
    return get_reg().devices[index];
}

ggml_backend_dev_t ggml_backend_dev_by_name(const char * name) {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (striequals(ggml_backend_dev_name(dev), name)) {
            return dev;
        }
    }
    return nullptr;
}

ggml_backend_dev_t ggml_backend_dev_by_type(enum ggml_backend_dev_type type) {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == type) {
            return dev;
        }
    }
    return nullptr;
}

// Convenience functions
ggml_backend_t ggml_backend_init_by_name(const char * name, const char * params) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(name);
    if (!dev) {
        return nullptr;
    }
    return ggml_backend_dev_init(dev, params);
}

ggml_backend_t ggml_backend_init_by_type(enum ggml_backend_dev_type type, const char * params) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(type);
    if (!dev) {
        return nullptr;
    }
    return ggml_backend_dev_init(dev, params);
}

ggml_backend_t ggml_backend_init_best(void) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    dev = dev ? dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    dev = dev ? dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) {
        return nullptr;
    }
    return ggml_backend_dev_init(dev, nullptr);
}

// Dynamic loading
ggml_backend_reg_t ggml_backend_load(const char * path) {
    return get_reg().load_backend(path, false);
}

void ggml_backend_unload(ggml_backend_reg_t reg) {
    get_reg().unload_backend(reg, true);
}

static fs::path get_executable_path() {
#if defined(__APPLE__)
    // get executable path
    std::vector<char> path;
    uint32_t size;
    while (true) {
        size = path.size();
        if (_NSGetExecutablePath(path.data(), &size) == 0) {
            break;
        }
        path.resize(size);
    }
    std::string base_path(path.data(), size);
    // remove executable name
    auto last_slash = base_path.find_last_of('/');
    if (last_slash != std::string::npos) {
        base_path = base_path.substr(0, last_slash);
    }
    return base_path + "/";
#elif defined(__linux__) || defined(__FreeBSD__)
    std::string base_path = ".";
    std::vector<char> path(1024);
    while (true) {
        // get executable path
#    if defined(__linux__)
        ssize_t len = readlink("/proc/self/exe", path.data(), path.size());
#    elif defined(__FreeBSD__)
        ssize_t len = readlink("/proc/curproc/file", path.data(), path.size());
#    endif
        if (len == -1) {
            break;
        }
        if (len < (ssize_t) path.size()) {
            base_path = std::string(path.data(), len);
            // remove executable name
            auto last_slash = base_path.find_last_of('/');
            if (last_slash != std::string::npos) {
                base_path = base_path.substr(0, last_slash);
            }
            break;
        }
        path.resize(path.size() * 2);
    }

    return base_path + "/";
#elif defined(_WIN32)
    std::vector<wchar_t> path(MAX_PATH);
    DWORD len = GetModuleFileNameW(NULL, path.data(), path.size());
    if (len == 0) {
        return {};
    }
    std::wstring base_path(path.data(), len);
    // remove executable name
    auto last_slash = base_path.find_last_of('\\');
    if (last_slash != std::string::npos) {
        base_path = base_path.substr(0, last_slash);
    }
    return base_path + L"\\";
#else
    return {};
#endif
}

static fs::path backend_filename_prefix() {
#ifdef _WIN32
    return fs::u8path("ggml-");
#else
    return fs::u8path("libggml-");
#endif
}

static fs::path backend_filename_extension() {
#ifdef _WIN32
    return fs::u8path(".dll");
#else
    return fs::u8path(".so");
#endif
}

static ggml_backend_reg_t ggml_backend_load_best(const char * name, bool silent, const char * user_search_path) {
    // enumerate all the files that match [lib]ggml-name-*.[so|dll] in the search paths
    const fs::path name_path = fs::u8path(name);
    const fs::path file_prefix = backend_filename_prefix().native() + name_path.native() + fs::u8path("-").native();
    const fs::path file_extension = backend_filename_extension();

    std::vector<fs::path> search_paths;
    if (user_search_path == nullptr) {
#ifdef GGML_BACKEND_DIR
        search_paths.push_back(fs::u8path(GGML_BACKEND_DIR));
#endif
        // default search paths: executable directory, current directory
        search_paths.push_back(get_executable_path());
        std::error_code cwd_ec;
        const fs::path cwd = fs::current_path(cwd_ec);
        if (cwd_ec) {
            GGML_LOG_DEBUG("%s: failed to get current directory: %s\n", __func__, cwd_ec.message().c_str());
        } else {
            search_paths.push_back(cwd);
        }
    } else {
        search_paths.push_back(fs::u8path(user_search_path));
    }

    int best_score = 0;
    fs::path best_path;
    std::error_code ec;

    for (const auto & search_path : search_paths) {
        std::error_code dir_ec;
        fs::directory_iterator dir_it(search_path, dir_ec);

        for (const fs::directory_iterator end; dir_it != end; dir_it.increment(dir_ec)) {
            const auto & entry = *dir_it;
            if (entry.is_regular_file(ec)) {
                auto filename = entry.path().filename();
                auto ext = entry.path().extension();
                if (filename.native().find(file_prefix) == 0 && ext == file_extension) {
                    dl_handle_ptr handle { dl_load_library(entry) };
                    if (!handle && !silent) {
                        GGML_LOG_ERROR("%s: failed to load %s: %s\n", __func__, path_str(entry.path()).c_str(), dl_error());
                    }
                    if (handle) {
                        auto score_fn = (ggml_backend_score_t) dl_get_sym(handle.get(), "ggml_backend_score");
                        if (score_fn) {
                            int s = score_fn();
#ifndef NDEBUG
                            GGML_LOG_DEBUG("%s: %s score: %d\n", __func__, path_str(entry.path()).c_str(), s);
#endif
                            if (s > best_score) {
                                best_score = s;
                                best_path = entry.path();
                            }
                        } else {
                            if (!silent) {
                                GGML_LOG_INFO("%s: failed to find ggml_backend_score in %s\n", __func__, path_str(entry.path()).c_str());
                            }
                        }
                    }
                }
            }
        }

        if (dir_ec) {
            GGML_LOG_DEBUG("%s: failed to enumerate %s: %s\n", __func__, path_str(search_path).c_str(), dir_ec.message().c_str());
        }
    }

    if (best_score == 0) {
        // try to load the base backend
        for (const auto & search_path : search_paths) {
            fs::path filename = backend_filename_prefix().native() + name_path.native() + backend_filename_extension().native();
            fs::path path = search_path / filename;
            if (std::error_code ec; fs::exists(path, ec)) {
                return get_reg().load_backend(path, silent);
            } else {
                if (ec) {
                    GGML_LOG_DEBUG("%s: posix_stat(%s) failure, error-message: %s\n", __func__, path_str(path).c_str(), ec.message().c_str());
                }
            }
        }
        return nullptr;
    }

    return get_reg().load_backend(best_path, silent);
}

// r401: load EVERY variant of a backend that can serve a device, instead of only the best-scoring one.
//
// WHY.  A single HIP backend library cannot cover a wide arch set: the fat multi-arch object does not link
// past ~2 GiB (x86-64 has no 64-bit TLS relocation, so `.got` must be reachable from every TLS reference;
// `INVARIANTS.md` r401).  The image therefore ships one library per arch (`libggml-hip-gfx1201.so`,
// `libggml-hip-gfx1151.so`, ...), and each one exposes only the devices it was compiled for
// (`ggml_cuda_device_served()`).  With `load_best()` a machine would pick ONE of them; loading every one
// whose `ggml_backend_score()` is positive gives one backend registry per architecture, so a server can
// mix 3 architectures in one process.  On a single-arch machine this is exactly one registry, as before.
//
// Same file naming as load_best(): `[lib]ggml-<name>-*.[so|dll]`, and `load_backend()` itself refuses a
// library whose score is 0, so no library is opened twice and a non-matching one is skipped with its
// reason in the log.  A plain `[lib]ggml-<name>.[so|dll]` is used only when NO variant scored, which is
// upstream's fallback and what an arch-agnostic (all-arch) build produces.
// The arch probe (r401): `libggml-hip-arch.so` is built by the HIP backend from HIP's runtime API ONLY
// (no kernels, no fat binary), so opening and closing it is side-effect free.  Returns the visible GPU
// architectures ("gfx1201 gfx1151"), empty when the probe is absent or no device is visible -- in which
// case the caller keeps upstream's probe-by-score behaviour.
static std::vector<std::string> ggml_backend_visible_arches(const std::vector<fs::path> & search_paths) {
    std::vector<std::string> arches;
#if !defined(_WIN32)
    dl_handle_ptr handle;
    for (const auto & search_path : search_paths) {
        std::error_code ec;
        for (const auto & name : { "libggml-hip-arch.so", "ggml-hip-arch.dll" }) {
            const fs::path path = search_path / name;
            if (!fs::exists(path, ec)) {
                continue;
            }
            handle.reset(dl_load_library(path));
            if (handle) {
                break;
            }
        }
        if (handle) {
            break;
        }
    }
    if (!handle) {
        return arches;
    }
    auto probe = (int (*)(char *, int)) dl_get_sym(handle.get(), "ggml_hip_visible_arches");
    if (probe == nullptr) {
        return arches;
    }
    char buf[256] = {};
    const int n = probe(buf, (int) sizeof(buf));
    if (n <= 0) {
        return arches;
    }
    std::string list(buf);
    size_t pos = 0;
    while (pos <= list.size()) {
        const size_t space = list.find(' ', pos);
        const std::string arch = list.substr(pos, space == std::string::npos ? std::string::npos : space - pos);
        if (!arch.empty()) {
            arches.push_back(arch);
        }
        if (space == std::string::npos) {
            break;
        }
        pos = space + 1;
    }
#endif
    return arches;
}

// Does a candidate file name serve one of `arches`?  The naming is ours: `[lib]ggml-<name>-<arch>[...].so`,
// where `<arch>` is a `gfx` token (a group library may carry several, joined by `-`).  A candidate with no
// `gfx` token is named for something else and is loaded (upstream's semantics).
static bool ggml_backend_variant_serves(const fs::path & candidate, const std::string & name,
                                        const std::vector<std::string> & arches) {
    // path_str(), not path::native(): on Windows path::value_type is wchar_t, so native() is a std::wstring
    // and mixing it with these std::string operands does not compile there (issue #409).
    const std::string file = path_str(candidate.filename());
    const std::string prefix = path_str(backend_filename_prefix()) + name + "-";
    const std::string ext = path_str(backend_filename_extension());
    if (file.compare(0, prefix.size(), prefix) != 0) {
        return false;
    }
    std::string suffix = file.substr(prefix.size());
    if (suffix.size() > ext.size() && suffix.compare(suffix.size() - ext.size(), ext.size(), ext) == 0) {
        suffix.resize(suffix.size() - ext.size());
    }
    std::vector<std::string> tokens;
    size_t pos = 0;
    while (pos <= suffix.size()) {
        const size_t dash = suffix.find('-', pos);
        tokens.push_back(suffix.substr(pos, dash == std::string::npos ? std::string::npos : dash - pos));
        if (dash == std::string::npos) {
            break;
        }
        pos = dash + 1;
    }
    bool has_gfx = false;
    for (const auto & token : tokens) {
        if (token.compare(0, 3, "gfx") != 0) {
            continue;
        }
        has_gfx = true;
        for (const auto & arch : arches) {
            if (arch == token) {
                return true;
            }
        }
    }
    return !has_gfx;
}

static void ggml_backend_load_all_variants(const char * name, bool silent, const char * user_search_path) {
    const fs::path name_path = fs::u8path(name);
    const fs::path file_prefix = backend_filename_prefix().native() + name_path.native() + fs::u8path("-").native();
    const fs::path file_extension = backend_filename_extension();
    // the arch probe itself lives next to the backends and matches the pattern: it is NOT a backend.  Built
    // as a path (never as a narrow string beside native()), so it compares correctly on Windows (#409).
    fs::path arch_probe_name = backend_filename_prefix();
    arch_probe_name += fs::u8path(name);
    arch_probe_name += fs::u8path("-arch");

    std::vector<fs::path> search_paths;
    if (user_search_path == nullptr) {
#ifdef GGML_BACKEND_DIR
        search_paths.push_back(fs::u8path(GGML_BACKEND_DIR));
#endif
        // default search paths: executable directory, current directory
        search_paths.push_back(get_executable_path());
        std::error_code cwd_ec;
        const fs::path cwd = fs::current_path(cwd_ec);
        if (cwd_ec) {
            GGML_LOG_DEBUG("%s: failed to get current directory: %s\n", __func__, cwd_ec.message().c_str());
        } else {
            search_paths.push_back(cwd);
        }
    } else {
        search_paths.push_back(fs::u8path(user_search_path));
    }

    // deterministic order: the same set of libraries must register in the same order on every start
    std::vector<fs::path> variants;
    std::error_code ec;
    for (const auto & search_path : search_paths) {
        std::error_code dir_ec;
        fs::directory_iterator dir_it(search_path, dir_ec);
        for (const fs::directory_iterator end; dir_it != end; dir_it.increment(dir_ec)) {
            const auto & entry = *dir_it;
            if (!entry.is_regular_file(ec)) {
                continue;
            }
            const auto filename = entry.path().filename();
            if (filename.native().find(file_prefix) != 0 || entry.path().extension() != file_extension) {
                continue;
            }
            // the arch probe itself lives next to the backends and matches the pattern: it is NOT a backend
            if (entry.path().stem() == arch_probe_name) {
                continue;
            }
            variants.push_back(entry.path());
        }
    }
    std::sort(variants.begin(), variants.end());
    variants.erase(std::unique(variants.begin(), variants.end()), variants.end());

    // r401: with the arch probe available, open ONLY the libraries for the architectures this process can
    // actually use -- a candidate is never opened "to find out".  That matters for a HIP backend library:
    // opening one registers a fat binary and closing one unregisters it, so a probe-by-score loop has side
    // effects (and was measured to break the surviving library's launches once three candidates were in
    // play).  Without the probe, the loop below is upstream's behaviour.
    const std::vector<std::string> arches = ggml_backend_visible_arches(search_paths);
    std::vector<fs::path> selected;
    if (arches.empty()) {
        selected = variants;
    } else {
        for (const auto & variant : variants) {
            if (ggml_backend_variant_serves(variant, name, arches)) {
                selected.push_back(variant);
            }
        }
        // name the architectures this tree/image cannot serve: an iGPU beside a supported card, or a GPU with
        // no library in the image, is otherwise silently unused (the filter would hide it anyway)
        std::string unserved;
        for (const auto & arch : arches) {
            bool ok = false;
            for (const auto & variant : variants) {
                if (ggml_backend_variant_serves(variant, name, { arch })) {
                    ok = true;
                    break;
                }
            }
            if (!ok) {
                unserved += (unserved.empty() ? "" : " ") + arch;
            }
        }
        // These two go to stderr directly, NOT through GGML_LOG_*: the loader runs while the parameters are
        // parsed, before llama.cpp installs its ggml log callback, so a GGML_LOG_* line here is dropped at
        // every -lv (measured).  "Your GPU is not served by this image" is the one message a user must see.
        if (!unserved.empty()) {
            fprintf(stderr, "%s: no %s backend library for the visible architecture(s) '%s' -- those devices "
                            "stay unused (build a library for that arch, or use an image that covers it)\n",
                    __func__, name, unserved.c_str());
        }
        if (selected.empty()) {
            fprintf(stderr, "%s: no %s backend library at all for this device -- the model will run on the CPU\n",
                    __func__, name);
        } else {
            // EVERY visible architecture, not `arches.front()`: a mixed box sees more than one (an RDNA4 card, an
            // RDNA3 card and an iGPU is three), and this is the only line that says which of them the probe found --
            // a one-element list also made the loader look like it had stopped after the first, which is how
            // `gate-arch-variants.sh` arm 2c came to SKIP its own arm instead of grading the open count (campaign
            // register item G, `wip/mixed-split-boundary/README.md` sec 9.16).
            //
            // Unconditional stderr, for two reasons that are both measured.  (a) The loader runs while the
            // parameters are parsed, before llama.cpp installs a ggml log callback, so a GGML_LOG_* line here is
            // dropped at every `-lv` -- which is why the two lines above already go to stderr.  (b) It was behind
            // `!silent`, and `silent` is TRUE whenever NDEBUG is defined, i.e. in every Release build a user runs;
            // so the line that answers "which architecture's kernels is this process running?" (the question behind
            // issue #453's whole report) never reached a Release log at all.
            std::string take;
            for (const auto & v : selected) {
                take += (take.empty() ? "" : ", ") + path_str(v.filename());
            }
            std::string visible;
            for (const auto & arch : arches) {
                visible += (visible.empty() ? "" : " ") + arch;
            }
            fprintf(stderr, "%s: arch probe: visible '%s' -> opening %s\n", __func__, visible.c_str(), take.c_str());
        }
    }

    std::vector<std::string> loaded;
    for (const auto & variant : selected) {
        if (get_reg().load_backend(variant, silent) != nullptr) {
            loaded.push_back(path_str(variant.filename()));
        }
    }

    if (loaded.empty()) {
        ggml_backend_load_best(name, silent, user_search_path);
        return;
    }
    // unconditional INFO: this line answers "which architecture's kernels is this process running?"
    // from a user's log, and it is the non-vacuity check of the arch-variant gate (scripts/gate-arch-variants.sh)
    std::string names;
    for (const auto & l : loaded) {
        names += (names.empty() ? "" : ", ") + l;
    }
    GGML_LOG_INFO("%s: loaded %zu %s backend variant(s): %s\n", __func__, loaded.size(), name,
                  names.c_str());
}

void ggml_backend_load_all() {
    ggml_backend_load_all_from_path(nullptr);
}

void ggml_backend_load_all_from_path(const char * dir_path) {
#ifdef NDEBUG
    bool silent = true;
#else
    bool silent = false;
#endif

    ggml_backend_load_best("blas",     silent, dir_path);
    ggml_backend_load_best("zendnn",   silent, dir_path);  // AMD ZenDNN backend
    ggml_backend_load_best("zdnn",     silent, dir_path);  // IBM zDNN backend
    ggml_backend_load_best("cann",     silent, dir_path);
    ggml_backend_load_best("cuda",     silent, dir_path);
    // the HIP backend ships one library per arch (r401), so every variant that can serve a device is loaded
    ggml_backend_load_all_variants("hip", silent, dir_path);
    ggml_backend_load_best("hrx",      silent, dir_path);
    ggml_backend_load_best("metal",    silent, dir_path);
    ggml_backend_load_best("rpc",      silent, dir_path);
    ggml_backend_load_best("sycl",     silent, dir_path);
    ggml_backend_load_best("vulkan",   silent, dir_path);
    ggml_backend_load_best("virtgpu",  silent, dir_path);
    ggml_backend_load_best("opencl",   silent, dir_path);
    ggml_backend_load_best("hexagon",  silent, dir_path);
    ggml_backend_load_best("musa",     silent, dir_path);
    ggml_backend_load_best("hggc",     silent, dir_path);
    ggml_backend_load_best("openvino", silent, dir_path);
    ggml_backend_load_best("cpu",      silent, dir_path);
    // check the environment variable GGML_BACKEND_PATH to load an out-of-tree backend
    const char * backend_path = std::getenv("GGML_BACKEND_PATH");
    if (backend_path) {
        ggml_backend_load(backend_path);
    }
}

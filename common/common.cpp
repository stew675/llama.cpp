#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include "build-info.h"
#include "common.h"

#include "../src/llama-ext.h"
#include "../src/llama-mtp-vocab-plan.h"

#include "draft-reserve.h"
#include "fit.h"
#include "log.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "unicode.h"

#include <algorithm>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <chrono>
#include <cstdarg>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__APPLE__) && defined(__MACH__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <locale>
#include <windows.h>
#include <string.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#if !defined(_WIN32)
#include <sys/types.h>
#include <pwd.h>
#endif

#if defined(_AIX)
#include <sys/systemcfg.h>
#endif

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

common_time_meas::common_time_meas(int64_t & t_acc, bool disable) : t_start_us(disable ? -1 : ggml_time_us()), t_acc(t_acc) {}

common_time_meas::~common_time_meas() {
    if (t_start_us >= 0) {
        t_acc += ggml_time_us() - t_start_us;
    }
}

//
// CPU utils
//

int32_t common_cpu_get_num_physical_cores() {
#if defined(_AIX)
    int32_t logical_cpus = _system_configuration.ncpus;
    int32_t smt_threads = _system_configuration.smt_threads;
    if (smt_threads > 0) {
        return static_cast<int32_t>(logical_cpus / smt_threads);
    }
    if (logical_cpus > 0) {
        return static_cast<int32_t>(logical_cpus);
    }
#elif defined(__linux__)
    // enumerate the set of thread siblings, num entries is num cores
    std::unordered_set<std::string> siblings;
    for (uint32_t cpu=0; cpu < UINT32_MAX; ++cpu) {
        std::ifstream thread_siblings("/sys/devices/system/cpu/cpu"
            + std::to_string(cpu) + "/topology/thread_siblings");
        if (!thread_siblings.is_open()) {
            break; // no more cpus
        }
        std::string line;
        if (std::getline(thread_siblings, line)) {
            siblings.insert(line);
        }
    }
    if (!siblings.empty()) {
        return static_cast<int32_t>(siblings.size());
    }
#elif defined(__APPLE__) && defined(__MACH__)
    int32_t num_physical_cores;
    size_t len = sizeof(num_physical_cores);
    int result = sysctlbyname("hw.perflevel0.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
    result = sysctlbyname("hw.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
#elif defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    unsigned int n_threads_win = std::thread::hardware_concurrency();
    unsigned int default_threads = n_threads_win > 0 ? (n_threads_win <= 4 ? n_threads_win : n_threads_win / 2) : 4;

    DWORD buffer_size = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buffer_size)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
            return default_threads;
        }
    }

    std::vector<char> buffer(buffer_size);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &buffer_size)) {
        return default_threads;
    }

    int32_t num_physical_cores = 0;
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    while (buffer_size > 0) {
        if (info->Relationship == RelationProcessorCore) {
            num_physical_cores += info->Processor.GroupCount;
        }
        buffer_size -= info->Size;
        info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(reinterpret_cast<char*>(info) + info->Size);
    }

    return num_physical_cores > 0 ? num_physical_cores : default_threads;
#endif
    unsigned int n_threads = std::thread::hardware_concurrency();
    return n_threads > 0 ? (n_threads <= 4 ? n_threads : n_threads / 2) : 4;
}

#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
#include <pthread.h>

static void cpuid(unsigned leaf, unsigned subleaf,
                  unsigned *eax, unsigned *ebx, unsigned *ecx, unsigned *edx) {
    __asm__("movq\t%%rbx,%%rsi\n\t"
            "cpuid\n\t"
            "xchgq\t%%rbx,%%rsi"
            : "=a"(*eax), "=S"(*ebx), "=c"(*ecx), "=d"(*edx)
            : "0"(leaf), "2"(subleaf));
}

static int pin_cpu(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
}

static bool is_hybrid_cpu(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(7, 0, &eax, &ebx, &ecx, &edx);
    return !!(edx & (1u << 15));
}

static bool is_running_on_efficiency_core(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(0x1a, 0, &eax, &ebx, &ecx, &edx);
    int intel_atom = 0x20;
    int core_type = (eax & 0xff000000u) >> 24;
    return core_type == intel_atom;
}

static int cpu_count_math_cpus(int n_cpu) {
    int result = 0;
    for (int cpu = 0; cpu < n_cpu; ++cpu) {
        if (pin_cpu(cpu)) {
            return -1;
        }
        if (is_running_on_efficiency_core()) {
            continue; // efficiency cores harm lockstep threading
        }
        ++cpu; // hyperthreading isn't useful for linear algebra
        ++result;
    }
    return result;
}

#endif // __x86_64__ && __linux__

/**
 * Returns number of CPUs on system that are useful for math.
 */
int32_t common_cpu_get_num_math() {
#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
    int n_cpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_cpu < 1) {
        return common_cpu_get_num_physical_cores();
    }
    if (is_hybrid_cpu()) {
        cpu_set_t affinity;
        if (!pthread_getaffinity_np(pthread_self(), sizeof(affinity), &affinity)) {
            int result = cpu_count_math_cpus(n_cpu);
            pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity);
            if (result > 0) {
                return result;
            }
        }
    }
#elif defined(__riscv) && defined(__linux__)
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    int32_t n_a100 = 0;
    while (std::getline(cpuinfo, line)) {
        std::istringstream fields(line);
        std::string key;
        std::string separator;
        uint64_t marchid;
        if (fields >> key >> separator >> std::hex >> marchid &&
            key == "marchid" && separator == ":" && marchid == UINT64_C(0x8000000041000002)) {
            ++n_a100;
        }
    }
    if (n_a100 > 0) {
        return n_a100;
    }
#elif defined(__powerpc64__) || defined(__powerpc__)
    int32_t smt_factor = 1;
    int phy_cpus = common_cpu_get_num_physical_cores();
    int logical_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (phy_cpus > 0 && logical_cpus > phy_cpus) {
        smt_factor = logical_cpus / phy_cpus;
    }
    return phy_cpus * std::min(smt_factor, 2);
#endif
    return common_cpu_get_num_physical_cores();
}

// Helper for setting process priority

#if defined(_WIN32)

bool set_process_priority(enum ggml_sched_priority prio) {
    if (prio == GGML_SCHED_PRIO_NORMAL) {
        return true;
    }

    DWORD p = NORMAL_PRIORITY_CLASS;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = BELOW_NORMAL_PRIORITY_CLASS; break;
        case GGML_SCHED_PRIO_NORMAL:   p = NORMAL_PRIORITY_CLASS;       break;
        case GGML_SCHED_PRIO_MEDIUM:   p = ABOVE_NORMAL_PRIORITY_CLASS; break;
        case GGML_SCHED_PRIO_HIGH:     p = HIGH_PRIORITY_CLASS;         break;
        case GGML_SCHED_PRIO_REALTIME: p = REALTIME_PRIORITY_CLASS;     break;
    }

    if (!SetPriorityClass(GetCurrentProcess(), p)) {
        COM_WRN("failed to set process priority class %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#else // MacOS and POSIX
#include <sys/types.h>
#include <sys/resource.h>

bool set_process_priority(enum ggml_sched_priority prio) {
    if (prio == GGML_SCHED_PRIO_NORMAL) {
        return true;
    }

    int p = 0;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p =  5;  break;
        case GGML_SCHED_PRIO_NORMAL:   p =  0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   p = -5;  break;
        case GGML_SCHED_PRIO_HIGH:     p = -10; break;
        case GGML_SCHED_PRIO_REALTIME: p = -20; break;
    }

    if (setpriority(PRIO_PROCESS, 0, p) != 0) {
        COM_WRN("failed to set process priority %d : %s (%d)\n", prio, strerror(errno), errno);
        return false;
    }
    return true;
}

#endif

//
// CLI argument parsing
//


void postprocess_cpu_params(common_cpu_params & cpuparams, const common_cpu_params * role_model) {
    int32_t n_set = 0;

    if (cpuparams.n_threads < 0) {
        // Assuming everything about cpuparams is invalid
        if (role_model != nullptr) {
            cpuparams = *role_model;
        } else {
            cpuparams.n_threads = common_cpu_get_num_math();
        }
    }

    for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (cpuparams.cpumask[i]) {
            n_set++;
        }
    }

    if (n_set && n_set < cpuparams.n_threads) {
        // Not enough set bits, may experience performance issues.
        COM_WRN("Not enough set bits in CPU mask (%d) to satisfy requested thread count: %d\n", n_set, cpuparams.n_threads);
    }
}

bool parse_cpu_range(const std::string & range, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    size_t dash_loc = range.find('-');
    if (dash_loc == std::string::npos) {
        COM_ERR("%s", "Format of CPU range is invalid! Expected [<start>]-[<end>].\n");
        return false;
    }

    size_t start_i;
    size_t end_i;

    if (dash_loc == 0) {
        start_i = 0;
    } else {
        start_i = std::stoull(range.substr(0, dash_loc));
        if (start_i >= GGML_MAX_N_THREADS) {
            COM_ERR("%s", "Start index out of bounds!\n");
            return false;
        }
    }

    if (dash_loc == range.length() - 1) {
        end_i = GGML_MAX_N_THREADS - 1;
    } else {
        end_i = std::stoull(range.substr(dash_loc + 1));
        if (end_i >= GGML_MAX_N_THREADS) {
            COM_ERR("%s", "End index out of bounds!\n");
            return false;
        }
    }

    for (size_t i = start_i; i <= end_i; i++) {
        boolmask[i] = true;
    }

    return true;
}

bool parse_cpu_mask(const std::string & mask, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    // Discard potential 0x prefix
    size_t start_i = 0;
    if (mask.length() >= 2 && mask.substr(0, 2) == "0x") {
        start_i = 2;
    }

    size_t num_digits = mask.length() - start_i;
    num_digits = std::min<size_t>(num_digits, 128);

    size_t end_i = num_digits + start_i;

    for (size_t i = start_i, n = (num_digits*4 - 1); i < end_i; i++, n-=4) {
        char c = mask.at(i);
        int8_t id = c;

        if ((c >= '0' && c <= '9')) {
            id -= '0';
        } else if (c >= 'a' && c <= 'f') {
            id -= 'a' - 10;
        } else if (c >= 'A' && c <= 'F') {
            id -= 'A' - 10;
        } else {
            COM_ERR("Invalid hex character '%c' at position %d\n", c, int32_t(i));
            return false;
        }

        boolmask[  n  ] = boolmask[  n  ] || ((id & 8) != 0);
        boolmask[n - 1] = boolmask[n - 1] || ((id & 4) != 0);
        boolmask[n - 2] = boolmask[n - 2] || ((id & 2) != 0);
        boolmask[n - 3] = boolmask[n - 3] || ((id & 1) != 0);
    }

    return true;
}

void common_init() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    common_log_set_prefix(common_log_main(), true);
    common_log_set_timestamps(common_log_main(), true);

    llama_log_set(common_log_default_callback, NULL);
}

void common_params_print_info(const common_params & params, bool print_devices) {
#ifdef NDEBUG
    const char * build_type = "";
#else
    const char * build_type = " (debug)";
#endif
    COM_TRC("%s: build %d (%s) with %s for %s%s\n", __func__, llama_build_number(), llama_commit(), llama_compiler(), llama_build_target(), build_type);

    const int verbosity = common_log_get_verbosity_thold();
    COM_INF("%s: verbosity = %d (adjust with the `-lv N` CLI arg)\n", __func__, verbosity);

    // device enumeration creates a primary context on CUDA backends, skip it when the caller does not own any device
    if (print_devices && verbosity >= LOG_LEVEL_TRACE) {
        COM_TRC("%s", "device_info:\n");
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            size_t free, total;
            ggml_backend_dev_memory(dev, &free, &total);
            COM_TRC("  - %-8s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), total / 1024 / 1024, free / 1024 / 1024);
        }
    }
    COM_TRC("%s\n", common_params_get_system_info(params).c_str());
}

std::string common_params_get_system_info(const common_params & params) {
    std::ostringstream os;

    os << "system_info: n_threads = " << params.cpuparams.n_threads;
    if (params.cpuparams_batch.n_threads != -1) {
        os << " (n_threads_batch = " << params.cpuparams_batch.n_threads << ")";
    }
#if defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    DWORD logicalProcessorCount = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    os << " / " << logicalProcessorCount << " | " << llama_print_system_info();
#else
    os << " / " << std::thread::hardware_concurrency() << " | " << llama_print_system_info();
#endif

    return os.str();
}

//
// String utils
//

std::string string_format(const char * fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int size = vsnprintf(NULL, 0, fmt, ap);
    GGML_ASSERT(size >= 0 && size < INT_MAX); // NOLINT
    std::vector<char> buf(size + 1);
    int size2 = vsnprintf(buf.data(), size + 1, fmt, ap2);
    GGML_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), size);
}

std::string string_strip(const std::string & str) {
    size_t start = 0;
    size_t end = str.size();
    while (start < end && std::isspace(str[start])) {
        start++;
    }
    while (end > start && std::isspace(str[end - 1])) {
        end--;
    }
    return str.substr(start, end - start);
}

std::string string_lcs(std::string_view a, std::string_view b) {
    if (a.empty() || b.empty()) return {};

    std::vector<std::vector<size_t>> dp(a.size() + 1, std::vector<size_t>(b.size() + 1, 0));
    size_t best_len = 0;
    size_t best_end_a = 0;

    for (size_t i = 1; i <= a.size(); ++i) {
        for (size_t j = 1; j <= b.size(); ++j) {
            if (a[i - 1] == b[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1] + 1;
                if (dp[i][j] > best_len) {
                    best_len = dp[i][j];
                    best_end_a = i;
                }
            }
        }
    }
    return std::string(a.substr(best_end_a - best_len, best_len));
}

std::string string_get_sortable_timestamp() {
    using clock = std::chrono::system_clock;

    const clock::time_point current_time = clock::now();
    const time_t as_time_t = clock::to_time_t(current_time);
    char timestamp_no_ns[100];
    std::strftime(timestamp_no_ns, 100, "%Y_%m_%d-%H_%M_%S", std::localtime(&as_time_t));

    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        current_time.time_since_epoch() % 1000000000).count();
    char timestamp_ns[11];
    snprintf(timestamp_ns, 11, "%09" PRId64, ns);

    return std::string(timestamp_no_ns) + "." + std::string(timestamp_ns);
}

void string_replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) {
        return;
    }
    std::string builder;
    builder.reserve(s.length());
    size_t pos = 0;
    size_t last_pos = 0;
    while ((pos = s.find(search, last_pos)) != std::string::npos) {
        builder.append(s, last_pos, pos - last_pos);
        builder.append(replace);
        last_pos = pos + search.length();
    }
    builder.append(s, last_pos, std::string::npos);
    s = std::move(builder);
}

std::string regex_escape(const std::string & s) {
    static const std::regex special_chars("[.^$|()*+?\\[\\]{}\\\\]");
    return std::regex_replace(s, special_chars, "\\$&");
}

std::string string_join(const std::vector<std::string> & values, const std::string & separator) {
    std::ostringstream result;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            result << separator;
        }
        result << values[i];
    }
    return result.str();
}

std::vector<std::string> string_split(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);

    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }

    parts.push_back(str.substr(start));

    return parts;
}

std::string string_repeat(const std::string & str, size_t n) {
    if (n == 0) {
        return "";
    }

    std::string result;
    result.reserve(str.length() * n);

    for (size_t i = 0; i < n; ++i) {
        result += str;
    }

    return result;
}

std::string string_from(bool value) {
    return value ? "true" : "false";
}

std::string string_from(const std::vector<int> & values) {
    std::stringstream buf;

    buf << "[ ";
    bool first = true;
    for (auto e : values) {
        if (first) {
            first = false;
        } else {
            buf << ", ";
        }
        buf << std::to_string(e);
    }
    buf << " ]";

    return buf.str();
}

std::string string_from(const struct llama_context * ctx, const std::vector<llama_token> & tokens) {
    std::stringstream buf;

    buf << "[ ";

    bool first = true;
    for (const auto & token : tokens) {
        if (!first) {
            buf << ", ";
        } else {
            first = false;
        }

        auto detokenized = common_token_to_piece(ctx, token);

        buf << "'" << detokenized << "'"
            << ":" << std::to_string(token);
    }

    buf << " ]";

    return buf.str();
}

void string_process_escapes(std::string & input) {
    std::size_t input_len = input.length();
    std::size_t output_idx = 0;

    for (std::size_t input_idx = 0; input_idx < input_len; ++input_idx) {
        if (input[input_idx] == '\\' && input_idx + 1 < input_len) {
            switch (input[++input_idx]) {
                case 'n':  input[output_idx++] = '\n'; break;
                case 'r':  input[output_idx++] = '\r'; break;
                case 't':  input[output_idx++] = '\t'; break;
                case '\'': input[output_idx++] = '\''; break;
                case '\"': input[output_idx++] = '\"'; break;
                case '\\': input[output_idx++] = '\\'; break;
                case 'x':
                    // Handle \x12, etc
                    if (input_idx + 2 < input_len) {
                        const char x[3] = { input[input_idx + 1], input[input_idx + 2], 0 };
                        char *err_p = nullptr;
                        const long val = std::strtol(x, &err_p, 16);
                        if (err_p == x + 2) {
                            input_idx += 2;
                            input[output_idx++] = char(val);
                            break;
                        }
                    }
                    // fall through
                default:   input[output_idx++] = '\\';
                           input[output_idx++] = input[input_idx]; break;
            }
        } else {
            input[output_idx++] = input[input_idx];
        }
    }

    input.resize(output_idx);
}

bool string_parse_kv_override(const char * data, std::vector<llama_model_kv_override> & overrides) {
    const char * sep = strchr(data, '=');
    if (sep == nullptr || sep - data >= 128) {
        COM_ERR("%s: malformed KV override '%s'\n", __func__, data);
        return false;
    }
    llama_model_kv_override kvo;
    std::strncpy(kvo.key, data, sep - data);
    kvo.key[sep - data] = 0;
    sep++;
    if (strncmp(sep, "int:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        kvo.val_i64 = std::atol(sep);
    } else if (strncmp(sep, "float:", 6) == 0) {
        sep += 6;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_FLOAT;
        kvo.val_f64 = std::atof(sep);
    } else if (strncmp(sep, "bool:", 5) == 0) {
        sep += 5;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
        if (std::strcmp(sep, "true") == 0) {
            kvo.val_bool = true;
        } else if (std::strcmp(sep, "false") == 0) {
            kvo.val_bool = false;
        } else {
            COM_ERR("%s: invalid boolean value for KV override '%s'\n", __func__, data);
            return false;
        }
    } else if (strncmp(sep, "str:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        if (strlen(sep) > 127) {
            COM_ERR("%s: malformed KV override '%s', value cannot exceed 127 chars\n", __func__, data);
            return false;
        }
        strncpy(kvo.val_str, sep, 127);
        kvo.val_str[127] = '\0';
    } else {
        COM_ERR("%s: invalid type for KV override '%s'\n", __func__, data);
        return false;
    }
    overrides.emplace_back(std::move(kvo));
    return true;
}

static inline bool glob_class_match(const char c, const char * pattern, const char * class_end) {
    const char * class_start = pattern;
    bool negated = false;

    if (*class_start == '!') {
        negated = true;
        class_start++;
    }

    // If first character after negation is ']' or '-', treat it as literal
    if (*class_start == ']' || *class_start == '-') {
        if (class_start < class_end && *class_start == c) {
            return !negated;
        }
        class_start++;
    }

    bool matched = false;

    while (class_start < class_end) {
        if (class_start + 2 < class_end && class_start[1] == '-' && class_start[2] != ']') {
            char start_char = *class_start;
            char end_char = class_start[2];
            if (c >= start_char && c <= end_char) {
                matched = true;
                break;
            }
            class_start += 3;
        } else {
            if (*class_start == c) {
                matched = true;
                break;
            }
            class_start++;
        }
    }

    return negated ? !matched : matched;
}

// simple glob: * matches non-/ chars, ** matches anything including /, [] matches character class
// only wildcards recurse, too many wildcards: no match
static bool glob_match(const char * pattern, const char * str, int depth = 0) {
    if (depth >= COMMON_RECURSIVE_LIMIT) {
        return false;
    }
    while (*pattern != '\0') {
        if (pattern[0] == '*' && pattern[1] == '*') {
            const char * p = pattern + 2;
            for (;; str++) {
                if (glob_match(p, str, depth + 1)) return true;
                if (*str == '\0') return false;
            }
        }
        if (*pattern == '*') {
            const char * p = pattern + 1;
            for (; *str != '\0' && *str != '/'; str++) {
                if (glob_match(p, str, depth + 1)) return true;
            }
            return glob_match(p, str, depth + 1);
        }
        if (*pattern == '?' && *str != '\0' && *str != '/') {
            pattern++;
            str++;
            continue;
        }
        if (*pattern == '[') {
            const char * class_end = pattern + 1;
            // If first character after '[' is ']' or '-', treat it as literal
            if (*class_end == ']' || *class_end == '-') {
                class_end++;
            }
            while (*class_end != '\0' && *class_end != ']') {
                class_end++;
            }
            if (*class_end == ']') {
                if (*str == '\0' || !glob_class_match(*str, pattern + 1, class_end)) return false;
                pattern = class_end + 1;
                str++;
                continue;
            }
            if (*str != '[') return false;
            pattern++;
            str++;
            continue;
        }
        if (*pattern != *str) return false;
        pattern++;
        str++;
    }
    return *str == '\0';
}

bool glob_match(const std::string & pattern, const std::string & str) {
    return glob_match(pattern.c_str(), str.c_str());
}

//
// Filesystem utils
//

// Validate if a filename is safe to use
// To validate a full path, split the path by the OS-specific path separator, and validate each part with this function
bool fs_validate_filename(const std::string & filename, bool allow_subdirs) {
    if (!filename.length()) {
        // Empty filename invalid
        return false;
    }
    if (filename.length() > 255) {
        // Limit at common largest possible filename on Linux filesystems
        // to avoid unnecessary further validation
        // (On systems with smaller limits it will be caught by the OS)
        return false;
    }

    size_t offset = 0;
    while (offset < filename.size()) {
        utf8_parse_result result = common_parse_utf8_codepoint(filename, offset);

        if (result.status != utf8_parse_result::SUCCESS) {
            return false;
        }
        uint32_t c = result.codepoint;

        if ((result.bytes_consumed == 2 && c < 0x80) ||
            (result.bytes_consumed == 3 && c < 0x800) ||
            (result.bytes_consumed == 4 && c < 0x10000)) {
            return false;
        }

        // Check for forbidden codepoints:
        // - Control characters
        // - Unicode equivalents of illegal characters
        // - UTF-16 surrogate pairs
        // - UTF-8 replacement character
        // - Byte order mark (BOM)
        // - Illegal characters: / \ : * ? " < > |
        if (c <= 0x1F // Control characters (C0)
            || c == 0x7F // Control characters (DEL)
            || (c >= 0x80 && c <= 0x9F) // Control characters (C1)
            || c == 0xFF0E // Fullwidth Full Stop (period equivalent)
            || c == 0x2215 // Division Slash (forward slash equivalent)
            || c == 0x2216 // Set Minus (backslash equivalent)
            || (c >= 0xD800 && c <= 0xDFFF) // UTF-16 surrogate pairs
            || c > 0x10FFFF // Max Unicode limit
            || c == 0xFFFD // Replacement Character (UTF-8)
            || c == 0xFEFF // Byte Order Mark (BOM)
            || c == ':' || c == '*' // Illegal characters
            || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            return false;
        }
        if (!allow_subdirs && (c == '/' || c == '\\')) {
            // Subdirectories not allowed, reject path separators
            return false;
        }
        offset += result.bytes_consumed;
    }

    // Reject any leading or trailing ' ', or any trailing '.', these are stripped on Windows and will cause a different filename
    // Unicode and other whitespace is not affected, only 0x20 space
    if (filename.front() == ' ' || filename.back() == ' ' || filename.back() == '.') {
        return false;
    }

    // Reject any ".." (currently stricter than necessary, it should be fine to just check for == ".." instead)
    if (filename.find("..") != std::string::npos) {
        return false;
    }

    // Reject "."
    if (filename == ".") {
        return false;
    }

    return true;
}

#ifdef _WIN32
std::string wstring_to_utf8(const std::wstring & str) {
    if (str.empty()) {
        return std::string();
    }

    int size = WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int)str.size(), NULL, 0, NULL, NULL);

    if (size <= 0) {
        return std::string();
    }

    std::string utf8(size, 0);
    WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int)str.size(), &utf8[0], size, NULL, NULL);

    return utf8;
}
#endif

void fs_write_atomic(const std::filesystem::path & path, const std::string & data, bool owner_only) {
    // a random suffix gives every writer its own temporary file, across processes and containers
    std::random_device rd;
    const uint64_t id = ((uint64_t) rd() << 32) | rd();

    std::error_code ec;
    std::filesystem::path path_tmp = path;
    path_tmp += "." + std::to_string(id) + ".tmp";

    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream file(path_tmp, std::ios::binary);
#if !defined(_WIN32)
    if (owner_only && file.is_open()) {
        // before the data is written, the rename keeps the permissions
        std::filesystem::permissions(path_tmp, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write, ec);
        if (ec) {
            file.setstate(std::ios::failbit);
        }
    }
#else
    (void) owner_only;
#endif
    file << data;
    file.close();

    if (!file.fail()) {
        std::filesystem::rename(path_tmp, path, ec);
    }

    if (file.fail() || ec) {
        std::filesystem::remove(path_tmp, ec);
        throw std::runtime_error("failed to write file: " + path.string());
    }
}

bool fs_is_directory(const std::string & path) {
    std::filesystem::path dir(path);
    return std::filesystem::exists(dir) && std::filesystem::is_directory(dir);
}

std::string common_get_env(const std::string & name) {
    const char * value = std::getenv(name.c_str());
    return value == nullptr ? "" : value;
}

void common_set_env(const std::string & name, const std::string & value) {
#if defined(_WIN32)
    _putenv_s(name.c_str(), value.c_str());
#else
    if (value.empty()) {
        unsetenv(name.c_str());
    } else {
        setenv(name.c_str(), value.c_str(), 1);
    }
#endif
}

//
// OPT-IN delivery features (`-of`).  See common.h for the contract; the rows are the feature list.
//
// DATED DECISION, r338: a feature whose benefit is real but whose numerics are not "rounding level" ships
// OPT-IN, and the switch stays in the environment -- the risk this table removes is not that a feature is
// opt-in, it is that nobody finds it, because an environment variable does not appear in `--help`.
const std::vector<common_optional_feature> & common_optional_features() {
    static const std::vector<common_optional_feature> table = {
        { "tp-ffn-even", "LLAMA_TP_FFN_EVEN", "1",
          "even FFN / shared-expert `-sm tensor` split: with no -ts (or an equal one) and a size that divides by the "
          "device count, the FFN granularity drops from lcm(blck_size,128) toward lcm(blck_size,64), so an "
          "evenly-divisible FFN really splits evenly (Flash-Next's 640-wide experts on 2 GPUs: 320/320 instead of "
          "256/384; worth +7 % `draft-mtp` decode and +4 % prefill there).  The granularity IS the reduction's "
          "grouping, so the text of every shape it reaches moves (2-device Flash-Next: mean KLD 0.0140 against the "
          "recorded base, GREEDY-PURITY.md §104), and a non-128 gate/up slice loses the fused MMQ gate/up kernel in "
          "prefill.  Inert below 2 devices, with an uneven -ts, and where no even split at 64 exists (Flash-Next at "
          "3 and 4 devices; every 3-GPU shape the delivery validates)" },
        { "ar-p2p", "GGML_CUDA_AR_P2P", "1",
          "2-device, not-fused P2P push all-reduce: each device writes its wire data and arrival token into the "
          "peer's fine-grained VRAM and reads locally, replacing the host ring and three all-thread "
          "__threadfence_system() calls.  Bit-identical (same bytes, same add), and it falls back to the host ring "
          "by itself when peer access or the fine-grained allocation fails, or when there are not exactly 2 "
          "devices.  Off by default because the delivery's default chain (GGML_CUDA_ALLREDUCE=auto) never enables "
          "peer access on a replaying decode (TODO #109) and its 2-device arm is the internal pipeline; reach it "
          "when a topology's peer copy is genuinely cheaper than the host ring" },
        { "rdna35-single-token-fuse", "GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS", "1",
          "the qwen4exp weighted-down single-token MoE tail fused into one decode launch, RDNA3.5 (gfx115x) only and "
          "only at exactly 10 used experts of 640x2560x512 (the gated matcher also declines everywhere else, so it is "
          "inert on another arch).  Off by default because it is a PURITY deviation, not a shortcut: with it on, a "
          "1-token decode and an n-token verify of the same MoE layer are not bit-identical, which is why the arch's "
          "single-token-only fusions are opt-in (GREEDY-PURITY.md §25) -- enable it per arm, never in "
          "a comparison that reads both widths" },
        { "fa-kq-blocks-reuse", "GGML_CUDA_FA_KQ_BLOCKS_REUSE", "1",
          "build the packed Flash-Attention KV-group bitmap ONCE per graph evaluation and share it across the "
          "graph's attention layers (the first layer builds it into a context-owned 64 KiB buffer, later layers "
          "reuse it when the mask tensor, its `data` pointer, the stream and the producer's whole argument list "
          "match).  Bit-identical by construction.  Off by default because it buys nothing on this repo's boxes: "
          "its case is launch cost on Windows/WDDM.  Reach: a multi-sequence ubatch, or the RDNA4 band at depth" },
    };
    return table;
}

std::string common_optional_features_help() {
    // tag on its own line, then the description wrapped under it: an option's --help entry is laid out by the
    // usage formatter, which rewraps embedded newlines, so the long text lives only in the `-of list` output.
    std::string out;
    const std::string indent = "      ";
    const size_t      width  = 96;
    for (const auto & f : common_optional_features()) {
        out += string_format("    %s\n", f.tag);
        std::istringstream words(f.doc);
        std::string w;
        std::string line = indent;
        while (words >> w) {
            if (line.size() + 1 + w.size() > width && line.size() > indent.size()) {
                out += line + "\n";
                line = indent;
            }
            if (line.size() > indent.size()) {
                line += ' ';
            }
            line += w;
        }
        if (line.size() > indent.size()) {
            out += line + "\n";
        }
    }
    return out;
}

bool common_apply_optional_features(const std::string & tags_csv, std::string & err) {
    size_t pos = 0;
    while (pos <= tags_csv.size()) {
        const size_t comma = tags_csv.find(',', pos);
        std::string tag = tags_csv.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        const size_t first = tag.find_first_not_of(" \t");
        const size_t last  = tag.find_last_not_of(" \t");
        tag = first == std::string::npos ? std::string() : tag.substr(first, last - first + 1);
        if (!tag.empty()) {
            const common_optional_feature * hit = nullptr;
            for (const auto & f : common_optional_features()) {
                if (tag == f.tag) {
                    hit = &f;
                    break;
                }
            }
            if (hit == nullptr) {
                err = tag;
                return false;
            }
            common_set_env(hit->env, hit->value);
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return true;
}

#if !defined(_WIN32)
static std::filesystem::path get_home_directory() {
    std::filesystem::path home = common_get_env("HOME");
    if (!home.empty()) {
        return home;
    }
    const struct passwd * pw = getpwuid(getuid());
    if (!pw || !pw->pw_dir || !*pw->pw_dir) {
        throw std::runtime_error("Failed to find $HOME directory");
    }
    return pw->pw_dir;
}
#endif

std::filesystem::path fs_get_cache_directory() {
    std::filesystem::path cache_directory = common_get_env("LLAMA_CACHE");
    if (!cache_directory.empty()) {
        return cache_directory;
    }
#if defined(_WIN32)
    cache_directory = common_get_env("LOCALAPPDATA");
    if (cache_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
#elif defined(__APPLE__)
    cache_directory = get_home_directory() / "Library/Caches";
#else
    cache_directory = common_get_env("XDG_CACHE_HOME");
    if (cache_directory.empty()) {
        cache_directory = get_home_directory() / ".cache";
    }
#endif
    return cache_directory / "llama.cpp";
}

static std::filesystem::path fs_get_config_root() {
    std::filesystem::path config_directory;
#if defined(_WIN32)
    config_directory = common_get_env("APPDATA");
    if (config_directory.empty()) {
        throw std::runtime_error("Failed to find %APPDATA% directory");
    }
#else
    config_directory = common_get_env("XDG_CONFIG_HOME");
    if (config_directory.empty()) {
        config_directory = get_home_directory() / ".config";
    }
#endif
    return config_directory;
}

std::filesystem::path fs_get_legacy_config_directory() {
    return fs_get_config_root() / "llama.cpp";
}

std::filesystem::path fs_get_config_directory() {
    return fs_get_config_root() / "llama";
}

std::filesystem::path fs_get_data_directory() {
    std::filesystem::path data_directory = common_get_env("LLAMA_HOME");
    if (!data_directory.empty()) {
        return data_directory;
    }
#if defined(_WIN32)
    data_directory = common_get_env("LOCALAPPDATA");
    if (data_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
    return data_directory / "llama";
#else
    return get_home_directory() / ".llama";
#endif
}

std::filesystem::path fs_get_cache_file(const std::string & filename) {
    GGML_ASSERT(filename.find(DIRECTORY_SEPARATOR) == std::string::npos);
    const std::filesystem::path cache_directory = fs_get_cache_directory();
    std::error_code ec;
    common_create_directories(cache_directory, ec);
    if (ec) {
        throw std::runtime_error("failed to create cache directory: " + cache_directory.string());
    }
    return cache_directory / filename;
}

//
// TTY utils
//

bool common_is_tty(FILE * file) {
#if defined(_WIN32)
    return _isatty(_fileno(file));
#else
    return isatty(fileno(file));
#endif
}

bool tty_can_use_colors() {
    // Check NO_COLOR environment variable (https://no-color.org/)
    if (const char * no_color = std::getenv("NO_COLOR")) {
        if (no_color[0] != '\0') {
            return false;
        }
    }

    // Check TERM environment variable
    if (const char * term = std::getenv("TERM")) {
        if (std::strcmp(term, "dumb") == 0) {
            return false;
        }
    }

    // Check if stdout and stderr are connected to a terminal
    // We check both because log messages can go to either
    return common_is_tty(stdout) || common_is_tty(stderr);
}

bool tty_enable_ansi() {
#if defined(_WIN32)
    // a Windows console renders ANSI sequences only in virtual terminal mode, pipes and files take them as is
    for (DWORD id : { STD_OUTPUT_HANDLE, STD_ERROR_HANDLE }) {
        HANDLE h    = GetStdHandle(id);
        DWORD  mode = 0;
        if (GetConsoleMode(h, &mode) && !SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
            return false;
        }
    }
#endif
    return true;
}

//
// Model utils
//

// TODO: move to common/sampling
static void common_init_sampler_from_model(
    const llama_model * model,
    common_params_sampling & sparams) {

    const uint64_t config = sparams.user_sampling_config;

    auto get_int32 = [&](const char * key, int32_t & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[64] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            int32_t v = strtol(buf, &end, 10);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    auto get_float = [&](const char * key, float & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[128] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            float v = strtof(buf, &end);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    // Sampling sequence
    if (!(config & common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS)) {
        char buf[512] = {0};
        if (llama_model_meta_val_str(model, llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE), buf, sizeof(buf)) > 0) {
            const std::vector<std::string> sampler_names = string_split<std::string>(std::string(buf), ';');
            if (!sampler_names.empty()) {
                sparams.samplers = common_sampler_types_from_names(sampler_names);
            }
        }
    }

    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TOP_K),           sparams.top_k,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_K);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TOP_P),           sparams.top_p,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_P);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIN_P),           sparams.min_p,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIN_P);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY), sparams.xtc_probability, common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD),   sparams.xtc_threshold,   common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TEMP),            sparams.temp,            common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TEMP);
    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N),  sparams.penalty_last_n,  common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT),  sparams.penalty_repeat,  common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT);
    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT),        sparams.mirostat,        common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU),    sparams.mirostat_tau,    common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA),    sparams.mirostat_eta,    common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA);
}

struct common_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top

    common_threadpools threadpools;

    llama_model_ptr   model;
    llama_model_ptr   model_dft;   // wip/slab-transient-absorption (step 4): loaded before the target context
    llama_context_ptr context;

    std::vector<llama_adapter_lora_ptr> lora;

    std::vector<common_sampler_ptr> samplers;
    std::vector<llama_sampler_seq_config> samplers_seq_config;
};

static const std::map<common_decision_type, std::string> COMMON_DECISION_TYPE_NAMES = {
    { COMMON_DECISION_TYPE_OPENJEV,        "openjev"       },
    { COMMON_DECISION_TYPE_LEV,            "lev"           },
    { COMMON_DECISION_TYPE_KEV,            "kev"           },
    { COMMON_DECISION_TYPE_NIMBLE,         "nimble"        },
    { COMMON_DECISION_TYPE_LAYA,           "laya"          },
    { COMMON_DECISION_TYPE_CLEF,           "clef"          },
    { COMMON_DECISION_TYPE_PPLX_DECIDER,   "pplx-decider"  },
    { COMMON_DECISION_TYPE_VLLM_DECISION2, "vllm-decision2" },
    { COMMON_DECISION_TYPE_VLLM_D3,        "vllm-d3"        },
    { COMMON_DECISION_TYPE_LFM2_D1,        "lfm2-d1"       },
    { COMMON_DECISION_TYPE_LFM2_D1_OMNI,   "lfm2-d1-omni"  },
    { COMMON_DECISION_TYPE_GRANITE_SWITCH, "granite-switch"},
    { COMMON_DECISION_TYPE_H2O_LIGHTNING,  "h2o-lightning" },
    { COMMON_DECISION_TYPE_NEMOTRON_DECISION, "nvidia-nemotron-decision" },
    { COMMON_DECISION_TYPE_MINICPM_OCR_JEV, "openbmb-minicpm-ocr-jev" },
    { COMMON_DECISION_TYPE_LFM3_D1,        "lfm3-d1"       },
    { COMMON_DECISION_TYPE_LFM3_D1_OMNI,   "lfm3-d1-omni"  },
    { COMMON_DECISION_TYPE_CLEF_OMNI,      "cloudflare-clef-omni" },
    // for future models, ALWAYS add org name prefix to avoid name collisions, e.g. "orgname-modelname"
};

static common_decision_type common_decision_type_from_string(const std::string & str) {
    for (const auto & pair : COMMON_DECISION_TYPE_NAMES) {
        if (pair.second == str) {
            return pair.first;
        }
    }
    return COMMON_DECISION_TYPE_UNKNOWN;
}

common_decision_type common_get_decision_type(const struct llama_model * model) {
    char buf[64];
    if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    const std::string key = std::string(buf) + ".decision.type";
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    return common_decision_type_from_string(buf);
}

common_gguf_info common_get_gguf_info(const std::string & fname) {
    common_gguf_info info;

    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(fname.c_str(), gguf_params));
    if (!gguf_ctx) {
        return info; // missing or unreadable file
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return info; // no architecture in the metadata
    }
    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch.empty()) {
        return info;
    }

    const int64_t type_id = gguf_find_key(gguf_ctx.get(), (arch + ".decision.type").c_str());
    if (type_id < 0) {
        info.decision_type = COMMON_DECISION_TYPE_NONE;
    } else if (gguf_get_kv_type(gguf_ctx.get(), type_id) == GGUF_TYPE_STRING) {
        info.decision_type = common_decision_type_from_string(gguf_get_val_str(gguf_ctx.get(), type_id));
    }

    // same key and type as the model loader
    const int64_t ctx_id = gguf_find_key(gguf_ctx.get(), (arch + ".context_length").c_str());
    if (ctx_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), ctx_id) == GGUF_TYPE_UINT32) {
        info.n_ctx_train = gguf_get_val_u32(gguf_ctx.get(), ctx_id);
    }

    // same key as llama_model_chat_template(model, nullptr)
    info.has_chat_tmpl = gguf_find_key(gguf_ctx.get(), "tokenizer.chat_template") >= 0;

    info.is_enc_dec = gguf_find_key(gguf_ctx.get(), (arch + ".decoder_start_token_id").c_str()) >= 0;

    return info;
}

// --spec-draft-mtp-vocab subset space (explicit N or auto): the second copy of the LM-head rows the
// MTP context allocates AFTER the slab/model load.  A no_alloc fit probe never allocates it, so it is
// estimated here from the same model-derived resolution the context uses and charged to --fit and the
// slab's draft reserve.  per_device is one copy (mirrored on every Meta child under a tensor split);
// total is the sum over the copies the allocation really creates.
struct common_mtp_vocab_subset_info {
    size_t  per_device = 0;
    size_t  total      = 0;
    int32_t n_resolved = 0;
    int32_t n_sel      = 0;
};

static common_mtp_vocab_subset_info common_mtp_vocab_subset_for(const common_params & params,
                                                                const llama_model * model_hint) {
    common_mtp_vocab_subset_info out;
    const int32_t requested = params.speculative.draft.mtp_vocab;
    if (requested == 0 || !params.speculative.has_mtp()) {
        return out;
    }
    const bool mtp_shared = params.speculative.draft.mparams.path.empty();
    const llama_model * m = nullptr;
    llama_model * probe = nullptr;
    if (mtp_shared && model_hint != nullptr) {
        m = model_hint;
    } else {
        common_params params_dft = common_base_params_to_speculative(params);
        llama_model_params mparams_probe = common_model_params_to_llama(params_dft);
        mparams_probe.no_alloc  = true;
        mparams_probe.load_mode = LLAMA_LOAD_MODE_NONE;
        probe = common_model_load(params_dft.model.get_paths(), mparams_probe);
        m = probe;
    }
    if (m != nullptr) {
        const int32_t n_dev = llama_model_n_devices_split(m);
        llama_model_mtp_draft_vocab_estimate(m, requested, n_dev, mtp_shared,
                &out.n_resolved, &out.n_sel, &out.per_device, &out.total);
        LOG_INF("%s: --spec-draft-mtp-vocab %d%s: subset estimate %d rows (N=%d) = %.0f MiB per device, "
                "%.0f MiB total over %d device(s) [head rows x bytes/row + I64 id table]\n", __func__,
                requested, requested == LLAMA_MTP_VOCAB_AUTO ? " (auto)" : "",
                out.n_sel, out.n_resolved, (double) out.per_device / 1048576.0,
                (double) out.total / 1048576.0, n_dev);
    }
    if (probe != nullptr) {
        llama_model_free(probe);
    }
    return out;
}

// The draft's post-slab footprint, derived from the draft's own GGUF (wip/slab-transient-absorption step 2).
// `--fit` MEASURES the draft per device, but that measurement cannot work for an MTP draft (its context
// requires `ctx_other`, which does not exist while fitting), so it silently fell back to zero and fit sized
// the target as if the draft were free.  This value is what both `--fit` and the MoE preflight charge instead.
static common_draft_reserve common_draft_reserve_derive(const common_params & params) {
    common_draft_reserve draft_reserve;
    if (!params.speculative.has_aux()) {
        return draft_reserve;
    }
    const char * e = getenv("MOE_EXPERT_CACHE_AUX_RESERVE_MIB");
    if (e != nullptr) {
        draft_reserve.total = (size_t) atoll(e) * 1024 * 1024;
        draft_reserve.ok    = true;
        return draft_reserve;
    }
    // `n_ctx == 0` ("from the model") is resolved inside the estimator from the draft GGUF's own
    // `context_length`: estimating with 0 would UNDER-estimate the reserve, the dangerous direction.
    //
    // An MTP draft has no GGUF of its own (it runs the target's nextn layer), so it is estimated from the
    // TARGET's metadata with the weights zeroed (they are shared): that is the draft's real post-slab footprint,
    // its own layer's KV over the context (or over its KV window, when the cache takes one) plus the narrow-2
    // compute tier plus slack.
    //
    // r440 (issue #440): this used to require an ACTIVE KV WINDOW, so every window-less embedded-head MTP run
    // kept the flat `LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT` (3584 MiB) -- a constant documented as the FIELD
    // draft's footprint, i.e. 2647 MiB of a SEPARATE draft's weights plus its KV and compute.  On an embedded
    // head those weights are the target's, already resident and already counted in the free VRAM the slab
    // measures, so the flat constant over-reserved 2.5 GiB of the expert arena on exactly the `-ncmoe` + MTP
    // configuration issue #440 reports (measured 2026-12-06 on one RX 7900 XTX, gfx1100 / 24 GiB,
    // Qwen4-35B-A3B UD-Q4_K_M, MTP n2, `-ncmoe 14 -c 32768`: arena 3042.8 MiB / 41.8 % residency at the flat
    // constant against 5545.3 MiB / 76.2 % at the derived one, decode +9.8 %).  The window is no longer a
    // precondition: it only SHRINKS the KV term.
    // A DFlash draft (`-md`, a draft GGUF) is unaffected: it takes the `else` path below and is estimated from
    // its own file's geometry.  A model that declares no `nextn_predict_layers` still declines inside the
    // estimator (`qwen4exp` keeps its head in a separate `mtp-*.gguf`), keeping the flat constant there.
    //
    // The ubatch passed in has to be the DRAFT context's, not the target's `-ub`: `MTP_DRAFT_N_UBATCH` caps it
    // at 512 (TODO #42), and the window keeps `win + one batch` cells -- so reading the target's `-ub` sized the
    // estimate for 52224 cells while the cache allocated 51712 (issue #297, the reporter's `kv cells 52224`
    // against `draft cache 51712`).  `n_batch` bounds it the same way `llama_context` does.
    const uint32_t n_ubatch_dft = std::min<uint32_t>(params.n_batch, common_speculative_draft_n_ubatch(params.n_ubatch));

    const bool mtp_shared = params.speculative.has_mtp() &&
                            params.speculative.draft.mparams.path.empty();
    common_draft_reserve r = common_draft_reserve_estimate(
            mtp_shared ? params.model.path : params.speculative.draft.mparams.path,
            params.n_ctx,
            params.speculative.has_mtp() ? n_ubatch_dft : params.n_ubatch,
            params.cache_type_k, params.cache_type_v,
            mtp_shared,
            (uint32_t) params.n_parallel, params.kv_unified,
            params.speculative.draft.kv_window);
    if (r.ok) {
        // r440: name the source in the log.  An embedded head has no draft GGUF, so printing the draft path
        // printed `''` and left the reader unable to tell WHICH estimate the reserve came from.
        r.note = mtp_shared ? std::string("the embedded MTP head")
                            : ("'" + params.speculative.draft.mparams.path + "'");
    }
    return r;
}

void common_moe_cache_fit(common_params & params) {
    if (!params.moe_cache_fit) {
        return;
    }
    // once: a second load with the same params (e.g. the server after a sleep) keeps what was picked
    params.moe_cache_fit = false;

    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        LOG_WRN("%s: the MoE cache does not support tensor parallelism, nothing is changed\n", __func__);
        return;
    }

    constexpr int64_t MiB = 1024*1024;
    const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
    const std::vector<std::string> paths = params.model.get_paths();
    const auto & keep = params.moe_cache_fit_keep;

    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp  = std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    // the memory that the model and its context need with the current params, without allocating it
    // mem has one entry per device, then the host
    struct measurement {
        std::vector<ggml_backend_dev_t> devs;
        common_device_memory_data_vec   mem;
        uint32_t n_expert = 0;
        // per device: what a draft context needs more if it cannot share the compute buffers of the main context, 0 if mem has it
        std::vector<int64_t> dft_own;
        // the RAM that a draft model or an MTP context needs next to the main context: weights, context and compute buffers
        int64_t dft_host = 0;
    };
    // a context size that is not given: --fit gives each sequence the context that the model was trained with, see common_fit_params
    // without --fit the sequences have it together, which is what a context of size 0 is measured with
    uint32_t n_ctx_fit = 0; // not known before the first measurement
    bool     igpu      = false; // a device is an integrated GPU, not known before the first measurement
    auto measure = [&](measurement & m) {
        uint32_t n_gpu_layers = 0;
        uint32_t n_skip       = 0;
        uint32_t n_ctx_train  = 0;
        try {
            auto mparams = common_model_params_to_llama(params);
            auto cparams = common_context_params_to_llama(params);
            // room_dev accounts for a given host tier on devices that share the RAM, also when measuring without a device cache
            cparams.moe_cache_host_size = 0;
            if (igpu && params.load_mode == LLAMA_LOAD_MODE_MMAP && mparams.lazy_mode == LLAMA_LAZY_MODE_AUTO) {
                // the model is measured without mmap, where auto reads no tensors on demand on an integrated GPU
                mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
            }
            const uint32_t n_streams  = cparams.kv_unified ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
            const bool     n_ctx_auto = params.fit_params && cparams.n_ctx == 0 && n_streams > 1;
            if (n_ctx_auto) {
                cparams.n_ctx = n_ctx_fit;
            }
            // a paired draft context is created with the main context as its ctx_other, which stays loaded for it
            common_fit_loaded loaded_main;
            common_fit_loaded * keep_main = (has_draft || spec_mtp) && params.speculative.draft.ctx_paired ? &loaded_main : nullptr;
            m.mem = common_get_device_memory_data(paths, &mparams, &cparams, m.devs, n_gpu_layers, n_skip, n_ctx_train, m.n_expert, keep_main, log_level);
            if (n_ctx_auto && n_ctx_fit == 0) {
                n_ctx_fit     = (uint32_t) std::min<uint64_t>((uint64_t) n_ctx_train*n_streams, UINT32_MAX);
                cparams.n_ctx = n_ctx_fit;
                m.mem = common_get_device_memory_data(paths, &mparams, &cparams, m.devs, n_gpu_layers, n_skip, n_ctx_train, m.n_expert, keep_main, log_level);
            }
            m.dft_own.assign(m.devs.size(), 0);
            m.dft_host = 0;

            // a draft model or an MTP context uses the same devices
            if (has_draft || spec_mtp) {
                common_params params_dft = common_base_params_to_speculative(params);
                auto mparams_dft = common_model_params_to_llama(params_dft);
                auto cparams_dft = common_context_params_to_llama(params_dft);
                if (spec_mtp) {
                    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
                }
                cparams_dft.n_rs_seq  = 0;
                cparams_dft.n_ctx     = cparams.n_ctx != 0 ? cparams.n_ctx : n_ctx_train;
                // the context of some draft models (e.g. DFlash) cannot be created without it
                cparams_dft.ctx_other = loaded_main.ctx.get();

                std::vector<ggml_backend_dev_t> devs_dft;
                uint32_t n_expert_dft = 0;
                const auto mem_dft = common_get_device_memory_data(params_dft.model.get_paths(), &mparams_dft, &cparams_dft, devs_dft,
                    n_gpu_layers, n_skip, n_ctx_train, n_expert_dft, nullptr, log_level);
                // it allocates its graphs in the compute buffers of the main context if the program pairs the two contexts,
                // unless the cache keeps experts in them
                const bool shared = params.speculative.draft.ctx_paired && devs_dft == m.devs &&
                    m.mem.back().compute_shareable && mem_dft.back().compute_shareable;
                // the host row is last in both
                const auto & host     = m.mem.back();
                const auto & host_dft = mem_dft.back();
                m.dft_host = (has_draft ? (int64_t) host_dft.model - (int64_t) host_dft.model_lazy : 0) + (int64_t) host_dft.context +
                    (shared ? std::max<int64_t>((int64_t) host_dft.compute - (int64_t) host.compute, 0) : (int64_t) host_dft.compute);
                for (size_t j = 0; j < devs_dft.size(); j++) {
                    for (size_t i = 0; i < m.devs.size(); i++) {
                        if (devs_dft[j] == m.devs[i]) {
                            m.mem[i].model   += has_draft ? mem_dft[j].model : 0; // an MTP context runs on the weights of the main model
                            m.mem[i].context += mem_dft[j].context;
                            if (shared) {
                                m.dft_own[i]     = (int64_t) std::min(m.mem[i].compute, mem_dft[j].compute);
                                m.mem[i].compute = std::max(m.mem[i].compute, mem_dft[j].compute);
                            } else {
                                m.mem[i].compute += mem_dft[j].compute;
                            }
                        }
                    }
                }
            }
        } catch (const std::exception & e) {
            LOG_WRN("%s: failed to measure the memory use: %s\n", __func__, e.what());
            return false;
        }
        return true;
    };

    auto margin = [&](size_t i) {
        return (int64_t) params.fit_params_target[std::min(i, params.fit_params_target.size() - 1)];
    };
    auto used = [](const common_device_memory_data & d) {
        return (int64_t) (d.model + d.context + d.compute);
    };
    // the host weights that a load reads into the RAM: tensors that are read on demand stay in the mapped file
    auto host_weights = [](const measurement & m) {
        return (int64_t) m.mem.back().model - (int64_t) m.mem.back().model_lazy;
    };
    // the part of the cache that device i gets, as llama_moe_cache splits its size: by --tensor-split if it is given,
    // else by the memory that the device has free when the cache is created, after the model and the context
    auto weight = [&](const measurement & m, size_t i) {
        if (std::any_of(params.tensor_split, params.tensor_split + m.devs.size(), [](float x) { return x != 0.0f; })) {
            return (double) std::max(params.tensor_split[i], 0.0f);
        }
        return (double) std::max<int64_t>(m.mem[i].free - (int64_t) (m.mem[i].model + m.mem[i].context), 1);
    };
    // whether the memory of the device is the RAM that the host tier takes too
    // Metal reports the GPU of Apple Silicon as a discrete one, its free memory is the part of the RAM that the GPU may use
    auto shares_ram = [](ggml_backend_dev_t dev) {
#if defined(__APPLE__) && defined(__aarch64__)
        if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "MTL") == 0) {
            return true;
        }
#endif
        return ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
    };
    auto is_cuda = [](ggml_backend_dev_t dev) {
        return strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0;
    };
    // whether the host weights stay in the mapped file: as in load_tensors, auto falls back to a full load if any device requires it
    auto pageable = [&](const measurement & m) {
        if (!llama_supports_mmap() || (params.load_mode != LLAMA_LOAD_MODE_MMAP && params.load_mode != LLAMA_LOAD_MODE_AUTO)) {
            return false;
        }
        for (ggml_backend_dev_t dev : m.devs) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);
            if (params.load_mode == LLAMA_LOAD_MODE_AUTO && !props.caps.mmap_support) {
                return false;
            }
        }
        return true;
    };
    // the RAM that the host takes from device i
    // the free memory of an integrated GPU is the RAM, which the loaded host weights need too, mapped host experts are not loaded
    auto shared_ram = [&](const measurement & m, size_t i) {
        int64_t shared = 0;
        if (ggml_backend_dev_type(m.devs[i]) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            const auto &  host   = m.mem.back();
            const int64_t mapped = pageable(m) ? (int64_t) host.moe_host_experts : 0;
            shared = std::max<int64_t>(host_weights(m) - mapped, 0) + (int64_t) (host.context + host.compute);
        }
        if (keep.host_size && shares_ram(m.devs[i])) {
            shared += (int64_t) std::min(params.moe_cache_host_size, m.mem.back().moe_host_experts);
        }
        return shared;
    };
    // CUDA reports all of the available RAM as the free memory of an integrated GPU: 4 GiB of the mapped experts still count there,
    // for the page cache and what the program needs besides
    auto ram_reserve = [&](const measurement & m, size_t i) {
        const bool reserve = ggml_backend_dev_type(m.devs[i]) == GGML_BACKEND_DEVICE_TYPE_IGPU && is_cuda(m.devs[i]) && pageable(m);
        return reserve ? std::min<int64_t>(4096*MiB, (int64_t) m.mem.back().moe_host_experts) : (int64_t) 0;
    };
    // what device i has left after the margin, and 64 MiB less so that --fit still sees the margin when the free memory moves a little
    // dft_own: a draft context does not share the compute buffers of the main context
    auto room_dev = [&](const measurement & m, size_t i, bool dft_own = false) {
        return m.mem[i].free - used(m.mem[i]) - margin(i) - 64*MiB - shared_ram(m, i) - ram_reserve(m, i) - (dft_own ? m.dft_own[i] : 0);
    };
    // the largest cache that leaves this on every device, an estimate: a size is checked with the cache in place, see fits
    auto room = [&](const measurement & m, bool dft_own = false) {
        double sum = 0.0;
        for (size_t i = 0; i < m.devs.size(); i++) {
            sum += weight(m, i);
        }
        int64_t res = INT64_MAX;
        for (size_t i = 0; i < m.devs.size(); i++) {
            const int64_t r = room_dev(m, i, dft_own);
            if (r <= 0) {
                return r;
            }
            const double w = weight(m, i);
            if (w > 0.0) {
                res = std::min(res, (int64_t) std::min((double) r*sum/w, 1e18));
            }
        }
        return res == INT64_MAX ? (int64_t) 0 : res;
    };
    // whether a measurement with the cache in place leaves the margin on every device
    // it has the cache of each device as llama_moe_cache splits it, and the compute buffers of a draft context that cannot share those of the cache
    auto fits = [&](const measurement & mc) {
        for (size_t i = 0; i < mc.devs.size(); i++) {
            if (room_dev(mc, i) < 0) {
                return false;
            }
        }
        return true;
    };

    auto & tbo = params.tensor_buft_overrides;
    const bool   placement_user = !tbo.empty() && tbo[0].pattern != nullptr;
    const size_t size_user      = params.moe_cache_size;

    // the params as given, if no cache can be set up
    const int32_t         n_ubatch_user     = params.n_ubatch;
    const int32_t         n_batch_user      = params.n_batch;
    const int32_t         n_ubatch_dft_user = params.speculative.draft.n_ubatch; // 0: the draft context has the ubatch of the main context
    const llama_load_mode load_mode_user    = params.load_mode;
    const float           cpu_share_user    = params.moe_cache_cpu_share;
    const size_t          host_user         = params.moe_cache_host_size;
    const int32_t         threads_user[]    = { params.cpuparams.n_threads, params.cpuparams_batch.n_threads };
    auto restore = [&]() {
        if (!placement_user && !tbo.empty()) {
            tbo[0] = { nullptr, nullptr };
        }
        params.moe_cache_size             = size_user;
        params.n_ubatch                   = n_ubatch_user;
        params.n_batch                    = n_batch_user;
        params.speculative.draft.n_ubatch = n_ubatch_dft_user;
        params.load_mode                  = load_mode_user;
        params.moe_cache_cpu_share        = cpu_share_user;
        params.moe_cache_host_size        = host_user;
        params.cpuparams.n_threads        = threads_user[0];
        params.cpuparams_batch.n_threads  = threads_user[1];
    };

    auto measure_no_cache = [&](measurement & m) {
        params.moe_cache_size = 0;
        const bool ok = measure(m);
        params.moe_cache_size = size_user;
        return ok;
    };

    // without the cache first: what the model needs as it is
    measurement m;
    if (!measure_no_cache(m)) {
        return;
    }
    if (m.devs.empty() || m.n_expert == 0) {
        LOG_WRN("%s: %s, nothing is changed\n", __func__, m.devs.empty() ? "no device to offload to" : "the model has no experts");
        return;
    }

    bool cuda    = true;
    bool ram_dev = false; // a device cache is in the RAM
    for (ggml_backend_dev_t dev : m.devs) {
        cuda    = cuda && is_cuda(dev);
        igpu    = igpu || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
        ram_dev = ram_dev || shares_ram(dev);
    }
    const int64_t ram_avail = (int64_t) llama_get_memory_available();
    // a given -lm mmap: measure again without the tensors that are read on demand, now that the integrated GPU is known
    if (igpu && params.load_mode == LLAMA_LOAD_MODE_MMAP && !measure_no_cache(m)) {
        return;
    }

    std::string line_placement = "kept as given";
    if (!placement_user) {
        bool fits = true;
        int64_t free_sum = 0;
        int64_t used_sum = 0;
        for (size_t i = 0; i < m.devs.size(); i++) {
            fits      = fits && room_dev(m, i) + 64*MiB >= 0;
            free_sum += m.mem[i].free;
            used_sum += used(m.mem[i]);
        }
        if (fits && size_user == 0) {
            LOG_INF("%s: the model fits in the device memory (%" PRId64 " of %" PRId64 " MiB free), no experts are kept in the CPU and the MoE cache is not used\n",
                __func__, used_sum/MiB, free_sum/MiB);
            return;
        }

        // all the experts in the CPU, as -cmoe
        if (tbo.size() < llama_max_tensor_buft_overrides()) {
            tbo.resize(llama_max_tensor_buft_overrides(), { nullptr, nullptr });
        }
        tbo[0] = llm_ffn_exps_cpu_override();
        if (!measure_no_cache(m)) {
            restore();
            LOG_WRN("%s: the model does not fit in the device memory without its experts either, nothing is changed\n", __func__);
            return;
        }
        line_placement = string_format("all, as -cmoe (the model needs %" PRId64 " MiB, the devices have %" PRId64 " MiB free)", used_sum/MiB, free_sum/MiB);
    }

    // on an integrated GPU, auto loads the host experts into the RAM that the device cache uses too
    // keep them in the mapped file when they do not fit in the RAM, or when loading them leaves less than the given size or 512 MiB for the cache:
    // the cache holds the experts that are used
    const int64_t host_loaded = host_weights(m);
    const int64_t ram_host    = host_loaded + (int64_t) (m.mem.back().context + m.mem.back().compute) + m.dft_host;
    bool mmap_igpu = false;
    if (igpu && !keep.load_mode && params.load_mode == LLAMA_LOAD_MODE_AUTO && llama_supports_mmap() && !pageable(m)) {
        const bool    ram_short   = ram_avail > 0 && ram_host + 4096*MiB > ram_avail;
        const int64_t room_loaded = room(m);
        const int64_t room_min    = std::min(size_user > 0 ? (int64_t) size_user : 512*MiB, (int64_t) m.mem.back().moe_host_experts);
        if (ram_short || room_loaded < room_min) {
            params.load_mode = LLAMA_LOAD_MODE_MMAP;
            measurement m_map;
            if (!measure_no_cache(m_map)) {
                restore();
                return;
            }
            mmap_igpu = ram_short || room(m_map) > room_loaded;
            if (mmap_igpu) {
                m = m_map;
            } else {
                params.load_mode = LLAMA_LOAD_MODE_AUTO;
            }
        }
    }
    if (!placement_user && room(m) <= 0 && size_user == 0) {
        restore();
        LOG_WRN("%s: the model does not fit in the device memory without its experts either, nothing is changed\n", __func__);
        return;
    }
    const int64_t host_model   = host_weights(m);
    // the experts that the cache takes, also with a given placement: the dense weights and the layers that run on the CPU stay in the RAM
    const int64_t host_experts = (int64_t) m.mem.back().moe_host_experts;

    // ubatch: a prompt uploads the experts that it uses once per ubatch, so larger is faster, and the compute buffers of the devices grow with it
    // devices that lend their compute buffers to the cache while only small ubatches run (see llama_moe_cache::borrow) lose no cache to them during generation:
    // there the largest of 8192, 4096, 2048 and 1024 is taken that costs at most half of the room of the cache, and the batch size grows with it if it is not given
    // on other devices: the batch size (at most 2048) or 1024, when it costs at most a quarter of the room of the cache
    // a draft context has compute buffers of its own when the cache keeps experts in those of the main context, which is taken as given for the larger ubatches
    // its ubatch does not grow with the one of the main context, unless it is given: it has no MoE cache, so it uploads no experts per ubatch,
    // and its larger compute buffers would take memory from the cache of the main context
    // a preset can set the ubatch and the batch size too
    static const int32_t n_ubatch_default = common_params().n_ubatch;
    static const int32_t n_batch_default  = common_params().n_batch;
    // the ubatches of up to n_lent tokens keep experts in the compute buffers, 0 if a device does not lend its buffer or with more sequences than that
    uint32_t n_lent = m.devs.empty() ? 0 : UINT32_MAX;
    for (size_t i = 0; i < m.devs.size(); i++) {
        n_lent = std::min(n_lent, m.mem[i].moe_borrow_n_tokens);
    }
    if ((uint32_t) std::max(params.n_parallel, 1) > n_lent) {
        n_lent = 0;
    }
    // the size of the experts that the cache keeps in the compute buffers during generation with the current params
    // measured with the cache in place, at the size that it has if a draft context shares the compute buffers: a smaller cache keeps at least as many layers there
    measurement m_cache; // the last measurement with the cache in place, without one if there is none
    auto measure_lent = [&](const measurement & m) {
        m_cache = m;
        if (n_lent == 0 || params.n_ubatch <= (int32_t) n_lent) {
            return (int64_t) 0;
        }
        const int64_t size = size_user > 0 ? (int64_t) size_user : std::min(room(m) - 8*MiB, host_model);
        if (size <= 0) {
            return (int64_t) 0;
        }
        params.moe_cache_size = (size_t) size;
        measurement mc;
        const bool ok = measure(mc);
        params.moe_cache_size = size_user;
        if (!ok) {
            return (int64_t) 0;
        }
        int64_t res = 0;
        for (size_t i = 0; i < mc.devs.size(); i++) {
            res += (int64_t) mc.mem[i].moe_borrow;
        }
        m_cache = mc;
        return res;
    };
    int64_t lent = -1; // not measured
    const bool    ubatch_fit = !keep.n_ubatch && params.n_ubatch == n_ubatch_default;
    const int32_t b_base     = params.n_batch;
    if (ubatch_fit) {
        const int32_t ub_base   = params.n_ubatch;
        // the draft context keeps this ubatch while the one of the main context is raised
        // m is measured with it: a draft ubatch that is not given is the one of the main context
        if ((has_draft || spec_mtp) && n_ubatch_dft_user == 0) {
            params.speculative.draft.n_ubatch = ub_base;
        }
        if (std::any_of(m.dft_own.begin(), m.dft_own.end(), [](int64_t v) { return v > 0; })) {
            lent = measure_lent(m);
        }
        const int64_t room_base = room(m, lent > 0);
        // the batch size limits the ubatch, unless it can grow with it
        const bool    b_free = n_lent > 0 && !keep.n_batch && b_base == n_batch_default;
        const int32_t ub_max = b_free ? 8192 : n_lent > 0 ? b_base : std::min(b_base, (int32_t) 2048);
        int32_t ub_prev = 0;
        for (int32_t ub : { 8192, 4096, 2048, 1024 }) {
            ub = std::min(ub, ub_max);
            if (ub == ub_prev || ub <= ub_base || params.n_ubatch != ub_base || (params.n_ctx > 0 && ub > params.n_ctx)) {
                continue;
            }
            ub_prev = ub;
            params.n_ubatch       = ub;
            params.n_batch        = std::max(b_base, ub);
            params.moe_cache_size = 0;
            measurement m_ub;
            bool ok = measure(m_ub);
            params.moe_cache_size = size_user;
            if (ok && size_user > 0) {
                // a size that is given: the ubatch has to leave the margin on every device with that cache in place
                measurement mc_ub;
                ok = measure(mc_ub) && fits(mc_ub);
            } else if (ok) {
                // the size follows the ubatch, it is checked with the cache in place below
                const int64_t room_ub = room(m_ub, n_lent > 0);
                ok = room_base - room_ub <= room_base/(n_lent > 0 ? 2 : 4);
            }
            if (ok) {
                m    = m_ub;
                lent = -1;
            } else {
                params.n_ubatch = ub_base;
                params.n_batch  = b_base;
            }
        }
        if (params.n_ubatch == ub_base) {
            // not raised: the draft ubatch stays as given
            params.speculative.draft.n_ubatch = n_ubatch_dft_user;
        }
    }
    if (lent < 0) {
        lent = measure_lent(m);
    }

    // load mode: the lookup within the graph and the fastest uploads need the host experts in pinned memory of the device (CUDA only)
    const int64_t ram_need = host_model + (int64_t) (m.mem.back().context + m.mem.back().compute) + m.dft_host;
    std::string line_load = string_format("%s, kept as given", llama_load_mode_name(params.load_mode));
    if (mmap_igpu) {
        line_load = string_format("mmap (the %" PRId64 " MiB of host weights and the cache do not both fit in the %" PRId64 " MiB of RAM available, the cache of the integrated GPU takes the RAM of the mapped experts)",
            host_loaded/MiB, ram_avail/MiB);
    } else if (!keep.load_mode) {
        if (cuda && !params.no_host && ram_avail > 0 && ram_need + 4096*MiB <= ram_avail) {
            // without direct I/O the file stays in the page cache and the next load is fast, if the RAM holds it next to the pinned copy
            params.load_mode = 2*ram_need + 4096*MiB <= ram_avail ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_DIRECT_IO;
            line_load = string_format("%s (%" PRId64 " MiB of host weights in pinned memory, %" PRId64 " MiB of RAM available)",
                llama_load_mode_name(params.load_mode), host_model/MiB, ram_avail/MiB);
        } else {
            line_load = string_format("%s (%s)", llama_load_mode_name(params.load_mode),
                !cuda ? "pinned host experts only help the CUDA backend" :
                params.no_host ? "--no-host" : "the host weights + 4096 MiB do not fit in the available RAM");
        }
    }
    const bool pinned = cuda && !params.no_host && (params.load_mode == LLAMA_LOAD_MODE_NONE ||
        params.load_mode == LLAMA_LOAD_MODE_MLOCK || params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    // CPU share: not chosen here, it stays 0. Whether the CPU helps with the misses depends on the machine (its RAM against the
    // link to the device, what the calls of the host cost) and is not measured here: scripts/moe-cache-tune.py measures it
    // the script is named while the cache holds less than half of the experts: with most of them cached a share only costs
    // the compute buffers that are lent to the cache hold experts during generation too
    const int64_t size_first = size_user > 0 ? (int64_t) size_user : std::min(room(m, lent > 0) - 8*MiB, host_model);
    const double  cached     = host_experts > 0 ? std::min((double) (size_first + lent)/(double) host_experts, 1.0) : 1.0;
    std::string line_share = string_format("%.2f, kept as given", (double) params.moe_cache_cpu_share);
    bool tune_hint = false;
    if (!keep.cpu_share) {
        // not on an integrated GPU: the device copies the misses within the RAM, faster than the CPU computes them
        // not with host experts that the RAM cannot hold: the CPU would read them from the file
        tune_hint  = !igpu && cached < 0.5 && (pinned || (ram_avail > 0 && ram_need <= ram_avail));
        line_share = string_format("%.2f (not measured on this machine)", (double) params.moe_cache_cpu_share);
    }

    // threads: the CPU share runs within the graph only if the threads leave 2 CPUs free
    // decode runs on --threads; --threads-batch only matters for ubatches of 2 to 8 tokens
    const int32_t n_cpu = (int32_t) std::thread::hardware_concurrency();
    std::string line_threads = string_format("%d, batch %d (not changed)", params.cpuparams.n_threads, params.cpuparams_batch.n_threads);
    if (params.moe_cache_cpu_share > 0.0f && pinned && m.devs.size() == 1 && n_cpu > 2) {
        const int32_t limit = n_cpu - 2;
        if (params.cpuparams.n_threads > limit && keep.threads) {
            line_threads = string_format("%d, batch %d (kept as given, fewer than 2 of %d CPUs are free for a CPU share within the graph)",
                params.cpuparams.n_threads, params.cpuparams_batch.n_threads, n_cpu);
        } else {
            bool changed = false;
            if (params.cpuparams.n_threads > limit) {
                params.cpuparams.n_threads = limit;
                changed = true;
            }
            if (!keep.threads_batch && params.cpuparams_batch.n_threads > limit) {
                params.cpuparams_batch.n_threads = limit;
                changed = true;
            }
            line_threads = string_format("%d, batch %d (%s, 2 of %d CPUs stay free for the CPU share within the graph)",
                params.cpuparams.n_threads, params.cpuparams_batch.n_threads, changed ? "lowered" : "not changed", n_cpu);
        }
    }

    // only unlocked mappings can give their RAM to the host tier
    const int64_t ram_other = ram_need - (pageable(m) ? host_experts : 0);
    // the tier keeps its RAM, so what the program fills later has to stay free next to the 4096 MiB
    const int64_t ram_later = (int64_t) params.moe_cache_fit_ram;
    const int64_t ram_tier  = ram_avail > 0 ? ram_avail - ram_other - 4096*MiB - ram_later : 0;
    const std::string str_later = ram_later > 0 ? string_format(" - %" PRId64 " for the prompt cache (--cache-ram)", ram_later/MiB) : "";
    std::string line_host = string_format("%zu, kept as given", (size_t) (params.moe_cache_host_size/MiB));
    if (keep.host_size) {
        if (params.moe_cache_host_size > 0 && pinned) {
            line_host += " (not used: the host experts are in pinned memory)";
        } else if (params.moe_cache_host_size > 0 && ram_avail > 0 && (int64_t) params.moe_cache_host_size > ram_tier) {
            line_host += string_format(" (more than the %" PRId64 " MiB of RAM left for it)", std::max<int64_t>(ram_tier, 0)/MiB);
        }
    } else {
        params.moe_cache_host_size = 0;
        std::string reason;
        if (pinned) {
            reason = "the host experts are in pinned memory";
        } else if (!pageable(m)) {
            reason = "the host experts are loaded or locked in RAM";
        } else if (ram_dev) {
            reason = "the device cache is in the RAM too";
        } else if (ram_avail <= 0) {
            reason = "the available RAM is not known";
        } else if (ram_need + 4096*MiB <= ram_avail) {
            reason = "the host experts fit in the RAM";
        } else if (ram_tier < 1024*MiB) {
            reason = string_format("less than 1024 MiB are left for it: %" PRId64 " MiB of RAM available - %" PRId64 " MiB of other host weights and buffers - 4096%s",
                ram_avail/MiB, ram_other/MiB, str_later.c_str());
        }
        if (reason.empty()) {
            params.moe_cache_host_size = (size_t) (ram_tier/MiB*MiB);
            line_host = string_format("%zu (%" PRId64 " MiB of RAM available - %" PRId64 " MiB of other host weights and buffers - 4096%s, "
                "the %" PRId64 " MiB of host experts do not fit)", (size_t) (params.moe_cache_host_size/MiB), ram_avail/MiB, ram_other/MiB, str_later.c_str(), host_experts/MiB);
        } else {
            line_host = string_format("0 (%s)", reason.c_str());
        }
    }

    // cache size: what the devices have left, checked with the cache in place
    std::string line_size = string_format("%zu, kept as given", (size_t) (size_user/MiB));
    if (size_user == 0) {
        // size_first is 8 MiB under the room: the state of the cache on the device is not part of its size
        int64_t size = size_first;
        bool    ok   = false;
        bool    used_cache = true;
        for (int i = 0; i < 8 && size > 0 && !ok; i++) {
            params.moe_cache_size = (size_t) size;
            measurement mc;
            if (!measure(mc)) {
                break;
            }
            m_cache = mc;
            // the device that is short lowers the size by its part of the cache
            double scale = 1.0;
            int64_t cache = 0;
            for (size_t id = 0; id < mc.devs.size(); id++) {
                const int64_t cache_dev = (int64_t) mc.mem[id].context - (int64_t) m.mem[id].context;
                const int64_t deficit   = -room_dev(mc, id);
                cache += cache_dev;
                if (deficit > 0) {
                    scale = std::min(scale, cache_dev > deficit ? (double) (cache_dev - deficit)/(double) cache_dev : 0.0);
                }
            }
            used_cache = cache > 0;
            ok         = used_cache && scale == 1.0;
            if (!ok) {
                // reduce more on each retry until the cache fits: it has whole slots, only a sufficiently large reduction frees one
                size = used_cache ? (int64_t) ((double) size*scale) - ((8*MiB) << i) : 0;
            }
        }
        if (!ok) {
            restore();
            LOG_WRN("%s: %s, nothing is changed\n", __func__,
                used_cache ? "the devices have no room for a MoE cache" : "no layer keeps all of its experts in the CPU");
            if (mmap_igpu && placement_user) {
                LOG_WRN("%s: -lm auto loads the %" PRId64 " MiB of host weights and buffers into the %" PRId64 " MiB of RAM available, -lm mmap keeps the experts in the mapped file\n",
                    __func__, ram_host/MiB, ram_avail/MiB);
            }
            return;
        }
        params.moe_cache_size = (size_t) size;
        if (m.devs.size() == 1) {
            const auto & d = m.mem[0];
            const int64_t shared  = shared_ram(m_cache, 0);
            const int64_t reserve = ram_reserve(m_cache, 0);
            line_size = string_format("%" PRId64 " (%" PRId64 " free - %" PRId64 " model - %" PRId64 " context - %" PRId64 " compute - %" PRId64 " margin - 72%s%s, at most the %" PRId64 " MiB of host weights)",
                size/MiB, d.free/MiB, (int64_t) d.model/MiB, (int64_t) d.context/MiB, (int64_t) m_cache.mem[0].compute/MiB, margin(0)/MiB,
                shared > 0 ? string_format(" - %" PRId64 " host weights and buffers in the same RAM", shared/MiB).c_str() : "",
                reserve > 0 ? string_format(" - %" PRId64 " of the mapped experts", reserve/MiB).c_str() : "", host_model/MiB);
        } else {
            line_size = string_format("%" PRId64 " (what %zu devices have free after the model, the context, the compute buffers and the margins)", size/MiB, m.devs.size());
        }
    }

    const bool  ub_dft_kept = params.speculative.draft.n_ubatch != n_ubatch_dft_user;
    std::string line_ubatch = string_format("%d, kept as given", params.n_ubatch);
    if (ubatch_fit) {
        int64_t compute    = 0;
        int64_t experts    = 0;
        bool    dft_shared = false;
        for (size_t i = 0; i < m_cache.devs.size(); i++) {
            compute   += (int64_t) m_cache.mem[i].compute;
            experts   += (int64_t) m_cache.mem[i].moe_borrow;
            dft_shared = dft_shared || m_cache.dft_own[i] > 0;
        }
        line_ubatch = string_format("%d%s%s (%" PRId64 " MiB of compute buffers on the devices%s%s)", params.n_ubatch,
            params.n_batch != b_base ? string_format(", with --batch-size %d", params.n_batch).c_str() : "",
            ub_dft_kept ? string_format(", the draft context keeps %d", params.speculative.draft.n_ubatch).c_str() : "", compute/MiB,
            dft_shared ? ", shared with the draft context" : "",
            experts > 0 ? string_format(", the cache keeps %" PRId64 " MiB of experts in them during generation", experts/MiB).c_str() : "");
    }

    LOG_INF("%s: MoE cache arguments, %" PRId64 " MiB of experts in the CPU:\n", __func__, host_experts/MiB);
    LOG_INF("%s:   experts in the CPU     : %s\n", __func__, line_placement.c_str());
    LOG_INF("%s:   --ubatch-size          : %s\n", __func__, line_ubatch.c_str());
    LOG_INF("%s:   --load-mode            : %s\n", __func__, line_load.c_str());
    LOG_INF("%s:   --moe-cache-cpu-share  : %s\n", __func__, line_share.c_str());
    LOG_INF("%s:   --threads              : %s\n", __func__, line_threads.c_str());
    LOG_INF("%s:   --moe-cache-mib        : %s\n", __func__, line_size.c_str());
    LOG_INF("%s:   --moe-cache-host-mib   : %s\n", __func__, line_host.c_str());
    LOG_INF("%s: same as: %s--moe-cache-mib %zu --moe-cache-host-mib %zu --moe-cache-cpu-share %.2f -lm %s -t %d -tb %d -ub %d%s%s\n", __func__, placement_user ? "" : "-cmoe ",
        (size_t) (params.moe_cache_size/MiB), (size_t) (params.moe_cache_host_size/MiB), (double) params.moe_cache_cpu_share, llama_load_mode_name(params.load_mode),
        params.cpuparams.n_threads, params.cpuparams_batch.n_threads, params.n_ubatch,
        params.n_batch != n_batch_user ? string_format(" -b %d", params.n_batch).c_str() : "",
        ub_dft_kept ? string_format(" --spec-draft-n-ubatch %d", params.speculative.draft.n_ubatch).c_str() : "");
    if (tune_hint) {
        const double part = host_experts > 0 ? (double) ((int64_t) params.moe_cache_size + std::max<int64_t>(lent, 0))/(double) host_experts : 1.0;
        LOG_INF("%s: the cache holds %.0f%% of the experts in the CPU: --moe-cache-cpu-share may be faster on this machine, "
                "scripts/moe-cache-tune.py measures it (see docs/moe-cache.md)\n",
                __func__, 100.0*std::min(part, 1.0));
    }
    // r507 (issue #494) / issue #640: `params.moe_cache_size` is upstream `llama_moe_cache`'s only
    // construction gate.  Before this, `--moe-cache-fit` silently re-armed the upstream engine alongside
    // the delivery arena (and, when an explicit delivery budget was already in the environment, overrode
    // it).  The delivery arena sizes itself from free VRAM (`auto`) or from the explicit env budget, so
    // `--moe-cache-fit`'s remaining choices (placement, load mode, threads, ubatch) still apply but the
    // cache size is left to the delivery engine and upstream stays dormant.
    if (params.moe_cache_size > 0) {
        const char * per_dev = getenv("MOE_EXPERT_CACHE_MIB");
        const char * total   = getenv("MOE_EXPERT_CACHE_MIB_TOTAL");
        const bool explicit_env = (per_dev != nullptr && per_dev[0] != '\0') ||
                                  (total   != nullptr && total[0]   != '\0');
        if (explicit_env) {
            LOG_INF("%s: an explicit delivery cache budget is set in the environment; --moe-cache-fit "
                    "keeps it and leaves the cache size unchanged\n", __func__);
        } else {
            LOG_INF("%s: --moe-cache-fit leaves the cache size to this delivery's automatic arena sizing; "
                    "upstream llama_moe_cache stays dormant\n", __func__);
        }
        params.moe_cache_size = 0;
    }
}

void common_fit_apply(common_params & params, llama_model_params & mparams, llama_context_params & cparams) {
    if (!params.fit_params) {
        return;
    }

    COM_TRC("%s", "fitting params to device memory ...\n");
    COM_TRC("%s", "(for bugs during this step try to reproduce them with -fit off, or provide --verbose logs if the bug only occurs with -fit on)\n");

    const common_draft_reserve draft_reserve = common_draft_reserve_derive(params);

    // the draft context is created from the same base params and follows the main context, fit both together
    const bool has_draft = params.speculative.has_aux() && params.speculative.has_dft();
    const bool spec_mtp  = params.speculative.has_mtp();

    common_params params_dft = common_base_params_to_speculative(params);

    auto mparams_dft = common_model_params_to_llama(params_dft);
    auto cparams_dft = common_context_params_to_llama(params_dft);
    if (spec_mtp) {
        cparams_dft.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
        cparams_dft.mtp_draft_vocab = params.speculative.draft.mtp_vocab;
    }
    cparams_dft.n_rs_seq = 0;
    cparams_dft.n_rs_seq_replay = 0; // the n-gram replay depth is the target's alone

    const common_mtp_vocab_subset_info mtp_subset = common_mtp_vocab_subset_for(params, nullptr);
    const common_fit_extra_model extra = {
        /*.paths_model    =*/ params_dft.model.get_paths(),
        /*.mparams        =*/ &mparams_dft,
        /*.cparams        =*/ &cparams_dft,
        /*.shares_model   =*/ !has_draft, // an MTP context runs on the weights of the main model
        /*.shares_compute =*/ params.speculative.draft.ctx_paired,
        /*.reserve_bytes  =*/ draft_reserve.ok ? draft_reserve.total : 0,   // used when measuring fails
        /*.subset_bytes   =*/ mtp_subset.total,
    };

    common_fit_params(params.model.get_paths(), &mparams, &cparams,
        params.tensor_split,
        params.tensor_buft_overrides.data(),
        params.fit_params_target.data(),
        params.fit_params_min_ctx,
        has_draft || spec_mtp ? &extra : nullptr,
        params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR);
}

common_init_result::common_init_result(common_params & params, bool model_only, bool preload_draft) :
    pimpl(new impl{}) {
    common_moe_cache_fit(params);

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    common_fit_apply(params, mparams, cparams);

    llama_model * model = common_model_load(params.model.get_paths(), mparams);
    if (model == NULL) {
        return;
    }

    pimpl->model.reset(model);
    if (model_only) {
        return;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // these decision models return a score for each token via the embeddings output
    // TODO: maybe improve this in the future
    const auto decision_type = common_get_decision_type(model);
    // minicpm-ocr-jev reads its class scores from the pooled output, the pooling type is the one of the GGUF
    if (decision_type == COMMON_DECISION_TYPE_LAYA || decision_type == COMMON_DECISION_TYPE_KEV || decision_type == COMMON_DECISION_TYPE_CLEF ||
        decision_type == COMMON_DECISION_TYPE_CLEF_OMNI ||
        decision_type == COMMON_DECISION_TYPE_LFM2_D1_OMNI || decision_type == COMMON_DECISION_TYPE_VLLM_DECISION2 ||
        decision_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV) {
        const auto pooling_type = decision_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV ? LLAMA_POOLING_TYPE_UNSPECIFIED : LLAMA_POOLING_TYPE_NONE;

        params.embedding    = true;
        params.pooling_type = pooling_type;

        cparams.embeddings            = true;
        cparams.pooling_type          = pooling_type;
        cparams.n_outputs_max         = cparams.n_batch;
        cparams.n_outputs_max_per_seq = 1;

        LOG_INF("%s", "decision model reads the embeddings output, enabling embedding mode\n");
    }

    // 0 is n_batch
    if ((decision_type == COMMON_DECISION_TYPE_LFM3_D1 || decision_type == COMMON_DECISION_TYPE_LFM3_D1_OMNI) && cparams.n_outputs_max != 0) {
        cparams.n_outputs_max = std::max(cparams.n_outputs_max, (uint32_t) COMMON_DECISION_LFM3_D1_MAX_OUTPUTS);
    }

    if (llama_model_classifier_free_guidance(model)) {
        params.kv_unified   = true;
        cparams.kv_unified  = true;
        cparams.n_seq_max  *= 2;
    }

    // embeddings need the whole batch in one ubatch, so n_batch must not be larger than n_ubatch
    // (server.cpp does this check for --embedding, but before the model is loaded)
    if (cparams.embeddings && cparams.n_batch > cparams.n_ubatch) {
        LOG_WRN("embeddings enabled: setting n_batch = n_ubatch = %u\n", cparams.n_ubatch);
        cparams.n_batch = cparams.n_ubatch;
        params.n_batch  = params.n_ubatch;
    }

    // load and optionally apply lora adapters
    for (auto & la : params.lora_adapters) {
        llama_adapter_lora_ptr lora;
        lora.reset(llama_adapter_lora_init(model, la.path.c_str()));
        if (lora == nullptr) {
            COM_ERR("failed to load lora adapter '%s'\n", la.path.c_str());
            return;
        }

        char buf[1024];
        la.ptr = lora.get();
        llama_adapter_meta_val_str(la.ptr, "adapter.lora.task_name", buf, sizeof(buf));
        la.task_name = buf;
        llama_adapter_meta_val_str(la.ptr, "adapter.lora.prompt_prefix", buf, sizeof(buf));
        la.prompt_prefix = buf;
        pimpl->lora.emplace_back(std::move(lora)); // copy to list of loaded adapters
    }

    // updates params.sampling
    // TODO: fix naming
    common_init_sampler_from_model(model, params.sampling);

    if (params.sampling.ignore_eos && llama_vocab_eos(vocab) == LLAMA_TOKEN_NULL) {
        COM_WRN("%s", "vocab does not have an EOS token, ignoring --ignore-eos\n");
        params.sampling.ignore_eos = false;
    }

    // initialize once
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
        if (llama_vocab_is_eog(vocab, i)) {
            COM_TRC("added %s logit bias = %f\n", common_token_to_piece(vocab, i).c_str(), -INFINITY);
            params.sampling.logit_bias_eog.push_back({i, -INFINITY});
        }
    }

    if (params.sampling.ignore_eos) {
        // add EOG biases to the active set of logit biases
        params.sampling.logit_bias.insert(
                params.sampling.logit_bias.end(),
                params.sampling.logit_bias_eog.begin(), params.sampling.logit_bias_eog.end());
    }

    // init the backend samplers as part of the context creation
    pimpl->samplers.resize(cparams.n_seq_max);
    pimpl->samplers_seq_config.resize(cparams.n_seq_max);

    for (int i = 0; i < (int) cparams.n_seq_max; ++i) {
        pimpl->samplers[i].reset(common_sampler_init(model, params.sampling));
        pimpl->samplers_seq_config[i] = { i, common_sampler_get(pimpl->samplers[i].get()) };
    }

    if (params.sampling.backend_sampling) {
        cparams.samplers   = pimpl->samplers_seq_config.data();
        cparams.n_samplers = pimpl->samplers_seq_config.size();
    }

    // MoE expert cache early auto-sizing (wip/moe-cache-autosize): decide BEFORE the context exists, so
    // that (a) the decision precedes every graph -- flipping `g_enabled` after graphs have been planned
    // makes the MTP draft and the target plan different kernels -- and (b) the projected arena reflects
    // the VRAM the WEIGHTS left free.  Called after the context instead, it would see only the headroom
    // left after the KV cache, the compute buffers and the slab, and would decline the cache on every
    // default run.  Subtract an estimate of the auxiliary (MTP draft) context's own memory so the
    // projection is realistic; MOE_EXPERT_CACHE_AUX_RESERVE_MIB overrides it.
    //
    // wip/slab-transient-absorption (step 1): that estimate is now DERIVED from the draft's own GGUF
    // (weights + KV(n_ctx) + a measured compute tier + slack; see `draft-reserve.h`) instead of being the
    // flat `LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT`.  The constant is exactly the FIELD draft's footprint
    // (2 647 weights + ~430 KV + 512 compute), so it was ~400 MiB short for the same draft at a longer
    // context, which is the config that then ran with a thinner outside cushion than the headroom says.
    // A draft we cannot estimate from its metadata (or a shared/embedded MTP head, whose weights are the
    // target's) keeps the constant.
    {
        // r125 (issue #216): the draft reserve is the input to the MoE expert-cache / movable-boundary
        // slab preflight, and `llama_model_moe_cache_preflight()` is a no-op for a model with no
        // host-resident experts (a dense model, i.e. no `-ncmoe` / `-cmoe`).  Computing and PRINTING it
        // anyway made a dense model's VRAM failure read as a slab/arena problem in issue #216, where the
        // "keeping the flat 3584 MiB draft reserve" line was the first thing the report pointed at.  Gate
        // the whole block on the host-expert map: with no arena to sit beside, there is no reserve.
        const bool has_host_experts = llama_model_moe_host_expert_dev_count(model) > 0;
        const bool has_aux = has_host_experts &&
                (params.speculative.has_dft() || params.speculative.has_mtp());
        const common_draft_reserve draft_reserve = common_draft_reserve_derive(params);
        size_t aux_bytes = 0;
        if (has_aux) {
            // wip/slab-transient-absorption (step 1/2): the reserve derived above (the same value `--fit`
            // uses as its fallback), or the flat default when it could not be derived.
            const char * e = getenv("MOE_EXPERT_CACHE_AUX_RESERVE_MIB");
            if (draft_reserve.ok) {
                // wip/slab-transient-absorption (step 4): the draft MODEL is now loaded BEFORE the target
                // context (below), so its weights are already resident when the slab is created and are
                // measured there from the free VRAM.  They must NOT be charged to the slab's reserve a
                // second time.  What still arrives AFTER the slab is the draft CONTEXT: its KV cache
                // (which follows the layer placement, so it can sit entirely on one device), the 512 MiB
                // narrow-2 compute region (mapped from the slab's VA spare) and the load/steady slack.
                // Charging the whole KV to each device is the safe, bounded direction: the field draft's
                // KV is 431 MiB total, so at most (n-1)/n of it is unused on a device.  (The old equal
                // `1/n` split assumed the weights and KV were shared evenly; a 1-layer draft is placed as
                // a whole layer on ONE device, which is what left device 1 ~510 MiB short.)
                const size_t context_bytes = draft_reserve.total > draft_reserve.weights
                                           ? draft_reserve.total - draft_reserve.weights
                                           : draft_reserve.total;
                if (e != nullptr) {
                    aux_bytes = (size_t) atoll(e) * 1024 * 1024;
                    LOG_INF("%s: MOE_EXPERT_CACHE_AUX_RESERVE_MIB=%.0f MiB overrides the derived draft "
                            "context reserve (it is the reserve the slab holds back, i.e. WITHOUT the draft "
                            "weights, which are loaded before the slab)\n",
                            __func__, (double) aux_bytes / 1048576.0);
                } else {
                    aux_bytes = context_bytes;
                    LOG_WRN("%s: slab draft reserve derived from %s: the speculative context needs %.0f MiB "
                            "(kv %.0f + compute %.0f + slack %.0f); its %.0f MiB of weights are loaded BEFORE "
                            "this slab and are measured from the free VRAM instead of reserved.  The slab's "
                            "reserve is headroom + this, so a bigger draft reserve means a SMALLER expert "
                            "arena (see the `-ncmoe` + MTP note in ENVIRONMENT.md).\n",
                            __func__,
                            draft_reserve.note.empty() ? "(unknown source)"
                                                       : draft_reserve.note.c_str(),
                            (double) aux_bytes / 1048576.0, (double) draft_reserve.kv / 1048576.0,
                            (double) draft_reserve.compute / 1048576.0, (double) draft_reserve.slack / 1048576.0,
                            (double) draft_reserve.weights / 1048576.0);
                }
            } else {
                aux_bytes = (size_t) LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT * 1024 * 1024;
                LOG_INF("%s: keeping the flat %d MiB draft reserve (%s)\n", __func__,
                        LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT,
                        draft_reserve.note.empty() ? "not derivable" : draft_reserve.note.c_str());
            }
        }
        const common_mtp_vocab_subset_info mtp_subset = common_mtp_vocab_subset_for(params, model);
        if (mtp_subset.per_device > 0) {
            aux_bytes += mtp_subset.per_device;
            LOG_INF("%s: the --spec-draft-mtp-vocab subset adds %.0f MiB per device (%.0f MiB total) to the "
                    "slab's draft reserve (it is allocated after the slab)\n",
                    __func__, (double) mtp_subset.per_device / 1048576.0,
                    (double) mtp_subset.total / 1048576.0);
        }
        llama_model_moe_cache_preflight(model, aux_bytes);
    }

    // wip/slab-transient-absorption (step 4): load the draft MODEL now, BEFORE the target context.  The
    // slab is created inside `llama_init_from_model` and sizes itself from the free VRAM it measures, so
    // with the draft's weights already resident their per-device (asymmetric) footprint is MEASURED rather
    // than predicted -- the term the equal-split reserve got wrong (a 1-layer draft lands as a whole layer
    // on one device: measured 1601.8 MiB vs 1091.8 MiB across two R9700s).  The draft CONTEXT still comes
    // after the target context, because it needs `ctx_other`.
    if (preload_draft && params.speculative.has_dft() && params.speculative.uses_dft()) {
        common_params params_dft = common_base_params_to_speculative(params);
        params_dft.load_progress_callback           = params.load_progress_callback;
        params_dft.load_progress_callback_user_data = params.load_progress_callback_user_data;
        pimpl->model_dft = common_speculative_load_model(params_dft);
        if (!pimpl->model_dft) {
            COM_ERR("failed to load draft model, '%s'\n", params.speculative.draft.mparams.path.c_str());
            return;
        }

        // A drafter that taps the target's intermediate layers (DFlash/DFlash2/DSpark/LiLiCorr/Eagle3, i.e. the
        // arches whose loader reads `<arch>.target_layers` into `target_layer_ids`) turns the extraction of those
        // layers' inputs on when it ATTACHES -- after this context and its warm-up.  Preset them now, so the first
        // graph reserve already sizes the compute buffers for them.  Measured on r405 (27B UD-Q4_K_M +
        // DFlash2-Q4_K_M, `--spec-type draft-dflash2`): without the preset the target's `ROCm0 compute buffer
        // size` is 107.84 MiB at load and 118.85 MiB after the first attach, i.e. a second `sched_reserve` at the
        // first decode.
        //
        // READ THE LOADED DRAFT MODEL, never a second parse of its file and never a list of speculative TYPES.
        // The drafter arch's own loader (src/models/dflash.cpp, eagle3.cpp) is the one place that knows the key,
        // and a type allow-list here is a second list to keep in sync: the one this replaced named DFLASH and
        // DSPARK only, so `--spec-type draft-dflash2`/`draft-lilicorr` attached (issue #400's `uses_dft()` half)
        // but silently took the re-allocating path, while the two types it DID name were exactly the ones that
        // already worked through the `draft-dflash` alias.  An arch without the key answers 0 layers.
        const uint32_t n_lids = llama_model_target_layer_ids_n(pimpl->model_dft.get());
        if (n_lids > 0) {
            llama_model_set_embeddings_layer_inp_preset(model, llama_model_target_layer_ids(pimpl->model_dft.get()), n_lids);
        }
    }


    // TODO #59/#96: bound the DRAFTLESS (n-gram) draft length by the MoE expert cache's verify band.
    //
    // `ngram-mod` (and the ngram-map family) draft as far as their n-gram match reaches -- 48..64 tokens by
    // default, `--spec-ngram-mod-n-max` verbatim -- and every one of those tokens is a row of the verify
    // batch.  The expert cache serves a routed `MUL_MAT_ID` from its arena only up to its decode/verify band
    // (`MOE_EXPERT_CACHE_MAX_TOK`: 16 tokens on RDNA4, 8 on RDNA3/NVIDIA); above it the op leaves the arena
    // and the routed experts are streamed from the pinned host master on EVERY verify step.  Measured on
    // 2x R9700 `-ncmoe 36` (Flash-Next IQ4_NL, `prompts/recall.txt`, `-n 2000`): 159.2 t/s with a 16-row
    // verify vs 55.0 t/s at 17 rows, and the README's `draft-mtp-adaptive,ngram-mod` recommendation
    // 73.9 -> 168.3 t/s with the clamp.  The MTP/draft family is already bounded to 15 (i.e. a 16-row
    // verify) by `LLAMA_SPEC_DRAFT_N_MAX_CLAMP` above.
    //
    // **The clamp is applied AFTER the context, on the arena's real state (TODO #96).**
    // `llama_model_moe_cache_band()` answers from `moe_cache_enabled()`, and the arena is only ARMED at
    // model load: the movable-boundary slab is created (or it declines) at the first compute-buffer
    // allocation, which is inside `llama_init_from_model` (its widest reserve), and a decline there calls
    // `moe_cache_disable_streaming()`.  Clamping on the model-load answer therefore clamped configs that
    // run the stock streaming path with NO arena -- exactly the class in the issue #214 report
    // (`the movable-boundary slab does NOT fit` + `moe_cache_disable_streaming`) -- and that cost the
    // copy-heavy win the wide draft gives off the arena (2x R9700 control: 67.6 wide vs 52.2 capped t/s).
    // A device-resident model, or one whose host experts are computed on the CPU, reports no band and is
    // never clamped either: there the wide draft is the win (144.7 -> 378.7 t/s measured on the same model
    // fully resident).  `LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0` keeps the uncapped draft (A/B and bisect only).
    // (TODO #117: a band is only reported for a model with HOST-RESIDENT experts, so a dense single-GPU or
    // `-sm layer` run answers 0 however `moe_cache_enabled()` happens to be set.)
    //
    // The deferral is free: nothing between here and the speculator's construction reads the draft length.
    // What must NOT be deferred is `cparams.n_rs_seq` (the rollback depth, from
    // `common_speculative::need_n_rs_seq()`): it is the correctness bound (the pending columns a partial
    // rollback can land in, n_rs_seq + 1 per-seq tokens).  The slab's narrow (decode/verify) reserve takes
    // the band-limited width instead (`llama_context::verify_batch_width()`), so a live arena still
    // reserves for the clamped draft rather than for the wide one.

    // The ngram-mod share of the rollback window (`need_n_rs_seq()` covers ngram-mod drafts up to 15) is only
    // worth its pending columns if ngram-mod drafts can be that short, and it must leave the ubatch wider than
    // n_rs_seq + 1 (`split_equal` keeps n_rs_seq + 1 tail tokens).  ngram-mod discards a draft shorter than
    // min(n_min, n_max); only the band clamp below lowers n_min (default 48), so without it every draft is longer
    // than any window and would take the server's checkpoint path anyway.  Cap the share here, before the context
    // is created; the model drafter's own n_max is never lowered.  The band read here is the model-load answer:
    // if the slab declines later the drafts stay wide and are checkpointed as before (a draft longer than
    // n_rs_seq is checkpointed whole).
    if (const uint32_t n_model = params.speculative.n_rs_seq_model(); cparams.n_rs_seq > n_model) {
        uint32_t n_b = cparams.n_batch;
        if (cparams.n_ctx > 0) {
            n_b = std::min(n_b, cparams.n_ctx); // as llama_context (causal attention)
        }
        const uint32_t n_ub = std::min(n_b, cparams.n_ubatch == 0 ? n_b : cparams.n_ubatch); // as llama_context
        uint32_t cap = n_ub > 2 ? n_ub - 2 : 0;
        const int moe_band = llama_model_moe_cache_band(model);
        int32_t ng_min = std::min(params.speculative.ngram_mod.n_min, params.speculative.ngram_mod.n_max);
        if (moe_band > 1) {
            cap = std::min(cap, (uint32_t) (moe_band - 1));
            const char * env = getenv("LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP"); // same switch as the clamp below
            if (env == nullptr || atoi(env) != 0) {
                ng_min = std::min(ng_min, moe_band - 1);
            }
        }
        const uint32_t want = std::min(cparams.n_rs_seq, cap);
        cparams.n_rs_seq = ng_min > (int32_t) want ? n_model : std::max(n_model, want);
        if (cparams.n_rs_seq > n_model) {
            LOG_INF("common_init_result: ngram-mod rollback window n_rs_seq %u -> %u (MoE verify band %d, ubatch %u; "
                    "LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0 restores %u)\n",
                    n_model, cparams.n_rs_seq, moe_band, n_ub, n_model);
        }
    }

    llama_context * lctx = llama_init_from_model(model, cparams);
    llama_model_set_embeddings_layer_inp_preset(model, nullptr, 0); // only this context: not an MTP draft context made later
    if (lctx == NULL) {
        COM_ERR("failed to create context with model '%s'\n", params.model.path.c_str());
        return;
    }

    pimpl->context.reset(lctx);

    // TODO #59/#96: the band the CONTEXT reports is the one this run will have -- 0 when the slab declined
    // or the arena was released to satisfy an allocation, so a no-arena config keeps its wide draft.
    if (const int moe_band = llama_model_moe_cache_band(model); moe_band > 1) {
        static const bool band_clamp_enabled = []() {
            const char * env = getenv("LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP");
            return env == nullptr || atoi(env) != 0;
        }();
        if (band_clamp_enabled) {
            common_speculative_clamp_ngram_n_max(&params.speculative, moe_band - 1);
        }
        // The draft-based speculators (MTP / MTP-adaptive / draft-simple / eagle3) are bounded to 15 rather
        // than to the band: that bound is a correctness one (the recurrent rollback snapshot set), and on
        // RDNA4 the band happens to be 16.  On a part whose band is narrower (8 on RDNA3) a deep draft is
        // the same performance trap, so say so once and leave the choice to the user.
        if (params.speculative.has_aux() && params.speculative.draft.n_max > moe_band - 1) {
            LOG_WRN("--spec-draft-n-max %d is wider than this device's MoE expert-cache verify band "
                    "(%d tokens, i.e. n_max <= %d): with host-resident experts served through the arena, a "
                    "deeper verify batch streams the routed experts from host memory on every step.\n",
                    params.speculative.draft.n_max, moe_band, moe_band - 1);
        }
    }

    set_process_priority(params.cpuparams.priority);

    pimpl->threadpools.init(lctx, params);
}

llama_model * common_init_result::model() {
    return pimpl->model.get();
}

llama_model * common_init_result::draft_model() {
    return pimpl->model_dft.get();
}

llama_model * common_init_result::take_draft_model() {
    return pimpl->model_dft.release();
}

llama_context * common_init_result::context() {
    return pimpl->context.get();
}

common_sampler * common_init_result::sampler(llama_seq_id seq_id) {
    if (seq_id < 0 || seq_id >= (int) pimpl->samplers.size()) {
        return nullptr;
    }
    return pimpl->samplers[seq_id].get();
}

void common_init_result::reset_samplers() {
    for (int i = 0; i < (int) pimpl->samplers.size(); ++i) {
        llama_sampler_reset(common_sampler_get(pimpl->samplers[i].get()));
    }
}

std::vector<llama_adapter_lora_ptr> & common_init_result::lora() {
    return pimpl->lora;
}

// only for warmup and probe decodes, fill zeros as dummy input
static void common_batch_set_zero_state(common_batch & batch, const llama_model * model, std::vector<float> & zeros) {
    zeros.assign(llama_model_n_embd_nextn(model), 0.0f);
    for (int32_t i = 0; i < batch.size(); ++i) {
        batch.set_embd_state(i, { zeros.data(), 1, zeros.size() });
    }
}

common_init_result_ptr common_init_from_params(common_params & params, bool model_only, bool preload_draft) {
    // A WINDOWED KV run gets the loader's anon+mlock staging path BY DEFAULT (wip/adaptive-kv-stream-comparison,
    // PROGRESS.md §S3.9).  The staged transport's win is measured AWAY under a non-mapped --load-mode: `-lm
    // dio`/`mlock`/`none` read 16.5 t/s where the mapped family reads 24.7 on the x16 box, and 9.4 against 14.3
    // on the 3-GPU box (the same 0.66 ratio), because the difference is the LOADER's host staging and nothing the
    // ring controls.  The loader is the only place it can be decided, and it has to be decided here: the request
    // is known from the parsed params, and the model is loaded below (the fit's `auto` decision comes later and
    // cannot reach the loader, which is why `auto` counts as a request).
    //
    // SCOPED TO A WINDOWED RUN ON PURPOSE.  With no window requested this sets nothing, so a non-windowed run
    // loads through exactly the path that ships today and the wider host-allocation policy stays where it belongs
    // (wip/host-memory-unification/).  An explicit LLAMA_LOAD_ANON_MLOCK=0/1 always wins in both directions.
    // The arm itself is Linux-only (anon mmap + mlock); off Linux a windowed run keeps the normal
    // staging path (issue #591).
#if defined(__linux__)
    if ((params.kv_resident_cells != 0 || !common_get_env("LLAMA_KV_RESIDENT_CELLS").empty()) &&
            common_get_env("LLAMA_LOAD_ANON_MLOCK").empty()) {
        common_set_env("LLAMA_LOAD_ANON_MLOCK", "1");
    }
#endif

    // --spec-draft-n-max is capped at 15 (a clamp, not an error).  There are two independent
    // bounds, and they have different severities:
    //
    // 1. correctness - recurrent rollback coverage.  A verify batch decodes n_max + 1 query rows
    //    and a partial accept rolls the recurrent (chunked-GDN) state back into that same batch.
    //    Since the replay port (TODO #401) the op keeps ONE state plus the pending columns of the
    //    last ubatch, so a rollback is bounded by n_rs_seq + 1 = n_max + 1 per-seq tokens and a
    //    batch outside 2..n_rs_seq + 1 is simply not a rollback target.  This bound is hard, which
    //    is why the clamp stays at 15.  (test-recurrent-state-depth, the deterministic rollback
    //    sweep, is green for n_rs_seq 1..15 on qwen35 / dsv4 / kimi-k3 / qwen4exp.)
    //
    //    The clamp is for the MODEL drafters only.  The n-gram drafters (ngram-v2 63, ngram-mod 64)
    //    are not clamped, and their long drafts roll back through the server's host checkpoint of
    //    the recurrent state whenever a draft is longer than n_rs_seq.  LLAMA_NGRAM_V2_REPLAY=1
    //    (opt-in, default off; port of rdna-lab D169, see common_ngram_replay_depth) asks for a
    //    separate, deeper replay rollback as long as the longest enabled n-gram draft, through
    //    `llama_context_params::n_rs_seq_replay`: the model drafter keeps its own depth (MTP 3,
    //    DFlash2 7, at most 15 here), the target's n_rs_seq becomes the n-gram depth, and a partial
    //    accept of a long n-gram draft is a device seq_rm.  Granted only for an arch that rolls back
    //    by replay, with -np 1 and n_ubatch >= depth + 2 (llama_context says why when it is not).
    //    Nothing in the replay op bounds the depth (the gdn kernels loop over the pending tokens; a
    //    keep ubatch, 2..n_rs_seq + 1 rows, always takes the sequential kernel); the decode-band
    //    fusions gated at 16 or 128 rows only fall back to the unfused nodes above that.  The deep
    //    sweep: LLAMA_TEST_RS_DEPTHS=63 test-recurrent-state-depth (see that test).
    //
    // 2. greedy purity - kernel-family switches at 8 rows.  A verify wider than 8 rows changes
    //    kernel family in more than one place: the HIP FA chooser switches from the tile kernel
    //    to the MMA/WMMA kernel above 8 query rows (ggml/src/ggml-cuda/fattn.cu, the Q->ne[1] > 8
    //    switch), and the matmuls switch from the MMVQ/MMVF families (ncols <= MMVQ_MAX_BATCH_SIZE
    //    = 8) to MMQ.  None of these families is bit-identical to the W=1 kernel, so a verify of
    //    more than 8 rows can disagree with a W=1 decode on a greedy near-tie (measured 2026-09-13:
    //    27B UD-Q4_K_XL, W=1..8 one logits hash and W=9..16 another, with FA disabled too, so it is
    //    not only the FA chooser).  This is a trade, not a correctness bound: depth 8..15 keeps the
    //    throughput win (measured 2026-09-13: 27B UD-Q4_K_XL recall n_max 15 = 116 t/s vs 71 at
    //    n_max 7) and only risks a near-tie flip, so it is allowed with a warning-level notice.
    //    qwen4exp also had its own QSA decode arm flip at W > 8 (dense below, sparse above) on top
    //    of these; the arm is now band-matched to the verify width (src/models/qwen4exp.cpp), so
    //    that larger dense-vs-sparse divergence is gone and only the kernel-family near-ties remain.
    //
    // The clamp lives here rather than in the argument parser so it runs once, after the final
    // verbosity is known, and before the model/context are created (both see the capped depth).
    // The notices are W level: llama-server's default INFO threshold shows them, while llama-cli's
    // default ERROR threshold hides them (-lv 2 to see them).  See GREEDY-PURITY.md 11 and 19.
    //
    // LLAMA_SPEC_DRAFT_N_MAX_CLAMP=0 opts out for experiments: the depth is then honoured as given
    // (with a warning).
    if (params.speculative.draft.n_max > 7) {
        static const bool clamp_enabled = []() {
            const char * env = getenv("LLAMA_SPEC_DRAFT_N_MAX_CLAMP");
            return env == nullptr || atoi(env) != 0;
        }();
        if (params.speculative.draft.n_max > 15) {
            if (clamp_enabled) {
                // WRN: the clamp is a notice, not a failure, and the run continues.  Visibility
                // note: llama-server's default INFO threshold shows it, while llama-cli's default
                // ERROR threshold hides it (-lv 2 to see it).
                LOG_WRN("--spec-draft-n-max %d exceeds the maximum of 15; clamping to 15 (a deeper "
                        "verify batch is no longer covered by the recurrent rollback snapshot set).  "
                        "Set LLAMA_SPEC_DRAFT_N_MAX_CLAMP=0 to keep %d if you accept that risk.\n",
                        params.speculative.draft.n_max, params.speculative.draft.n_max);
                params.speculative.draft.n_max = 15;
            } else {
                LOG_ERR("--spec-draft-n-max %d is above the supported maximum of 15 and "
                        "LLAMA_SPEC_DRAFT_N_MAX_CLAMP=0 is set: keeping it.  A verify batch deeper "
                        "than the recurrent snapshot set is not guaranteed to restore a correctly "
                        "decoded boundary which may lead to incoherent model output.\n",
                        params.speculative.draft.n_max);
            }
        }
        if (params.speculative.draft.n_max > 7) {
            // WRN: this is a trade, not a failure, and the run continues.  Reported as four
            // separate warnings so each line stays short and readable in a terminal.
            LOG_WRN("--spec-draft-n-max %d is above 7. While drafts this deep are supported, a verify batch of\n",
                    params.speculative.draft.n_max);
            LOG_WRN("%s", "more than 8 rows takes different flash-attention and matmul kernels. This means that\n");
            LOG_WRN("%s", "the speculative drafter's output may drift non-deterministically on occasion. The output\n");
            LOG_WRN("%s", "of the model still remains valid and coherent however.  Continuing...\n");
        }
    }

    // The SAME notice for the DRAFTLESS n-gram family (r283).  Its width is a width control with no clamp
    // into the pure band, and its default is already wide (ngram-mod 64, the ngram-map family 48), so a
    // user who only asked for `--spec-type ngram-mod` is in the relaxed band without ever choosing a depth:
    // warn, once, with the knob that narrows it.  The band is the VERIFY WIDTH (`n_max + 1` rows) and the
    // first width that leaves the decode kernel families is 9 (n_max 8), which is exactly why the draft
    // family's notice above fires at `> 7` too -- see GREEDY-PURITY.md 11, where the 8-row figure is a
    // measurement (W=1..8 one logits class, W=9..16 another), not a conservative rounding.
    {
        const int32_t ngram_n_max = common_speculative_ngram_n_max(&params.speculative);
        if (ngram_n_max > 7) {
            LOG_WRN("the n-gram speculator drafts up to %d tokens, so a verify batch is up to %d rows.  Above\n",
                    ngram_n_max, ngram_n_max + 1);
            LOG_WRN("%s", "8 rows the flash-attention and matmul kernels reduce in a different order than a\n");
            LOG_WRN("%s", "single-token decode, so the output may drift non-deterministically on a near-tie.  It\n");
            LOG_WRN("%s", "stays valid and coherent.  Narrow it to the guaranteed band with --spec-ngram-mod-n-max 7\n");
            LOG_WRN("%s", "(--spec-ngram-v2-n-max 7 for ngram-v2, or the ngram-map family's size_m) if you would rather\n");
            LOG_WRN("%s", "have the guarantee.\n");
        }
    }

    // A speculative verify batch carries `n_max` drafts plus the sampled token, and the tools hand that
    // batch to the target context as one `common_batch::get()` (-> `get_sub_batch()`), which is capped by
    // the context's logical batch size (`llama_n_batch`).  A smaller `-b` therefore aborted in the batch
    // add (`get_sub_batch: failed to add token ... at index N`) instead of decoding, and the abort came
    // from a server worker after the model had loaded -- a crash with no usable diagnostic.  Raise
    // `n_batch` to the smallest value that can carry one verify batch; the user's `-ub` is what bounds the
    // per-launch memory, so this is a logical-batch hint only and changes no allocation.  Same shape as the
    // n_max clamp above: a WRN and continue, never a failure.
    {
        const int32_t n_max_eff = common_speculative_n_max(&params.speculative);
        const int32_t n_verify  = n_max_eff > 0 ? n_max_eff + 1 : 0;
        if (n_verify > 1 && params.n_batch > 0 && params.n_batch < n_verify) {
            LOG_WRN("speculative decoding with --spec-draft-n-max %d needs a verify batch of %d tokens, "
                    "but -b/--batch-size is %d; raising n_batch to %d.  Set -b >= %d to silence this.\n",
                    n_max_eff, n_verify, params.n_batch, n_verify, n_verify);
            params.n_batch = n_verify;
        }
    }

    // A draft model (`-md`) is only useful to a speculative type that drafts with it.  With `--spec-type none`
    // -- or only model-free n-gram types -- the extra model used to be loaded, its context created and warmed
    // up regardless: wasted VRAM, and for an arch whose graph always needs the target's hidden state
    // (gemma4-assistant) that warm-up aborted the process on `ubatch->embd_state`, so a "plain baseline with
    // the drafter loaded" run was impossible.  The creation sites are gated on `has_aux()` / `uses_dft()`;
    // say so once, here.
    if (params.speculative.has_dft() && !params.speculative.uses_dft()) {
        LOG_WRN("%s: -md '%s' is set but no enabled speculative type drafts with a model; ignoring the draft "
                "model (enable one with --spec-type, e.g. --spec-type draft-mtp)\n", __func__,
                params.speculative.draft.mparams.path.c_str());
    }

    common_init_result_ptr res(new common_init_result(params, model_only, preload_draft));

    llama_model * model = res->model();
    if (model == NULL) {
        COM_ERR("failed to load model '%s'\n", params.model.path.c_str());
        return res;
    }

    if (model_only) {
        return res;
    }

    llama_context * lctx = res->context();
    if (lctx == NULL) {
        COM_ERR("failed to create context with model '%s'\n", params.model.path.c_str());
        return res;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (params.ctx_shift && !llama_memory_can_shift(llama_get_memory(lctx))) {
        COM_WRN("%s", "KV cache shifting is not supported for this context, disabling KV cache shifting\n");
        params.ctx_shift = false;
    }

    if (!params.control_vectors.empty()) {
        if (params.control_vector_layer_start <= 0) params.control_vector_layer_start = 1;
        if (params.control_vector_layer_end   <= 0) params.control_vector_layer_end   = llama_model_n_layer(model);

        const auto cvec = common_control_vector_load(params.control_vectors, llama_model_n_layer(model));
        if (cvec.n_embd == -1) {
            return res;
        }

        int err = llama_set_adapter_cvec(
                lctx,
                cvec.data.data(),
                cvec.data.size(),
                cvec.n_embd,
                params.control_vector_layer_start,
                params.control_vector_layer_end);
        if (err) {
            return res;
        }
    }

    if (llama_pooling_type(lctx) == LLAMA_POOLING_TYPE_RANK) {
        bool ok = true;

        if (llama_vocab_bos(vocab) == LLAMA_TOKEN_NULL) {
            COM_WRN("%s", "vocab does not have a  BOS token, reranking will not work\n");
            ok = false;
        }

        bool has_eos = llama_vocab_eos(vocab) != LLAMA_TOKEN_NULL;
        bool has_sep = llama_vocab_sep(vocab) != LLAMA_TOKEN_NULL;
        bool has_rerank_prompt = llama_model_chat_template(model, "rerank") != NULL;

        if (!has_eos && !has_sep && !has_rerank_prompt) {
            COM_WRN("%s", "vocab does not have an EOS token, SEP token, or rerank prompt. Reranking will not work\n");
            ok = false;
        } else if (!has_eos) {
            COM_WRN("%s", "vocab does not have an EOS token, using SEP token as fallback\n");
        }

        if (!ok) {
            return res;
        }
    }

    if (!params.lora_init_without_apply) {
        common_set_adapter_lora(lctx, params.lora_adapters);
    }

    if (params.warmup) {
        COM_TRC("%s", "warming up the model with an empty run - please wait ... (--no-warmup to disable)\n");

        std::vector<llama_token> tmp;
        llama_token bos = llama_vocab_bos(vocab);
        llama_token eos = llama_vocab_eos(vocab);

        // some models (e.g. T5) don't have a BOS token
        if (bos != LLAMA_TOKEN_NULL) {
            tmp.push_back(bos);
        }
        if (eos != LLAMA_TOKEN_NULL) {
            tmp.push_back(eos);
        }
        if (tmp.empty()) {
            tmp.push_back(0);
        }

        if (llama_model_has_encoder(model)) {
            common_batch batch = common_batch_get_one(lctx, tmp);
            llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get());
            llama_token decoder_start_token_id = llama_model_decoder_start_token(model);
            if (decoder_start_token_id == LLAMA_TOKEN_NULL) {
                decoder_start_token_id = bos;
            }
            tmp.clear();
            tmp.push_back(decoder_start_token_id);
        }
        if (llama_model_has_decoder(model)) {
            tmp.resize(std::min(tmp.size(), (size_t) params.n_batch));
            common_batch batch = common_batch_get_one(lctx, tmp);
            std::vector<float> zeros;
            common_batch_set_zero_state(batch, model, zeros);
            llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        }
        llama_memory_clear(llama_get_memory(lctx), true);
        llama_synchronize(lctx);
        llama_perf_context_reset(lctx);

        // reset samplers to reset RNG state after warmup to the seeded state
        res->reset_samplers();
    }

    return res;
}

common_init_result::~common_init_result() = default;

std::string common_get_model_endpoint() {
    std::string endpoint = common_get_env("MODEL_ENDPOINT");
    if (endpoint.empty()) {
        // the HF_ENDPOINT variable is respected for backward compatibility
        endpoint = common_get_env("HF_ENDPOINT");
    }
    if (endpoint.empty()) {
        return "https://huggingface.co/";
    }
    if (endpoint.back() != '/') {
        endpoint += '/';
    }
    return endpoint;
}

char * common_get_model_or_exit(int argc, char * argv[]) {
    if (argc > 1) {
        return argv[1];
    }

    char * path = getenv("LLAMACPP_TEST_MODELFILE");
    if (!path || strlen(path) == 0) {
        fprintf(stderr, "\033[33mWARNING: No model file provided. Skipping this test. Set LLAMACPP_TEST_MODELFILE=<gguf_model_path> to silence this warning and run this test.\n\033[0m");
        exit(EXIT_SUCCESS);
    }

    return path;
}

common_context_seq_rm_type common_context_can_seq_rm(llama_context * ctx) {
    auto * mem = llama_get_memory(ctx);
    if (mem == nullptr) {
        return COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    }

    if (llama_n_rs_seq(ctx) > 0) {
        COM_TRC("%s", "the context supports bounded partial sequence removal\n");
        return COMMON_CONTEXT_SEQ_RM_TYPE_RS;
    }

    common_context_seq_rm_type res = COMMON_CONTEXT_SEQ_RM_TYPE_PART;

    llama_memory_clear(mem, true);

    // eval 2 tokens to check if the context is compatible
    std::vector<llama_token> tmp;
    tmp.push_back(0);
    tmp.push_back(0);

    int ret;
    {
        common_batch batch = common_batch_get_one(ctx, tmp);
        std::vector<float> zeros;
        common_batch_set_zero_state(batch, llama_get_model(ctx), zeros);
        ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    }
    if (ret != 0) {
        COM_ERR("llama_process() failed: %d\n", ret);
        res = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
        goto done;
    }

    // try to remove the last tokens
    if (!llama_memory_seq_rm(mem, 0, 1, -1)) {
        COM_TRC("%s", "the context does not support partial sequence removal\n");
        res = COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        goto done;
    }

done:
    llama_memory_clear(mem, true);
    llama_synchronize(ctx);

    return res;
}

static void common_context_seq_rm(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    auto * mem = llama_get_memory(ctx);
    if (!llama_memory_seq_rm(mem, seq_id, p0, p1)) {
        GGML_ABORT("%s", string_format("failed to remove sequence %d with p0=%d, p1=%d\n", seq_id, p0, p1).c_str());
    }
}

static void common_context_seq_cp(llama_context * ctx, llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_cp(mem, seq_id_src, seq_id_dst, p0, p1);
}

static void common_context_seq_add(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_add(mem, seq_id, p0, p1, delta);
}

void common_memory::init(llama_context * ctx_tgt, llama_context * ctx_dft) {
    this->ctx_tgt = ctx_tgt;
    this->ctx_dft = ctx_dft;
}

void common_memory::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    common_context_seq_rm(ctx_tgt, seq_id, p0, p1);
    if (ctx_dft) {
        common_context_seq_rm(ctx_dft, seq_id, p0, p1);
    }
}

void common_memory::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) const {
    common_context_seq_cp(ctx_tgt, seq_id_src, seq_id_dst, p0, p1);
    if (ctx_dft) {
        common_context_seq_cp(ctx_dft, seq_id_src, seq_id_dst, p0, p1);
    }
}

bool common_memory::seq_park(llama_seq_id seq_id, bool park) const {
    llama_synchronize(ctx_tgt);
    return llama_memory_seq_park(llama_get_memory(ctx_tgt), seq_id, park);
}

bool common_memory::can_park() const {
    return llama_memory_can_park(llama_get_memory(ctx_tgt));
}

bool common_memory::seq_compact(llama_seq_id seq_id) const {
    if (!ctx_tgt) {
        return false;
    }
    llama_synchronize(ctx_tgt);
    return llama_memory_seq_compact(llama_get_memory(ctx_tgt), seq_id);
}

void common_memory::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) const {
    common_context_seq_add(ctx_tgt, seq_id, p0, p1, delta);
    if (ctx_dft) {
        common_context_seq_add(ctx_dft, seq_id, p0, p1, delta);
    }
}

void common_set_adapter_lora(struct llama_context * ctx, std::vector<common_adapter_lora_info> & lora) {
    std::vector<llama_adapter_lora *> loras;
    std::vector<float> scales;

    for (auto & la: lora) {
        loras.push_back(la.ptr);
        scales.push_back(la.scale);
    }

    llama_set_adapters_lora(ctx, loras.data(), loras.size(), scales.data());
}

// block 07 (r290): `--wmma-verify off|auto|N` -- the verify band's WMMA iu8 floor (0 = off, the default;
// -1 = `auto`, which the backend resolves PER TYPE from the measured crossover).  Applied to every device
// through the backend registry's own proc-address table: this is a kernel-family selector, so it
// must be in place before the model's launchers are chosen, and the registry lookup is how `common` reaches
// the RDNA4 CUDA backend without a CUDA symbol and without a new cross-backend interface member.  A backend
// that does not answer (anything but the RDNA4 CUDA backend) is left alone; with the floor at its default of
// 0 nothing is called at all, so the delivery's kernels -- and its byte-identical greedy contract, which this
// option breaks by design while it is on -- are untouched.
//
// Why here: `common_model_params_to_llama()` is the one funnel every tool (llama-cli, llama-server,
// llama-bench, llama-batched-bench, llama-perplexity, ...) passes through AFTER `llama_backend_init()` has
// registered the backends and BEFORE any model or context exists.  `common_init_from_params()` would not do:
// the bench tools load the model themselves and never call it.
static void common_apply_backend_options(const common_params & params) {
    if (params.wmma_verify == 0) {
        return;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        auto * set_floor = (void (*)(int)) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_cuda_mmvq_wmma_set_min_cols");
        if (set_floor != nullptr) {
            set_floor(params.wmma_verify);
        }
    }
}

struct llama_model_params common_model_params_to_llama(common_params & params) {
    auto mparams = llama_model_default_params();

    common_apply_backend_options(params);

    if (!params.devices.empty()) {
        mparams.devices = params.devices.data();
    }

    mparams.n_gpu_layers    = params.n_gpu_layers;
    mparams.main_gpu        = params.main_gpu;
    mparams.split_mode      = params.split_mode;
    mparams.load_mode       = params.load_mode;
    mparams.lazy_mode = params.lazy_mode;
    mparams.lazy_size_mib      = params.lazy_size_mib;
    mparams.lazy_threshold_mib = params.lazy_threshold_mib;
    mparams.host_experts_mode = params.host_experts_mode;
    // --limit-host-experts (-lme): the ONE knob for the non-swappable host-expert tier.  It is passed
    // through as a BUDGET; the loader resolves it into a per-tensor placement (and logs the decision and
    // the resulting tier once).  Nothing here touches the pool's own sizing: the pool is a different tier
    // (per-EXPERT residency in the mapping) with its own documented knobs.
    mparams.host_experts_limit_gib = params.host_experts_limit_gib;
    // `-ncmoe N` hosts the LAST N trunk layers (the tail placement, the default).
    // `LLAMA_HOST_EXPERTS_FROM_END=0` is the kill switch that restores the historical first-N placement.
    {
        const char * env = getenv("LLAMA_HOST_EXPERTS_FROM_END");
        const bool from_end = env == nullptr || atoi(env) != 0;
        mparams.n_cpu_moe_from_end = from_end ? params.n_cpu_moe : 0;
    }
    mparams.tensor_split    = params.tensor_split;
    mparams.check_tensors   = params.check_tensors;
    mparams.use_extra_bufts = !params.no_extra_bufts;
    mparams.no_host         = params.no_host;

    if (params.kv_overrides.empty()) {
        mparams.kv_overrides = NULL;
    } else {
        GGML_ASSERT(params.kv_overrides.back().key[0] == 0 && "KV overrides not terminated with empty key");
        mparams.kv_overrides = params.kv_overrides.data();
    }

    if (params.tensor_buft_overrides.empty()) {
        mparams.tensor_buft_overrides = NULL;
    } else {
        GGML_ASSERT(params.tensor_buft_overrides.back().pattern == nullptr && "Tensor buffer overrides not terminated with empty pattern");
        mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
    }

    mparams.progress_callback           = params.load_progress_callback;
    mparams.progress_callback_user_data = params.load_progress_callback_user_data;
    mparams.no_alloc                    = params.no_alloc;
    mparams.load_mtp                    = params.load_mtp || std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    mparams.load_mtp                    = params.load_mtp || params.speculative.has_mtp();

    return mparams;
}

struct llama_model * common_model_load(const std::vector<std::string> & paths, const struct llama_model_params & mparams) {
    if (paths.size() == 1) {
        return llama_model_load_from_file(paths[0].c_str(), mparams);
    }

    std::vector<const char *> c_paths;
    c_paths.reserve(paths.size());
    for (const auto & path : paths) {
        c_paths.push_back(path.c_str());
    }
    return llama_model_load_from_splits(c_paths.data(), c_paths.size(), mparams);
}

// LLAMA_NGRAM_V2_REPLAY=1 (opt-in, off by default; port of rdna-lab D169 v2.2/v2.4, f7013ff7 common/common.cpp
// 1577-1599): ask the target for a replay rollback as deep as the longest enabled n-gram draft (ngram-v2 63,
// ngram-mod 64, the ngram-map family's size_m), separate from the model drafter's depth (need_n_rs_seq(): MTP 3,
// DFlash2 7, clamped to 15).  A partial accept of a long n-gram draft is then a seq_rm that drops the rejected
// pending tokens on the device (the server's COMMON_CONTEXT_SEQ_RM_TYPE_RS path for drafts <= n_rs_seq) instead of
// a host checkpoint of the recurrent state saved before every draft and restored after a partial accept, with a
// second verify of the accepted part.  llama_context raises n_rs_seq to it only for an arch that rolls back by
// replay (qwen35 = Qwen3.8, qwen35moe, qwen4exp, the KDA family), one sequence, n_ubatch >= depth + 2; any other
// context ignores it and keeps the host checkpoint.
// -np 1 only (D169 section 13): with a second busy slot split_equal() can split a long verify across ubatches and
// the rollback reaches only the last one.  With -np > 1 nothing is asked and a notice says so.
static uint32_t common_ngram_replay_depth(const common_params & params) {
    static const bool on = [] {
        const char * env = getenv("LLAMA_NGRAM_V2_REPLAY");
        return env != nullptr && atoi(env) != 0;
    }();
    if (!on) {
        return 0;
    }
    const int32_t n_max = common_speculative_ngram_n_max(&params.speculative);
    if (n_max <= 0) {
        return 0;
    }
    static bool logged = false;
    if (params.n_parallel != 1) {
        if (!logged) {
            LOG_WRN("LLAMA_NGRAM_V2_REPLAY=1 ignored: the replay rollback of long n-gram drafts needs a single slot "
                    "(-np 1, here %d); long drafts keep the host checkpoint of the recurrent state\n", params.n_parallel);
            logged = true;
        }
        return 0;
    }
    if (!logged) {
        LOG_INF("LLAMA_NGRAM_V2_REPLAY=1: asking for a replay rollback of %d tokens for the n-gram drafts "
                "(model drafter depth %u; archs without replay ignore it)\n", n_max, params.speculative.n_rs_seq_model());
        logged = true;
    }
    return (uint32_t) n_max;
}

struct llama_context_params common_context_params_to_llama(const common_params & params) {
    auto cparams = llama_context_default_params();

    cparams.n_ctx             = params.n_ctx;
    cparams.n_seq_max         = params.n_parallel;
    cparams.n_rs_seq          = params.speculative.need_n_rs_seq();
    cparams.n_rs_seq_replay   = common_ngram_replay_depth(params);
    cparams.n_outputs_max     = std::max(params.n_outputs_max, 0);
    cparams.n_outputs_max_per_seq = std::max(params.n_outputs_max_per_seq, 0);
    cparams.n_batch           = params.n_batch;
    cparams.n_ubatch          = params.n_ubatch;
    cparams.n_threads         = params.cpuparams.n_threads;
    cparams.n_threads_batch   = params.cpuparams_batch.n_threads == -1 ?
                                params.cpuparams.n_threads : params.cpuparams_batch.n_threads;
    cparams.embeddings        = params.embedding;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.rope_freq_base    = params.rope_freq_base;
    cparams.rope_freq_scale   = params.rope_freq_scale;
    cparams.yarn_ext_factor   = params.yarn_ext_factor;
    cparams.yarn_attn_factor  = params.yarn_attn_factor;
    cparams.yarn_beta_fast    = params.yarn_beta_fast;
    cparams.yarn_beta_slow    = params.yarn_beta_slow;
    cparams.yarn_orig_ctx     = params.yarn_orig_ctx;
    cparams.pooling_type      = params.pooling_type;
    cparams.attention_type    = params.attention_type;
    cparams.flash_attn_type   = params.flash_attn_type;
    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;
    cparams.offload_kqv       = !params.no_kv_offload;
    cparams.no_perf           = params.no_perf;
    cparams.op_offload        = !params.no_op_offload;
    cparams.swa_full          = params.swa_full;
    cparams.kv_unified        = params.kv_unified;
    cparams.drop_compute_buffers = params.drop_compute_buffers;
    cparams.spec_draft_kv_window = params.speculative.draft.kv_window;
    cparams.kv_region_pool       = params.kv_region_pool;
    cparams.kv_resident_cells    = params.kv_resident_cells;

    // issue #238: a multimodal projector feeds 2-D (M-RoPE) positions into this context, and the packed KQ
    // mask must be part of the compute reserve for those.  Without a projector the context only ever sees
    // text positions, which are degenerate even on an M-RoPE model, so the much smaller derived layout is
    // reserved instead (the draft context clears this in common_base_params_to_speculative).
    cparams.pos_2d            = !params.mmproj.path.empty();

    cparams.type_k   = params.cache_type_k;
    cparams.type_v   = params.cache_type_v;
    cparams.type_act = params.act_type;

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;
    cparams.moe_cache_host_size = params.moe_cache_host_size;

    cparams.kv_offload_dir = params.kv_offload_dir.empty() ? nullptr : params.kv_offload_dir.c_str();

    return cparams;
}

//
// Threadpool utils
//

struct ggml_threadpool_params ggml_threadpool_params_from_cpu_params(const common_cpu_params & params) {
    struct ggml_threadpool_params tpp;

    ggml_threadpool_params_init(&tpp, params.n_threads); // setup the defaults

    if (params.mask_valid) {
        std::memcpy(&tpp.cpumask, &params.cpumask, GGML_MAX_N_THREADS);
    }

    tpp.prio       = params.priority;
    tpp.poll       = params.poll;
    tpp.strict_cpu = params.strict_cpu;

    return tpp;
}

common_threadpools::~common_threadpools() {
    if (!free_fn) {
        return;
    }
    free_fn(threadpool);
    free_fn(threadpool_batch);
}

void common_threadpools::init(llama_context * ctx, const common_params & params) {
    GGML_ASSERT(!threadpool);
    GGML_ASSERT(!threadpool_batch);

    COM_INF("llama threadpool init, n_threads = %d\n", (int) params.cpuparams.n_threads);

    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        COM_WRN("%s", "no CPU backend found\n");
        return;
    }
    auto * reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto * ggml_threadpool_new_fn = (decltype(ggml_threadpool_new) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
    free_fn = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");

    struct ggml_threadpool_params tpp_batch =
            ggml_threadpool_params_from_cpu_params(params.cpuparams_batch);
    struct ggml_threadpool_params tpp =
            ggml_threadpool_params_from_cpu_params(params.cpuparams);

    // each pool needs to match the respective n_threads exactly
    // see: https://github.com/ggml-org/llama.cpp/pull/27138#issuecomment-5332307332
    if (!ggml_threadpool_params_match(&tpp, &tpp_batch)) {
        threadpool_batch = ggml_threadpool_new_fn(&tpp_batch);
        if (!threadpool_batch) {
            COM_WRN("batch threadpool create failed : n_threads %d\n", tpp_batch.n_threads);
            return;
        }

        // start the non-batch threadpool in the paused state
        tpp.paused = true;
    }

    threadpool = ggml_threadpool_new_fn(&tpp);
    if (!threadpool) {
        COM_WRN("threadpool create failed : n_threads %d\n", tpp.n_threads);
        free_fn(threadpool_batch);
        threadpool_batch = nullptr;
        return;
    }

    llama_attach_threadpool(ctx, threadpool, threadpool_batch);
}

//
// Vocab utils
//

std::vector<llama_token> common_tokenize(
  const struct llama_context * ctx,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_tokenize(vocab, text, add_special, parse_special);
}

std::vector<llama_token> common_tokenize(
    const struct llama_vocab * vocab,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    // upper limit for the number of tokens
    int n_tokens = text.length() + 2 * add_special;
    std::vector<llama_token> result(n_tokens);
    n_tokens = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
    if (n_tokens == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Tokenization failed: input text too large, tokenization result exceeds int32_t limit");
    }
    if (n_tokens < 0) {
        result.resize(-n_tokens);
        int check = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
        GGML_ASSERT(check == -n_tokens);
    } else {
        result.resize(n_tokens);
    }
    return result;
}

std::vector<llama_token> common_tokenize(
    const struct llama_vocab * vocab,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special,
     const std::vector<std::pair<size_t, size_t>> & text_only) {
    return llama_tokenize_text_spans(vocab, text, add_special, parse_special, text_only);
}

std::string common_token_to_piece(const struct llama_context * ctx, llama_token token, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_token_to_piece(vocab, token, special);
}

std::string common_token_to_piece(const struct llama_vocab * vocab, llama_token token, bool special) {
    std::string piece;
    piece.resize(piece.capacity());  // using string internal cache, 15 bytes + '\n'
    const int n_chars = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
    if (n_chars < 0) {
        piece.resize(-n_chars);
        int check = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
        GGML_ASSERT(check == -n_chars);
    }
    else {
        piece.resize(n_chars);
    }

    return piece;
}

std::string common_detokenize(const struct llama_context * ctx, const std::vector<llama_token> & tokens, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_detokenize(vocab, tokens, special);
}

std::string common_detokenize(const struct llama_vocab * vocab, const std::vector<llama_token> & tokens, bool special) {
    std::string text;
    text.resize(std::max(text.capacity(), tokens.size()));
    int32_t n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
    if (n_chars == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Detokenization failed: output text too large, detokenization result exceeds int32_t limit");
    }
    if (n_chars < 0) {
        text.resize(-n_chars);
        n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
        GGML_ASSERT(n_chars <= (int32_t)text.size());  // whitespace trimming is performed after per-token detokenization
    }

    text.resize(n_chars);

    // NOTE: the original tokenizer decodes bytes after collecting the pieces.
    return text;
}

//
// Embedding utils
//

void common_embd_normalize(const float * inp, float * out, int n, int embd_norm) {
    double sum = 0.0;

    switch (embd_norm) {
        case -1: // no normalisation
            sum = 1.0;
            break;
        case 0: // max absolute
            for (int i = 0; i < n; i++) {
                if (sum < std::abs(inp[i])) {
                    sum = std::abs(inp[i]);
                }
            }
            sum /= 32760.0; // make an int16 range
            break;
        case 2: // euclidean
            for (int i = 0; i < n; i++) {
                sum += inp[i] * inp[i];
            }
            sum = std::sqrt(sum);
            break;
        default: // p-norm (euclidean is p-norm p=2)
            for (int i = 0; i < n; i++) {
                sum += std::pow(std::abs(inp[i]), embd_norm);
            }
            sum = std::pow(sum, 1.0 / embd_norm);
            break;
    }

    const float norm = sum > 0.0 ? 1.0 / sum : 0.0f;

    for (int i = 0; i < n; i++) {
        out[i] = inp[i] * norm;
    }
}

float common_embd_similarity_cos(const float * embd1, const float * embd2, int n){
    double sum  = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;

    for (int i = 0; i < n; i++) {
        sum  += embd1[i] * embd2[i];
        sum1 += embd1[i] * embd1[i];
        sum2 += embd2[i] * embd2[i];
    }

    // Handle the case where one or both vectors are zero vectors
    if (sum1 == 0.0 || sum2 == 0.0) {
        if (sum1 == 0.0 && sum2 == 0.0) {
            return 1.0f; // two zero vectors are similar
        }
        return 0.0f;
    }

    return sum / (sqrt(sum1) * sqrt(sum2));
}

//
// Control vector utils
//

static common_control_vector_data common_control_vector_load_one(const common_control_vector_load_info & load_info, int32_t n_layer) {
    common_control_vector_data result = { -1, {} };

    ggml_context * ctx = nullptr;
    struct gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ false,
        /* .ctx      = */ &ctx,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(load_info.fname.c_str(), meta_gguf_params);
    if (!ctx_gguf) {
        COM_ERR("failed to load control vector file from %s\n", load_info.fname.c_str());
        return result;
    }

    int32_t n_tensors = gguf_get_n_tensors(ctx_gguf);
    if (n_tensors == 0) {
        COM_WRN("no direction tensors found in %s\n", load_info.fname.c_str());
    }

    for (int i = 0; i < n_tensors; i++) {
        std::string name = gguf_get_tensor_name(ctx_gguf, i);

        int layer_idx = -1;

        // split on '.'
        size_t dotpos = name.find('.');
        if (dotpos != std::string::npos && name.substr(0, dotpos) == "direction") {
            try {
                layer_idx = std::stoi(name.substr(dotpos + 1));
            } catch (...) {
                layer_idx = -1;
            }
        }
        if (layer_idx < 0) {
            COM_ERR("invalid/unparsable direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (layer_idx == 0) {
            COM_ERR("invalid (zero) direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (layer_idx > n_layer) {
            COM_ERR("direction tensor layer index %d exceeds the model layer count %d in %s\n", layer_idx, n_layer, load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        struct ggml_tensor * tensor = ggml_get_tensor(ctx, name.c_str());
        if (tensor->type != GGML_TYPE_F32) {
            COM_ERR("invalid (non-F32) direction tensor type in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }
        if (ggml_n_dims(tensor) != 1) {
            COM_ERR("invalid (non-1D) direction tensor shape in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result.n_embd = ggml_nelements(tensor);
        } else if (ggml_nelements(tensor) != result.n_embd) {
            COM_ERR("direction tensor in %s does not match previous dimensions\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        // extend if necessary - do not store data for layer 0 (it's not used)
        result.data.resize(std::max(result.data.size(), (size_t) result.n_embd * layer_idx), 0.0f);

        const float * src = (const float *) tensor->data;
        float * dst = result.data.data() + (size_t) result.n_embd * (layer_idx - 1);  // layer 1 at [0]
        for (int j = 0; j < result.n_embd; j++) {
            dst[j] += src[j] * load_info.strength;  // allows multiple directions for same layer in same file
        }

    }

    if (result.n_embd == -1) {
        COM_WRN("skipping %s due to invalid direction tensors\n", load_info.fname.c_str());
        result.data.clear();
    }

    gguf_free(ctx_gguf);
    ggml_free(ctx);

    return result;
}

common_control_vector_data common_control_vector_load(const std::vector<common_control_vector_load_info> & load_infos, int32_t n_layer) {
    common_control_vector_data result = { -1, {} };

    for (const auto & info : load_infos) {
        auto cur = common_control_vector_load_one(info, n_layer);

        if (cur.n_embd == -1) {
            result.n_embd = -1;
            break;
        }
        if (result.n_embd != -1 && result.n_embd != cur.n_embd) {
            COM_ERR("control vectors in %s does not match previous dimensions\n", info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result = std::move(cur);
        } else {
            result.data.resize(std::max(result.data.size(), cur.data.size()), 0.0f);  // extend if necessary
            for (size_t i = 0; i < cur.data.size(); i++) {
                result.data[i] += cur.data[i];
            }
        }
    }

    if (result.n_embd == -1) {
        COM_ERR("%s", "no valid control vector files passed\n");
        result.data.clear();
    }

    return result;
}

ggml_opt_dataset_t common_opt_dataset_init(struct llama_context * ctx, const std::vector<llama_token> & tokens, int64_t stride) {
    const int64_t ne_datapoint = llama_n_ctx(ctx);
    const int64_t ndata        = (tokens.size() - ne_datapoint - 1) / stride;
    ggml_opt_dataset_t result = ggml_opt_dataset_init(
        GGML_TYPE_I32, GGML_TYPE_I32, ne_datapoint, ne_datapoint, ndata, /*ndata_shard =*/ 1);

    llama_token * data   = (llama_token *) ggml_opt_dataset_data(result)->data;
    llama_token * labels = (llama_token *) ggml_opt_dataset_labels(result)->data;

    for (int64_t idata = 0; idata < ndata; ++idata) {
        memcpy(data   + idata*ne_datapoint, tokens.data() + idata*stride + 0, ne_datapoint*sizeof(llama_token));
        memcpy(labels + idata*ne_datapoint, tokens.data() + idata*stride + 1, ne_datapoint*sizeof(llama_token));
    }

    return result;
}

ggml_opt_optimizer_params common_opt_lr_pars(void * userdata) {
    ggml_opt_optimizer_params result = ggml_opt_get_default_optimizer_params(nullptr);
    const lr_opt &            d      = *(lr_opt *) userdata;
    result.adamw.alpha = result.sgd.alpha = d.get_lr(d.epoch);
    result.sgd.wd = result.adamw.wd = d.wd;
    return result;
}

// TODO make all command line args case-insensitive
static inline bool eq_case_insensitive(char const* a, char const* b) {
    return !
#if defined(_MSC_VER)
        _stricmp
#else
        strcasecmp
#endif // defined(_MSC_VER)
        (a, b);
}

enum ggml_opt_optimizer_type common_opt_get_optimizer(const char * n) {
    if (eq_case_insensitive("adamw", n)) {
        return GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    }
    if (eq_case_insensitive("sgd", n)) {
        return GGML_OPT_OPTIMIZER_TYPE_SGD;
    }
    return GGML_OPT_OPTIMIZER_TYPE_COUNT;
}

// TODO simplify to use just log and exp
static float const k_log_2 = std::log(2.f);

void lr_opt::init() {
    if (lr_min > 0 && lr_min < lr0) {
        float nhalf = std::log(lr0 / lr_min) / k_log_2;
        float e     = epochs;
        if (decay_epochs > 0 && decay_epochs < e) {
            e = decay_epochs;
        } else {
            decay_epochs = e;
        }
        scale_epoch = nhalf / e;
    }
}

float lr_opt::get_lr(float epoch) const {
    float r = lr_min <= 0 ? lr0 :
        epoch >= decay_epochs ? lr_min :
        lr0 * std::pow(0.5f, epoch * scale_epoch);
    LOG_INF("epoch %.2g lr=%.2g\n", epoch, r);
    return r;
}

bool common_replay_last_token(struct llama_context * ctx, llama_token last_token, int32_t pos) {
    common_batch batch(ctx);
    batch.add(last_token, pos, 0, true);

    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("%s: failed to replay last token\n", __func__);
        return false;
    }
    return true;
}

common_batch::common_batch(llama_context * ctx) : batch(llama_batch_ext_init(ctx)) {
    const auto rope_type = llama_model_rope_type(llama_get_model(ctx));
    n_pos = rope_type == LLAMA_ROPE_TYPE_MROPE || rope_type == LLAMA_ROPE_TYPE_IMROPE ? GGML_MROPE_SECTIONS : 1;
}

void common_batch::clear() {
    tokens.clear();
}

int32_t common_batch::add(llama_token id, llama_pos pos, llama_seq_id seq_id, bool output) {
    tokens.push_back({ id, { pos, 0, 0, 0 }, seq_id, output, { nullptr, 0, 0 }, { nullptr, 0, 0 }, {} });
    return size() - 1;
}

int32_t common_batch::add(llama_token id, llama_pos pos, const std::vector<llama_seq_id> & seq_ids, bool output) {
    GGML_ASSERT(!seq_ids.empty());

    const int32_t idx = add(id, pos, seq_ids[0], output);
    for (size_t s = 1; s < seq_ids.size(); ++s) {
        add_seq(idx, seq_ids[s]);
    }
    return idx;
}

bool common_batch::add_seq(int32_t idx, llama_seq_id seq_id) {
    if (idx < 0 || idx >= size()) {
        return false;
    }
    tokens[idx].seq_ids_extra.push_back(seq_id);
    return true;
}

bool common_batch::set_output(int32_t idx, bool value) {
    if (idx < 0 || idx >= size()) {
        return false;
    }
    tokens[idx].output = value;
    return true;
}

bool common_batch::set_embd(int32_t idx, llama_embd embd) {
    if (idx < 0 || idx >= size() || tokens[idx].embd.data != nullptr || tokens[idx].source) {
        return false;
    }
    tokens[idx].embd = embd;
    return true;
}

bool common_batch::set_embd_state(int32_t idx, llama_embd state) {
    if (idx < 0 || idx >= size() || tokens[idx].state.data != nullptr) {
        return false;
    }
    tokens[idx].state = state;
    return true;
}

bool common_batch::set_embd_state_row(int32_t idx, int32_t row) {
    if (idx < 0 || idx >= size() || row < 0 || tokens[idx].state.data != nullptr || tokens[idx].state_row >= 0) {
        return false;
    }
    tokens[idx].state_row = row;
    return true;
}

int32_t common_batch::add_embd(llama_embd embd, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    token t = { LLAMA_TOKEN_NULL, { 0, 0, 0, 0 }, seq_id, output, embd, { nullptr, 0, 0 }, {} };
    for (int32_t j = 0; j < n_pos; ++j) {
        t.pos[j] = pos[j];
    }
    tokens.push_back(t);
    return size() - 1;
}

int32_t common_batch::add_embd(const embd_source & source, int32_t row, size_t width, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    const int32_t idx = add_embd({ nullptr, 1, width }, pos, seq_id, output);
    tokens[idx].source = &source;
    tokens[idx].source_row = row;
    return idx;
}

int32_t common_batch::add_embd_row(int32_t row, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    token t = { LLAMA_TOKEN_NULL, { 0, 0, 0, 0 }, seq_id, output, { nullptr, 0, 0 }, { nullptr, 0, 0 }, {} };
    t.embd_row = row;
    for (int32_t j = 0; j < n_pos; ++j) {
        t.pos[j] = pos[j];
    }
    tokens.push_back(t);
    return size() - 1;
}

llama_batch_ext * common_batch::get_sub_batch(int32_t off, int32_t n) {
    GGML_ASSERT(batch && "common_batch was not initialized with a context");
    GGML_ASSERT(off >= 0 && n >= 0 && off + n <= size());

    llama_batch_ext * res = batch.get();
    llama_batch_ext_clear(res);

    int32_t transferred = off;
    for (int32_t i = off; i < off + n; ++i) {
        const token & t = tokens[i];

        int32_t idx;
        if (t.id != LLAMA_TOKEN_NULL) {
            idx = llama_batch_ext_add_token(res, t.seq_id, t.id);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add token %d at index %d (error %d, n = %d)\n", __func__, t.id, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
            if (t.embd.data && !llama_batch_ext_set_embd_token(res, idx, t.embd)) {
                GGML_ABORT("%s: failed to set the embedding of token %d at index %d\n", __func__, t.id, i);
            }
        } else if (t.source) {
            idx = i - off;
            if (i >= transferred) {
                transferred = i + 1;
                while (transferred < off + n && tokens[transferred].source == t.source &&
                        tokens[transferred].seq_id == t.seq_id && tokens[transferred].source_row == t.source_row + (transferred - i)) {
                    ++transferred;
                }
                if (t.source->transfer(res, t.seq_id, t.source_row, transferred - i) != idx) {
                    throw std::runtime_error("failed to transfer embedding rows");
                }
            }
        } else if (t.embd_row >= 0) {
            idx = llama_batch_ext_add_embd_row(res, t.seq_id, t.embd_row);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add embd row %d at index %d (error %d, n = %d)\n", __func__, t.embd_row, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
        } else {
            idx = llama_batch_ext_add_embd(res, t.seq_id, t.embd);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add embedding at index %d (error %d, n = %d)\n", __func__, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
        }
        GGML_ASSERT(idx == i - off);

        for (const llama_seq_id seq_id : t.seq_ids_extra) {
            if (!llama_batch_ext_add_seq(res, idx, seq_id)) {
                GGML_ABORT("%s: failed to add seq %d to the entry at index %d\n", __func__, seq_id, i);
            }
        }
        if (t.output) {
            llama_batch_ext_set_output_logits(res, idx, true);
        }
        if (t.state.data) {
            llama_batch_ext_set_embd_state(res, idx, t.state); // contexts without a state input ignore it
        }
        if (t.state_row >= 0 && !llama_batch_ext_set_embd_state_row(res, idx, t.state_row)) {
            GGML_ABORT("%s: failed to set the state row of the entry at index %d\n", __func__, i);
        }
        if (t.span != 0 && !(llama_batch_ext_set_pool_span(res, idx, t.span) && llama_batch_ext_set_pool_span_type(res, t.span, (llama_pool_span_type) t.span_type))) {
            GGML_ABORT("%s: failed to set the span of the entry at index %d\n", __func__, i);
        }
        if (t.attn_scope != 0 && !llama_batch_ext_set_attn_scope(res, idx, t.attn_scope)) {
            GGML_ABORT("%s: failed to set the attention scope of the entry at index %d\n", __func__, i);
        }
    }

    return res;
}

common_batch common_batch_get_one(llama_context * ctx, const llama_token * tokens, int32_t n_tokens) {
    common_batch batch(ctx);

    auto mem = llama_get_memory(ctx);
    llama_pos pos = llama_memory_seq_pos_max(mem, 0) + 1; // -1 + 1 == 0 when the memory is empty

    for (int32_t i = 0; i < n_tokens; ++i) {
        const bool output = i == n_tokens - 1;
        batch.add(tokens[i], pos, 0, output);
        pos++;
    }

    return batch;
}

common_batch common_batch_get_one(llama_context * ctx, const llama_tokens & tokens) {
    return common_batch_get_one(ctx, tokens.data(), (int32_t) tokens.size());
}

bool common_prompt_batch_decode(
              struct llama_context * ctx,
                const llama_tokens & all_tokens,
                               int   n_new,
                               int & n_past,
                               int   n_batch,
                  std::string_view   state_path,
                              bool   save_state,
                const llama_token * lookahead,
                               int   n_lookahead) {
    if (n_new == 0) {
        return true;
    }
    const int offset = all_tokens.size() - n_new;

    if (save_state && n_new > 1) {
        const int n_tokens_before_last = n_new - 1;

        GGML_ASSERT(n_new <= n_batch);

        // Decode all but the last token so we can save the memory state before decoding the last token.
        // This is done so we can restore the session state later and replay the last token.
        // Memory implementations in recurrent/hybrid models don't support removing tokens from their
        // memory, so we can't just remove the last token from the memory and replay the last token which
        // is the reason for this logic.
        llama_tokens prefix_tokens(all_tokens.begin() + offset, all_tokens.begin() + offset + n_tokens_before_last);
        common_batch batch_prefix = common_batch_get_one(ctx, prefix_tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_prefix.get())) {
            COM_ERR("%s", "failed to eval\n");
            return false;
        }
        n_past += n_tokens_before_last;

        llama_state_save_file(ctx, state_path.data(), all_tokens.data(), all_tokens.size());
        COM_INF("saved session before last token to %s, n_new = %zu\n", state_path.data(), all_tokens.size());

        common_batch batch_last(ctx);
        batch_last.add(all_tokens.back(), n_past, 0, true);

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_last.get())) {
            COM_ERR("%s", "failed to eval last token\n");
            return false;
        }
        n_past++;
    } else {
        // PLE prefetch history must match what the KV-cache gather will read.
        // Positions come from the same source as common_batch_get_one(); the
        // all_tokens tail is only a valid contiguous history when its length
        // equals the next position (no context shift / session gap).
        const llama_pos p0 = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
        const bool history_aligned = (p0 == offset);
        std::vector<llama_pos> pos_cur((size_t) n_new);
        for (int i = 0; i < n_new; ++i) {
            pos_cur[(size_t) i] = p0 + i;
        }
        std::vector<llama_token> hist_cur;
        if (history_aligned && offset > 0) {
            const int h0 = std::max(0, offset - 16);
            hist_cur.assign(all_tokens.begin() + h0, all_tokens.begin() + offset);
        }
        // Current-chunk PLE prefetch with real history (normal priority so the
        // gather never waits behind the advisory next-chunk lookahead below).
        {
            llama_ple_prefetch req{};
            req.tokens       = all_tokens.data() + offset;
            req.pos          = pos_cur.data();
            req.seq_id       = 0;
            req.history      = hist_cur.empty() ? nullptr : hist_cur.data();
            req.n_history    = hist_cur.size();
            req.n_tokens     = (size_t) n_new;
            req.low_priority = false;
            llama_context_prefetch_ple(ctx, &req);
        }
        // next-chunk PLE read-ahead: predict the chunk after this one before
        // decoding this one, so its fetch hides behind this chunk's compute.
        if (lookahead != nullptr && n_lookahead > 0) {
            std::vector<llama_pos> pos_look((size_t) n_lookahead);
            for (int i = 0; i < n_lookahead; ++i) {
                pos_look[(size_t) i] = p0 + n_new + i;
            }
            std::vector<llama_token> hist_look;
            if (history_aligned) {
                const size_t h0 = all_tokens.size() > 16 ? all_tokens.size() - 16 : 0;
                hist_look.assign(all_tokens.begin() + (long) h0, all_tokens.end());
            }
            llama_ple_prefetch req{};
            req.tokens       = lookahead;
            req.pos          = pos_look.data();
            req.seq_id       = 0;
            req.history      = hist_look.empty() ? nullptr : hist_look.data();
            req.n_history    = hist_look.size();
            req.n_tokens     = (size_t) n_lookahead;
            req.low_priority = true;
            llama_context_prefetch_ple(ctx, &req);
        }
        llama_tokens new_tokens(all_tokens.begin() + offset, all_tokens.begin() + offset + n_new);
        common_batch batch = common_batch_get_one(ctx, new_tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            COM_ERR("%s", "failed to eval\n");
            return false;
        }
        n_past += n_new;
    }

    return true;
}

size_t common_prompt_checkpoint::size() const {
    return data_tgt.size() + data_dft.size() + data_spec.size();
}

bool common_prompt_checkpoint::empty() const {
    return data_tgt.empty();
}

void common_prompt_checkpoint::clear() {
    n_tokens = 0;

    pos_min = 0;
    pos_max = 0;

    data_tgt.clear();
    data_dft.clear();
    data_spec.clear();
}

void common_prompt_checkpoint::update_pos(
        int64_t n_tokens,
        llama_pos pos_min,
        llama_pos pos_max) {
    this->n_tokens = n_tokens;
    this->pos_min  = pos_min;
    this->pos_max  = pos_max;
}

void common_prompt_checkpoint::update_tgt(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    if (ctx == nullptr) {
        return;
    }

    const size_t ckpt_size = llama_state_seq_get_size_ext(ctx, seq_id, flags);

    data_tgt.resize(ckpt_size);

    const size_t n = llama_state_seq_get_data_ext(ctx, data_tgt.data(), ckpt_size, seq_id, flags);
    if (n != ckpt_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", ckpt_size, n);
    }
}

void common_prompt_checkpoint::update_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    if (ctx == nullptr) {
        return;
    }

    const size_t ckpt_size = llama_state_seq_get_size_ext(ctx, seq_id, flags);

    data_dft.resize(ckpt_size);

    const size_t n = llama_state_seq_get_data_ext(ctx, data_dft.data(), ckpt_size, seq_id, flags);
    if (n != ckpt_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", ckpt_size, n);
    }
}

bool common_prompt_checkpoint::load_tgt(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (ctx == nullptr) {
        return true;
    }

    if (data_tgt.empty()) {
        return true;
    }

    const size_t n = llama_state_seq_set_data_ext(ctx, data_tgt.data(), data_tgt.size(), seq_id, flags);
    return n == data_tgt.size();
}

bool common_prompt_checkpoint::load_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (ctx == nullptr) {
        return true;
    }

    if (data_dft.empty()) {
        return true;
    }

    const size_t n = llama_state_seq_set_data_ext(ctx, data_dft.data(), data_dft.size(), seq_id, flags);
    return n == data_dft.size();
}

void common_prompt_checkpoint::clear_tgt() {
    data_tgt.clear();
}

void common_prompt_checkpoint::clear_dft() {
    data_dft.clear();
    data_spec.clear();
}

#include "llama-model-loader.h"

#include "ggml-alloc.h"
#include "ggml.h"
#include "gguf.h"
#include "../ggml/src/ggml-host-alloc.h"
#include "llama-hparams.h"
#include "llama.h"
#include "llama-loader-convert.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <regex>
#include <unordered_set>
#include <thread>
#include <cerrno>

static const size_t kiB = 1024;
static const size_t MiB = 1024*kiB;
static const size_t GiB = 1024*MiB;

const char * llama_file_version_name(llama_fver version) {
    switch (version) {
        case GGUF_FILE_VERSION_V1: return "GGUF V1 (support until nov 2023)";
        case GGUF_FILE_VERSION_V2: return "GGUF V2";
        case GGUF_FILE_VERSION_V3: return "GGUF V3 (latest)";
    }

    return "unknown";
}

#define LLAMA_FTYPE_PREFIX "(guessed) "

const char * llama_ftype_name(llama_ftype ftype) {
    static constexpr size_t guessed_prefix_len = sizeof(LLAMA_FTYPE_PREFIX) - 1;
    const char * name;
    switch ((enum llama_ftype) (ftype & ~LLAMA_FTYPE_GUESSED)) {
        case LLAMA_FTYPE_ALL_F32:          name = LLAMA_FTYPE_PREFIX "all F32"; break;
        case LLAMA_FTYPE_MOSTLY_F16:       name = LLAMA_FTYPE_PREFIX "F16"; break;
        case LLAMA_FTYPE_MOSTLY_BF16:      name = LLAMA_FTYPE_PREFIX "BF16"; break;
        case LLAMA_FTYPE_MOSTLY_Q1_0:      name = LLAMA_FTYPE_PREFIX "Q1_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_0:      name = LLAMA_FTYPE_PREFIX "Q2_0"; break;
        case LLAMA_FTYPE_MOSTLY_F8_E4M3:   name = LLAMA_FTYPE_PREFIX "F8_E4M3"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_0:      name = LLAMA_FTYPE_PREFIX "Q4_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_1:      name = LLAMA_FTYPE_PREFIX "Q4_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_0:      name = LLAMA_FTYPE_PREFIX "Q5_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_1:      name = LLAMA_FTYPE_PREFIX "Q5_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q8_0:      name = LLAMA_FTYPE_PREFIX "Q8_0"; break;
        case LLAMA_FTYPE_MOSTLY_MXFP4_MOE: name = LLAMA_FTYPE_PREFIX "MXFP4 MoE"; break;
        case LLAMA_FTYPE_MOSTLY_NVFP4:     name = LLAMA_FTYPE_PREFIX "NVFP4"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K:      name = LLAMA_FTYPE_PREFIX "Q2_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K_S:    name = LLAMA_FTYPE_PREFIX "Q2_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_S:    name = LLAMA_FTYPE_PREFIX "Q3_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_M:    name = LLAMA_FTYPE_PREFIX "Q3_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_L:    name = LLAMA_FTYPE_PREFIX "Q3_K - Large"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_S:    name = LLAMA_FTYPE_PREFIX "Q4_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_M:    name = LLAMA_FTYPE_PREFIX "Q4_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_S:    name = LLAMA_FTYPE_PREFIX "Q5_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_M:    name = LLAMA_FTYPE_PREFIX "Q5_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q6_K:      name = LLAMA_FTYPE_PREFIX "Q6_K"; break;
        case LLAMA_FTYPE_MOSTLY_TQ1_0:     name = LLAMA_FTYPE_PREFIX "TQ1_0 - 1.69 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_TQ2_0:     name = LLAMA_FTYPE_PREFIX "TQ2_0 - 2.06 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_PTQ1_0:    name = LLAMA_FTYPE_PREFIX "PTQ1_0 - 1.75 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS:   name = LLAMA_FTYPE_PREFIX "IQ2_XXS - 2.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XS:    name = LLAMA_FTYPE_PREFIX "IQ2_XS - 2.3125 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_S:     name = LLAMA_FTYPE_PREFIX "IQ2_S - 2.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_M:     name = LLAMA_FTYPE_PREFIX "IQ2_M - 2.7 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XS:    name = LLAMA_FTYPE_PREFIX "IQ3_XS - 3.3 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS:   name = LLAMA_FTYPE_PREFIX "IQ3_XXS - 3.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_S:     name = LLAMA_FTYPE_PREFIX "IQ1_S - 1.5625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_M:     name = LLAMA_FTYPE_PREFIX "IQ1_M - 1.75 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_NL:    name = LLAMA_FTYPE_PREFIX "IQ4_NL - 4.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_XS:    name = LLAMA_FTYPE_PREFIX "IQ4_XS - 4.25 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_S:     name = LLAMA_FTYPE_PREFIX "IQ3_S - 3.4375 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_M:     name = LLAMA_FTYPE_PREFIX "IQ3_S mix - 3.66 bpw"; break;
        default:                           name = LLAMA_FTYPE_PREFIX "unknown, may not work"; break;
    }
    return (ftype & LLAMA_FTYPE_GUESSED) ? name : name + guessed_prefix_len;
}

#undef LLAMA_FTYPE_PREFIX

// return a list of splits for a given path
// for example, given "<name>-00002-of-00004.gguf", returns list of all 4 splits
static std::vector<std::string> llama_get_list_splits(const std::string & path, const int idx, const int n_split) {
    std::vector<std::string> paths;
    std::string split_prefix;
    std::vector<char> buf(path.size() + 1, 0);

    {
        int ret = llama_split_prefix(buf.data(), buf.size(), path.c_str(), idx, n_split);
        if (!ret) {
            throw std::runtime_error(format("invalid split file name: %s", path.c_str()));
        }
        split_prefix = std::string(buf.data(), ret);
    }

    if (split_prefix.empty()) {
        throw std::runtime_error(format("invalid split file: %s", path.c_str()));
    }

    for (int i = 0; i < n_split; ++i) {
        int ret = llama_split_path(buf.data(), buf.size(), split_prefix.c_str(), i, n_split);
        paths.push_back(std::string(buf.data(), ret));
    }

    return paths;
}

namespace GGUFMeta {
    template <typename T, gguf_type gt_, T (*gfun)(const gguf_context *, const int64_t)>
    struct GKV_Base_Type {
        static constexpr gguf_type gt = gt_;

        static T getter(const gguf_context * ctx, const int kid) {
            return gfun(ctx, kid);
        }
    };

    template<typename T> struct GKV_Base;

    template<> struct GKV_Base<bool        >: GKV_Base_Type<bool,         GGUF_TYPE_BOOL,    gguf_get_val_bool> {};
    template<> struct GKV_Base<uint8_t     >: GKV_Base_Type<uint8_t,      GGUF_TYPE_UINT8,   gguf_get_val_u8  > {};
    template<> struct GKV_Base<uint16_t    >: GKV_Base_Type<uint16_t,     GGUF_TYPE_UINT16,  gguf_get_val_u16 > {};
    template<> struct GKV_Base<uint32_t    >: GKV_Base_Type<uint32_t,     GGUF_TYPE_UINT32,  gguf_get_val_u32 > {};
    template<> struct GKV_Base<uint64_t    >: GKV_Base_Type<uint64_t,     GGUF_TYPE_UINT64,  gguf_get_val_u64 > {};
    template<> struct GKV_Base<int8_t      >: GKV_Base_Type<int8_t,       GGUF_TYPE_INT8,    gguf_get_val_i8  > {};
    template<> struct GKV_Base<int16_t     >: GKV_Base_Type<int16_t,      GGUF_TYPE_INT16,   gguf_get_val_i16 > {};
    template<> struct GKV_Base<int32_t     >: GKV_Base_Type<int32_t,      GGUF_TYPE_INT32,   gguf_get_val_i32 > {};
    template<> struct GKV_Base<int64_t     >: GKV_Base_Type<int64_t,      GGUF_TYPE_INT64,   gguf_get_val_i64 > {};
    template<> struct GKV_Base<float       >: GKV_Base_Type<float,        GGUF_TYPE_FLOAT32, gguf_get_val_f32 > {};
    template<> struct GKV_Base<double      >: GKV_Base_Type<double,       GGUF_TYPE_FLOAT64, gguf_get_val_f64 > {};
    template<> struct GKV_Base<const char *>: GKV_Base_Type<const char *, GGUF_TYPE_STRING,  gguf_get_val_str > {};

    template<> struct GKV_Base<std::string> {
        static constexpr gguf_type gt = GGUF_TYPE_STRING;

        static std::string getter(const gguf_context * ctx, const int kid) {
            return gguf_get_val_str(ctx, kid);
        }
    };

    struct ArrayInfo {
        const gguf_type gt;
        const size_t length;
        const void * data;
    };

    template<> struct GKV_Base<ArrayInfo> {
        public:
        static constexpr gguf_type gt = GGUF_TYPE_ARRAY;
        static ArrayInfo getter(const gguf_context *ctx, const int k) {
            const enum gguf_type arr_type = gguf_get_arr_type(ctx, k);
            return ArrayInfo {
                arr_type,
                gguf_get_arr_n(ctx, k),
                arr_type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(ctx, k),
            };
        }
    };

    template<typename T>
    class GKV : public GKV_Base<T> {
        GKV() = delete;

        public:
        static T get_kv(const gguf_context * ctx, const int k) {
            const enum gguf_type kt = gguf_get_kv_type(ctx, k);

            if (kt != GKV::gt) {
                throw std::runtime_error(format("key %s has wrong type %s but expected type %s",
                    gguf_get_key(ctx, k), gguf_type_name(kt), gguf_type_name(GKV::gt)));
            }
            return GKV::getter(ctx, k);
        }

        static const char * override_type_to_str(const llama_model_kv_override_type ty) {
            switch (ty) {
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:  return "bool";
                case LLAMA_KV_OVERRIDE_TYPE_INT:   return "int";
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT: return "float";
                case LLAMA_KV_OVERRIDE_TYPE_STR:   return "str";
            }
            return "unknown";
        }

        static bool validate_override(const llama_model_kv_override_type expected_type, const struct llama_model_kv_override * ovrd) {
            if (!ovrd) { return false; }
            if (ovrd->tag == expected_type) {
                LLAMA_LOG_INFO("%s: Using metadata override (%5s) '%s' = ",
                    __func__, override_type_to_str(ovrd->tag), ovrd->key);
                switch (ovrd->tag) {
                    case LLAMA_KV_OVERRIDE_TYPE_BOOL:  {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_bool ? "true" : "false");
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_INT:   {
                        LLAMA_LOG_INFO("%" PRId64 "\n", ovrd->val_i64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_FLOAT: {
                        LLAMA_LOG_INFO("%.6f\n", ovrd->val_f64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_STR: {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_str);
                    } break;
                    default:
                        // Shouldn't be possible to end up here, but just in case...
                        throw std::runtime_error(
                            format("Unsupported attempt to override %s type for metadata key %s\n",
                                override_type_to_str(ovrd->tag), ovrd->key));
                }
                return true;
            }
            LLAMA_LOG_WARN("%s: Warning: Bad metadata override type for key '%s', expected %s but got %s\n",
                __func__, ovrd->key, override_type_to_str(expected_type), override_type_to_str(ovrd->tag));
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, bool>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_BOOL, ovrd)) {
                target = ovrd->val_bool;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<!std::is_same<OT, bool>::value && std::is_integral<OT>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_INT, ovrd)) {
                target = ovrd->val_i64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_floating_point<OT>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_FLOAT, ovrd)) {
                target = ovrd->val_f64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, std::string>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_STR, ovrd)) {
                target = ovrd->val_str;
                return true;
            }
            return false;
        }

        static bool set(const gguf_context * ctx, const int k, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            if (try_override<T>(target, ovrd)) {
                return true;
            }
            if (k < 0) { return false; }
            target = get_kv(ctx, k);
            return true;
        }

        static bool set(const gguf_context * ctx, const char * key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, gguf_find_key(ctx, key), target, ovrd);
        }

        static bool set(const gguf_context * ctx, const std::string & key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, key.c_str(), target, ovrd);
        }
    };
}

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(const std::string & key, T & result, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);


        result = arr_info.length;
        return true;
    }

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(enum llm_kv kid, T & result, bool required) {
        return get_arr_n(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr_n(enum llm_kv kid, uint32_t & result, bool required);
    template std::enable_if<std::is_integral<uint32_t>::value, bool>::type
    llama_model_loader::get_arr_n<uint32_t>(const std::string & key, uint32_t & result, bool required);

    template<typename T>
    bool llama_model_loader::get_arr(const std::string & key, std::vector<T> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);
            result.clear();

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result.emplace_back(value);
            }
        } else {
            result.resize(arr_info.length);
            result.assign((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length);
        }

        return true;
    }

    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_BOOL:
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if (arr_info.length > N_MAX) {
            throw std::runtime_error(format("array length %u for key %s exceeds max %u", (uint32_t) arr_info.length, key.c_str(), (uint32_t) N_MAX));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result[i] = value;
            }
        } else {
            if (arr_info.gt == GGUF_TYPE_BOOL) {
                const int8_t * values = (const int8_t *) arr_info.data;
                std::transform(values, values + arr_info.length, result.begin(), [](int8_t x) {
                    return static_cast<T>(x != 0);
                });
            } else {
                std::copy((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length, result.begin());
            }
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_arr(enum llm_kv kid, T & result, bool required) {
        return get_arr(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr<float>(const std::string & key, std::vector<float> & result, bool required);

    template bool llama_model_loader::get_arr<std::vector<std::string>>(enum llm_kv kid, std::vector<std::string> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<int32_t, 512>>(enum llm_kv kid, std::array<int32_t, 512> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<float, 3>>(enum llm_kv kid, std::array<float, 3> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<int32_t>>(enum llm_kv kid, std::vector<int32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint32_t, LLAMA_MAX_LAYERS>>(enum llm_kv kid, std::array<uint32_t, LLAMA_MAX_LAYERS> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint32_t>>(enum llm_kv kid, std::vector<uint32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint64_t>>(enum llm_kv kid, std::vector<uint64_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_NGRAM> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_HEADS>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_HEADS> & result, bool required);

    template<typename T>
    bool llama_model_loader::get_key(const std::string & key, T & result, bool required) {
        auto it = kv_overrides.find(key);

        const struct llama_model_kv_override * override =
            it != kv_overrides.end() ? &it->second : nullptr;

        const bool found = GGUFMeta::GKV<T>::set(metadata, key, result, override);

        if (required && !found) {
            throw std::runtime_error(format("key not found in model: %s", key.c_str()));
        }

        return found;
    }

    template<typename T>
    bool llama_model_loader::get_key(enum llm_kv kid, T & result, bool required) {
        return get_key(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_key<bool>       (enum llm_kv kid, bool & result,        bool required);
    template bool llama_model_loader::get_key<float>      (enum llm_kv kid, float & result,       bool required);
    template bool llama_model_loader::get_key<uint32_t>   (enum llm_kv kid, uint32_t & result,    bool required);
    template bool llama_model_loader::get_key<int32_t>    (enum llm_kv kid, int32_t & result,     bool required);
    template bool llama_model_loader::get_key<std::string>(enum llm_kv kid, std::string & result, bool required);

    template<>
    bool llama_model_loader::get_key(enum llm_kv kid, enum llama_pooling_type & result, bool required) {
        uint32_t tmp;
        const bool found = get_key(kid, tmp, required);
        if (found) {
            if (tmp > LLAMA_POOLING_TYPE_RANK) {
                throw std::runtime_error(format("invalid pooling type %u for key %s", tmp, llm_kv(kid).c_str()));
            }
            result = (enum llama_pooling_type) tmp;
        } else {
            result = LLAMA_POOLING_TYPE_UNSPECIFIED;
        }
        return found;
    }

    // get array of n <= N_MAX elements, or a single element repeated n times
    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        if (n > N_MAX) {
            throw std::runtime_error(format("n > N_MAX: %u > %u for key %s", n, (uint32_t) N_MAX, key.c_str()));
        }

        if (gguf_get_kv_type(metadata, kid) == GGUF_TYPE_ARRAY) {
            struct GGUFMeta::ArrayInfo arr_info =
                GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);

            if (n != arr_info.length) {
                throw std::runtime_error(format("key %s has wrong array length; expected %u, got %u", key.c_str(), n, (uint32_t) arr_info.length));
            }

            return get_arr(key, result, required);
        }

        T value;

        bool ok = get_key(key, value, required);
        if (!ok) {
            return false;
        }

        for (uint32_t i = 0; i < n; i++) {
            result[i] = value;
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required) {
        return get_key_or_arr(llm_kv(kid), result, n, required);
    }

    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required) {
        const std::string key = llm_kv(kid);

        const int id = gguf_find_key(metadata, key.c_str());

        if (id < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        // throw and error if type is an array
        if (gguf_get_kv_type(metadata, id) == GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("expected scalar, found array for key: %s", key.c_str()));
            }
            return false;
        }

        return get_key(key, result, required);
    }

    // TODO: this is not very clever - figure out something better
    template bool llama_model_loader::get_key_or_arr<std::array<int,      4>>  (enum llm_kv kid, std::array<int,      4>   & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<uint32_t, 512>>(enum llm_kv kid, std::array<uint32_t, 512> & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<float,    512>>(enum llm_kv kid, std::array<float,    512> & result, uint32_t n, bool required);


// the scan of a GGUF for data that loaders never read (gguf_init_from_file_scan: non-zero bytes after the data section,
// non-zero padding, metadata carrying an encoded payload), the hiding places of the malicious GGUF models found on Hugging Face
// in November 2026; with llama_model_params::model_scan (--model-scan) a file with any of them fails to load
static void llama_model_scan_check(const gguf_context * ctx, const char * what) {
    const int64_t n = gguf_get_scan_findings(ctx);
    const std::string text = gguf_get_scan_report(ctx);
    const size_t eol = text.find('\n');
    const std::string summary  = eol == std::string::npos ? text : text.substr(0, eol);
    const std::string findings = eol == std::string::npos ? std::string() : text.substr(eol + 1);
    if (n == 0) {
        LLAMA_LOG_INFO("%s: model scan: %s: no hidden data (%s)\n", __func__, what, summary.c_str());
        return;
    }
    LLAMA_LOG_ERROR("%s: model scan: %s: %" PRId64 " finding(s) (%s):\n%s", __func__, what, n, summary.c_str(), findings.c_str());
    throw std::runtime_error(format("model scan: %s holds data that loaders never read, a known way to hide a payload in a "
        "model file:\n%sif you trust this file, --no-model-scan (LLAMA_ARG_MODEL_SCAN=0) loads it anyway", what, findings.c_str()));
}

llama_model_loader::llama_model_loader(
        struct gguf_context * meta,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits,
        FILE * file,
        llama_load_mode load_mode,
        llama_host_experts_mode host_experts_mode,
        int64_t host_experts_limit_gib,
        bool check_tensors,
        bool scan_files,
        bool no_alloc,
        bool load_mtp,
        bool allow_nextn_cpu_offload,
        int  n_cpu_moe_from_end,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p)
        : metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud) {
    int trace = 0;
    if (const char * e = getenv("LLAMA_TRACE")) {
        trace = atoi(e);
    }

    if (param_overrides_p != nullptr) {
        for (const struct llama_model_kv_override * p = param_overrides_p; p->key[0] != 0; p++) {
            kv_overrides.insert({std::string(p->key), *p});
        }
    }

    tensor_buft_overrides = param_tensor_buft_overrides_p;
    this->allow_nextn_cpu_offload = allow_nextn_cpu_offload;
    this->n_cpu_moe_from_end      = n_cpu_moe_from_end;

    // rdna-boosts: BUFFERED keeps a MAPPED master (a pool-backed host master needs the mapping to live in) and
    // only changes how a host read is served -- one buffered `pread` per expert instead of a demand fault per
    // 4 KiB page.  It is the combination that used to be unrepresentable.
    this->use_mmap      = load_mode == LLAMA_LOAD_MODE_MMAP || load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK ||
                          load_mode == LLAMA_LOAD_MODE_AUTO || load_mode == LLAMA_LOAD_MODE_BUFFERED;
    this->use_direct_io = load_mode == LLAMA_LOAD_MODE_DIRECT_IO;
    this->load_mode     = load_mode;
    this->lazy.loader_use_mmap = this->use_mmap;
    this->lazy.loader_no_alloc = no_alloc;
    this->lazy.loader_load_mode = load_mode;
    // rdna-boosts: tell the host cache which READ TRANSPORT to use for a host-resident weight.  `--load-mode`
    // is the operator's caching decision, so it IS this decision:
    //     mmap / mmap+mlock / none / mlock -> the mapping (a plain memcpy out of the page cache, or out of a
    //                                        fully resident master)
    //     buffered                         -> a buffered `pread` per expert (the mapping's fault storm is
    //                                        what collapses under memory pressure)
    //     dio                              -> O_DIRECT all the way down
    //     auto                             -> ADAPTIVE: start optimistically on the mapping and let the
    //                                        runtime monitor fall down the ladder (stall detection + a
    //                                        probe-fill A/B) if the page cache stops holding the set
    // The three explicit arms LOCK the transport; `auto` is the only adaptive one.  `--load-mode` is the ONLY
    // thing that decides this: the load mode IS the on-demand read mode, so a separate pool-transport override
    // was a second spelling of the same choice and has been removed.  A library consumer that never runs this
    // call keeps the historical heuristic.
    {
        int transport = 0;   // POOL_TR_MAP: the mapping
        if (load_mode == LLAMA_LOAD_MODE_DIRECT_IO) {
            transport = 2;   // POOL_TR_DIO
        } else if (load_mode == LLAMA_LOAD_MODE_BUFFERED) {
            transport = 1;   // POOL_TR_FILE
        } else if (load_mode == LLAMA_LOAD_MODE_NONE) {
            // `none` is upstream's "no special loading mode", which IS a plain buffered read: its tensors go
            // through `file->read_raw()` into page-cache-backed memory.  The pool mirrors exactly that, so the
            // tier's fill transport matches the load the operator chose -- and it is the arm r232 measured best
            // at a sub-complement budget (the coalesced buffered read, 821-875 t/s against 631-663 for O_DIRECT
            // at `-lme 12`).
            transport = 1;   // POOL_TR_FILE
        } else if (load_mode == LLAMA_LOAD_MODE_AUTO) {
            transport = 3;   // ADAPTIVE
        }
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_moe_cache_set_host_fill_mode(ggml_backend_dev_get(i), transport);
        }
    }

    // Host-resident expert weights are pinned by default (`ROCm_Host`): the GPU reads the host master in
    // place, which a pageable `CPU_Mapped` master cannot do without XNACK (issue #116).  The pageable
    // `--host-experts mmap` mode and the legacy `LLAMA_MMAP_HOST_EXPERTS=0` were removed for RDNA.
    this->host_experts_mode = host_experts_mode == LLAMA_HOST_EXPERTS_MODE_MMAP ? LLAMA_HOST_EXPERTS_MODE_PINNED : host_experts_mode;
    this->host_experts_limit_gib = host_experts_limit_gib;
    llama_host_experts_mode_apply(host_experts_mode, __func__);
    if (this->host_experts_mode == LLAMA_HOST_EXPERTS_MODE_POOL && !this->use_mmap) {
        // The pool-backed master is a MODEL MAPPING: without mmap there is no mapping to place the tensors in,
        // so the full pinned master has to stay (a pageable full copy would be no better than pinned, and the
        // pool would still read the GGUF).
        LLAMA_LOG_WARN("%s: --host-experts pool without mmap (--load-mode none/dio): the full pinned host "
                       "expert master is kept, because the pool-backed master is the read-only model mapping.  "
                       "Use the default mmap load mode (or MOE_HOST_POOL_DIO=1 with mmap) to drop it.\n", __func__);
    }

    if (!fname.empty()) {
        // Load the main GGUF
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(scan_files ? gguf_init_from_file_scan(fname.c_str(), params) : gguf_init_from_file(fname.c_str(), params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from %s", __func__, fname.c_str()));
        }
        if (scan_files) {
            llama_model_scan_check(metadata, fname.c_str());
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
        contexts.emplace_back(ctx);

        // Save tensors data offset of the main file.
        // For subsidiary files, `meta` tensor data offset must not be used,
        // so we build a unified tensors index for weights.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
        auto paths = splits;
        uint16_t n_split = 0;
        size_t n_backbone = 1;
        const std::string kv_split_no = llm_kv(LLM_KV_SPLIT_NO);
        get_key(llm_kv(LLM_KV_SPLIT_COUNT), n_split, false);

        if (n_split > 1) {
            uint16_t idx = 0;
            get_key(kv_split_no, idx);
            if (idx != 0) {
                throw std::runtime_error(format("illegal split file idx: %d (file: %s), model must be loaded with the first split", idx, fname.c_str()));
            }

            std::vector<char> prefix(fname.size() + 1, 0);
            if (paths.empty() || llama_split_prefix(prefix.data(), prefix.size(), fname.c_str(), idx, n_split)) {
                auto backbone = llama_get_list_splits(fname, idx, n_split);
                auto file_name = [](const std::string & path) {
                    return path.substr(path.find_last_of("/\\") + 1);
                };
                std::vector<std::string> extras;
                for (const auto & path : paths) {
                    auto it = std::find_if(backbone.begin(), backbone.end(), [&](const std::string & b) {
                        return file_name(b) == file_name(path);
                    });
                    if (it != backbone.end()) {
                        *it = path; // given path wins, splits can be in different dirs
                    } else {
                        extras.push_back(path);
                    }
                }
                paths = std::move(backbone);
                paths.insert(paths.end(), extras.begin(), extras.end());
            } else if (paths.size() != n_split) {
                throw std::runtime_error(format("invalid split count, given: %zu splits, but expected %d", paths.size(), n_split));
            }
            n_backbone = n_split;
        } else if (paths.empty()) {
            paths.push_back(fname);
        }

        if (paths.size() > UINT16_MAX) {
            throw std::runtime_error("too many model files");
        }
        const bool has_extras = paths.size() > n_backbone;

        // special case for PLE-only GGUFs: no need to follow the exact split numbering (allow flexibility)
        // ref: https://github.com/ggml-org/llama.cpp/pull/31185
        auto is_ple_only = [](const gguf_context * ctx) {
            return gguf_get_n_tensors(ctx) == 1 && std::strcmp(gguf_get_tensor_name(ctx, 0), "per_layer_token_embd.weight") == 0;
        };
        bool skip_shard_order_validation = false;
        for (size_t idx = n_backbone; idx < paths.size(); idx++) {
            struct gguf_init_params probe_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ nullptr,
            };
            gguf_context_ptr probe { gguf_init_from_file(paths[idx].c_str(), probe_params) };
            skip_shard_order_validation |= probe && is_ple_only(probe.get());
        }

        size_t n_skipped = 0;
        size_t n_backbone_files = 1;
        int n_backbone_tensors = gguf_get_n_tensors(metadata);
        for (size_t idx = 1; idx < paths.size(); idx++) {
            const char * fname_split = paths[idx].c_str();
            if (skip_shard_order_validation && idx < n_backbone) {
                FILE * f = ggml_fopen(fname_split, "rb");
                if (f == nullptr) {
                    LLAMA_LOG_INFO("%s: GGUF split %s not found, assuming it only holds the per-layer embedding table\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                fclose(f);
            }
            ctx = nullptr; // still owned by contexts, not set by gguf on failure
            struct gguf_init_params split_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ &ctx,
            };
            gguf_context_ptr ctx_gguf { scan_files ? gguf_init_from_file_scan(fname_split, split_params) : gguf_init_from_file(fname_split, split_params) };
            ggml_context_ptr ctx_ptr(ctx);
            if (!ctx_gguf) {
                throw std::runtime_error(format("%s: failed to load GGUF split from %s", __func__, fname_split));
            }
            if (scan_files) {
                llama_model_scan_check(ctx_gguf.get(), fname_split);
            }

            bool allow_override_tensor = false;
            if (idx < n_backbone) {
                const int kid = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str());
                if (kid < 0) {
                    throw std::runtime_error(format("missing key %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_UINT16) {
                    throw std::runtime_error(format("invalid type for %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                const uint16_t idx_gguf = gguf_get_val_u16(ctx_gguf.get(), kid);
                if (idx_gguf != idx) {
                    throw std::runtime_error(format("invalid split file idx: %d (file: %s), expected %zu", idx_gguf, fname_split, idx));
                }
                if (skip_shard_order_validation && is_ple_only(ctx_gguf.get())) {
                    LLAMA_LOG_INFO("%s: skipping GGUF split %s, per-layer embedding table given separately\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                n_backbone_tensors += gguf_get_n_tensors(ctx_gguf.get());
            } else {
                // an external PLE table replaces the one in the model, if any
                allow_override_tensor = is_ple_only(ctx_gguf.get());
                const bool numbered = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_COUNT).c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str()) >= 0;
                LLAMA_LOG_INFO("%s: appended extra GGUF shard %s%s\n", __func__, fname_split,
                    numbered ? " (declared split numbering ignored)" : "");
            }

            files.emplace_back(new llama_file(fname_split, "rb", use_direct_io));
            contexts.emplace_back(std::move(ctx_ptr));
            if (idx < n_backbone) {
                n_backbone_files = files.size();
            }

            // skipped splits are not in files, so idx != file index
            const uint16_t file_idx = files.size() - 1;
            for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
                const std::string tensor_name = cur->name;
                auto it = weights_map.find(tensor_name);
                if (it != weights_map.end()) {
                    // only override tensors of the model, not of another extra shard
                    if (!allow_override_tensor || it->second.idx >= n_backbone_files) {
                        throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
                    }
                    LLAMA_LOG_INFO("%s: tensor '%s' overridden by %s\n", __func__, tensor_name.c_str(), fname_split);
                    n_elements -= ggml_nelements(it->second.tensor);
                    n_bytes    -= ggml_nbytes(it->second.tensor);
                    weights_map.erase(it);
                }
                n_elements += ggml_nelements(cur);
                n_bytes    += ggml_nbytes(cur);
                weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), file_idx, ctx_gguf.get(), cur));
            }
        }

        if (n_skipped > 0) {
            // the external table can only replace one tensor of the numbered set
            int declared_tensors = 0;
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors);
            if (n_skipped != 1 || n_backbone_tensors + 1 != declared_tensors) {
                throw std::runtime_error(format("incomplete model: %zu split(s) skipped, %d of %d tensors found in the split files", n_skipped, n_backbone_tensors, declared_tensors));
            }
        }
        if (n_split > 1 || has_extras) {
            int declared_tensors = gguf_get_n_tensors(metadata);
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors, n_split > 1 && !has_extras);
            if (declared_tensors != (int) weights_map.size()) {
                if (n_split > 1 && !has_extras) {
                    throw std::runtime_error(format("corrupted model: %d tensors expected but %zu found", declared_tensors, weights_map.size()));
                }
                LLAMA_LOG_INFO("%s: using %zu registered tensors instead of %d declared tensors\n", __func__, weights_map.size(), declared_tensors);
            }
        }
        if (files.size() > 1) {
            LLAMA_LOG_INFO("%s: additional %zu GGUFs metadata loaded.\n", __func__, files.size() - 1);
        }
    } else if (file != nullptr) {
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(scan_files ? gguf_init_from_file_ptr_scan(file, params) : gguf_init_from_file_ptr(file, params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from file pointer", __func__));
        }
        if (scan_files) {
            llama_model_scan_check(metadata, "(file pointer)");
        }

        // mmap places tensors at their file offsets, so an embedded GGUF must be aligned in the file too
        const size_t tensor_align = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        if (use_mmap && gguf_get_data_offset(metadata) % tensor_align != 0) {
            throw std::runtime_error(format("%s: GGUF data section at file offset %zu is not %zu byte aligned, cannot mmap",
                __func__, gguf_get_data_offset(metadata), tensor_align));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(file));
        contexts.emplace_back(ctx);

        // Save tensors data offset info of the main file.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
    } else {
        // metadata given by the caller (llama_model_init_from_user): no file to check, the metadata rules still apply
        if (scan_files) {
            gguf_scan_metadata(metadata);
            llama_model_scan_check(metadata, "(metadata given by the caller)");
        }
        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));
    }

    n_kv      = gguf_get_n_kv(metadata);
    n_tensors = weights_map.size();

    fver = (enum llama_fver) gguf_get_version(metadata);

    LLAMA_LOG_INFO("%s: loaded meta data with %d key-value pairs and %d tensors from %s (version %s)\n",
            __func__, n_kv, n_tensors, fname.empty() ? "(file*)" : fname.c_str(), llama_file_version_name(fver));

    // determine file type based on the number of tensors for each quantization and print meta data
    // TODO: make optional
    {
        std::map<enum ggml_type, uint32_t> n_type;

        uint32_t n_type_max = 0;
        enum ggml_type type_max = GGML_TYPE_F32;

        for (const auto & it : weights_map) {
            const llama_tensor_weight & w = it.second;
            const ggml_tensor * tensor = w.tensor;

            enum ggml_type type = tensor->type;

            n_type[type]++;

            if (n_type_max < n_type[type]) {
                n_type_max = n_type[type];
                type_max   = type;
            }

            if (trace > 0) {
                const uint16_t sid = w.idx;
                LLAMA_LOG_INFO("%s: - tensor split %2d: %32s %-8s [ %s ] %8.2f MiB\n", __func__,
                        sid, ggml_get_name(tensor), ggml_type_name(type), llama_format_tensor_shape(tensor).c_str(),
                        ggml_nbytes(tensor)/1024.0f/1024.0f);
            }
        }

        switch (type_max) {
            case GGML_TYPE_F32:     ftype = LLAMA_FTYPE_ALL_F32;        break;
            case GGML_TYPE_F16:     ftype = LLAMA_FTYPE_MOSTLY_F16;     break;
            case GGML_TYPE_BF16:    ftype = LLAMA_FTYPE_MOSTLY_BF16;    break;
            case GGML_TYPE_Q4_0:    ftype = LLAMA_FTYPE_MOSTLY_Q4_0;    break;
            case GGML_TYPE_Q4_1:    ftype = LLAMA_FTYPE_MOSTLY_Q4_1;    break;
            case GGML_TYPE_Q5_0:    ftype = LLAMA_FTYPE_MOSTLY_Q5_0;    break;
            case GGML_TYPE_Q5_1:    ftype = LLAMA_FTYPE_MOSTLY_Q5_1;    break;
            case GGML_TYPE_Q8_0:    ftype = LLAMA_FTYPE_MOSTLY_Q8_0;    break;
            case GGML_TYPE_Q2_K:    ftype = LLAMA_FTYPE_MOSTLY_Q2_K;    break;
            case GGML_TYPE_Q3_K:    ftype = LLAMA_FTYPE_MOSTLY_Q3_K_M;  break;
            case GGML_TYPE_Q4_K:    ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;  break;
            case GGML_TYPE_Q5_K:    ftype = LLAMA_FTYPE_MOSTLY_Q5_K_M;  break;
            case GGML_TYPE_Q6_K:    ftype = LLAMA_FTYPE_MOSTLY_Q6_K;    break;
            case GGML_TYPE_TQ1_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ1_0;   break;
            case GGML_TYPE_TQ2_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ2_0;   break;
            case GGML_TYPE_PTQ1_0:  ftype = LLAMA_FTYPE_MOSTLY_PTQ1_0;  break;
            case GGML_TYPE_IQ2_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ2_XXS; break;
            case GGML_TYPE_IQ2_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_XS;  break;
            case GGML_TYPE_IQ2_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ2_S;   break;
            case GGML_TYPE_IQ3_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ3_XXS; break;
            case GGML_TYPE_IQ1_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_S;   break;
            case GGML_TYPE_IQ1_M:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_M;   break;
            case GGML_TYPE_IQ4_NL:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_NL;  break;
            case GGML_TYPE_IQ4_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_XS;  break;
            case GGML_TYPE_IQ3_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ3_S;   break;
            case GGML_TYPE_NVFP4:   ftype = LLAMA_FTYPE_MOSTLY_NVFP4;   break;
            case GGML_TYPE_Q1_0:    ftype = LLAMA_FTYPE_MOSTLY_Q1_0;    break;
            case GGML_TYPE_Q2_0:    ftype = LLAMA_FTYPE_MOSTLY_Q2_0;    break;
            case GGML_TYPE_F8_E4M3: ftype = LLAMA_FTYPE_MOSTLY_F8_E4M3; break;
            default:
                {
                    LLAMA_LOG_WARN("%s: unknown type %s\n", __func__, ggml_type_name(type_max));
                    ftype = LLAMA_FTYPE_ALL_F32;
                } break;
        }

        // this is a way to mark that we have "guessed" the file type
        ftype = (llama_ftype) (ftype | LLAMA_FTYPE_GUESSED);

        {
            uint32_t ftype_val = 0;
            if (get_key(LLM_KV_GENERAL_FILE_TYPE, ftype_val, false)) {
                ftype = (llama_ftype) ftype_val;
            }
        }

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n", __func__);

        for (int i = 0; i < n_kv; i++) {
            const char * name           = gguf_get_key(metadata, i);
            const enum gguf_type type   = gguf_get_kv_type(metadata, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(metadata, i)), gguf_get_arr_n(metadata, i))
                : gguf_type_name(type);

            const size_t MAX_VALUE_LEN = 40;
            std::string value          = gguf_kv_to_str(metadata, i, MAX_VALUE_LEN);
            if (value.size() > MAX_VALUE_LEN) {
                value = format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str());
            }
            replace_all(value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), value.c_str());
        }

        // print type counts
        for (auto & kv : n_type) {
            if (kv.second == 0) {
                continue;
            }

            LLAMA_LOG_INFO("%s: - type %4s: %4d tensors\n", __func__, ggml_type_name(kv.first), kv.second);
        }
    }

    if (this->use_mmap && !llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not supported on this platform\n", __func__);
        this->use_mmap = false;
    }
    this->lazy.loader_use_mmap = this->use_mmap;

    this->check_tensors = check_tensors;
    this->no_alloc = no_alloc;
    this->load_mtp = load_mtp;
}

std::string llama_model_loader::get_arch_name() const {
    return arch_name;
}

enum llm_arch llama_model_loader::get_arch() const {
    return llm_kv.arch;
}

const llama_model_loader::llama_tensor_weight * llama_model_loader::get_weight(const char * name) const {
    auto pos = weights_map.find(name);
    if (pos != weights_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

const llama_model_loader::llama_tensor_weight & llama_model_loader::require_weight(const char * name) const {
    const llama_tensor_weight * weight = get_weight(name);
    if (!weight) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
    }
    return *weight;
}

struct ggml_tensor * llama_model_loader::get_tensor_meta(const char * name) const {
    const auto * weight = get_weight(name);
    if (!weight) {
        return nullptr;
    }
    return weight->tensor;
}

struct ggml_tensor * llama_model_loader::require_tensor_meta(const std::string & name) const {
    struct ggml_tensor * tensor = get_tensor_meta(name.c_str());
    if (!tensor) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }
    return tensor;
}

const struct ggml_tensor * llama_model_loader::check_tensor_dims(
        const std::string & name,
        const std::vector<int64_t> & ne,
        bool required,
        bool allow_reshape) const {
    const struct ggml_tensor * cur = get_tensor_meta(name.c_str());

    if (cur == NULL) {
        if (!required) {
            return NULL;
        }
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }

    bool is_ok = true;

    if (allow_reshape) {
        // check total number of elements only
        const int64_t ncur = ggml_nelements(cur);
        int64_t nexp = 1;
        for (size_t i = 0; i < ne.size(); ++i) {
            nexp *= ne[i];
        }
        if (ncur != nexp) {
            is_ok = false;
        }
    } else {
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            if ((i < ne.size() && ne[i] != cur->ne[i]) || (i >= ne.size() && cur->ne[i] != 1)) {
                is_ok = false;
                break;
            }
        }
    }

    if (!is_ok) {
        throw std::runtime_error(
                format("%s: tensor '%s' has wrong shape; expected %s, got %s",
                    __func__, name.c_str(),
                    llama_format_tensor_shape(ne).c_str(),
                    llama_format_tensor_shape(cur).c_str()));
    }

    return cur;
}

// checks if the weight tensor can be used with the specified buffer type and device
static bool weight_buft_supported(const llama_hparams & hparams, ggml_tensor * w, const ggml_tensor * scale_meta, ggml_op op, ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev) {
    GGML_ASSERT(w != nullptr);

    if (op == GGML_OP_NONE) {
        return true;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (!ctx_ptr) {
        throw std::runtime_error(format("failed to create ggml context"));
    }
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * op_tensor = nullptr;

    switch (op) {
        case GGML_OP_GET_ROWS:
            {
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_get_rows(ctx, w, b);
            } break;
        case GGML_OP_SET_ROWS:
            {
                // w holds the row indices (e.g. d2t)
                ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                op_tensor = ggml_set_rows(ctx, a, b, w);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], 512, w->ne[2], w->ne[3]);
                ggml_tensor * s = scale_meta ? ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, scale_meta->ne) : nullptr;
                op_tensor = ggml_mul_mat_ext(ctx, w, b, s, nullptr);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                // Used for either MoE expert routing or embedded adapter routing
                const int n_ids_used = hparams.router_layer >= 0 ? 1 : hparams.n_expert_used_max();
                GGML_ASSERT(n_ids_used > 0);
                ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_ids_used, 512);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids_used, 512);
                ggml_tensor * s = scale_meta ? ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, scale_meta->ne) : nullptr;
                op_tensor = ggml_mul_mat_id_ext(ctx, w, b, ids, s, nullptr);
            } break;
        case GGML_OP_ADD:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_add(ctx, a, w);
            } break;
        case GGML_OP_ADD_ID:
            {
                const int n_expert_used = hparams.n_expert_used_max();
                GGML_ASSERT(n_expert_used > 0);
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_expert_used, 512);
                ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_used, 512);
                op_tensor = ggml_add_id(ctx, a, w, c);
            } break;
        case GGML_OP_MUL:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_mul(ctx, a, w);
            } break;
        case GGML_OP_DIV:
            {
                ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, w->ne[0]);
                op_tensor = ggml_div(ctx, a, w);
            } break;
        case GGML_OP_ROPE:
            {
                const int n_embd_head = hparams.n_embd_head_v();
                const int n_head = hparams.n_head();
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd_head, n_head, 512);
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_rope_ext(
                    ctx, a, b, w,
                    0, 0, 0, 0, 0,
                    0, 0, 0, 0
                );

            } break;
        case GGML_OP_SSM_CONV:
            {
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * conv_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0] - 1 + n_seq_tokens, w->ne[1], n_seqs);
                op_tensor = ggml_ssm_conv(ctx, conv_x, w);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                // w is ssm_a, which is used to distinguish Mamba-1 and Mamba-2
                const int64_t d_state      = w->ne[0] == 1 ? hparams.ssm_d_state : w->ne[0];
                const int64_t n_head       = w->ne[1];
                const int64_t head_dim     = hparams.ssm_d_inner / n_head;
                const int64_t n_group      = hparams.ssm_n_group ? hparams.ssm_n_group : 1;
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, head_dim, n_head, n_seqs);
                ggml_tensor * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * dt  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * B   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * C   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                op_tensor = ggml_ssm_scan(ctx, s, x, dt, w, B, C, ids, /*K=*/1);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                // FIXME
                const int64_t S = 123;
                const int64_t H = 123;
                const int64_t n_tokens = 123;
                const int64_t n_seqs = 123;
                ggml_tensor  * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * tf = w;
                ggml_tensor  * td = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, n_seqs, S, H);
                op_tensor = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, state);
            } break;
        case GGML_OP_IM2COL:
            {
                const int n_embd_inp = hparams.n_embd_inp();
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd_inp, w->ne[1], 1, 1);
                op_tensor = ggml_im2col(ctx, w, b, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
            } break;
        case GGML_OP_SCALE:
            {
                op_tensor = ggml_scale(ctx, w, 1.0f);
            } break;
        default:
            GGML_ABORT("%s: missing test for op %s for tensor %s", __func__, ggml_op_name(op), w->name);
    }

    // create a temporary dummy buffer for the weight so that supports_op can check the buffer type
    GGML_ASSERT(w->buffer == nullptr);
    w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);
    ggml_backend_buffer_free(w->buffer);
    w->buffer = nullptr;

    return op_supported;
}

// find the first buffer type in the list that can use the tensor
static ggml_backend_buffer_type_t select_weight_buft(const llama_hparams & hparams, ggml_tensor * tensor, const ggml_tensor * scale_meta, ggml_op op, const buft_list_t * buft_list) {
    GGML_ASSERT(!buft_list->empty());
    for (const auto & cur : *buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (weight_buft_supported(hparams, tensor, scale_meta, op, cur_buft, cur_dev)) {
            return cur_buft;
        }
    }

    return nullptr;
}

ggml_backend_buffer_type_t llama_model_loader::lazy_read::buft() {
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        throw std::runtime_error("no CPU backend found");
    }
    return ggml_backend_dev_buffer_type(cpu_dev);
}

static int lazy_io_threads_default() {
    const unsigned hw = std::thread::hardware_concurrency();
    return (int) std::max(4u, std::min(16u, hw ? hw : 4u));
}

static const char * lazy_reader_status_name(llama_lazy_reader::init_status st) {
    switch (st) {
        case llama_lazy_reader::init_status::ok:               return "ok";
        case llama_lazy_reader::init_status::invalid_config:   return "invalid config";
        case llama_lazy_reader::init_status::cap_headroom:     return "cap declined (host headroom)";
        case llama_lazy_reader::init_status::cap_too_small:    return "cap declined (too small for one row + index/scratch)";
        case llama_lazy_reader::init_status::open_failed:      return "transport open failure";
        case llama_lazy_reader::init_status::alloc_failed:     return "allocation failure";
    }
    return "unknown";
}

size_t llama_model_loader::lazy_read::resolve_cap(const ggml_tensor * t, const std::string & name) const {
    if (cap_resolved) {
        return resolved_pool_bytes;
    }
    cap_resolved = true;
    resolved_pool_bytes = 0;
    cap_declined_headroom = false;
    cap_declined_too_small = false;
    if (t == nullptr || size_bytes == 0) {
        return 0;
    }
    const int64_t row_nelems = t->ne[0];
    const uint64_t n_rows = (uint64_t) t->ne[1];
    const int64_t blck = (int64_t) ggml_blck_size(t->type);
    if (row_nelems <= 0 || n_rows == 0 || blck <= 0 || row_nelems % blck != 0) {
        cap_declined_too_small = true;
        return 0;
    }
    const size_t row_bytes = ggml_row_size(t->type, row_nelems);
    llama_lazy_reader::config cfg{};
    cfg.path = "";
    cfg.data_offs = 0;
    cfg.row_bytes = row_bytes;
    cfg.n_rows = n_rows;
    cfg.type = t->type;
    cfg.row_nelems = row_nelems;
    cfg.budget = size_bytes;
    cfg.n_threads = lazy_io_threads_default();
    cfg.tr = llama_lazy_reader::transport::buffered;
    const llama_lazy_reader::budget_plan plan = llama_lazy_reader::plan_budget(cfg);
    if (plan.headroom_declined) {
        cap_declined_headroom = true;
        LLAMA_LOG_WARN("%s: --lazy-size %zu MiB DECLINED for %s: exceeds 90%% of available host memory; "
                "falling back to unbounded manager\n", __func__, size_bytes / (1024 * 1024), name.c_str());
        return 0;
    }
    if (plan.too_small_declined || !plan.accepted) {
        cap_declined_too_small = true;
        LLAMA_LOG_WARN("%s: --lazy-size %zu MiB DECLINED for %s: cannot hold one %zu-byte row plus index/scratch; "
                "falling back to unbounded manager\n", __func__, size_bytes / (1024 * 1024), name.c_str(), row_bytes);
        return 0;
    }
    resolved_pool_bytes = plan.budget_bytes;
    marked_table = t;
    marked_table_name = name;
    return resolved_pool_bytes;
}

llama_model_loader::lazy_read::result llama_model_loader::lazy_read::add(
        const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w,
        const std::string & path, bool manager_capable) {
    if (!wants(t)) {
        // off / auto-below: the marked table is an ordinary tensor under --load-mode
        return result::none;
    }

    if (!manager_capable) {
        // Unported arch: keep the model-mapping fallback (explicit --lazy-mode on
        // still lands here until the arch is ported to the unified manager).
        if (!llama_mmap::SUPPORTED) {
            LLAMA_LOG_WARN("%s: mmap is not available, so tensor %s (size = %zu MiB) is loaded into RAM in full\n",
                    __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
            return result::none;
        }
        if (!loader_use_mmap && !loader_no_alloc) {
            // Non-mmap load of an arch that is not integrated with the unified manager yet: the
            // row-on-demand path needs a mapping, so fall back to a whole-tensor load.
            LLAMA_LOG_WARN("%s: tensor %s (size = %zu MiB) is marked TENSOR_READ_LAZY but its arch does not "
                    "implement the unified PLE manager and --load-mode is not mapped; loading it whole\n",
                    __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
            return result::none;
        }
        if (w) {
            mapping_tensors.insert(name);
            ranges[w->idx].emplace_back(w->offs, w->offs + ggml_nbytes(t));
            LLAMA_LOG_INFO("%s: tensor %s (size = %zu MiB) lazy read enabled (model mapping, --lazy-mode %s)\n",
                    __func__, name.c_str(), ggml_nbytes(t)/1024/1024,
                    mode == LLAMA_LAZY_MODE_ON ? "on" : "auto");
        }
        return result::mapping;
    }

    // Manager-capable arch (qwen4exp): the unified manager owns ONE marked
    // table per model.  The pool is not shared across tables yet; enforce the
    // single-table invariant rather than silently overwrite the reader and
    // double-charge the fit arithmetic.
    marked_tables++;
    if (marked_tables > 1) {
        throw std::runtime_error(format("%s: unified PLE manager supports one marked table per model; "
                "unexpected second table '%s'", __func__, name.c_str()));
    }

    if (loader_no_alloc) {
        // memory-fit pass: keep a metadata tensor for graph reservation and charge
        // the accepted bounded pool once per model.  Resolve through the same
        // predicate the real load uses so headroom/too-small decisions agree.
        const size_t accepted = resolve_cap(t, name);
        pool_bytes = accepted;
        if (w) {
            mapping_tensors.insert(name);
            ranges[w->idx].emplace_back(w->offs, w->offs + ggml_nbytes(t));
        }
        return result::mapping;
    }

    if (!w) {
        return result::none;
    }

    const int64_t row_nelems = t->ne[0];
    const size_t  row_bytes  = ggml_row_size(t->type, row_nelems);
    const uint64_t n_rows    = (uint64_t) t->ne[1];
    if (row_nelems <= 0 || n_rows == 0 || row_nelems % ggml_blck_size(t->type) != 0) {
        LLAMA_LOG_WARN("%s: tensor %s has an invalid row shape for the unified PLE manager\n",
                __func__, name.c_str());
        return result::none;
    }

    const bool mapped_transport =
        loader_load_mode == LLAMA_LOAD_MODE_MMAP ||
        loader_load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK ||
        (loader_load_mode == LLAMA_LOAD_MODE_AUTO && loader_use_mmap);

    auto make_reader = [&](size_t budget, bool require_direct, llama_lazy_reader::transport tr, bool cap_prechecked) {
        llama_lazy_reader::config cfg{};
        cfg.path       = path;
        cfg.fd         = -1;
        cfg.data_offs  = w->offs;
        cfg.row_bytes  = row_bytes;
        cfg.n_rows     = n_rows;
        cfg.type       = t->type;
        cfg.row_nelems = row_nelems;
        cfg.budget     = budget;
        cfg.n_threads  = lazy_io_threads_default();
        cfg.tr         = tr;
        cfg.require_direct = require_direct;
        cfg.cap_prechecked = cap_prechecked;
        return std::make_shared<llama_lazy_reader>(cfg);
    };

    // --load-mode dio is the unbuffered handle for bulk load and for a bounded
    // row pool (--lazy-size N > 0), where it gives the documented hard read
    // bound.  An UNBOUNDED manager has no cap to defend: per-row O_DIRECT reads
    // bypass the page cache and wreck random-access PLE gathers (issue #650,
    // -45% prefill / -25% decode against r567 with the same --load-mode dio).
    // Keep unbounded row reads buffered; every other load mode is buffered too.
    const bool dio = loader_load_mode == LLAMA_LOAD_MODE_DIRECT_IO;
    const auto tr_for = [&](size_t budget) {
        return dio && budget > 0 ? llama_lazy_reader::transport::direct
                                 : llama_lazy_reader::transport::buffered;
    };

    const size_t accepted = resolve_cap(t, name);
    bool mapped_unbounded = false;
    bool used_manager = false;
    std::shared_ptr<llama_lazy_reader> rd;

    if (accepted > 0) {
        rd = make_reader(accepted, /*require_direct*/ false, tr_for(accepted), /*cap_prechecked*/ true);
        if (rd->ready()) {
            reader = std::move(rd);
            used_manager = true;
        } else {
            // open/allocation failure is NOT a cap decline: report it separately.
            LLAMA_LOG_WARN("%s: bounded unified PLE pool unavailable for %s (%s); falling back to unbounded\n",
                    __func__, name.c_str(), lazy_reader_status_name(rd->status()));
            if (mapped_transport) {
                mapped_unbounded = true;
            } else {
                rd = make_reader(0, false, tr_for(0), false);
                if (rd->ready()) {
                    reader = std::move(rd);
                    used_manager = true;
                } else {
                    LLAMA_LOG_WARN("%s: unified PLE manager could not open %s (%s); loading tensor whole\n",
                            __func__, path.c_str(), lazy_reader_status_name(rd->status()));
                }
            }
        }
    } else if (size_bytes == 0 || cap_declined_headroom || cap_declined_too_small) {
        // unbounded by request, or unbounded fallback after a genuine cap decline
        if (mapped_transport) {
            mapped_unbounded = true;
        } else {
            rd = make_reader(0, false, tr_for(0), false);
            if (rd->ready()) {
                reader = std::move(rd);
                used_manager = true;
            } else {
                LLAMA_LOG_WARN("%s: unified PLE manager could not open %s (%s); loading tensor whole\n",
                        __func__, path.c_str(), lazy_reader_status_name(rd->status()));
            }
        }
    }

    if (used_manager) {
        pool_bytes = reader->budget();
        // exclude the manager-owned table from the load-time WILLNEED prefetch
        ranges[w->idx].emplace_back(w->offs, w->offs + ggml_nbytes(t));
        LLAMA_LOG_INFO("%s: unified PLE manager active for %s: %s, budget %s, transport %s%s\n",
                __func__, name.c_str(),
                pool_bytes > 0 ? "bounded" : "unbounded",
                pool_bytes > 0 ? format("%zu MiB", pool_bytes / (1024 * 1024)).c_str() : "unbounded",
                reader->unbuffered() ? "unbuffered" : "buffered",
                reader->pinned() ? ", pinned" : ", pageable");
        return result::managed;
    }
    if (mapped_unbounded) {
        pool_bytes = 0;
        LLAMA_LOG_INFO("%s: unified PLE manager active for %s: unbounded, mapped transport\n",
                __func__, name.c_str());
        mapping_tensors.insert(name);
        ranges[w->idx].emplace_back(w->offs, w->offs + ggml_nbytes(t));
        return result::mapping;
    }
    // Unbounded non-mapped reader could not be opened, or no transport path:
    // fall through to the ordinary tensor load path (the warnings above say why).
    return result::none;
}

// The per-layer token embedding table (the PLE / Engram gather target) an arch reads ON DEMAND, i.e.
// `src/models/<arch>.cpp` creates it with TENSOR_READ_LAZY.  A NAME is not enough to decide it: gemma3n
// builds the same `per_layer_token_embd.weight` as a whole resident table (gemma3n.cpp passes no flag),
// so a name-only test would UNDER-count a resident multi-GiB table -- the dangerous direction, because
// the fit ceiling would then be under-estimated and the load over-commits.  The arches here are exactly
// the TENSOR_READ_LAZY call sites; a new one is caught by the warning in `create_tensor` (its bytes are
// then counted as resident, which is the conservative answer).
static bool arch_reads_ple_on_demand(enum llm_arch arch, const std::string & name) {
    if (name != "per_layer_token_embd.weight") {
        return false;
    }
    switch (arch) {
        case LLM_ARCH_DEEPSEEK41:     // all Engram tables in one lazily read tensor
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_GEMMA4_ASSISTANT:
        case LLM_ARCH_HY_V4_FLASH:    // 118 GiB at the full size: only the rows a batch hashes to
        case LLM_ARCH_QWEN4EXP:
            return true;
        default:
            return false;
    }
}

bool llama_model_loader::lazy_manager_capable() const {
    return get_arch() == LLM_ARCH_QWEN4EXP;
}

size_t llama_model_loader::weights_resident_bytes(int n_layer_trunk, size_t * on_demand, size_t * on_device) const {
    // A tensor read on demand is NOT part of this load's footprint: its rows come from the read-only model
    // mapping, so its pages are reclaimable page cache (measured: ~0.6 GiB of a 10.7 GiB Qwen4 PLE shard
    // resident after a session).  Everything else is charged in full; the unified manager charges the
    // accepted bounded pool once per model and nothing for unbounded rows.
    //
    // The appended MTP/nextn head (`blk.<n_layer>` and up) is the other half of "count what is loaded, not
    // what is in the file": unless the load asked for it (`--mtp`, or a speculator, which sets `load_mtp`),
    // the arch creates those tensors with TENSOR_SKIP, so their bytes are never read.  A STANDALONE drafter
    // FILE has no trunk at all (every block is head), and there the uniform arithmetic stays -- excluding the
    // only tensors a file has would switch the fit check off, which is how an unchecked APU load went to
    // 121 GiB resident + 13 GiB swap (2026-10-19).
    const enum llm_arch arch = get_arch();
    bool head_is_skipped = false;
    if (!load_mtp && n_layer_trunk > 0) {
        for (const auto & kv : weights_map) {
            const int il = host_expert_layer_of(kv.first);
            if (il >= 0 && il < n_layer_trunk) {
                head_is_skipped = true;   // a trunk exists, so blocks past it are a head this load skips
                break;
            }
        }
    }
    size_t resident  = 0;
    size_t reclaim   = 0;
    size_t device    = 0;
    size_t marked    = 0;
    size_t marked_count = 0;
    const ggml_tensor * marked_t = nullptr;
    std::string marked_name;
    const bool manager_capable = lazy_manager_capable();
    for (const auto & kv : weights_map) {
        const ggml_tensor * t = kv.second.tensor;
        if (t == nullptr) {
            continue;
        }
        const int il = host_expert_layer_of(kv.first);
        if (head_is_skipped && il >= n_layer_trunk) {
            continue;
        }
        const size_t nbytes = ggml_nbytes(t);
        const bool arch_on_demand = arch_reads_ple_on_demand(arch, kv.first);
        size_t keep = nbytes;
        if (arch_on_demand && lazy.wants(t)) {
            if (manager_capable) {
                // unified manager: the table itself is not materialised; the bounded pool is
                // charged once per model below, the unbounded path charges nothing.
                keep = 0;
                marked += nbytes;
                marked_count++;
                marked_t = t;
                marked_name = kv.first;
            } else if (use_mmap && llama_mmap::SUPPORTED) {
                // unported arch fallback: rows come from the read-only model mapping
                keep = 0;
            }
        }
        resident += keep;
        reclaim  += nbytes - keep;
        // issue #439: the part of the RESIDENT total that goes to a GPU device's own pool.  Asked of the
        // placement `load_tensors` recorded, with a non-layer weight (the input embedding, the per-layer
        // table -- `dev_input` is the CPU by default) charged to the host pool: the conservative direction.
        const bool on_gpu = il < 0                        ? false
                          : il < (int) layer_on_device.size() ? layer_on_device[(size_t) il] != 0
                          : output_on_device;   // an appended MTP/nextn head follows the output layer
        if (on_gpu) {
            device += keep;
        }
    }
    if (manager_capable && marked_count > 1) {
        throw std::runtime_error(format("%s: unified PLE manager supports one marked table per model; "
                "found %zu", __func__, marked_count));
    }
    if (manager_capable && marked_count == 1 && lazy.size_bytes > 0) {
        const size_t pool = lazy.resolve_cap(marked_t, marked_name);
        if (pool > 0) {
            resident += pool;
            reclaim   = reclaim > pool ? reclaim - pool : 0;
        }
    }
    if (on_demand != nullptr) {
        *on_demand = reclaim;
    }
    if (on_device != nullptr) {
        *on_device = device;
    }
    return resident;
}

// wip/fit-slab-accounting: account a host-resident MoE expert tensor's bytes per REAL device, so the
// fit's G1/G2 reservation and the post-prefill drop/rearm cover every device.  Under `-sm tensor` the
// layer's device is the Meta wrapper and the tensor is split across its simple devices, so distribute the
// tensor across them; under `-sm layer`/single-GPU the host buffer already carries the layer's real device.
// (Before this, every `-sm tensor` shard was keyed to device 0, which reserved the expert-cache arena on
// device 0 only.)
//
// A host buffer type does not have to carry a device: `ggml_backend_cpu_buffer_type()` has
// `.device = NULL` upstream (the FIXME in ggml-backend.cpp), so a plain CPU placement (a CPU-only
// run, or `--override-tensor exps=CPU`) yields a null buft device.  Key the account to the layer's
// real device in that case (the test harness's host-expert override is exactly this shape: the CPU
// buffer type on a GPU layer), and skip it entirely when there is no device at all -- a CPU-only
// model has no device to reserve a staging ring or expert-cache arena on, and inserting a null key
// made `llama_context` abort in `ggml_backend_dev_memory`.
static void moe_host_expert_account(std::map<ggml_backend_dev_t, size_t> & acc,
        const std::string & name, size_t bytes, int64_t n_experts, ggml_backend_buffer_type_t buft,
        const buft_list_t * buft_list_layer) {
    if (buft == nullptr || !ggml_backend_buft_is_host(buft) || name.find("exps") == std::string::npos) {
        return;
    }
    // Only a routed EXPERT BANK is accounted.  The name filter above also matches the per-expert
    // side tensors some arches carry -- gemma4's `ffn_down_exps.scale` is 128 x F32 = 512 B per layer,
    // i.e. 30 x 512 B = 15360 B of a 23.1 GiB host-expert set.  The expert cache only ever registers a
    // `MUL_MAT_ID` bank (`weight->ne[2] >= 2`), so such a tensor made the cache's completeness check
    // unsatisfiable by exactly that residue: no arena was ever sized and gemma4 paid a full per-op
    // expert upload with zero residency (TODO #77).  A bank has an expert axis; a scale/bias vector has
    // `ne[2] == 1`.
    if (n_experts < 2) {
        return;
    }
    ggml_backend_dev_t buft_dev = ggml_backend_buft_get_device(buft);
    ggml_backend_dev_t layer_dev = (buft_list_layer != nullptr && !buft_list_layer->empty())
                                 ? buft_list_layer->front().first : buft_dev;
    if (layer_dev != nullptr && ggml_backend_dev_is_meta(layer_dev)) {
        const size_t n_dev = ggml_backend_meta_dev_n_devs(layer_dev);
        if (n_dev > 0) {
            const size_t per = bytes / n_dev;
            size_t assigned = 0;
            for (size_t d = 0; d < n_dev; d++) {
                const size_t b = (d + 1 == n_dev) ? (bytes - assigned) : per;
                ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(layer_dev, d);
                if (sdev != nullptr) {
                    acc[sdev] += b;
                }
                assigned += b;
            }
            return;
        }
    }
    // Only a PINNED host master is served by the host-expert machinery: the slab arena, the H2D
    // staging ring and the expert cache all read the master in place from a device kernel, which
    // needs a mapped (pinned) buffer.  `ggml_backend_cpu_buffer_type()` is the plain PAGEABLE CPU
    // buffer and carries no device upstream (the FIXME in ggml-backend.cpp), so a CPU-only run or
    // `--override-tensor exps=CPU` lands here: do not account it.  Accounting it with a null key
    // aborted in `ggml_backend_dev_memory()` (a CPU-only model could not even create a context),
    // and keying it to the layer device would reserve a slab ring/arena for a master this path
    // copies (the upstream `llama_moe_cache` engine) instead of reading in place.  A pinned host
    // buft always carries its device, so it is unaffected.
    if (buft_dev == nullptr) {
        return;
    }
    acc[buft_dev] += bytes;
}

struct ggml_tensor * llama_model_loader::create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    // set below, before buft_for_tensor() runs
    bool is_lazy         = false;
    bool is_lazy_managed = false;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        const ctx_key key { buft, is_lazy };

        auto it = ctx_map.find(key);
        if (it == ctx_map.end()) {
            // one ggml context per buffer type
            int max_n_tensors = n_tensors;
            max_n_tensors += 1;                   // duplicated output tensor
            max_n_tensors += hparams.n_layer()*2; // duplicated rope freq tensors
            if (files.empty()) {
                max_n_tensors += hparams.n_layer()*256; // this should be well above what any model actually uses
            }
            const size_t ctx_size = ggml_tensor_overhead()*max_n_tensors;

            ggml_init_params params = {
                /*.mem_size   =*/ ctx_size,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error(format("failed to create ggml context"));
            }

            ctx_map.emplace(key, ctx);

            return ctx;
        }
        return it->second.get();
    };

    auto buft_for_tensor = [&](ggml_tensor * t_meta) -> ggml_backend_buffer_type_t {
        if (!t_meta) {
            if (flags & TENSOR_NOT_REQUIRED) {
                return nullptr;
            }
            throw std::runtime_error(format("missing tensor '%s'", tn.str().c_str()));
        }

        // some models use the token embedding tensor as the output, but since these are used in different layers and with different ops
        // the tensor is duplicated
        // to handle this, we check if the tensor is duplicated, and if so, we assume that it is being loaded as the output tensor
        llm_tensor tn_tensor = tn.tensor;
        if (tn.tensor == LLM_TENSOR_TOKEN_EMBD && (flags & TENSOR_DUPLICATED)) {
            tn_tensor = LLM_TENSOR_OUTPUT;
        }

        llm_tensor_info info;
        try {
            info = llm_tensor_info_for(tn_tensor);
        } catch (const std::out_of_range & e) {
            throw std::runtime_error(format("missing tensor info mapping for %s", tn.str().c_str()));
        }

        // skip unused tensors
        if (info.op == GGML_OP_NONE || (flags & TENSOR_SKIP) || is_lazy_managed) {
            const size_t nbytes = ggml_nbytes(t_meta);
            if (!is_lazy_managed) {
                LLAMA_LOG_WARN("model has unused tensor %s (size = %zu bytes) -- ignoring\n", tn.str().c_str(), nbytes);
            }

            size_data -= nbytes;
            n_created++;

            return nullptr;
        }

        const bool is_matmul = info.op == GGML_OP_MUL_MAT || info.op == GGML_OP_MUL_MAT_ID;
        const bool is_matmul_weight = is_matmul && tn.suffix != nullptr && strcmp(tn.suffix, "weight") == 0 && !(flags & TENSOR_NO_SCALE);
        const bool is_matmul_scale  = is_matmul && tn.suffix != nullptr &&
            (strcmp(tn.suffix, "scale") == 0 || strcmp(tn.suffix, "input_scale") == 0);

        if ((flags & TENSOR_NO_SCALE) && ggml_needs_scale(t_meta->type)) {
            throw std::runtime_error(format("tensor '%s' takes no weight scale, so type %s is not supported; re-convert the model",
                tn.str().c_str(), ggml_type_name(t_meta->type)));
        }

        // the scale is a source of the matmul, so it goes where the weight is
        if (is_matmul_scale) {
            const auto it = matmul_weight_bufts.find(LLM_TN_IMPL(tn.arch, tn.tensor, "weight", tn.bid, tn.xid).str());
            if (it != matmul_weight_bufts.end()) {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(it->second);
                // CPU extra buffers (repack, AMX, KleidiAI) only hold the layouts of their weights
                if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !ggml_backend_buft_is_host(it->second)) {
                    return ggml_backend_dev_buffer_type(dev);
                }
                return it->second;
            }
        }

        // tensors with "bias" suffix are always used with GGML_OP_ADD or GGML_OP_ADD_ID;
        // embedded-adapter ".lora_a"/".lora_b" tensors are always used with GGML_OP_MUL_MAT_ID
        ggml_op op;
        if (tn.suffix != nullptr && strcmp(tn.suffix, "bias") == 0) {
            op = info.op == GGML_OP_MUL_MAT_ID ? GGML_OP_ADD_ID : GGML_OP_ADD;
        } else if (is_matmul_scale) {
            // scale without a weight
            op = GGML_OP_MUL;
        } else if (hparams.router_layer >= 0 && tn.suffix != nullptr &&
                (strcmp(tn.suffix, "lora_a") == 0 || strcmp(tn.suffix, "lora_b") == 0)) {
            op = GGML_OP_MUL_MAT_ID;
        } else {
            op = info.op;
        }

        // sanity checks
        if (info.layer == LLM_TENSOR_LAYER_INPUT || info.layer == LLM_TENSOR_LAYER_OUTPUT) {
            if (tn.bid != -1) {
                GGML_ABORT("input/output layer tensor %s used with a layer number", tn.str().c_str());
            }
        } else {
            if (tn.bid == -1) {
                GGML_ABORT("repeating layer tensor %s used without a layer number", tn.str().c_str());
            }
        }

        const ggml_tensor * scale_meta = nullptr;
        ggml_tensor user_scale_meta = {};
        if (is_matmul_weight && (op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID)) {
            const std::string scale_name = LLM_TN_IMPL(tn.arch, tn.tensor, "scale", tn.bid, tn.xid).str();
            scale_meta = get_tensor_meta(scale_name.c_str());
            if (!scale_meta && files.empty()) {
                const int64_t tid = gguf_find_tensor(metadata, scale_name.c_str());
                if (tid != -1) {
                    user_scale_meta.type = gguf_get_tensor_type(metadata, tid);
                    memcpy(user_scale_meta.ne, gguf_get_tensor_ne(metadata, tid), sizeof(user_scale_meta.ne));
                    scale_meta = &user_scale_meta;
                }
            }
            if (!scale_meta && ggml_needs_scale(t_meta->type)) {
                throw std::runtime_error(format("tensor '%s' of type %s requires a weight scale, but '%s' is missing; re-convert the model",
                    tn.str().c_str(), ggml_type_name(t_meta->type), scale_name.c_str()));
            }
            if (scale_meta && op == GGML_OP_MUL_MAT && !ggml_is_scalar(scale_meta) &&
                    !(ggml_is_vector(scale_meta) && scale_meta->ne[0] == t_meta->ne[1])) {
                throw std::runtime_error(format("weight scale tensor '%s' must be scalar or have one value per output channel", scale_name.c_str()));
            }
            if (scale_meta && op == GGML_OP_MUL_MAT_ID && !ggml_is_scalar(scale_meta) &&
                    !(ggml_is_vector(scale_meta) && scale_meta->ne[0] == t_meta->ne[2]) &&
                    !(scale_meta->ne[0] == t_meta->ne[1] && scale_meta->ne[1] == t_meta->ne[2] && scale_meta->ne[2] == 1 && scale_meta->ne[3] == 1)) {
                throw std::runtime_error(format("weight scale tensor '%s' must be scalar, per expert or per output channel and expert", scale_name.c_str()));
            }
        }

        if (is_lazy) {
            if (is_matmul_weight) {
                matmul_weight_bufts[tn.str()] = lazy_read::buft();
            }
            return lazy_read::buft();
        }

        // select the buffer type for this tensor
        const buft_list_t * buft_list;
        switch (info.layer) {
            case LLM_TENSOR_LAYER_INPUT:
                // the per-layer token embedding is a huge table that the model gathers on the host
                // (qwen4exp/gemma build_inp_ple), so it must stay host-resident even when the rest
                // of the input layer is offloaded with LLAMA_DEVICE_INPUT=1; give it the CPU list.
                buft_list = tn.tensor == LLM_TENSOR_PER_LAYER_TOKEN_EMBD ? buft_list_cpu : buft_list_input;
                break;
            case LLM_TENSOR_LAYER_OUTPUT:
                buft_list = buft_list_output;
                break;
            case LLM_TENSOR_LAYER_REPEATING:
                GGML_ASSERT(buft_list_layer != nullptr);
                buft_list = buft_list_layer;
                break;
            default:
                GGML_ABORT("invalid layer %d for tensor %s", info.layer, tn.str().c_str());
        }

        ggml_backend_buffer_type_t buft = nullptr;

        // `-ncmoe N` tail placement (the default): host the LAST N trunk layers' MoE experts instead of
        // the caller's forward `blk.0..N-1` patterns.  The bound is strictly `[n_layer - N, n_layer)` --
        // the appended nextn/MTP head (`tn.bid >= n_layer`) is excluded by construction, so an embedded
        // MTP layer is never offloaded.  `LLAMA_HOST_EXPERTS_FROM_END=0` (handled in common) leaves
        // `n_cpu_moe_from_end == 0`, which keeps the historical forward placement.
        // `n_layer` here is the TRUNK's WEIGHT layers: the file's blocks are `blk.<i>` for the layers that
        // carry weights, and a model that repeats layers has more cache slots than that (issue #420).
        const int n_layer_tail = n_layer_trunk_tail >= 0 ? n_layer_trunk_tail : (int) hparams.n_layer();
        llama_model_tensor_buft_override tail_ov[2] = { { nullptr, nullptr }, { nullptr, nullptr } };
        const llama_model_tensor_buft_override * tb_ov = tensor_buft_overrides;
        if (n_cpu_moe_from_end > 0 && op == GGML_OP_MUL_MAT_ID && n_layer_tail > 0 &&
                tn.bid >= n_layer_tail - n_cpu_moe_from_end &&
                tn.bid <  n_layer_tail) {
            // a per-TENSOR read: latch it (issue #273's getenv audit)
            static const bool stage_trace = getenv("GGML_STAGE_TRACE") != nullptr;
            if (stage_trace) {
                fprintf(stderr, "NCMOE_TAIL host blk.%d (n_layer=%d N=%d)\n", (int) tn.bid, n_layer_tail, n_cpu_moe_from_end);
                fflush(stderr);
            }
            tail_ov[0].pattern = ".*";
            tail_ov[0].buft    = ggml_backend_cpu_buffer_type();
            tb_ov = tail_ov;
        }

        // check overrides
        if (tb_ov) {
            std::string tensor_name = tn.str();
            for (const auto * overrides = tb_ov; overrides->pattern != nullptr; ++overrides) {
                std::regex pattern(overrides->pattern);
                if (std::regex_search(tensor_name, pattern)) {
                    // The per-layer `blk.<i>` `-ncmoe` patterns were re-targeted to the tail above;
                    // skip them so the front layers are not also hosted.  (Strictly `blk.`-prefixed, so
                    // the all-layers `--cpu-moe` override and `--override-tensor` are kept.)  An
                    // explicit `--override-tensor` / `--cpu-moe` list is left alone.
                    if (n_cpu_moe_from_end > 0 && overrides->buft == ggml_backend_cpu_buffer_type() &&
                            std::string(overrides->pattern).rfind("blk\\.", 0) == 0) {
                        continue;
                    }
                    // The appended nextn/MTP layer(s) are the SPECULATIVE head, not the trunk.  A CPU
                    // expert override from the main model (`-ncmoe`/`-cmoe`) must never offload them: the
                    // patterns are `blk.<i>` for i in 0..N-1, so `-ncmoe 99` matches
                    // `blk.<n_layer>.ffn_*_exps` and silently moves the MTP head's own experts to the host
                    // (measured: Qwen3.6-35B-A3B, n_layer 40, `-ncmoe 41` -> blk.40 experts on ROCm_Host).
                    // The separate-file MTP draft (loaded with the draft's own `--spec-draft-n-cpu-moe`
                    // overrides) is protected by the same rule: its only layer is the nextn layer, and
                    // offloading the speculative head is never what the user wants.  Keep it on the
                    // layer's device; `--spec-draft-n-cpu-moe` still governs a draft model's trunk layers.
                    if (overrides->buft == ggml_backend_cpu_buffer_type() &&
                            !allow_nextn_cpu_offload &&
                            info.layer == LLM_TENSOR_LAYER_REPEATING &&
                            hparams.n_layer() > 0 && tn.bid >= (int) hparams.n_layer()) {
                        static std::once_flag once_nextn;
                        std::call_once(once_nextn, [&] {
                            LLAMA_LOG_INFO("llama_model_loader: keeping the speculative (nextn) layer %d experts "
                                           "on the device; -ncmoe/-cmoe only offload the %u trunk layers\n",
                                           (int) tn.bid, hparams.n_layer());
                        });
                        continue;
                    }
                    if (overrides->buft == ggml_backend_cpu_buffer_type() && host_experts_umem) {
                        // A shared host/device memory pool (an integrated GPU): hosting an expert here is a
                        // page the GPU cannot address (see set_host_experts_umem).  Keep it on the device.
                        static std::once_flag once_umem;
                        std::call_once(once_umem, [&] {
                            LLAMA_LOG_WARN("%s: keeping the expert weights on the device: this device's memory is "
                                           "a shared host/device pool, so a host-resident expert master cannot be "
                                           "read by the GPU (set_host_experts_umem)\n", __func__);
                        });
                        continue;
                    }
                    if (overrides->buft == ggml_backend_cpu_buffer_type()) {
                        // Host-resident MoE experts: a device's host buffer type carries that device, and
                        // the scheduler places the consumers of its tensors there.  Picking the device-0
                        // host buffer for every layer would route every expert op to device 0 under
                        // `-sm layer` (the other GPUs idle on the expert half).  Prefer the host buffer of
                        // the device this layer is assigned to.
                        if (op == GGML_OP_MUL_MAT_ID && buft_list_layer != nullptr && !buft_list_layer->empty()) {
                            ggml_backend_dev_t layer_dev = buft_list_layer->front().first;
                            ggml_backend_buffer_type_t layer_host_buft = host_expert_buft(layer_dev, tensor_name);
                            if (layer_host_buft != nullptr &&
                                    weight_buft_supported(hparams, t_meta, scale_meta, op, layer_host_buft, layer_dev)) {
                                buft = layer_host_buft;
                            }
                        }
                        // Under `-sm tensor` the layer's device is the Meta device.  Its host buffer type
                        // is null when its simple devices have distinct per-device host buffer types
                        // (our per-device ROCm_Host), so the fallback below would put the host expert
                        // master in the pageable CPU_REPACK buffer.  A device reads that master directly
                        // (the split upload / UVA), and it must also be recognised as host memory for the
                        // loader's byte accounting and the MoE expert cache -- so prefer a real device's
                        // pinned host buffer type.  LLAMA_TENSOR_HOST_BUFT=0 restores the CPU_REPACK path.
                        static const bool tensor_host_buft = [] {
                            const char * e = getenv("LLAMA_TENSOR_HOST_BUFT");
                            return e == nullptr || atoi(e) != 0;
                        }();
                        if (buft == nullptr && tensor_host_buft && op == GGML_OP_MUL_MAT_ID) {
                            for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                                ggml_backend_buffer_type_t hb = host_expert_buft(dev, tensor_name);
                                if (hb == nullptr || hb == ggml_backend_cpu_buffer_type()) {
                                    continue;
                                }
                                if (weight_buft_supported(hparams, t_meta, scale_meta, op, hb, dev)) {
                                    buft = hb;
                                    break;
                                }
                            }
                        }
                        if (buft == nullptr) {
                            // when overriding to a CPU buffer, consider the extra buffer types
                            buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list_cpu);
                        }
                        if (use_mmap) {
                            static std::once_flag once;
                            std::call_once(once, [] {
                                LLAMA_LOG_WARN("llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance\n");
                            });
                        }
                    } else {
                        buft = overrides->buft;
                    }

                    LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) buffer type overridden to %s\n",
                            tensor_name.c_str(),
                            ggml_nbytes(t_meta) / 1024 / 1024, ggml_type_name(t_meta->type),
                            buft ? ggml_backend_buft_name(buft) : "none");
                    break;
                }
            }
        }

        if (!buft && host_experts_store_arena && op == GGML_OP_MUL_MAT_ID &&
                tn.str().find("exps") != std::string::npos) {
            // wip/apu-expert-gtt P3, ARENA mode: an expert table is a HOLE in the read-only model mapping.  The
            // buffer type allocates nothing and pins nothing; `llama-model.cpp`'s `host_master_mapped` path puts
            // the tensor straight into the mapping, and the cache serves every read of it from the GTT arena.
            // It still carries this device, so the expert op stays on the GPU and the schedule is unchanged.
            ggml_backend_dev_t layer_dev = (buft_list_layer != nullptr && !buft_list_layer->empty())
                                         ? buft_list_layer->front().first : nullptr;
            ggml_backend_buffer_type_t master = ggml_backend_dev_moe_host_master_buft(layer_dev);
            // No `weight_buft_supported()` here, deliberately: a host master reaches the GPU through the
            // scheduler's OFFLOAD path (`ggml_backend_sched_backend_id_from_cur`: a host weight whose consumer
            // `supports_op`/`offload_op` is offloaded to the device that OWNS the buffer type), not through
            // `supports_buft` -- the buffer type carries its device for exactly that reason.  Asking the device
            // to "support" a host buft declines it, and the tensor then silently stays on the device as a full
            // allocation (measured: the whole 20 583 MiB model on the device and `tables=0` on the arena tier).
            if (master != nullptr) {
                buft = master;
                LLAMA_LOG_DEBUG("%s: tensor %s is a mapping hole served by the GTT arena (%s)\n", __func__,
                                tn.str().c_str(), ggml_backend_buft_name(buft));
            }
        }

        if (!buft) {
            // wip/apu-expert-gtt P2: a resident expert table the GTT store holds is placed IN the GTT store's
            // device buffer type, so `MUL_MAT_ID` reads it in place with no new op and no per-layer copy.  The
            // decision was made once (`plan_gtt_expert_store`), before any tensor was placed.
            if (host_experts_store_buft != nullptr && op == GGML_OP_MUL_MAT_ID &&
                    host_expert_is_store(tn.str())) {
                buft = host_experts_store_buft;
                LLAMA_LOG_DEBUG("%s: tensor %s placed in the GTT expert store (%s)\n", __func__,
                                tn.str().c_str(), ggml_backend_buft_name(buft));
            }
        }

        if (!buft) {
            buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list);
            if (!buft) {
                throw std::runtime_error(format("failed to find a compatible buffer type for tensor %s", tn.str().c_str()));
            }
        }

        // avoid using a host buffer when using mmap
        // EXCEPTION: a MoE expert weight (`MUL_MAT_ID`) that lands on a host buffer type stays in the
        // device's PINNED host buffer (`ROCm_Host`).  The expert cache reads the master in place on the
        // GPU, and a pageable `CPU_Mapped` master has no device mapping without XNACK (issue #116); the
        // scheduler's per-op H2D from pageable memory also faults/stalls on ROCm 7.14.  Pinning the
        // expert set costs non-swappable RAM but is the only safe host master on RDNA.
        auto * buft_dev = ggml_backend_buft_get_device(buft);
        if (use_mmap && buft_dev && buft == ggml_backend_dev_host_buffer_type(buft_dev) &&
                op != GGML_OP_MUL_MAT_ID) {
            auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!cpu_dev) {
                throw std::runtime_error("no CPU backend found");
            }
            buft = ggml_backend_dev_buffer_type(cpu_dev);
        }

        if (buft != buft_list->front().second) {
            if (n_tensors_moved == 0) {
                first_tensor_moved_name = t_meta->name;
                first_tensor_moved_type_name = ggml_type_name(t_meta->type);
                first_moved_from_buft = buft_list->front().second;
                first_moved_to_buft   = buft;
            }
            n_tensors_moved++;
        }

        if (is_matmul_weight) {
            matmul_weight_bufts[tn.str()] = buft;
        }

        return buft;
    };

    if (files.empty()) {
        // A tensor that another one subsumes on the virtual (metadata-only) path is created only when the metadata
        // actually NAMES it: a post-#31028 qwen4exp GGUF carries hc_*_down and hc_*_inject as ONE
        // hc_*_down_inject tensor, so build_hc_mix's merged branch (w_down == nullptr) is the shape such a model
        // takes -- and tests/test-llama-archs.cpp covers it by naming the merged tensor in its fixture.  Real
        // loads are unaffected (they have files and fall through to the weights map).
        if ((flags & TENSOR_SKIP_IF_VIRTUAL) && gguf_find_tensor(metadata, tn.str().c_str()) < 0) {
            return nullptr;
        }
        ggml_type type = GGML_TYPE_F32;
        const int64_t tid = gguf_find_tensor(metadata, tn.str().c_str());
        if (tid != -1) {
            type = gguf_get_tensor_type(metadata, tid);
        }

        // for tensors that are not required some of the dimensions can be invalid:
        if (flags & TENSOR_NOT_REQUIRED) {
            for (size_t dim = 0; dim < ne.size(); dim++) {
                if (ne.begin()[dim] <= 0) {
                    return nullptr;
                }
            }
        }

        ggml_tensor t_meta;
        memset(&t_meta, 0, sizeof(ggml_tensor));
        t_meta.type = type;
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            GGML_ASSERT(t_meta.ne[dim] >= 1);
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.nb[dim-1]*t_meta.ne[dim-1];
            }
            GGML_ASSERT(t_meta.nb[dim] >= 1);
        }
        ggml_set_name(&t_meta, tn.str().c_str());

        ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
        if (buft == nullptr) { // e.g. TENSOR_SKIP
            return nullptr;
        }
        if (ggml_backend_buft_is_host(buft) && tn.str().find("exps") != std::string::npos) {
            moe_host_expert_account(moe_host_expert_bytes, tn.str(), ggml_nbytes(&t_meta), t_meta.ne[2], buft, buft_list_layer);
            account_host_expert_tier(tn.str(), ggml_nbytes(&t_meta));
        }
        ggml_context * ctx = ctx_for_buft(buft);
        ggml_tensor * ret = ggml_dup_tensor(ctx, &t_meta);
        ggml_set_name(ret, tn.str().c_str());
        return ret;
    }

    LLAMA_LOG_DEBUG("%s: loading tensor %s\n", __func__, tn.str().c_str());
    const struct ggml_tensor * cur = check_tensor_dims(tn.str(), ne, !(flags & TENSOR_NOT_REQUIRED), flags & TENSOR_ALLOW_RESHAPE);
    if (cur == NULL) {
        return NULL;
    }

    if (flags & TENSOR_READ_LAZY && !files.empty()) {
        // the decision must not depend on the load mode, or the memory-fit pass (no_alloc, no mmap)
        // note: the user path (llama_model_init_from_user) has no files to lazy-read from, so the
        //   tensor is created normally there and filled via set_tensor_data
        const llama_tensor_weight * w = no_alloc ? nullptr : &require_weight(tn.str().c_str());
        if (lazy.wants(cur) && !lazy_manager_capable()) {
            LLAMA_LOG_WARN("%s: arch %s has no unified PLE manager integration yet; tensor %s stays on "
                           "the model-mapping fallback (explicit --lazy-mode on is not honoured by this arch)\n",
                           __func__, arch_name.c_str(), tn.str().c_str());
        }
        const std::string lazy_path = w != nullptr && w->idx < files.size() ? files[w->idx]->path() : std::string();
        const auto lazy_res = lazy.add(tn.str(), cur, w, lazy_path, lazy_manager_capable());
        is_lazy         = lazy_res == lazy_read::result::mapping;
        is_lazy_managed = lazy_res == lazy_read::result::managed;

        // The memory-fit arithmetic has to know about every on-demand table BEFORE it runs (it decides what
        // may stay in the mapping, and it runs before the arch creates a tensor), so it asks by ARCH and
        // name -- `arch_reads_ple_on_demand`.  A marking that predicate does not know is still counted as
        // resident, which is the safe direction, but it makes a >RAM load look bigger than it is: say so
        // once so a new arch's table is not silently over-counted (issue #435 is the other half of this).
        if (!arch_reads_ple_on_demand(get_arch(), tn.str())) {
            LLAMA_LOG_WARN("%s: tensor %s (size = %zu MiB) is marked TENSOR_READ_LAZY but the resident-weight "
                           "arithmetic does not know this arch's table, so its whole size is counted against the "
                           "memory ceiling (add it to `arch_reads_ple_on_demand`)\n",
                           __func__, tn.str().c_str(), ggml_nbytes(cur)/1024/1024);
        }
    }

    ggml_tensor t_meta = *cur;
    if (flags & TENSOR_ALLOW_RESHAPE) {
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(t_meta.type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(t_meta.type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.ne[dim-1]*t_meta.nb[dim-1];
            }
        }
    }

    GGML_ASSERT(ggml_nbytes(&t_meta) == ggml_nbytes(cur));

    ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
    if (buft == nullptr) {
        return nullptr;
    }
    if (ggml_backend_buft_is_host(buft) && tn.str().find("exps") != std::string::npos) {
        moe_host_expert_account(moe_host_expert_bytes, tn.str(), ggml_nbytes(&t_meta), t_meta.ne[2], buft, buft_list_layer);
        account_host_expert_tier(tn.str(), ggml_nbytes(&t_meta));
    }

    ggml_context * ctx = ctx_for_buft(buft);

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one
    if (flags & TENSOR_DUPLICATED) {
        ggml_tensor * t = ggml_get_tensor(ctx, tn.str().c_str());
        if (t) {
            return t;
        }
    }

    const bool duplicated = flags & TENSOR_DUPLICATED;

    struct ggml_tensor * tensor = ggml_dup_tensor(ctx, &t_meta);
    ggml_set_name(tensor, ggml_get_name(&t_meta));

    if (duplicated) {
        size_data += ggml_nbytes(&t_meta);
    } else {
        n_created++;
    }

    return tensor;
}

void llama_model_loader::done_getting_tensors(bool partial) const {
    std::unordered_set<std::string> created;
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            created.insert(ggml_get_name(t));
        }
    }
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            if (!ggml_needs_scale(t->type)) {
                continue;
            }
            std::string scale_name = ggml_get_name(t);
            if (scale_name.size() > 7 && scale_name.compare(scale_name.size() - 7, 7, ".weight") == 0) {
                scale_name.resize(scale_name.size() - 7);
            }
            scale_name += ".scale";
            if (!created.count(scale_name)) {
                throw std::runtime_error(format("tensor '%s' of type %s requires a weight scale, but '%s' is missing or not used by this architecture; re-convert the model",
                    ggml_get_name(t), ggml_type_name(t->type), scale_name.c_str()));
            }
        }
    }

    if (n_created > n_tensors) {
        throw std::runtime_error(format("%s: too many tensors created; expected %d, got %d", __func__, n_tensors, n_created));
    }
    if (n_created < n_tensors) {
        if (!partial) {
            throw std::runtime_error(format("%s: wrong number of tensors; expected %d, got %d", __func__, n_tensors, n_created));
        }
        LLAMA_LOG_INFO("%s: partial load — used %d of %d tensors in the file (rest belong to a sibling model on the same .gguf)\n",
                __func__, n_created, n_tensors);
    }
    if (n_tensors_moved > 0) {
        LLAMA_LOG_DEBUG("%s: tensor '%s' (%s) (and %zu others) cannot be used with preferred buffer type %s, using %s instead\n",
            __func__, first_tensor_moved_name.c_str(), first_tensor_moved_type_name.c_str(), n_tensors_moved - 1,
            ggml_backend_buft_name(first_moved_from_buft), ggml_backend_buft_name(first_moved_to_buft));
    }
}

// Release a tensor's host-mapping pages as soon as it has been uploaded to a device, so a large
// offload does not have to hold the entire model mapping and the host expert pool at once.  The range
// is unmapped outright (madvise(MADV_DONTNEED) is not enough: the ROCm runtime re-faults those pages on
// the next pageable H2D copy).  Default on; LLAMA_LOAD_RELEASE_MMAP=0 disables it.
static bool llama_load_release_mmap() {
    static const bool enabled = [] { const char * e = getenv("LLAMA_LOAD_RELEASE_MMAP"); return e == nullptr || atoi(e) != 0; }();
    return enabled;
}

void llama_model_loader::init_mappings(bool prefetch, llama_mlocks * mlock_mmaps) {
    // note: a mapping is built whenever the load is mapped, a lazy table is served from it, or a host
    // expert master needs it -- independent of `--load-mode` being mmap
    // wip/load-mode-orthogonal-pool: so does a `-lme` hole set, which needs a file-backed master.  NO load mode is
    // exempt any more: `--load-mode` picks how bytes are READ (and `moe_cache_set_host_fill_mode` mirrors that into
    // the pool's transport), not whether the host experts have a home that costs no RAM.  The mapping is built with
    // `prefetch_size == 0` below (the `use_mmap` term), i.e. no MAP_POPULATE and no MADV_WILLNEED, so it costs
    // address space and no pages; its pages are only touched by a fill that chooses the `map` transport.
    if (use_mmap || lazy.any() || host_expert_master_mapped()) {
        mappings.reserve(files.size());
        mmaps_used.reserve(files.size());
        for (uint32_t idx = 0; idx < files.size(); idx++) {
            const auto & file = files[idx];

            bool is_numa = false;

            auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (dev) {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                auto * is_numa_fn = (decltype(ggml_is_numa) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_is_numa");
                if (is_numa_fn) {
                    is_numa = is_numa_fn();
                }
            }

            // With incremental release enabled, do not fault the whole file in up front: the loader
            // then releases each tensor's pages as it uploads them, and an up-front full-file prefetch
            // would still peak at model + host pool.  Kernel readahead keeps sequential reads efficient.
            const size_t prefetch_size = prefetch && use_mmap && !llama_load_release_mmap() ? -1 : 0;

            std::unique_ptr<llama_mmap> mapping = std::make_unique<llama_mmap>(file.get(), prefetch_size, is_numa,
                    lazy.for_file(idx));
            mmaps_used.emplace_back();
            if (mlock_mmaps) {
                std::unique_ptr<llama_mlock> mlock_mmap(new llama_mlock());
                mlock_mmap->init(mapping->addr());
                mlock_mmaps->emplace_back(std::move(mlock_mmap));
            }
            mappings.emplace_back(std::move(mapping));
        }
    }

    // compute the total size of all tensors for progress reporting
    for (const auto & it : weights_map) {
        size_data += ggml_nbytes(it.second.tensor);
    }
}

bool llama_model_tensor_convert_on_load(llama_model_loader & ml, const std::string & name, ggml_type type) {
    if (ml.files.empty() || ml.metadata == nullptr || (int) type < 0 || (int) type >= GGML_TYPE_COUNT) {
        return false;
    }
    const auto it = ml.weights_map.find(name);
    if (it == ml.weights_map.end()) {
        return false;
    }
    const int64_t tid = gguf_find_tensor(ml.metadata, name.c_str());
    if (tid < 0) {
        return false;
    }
    ggml_tensor * t = it->second.tensor;
    const ggml_type src_type = gguf_get_tensor_type(ml.metadata, tid);
    if (t->type != src_type || t->type == type || !ggml_is_matrix(t) ||
            t->ne[0] % ggml_blck_size(type) != 0 || ggml_quantize_requires_imatrix(type) ||
            ggml_get_type_traits(src_type)->to_float == nullptr) {
        return false;
    }
    t->type  = type;
    t->nb[0] = ggml_type_size(type);
    t->nb[1] = ggml_row_size(type, t->ne[0]);
    t->nb[2] = t->nb[1] * t->ne[1];
    t->nb[3] = t->nb[2];
    return true;
}

bool llama_model_tensor_has_converted(const llama_model_loader & ml, const ggml_context * ctx) {
    if (ml.files.empty() || ml.metadata == nullptr || ctx == nullptr) {
        return false;
    }
    for (ggml_tensor * t = ggml_get_first_tensor(const_cast<ggml_context *>(ctx)); t != nullptr;
            t = ggml_get_next_tensor(const_cast<ggml_context *>(ctx), t)) {
        const char * name = ggml_get_name(t);
        if (name == nullptr) {
            continue;
        }
        const int64_t tid = gguf_find_tensor(ml.metadata, name);
        if (tid >= 0 && gguf_get_tensor_type(ml.metadata, tid) != t->type) {
            return true;
        }
    }
    return false;
}

// src: ne[1] rows of src_type; returns the same rows in t's type
static std::vector<uint8_t> convert_rows(const ggml_tensor * t, ggml_type src_type, const uint8_t * src) {
    const int64_t n_per_row = t->ne[0];
    const int64_t n_rows    = t->ne[1];
    const size_t  src_row   = ggml_row_size(src_type, n_per_row);
    std::vector<uint8_t> out(ggml_nbytes(t));
    ggml_quantize_init(t->type);
    const int64_t n_thread = std::max<int64_t>(1, std::min<int64_t>(16, std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    for (int64_t ith = 0; ith < n_thread; ++ith) {
        workers.emplace_back([&, ith] {
            std::vector<float> row(n_per_row);
            for (int64_t i = n_rows*ith/n_thread; i < n_rows*(ith + 1)/n_thread; ++i) {
                ggml_get_type_traits(src_type)->to_float(src + i*src_row, row.data(), n_per_row);
                ggml_quantize_chunk(t->type, row.data(), out.data() + i*t->nb[1], 0, 1, n_per_row, nullptr);
            }
        });
    }
    for (auto & w : workers) {
        w.join();
    }
    return out;
}

void llama_model_loader::mark_mmap_used(uint32_t idx, size_t offs, size_t size) {
    if (idx >= mmaps_used.size()) {
        return;
    }
    mmaps_used[idx].emplace_back(offs, offs + size);
}

using mapping_ranges = std::vector<llama_model_loader::mapping_range>;

// merge a list of [first, last) ranges into a sorted, non-overlapping list
static mapping_ranges merge_ranges(mapping_ranges ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

    mapping_ranges res;
    for (const auto & range : ranges) {
        if (!res.empty() && range.first <= res.back().last) {
            res.back().last = std::max(res.back().last, range.last);
        } else {
            res.push_back(range);
        }
    }

    return res;
}

// subtract the sorted, non-overlapping ranges 'sub' from 'a'
static mapping_ranges sub_ranges(const mapping_ranges & a, const mapping_ranges & sub) {
    mapping_ranges res;

    for (const auto & x : a) {
        size_t cur = x.first;
        for (const auto & y : sub) {
            if (y.last <= cur || y.first >= x.last) {
                continue;
            }
            if (y.first > cur) {
                res.push_back({ cur, y.first });
            }
            cur = std::max(cur, y.last);
        }
        if (cur < x.last) {
            res.push_back({ cur, x.last });
        }
    }

    return res;
}

std::vector<llama_model_loader::mapping_range> llama_model_loader::get_mapping_ranges(uint32_t idx, ggml_context * ctx) const {
    GGML_ASSERT(idx < mappings.size());

    // data of this context, and data of the other contexts that share the same file
    // a weight that is mapped in several contexts (e.g. the token embedding) is not foreign data
    std::unordered_set<const llama_tensor_weight *> own;
    mapping_ranges own_ranges;
    mapping_ranges other;

    for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
        const auto * weight = get_weight(ggml_get_name(tensor));
        if (!weight || weight->idx != idx) {
            continue;
        }
        own.insert(weight);
        own_ranges.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
    }

    for (const auto & it : ctx_map) {
        if (!it.second || it.second.get() == ctx) {
            continue;
        }

        for (ggml_tensor * tensor = ggml_get_first_tensor(it.second.get()); tensor; tensor = ggml_get_next_tensor(it.second.get(), tensor)) {
            const auto * weight = get_weight(ggml_get_name(tensor));
            if (!weight || weight->idx != idx || own.count(weight)) {
                continue;
            }
            other.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
        }
    }

    return sub_ranges(merge_ranges(std::move(own_ranges)), merge_ranges(std::move(other)));
}

void llama_model_loader::unmap_weight(const llama_tensor_weight & w) const {
    if (!use_mmap) { return; }
    mappings.at(w.idx)->unmap_fragment(w.offs, w.offs + ggml_nbytes(w.tensor));
}

const void * llama_model_loader::load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const {
    GGML_ASSERT(offs + size <= ggml_nbytes(w.tensor));

    const void * data = buf;

    if (use_mmap) {
        data = (const uint8_t *) mappings.at(w.idx)->addr() + w.offs + offs;
    } else {
        GGML_ASSERT(buf != nullptr);
        GGML_ASSERT(w.idx < files.size());
        const auto & file = files.at(w.idx);
        file->seek(w.offs + offs, SEEK_SET);
        file->read_raw(buf, size);
    }

    if (check_tensors && !ggml_validate_row_data(w.tensor->type, data, size)) {
        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(w.tensor)));
    }

    return data;
}

bool llama_model_loader::load_all_data(
        struct ggml_context * ctx,
        std::vector<ggml_backend_buffer_t> & bufs,
        llama_mlocks * lmlocks,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data) {
    if (files.empty()) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            set_tensor_data(t, set_tensor_data_ud);
        }
        return true;
    }
    GGML_ASSERT(size_data != 0 && "call init_mappings() first");

    const bool release_mmap = llama_load_release_mmap();

    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;

    // 4 staging buffers for async uploads, each sized `buffer_size` below (LLAMA_LOAD_STAGE_MB,
    // default 4 MiB).  NVMe raid configurations might require more / larger buffers.
    constexpr size_t n_buffers = 4;

    size_t alignment = 1;
    for (const auto & file : files) {
        alignment = std::max(file->read_alignment(), alignment);
    }

    // Buffer size: balance between memory usage and I/O efficiency.  `n_buffers` slots are
    // allocated (4), so the staging ring holds n_buffers * buffer_size of pinned host memory.
    // 4 MiB per slot measured best on gfx1201 + NVMe (Flash-Next, `-sm tensor --load-mode none`:
    // 1 MiB 15.7 s, 2 MiB 13.7, 4 MiB 13.7, 8 MiB 14.8, 32 MiB 16.3, 64 MiB 16.8); larger slots
    // scale better on faster disks at 4x the pinned footprint.  LLAMA_LOAD_STAGE_MB overrides.
    static const size_t stage_size = [] {
        const char * e = getenv("LLAMA_LOAD_STAGE_MB");
        const long mb = e != nullptr ? strtol(e, nullptr, 10) : 0;
        return mb > 0 ? (size_t) mb * 1024 * 1024 : (size_t) 4 * 1024 * 1024;
    }();
    const size_t buffer_size = alignment != 1 ? LLAMA_DIRECT_IO_BUFFER_SIZE + 2 * alignment : stage_size;

    std::vector<ggml_backend_buffer_t> host_buffers;
    std::vector<ggml_backend_event_t> events;
    std::vector<void *> host_ptrs;
    size_t buffer_idx = 0; // buffer to use for async loads
    ggml_backend_t upload_backend = [&](const char * func) -> ggml_backend_t {
        if (use_mmap || check_tensors) {
            return nullptr;
        }
        // When not using mmaped io use async uploads from pinned memory to GPU memory.
        // First determine if the backend supports the necessary features for async uploads.
        auto * buf = bufs.empty() ? nullptr : bufs[0];
        if (!buf) {
            LLAMA_LOG_DEBUG("%s: no buffer found for async uploads\n", func);
            return nullptr;
        }

        auto * buft = ggml_backend_buffer_get_type(buf);
        auto * dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            LLAMA_LOG_DEBUG("%s: no device found for buffer type %s for async uploads\n", func,
                ggml_backend_buft_name(buft));
            return nullptr;
        }

        // NOTE: a Meta device (under `-sm tensor`) is deliberately NOT excluded here.  Its async
        // setter (`ggml_backend_meta_set_tensor_async`) splits a chunk to each simple device and
        // handles a mid-row head/tail chunk with `write_partial_row`, so the loader's fixed-size
        // chunks (NOT row-aligned for a quantized tensor, e.g. a q8_0 row stride of 4352 B) are
        // safe.  A segmented tensor whose chunk starts mid-row, and a PARTIAL split tensor, fall
        // back to the synchronous setter inside the Meta backend.  The event proxy fans a record
        // out to every simple device, so the staging ring below still gets its backpressure.
        // TODO #326: that fan-out is also what makes the RING SLOT's lifetime safe, and it is the
        // reason a slot may NOT be rewritten as soon as the call returns.  Each slot has one event;
        // the chunk loop synchronises slot N's event BEFORE it reads into slot N, and the event was
        // recorded on the (Meta) backend after its `set_tensor_async` -- i.e. on every simple device's
        // stream, behind that chunk's queued copies.  So `set_tensor_async`'s "source outlives the
        // copies" precondition holds here by construction, not by luck.
        // (The old `ggml_backend_dev_is_meta(dev) -> nullptr` bail predated that and forced the
        // whole-tensor pageable `read_buf` path, which is several times slower on `--load-mode none`.)
        if (buft != ggml_backend_dev_buffer_type(dev)) {
            LLAMA_LOG_DEBUG("%s: buffer type %s is not the default buffer type for device %s for async uploads\n", func,
                ggml_backend_buft_name(buft), ggml_backend_dev_name(dev));
            return nullptr;
        }

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
            LLAMA_LOG_DEBUG("%s: device %s does not support async, host buffers or events\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        auto * host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (!host_buft) {
            // UPSTREAM PR #22466 (adapted): under `-sm tensor` the device is the Meta device.  The
            // delivery made the pinned host buffer type per device, so the Meta device's simple
            // devices' host bufts differ and it reports none.  Fall back to a real device's pinned
            // host buft -- the staging allocation is device-agnostic (UVA) and only this function's
            // per-upload ring uses it, so weight placement is unaffected.
            for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                ggml_backend_dev_t dev_i = ggml_backend_dev_get(i);
                ggml_backend_buffer_type_t hb = dev_i ? ggml_backend_dev_host_buffer_type(dev_i) : nullptr;
                if (hb != nullptr && hb != ggml_backend_cpu_buffer_type()) {
                    host_buft = hb;
                    break;
                }
            }
        }
        if (!host_buft) {
            LLAMA_LOG_DEBUG("%s: no host buffer type found for device %s\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        // If the backend is supported, create pinned memory buffers and events for synchronisation.
        for (size_t idx = 0; idx < n_buffers; ++idx) {
            auto * buf_host = ggml_backend_buft_alloc_buffer(host_buft, buffer_size);

            if (!buf_host) {
                LLAMA_LOG_DEBUG("%s: failed to allocate host buffer for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            host_buffers.emplace_back(buf_host);
            host_ptrs.emplace_back(ggml_backend_buffer_get_base(buf_host));

            auto * event = ggml_backend_event_new(dev);
            if (!event) {
                LLAMA_LOG_DEBUG("%s: failed to create event for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            events.emplace_back(event);
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LLAMA_LOG_DEBUG("%s: failed to initialize backend for device %s for async uploads\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        return backend;
    }(__func__);

    if (upload_backend) {
        LLAMA_LOG_DEBUG("%s: using async uploads for device %s, buffer type %s, backend %s\n", __func__,
            ggml_backend_dev_name(ggml_backend_get_device(upload_backend)),
            ggml_backend_buft_name(ggml_backend_buffer_get_type(bufs[0])),
            ggml_backend_name(upload_backend));
    }

    std::vector<ggml_tensor *> tensors;
    for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
        tensors.push_back(cur);
    }

    // without mmap, tensors in non-host buffers are staged through a temporary buffer sized like the tensor
    // load them biggest-first so the largest staging buffer is allocated while the fewest weights are resident
    if (!use_mmap) {
        std::stable_sort(tensors.begin(), tensors.end(), [](const ggml_tensor * a, const ggml_tensor * b) {
            const bool staged_a = a->buffer && !ggml_backend_buffer_is_host(a->buffer);
            const bool staged_b = b->buffer && !ggml_backend_buffer_is_host(b->buffer);
            if (staged_a != staged_b) {
                return staged_a;
            }
            return staged_a && ggml_nbytes(a) > ggml_nbytes(b);
        });
    }

    // staging buffer for non-host buffers without async uploads, reused because a fresh allocation per tensor page faults on every load.
    // Unified host-allocation scope (DEVICE = owned + page-aligned + THP + mlock + HostRegister), so the copy
    // engine reads our pages directly; PAGEABLE fallback when the backend cannot register (old CPU buft shape).
    ggml_host_alloc_t read_stage = nullptr;
    size_t read_stage_size = 0;
    for (struct ggml_tensor * cur : tensors) {
        const auto * weight = get_weight(ggml_get_name(cur));
        if (weight == nullptr) {
            // this can happen with split experts models
            continue;
        }

        if (progress_callback) {
            if (!progress_callback((float) size_done / size_data, progress_callback_user_data)) {
                if (read_stage != nullptr) {
                    ggml_host_alloc_free(read_stage);
                    read_stage = nullptr;
                }
                return false;
            }
        }

        size_t n_size = ggml_nbytes(cur);

        // a tensor whose metadata type was changed before create_tensor (llama_model_tensor_convert_on_load)
        // is requantized from the GGUF tensor's file type while it is loaded
        ggml_type conv_src = GGML_TYPE_COUNT;
        if (metadata != nullptr && !files.empty() && ggml_get_name(cur) != nullptr) {
            const int64_t tid = gguf_find_tensor(metadata, ggml_get_name(cur));
            if (tid >= 0) {
                const ggml_type file_type = gguf_get_tensor_type(metadata, tid);
                if (file_type != cur->type) {
                    conv_src = file_type;
                }
            }
        }
        if (conv_src != GGML_TYPE_COUNT) {
            const size_t src_size = ggml_row_size(conv_src, cur->ne[0]) * cur->ne[1];
            std::vector<uint8_t> read_buf;
            const uint8_t * src;
            if (use_mmap) {
                src = (const uint8_t *) mappings.at(weight->idx)->addr() + weight->offs;
            } else {
                const auto & file = files.at(weight->idx);
                read_buf.resize(src_size);
                file->seek(weight->offs, SEEK_SET);
                file->read_raw(read_buf.data(), src_size);
                src = read_buf.data();
            }
            const std::vector<uint8_t> data = convert_rows(cur, conv_src, src);
            ggml_backend_tensor_set(cur, data.data(), 0, n_size);
            LLAMA_LOG_INFO("%s: %s converted from %s to %s (%.0f -> %.0f MiB)\n", __func__, ggml_get_name(cur),
                    ggml_type_name(conv_src), ggml_type_name(cur->type), src_size/1048576.0, n_size/1048576.0);
            size_done += n_size;
            continue;
        }

        // wip/apu-expert-gtt P2: a resident expert table the GTT store holds is filled STRAIGHT from the GGUF
        // into its slot -- the buffered `pread` arm (15.7 GB/s measured, and it needs no alignment round-out,
        // unlike `O_DIRECT` whose 4096-byte requirement a 32-byte-aligned GGUF offset cannot meet).  Two
        // consequences here: it must not take the model-mapping path (that would `memcpy` from the page cache
        // instead, and would re-fault the whole file), and the region is host-writable so the loader's own
        // `read_raw` path is the fill.  `read_alignment() == 1` is a buffered file; an `O_DIRECT` load falls
        // through to the staging path (a memcpy into the slot -- correct, just not the measured arm).
        const std::string store_name = ggml_get_name(cur) != nullptr ? ggml_get_name(cur) : "";
        const bool store_fill = host_expert_is_store(store_name) &&
                                files.at(weight->idx)->read_alignment() == 1;

        const bool from_mapping = (use_mmap || lazy.has(cur) ||
                                   (host_expert_master_mapped() && host_expert_is_hole(store_name))) &&
                                  !store_fill;

        if (from_mapping) {
            const auto & mapping = mappings.at(weight->idx);
            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;

            // the tensors of a file can be spread across several buffers - find the one containing this tensor's data
            ggml_backend_buffer_t buf_mmap = nullptr;
            for (const auto & buf : bufs) {
                const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(buf);
                if (base && base <= data && data + n_size <= base + ggml_backend_buffer_get_size(buf)) {
                    buf_mmap = buf;
                    break;
                }
            }

            if (check_tensors) {
                validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {
                    return std::make_pair(cur, ggml_validate_row_data(cur->type, data, n_size));
                }));
            }

            GGML_ASSERT(buf_mmap || cur->data); // either we have a buffer to allocate the tensor in, or it is already allocated
            if (buf_mmap && cur->data == nullptr) {
                ggml_backend_tensor_alloc(buf_mmap, cur, data);

                // locking a lazy tensor would fault all of it in, which is what lazy avoids
                if (lmlocks && !lazy.has(cur)) {
                    const auto & lmlock = lmlocks->at(weight->idx);
                    const bool hole = host_expert_is_hole(ggml_get_name(cur) != nullptr ? ggml_get_name(cur) : "");
                    if (hole) {
                        // TODO #333: the `-lme` budget is the operator's explicit reservation, and a hole is a
                        // host-expert tensor DELIBERATELY left in the pageable model mapping -- pinning it here
                        // is what made `-lme 30 --load-mode mmap+mlock` pin the whole set.  The load mode's
                        // pin therefore does not apply to the hole set: the GPU reads those bytes through the
                        // pinned pool (or the per-table bounce ring), which wires only what it serves, and the
                        // rest stays reclaimable page cache.  One line, once per process: the two flags now
                        // compose instead of one silently winning.
                        static bool warned = false;
                        if (!warned) {
                            warned = true;
                            LLAMA_LOG_WARN("%s: --load-mode pins the model mapping, but the host-expert `-lme` "
                                    "holes are left PAGEABLE: the tier budget is the reservation, and their device "
                                    "reads are served through the pinned host pool, which wires exactly what it "
                                    "serves.  Dropping the load mode for the hole set keeps `-lme N` meaning N.\n",
                                    __func__);
                        }
                        host_experts_mlock_skipped += n_size;
                    } else if (host_expert_master_mapped()) {
                        // a hole set exists, so this mapping holds tensors that must stay unlocked: grow_to()
                        // locks everything from the mapping base up to its target and would sweep across them,
                        // so pin this tensor's own range instead
                        lmlock->lock_range(weight->offs, n_size);
                    } else {
                        lmlock->grow_to(weight->offs + n_size);
                    }
                }

                // the tensor points directly into the mapping; the page must survive the load
                mark_mmap_used(weight->idx, weight->offs, n_size);
            } else {
                ggml_backend_tensor_set(cur, data, 0, n_size);
                // The tensor now lives in a device (or non-mapping host) buffer, so its backing mmap
                // pages are dead weight during the rest of the load.  Drop them incrementally: a
                // full-file mapping plus the host expert pool otherwise has to be resident at once,
                // which starves a memory-constrained host.  `madvise(MADV_DONTNEED)` is not enough
                // here -- the ROCm runtime re-faults the pages on the next pageable H2D copy -- so the
                // range is munmapped.  Not with `--mlock` (the pages were asked to stay) and not with
                // `check_tensors` (the async validation may still be reading the range).
                if (release_mmap && lmlocks == nullptr && !check_tensors && !lazy.has(cur)) {
                    // never unmap a range a host-pointer tensor points into: a tied embedding is
                    // loaded twice (once mmap-backed, once copied to a device) from the same range
                    bool host_backed = false;
                    for (const auto & r : mmaps_used[weight->idx]) {
                        if (weight->offs < r.second && r.first < weight->offs + n_size) {
                            host_backed = true;
                            break;
                        }
                    }
                    if (!host_backed) {
                        mapping->unmap_fragment(weight->offs, weight->offs + n_size);
                    }
                }
            }
        } else {
            const auto & file = files.at(weight->idx);

            if (store_fill || ggml_backend_buffer_is_host(cur->buffer)) {
                file->seek(weight->offs, SEEK_SET);
                file->read_raw(cur->data, n_size);
                if (store_fill) {
                    host_experts_store_filled += n_size;
                }
                if (check_tensors) {
                    validation_result.emplace_back(std::async(std::launch::async, [cur, n_size] {
                        return std::make_pair(cur, ggml_validate_row_data(cur->type, cur->data, n_size));
                    }));
                }
            } else {
                // If upload_backend is valid load the tensor in chunks to pinned memory and upload the buffers asynchronously to the GPU.
                if (upload_backend) {
                    size_t offset = weight->offs;
                    alignment = file->read_alignment();
                    size_t aligned_offset = offset & ~(alignment - 1);
                    size_t offset_from_alignment = offset - aligned_offset;
                    file->seek(aligned_offset, SEEK_SET);

                    // Calculate aligned read boundaries
                    size_t read_start = aligned_offset;
                    size_t read_end = (offset + n_size + alignment - 1) & ~(alignment - 1);

                    size_t bytes_read = 0;
                    size_t data_read = 0;  // Actual tensor data copied (excluding padding)

                    while (bytes_read < read_end - read_start) {
                        size_t read_size = std::min<size_t>(buffer_size, read_end - read_start - bytes_read);

                        // Align the destination pointer within the pinned buffer
                        uintptr_t ptr_dest_aligned = (reinterpret_cast<uintptr_t>(host_ptrs[buffer_idx]) + alignment - 1) & ~(alignment - 1);

                        // Wait for previous upload to complete before reusing buffer
                        ggml_backend_event_synchronize(events[buffer_idx]);

                        // Read aligned chunk from file
                        file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), read_size);

                        // Calculate actual data portion (excluding alignment padding)
                        uintptr_t ptr_data = ptr_dest_aligned;
                        size_t data_to_copy = read_size;

                        // Skip alignment padding at start of first chunk
                        if (bytes_read == 0) {
                            ptr_data += offset_from_alignment;
                            data_to_copy -= offset_from_alignment;
                        }

                        // Trim alignment padding at end of last chunk
                        if (aligned_offset + bytes_read + read_size > offset + n_size) {
                            data_to_copy -= (read_end - (offset + n_size));
                        }

                        // Async upload actual data to GPU
                        ggml_backend_tensor_set_async(upload_backend, cur,
                                                      reinterpret_cast<void *>(ptr_data), data_read, data_to_copy);
                        ggml_backend_event_record(events[buffer_idx], upload_backend);

                        data_read += data_to_copy;
                        bytes_read += read_size;

                        ++buffer_idx;
                        buffer_idx %= n_buffers;
                    }
                } else {
                    // with direct IO read the aligned range around the tensor and use the data inside it, so no bounce buffer is needed
                    const size_t align          = file->read_alignment();
                    const size_t aligned_offset = weight->offs & ~(align - 1);
                    const size_t pad            = weight->offs - aligned_offset;
                    const size_t read_size      = (pad + n_size + align - 1) & ~(align - 1);
                    const size_t buf_size       = read_size + align - 1;

                    // tensors come biggest-first: shrink the buffer when it gets too large, so peak memory stays close to one tensor
                    if (read_stage == nullptr || read_stage_size < buf_size || read_stage_size > 2*buf_size) {
                        // free the old buffer first, so only one is alive
                        if (read_stage != nullptr) {
                            ggml_host_alloc_free(read_stage);
                            read_stage = nullptr;
                            read_stage_size = 0;
                        }
                        ggml_host_alloc_desc d{};
                        d.scope     = GGML_HOST_ALLOC_SCOPE_DEVICE;
                        d.size      = buf_size;
                        d.alignment = align > 1 ? align : 4096;
                        d.portable  = true;
                        d.mapped    = true;
                        d.tag       = "loader-stage";
                        read_stage = ggml_host_alloc_new(&d);
                        if (read_stage == nullptr) {
                            // the backend cannot register a device-accessible range: keep the old pageable path
                            d.scope = GGML_HOST_ALLOC_SCOPE_PAGEABLE;
                            read_stage = ggml_host_alloc_new(&d);
                        }
                        if (read_stage == nullptr) {
                            throw std::runtime_error(format("failed to allocate a %zu-byte staging buffer", buf_size));
                        }
                        read_stage_size = ggml_host_alloc_size(read_stage);
                    }
                    void * stage_base = ggml_host_alloc_host_ptr(read_stage);
                    uint8_t * read_dst = (uint8_t *) GGML_PAD((uintptr_t) stage_base, align);
                    file->seek(aligned_offset, SEEK_SET);
                    file->read_raw_unsafe(read_dst, read_size);

                    const uint8_t * data = read_dst + pad;
                    ggml_backend_tensor_set(cur, data, 0, n_size);
                    if (check_tensors && !ggml_validate_row_data(cur->type, data, n_size)) {
                        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                    }
                }
            }
        }

        // wip/host-expert-dio-cache Phase 1: record the on-disk source of a host-resident expert tensor
        // (`cur->data` is the pinned master the cache reads).  Inert unless MOE_HOST_POOL_MIB > 0.
        // wip/host-expert-tier: a PINNED master needs no pool -- registering a source would build one beside
        // it (measured: ~9% prefill for nothing, 1 009.4 against 1 105.4 t/s at 2 devices).
        if (cur->data != nullptr && cur->buffer != nullptr && cur->ne[2] > 1 &&
                ggml_backend_buffer_is_host(cur->buffer) &&
                !host_expert_is_pinned(ggml_get_name(cur)) &&
                std::string(ggml_get_name(cur)).find("exps") != std::string::npos) {
            // issue #274: the census needs to know whether the registration REACHED the backend.  A host-expert
            // bank in a pageable buffer whose tensor buffer carries no device (a CPU bdev, or a buffer type the
            // backend does not own) silently registers nothing, and then the pool is never built for it -- so
            // count the eligible tensors and the ones whose buffer names a device.
            host_experts_sourceable++;
            ggml_backend_dev_t src_dev =
                    ggml_backend_buft_get_device(ggml_backend_buffer_get_type(cur->buffer));
            if (src_dev != nullptr) {
                host_experts_sources++;
            }
            ggml_backend_dev_moe_cache_set_host_source(
                    src_dev, cur->data, files.at(weight->idx)->path().c_str(), weight->offs,
                    (int) cur->ne[2], (size_t) cur->nb[2], ggml_nbytes(cur));
        }

        size_done += n_size;
    }

    if (read_stage != nullptr) {
        ggml_host_alloc_free(read_stage);
        read_stage = nullptr;
    }

    // free temporary resources used for async uploads
    for (auto * event : events) {
        ggml_backend_event_synchronize(event);
        ggml_backend_event_free(event);
    }
    for (auto * buf : host_buffers) {
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_free(upload_backend);

    // check validation results
    bool validation_failed = false;
    for (auto & future : validation_result) {
        auto result = future.get();
        if (!result.second) {
            LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(result.first));
            validation_failed = true;
        }
    }
    if (validation_failed) {
        throw std::runtime_error("found tensors with invalid data");
    }

    // check if this is the last call and do final cleanup
    if (size_done >= size_data) {
        // unmap offloaded tensors and metadata
        if (use_mmap) {
            for (uint32_t idx = 0; idx < mappings.size(); idx++) {
                auto & mapping = mappings.at(idx);
                auto used = mmaps_used.at(idx);
                std::sort(used.begin(), used.end());
                size_t pos = 0;
                for (const auto & r : used) {
                    const size_t beg = std::min(r.first,  mapping->size());
                    const size_t end = std::min(r.second, mapping->size());
                    if (beg > pos) {
                        mapping->unmap_fragment(pos, beg);
                    }
                    pos = std::max(pos, end);
                }
                if (pos < mapping->size()) {
                    mapping->unmap_fragment(pos, mapping->size());
                }
            }
        }
        if (progress_callback) {
            // Even though the model is done loading, we still honor
            // cancellation since we need to free allocations.
            return progress_callback(1.0f, progress_callback_user_data);
        }
    }

    return true;
}

std::string llama_model_loader::ftype_name() const {
    return llama_ftype_name(ftype);
}

void llama_model_loader::print_info() const {
    LLAMA_LOG_INFO("%s: file format = %s\n", __func__, llama_file_version_name(fver));
    LLAMA_LOG_INFO("%s: file type   = %s\n", __func__, llama_ftype_name(ftype));
    if (n_bytes < GiB) {
        LLAMA_LOG_INFO("%s: file size   = %.2f MiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0,        n_bytes*8.0/n_elements);
    } else {
        LLAMA_LOG_INFO("%s: file size   = %.2f GiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0/1024.0, n_bytes*8.0/n_elements);
    }
}

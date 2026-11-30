// the preset-only "env" option: repeated keys, per-variable cascade, INI output
#include "preset.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static std::filesystem::path write_ini(const std::string & name, const std::string & contents) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path) << contents;
    return path;
}

static bool throws_on_load(const common_preset_context & ctx, const std::string & contents) {
    const auto path = write_ini("test-preset-bad.ini", contents);
    common_preset global;
    bool threw = false;
    try {
        ctx.load_from_ini(path, global);
    } catch (const std::exception &) {
        threw = true;
    }
    std::filesystem::remove(path);
    return threw;
}

int main() {
    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);

    const auto path = write_ini("test-preset-env.ini",
        "[*]\n"
        "env = GGML_A=global\n"
        "env = GGML_B=global\n"
        "\n"
        "[dense]\n"
        "env = GGML_A=q8ce\n"
        "env = GGML_C=0\n"
        "env = GGML_C=1\n"
        "ctk = q8_0\n"
        "\n"
        "[moe]\n"
        "env = !GGML_B\n"
        "env = GGML_D=x=y\n"
        "\n"
        "[plain]\n"
        "ctk = f16\n");

    common_preset global;
    common_presets presets = ctx.load_from_ini(path, global);
    std::filesystem::remove(path);

    // repeated keys are kept, a repeated name keeps the last value
    assert(global.get_env_entries() == std::vector<std::string>({"GGML_A=global", "GGML_B=global"}));
    assert(presets.at("dense").get_env_entries() == std::vector<std::string>({"GGML_A=q8ce", "GGML_C=1"}));

    // other options are untouched
    std::string val;
    assert(presets.at("dense").get_option("LLAMA_ARG_CACHE_TYPE_K", val) && val == "q8_0");

    // the global section is merged per variable, the model wins
    presets = ctx.cascade(global, presets);
    assert(presets.at("dense").get_env_entries() == std::vector<std::string>({"GGML_A=q8ce", "GGML_B=global", "GGML_C=1"}));
    assert(presets.at("moe").get_env_entries() == std::vector<std::string>({"GGML_A=global", "!GGML_B", "GGML_D=x=y"}));
    assert(presets.at("plain").get_env_entries() == std::vector<std::string>({"GGML_A=global", "GGML_B=global"}));

    // env never becomes a command-line argument
    for (const auto & arg : presets.at("dense").to_args()) {
        assert(arg.find("GGML_") == std::string::npos);
    }

    // one INI line per entry, and the INI reads back the same
    const std::string ini = presets.at("dense").to_ini();
    assert(ini.find("env = GGML_A=q8ce\nenv = GGML_B=global\nenv = GGML_C=1\n") != std::string::npos);
    const auto path2 = write_ini("test-preset-roundtrip.ini", ini);
    common_preset global2;
    const common_presets back = ctx.load_from_ini(path2, global2);
    std::filesystem::remove(path2);
    assert(back.at("dense").get_env_entries() == presets.at("dense").get_env_entries());

    // malformed entries are refused
    assert(throws_on_load(ctx, "[m]\nenv = NOEQUALS\n"));
    assert(throws_on_load(ctx, "[m]\nenv = =value\n"));
    assert(throws_on_load(ctx, "[m]\nenv = 1BAD=x\n"));
    assert(throws_on_load(ctx, "[m]\nenv = BAD-NAME=x\n"));
    assert(throws_on_load(ctx, "[m]\nenv = !NAME=x\n"));
    assert(!throws_on_load(ctx, "[m]\nenv = EMPTY=\n"));

    // "env" is the only option that may be defined repeatedly in a section
    assert(throws_on_load(ctx, "[m]\nctk = f16\nctk = q8_0\n"));
    assert(throws_on_load(ctx, "[m]\nctx-size = 4096\nLLAMA_ARG_CTX_SIZE = 8192\n"));
    assert(!throws_on_load(ctx, "[*]\nctk = f16\n[m]\nctk = q8_0\n")); // different sections are fine
    assert(!throws_on_load(ctx, "[m]\nversion = 1\nversion = 2\n"));   // version is skipped

    printf("test-preset: ok\n");
    return 0;
}

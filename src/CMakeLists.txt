llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-context-seams.cpp
    llama-context-mask.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-expert-tier.cpp
    llama-expert-gtt.cpp
    llama-kv-cache.cpp
    llama-kv-region.cpp
    llama-kv-mask.cpp
    llama-kv-park.cpp
    llama-lazy-reader.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-state-pipe.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-loader-mlock.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    llama-vocab-regex.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

if (LLAMA_ALL_WARNINGS AND NOT MSVC)
    # -Wshadow catches the dangerous "declaration shadows a local variable" class in src/ (the
    # mask-chain bug of 2026-09-11 was one).  GCC's -Wshadow additionally reports the ubiquitous
    # "declaration shadows a member" constructor idiom and "hides constructor", which the delivery
    # does not police and which the container build (GCC host compiler) surfaced by the thousand;
    # -Wshadow=local keeps the dangerous local-shadow class and drops that member/global output.
    #
    # clang has no =local form: plain -Wshadow there also reports every upstream "local or parameter
    # named after the field it belongs to" (`mctx`, `params`, `n_embd`, `n_kv`, ... -- 100+ sites across
    # src/ and src/models/) as well as the `ml` member/parameter idiom.  The delivery deliberately keeps
    # upstream's identifiers (renaming them re-skins every re-base conflict for no correctness gain:
    # TODO #101) and picks up upstream's own fixes on the weekly re-base, so it does not police that
    # class on clang.  Keep -Wshadow on the files this delivery ADDS (where a new shadow is a defect,
    # as it was in the 2026-09-11 finding) and leave it off elsewhere on clang; the container build
    # (GCC) still has -Wshadow=local over the whole target.
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(llama PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wshadow=local>)
    else()
        target_compile_options(llama PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wno-shadow>)
        set_source_files_properties(llama-lazy-reader.cpp PROPERTIES COMPILE_OPTIONS "-Wshadow")
    endif()
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

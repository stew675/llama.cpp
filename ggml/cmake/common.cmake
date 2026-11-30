function(ggml_get_flags CCID CCVER)
    set(C_FLAGS "")
    set(CXX_FLAGS "")

    if (CCID MATCHES "Clang" OR CCID MATCHES "IntelLLVM")
        set(C_FLAGS   -Wunreachable-code-break -Wunreachable-code-return)
        set(CXX_FLAGS -Wunreachable-code-break -Wunreachable-code-return -Wmissing-prototypes -Wextra-semi)

        if (CCID STREQUAL "IntelLLVM")
            # for Intel DPC++ and LLVM SYCL, using debug does not disable optimization
            list(APPEND C_FLAGS    -Rno-debug-disables-optimization)
            list(APPEND CXX_FLAGS  -Rno-debug-disables-optimization)
        endif()

        if (
            (CCID STREQUAL "Clang"      AND CCVER VERSION_GREATER_EQUAL 3.8.0) OR
            (CCID STREQUAL "AppleClang" AND CCVER VERSION_GREATER_EQUAL 7.3.0)
        )
            list(APPEND C_FLAGS -Wdouble-promotion)
        endif()
    elseif (CCID STREQUAL "GNU")
        set(C_FLAGS   -Wdouble-promotion)
        set(CXX_FLAGS -Wno-array-bounds)

        if (CCVER VERSION_GREATER_EQUAL 8.1.0)
            list(APPEND CXX_FLAGS -Wextra-semi)
        endif()
    endif()

    set(GF_C_FLAGS   ${C_FLAGS}   PARENT_SCOPE)
    set(GF_CXX_FLAGS ${CXX_FLAGS} PARENT_SCOPE)
endfunction()

function(ggml_get_system_arch)
    if (CMAKE_OSX_ARCHITECTURES      STREQUAL "arm64" OR
        CMAKE_GENERATOR_PLATFORM_LWR STREQUAL "arm64" OR
        (CMAKE_GENERATOR_PLATFORM_LWR STREQUAL "arm64ec" AND MSVC AND NOT CMAKE_C_COMPILER_ID STREQUAL "Clang") OR
        (NOT CMAKE_OSX_ARCHITECTURES AND NOT CMAKE_GENERATOR_PLATFORM_LWR AND
            CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm.*|ARM64)$"))
        set(GGML_SYSTEM_ARCH "ARM" PARENT_SCOPE)
    elseif (CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64" OR
            CMAKE_GENERATOR_PLATFORM_LWR MATCHES "^(x86_64|i686|amd64|x64|win32)$" OR
            (NOT CMAKE_OSX_ARCHITECTURES AND NOT CMAKE_GENERATOR_PLATFORM_LWR AND
            CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|i686|AMD64|amd64)$"))
        set(GGML_SYSTEM_ARCH "x86" PARENT_SCOPE)
    elseif (${CMAKE_SYSTEM_PROCESSOR} MATCHES "ppc|power")
        set(GGML_SYSTEM_ARCH "PowerPC" PARENT_SCOPE)
    elseif (${CMAKE_SYSTEM_PROCESSOR} MATCHES "loongarch64")
        set(GGML_SYSTEM_ARCH "loongarch64"  PARENT_SCOPE)
    elseif (${CMAKE_SYSTEM_PROCESSOR} MATCHES "riscv64")
        set(GGML_SYSTEM_ARCH "riscv64" PARENT_SCOPE)
    elseif (${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
        set(GGML_SYSTEM_ARCH "s390x" PARENT_SCOPE)
    else()
        set(GGML_SYSTEM_ARCH "UNKNOWN" PARENT_SCOPE)
    endif()
endfunction()

# Determines which FlashAttention kernel template instances to compile, returns them in OUT_SRCS.
# upstream 94a1e4b72 renamed this from ggml_cuda_fattn_vec_instances and folded the tile + mma instance
# globs in; the delivery's `iq4_nl` (its native IQ4_NL K/V read) is kept in FA_TYPES.
function(ggml_cuda_fattn_instances DIR OUT_SRCS)
    # r443: seven types, not nine.  Q4_1 and Q5_0 are RETIRED -- both are measured to be dominated by their
    # neighbours (q4_1 by iq4_nl: 11 % more KV for a 34 % higher KLD at depth; q5_0 by q5_1: smaller,
    # better quality, 2.4 % faster decode at d98304; benchmarks/2026-12-05-kv-type-size-speed-quality.md) and
    # neither has had an instance compiled by the default list for several releases.  Their instantiation
    # files are gone, so asking for one here is now a configure error that names the valid set rather than a
    # later "template instance does not exist".  A `-ctk q4_1` / `-ctv q5_0` CACHE still works at run time:
    # with no instance the family stages both operands to F16 and warns, which is what it already did.
    set(FA_TYPES q4_0 q5_1 q8_0 iq4_nl bf16 f16 f8_e4m3)

    # The tile family's set, DERIVED from the same rule the tile dispatcher implements rather than listed
    # again: `ggml_cuda_fattn_tile_type_op` has one K/V type parameter and can only name a DIAGONAL pair,
    # and its native-dequant arms cover every type above EXCEPT f8_e4m3 (no f8 native arm, and no
    # BF16/F16 mapping for it).  Every other combination falls to the F16 staging path in this family, so
    # it needs no tile TU.  `template-instances/generate_cu_files.py`'s TILE_TYPES_KV derives the same set;
    # a tree that disagrees fails HERE (a required TU is missing) or in the preserve check (a TU nothing
    # can select).  optional block 0101 (mixed K/V) is the one exception: it ships dedicated
    # `fattn-tile-instance-dkq256-dv256-q8_0-<type_v>.cu` TUs, so the glob below still picks them up when
    # the build lists its pair.
    set(FA_TILE_TYPES "")
    foreach (TYPE IN LISTS FA_TYPES)
        if (NOT TYPE STREQUAL "f8_e4m3")
            list(APPEND FA_TILE_TYPES ${TYPE})
        endif()
    endforeach()

    string(TOLOWER "${GGML_CUDA_FA_QUANTS}" FA_QUANTS)
    string(STRIP   "${FA_QUANTS}" FA_QUANTS)
    if (GGML_CUDA_FA_ALL_QUANTS)
        message(WARNING "GGML_CUDA_FA_ALL_QUANTS is deprecated, use GGML_CUDA_FA_QUANTS=all instead")
        set(FA_QUANTS all)
    endif()
    if (NOT FA_QUANTS)
        message(FATAL_ERROR "GGML_CUDA_FA_QUANTS must not be empty")
    endif()

    if (FA_QUANTS STREQUAL "all")
        set(FA_COMBINATIONS "")
        foreach (TYPE_V IN LISTS FA_TYPES)
            foreach (TYPE_K IN LISTS FA_TYPES)
                list(APPEND FA_COMBINATIONS ${TYPE_K}-${TYPE_V})
            endforeach()
        endforeach()
    else()
        set(FA_COMBINATIONS f16-f16)

        string(REPLACE "," ";" FA_SELECTED "${FA_QUANTS}")
        foreach (COMBINATION IN LISTS FA_SELECTED)
            string(STRIP   "${COMBINATION}" COMBINATION)
            if (NOT COMBINATION MATCHES "^([a-z0-9_]+)-([a-z0-9_]+)$")
                message(FATAL_ERROR "GGML_CUDA_FA_QUANTS: \"${COMBINATION}\" is not \"all\" or a <type_K>-<type_V> combination")
            endif()
            set(TYPE_K ${CMAKE_MATCH_1})
            set(TYPE_V ${CMAKE_MATCH_2})
            foreach (TYPE ${TYPE_K} ${TYPE_V})
                if (NOT TYPE IN_LIST FA_TYPES)
                    message(FATAL_ERROR
                        "GGML_CUDA_FA_QUANTS: unknown type \"${TYPE}\" in \"${COMBINATION}\", must be one of: ${FA_TYPES}")
                endif()
            endforeach()
            list(APPEND FA_COMBINATIONS ${TYPE_K}-${TYPE_V})
        endforeach()
    endif()
    list(REMOVE_DUPLICATES FA_COMBINATIONS)

    string(REPLACE ";" "," FA_QUANTS_DEFINE "${FA_QUANTS}")
    set_property(SOURCE "${DIR}/ggml-cuda.cu" APPEND PROPERTY COMPILE_DEFINITIONS GGML_CUDA_FA_QUANTS="${FA_QUANTS_DEFINE}")
    foreach (TYPE_V IN LISTS FA_TYPES)
        foreach (TYPE_K IN LISTS FA_TYPES)
            if ("${TYPE_K}-${TYPE_V}" IN_LIST FA_COMBINATIONS)
                set(COMPILED 1)
            else()
                set(COMPILED 0)
            endif()
            string(TOUPPER "GGML_CUDA_FA_${TYPE_K}_${TYPE_V}" COMBINATION_DEF)
            set_property(SOURCE "${DIR}/fattn.cu" "${DIR}/fattn-tile.cu" "${DIR}/fattn-rdna-policy.cu" APPEND PROPERTY COMPILE_DEFINITIONS ${COMBINATION_DEF}=${COMPILED})
        endforeach()
    endforeach()

    message(STATUS "FlashAttention K-V type combinations: ${FA_COMBINATIONS}")

    set(SRCS "")
    foreach (COMBINATION IN LISTS FA_COMBINATIONS)
        set(SRC "${DIR}/template-instances/fattn-vec-instance-${COMBINATION}.cu")
        if (NOT EXISTS "${SRC}")
            message(FATAL_ERROR "FlashAttention template instance \"${SRC}\" does not exist")
        endif()
        list(APPEND SRCS "${SRC}")

        # typed instances: the tile, vec AND mma kernels are each instantiated per (type_K, type_V)
        # pair (upstream 94a1e4b72's form, carrying the delivery's whole type set).  D104's decision
        # (option 1, the maintainer's priority) is typed instances for both families, so the mma
        # family's runtime K/V dispatch is gone with its untyped names -- its files carry the
        # combination like the others, and per-pair instances cost ~+50 % of the mma compile volume
        # (D104-PORT.md's measured table), which the priority explicitly accepts.
        #
        # r443: the tile family asks for a TU only for a combination it can actually select
        # (FA_TILE_TYPES, above).  A mixed pair has no tile instance in the delivery, so the glob is
        # appended unconditionally but the "must exist" check is scoped -- optional 0101's dedicated
        # dkq256 mixed TUs are still appended when the build lists their pair.
        string(REPLACE "-" ";" FA_PAIR "${COMBINATION}")
        list(GET FA_PAIR 0 FA_TK)
        list(GET FA_PAIR 1 FA_TV)
        file(GLOB TILE_SRCS "${DIR}/template-instances/fattn-tile-instance-${COMBINATION}*.cu")
        if ("${FA_TK}" STREQUAL "${FA_TV}" AND FA_TK IN_LIST FA_TILE_TYPES AND NOT TILE_SRCS)
            message(FATAL_ERROR "FlashAttention: no tile instance TU for ${COMBINATION}")
        endif()
        list(APPEND SRCS ${TILE_SRCS})
        file(GLOB MMA_SRCS "${DIR}/template-instances/fattn-mma-f16-instance-${COMBINATION}-ncols1_*.cu")
        if (NOT MMA_SRCS)
            message(FATAL_ERROR "FlashAttention: no mma instance TUs for ${COMBINATION}")
        endif()
        list(APPEND SRCS ${MMA_SRCS})
        # the delivery's RDNA4 band variants (the band's own 64-column block, and the q8_0
        # fetch-ahead kernels), each its own TU
        file(GLOB BAND_SRCS "${DIR}/template-instances/fattn-mma-f16-band-${COMBINATION}-*.cu")
        list(APPEND SRCS ${BAND_SRCS})
    endforeach()

    # the padded GQA-6 fold: an INSTANTIATION of its own (T-35), not a copy of the tile kernel
    file(GLOB GQA6_SRCS "${DIR}/template-instances/fattn-tile-gqa6-fold-*.cu")
    list(APPEND SRCS ${GQA6_SRCS})

    set(${OUT_SRCS} ${SRCS} PARENT_SCOPE)
endfunction()

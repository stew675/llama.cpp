if (NOT EXISTS $ENV{ROCM_PATH})
    if (NOT EXISTS /opt/rocm)
        set(ROCM_PATH /usr)
    else()
        set(ROCM_PATH /opt/rocm)
    endif()
else()
    set(ROCM_PATH $ENV{ROCM_PATH})
endif()

list(APPEND CMAKE_PREFIX_PATH  ${ROCM_PATH})
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}/lib64/cmake")

if (NOT DEFINED CMAKE_HIP_FLAGS_DEBUG)
    set(CMAKE_HIP_FLAGS_DEBUG "-g -Xarch_device -O2 -Xarch_host -O0")
endif()

# CMake on Windows doesn't support the HIP language yet
if (WIN32)
    set(CXX_IS_HIPCC TRUE)
else()
    string(REGEX MATCH "hipcc(\.bat)?$" CXX_IS_HIPCC "${CMAKE_CXX_COMPILER}")
endif()

if (CXX_IS_HIPCC)
    if (LINUX)
        if (NOT ${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
            message(WARNING "Only LLVM is supported for HIP, hint: CXX=/opt/rocm/llvm/bin/clang++")
        endif()

        message(WARNING "Setting hipcc as the C++ compiler is legacy behavior."
                " Prefer setting the HIP compiler directly. See README for details.")
    endif()
else()
    # Forward (AMD)GPU_TARGETS to CMAKE_HIP_ARCHITECTURES.
    if(AMDGPU_TARGETS AND NOT GPU_TARGETS)
        set(GPU_TARGETS ${AMDGPU_TARGETS})
    endif()
    if(GPU_TARGETS AND NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES ${GPU_TARGETS})
    endif()
    cmake_minimum_required(VERSION 3.21)
    enable_language(HIP)
    # CMake's Linux Clang-HIP module does not opt into compiler-generated dependency
    # files (the Windows module does), so HIP compile rules pass no -MD/-MF and
    # ccache's depend mode has no depfile to hash: it falls back to the host-only -E
    # stream, and a device-only edit can hit a stale object (issue #659).  Turn on
    # compiler depfiles for HIP; CMake supplies CMAKE_DEPFILE_FLAGS_HIP (-MD/-MT/-MF).
    if (NOT DEFINED CMAKE_HIP_DEPENDS_USE_COMPILER)
        set(CMAKE_HIP_DEPENDS_USE_COMPILER TRUE)
    endif()
    if (NOT DEFINED CMAKE_HIP_DEPFILE_FORMAT)
        set(CMAKE_HIP_DEPFILE_FORMAT gcc)
    endif()
endif()

find_package(hip     REQUIRED)
find_package(hipblas REQUIRED)
find_package(rocblas REQUIRED)

if (GGML_HIP_RCCL)
    find_package(rccl REQUIRED)
endif()

if (${hip_VERSION} VERSION_LESS 6.3)
    message(FATAL_ERROR "At least ROCM/HIP V6.3 is required")
endif()

message(STATUS "HIP and hipBLAS found")

file(GLOB   GGML_HEADERS_ROCM "../ggml-cuda/*.cuh")
list(APPEND GGML_HEADERS_ROCM "../../include/ggml-cuda.h")

file(GLOB   GGML_SOURCES_ROCM "../ggml-cuda/*.cu")
# NOTE (re-base, D104): the delivery's build-order block (hoist the 512-head mma instances to the front
# of the source list) has no target here any more -- upstream 94a1e4b72 folds every head size into the
# per-(type_K,type_V,ncols) typed TU, which ggml_cuda_fattn_instances() globs in.  Build order only; no
# runtime behaviour was carried by it.
file(GLOB   SRCS "../ggml-cuda/template-instances/mmq*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../ggml-cuda/template-instances/mmf*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})

ggml_cuda_fattn_instances(${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda SRCS)
list(APPEND GGML_SOURCES_ROCM ${SRCS})

# ---- COLD-BUILD ORDER (r403, build-order only) ---------------------------------------------------
# A HIP TU's device-codegen step is ONE single-threaded clang -> ld.lld invocation and its cost is wildly
# uneven: measured on gfx1201 / ROCm 10.2.0 with CCACHE_DISABLE=1 and -j1, `mmvf.cu` is 256 s (43.9 MB
# object), a shipped `fattn-tile-instance-*.cu` is 92 s (16-18 MB from a tiny source) and `mmvq.cu` 88 s,
# against a whole-target mean of ~19 s (261 HIP TUs, 5037 CPU-s).  Both generators dispatch a target's
# object rules in SOURCE-LIST order, and the globs above put every template instance last and `mmvf.cu`
# 65th of 267, so a long pole starts only when a job slot happens to free and then owns the tail of the
# build: a cold `ggml-hip` target measured 5m29 wall against a 5037/24 = 3m30 load bound.  Longest-first
# is the textbook schedule for that, so the measured long poles go to the FRONT.  Build order only: no
# source moves, no flags, no runtime behaviour (r403, `WORKLOG.md`).
#
# Add a name here only with its measured cost (and the box, ROCm line and `-j`); the list is a schedule,
# not a preference.
function(ggml_hip_order_sources var)
    set(_poles
        "ggml-cuda/mmvf\\.cu$"
        "template-instances/fattn-tile-instance-"
        "ggml-cuda/mmvq\\.cu$")
    set(_ordered "")
    set(_rest ${${var}})
    foreach(_pat IN LISTS _poles)
        set(_next "")
        foreach(_src IN LISTS _rest)
            if (_src MATCHES "${_pat}")
                list(APPEND _ordered "${_src}")
            else()
                list(APPEND _next "${_src}")
            endif()
        endforeach()
        set(_rest "${_next}")
    endforeach()
    list(APPEND _ordered ${_rest})
    set(${var} "${_ordered}" PARENT_SCOPE)
endfunction()

ggml_hip_order_sources(GGML_SOURCES_ROCM)

ggml_add_backend_library(ggml-hip
                         ${GGML_HEADERS_ROCM}
                         ${GGML_SOURCES_ROCM}
                        )

target_compile_options(ggml-hip PRIVATE "-include" "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/device-pass.h")

# ---- PER-ARCH BACKEND VARIANT (r401) -------------------------------------------------------------
# A fat multi-arch HIP backend library cannot link past ~2 GiB: x86-64 has no 64-bit TLS relocation, so
# `.got` must stay within +-2 GiB of every TLS-referencing instruction, and the ARCH COUNT is what pushes
# it out (measured: 757 MB per 2 arches, ~351 MB of device bundle per arch, GOTTPOFF overflow at 8;
# `INVARIANTS.md` r401).  So an image ships ONE backend library per arch (`libggml-hip-gfx1201.so`, ...)
# and `ggml_backend_load_all_variants()` loads every one that can serve a visible device.
#
# Each library therefore records the arch list it was compiled for, and `ggml_backend_cuda_reg()` exposes
# only the devices in that list (`ggml_cuda_device_served()`), so N variant libraries coexist in one
# process -- one registry per architecture, which is what lets a server mix 3 architectures.
#
# A one-arch source build gets the define too (correct: that library serves that arch only).  A build
# that sets no arch list gets none, and the library serves every device it can enumerate -- the pre-r401
# behaviour, which is what an arch-agnostic (all-arch) build wants.
set(GGML_CUDA_DEVICE_ARCHES_CSV "")
if (CMAKE_HIP_ARCHITECTURES)
    string(JOIN "," GGML_CUDA_DEVICE_ARCHES_CSV ${CMAKE_HIP_ARCHITECTURES})
elseif (AMDGPU_TARGETS)
    string(JOIN "," GGML_CUDA_DEVICE_ARCHES_CSV ${AMDGPU_TARGETS})
elseif (GPU_TARGETS)
    string(JOIN "," GGML_CUDA_DEVICE_ARCHES_CSV ${GPU_TARGETS})
endif()
if (GGML_CUDA_DEVICE_ARCHES_CSV)
    message(STATUS "HIP backend device arch list: ${GGML_CUDA_DEVICE_ARCHES_CSV}")
    add_compile_definitions(GGML_CUDA_DEVICE_ARCHES="${GGML_CUDA_DEVICE_ARCHES_CSV}")
endif()

# The arch probe: HIP's runtime API and NO device code, so it registers no fat binary and can be opened
# and closed while backend libraries are loaded.  `ggml_backend_load_all_variants()` asks it which
# architectures are visible and then opens ONLY `libggml-hip-<arch>.so` for those -- never a candidate
# "to find out".  Built only when the backends are dynamic libraries, which is the only configuration
# that has variants to choose between.
if (GGML_BACKEND_DL AND NOT CXX_IS_HIPCC)
    add_library(ggml-hip-arch SHARED arch-probe.cpp)
    target_link_libraries(ggml-hip-arch PRIVATE hip::host)
    set_target_properties(ggml-hip-arch PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        OUTPUT_NAME ggml-hip-arch)
endif()

# TODO: do not use CUDA definitions for HIP
if (NOT GGML_BACKEND_DL)
    target_compile_definitions(ggml PUBLIC GGML_USE_CUDA)
endif()

add_compile_definitions(GGML_USE_HIP)

# GGML_USE_HIP must also be visible to the main libraries: src/llama-arch.cpp's
# qwen4exp tensor-split gate reads it.  ggml_add_backend() only publishes the
# GGML_USE_<backend> macro on the `ggml` target when GGML_BACKEND_DL is OFF, so
# a dynamic-backend build (e.g. the published containers) would otherwise
# compile that gate as HIP-absent and reject `-sm tensor` for qwen4exp even
# though the HIP backend is built.  Publishing it here covers both cases; the
# static build already got it from ggml_add_backend(HIP).
target_compile_definitions(ggml PUBLIC GGML_USE_HIP)

if (GGML_CUDA_FORCE_MMQ)
    add_compile_definitions(GGML_CUDA_FORCE_MMQ)
endif()

if (GGML_CUDA_FORCE_CUBLAS)
    add_compile_definitions(GGML_CUDA_FORCE_CUBLAS)
endif()

if (GGML_CUDA_NO_PEER_COPY)
    add_compile_definitions(GGML_CUDA_NO_PEER_COPY)
endif()

if (GGML_HIP_GRAPHS)
    add_compile_definitions(GGML_HIP_GRAPHS)
endif()

if (GGML_HIP_NO_VMM)
    add_compile_definitions(GGML_HIP_NO_VMM)
endif()

# RDNA3_0 (gfx1100-1103) escapes for three default-on, measured kernel wins whose arithmetic is NOT
# bit-identical to the kernel it replaced, so each moves that arch's greedy text once: the dense Q5_K
# 32-element mmvq dot product (GitHub issue #403), the head-256 upstream-#31746 flash-attention
# prefill row (GitHub issue #401), and the iq4_nl KV dequant in-register loader (PR #619).  Consumed by
# vecdotq.cuh / mmvq.cu, fattn-mma-f16.cuh and fattn-common.cuh.  All three default OFF, i.e. the fast
# path is the default; see ENVIRONMENT.md.
if (GGML_HIP_RDNA3_Q5K_DENSE_VDR2)
    add_compile_definitions(GGML_HIP_RDNA3_Q5K_DENSE_VDR2)
endif()

if (GGML_HIP_FA_RDNA3_Q256_REG)
    add_compile_definitions(GGML_HIP_FA_RDNA3_Q256_REG)
endif()

if (GGML_HIP_RDNA3_IQ4NL_SCALAR)
    add_compile_definitions(GGML_HIP_RDNA3_IQ4NL_SCALAR)
endif()

if (GGML_HIP_RCCL)
    add_compile_definitions(GGML_USE_NCCL) # RCCL has the same interface as NCCL.
endif()

if (GGML_HIP_EXPORT_METRICS)
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Rpass-analysis=kernel-resource-usage --save-temps")
endif()

# Silence the "loop not unrolled" flood from the FlashAttention kernels.
# AMDGPU clang's loop-unroll pass reports every bare `#pragma unroll` it cannot
# honour, and `fattn-mma-f16.cuh` has several on runtime-bounded loops (the
# K/V staging loop and the sparse combine path).  That is upstream noise, but
# the delivery's native-KV arms instantiate the whole WMMA kernel once per KV
# type per instance TU, which multiplies it into ~10k warning lines per clean
# build.  The pragmas are advisory hints, the pass already failed, and the code
# is unaffected, so keep `-Wpass-failed` off for the HIP build only (the flag is
# a Clang/AMDGPU one; the CUDA toolchains do not emit this diagnostic).
set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Wno-pass-failed")

if (NOT GGML_CUDA_FA)
    add_compile_definitions(GGML_CUDA_NO_FA)
endif()

if (CXX_IS_HIPCC)
    set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES LANGUAGE CXX)
    if (WIN32 AND CMAKE_BUILD_TYPE STREQUAL "Debug")
        # CMake on Windows doesn't support the HIP language yet.
        # Therefore we workaround debug build's failure on HIP backend this way.
        set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES COMPILE_FLAGS "-O2 -g")
    endif()
    target_link_libraries(ggml-hip PRIVATE hip::device)
else()
    set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES LANGUAGE HIP)
endif()

if (GGML_STATIC)
    message(FATAL_ERROR "Static linking not supported for HIP/ROCm")
endif()

if (GGML_HIP_RCCL)
    target_link_libraries(ggml-hip PRIVATE ggml-base roc::rccl)
endif()

target_link_libraries(ggml-hip PRIVATE ggml-base hip::host roc::rocblas roc::hipblas)

# Direct ROCr/HSA SDMA copies serve the streamed KV-stage fills (block 0014), so the HIP backend
# depends on the HSA runtime directly.  A shared library inherits it through libamdhip64's runtime
# dependency, but a static project-library build does not: the executable's link line must name
# libhsa-runtime64 or the linker refuses the archive's HSA symbols (issue #610).  The HSA calls are
# compiled only under Linux, so the dependency is declared there only.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(hsa-runtime64 REQUIRED)
    target_link_libraries(ggml-hip PRIVATE hsa-runtime64::hsa-runtime64)
endif()

# ---- CROSS-ARCHITECTURE COLLECTIVE MODULE (issue #453, TODO #456; wip/mixed-ce-allreduce sec 14) ------------
# One module that holds ONLY the collective's kernels, for EVERY architecture in the image's arch list, so a
# `-sm tensor` split that spans per-arch backend libraries can run its all-reduce without RCCL and without a
# hand-built fat library.  A per-arch library is ~350 MB of device code and cannot grow past ~2 GiB of TLS
# relocations (INVARIANTS.md r401); this module is ~700 KiB for eleven arches, because the collective is all it
# carries (measured, wip/mixed-ce-allreduce README sec 14.1).
#
# It is NOT a backend and the loader must never see it as one: `multi-ar.cu` has no `ggml_backend_init`, no
# `ggml_backend_score` and no registry entry, and the file name is outside the `libggml-<backend>-*` pattern
# (an arch-less candidate that matches it is opened on every start -- sec 14.1 finding (a)).  The comm layer opens
# it privately, and only for a mixed split.
#
# Sources: this directory's `multi-ar.cu` (the ABI, the module's own host helpers, its allocator) plus the
# DELIVERY's own `allreduce-hip.cu` -- the same source the fused pipeline is built from, so the arithmetic cannot
# drift between the two.  Only the dynamic-backend configuration needs it (the published image), which is also the
# only one where a split can span libraries; a static backend build ships no module and the comm layer falls back
# to its per-rank exchange.
if (GGML_BACKEND_DL AND NOT CXX_IS_HIPCC)
    add_library(ggml-multi-ar SHARED
        multi-ar.cu
        ../ggml-cuda/allreduce-hip.cu
    )
    set_source_files_properties(multi-ar.cu ../ggml-cuda/allreduce-hip.cu PROPERTIES LANGUAGE HIP)
    # The module carries the collective's CORE, not the delivery's backend entry points: it has no
    # `ggml_backend_t` and no backend allocator, and leaving a reference to either is the coupling it removes.
    target_compile_definitions(ggml-multi-ar PRIVATE GGML_MULTI_AR_NO_BACKEND_ENTRY)
    target_include_directories(ggml-multi-ar PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    # `--no-undefined` is the check, not a detail: without it the link SUCCEEDS with the four host helpers the
    # collective expects from a backend library left unresolved, and the module then binds them to whichever
    # per-arch library happens to be loaded -- the coupling this module exists to remove, and the symbol class
    # `scripts/check-shlib-symbols.sh` fails (sec 14.1 finding (b)).  On Windows the same guarantee IS the linker's
    # default (an unresolved external is an error), and neither `-Wl,` nor `stdc++` is an option there -- the CRT
    # supplies the C++ runtime -- so the contract is stated per platform instead of assumed.
    if (WIN32)
        target_link_libraries(ggml-multi-ar PRIVATE ggml-base hip::host)
    else()
        target_link_options(ggml-multi-ar PRIVATE
            -Wl,--no-undefined
            -Wl,--no-allow-shlib-undefined
        )
        # libstdc++ is explicit because `--no-undefined` refuses the C++ runtime symbols the collective's source
        # uses (its exceptions and `std::vector`); the backend library gets them from its own link line.
        target_link_libraries(ggml-multi-ar PRIVATE ggml-base hip::host stdc++)
    endif()
    set_target_properties(ggml-multi-ar PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        OUTPUT_NAME ggml-multi-ar
    )
    # The module's kernels are compiled for the arch list (all of it), which is what makes ONE module serve every
    # rank of a mixed split.  `CMAKE_HIP_ARCHITECTURES` is the image's `ROCM_DOCKER_ARCH` in a per-arch loop build.
endif()

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "common-rdna-dev.cuh"
#include "fattn-common.cuh"

// nbatch_fa == number of KQ rows to process per iteration
// nbatch_K == number of K columns to load in parallel for KQ calculation

// TODO optimize kernel parameters for FP16 NVIDIA (P100)
// TODO optimize kernel parameters for head sizes 40, 72, 80, 96, 112

// The ROCm compiler cannot handle templating in __launch_bounds__.
// As a workaround, define a macro to package the kernel parameters as uint32_t:
#define GGML_CUDA_FATTN_TILE_CONFIG_CASE(DKQ_, DV_, ncols_, nthreads, occupancy, nbatch_fa, nbatch_K) \
    if (DKQ == (DKQ_) && DV == (DV_) && ncols == (ncols_)) {                                          \
        static_assert((nthreads)          <= 512, "bad nthreads");                                    \
        static_assert((occupancy)         <=   8, "bad occupancy");                                   \
        static_assert((nbatch_fa)         <= 256, "bad nbatch_fa");                                   \
        static_assert((nbatch_K)          <= 256, "bad nbatch_K");                                    \
        return ((nthreads) << 0) | ((occupancy) << 10) | ((nbatch_fa) << 14) | ((nbatch_K) << 23);    \
    }                                                                                                 \

static constexpr __host__ __device__ uint32_t ggml_cuda_fattn_tile_get_config_nvidia_fp16(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  2, 128, 3, 128,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  4, 128, 2, 128,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  8, 128, 3, 128,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40, 16, 256, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40, 32, 256, 2,  64,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64,  8, 256, 3, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64, 16, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72,  2, 128, 2,  64,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72,  4, 128, 3, 128,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72,  8, 256, 2,  64,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72, 16, 256, 2,  64,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72, 32, 256, 2,  64,  72)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80,  2, 128, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80,  4, 128, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80,  8, 256, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80, 16, 256, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80, 32, 256, 2, 128,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96,  2,  64, 2,  64,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96,  4, 128, 2,  64,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96,  8, 256, 2,  64,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96, 16, 256, 2,  64,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96, 32, 256, 2, 128,  24)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112,  2, 128, 3,  64,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112,  4, 128, 2,  64,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112,  8, 256, 3,  64, 112)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112, 16, 256, 2,  32, 112)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112, 32, 256, 2, 128,  56)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 16, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128, 16, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256, 16, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(320, 256, 16, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512, 16, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512, 16, 256, 2,  64,  64)

    return 0;
}

static constexpr __host__ __device__ uint32_t ggml_cuda_fattn_tile_get_config_nvidia_fp32(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  2,  64, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  4, 128, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  8, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40, 16, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40, 32, 256, 2,  32,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64,  2, 128, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64,  4, 128, 3,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64,  8, 128, 3,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64, 16, 128, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72,  2,  64, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72,  4, 128, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72,  8, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72, 16, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72, 32, 256, 2,  32,  72)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80,  2,  64, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80,  4, 128, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80,  8, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80, 16, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80, 32, 256, 2,  32,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96,  2,  64, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96,  4, 128, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96,  8, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96, 16, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96, 32, 256, 2,  32,  48)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112,  2,  64, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112,  4, 128, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112,  8, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112, 16, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112, 32, 256, 2,  32,  56)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  2, 128, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  4, 128, 3,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  8, 128, 3,  64, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 16, 128, 3,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128,  2, 128, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128,  4, 128, 3,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128,  8, 256, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128, 16, 256, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128, 32, 256, 2,  32,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  2, 128, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  4, 128, 3,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  8, 256, 2,  32, 256)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256, 16, 256, 2,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256, 32, 256, 2,  32,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(320, 256, 16, 256, 2,  32,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  2,  64, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  4, 128, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  8, 256, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512, 16, 256, 2,  32,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512,  4, 128, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512,  8, 256, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512, 16, 256, 2,  32,  64)

    return 0;
}

static constexpr __host__ __device__ uint32_t ggml_cuda_fattn_tile_get_config_amd(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  2,  64, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  4, 128, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  8, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40, 16, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40, 32, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40, 64, 256, 2,  32,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64,  2,  64, 3,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64,  4, 128, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64,  8, 128, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64, 16, 256, 2, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64, 32, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64, 64, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72,  2,  64, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72,  4, 128, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72,  8, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72, 16, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72, 32, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72, 64, 256, 2,  32,  72)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80,  2,  64, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80,  4, 128, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80,  8, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80, 16, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80, 32, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80, 64, 256, 2,  32,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96,  2,  64, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96,  4, 128, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96,  8, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96, 16, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96, 32, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96, 64, 256, 2,  32,  48)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112,  2,  64, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112,  4, 128, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112,  8, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112, 16, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112, 32, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112, 64, 256, 2,  32,  56)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  2, 256, 2, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  4, 128, 2,  64, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  8, 256, 2,  64, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 16, 256, 2,  64, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 32, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 64, 256, 2,  64,  32)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128,  2, 256, 2, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128,  4, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128, 16, 256, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128, 32, 256, 2,  32,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  2, 256, 2, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  4, 256, 2,  64, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  8, 256, 2,  64, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256, 16, 256, 2,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256, 32, 256, 2,  32, 128)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(320, 256, 32, 512, 1, 128,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512, 16, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512, 32, 512, 1, 128,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512, 16, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512, 32, 512, 1, 128,  64)

    return 0;
}

static constexpr __host__ __device__ uint32_t ggml_cuda_fattn_tile_get_config_amd_rdna(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  2,  64, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  4, 128, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  8, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40, 16, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40, 32, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40, 64, 256, 2,  32,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64,  2,  64, 8,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64,  4,  64, 8,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64,  8, 128, 5, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64, 16, 128, 5, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64, 32, 128, 4,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 64,  64, 64, 128, 5,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72,  2,  64, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72,  4, 128, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72,  8, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72, 16, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72, 32, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 72,  72, 64, 256, 2,  32,  72)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80,  2,  64, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80,  4, 128, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80,  8, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80, 16, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80, 32, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 80,  80, 64, 256, 2,  32,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96,  2,  64, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96,  4, 128, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96,  8, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96, 16, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96, 32, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE( 96,  96, 64, 256, 2,  32,  48)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112,  2,  64, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112,  4, 128, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112,  8, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112, 16, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112, 32, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(112, 112, 64, 256, 2,  32,  56)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  2,  64, 8,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  4, 128, 8,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  8, 128, 8,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 16, 256, 3, 128, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 32, 256, 3, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 64, 256, 3,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128,  2,  64, 8,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128,  4, 128, 6,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128,  8, 128, 6,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128, 16, 256, 5,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(192, 128, 32, 256, 3,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  2,  64, 8,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  4, 128, 6,  32, 256)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  8, 128, 6,  32, 256)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256, 16, 256, 5,  32, 256)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256, 32, 256, 3,  64, 128)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(320, 256, 32, 256, 2, 128,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512, 16, 256, 4,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512, 32, 256, 2, 128,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512, 16, 256, 4,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512, 32, 256, 2, 128,  64)

    return 0;
}


// Quantized q4_0/q8_0 K/V tile configs tuned on gfx1201 (upstream fe1563f36, #31234).  Kept beside
// the delivery's config tables rather than replacing them: RDNA2's overrides and the other K/V types
// still use the F16 config through the fallback in ggml_cuda_fattn_tile_get_config.
#define GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(TK, DKQ_, DV_, ncols_, nthreads, occupancy, nbatch_fa, nbatch_K) \
    if (type_K == GGML_TYPE_##TK && type_V == GGML_TYPE_##TK && DKQ == (DKQ_) && DV == (DV_) && ncols == (ncols_)) { \
        static_assert((nthreads)          <= 512, "bad nthreads"); \
        static_assert((occupancy)         <=   8, "bad occupancy"); \
        static_assert((nbatch_fa)         <= 256, "bad nbatch_fa"); \
        static_assert((nbatch_K)          <= 256, "bad nbatch_K"); \
        return ((nthreads) << 0) | ((occupancy) << 10) | ((nbatch_fa) << 14) | ((nbatch_K) << 23); \
    }

static constexpr __host__ __device__ uint32_t ggml_cuda_fattn_tile_get_config_rdna_quant(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q4_0,  64,  64,  4, 128, 6, 128,  64)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q4_0, 128, 128,  4, 128, 6,  64,  64)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q4_0, 128, 128,  8, 128, 6,  64,  64)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q4_0, 128, 128, 16, 256, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q4_0, 128, 128, 32, 256, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q4_0, 256, 256,  4, 128, 6,  32, 128)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q4_0, 256, 256,  8, 128, 6,  32, 128)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q4_0, 256, 256, 16, 256, 5,  32, 128)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q4_0, 256, 256, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q8_0,  64,  64,  4, 128, 6, 128,  64)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q8_0, 128, 128,  4, 128, 6,  64,  64)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q8_0, 128, 128,  8, 128, 6,  64,  64)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q8_0, 128, 128, 16, 256, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q8_0, 128, 128, 32, 256, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q8_0, 256, 256,  4, 128, 6,  32, 128)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q8_0, 256, 256,  8, 128, 6,  32, 128)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q8_0, 256, 256, 16, 256, 5,  32, 128)
    GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE(Q8_0, 256, 256, 32, 256, 2,  64,  64)
    return 0;
}
#undef GGML_CUDA_FATTN_TILE_QUANT_CONFIG_CASE

// RDNA2 (gfx1030) overrides. RDNA2 has no WMMA, so every flash-attention call lands on the
// tile kernel. The occupancy-1 entries date from when HIP's occupancy query (which undercounts
// the RDNA2 register file, see launch_fattn) made larger configs abort; launch_fattn now
// computes RDNA2 occupancy itself. The D=256 ncols 8/16/32 entries were re-tuned after that
// on a V620 with the Qwen3.5 shape (24 Q heads over 4 KV heads): nbatch_fa 64 instead of 32,
// +31% on prefill attention, -17% / -30% time on 8- and 4-token verify batches at 64k.
// The RDNA table is left as upstream tuned it: RDNA3/4 also use the tile kernel for decode
// and small batches, and have the larger register file those values assume.
static constexpr __host__ __device__ uint32_t ggml_cuda_fattn_tile_get_config_amd_rdna2(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  2,  64, 1,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  4, 128, 1,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128,  8, 128, 1,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 16, 256, 1, 128, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 32, 256, 1, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 64, 256, 1,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  2,  64, 1,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  4, 128, 1,  32, 256)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256,  8, 128, 1,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256, 16, 256, 1, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(256, 256, 32, 256, 1,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  2,  64, 1,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  4, 128, 1,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512,  8, 256, 1,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512, 16, 256, 1,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512, 32, 256, 1, 128,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512,  4, 128, 1,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512,  8, 256, 1,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512, 16, 256, 1,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(576, 512, 32, 256, 1, 128,  64)

    return ggml_cuda_fattn_tile_get_config_amd_rdna(DKQ, DV, ncols);
}

static __host__ uint32_t ggml_cuda_fattn_tile_get_config(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols, const int cc) {
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA2(cc)) {
            return ggml_cuda_fattn_tile_get_config_amd_rdna2(DKQ, DV, ncols);
        }
        if (GGML_CUDA_CC_IS_RDNA(cc)) {
            const uint32_t q = ggml_cuda_fattn_tile_get_config_rdna_quant(type_K, type_V, DKQ, DV, ncols);
            return q != 0 ? q : ggml_cuda_fattn_tile_get_config_amd_rdna(DKQ, DV, ncols);
        }
        return ggml_cuda_fattn_tile_get_config_amd(DKQ, DV, ncols);
    }
    if (fast_fp16_available(cc)) {
        return ggml_cuda_fattn_tile_get_config_nvidia_fp16(DKQ, DV, ncols);
    }
    return ggml_cuda_fattn_tile_get_config_nvidia_fp32(DKQ, DV, ncols);
}

static constexpr __device__ uint32_t ggml_cuda_fattn_tile_get_config(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
#ifdef GGML_USE_HIP
#if defined(RDNA2)
    GGML_UNUSED(type_K); GGML_UNUSED(type_V);
    return ggml_cuda_fattn_tile_get_config_amd_rdna2(DKQ, DV, ncols);
#elif defined(RDNA)
    const uint32_t q = ggml_cuda_fattn_tile_get_config_rdna_quant(type_K, type_V, DKQ, DV, ncols);
    return q != 0 ? q : ggml_cuda_fattn_tile_get_config_amd_rdna(DKQ, DV, ncols);
#else
    GGML_UNUSED(type_K); GGML_UNUSED(type_V);
    return ggml_cuda_fattn_tile_get_config_amd(DKQ, DV, ncols);
#endif // RDNA2 / RDNA
#else
#ifdef FAST_FP16_AVAILABLE
    GGML_UNUSED(type_K); GGML_UNUSED(type_V);
    return ggml_cuda_fattn_tile_get_config_nvidia_fp16(DKQ, DV, ncols);
#else
    GGML_UNUSED(type_K); GGML_UNUSED(type_V);
    return ggml_cuda_fattn_tile_get_config_nvidia_fp32(DKQ, DV, ncols);
#endif // FAST_FP16_AVAILABLE
#endif // GGML_USE_HIP
}

static __host__ int ggml_cuda_fattn_tile_get_nthreads(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols, const int cc) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols, cc) >> 0) & ((1 << 10) - 1);
}

static constexpr __device__ int ggml_cuda_fattn_tile_get_nthreads(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols) >> 0) & ((1 << 10) - 1);
}

static __host__ int ggml_cuda_fattn_tile_get_occupancy(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols, const int cc) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols, cc) >> 10) & ((1 << 4) - 1);
}

static constexpr __device__ int ggml_cuda_fattn_tile_get_occupancy(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols) >> 10) & ((1 << 4) - 1);
}

static __host__ int ggml_cuda_fattn_tile_get_nbatch_fa(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols, const int cc) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols, cc) >> 14) & ((1 << 9) - 1);
}

static constexpr __device__ int ggml_cuda_fattn_tile_get_nbatch_fa(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols) >> 14) & ((1 << 9) - 1);
}

static __host__ int ggml_cuda_fattn_tile_get_nbatch_K(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols, const int cc) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols, cc) >> 23) & ((1 << 9) - 1);
}

static constexpr __device__ int ggml_cuda_fattn_tile_get_nbatch_K(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols) >> 23) & ((1 << 9) - 1);
}

// GGML_CUDA_FA_TILE_PERM=0 (env, default on) turns this off: the q8_0 tile's int8 -> f16 through v_perm.  byte ^ 0x80 spliced
// under 0x64 is the f16 1024 + (q + 128) exactly, and one packed subtract of 1152 gives q exactly (every int8 is exact in f16),
// so d2 * q is the same product of the same operands.
#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))
static __device__ __forceinline__ void fa_tile_q8_convert_perm(const ggml_cuda_fattn_q8_0_chunk_raw & raw, half2 * const __restrict__ dst) {
    const half2 d2   = __half2half2(raw.d);
    const half2 bias = __halves2half2(__float2half(1152.0f), __float2half(1152.0f));
#pragma unroll
    for (int w = 0; w < GGML_CUDA_FA_Q8_CHUNK/4; ++w) {
        const uint32_t b = (uint32_t) raw.q[w] ^ 0x80808080u;
        // v_perm_b32 (src0, src1, sel): selector bytes 0-3 pick src1's bytes, 4-7 src0's
        const uint32_t lo = __builtin_amdgcn_perm(0x64646464u, b, 0x04010400u);   // [b0, 0x64, b1, 0x64]
        const uint32_t hi = __builtin_amdgcn_perm(0x64646464u, b, 0x04030402u);   // [b2, 0x64, b3, 0x64]
        half2 h0, h1;
        memcpy(&h0, &lo, 4);
        memcpy(&h1, &hi, 4);
        dst[2*w + 0] = d2 * __hsub2(h0, bias);
        dst[2*w + 1] = d2 * __hsub2(h1, bias);
    }
}
#endif

// V4: native quantized K/V tile load.  Same (i, j) thread mapping as the matrix's half2 loader, but
// each 16-byte (GGML_CUDA_FA_Q8_CHUNK element) tile chunk is dequantized from the raw q8_0/q4_0 source
// instead of copied (see ggml_cuda_fattn_dequantize_q8_0_chunk / _q4_0_chunk).  `el_off` is the
// element offset of the tile's first column within its row; `stride_KV` is the row stride in bytes and
// `KV` points at row 0 of the tile's column slice (i.e. a byte-addressed equivalent of the half2 call
// above).  The staged values are identical to the F16 conversion's, so the rest of the kernel is
// unchanged.
//
// It stays a function of its own BESIDE the loader matrix (fattn-common.cuh) rather than becoming a
// `char -> half2` specialisation of it: upstream's refactor has no native-quantized arm at all (its
// typed instances stage every non-F16 pair through the F16 conversion), and this loader is addressed
// by (element offset, byte stride) where the matrix is addressed by (chunk count, row window).
// Forcing it into the matrix would distort both, and the mechanism is the point (T-32/M2, block 15).
//
// `use_rows` (the sparse launch): row i of the tile is row `rows[i]` of the cache, and `KV` points at row 0 of the cache.
template<ggml_type type_KV, int warp_size, int nwarps, int I, int J, int J_padding, bool oob_check, bool c_perm = false, bool use_rows = false>
static __device__ __forceinline__ void flash_attn_tile_load_tile_native(
        const char * const __restrict__ KV, half2 * const __restrict__ tile_KV,
        const int stride_KV, const int el_off, const int i_sup, const int32_t * const __restrict__ rows = nullptr) {
    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;
    constexpr int cpy_el = cpy_ne * 2;
    // The staging chunk is a LAYOUT constant (GGML_CUDA_FA_Q8_CHUNK = 8 elements = 16 bytes), so this
    // loader needs the arch's copy width to BE 16 bytes.  Assert that only in a pass where the width
    // is arch-aware: a non-dependent constexpr is also evaluated in a compiler's HOST pass, where
    // CUDA's __CUDA_ARCH__ is undefined, ggml_cuda_get_max_cpy_bytes() answers the pre-Volta 8 bytes
    // and an unconditional assert rejects a perfectly good sm_86 build.  That is how this assert
    // broke nvcc (GitHub issue #451), and the same pass split applies to any clang-CUDA build.  A
    // CUDA arch below Volta cannot run this loader at all, which is the native staging predicate's
    // decision to make on the host side, not a build error for every arch in CMAKE_CUDA_ARCHITECTURES.
#if defined(GGML_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA)
    static_assert(cpy_el == GGML_CUDA_FA_Q8_CHUNK, "bad copy size");
#endif
    static_assert(J % cpy_el == 0, "bad J");
    static_assert((J/2) % cpy_ne == 0, "bad J");
    // el_off is always a multiple of nbatch_K (and nbatch_K % 8 == 0 for every config), so the
    // chunk grid lines up with the q8_0 block grid; checked at compile time by the assert above.

    auto load = [&] __device__ (const int n) {
        const int stride_j = warp_size >> n;

        if (stride_j == 0) {
            return;
        }

        const int j0_start = stride_j == warp_size ? 0 : ((J/2)/cpy_ne) - ((J/2)/cpy_ne) % (2*stride_j);
        const int j0_stop  =                             ((J/2)/cpy_ne) - ((J/2)/cpy_ne) % (1*stride_j);
        const int stride_i = warp_size / stride_j;

        if (j0_start == j0_stop) {
            return;
        }

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
            const int i = i0 + threadIdx.y*stride_i + (stride_j == warp_size ? 0 : threadIdx.x / stride_j);

            if (i0 + nwarps*stride_i <= I || i < I) {
#pragma unroll
                for (int j0 = j0_start; j0 < j0_stop; j0 += stride_j) {
                    const int j = j0*cpy_ne + (stride_j == warp_size ? threadIdx.x : threadIdx.x % stride_j)*cpy_ne;

                    __align__(16) half2 tmp[cpy_ne];
#if defined(RDNA2)
                    {
                        // Clamp out-of-range rows to the last in-bounds row, see the half2 loader
                        // above (including why i_c may be -1); the dequantized tail values are
                        // discarded by the k_VKQ_sup guards.
                        const int i_c = (!oob_check || i < i_sup) ? i : i_sup - 1;
                        const char * const __restrict__ row = KV + (size_t) (use_rows ? max(rows[i_c], 0) : i_c)*stride_KV;
#else
                    if (!oob_check || i < i_sup) {
                        const char * const __restrict__ row = KV + (size_t) (use_rows ? max(rows[i], 0) : i)*stride_KV;
#endif // defined(RDNA2)
                        const int el = el_off + 2*j;
#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))
                        if constexpr (type_KV == GGML_TYPE_Q8_0 && c_perm) {
                            ggml_cuda_fattn_q8_0_chunk_raw raw;
                            ggml_cuda_fattn_load_q8_0_chunk(row, el, raw);
                            fa_tile_q8_convert_perm(raw, tmp);
                        } else
#endif
                        if constexpr (type_KV == GGML_TYPE_Q8_0) {
                            ggml_cuda_fattn_dequantize_q8_0_chunk(row, el, tmp);
                        } else if constexpr (type_KV == GGML_TYPE_Q4_0) {
                            ggml_cuda_fattn_dequantize_q4_0_chunk(row, el, tmp);
                        } else if constexpr (type_KV == GGML_TYPE_Q4_1) {
                            ggml_cuda_fattn_dequantize_q4_1_chunk(row, el, tmp);
                        } else if constexpr (type_KV == GGML_TYPE_Q5_0) {
                            ggml_cuda_fattn_dequantize_q5_0_chunk(row, el, tmp);
                        } else if constexpr (type_KV == GGML_TYPE_Q5_1) {
                            ggml_cuda_fattn_dequantize_q5_1_chunk(row, el, tmp);
                        } else {
                            ggml_cuda_fattn_dequantize_iq4_nl_chunk(row, el, tmp);
                        }
#if defined(RDNA2)
                    }
#else
                    } else {
#pragma unroll
                        for (int l = 0; l < cpy_ne; ++l) {
                            tmp[l] = make_half2(0.0f, 0.0f);
                        }
                    }
#endif // defined(RDNA2)
                    ggml_cuda_memcpy_1<cpy_nb>(tile_KV + i*(J/2 + J_padding) + j, tmp);
                }
            }
        }
    };
    ggml_cuda_unroll<7>{}(load);
}

// Native BF16 tiles with FP32 math need the packed BF16 dot (RDNA3+, device pass only).
// Without it, the kernel uses the F16-math path with BF16->F16 tile conversion (the matrix's
// nv_bfloat162 -> half2 specialisation).  A typed instance is the K/V PAIR (D104), so the BF16
// arithmetic arm is the one whose BOTH operands are BF16; a mixed pair stages both operands into
// F16 tiles, which is what the delivery's single-type kernel did when its two operands disagreed
// (they never did: the launcher chose one type for both).
template <ggml_type type_K, ggml_type type_V>
static constexpr __host__ __device__ bool ggml_cuda_fattn_tile_use_bf16() {
#ifdef V_DOT2_F32_BF16_AVAILABLE
    return type_K == GGML_TYPE_BF16 && type_V == GGML_TYPE_BF16;
#else
    return false;
#endif // V_DOT2_F32_BF16_AVAILABLE
}

// Rescale the VKQ accumulators by the softmax max scale: half2 multiply (F16 kernel) or
// per-element float multiply (BF16/non-FAST kernels).
template <typename T_acc>
static __device__ __forceinline__ void flash_attn_tile_rescale_VKQ(T_acc * const VKQ, const float scale, const int count) {
    if constexpr (std::is_same_v<T_acc, half2>) {
        const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
        for (int i = 0; i < count; ++i) {
            VKQ[i] *= scale_h2;
        }
    } else {
#pragma unroll
        for (int i = 0; i < count; ++i) {
            VKQ[i].x *= scale;
            VKQ[i].y *= scale;
        }
    }
}

// Q read from a global half2 buffer by the wide tile kernels (llama-navi21-furnace 5c913c0d2) is
// measured on RDNA2 only; elsewhere (gfx1151 / gfx1201 decode and verify, NVIDIA) the kernels keep staging Q in
// shared memory, so their results stay as they were.
#if defined(GGML_USE_HIP) && defined(RDNA2)
#define GGML_CUDA_FATTN_TILE_Q_GLOBAL 1
#else
#define GGML_CUDA_FATTN_TILE_Q_GLOBAL 0
#endif // defined(GGML_USE_HIP) && defined(RDNA2)

#ifdef GGML_USE_HIP
// The sparse launch pins ncols1 == 1, so the ncols2 parameter is the total number of Q columns per block.
// Upstream `9eb67f8fe` (#32741) enables the sparse tile arm on GCN, CDNA and RDNA1-4: the dispatch is
// HIP-only and `ggml_cuda_flash_attn_ext_tile_shall_use_sparse` selects the family at run time.
static constexpr bool ggml_cuda_flash_attn_ext_tile_may_use_sparse(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols2, const bool use_logit_softcap) {
    // An F16 pair reads the half2 rows, a Q8_0 pair dequantizes the listed rows of the raw cache in its tile loader (RDNA4,
    // see launch_fattn_tile_switch_ncols1).  The other quantized types and BF16 keep the dense path -- the
    // BF16 loader has no indirect arm (static_assert in fattn-common.cuh).  F8_E4M3 and BF16-without-native-MMA map to the F16 instance through
    // ggml_cuda_fattn_tile_type, so they keep the sparse arm through this predicate.
    return ((type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) || (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0)) &&
           DKQ > 64 && ncols2 > 1 && !use_logit_softcap &&
           ggml_cuda_fattn_tile_get_config_amd(DKQ, DV, ncols2) != 0 &&
           ggml_cuda_fattn_tile_get_config_amd_rdna(DKQ, DV, ncols2) != 0;
}

bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV);
#endif // GGML_USE_HIP

// Function that performs a single iteration in for the KQ matrix multiplication:
template <int warp_size, int nwarps, int ncols1, int ncols2, int DKQ, int DV, int nbatch_fa, int nbatch_K,
    bool use_logit_softcap, bool oob_check, bool bias_indexed, bool use_sparse, bool use_kv_rows, ggml_type type_K, ggml_type type_V, bool c_perm, typename T_Q, typename T_K, typename T_tile>
static __device__ __forceinline__ void flash_attn_tile_iter_KQ(
        const half2 * __restrict__ Qg_base, // Q as half2 in global memory (see launch_fattn), or nullptr
        const int   * __restrict__ q_row,   // per Q column of this warp: row index into Qg_base
        T_Q        * const Q_tmp,
        const T_K  * const __restrict__ K_h2,
        T_tile     * const KV_tmp,
        const int stride_K2,
        const int k_VKQ_0,
        const int k_VKQ_sup,
        const int k_KQ_0,
        float * KQ_acc,
        const fattn_kv_native_t kv_q8, const int32_t * const __restrict__ rows) {
    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    constexpr int ncols = ncols1*ncols2;
    constexpr int cpw   = ncols > nwarps ? ncols/nwarps : 1; // Q columns per warp
    constexpr int np    = nwarps > ncols ? nwarps/ncols : 1; // number of parallel warps per Q column

    // Issue #30 item 2: this must test the same set the native dequant loaders support, i.e. the
    // kernels' compile-time K/V type, not a hand-written list -- when this tested only q8_0/q4_0,
    // the q4_1/q5_0/q5_1/iq4_nl instantiations took the F16 branch and read a staging buffer that
    // need_f16_K == false had left unwritten (NaN in the KQ dot product).
    // The native arm is chosen by the instance's compile-time K/V type, which is also what derives
    // need_f16_K in the launcher, so a biased op over a native cache reads it natively with the bias
    // applied at the KQ level (iter's `bias_indexed` term).  Only the ROWS form needs the indirection,
    // which is what `use_kv_rows` selects below.
    // A sparse load of a native type reads the listed rows of the raw cache.
    if constexpr (ggml_cuda_fattn_native_type_from_kernel<type_K>() != FATTN_KV_NATIVE_NONE) {
        // V4: read and dequantize the raw quantized cache rows instead of an F16 staging copy.
        flash_attn_tile_load_tile_native<type_K, warp_size, nwarps, nbatch_fa, nbatch_K, cpy_ne, oob_check, c_perm && type_K == GGML_TYPE_Q8_0, use_sparse>
            (use_sparse ? kv_q8.K : kv_q8.K + int64_t(k_VKQ_0)*kv_q8.stride_K, KV_tmp, kv_q8.stride_K, k_KQ_0, k_VKQ_sup,
             use_sparse ? rows + k_VKQ_0 : nullptr);
    } else {
        // upstream 94a1e4b72's loader spine: the copy width, the K tile's cpy_ne padding and the RDNA2
        // clamp live in flash_attn_load_tile_impl (fattn-common.cuh) now; the pointer is the tile's
        // first column and k_VKQ_0 is the row window, exactly as the matrix expects.
        constexpr int stride_tile_K = std::is_same_v<T_tile, float> ? nbatch_K + cpy_ne : nbatch_K/2 + cpy_ne;
        flash_attn_load_tile<warp_size, nwarps, nbatch_fa, nbatch_K, stride_tile_K, false, oob_check, use_sparse, use_kv_rows || use_sparse, false, T_K, T_tile>
            (K_h2 + k_KQ_0/2, KV_tmp, nbatch_K/2, stride_K2, k_VKQ_0, k_VKQ_sup, rows);
    }
    __syncthreads();

#ifdef FAST_FP16_AVAILABLE
    // BF16 K/V keeps packed BF16 registers and uses v_dot2_f32_bf16; F16 K/V uses the half2 (FAST) path.
    constexpr bool use_bf16 = ggml_cuda_fattn_tile_use_bf16<type_K, type_V>();
    using T_fast = std::conditional_t<use_bf16, nv_bfloat162, half2>;
    static_assert((nbatch_K/2) % cpy_ne == 0, "bad nbatch_K");

    // Wide kernels read Q from global memory (Qg_base, see launch_fattn). Each Q row is the same for
    // every lane of a warp, so those loads are served from one cache line per wave instead of going
    // through the LDS, which the K reads already saturate (RDNA2: removing them measured +30% on the
    // 512-column kernel). Narrow kernels keep the original loop over Q_tmp: they are bound by
    // streaming K/V and the extra cached reads cost them more than the LDS reads did.
    constexpr bool q_global = GGML_CUDA_FATTN_TILE_Q_GLOBAL && DKQ <= 256 && ncols1*ncols2 >= 64;
    if constexpr (q_global) {
        constexpr int nsteps = (nbatch_K/2) / cpy_ne;
        constexpr int nrows  = nbatch_fa/(np*warp_size);
#pragma unroll
        for (int step = 0; step < nsteps; ++step) {
            const int k_KQ_1 = step*cpy_ne;
            __align__(16) half2 K_k[nrows][cpy_ne];
            __align__(16) half2 Q_k[cpw][cpy_ne];
#pragma unroll
            for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
                const int i_KQ = i_KQ_0 + (threadIdx.y % np)*warp_size + threadIdx.x;
                ggml_cuda_memcpy_1<cpy_nb>(&K_k[i_KQ_0/(np*warp_size)], &KV_tmp[i_KQ*(nbatch_K/2 + cpy_ne) + k_KQ_1]);
            }
#pragma unroll
            for (int jc0 = 0; jc0 < cpw; ++jc0) {
                ggml_cuda_memcpy_1<cpy_nb>(&Q_k[jc0], &Qg_base[(int64_t) q_row[jc0]*(DKQ/2) + k_KQ_0/2 + k_KQ_1]);
            }
#pragma unroll
            for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
#pragma unroll
                for (int jc0 = 0; jc0 < cpw; ++jc0) {
#pragma unroll
                    for (int k = 0; k < cpy_ne; ++k) {
                        ggml_cuda_mad(KQ_acc[i_KQ_0/(np*warp_size)*cpw + jc0], K_k[i_KQ_0/(np*warp_size)][k], Q_k[jc0][k]);
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < nbatch_K/2; k_KQ_1 += cpy_ne) {
            __align__(16) T_fast K_k[nbatch_fa/(np*warp_size)][cpy_ne];
            __align__(16) T_fast Q_k[cpw][cpy_ne];
#pragma unroll
            for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
                const int i_KQ = i_KQ_0 + (threadIdx.y % np)*warp_size + threadIdx.x;
                ggml_cuda_memcpy_1<cpy_nb>(&K_k[i_KQ_0/(np*warp_size)], &KV_tmp[i_KQ*(nbatch_K/2 + cpy_ne) + k_KQ_1]);
            }
#pragma unroll
            for (int jc0 = 0; jc0 < cpw; ++jc0) {
                const int jc = jc0 + (threadIdx.y / np)*cpw;
                ggml_cuda_memcpy_1<cpy_nb>(&Q_k[jc0], &Q_tmp[jc*(DKQ/2) + k_KQ_0/2 + k_KQ_1]);
            }
#pragma unroll
            for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
#pragma unroll
                for (int jc0 = 0; jc0 < cpw; ++jc0) {
#pragma unroll
                    for (int k = 0; k < cpy_ne; ++k) {
                        ggml_cuda_mad(KQ_acc[i_KQ_0/(np*warp_size)*cpw + jc0], K_k[i_KQ_0/(np*warp_size)][k], Q_k[jc0][k]);
                    }
                }
            }
        }
    }
#else
    static_assert(nbatch_K % cpy_ne == 0, "bad nbatch_K");
#pragma unroll
    for (int k_KQ_1 = 0; k_KQ_1 < nbatch_K; k_KQ_1 += cpy_ne) {
        __align__(16) float K_k[nbatch_fa/(np*warp_size)][cpy_ne];
        __align__(16) float Q_k[cpw][cpy_ne];

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
            const int i_KQ = i_KQ_0 + (threadIdx.y % np)*warp_size + threadIdx.x;

            ggml_cuda_memcpy_1<cpy_nb>(&K_k[i_KQ_0/(np*warp_size)], &KV_tmp[i_KQ*(nbatch_K   + cpy_ne) + k_KQ_1]);
        }
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc = jc0 + (threadIdx.y / np)*cpw;

            ggml_cuda_memcpy_1<cpy_nb>(&Q_k[jc0], &Q_tmp[jc* DKQ    + k_KQ_0   + k_KQ_1]);
        }

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
#pragma unroll
            for (int jc0 = 0; jc0 < cpw; ++jc0) {
#pragma unroll
                for (int k = 0; k < cpy_ne; ++k) {
                    ggml_cuda_mad(KQ_acc[i_KQ_0/(np*warp_size)*cpw + jc0], K_k[i_KQ_0/(np*warp_size)][k], Q_k[jc0][k]);
                }
            }
        }
    }
#endif // FAST_FP16_AVAILABLE

    if (k_KQ_0 + nbatch_K < DKQ) {
        __syncthreads(); // Sync not needed on last iteration.
    }
}

// Function that performs a single iteration of the main loop over up to nbatch_fa tokens.
template <int warp_size, int nwarps, int ncols1, int ncols2, int DKQ, int DV, int nbatch_fa, int nbatch_K,
    bool use_logit_softcap, bool oob_check, bool bias_indexed, bool use_sparse, bool use_kv_rows, ggml_type type_K, ggml_type type_V, bool c_perm, typename T_Q, typename T_K, typename T_V, typename T_KQ, typename T_acc, typename T_tile>
static __device__ __forceinline__ void flash_attn_tile_iter(
        const half2 * __restrict__ Qg_base,
        const int   * __restrict__ q_row,
        T_Q       * const Q_tmp,
        const T_K * const __restrict__ K_h2,
        const T_V * const __restrict__ V_h2,
        const half  * const __restrict__ mask,
        const uint3 ne01,
        const float logit_softcap,
        const float slope,
        T_KQ      * const KQ,
        T_tile    * const KV_tmp,
        const int stride_K2,
        const int stride_V2,
        const int stride_mask,
        const kq_derived_t derived,
        float * const KQ_max,
        float * const KQ_sum,
        T_acc * const VKQ,
        const int k_VKQ_0,
        const int k_VKQ_max,
        const int col_Q_0,
        const fattn_kv_native_t kv_q8,
        const fattn_bias_indexed bias,
        const int32_t * const __restrict__ rows) {
    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    constexpr int ncols = ncols1*ncols2;
    constexpr int cpw   = ncols > nwarps ? ncols/nwarps : 1; // Q columns per warp
    constexpr int np    = nwarps > ncols ? nwarps/ncols : 1; // number of parallel warps per Q column

    constexpr int DVp = (DV + 2*warp_size - 1) & ~(2*warp_size - 1); // DV padded to multiple of 2*warp_size.

    // KQ_cs == KQ chunk size, number of KQ values in j direction to store as one contiguous chunk in memory.
    // KQ is originally 2D but uses a Z-shaped 3D memory pattern like KQ[ncols/KQ_cs][DVp][KQ_cs].
#ifdef FAST_FP16_AVAILABLE
    // BF16 K/V keeps packed BF16 registers and uses v_dot2_f32_bf16; F16 K/V uses the half2 (FAST) path.
    constexpr bool use_bf16 = ggml_cuda_fattn_tile_use_bf16<type_K, type_V>();
    // The packed BF16 PV reads the P pair (two rows) as two 16-byte chunks, so KQ_cs matches the F16 kernel.
    constexpr int KQ_cs = cpw < 2*cpy_ne ? cpw : 2*cpy_ne;
#else
    constexpr bool use_bf16 = false;
    constexpr int KQ_cs = cpw < 1*cpy_ne ? cpw : 1*cpy_ne;
#endif // FAST_FP16_AVAILABLE
    static_assert(cpw % KQ_cs == 0, "bad KQ_cs");
    const int k_VKQ_sup = k_VKQ_max - k_VKQ_0; // k supremum, only smaller k values have valid KV data

    float KQ_max_new[cpw];
    bool  KQ_has_visible[cpw] = {};
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        KQ_max_new[jc0] = KQ_max[jc0];
    }

    float KQ_acc[nbatch_fa/(np*warp_size) * cpw] = {0.0f}; // Accumulators for KQ matrix multiplication.

    // KQ = K @ Q matrix multiplication:
    constexpr int nbatch_K_last = DKQ % nbatch_K;
#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < DKQ - nbatch_K_last; k_KQ_0 += nbatch_K) {
        flash_attn_tile_iter_KQ<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap, oob_check, bias_indexed, use_sparse, use_kv_rows, type_K, type_V, c_perm>(
            Qg_base, q_row, Q_tmp, K_h2, KV_tmp, stride_K2, k_VKQ_0, k_VKQ_sup, k_KQ_0, KQ_acc, kv_q8, rows);
    }
    if (nbatch_K_last > 0) {
        constexpr int k_KQ_0 = DKQ - nbatch_K_last;
        flash_attn_tile_iter_KQ<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K_last, use_logit_softcap, oob_check, bias_indexed, use_sparse, use_kv_rows, type_K, type_V, c_perm>(
            Qg_base, q_row, Q_tmp, K_h2, KV_tmp, stride_K2, k_VKQ_0, k_VKQ_sup, k_KQ_0, KQ_acc, kv_q8, rows);
    }

    // Overflow-driven trigger for the F16 VKQ accumulator (see fattn_limit_KQ_sum).  Scan the
    // accumulator only when the row sum is already past the coarse gate; normal prefill never scans.
    bool vkq_near_overflow = false;
#ifdef FAST_FP16_AVAILABLE
    if constexpr (std::is_same_v<T_acc, half2>) {
        bool need_scan = false;
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            if (warp_size*KQ_sum[jc0] > FATTN_KQ_SCAN_MIN) {
                need_scan = true;
            }
        }
        if (need_scan) {
            float vmax = 0.0f;
#pragma unroll
            for (int i = 0; i < cpw * ((DVp/2)/warp_size); ++i) {
                const float2 v = __half22float2(VKQ[i]);
                vmax = fmaxf(vmax, fmaxf(fabsf(v.x), fabsf(v.y)));
            }
            vmax = warp_reduce_max<warp_size>(vmax);
            vkq_near_overflow = vmax > FATTN_VKQ_HALF_LIMIT;
        }
    }
#endif

    // Apply logit softcap + mask, update KQ_max:
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int j = fastmodulo(col_Q_0 + (jc0 + (threadIdx.y / np)*cpw)/ncols2, ne01);

        // V3 derived kq mask: cell values are derived instead of read from the packed mask, and the
        // choice is made ONCE per query row rather than once per cell.  Testing it inside the unrolled
        // KV loop (the first cut of this) cost ~0.5-0.8 % of tile decode at depth on gfx1201/gfx1100:
        // the per-iteration test makes the compiler rematerialize `derived` out of the parameter space
        // instead of keeping it in registers, and this kernel is register-bound by design.  Hoisting
        // it leaves the packed path's code generation as it was, so decode pays nothing.
        if (derived.cell_pos != nullptr) {
            // The query token's visibility window, constant across the i loop below.  An empty or
            // foreign cell carries the INT32_MIN sentinel, which is below every tok_lo, so it falls
            // out of the compare and becomes -INFINITY exactly like the packed entry would.  The
            // slope factor is skipped: the derived form is rejected for ALiBi (kq_mask_derivable()),
            // so slope == 1 here.
            const int tok_lo_j = derived.tok_lo[j];
            const int tok_hi_j = derived.tok_hi[j];

#pragma unroll
            for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
                const int i_KQ = i_KQ_0 + (threadIdx.y % np)*warp_size + threadIdx.x;

#if defined(FAST_FP16_AVAILABLE) && !defined(V_DOT2_F32_F16_AVAILABLE)
                // Without the v_dot2_f32_f16 instruction there is a higher risk of numerical overflow in the KQ calculation.
                // Therefore, scale down Q values and apply the inverse scale the FP32 KQ values afterwards again.
                KQ_acc[i_KQ_0/(np*warp_size)*cpw + jc0] *= 4.0f;
#endif // defined(FAST_FP16_AVAILABLE) && !defined(V_DOT2_F32_F16_AVAILABLE)

                if (use_logit_softcap) {
                    KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] = logit_softcap * tanhf(KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0]);
                }

                if (!oob_check || i_KQ < k_VKQ_sup) {
                    const int cell_p = derived.cell_pos[k_VKQ_0 + i_KQ];

                    KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] +=
                        (cell_p >= tok_lo_j && cell_p <= tok_hi_j) ? 0.0f : -INFINITY;

                    if (KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] > -INFINITY) {
                        KQ_has_visible[jc0] = true;
                    }
                    KQ_max_new[jc0] = fmaxf(KQ_max_new[jc0], KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] + FATTN_KQ_MAX_OFFSET);
                }
            }
        } else {
#pragma unroll
            for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
                const int i_KQ = i_KQ_0 + (threadIdx.y % np)*warp_size + threadIdx.x;

#if defined(FAST_FP16_AVAILABLE) && !defined(V_DOT2_F32_F16_AVAILABLE)
                // Without the v_dot2_f32_f16 instruction there is a higher risk of numerical overflow in the KQ calculation.
                // Therefore, scale down Q values and apply the inverse scale the FP32 KQ values afterwards again.
                KQ_acc[i_KQ_0/(np*warp_size)*cpw + jc0] *= 4.0f;
#endif // defined(FAST_FP16_AVAILABLE) && !defined(V_DOT2_F32_F16_AVAILABLE)

                if (use_logit_softcap) {
                    KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] = logit_softcap * tanhf(KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0]);
                }

                if (!oob_check || i_KQ < k_VKQ_sup) {
                    // the mask term, plus upstream #33063's indexed bias: one bias bin per (query, key)
                    if (bias_indexed || ncols2 > 1 || mask) {
                        const int k = use_sparse ? rows[k_VKQ_0 + i_KQ] : k_VKQ_0 + i_KQ;
                        __builtin_assume(k >= 0); // avoid sign extension and register spills on RDNA
                        const float m = __half2float(mask[int64_t(j)*stride_mask + k]);
                        KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] += slope*(bias_indexed ? bias.add(m, j, k) : m);
                    }

                    if (KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] > -INFINITY) {
                        KQ_has_visible[jc0] = true;
                    }
                    KQ_max_new[jc0] = fmaxf(KQ_max_new[jc0], KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] + FATTN_KQ_MAX_OFFSET);
                }
            }
        }

        // Overflow-driven trigger for the F16 VKQ accumulator (see fattn_limit_KQ_sum): scan the
        // accumulator only once the row sum is past the coarse gate, and raise the softmax maximum
        // only near the F16 range.  The visible-cell guard keeps a fully-masked trailing tile from
        // re-scaling the accumulators a width-dependent number of times (width purity).
        if (KQ_has_visible[jc0]) {
            KQ_max_new[jc0] = fmaxf(KQ_max_new[jc0], fattn_limit_KQ_sum(KQ_max[jc0], vkq_near_overflow));
        }
        KQ_max_new[jc0] = warp_reduce_max<warp_size>(KQ_max_new[jc0]);
    }

    if constexpr (np == 1) {
        __syncthreads();
    } else {
        static_assert(cpw == 1, "bad cpw");
        __shared__ float KQ_max_new_shared[nwarps];
        if (threadIdx.x == 0) {
            KQ_max_new_shared[threadIdx.y] = KQ_max_new[0];
        }
        __syncthreads();
        KQ_max_new[0] = KQ_max_new_shared[(threadIdx.y & ~(np-1)) + threadIdx.x % np];
        KQ_max_new[0] = warp_reduce_max<np>(KQ_max_new[0]);
    }
    (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.

    // Calculate KQ softmax, write to shared KQ buffer, re-scale VKQ accumulators:
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; jc0 += KQ_cs) {
#ifdef FAST_FP16_AVAILABLE
        using T_KQ_tmp = std::conditional_t<use_bf16, float, half>;
#else
        using T_KQ_tmp = float;
#endif // FAST_FP16_AVAILABLE
        __align__(16) T_KQ_tmp tmp[nbatch_fa/(np*warp_size)][KQ_cs];

#pragma unroll
        for (int jc1 = 0; jc1 < KQ_cs; ++jc1) {
            const int jc = jc0 + jc1;

            const float KQ_max_scale = expf(KQ_max[jc] - KQ_max_new[jc]);
            KQ_max[jc] = KQ_max_new[jc];

            float KQ_sum_add = 0.0f;
#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += np*warp_size) {
                const float val = !oob_check || i0 + (threadIdx.y % np)*warp_size + threadIdx.x < static_cast<uint32_t>(k_VKQ_sup) ?
                    expf(KQ_acc[(i0/(np*warp_size))*cpw + jc] - KQ_max[jc]) : 0.0f;
                KQ_sum_add += val;
                tmp[i0/(np*warp_size)][jc1] = val;
            }
            KQ_sum[jc] = KQ_sum[jc]*KQ_max_scale + KQ_sum_add;

            flash_attn_tile_rescale_VKQ(&VKQ[jc*((DVp/2)/warp_size)], KQ_max_scale, (DVp/2)/warp_size);
        }

#pragma unroll
        for (int i0 = 0; i0 < nbatch_fa; i0 += np*warp_size) {
            const int i = i0 + (threadIdx.y % np)*warp_size + threadIdx.x;

            if constexpr (use_bf16) {
                __align__(16) nv_bfloat16 tmp_bf[KQ_cs];
#pragma unroll
                for (int j = 0; j < KQ_cs; ++j) {
                    tmp_bf[j] = __float2bfloat16(tmp[i0/(np*warp_size)][j]);
                }
                ggml_cuda_memcpy_1<KQ_cs*sizeof(nv_bfloat16)>(
                    KQ + (jc0/KQ_cs + (threadIdx.y / np)*(cpw/KQ_cs))*(nbatch_fa*KQ_cs) + i*KQ_cs,
                    tmp_bf);
            } else {
                ggml_cuda_memcpy_1<sizeof(tmp[0])>(
                    KQ + (jc0/KQ_cs + (threadIdx.y / np)*(cpw/KQ_cs))*(nbatch_fa*KQ_cs) + i*KQ_cs,
                    tmp[i0/(np*warp_size)]);
            }
        }
    }

    // VKQ = V @ KQ matrix multiplication:
    static_assert(DV <= DKQ, "bad DV");
    static_assert(DV % nbatch_K == 0 || (nbatch_K % 3 == 0 && DV % (nbatch_K*2/3) == 0), "bad nbatch_K");
    constexpr int nbatch_V = (DV % nbatch_K == 0 ? nbatch_K : nbatch_K*2/3) * nbatch_fa / DV; // Number of V columns that fit in SRAM for K.
    static_assert(nbatch_fa % nbatch_V == 0, "bad nbatch_V");
    static_assert(nbatch_V % np == 0, "bad nbatch_V");
#ifdef FAST_FP16_AVAILABLE
    // Adding single values to VKQ loses the ones that are too small relative to the total sum, so sum up the batch first.
    __align__(16) T_acc VKQ_batch[cpw * ((DVp/2)/warp_size)] = {{0.0f, 0.0f}};
#endif // FAST_FP16_AVAILABLE
#pragma unroll
    for (int k0 = 0; k0 < nbatch_fa; k0 += nbatch_V) {
        if constexpr (ggml_cuda_fattn_native_type_from_kernel<type_V>() != FATTN_KV_NATIVE_NONE && !bias_indexed) {
            flash_attn_tile_load_tile_native<type_V, warp_size, nwarps, nbatch_V, DV, 0, oob_check, c_perm && type_V == GGML_TYPE_Q8_0, use_sparse>
                (use_sparse ? kv_q8.V : kv_q8.V + int64_t(k_VKQ_0 + k0)*kv_q8.stride_V, KV_tmp, kv_q8.stride_V, 0, k_VKQ_sup - k0,
                 use_sparse ? rows + k_VKQ_0 + k0 : nullptr);
        } else {
            // Same spine as the K tile, with no padding on the V tile (J_padding == 0).
            constexpr int stride_tile_V = std::is_same_v<T_tile, float> ? DV : DV/2;
            flash_attn_load_tile<warp_size, nwarps, nbatch_V, DV, stride_tile_V, false, oob_check, use_sparse, bias_indexed || use_sparse, false, T_V, T_tile>
                (V_h2, KV_tmp, DV/2, stride_V2, k_VKQ_0 + k0, k_VKQ_sup - k0, rows);
        }
        __syncthreads();

        if constexpr (use_bf16) {
            // Packed BF16 PV: P rounded to BF16, V rows paired across consecutive KV rows via
            // v_perm_b32, one v_dot2_f32_bf16 per head pair with FP32 accumulation.
            // The two-row pairing assumes np == 1; np > 1 would process overlapping row ranges.
            static_assert(np == 1, "bad np for packed bf16 PV");
            static_assert(nbatch_V % 2 == 0, "bad nbatch_V for packed bf16 PV");
#pragma unroll
            for (int k1 = 0; k1 < nbatch_V; k1 += 2) {
                __align__(16) nv_bfloat162 V_k0[(DVp/2)/warp_size];
                __align__(16) nv_bfloat162 V_k1[(DVp/2)/warp_size];
                __align__(16) nv_bfloat162 KQ_k[cpw];

                constexpr int cpy_ne_D = cpy_ne/2 < (DVp/2)/warp_size ? cpy_ne/2 : (DVp/2)/warp_size;
#pragma unroll
                for (int i0 = 0; i0 < DVp/2; i0 += warp_size*cpy_ne_D) {
                    ggml_cuda_memcpy_1<cpy_ne_D*4>(
                        &V_k0[i0/warp_size], &KV_tmp[(k1 + threadIdx.y % np)*(DV/2) + i0 + threadIdx.x*cpy_ne_D]);
                    ggml_cuda_memcpy_1<cpy_ne_D*4>(
                        &V_k1[i0/warp_size], &KV_tmp[(k1 + 1 + threadIdx.y % np)*(DV/2) + i0 + threadIdx.x*cpy_ne_D]);
                }
#pragma unroll
                for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; jc_VKQ_0 += KQ_cs) {
                    const int jc_KQ = jc_VKQ_0/KQ_cs + (threadIdx.y / np)*(cpw/KQ_cs);

                    __align__(16) nv_bfloat16 tmp0[KQ_cs];
                    __align__(16) nv_bfloat16 tmp1[KQ_cs];
                    ggml_cuda_memcpy_1<KQ_cs*sizeof(nv_bfloat16)>(
                        &tmp0[0], KQ + jc_KQ*(nbatch_fa*KQ_cs) + (k0 + k1 + threadIdx.y % np)*KQ_cs);
                    ggml_cuda_memcpy_1<KQ_cs*sizeof(nv_bfloat16)>(
                        &tmp1[0], KQ + jc_KQ*(nbatch_fa*KQ_cs) + (k0 + k1 + 1 + threadIdx.y % np)*KQ_cs);
#pragma unroll
                    for (int jc_VKQ_1 = 0; jc_VKQ_1 < KQ_cs; ++jc_VKQ_1) {
                        KQ_k[jc_VKQ_0+jc_VKQ_1] = ggml_cuda_cast<nv_bfloat162>(
                            make_float2(__bfloat162float(tmp0[jc_VKQ_1]), __bfloat162float(tmp1[jc_VKQ_1])));
                    }
                }

                // Masked KV rows have P == +0.0 for every query column this warp
                // accumulates. On gfx11 the packed v_dot2_f32_bf16 PV instruction
                // accumulates +0.0 x V inexactly, leaking the content of a masked
                // (e.g. freed) KV cell into VKQ. Zero this warp's own V register
                // copies for those rows so the products are +0.0 x +0.0; other
                // warps' columns keep their own (live) V copies.
                bool row_dead0 = true;
                bool row_dead1 = true;
#pragma unroll
                for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; ++jc_VKQ_0) {
                    const nv_bfloat162 p = KQ_k[jc_VKQ_0];
                    if (__bfloat162float(p.x) != 0.0f) { row_dead0 = false; }
                    if (__bfloat162float(p.y) != 0.0f) { row_dead1 = false; }
                }
                if (row_dead0) {
#pragma unroll
                    for (int i0 = 0; i0 < (DVp/2)/warp_size; ++i0) {
                        V_k0[i0] = ggml_cuda_cast<nv_bfloat162>(make_float2(0.0f, 0.0f));
                    }
                }
                if (row_dead1) {
#pragma unroll
                    for (int i0 = 0; i0 < (DVp/2)/warp_size; ++i0) {
                        V_k1[i0] = ggml_cuda_cast<nv_bfloat162>(make_float2(0.0f, 0.0f));
                    }
                }

#pragma unroll
                for (int i0 = 0; i0 < DVp/2; i0 += warp_size) {
                    const nv_bfloat162 v_perm0 = ggml_cuda_bf16_perm_ll(V_k0[i0/warp_size], V_k1[i0/warp_size]);
                    const nv_bfloat162 v_perm1 = ggml_cuda_bf16_perm_hh(V_k0[i0/warp_size], V_k1[i0/warp_size]);
#pragma unroll
                    for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; ++jc_VKQ_0) {
                        ggml_cuda_mad(VKQ[jc_VKQ_0*((DVp/2)/warp_size) + i0/warp_size].x, v_perm0, KQ_k[jc_VKQ_0]);
                        ggml_cuda_mad(VKQ[jc_VKQ_0*((DVp/2)/warp_size) + i0/warp_size].y, v_perm1, KQ_k[jc_VKQ_0]);
                    }
                }
            }
        } else
#ifdef FAST_FP16_AVAILABLE
        {
#pragma unroll
        for (int k1 = 0; k1 < nbatch_V; k1 += np) {
            __align__(16) half2 V_k[(DVp/2)/warp_size];
            __align__(16) half2 KQ_k[cpw];

            constexpr int cpy_ne_D = cpy_ne/2 < (DVp/2)/warp_size ? cpy_ne/2 : (DVp/2)/warp_size;
#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size*cpy_ne_D) {
                ggml_cuda_memcpy_1<cpy_ne_D*4>(&V_k[i0/warp_size], &KV_tmp[(k1 + threadIdx.y % np)*(DV/2) + i0 + threadIdx.x*cpy_ne_D]);
            }
#pragma unroll
            for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; jc_VKQ_0 += KQ_cs) {
                const int jc_KQ = jc_VKQ_0/KQ_cs + (threadIdx.y / np)*(cpw/KQ_cs);

                __align__(16) half tmp[KQ_cs];
                ggml_cuda_memcpy_1<KQ_cs*sizeof(half)>(
                    &tmp, KQ + jc_KQ*(nbatch_fa*KQ_cs) + (k0 + k1 + threadIdx.y % np)*KQ_cs);
#pragma unroll
                for (int jc_VKQ_1 = 0; jc_VKQ_1 < KQ_cs; ++jc_VKQ_1) {
                    KQ_k[jc_VKQ_0+jc_VKQ_1] = __half2half2(tmp[jc_VKQ_1]);
                }
            }

#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size) {
#pragma unroll
                for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; ++jc_VKQ_0) {
                    VKQ_batch[jc_VKQ_0*((DVp/2)/warp_size) + i0/warp_size] += V_k[i0/warp_size]*KQ_k[jc_VKQ_0];
                }
            }
        }
        }
#else
        {
#pragma unroll
        for (int k1 = 0; k1 < nbatch_V; k1 += np) {
            __align__(16) float2 V_k[(DVp/2)/warp_size];
            __align__(16) float  KQ_k[cpw];

            constexpr int cpy_ne_D = cpy_ne < DVp/warp_size ? cpy_ne : DVp/warp_size;
#pragma unroll
            for (int i0 = 0; i0 < DVp; i0 += warp_size*cpy_ne_D) {
                ggml_cuda_memcpy_1<cpy_ne_D*4>(&V_k[i0/(2*warp_size)], &KV_tmp[(k1 + threadIdx.y % np)*DV + i0 + threadIdx.x*cpy_ne_D]);
            }
#pragma unroll
            for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; jc_VKQ_0 += KQ_cs) {
                const int jc_KQ = jc_VKQ_0/KQ_cs + (threadIdx.y / np)*(cpw/KQ_cs);

                ggml_cuda_memcpy_1<KQ_cs*sizeof(float)>(
                    &KQ_k[jc_VKQ_0], KQ + jc_KQ*(nbatch_fa*KQ_cs) + (k0 + k1 + threadIdx.y % np)*KQ_cs);
            }

#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size) {
#pragma unroll
                for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; ++jc_VKQ_0) {
                    VKQ[jc_VKQ_0*((DVp/2)/warp_size) + i0/warp_size].x += V_k[i0/warp_size].x*KQ_k[jc_VKQ_0];
                    VKQ[jc_VKQ_0*((DVp/2)/warp_size) + i0/warp_size].y += V_k[i0/warp_size].y*KQ_k[jc_VKQ_0];
                }
            }
        }
        }
#endif // FAST_FP16_AVAILABLE

        __syncthreads();
    }

#ifdef FAST_FP16_AVAILABLE
    if constexpr (!use_bf16) {
#pragma unroll
        for (int i = 0; i < cpw * ((DVp/2)/warp_size); ++i) {
            VKQ[i] += VKQ_batch[i];
        }
    }
#endif // FAST_FP16_AVAILABLE
}

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif // __clang__
template<int DKQ, int DV, int ncols1, int ncols2, bool use_logit_softcap, bool bias_indexed, ggml_type type_K, ggml_type type_V, bool use_kv_rows, bool use_sparse = false, bool c_perm = false> // D == head size
__launch_bounds__(ggml_cuda_fattn_tile_get_nthreads(type_K, type_V, DKQ, DV, ncols1*ncols2),
                       ggml_cuda_fattn_tile_get_occupancy(type_K, type_V, DKQ, DV, ncols1*ncols2))
static __global__ void flash_attn_tile(
        const float2 * Q_ptr,
        [[maybe_unused]] const char * Q_h2_ptr,
        const char * K_ptr,
        const char * V_ptr,
        const half * mask_ptr,
        const float * sinks_ptr,
        const int  * KV_max_ptr,
        const int  * KV_rows_ptr,
        const uint32_t * kq_blocks_ptr,
        float      * dst_ptr,
        float2     * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
                            // V3 derived kq mask (ggml_flash_attn_ext_add_kq_derived): the compact
                            // per-cell visibility state, read instead of the packed mask when present.
                            const int * cell_pos_ptr, const int * tok_lo_ptr, const int * tok_hi_ptr,
                            const int, const int,
                            // wip/adaptive-kv-stream-comparison: the overlapped KV stage is MMA-only.
                            const fattn_kv_stage_t,
                            // wip/fa-stage-chunking (TODO #114): the per-row partial contract is
                            // MMA-prefill only; the tile kernel keeps its single whole-prefix launch.
                            float2 *, const int,
        const fattn_bias_indexed bias) {
#ifdef FLASH_ATTN_AVAILABLE
    // The typed instance's own element types (D104): upstream's `ggml_cuda_fattn_kv_dtype` is F16-only,
    // so the delivery's wider type set maps here instead -- BF16 keeps packed BF16 registers (T-32),
    // and every other type (the native quantized arms included) addresses the row with a 4-byte
    // element, which is what the byte-addressed native loader converts from as well.
    using T_K = std::conditional_t<type_K == GGML_TYPE_BF16, nv_bfloat162, half2>;
    using T_V = std::conditional_t<type_V == GGML_TYPE_BF16, nv_bfloat162, half2>;

    const float2 * GGML_CUDA_RESTRICT Q      = Q_ptr;
    const char   * GGML_CUDA_RESTRICT K      = K_ptr;
    const char   * GGML_CUDA_RESTRICT V      = V_ptr;
    const half   * GGML_CUDA_RESTRICT mask   = mask_ptr;
    const float  * GGML_CUDA_RESTRICT sinks  = sinks_ptr;
    // Fully-masked KV-group bitmap (issue #48): batch-wide on the derived path (mask == nullptr),
    // per query tile on the packed path.  See launch_fattn.
    kq_derived_t derived = { cell_pos_ptr, tok_lo_ptr, tok_hi_ptr };
    const uint32_t * GGML_CUDA_RESTRICT kq_blocks = kq_blocks_ptr;
    const int  * GGML_CUDA_RESTRICT KV_max   = KV_max_ptr;
    float      * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    // Skip unused kernel variants for faster compilation:

#if !defined(GCN) && !defined(CDNA) && !defined(RDNA2) && !defined(RDNA3) && !defined(RDNA4)
    if constexpr (use_sparse) {
        NO_DEVICE_CODE;
        return;
    }
#endif // !defined(GCN) && !defined(CDNA) && !defined(RDNA2) && !defined(RDNA3) && !defined(RDNA4)

    static_assert(!use_sparse || (ncols1 == 1 && !bias_indexed && !use_kv_rows), "bad sparse configuration");

    if ((use_logit_softcap && !(DV == 128 || DV == 256 || DV == 512))) {
        GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, kq_blocks, dst, dst_meta, scale,
            max_bias, m0, m1, n_head_log2, logit_softcap, derived,
            ne00, ne01, ne02, ne03,
                  s01, s02, s03,
            ne10, ne11, ne12, ne13,
                  s11, s12, s13,
                  s21, s22, s23,
                  ne31, ne32, ne33,
                  s31, s32, s33);
        NO_DEVICE_CODE;
        return;
    }

    static_assert(ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols1*ncols2) != 0, "kernel config not defined");

    constexpr int ncols     = ncols1*ncols2;
    constexpr int warp_size = 32;
    constexpr int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, ncols1*ncols2) / warp_size;
    constexpr int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, ncols1*ncols2);
    constexpr int nbatch_K  = ggml_cuda_fattn_tile_get_nbatch_K (type_K, type_V, DKQ, DV, ncols1*ncols2);

    // In this kernel Q, K, V are matrices while i, j, k are matrix indices.

    const int col_Q_0 = blockIdx.x * ncols1; // Index of the first Q column for this CUDA block to work on.

    const int sequence = blockIdx.z / (ne02/ncols2);
    const int head0 = blockIdx.z*ncols2 - sequence*ne02; // == blockIdx.z % (ne02/ncols2)
    derived = derived.for_sequence(sequence, ne11, ne01.z, ne33);
    // For sparse attention, ne11 is the capacity of each index list, not the KV cache length.
    const int64_t list = use_sparse ? int64_t(sequence % ne33)*gridDim.x + blockIdx.x : 0;
    const int32_t * rows = use_sparse ? KV_max + list*ne11 :
        use_kv_rows ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;
    __builtin_assume(!use_kv_rows || rows != nullptr);
    const fattn_bias_indexed head_bias = bias_indexed ? bias.for_head(int64_t(sequence)*ne01.z, head0) : bias;
    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.
    const float2 * Q_f2 = Q + s03*sequence + s02* head0;
    // The strides arrive divided by the instance's own element size (upstream's typed contract), so
    // the typed pointers index in T_K / T_V elements and the byte-addressed native operands multiply
    // back by it.
    const int64_t off_K = s13*sequence + s12*(head0 / gqa_ratio);
    const int64_t off_V = s23*sequence + s22*(head0 / gqa_ratio);
    const T_K * K_h2 = (const T_K *) (K + off_K);
    const T_V * V_h2 = (const T_V *) (V + off_V); // K and V have same shape

    // Native K/V rows for the quantized path (V4 + issue #30 item 2, elided for every other type).  The
    // tile kernel reads bf16 natively through its own T_K/T_V, so it never needs the bf16 arm here, and
    // each operand carries its own native code: a typed instance's two halves can differ (they only do
    // for the pairs a mixed cache reaches, which the launcher stages to one type -- the per-operand
    // form is what keeps the two halves independent).
    constexpr int kv_native_self_K = ggml_cuda_fattn_native_type_from_kernel<type_K>();
    constexpr int kv_native_self_V = ggml_cuda_fattn_native_type_from_kernel<type_V>();
    constexpr bool kv_is_native_K  = kv_native_self_K != FATTN_KV_NATIVE_NONE;
    constexpr bool kv_is_native_V  = kv_native_self_V != FATTN_KV_NATIVE_NONE;
    const fattn_kv_native_t kv_q8 = {
        kv_is_native_K ? K + off_K : nullptr,
        kv_is_native_V ? V + off_V : nullptr,
        s11, s21,
        kv_native_self_K,
        kv_native_self_V,
    };

    const half * maskh = bias_indexed || mask ? mask + s33*(sequence % ne33) + s32*(head0 % ne32) : nullptr;

    // K's and V's strides arrive as BYTES (the launcher takes T_K_stride = char): the native
    // dequantized arm addresses rows by byte, and a q4_0/q5_0 row is not a whole number of half2 (head
    // 96 is 54 bytes), so a typed stride would truncate.  The staged arm reads an F16 copy, whose row
    // is always a whole number of half2, so the division there is exact.
    const int stride_K2   = s11 / int(sizeof(T_K));
    const int stride_V2   = s21 / int(sizeof(T_V));
    const int stride_mask = s31;

    const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, head0, n_head_log2, m0, m1) : 1.0f;

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    constexpr int cpw = ncols > nwarps ? ncols/nwarps : 1; // Q columns per warp.
    constexpr int np  = nwarps > ncols ? nwarps/ncols : 1; // Number of parallel warps per Q column.
    static_assert(cpw == 1 || np == 1, "bad cpw / np");
    static_assert(nbatch_fa % (np*warp_size) == 0, "nbatch_fa % (np*warp_size) != 0");

    constexpr int DKQp = (DKQ + 2*warp_size - 1) & ~(2*warp_size - 1); // DKQ padded to multiple of 2*warp_size.
    constexpr int DVp  = (DV  + 2*warp_size - 1) & ~(2*warp_size - 1); // DV  padded to multiple of 2*warp_size.

    // Q_tmp == SRAM buffer to hold Q data for the entire lifetime of the kernel.
    // KV_tmp == SRAM buffer to hold fragments of K/V data while iterating over ne11.
    //     KV_tmp is padded to avoid memory conflicts for K (cpy_ne) and OOB accesses for V (DVp-DV).
    // KQ == SRAM buffer to hold KQ fragments between KQ and VKQ matrix multiplications.
    // VKQ == Accumulators in registers for the final VKQ result.
#ifdef FAST_FP16_AVAILABLE
    // Native BF16 tiles with FP32 math need v_dot2_f32_bf16 (RDNA3+, device pass only).
    constexpr bool use_bf16 = ggml_cuda_fattn_tile_use_bf16<type_K, type_V>();
    // Wide kernels with Q from global (q_global) leave Q_tmp unused: keep a 2-element stub so the
    // LDS that K/V/KQ need is not taken by Q (RDNA2 has 64 KB LDS per WGP).
    constexpr int Q_tmp_count   = (GGML_CUDA_FATTN_TILE_Q_GLOBAL && DKQ <= 256 && ncols >= 64) ? 2 : ncols*DKQ/2;
    constexpr int KV_tmp_stride = nbatch_K/2 + cpy_ne;
    constexpr int KV_tmp_count  = nbatch_fa*KV_tmp_stride + DVp-DV;
    constexpr int KQ_count      = ncols*nbatch_fa;
    constexpr int VKQ_count     = cpw * ((DVp/2)/warp_size);
    using T_Q   = std::conditional_t<use_bf16, nv_bfloat162, half2>;
    using T_tile = T_Q;
    using T_KQ  = std::conditional_t<use_bf16, nv_bfloat16, half>;
    using T_acc = std::conditional_t<use_bf16, float2, half2>;
#else
    constexpr bool use_bf16 = false;
    constexpr int Q_tmp_count   = ncols*DKQ;
    constexpr int KV_tmp_stride = nbatch_K + cpy_ne;
    constexpr int KV_tmp_count  = nbatch_fa*KV_tmp_stride + DVp-DV;
    constexpr int KQ_count      = ncols*nbatch_fa;
    constexpr int VKQ_count     = cpw * (DVp/warp_size);
    using T_Q   = float;
    using T_tile = float;
    using T_KQ  = float;
    using T_acc = float2;
#endif // FAST_FP16_AVAILABLE

    __shared__ T_Q   Q_tmp[Q_tmp_count];
    __shared__ T_tile KV_tmp[KV_tmp_count];
    __shared__ T_KQ  KQ[KQ_count];
    __align__(16) T_acc VKQ[VKQ_count] = {{0.0f, 0.0f}};

    float KQ_max[cpw];
#pragma unroll
    for (int j0 = 0; j0 < ncols; j0 += nwarps) {
        KQ_max[j0/nwarps] = -FLT_MAX/2.0f;
    }
    float KQ_sum[cpw] = {0.0f};

    ggml_cuda_pdl_sync();

#ifdef FAST_FP16_AVAILABLE
    // Q comes pre-converted from Q_h2 (see launch_fattn) for the wide kernels, where the reads amortize
    // over many columns and the LDS traffic they replace is the limiter. The narrow decode kernels are
    // bound by streaming K/V and the extra cached reads cost them more than the LDS reads did.
    constexpr bool q_global = GGML_CUDA_FATTN_TILE_Q_GLOBAL && DKQ <= 256 && ncols >= 64;
#else
    constexpr bool q_global = false;
#endif // FAST_FP16_AVAILABLE
    const half2 * Qg_base = nullptr;
    [[maybe_unused]] int q_row[cpw];
    if constexpr (q_global) {
        Qg_base = (const half2 *) Q_h2_ptr + ((int64_t) sequence*ne02 + head0)*ne01.z*(DKQ/2);
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc  = jc0 + (threadIdx.y / np)*cpw;
            const int row = (jc % ncols2)*ne01.z + (int) fastmodulo(col_Q_0 + jc / ncols2, ne01);
            // the row is the same for every lane of the warp; make that visible to the compiler so
            // the loads in the KQ loop are issued once per wave
#ifdef GGML_USE_HIP
            q_row[jc0] = __builtin_amdgcn_readfirstlane(row);
#else
            q_row[jc0] = ggml_cuda_shfl(row, 0);
#endif // GGML_USE_HIP
        }
    }

    // Load Q data, convert to FP16 if fast:
    if constexpr (!q_global) {
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int jc = jc0 + (threadIdx.y / np)*cpw;

        const int j = jc / ncols2;
        const int c = jc % ncols2;

        constexpr int cpy_ne_D = cpy_ne < DKQp/warp_size ? cpy_ne : DKQp/warp_size;

#pragma unroll
        for (int i0 = 0; i0 < DKQp; i0 += np*warp_size*cpy_ne_D) {
            if (i0 + np*warp_size*cpy_ne_D <= DKQ || i0 + (threadIdx.y % np)*(warp_size*cpy_ne_D) + threadIdx.x*cpy_ne_D < DKQ) {
                __align__(16) float tmp_f[cpy_ne_D] = {0.0f};
                ggml_cuda_memcpy_1<sizeof(tmp_f)>
                    (tmp_f, Q_f2 + c*s02 + fastmodulo(col_Q_0 + j, ne01)*s01
                                 + i0/2 + (threadIdx.y % np)*(warp_size*(cpy_ne_D/2)) + threadIdx.x*(cpy_ne_D/2));

#pragma unroll
                for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                    tmp_f[i1] *= scale;
                }

#ifdef FAST_FP16_AVAILABLE
                if constexpr (use_bf16) {
                    __align__(16) nv_bfloat162 tmp_bf[cpy_ne_D/2];
#pragma unroll
                    for (int i1 = 0; i1 < cpy_ne_D; i1 += 2) {
                        tmp_bf[i1/2] = ggml_cuda_cast<nv_bfloat162>(make_float2(tmp_f[i1 + 0], tmp_f[i1 + 1]));
                    }
                    ggml_cuda_memcpy_1<sizeof(tmp_bf)>(
                        &Q_tmp[jc*(DKQ/2) + i0/2 + (threadIdx.y % np)*(warp_size*cpy_ne_D/2) + threadIdx.x*(cpy_ne_D/2)],
                        tmp_bf);
                } else {
                    __align__(16) half2 tmp_h2[cpy_ne_D/2];
#pragma unroll
                    for (int i1 = 0; i1 < cpy_ne_D; i1 += 2) {
                        tmp_h2[i1/2] = make_half2(tmp_f[i1 + 0], tmp_f[i1 + 1]);
#if !defined(V_DOT2_F32_F16_AVAILABLE)
                        // Without the v_dot2_f32_f16 instruction there is a higher risk of numerical overflow in the KQ calculation.
                        // Therefore, scale down Q values and apply the inverse scale the FP32 KQ values afterwards again.
                        tmp_h2[i1/2] *= make_half2(0.25f, 0.25f);
#endif // !defined(V_DOT2_F32_F16_AVAILABLE)
                    }
                    ggml_cuda_memcpy_1<sizeof(tmp_h2)>(
                        &Q_tmp[jc*(DKQ/2) + i0/2 + (threadIdx.y % np)*(warp_size*cpy_ne_D/2) + threadIdx.x*(cpy_ne_D/2)],
                        tmp_h2);
                }
#else
                {
                    ggml_cuda_memcpy_1<sizeof(tmp_f)>(
                        &Q_tmp[jc*DKQ + i0 + (threadIdx.y % np)*(warp_size*cpy_ne_D) + threadIdx.x*cpy_ne_D],
                        tmp_f);
                }
#endif // FAST_FP16_AVAILABLE
            }
        }
    }
    }

    __syncthreads();

    // Main loop over KV cache:
    const int k_VKQ_max = use_sparse ? KV_max[int64_t(gridDim.x)*ne33*ne11 + list] :
        KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;

    // Fully-masked KV-group bitmap (issue #48): batch-wide on the derived path (mask == nullptr),
    // per (stream, query tile) on the packed path (one query tile per block, blockIdx.x).
    const uint32_t * kq_blocks_tile = kq_blocks;
    if (kq_blocks != nullptr) {
        if (mask != nullptr) {
            const int kq_words_per_tile = ((ne11/FATTN_KQ_STRIDE) + 31)/32;
            kq_blocks_tile = kq_blocks + int64_t(sequence*gridDim.x + blockIdx.x)*kq_words_per_tile;
        } else if (ne03 > 1) {
            const int kq_words_per_stream = (((ne11 + FATTN_KQ_STRIDE - 1)/FATTN_KQ_STRIDE) + 31)/32;
            kq_blocks_tile = kq_blocks + int64_t(sequence)*kq_words_per_stream;
        }
    }

    if (ncols2 == 1 || use_sparse) {
        // Branch with out-of-bounds checks.
        int k_VKQ_0 = blockIdx.y*nbatch_fa;
        while (k_VKQ_0 < k_VKQ_max - nbatch_fa) {
            const int k_VKQ_0_cur = k_VKQ_0;
            k_VKQ_0 += gridDim.y*nbatch_fa;
            if (kq_blocks != nullptr && fattn_kq_group_masked(kq_blocks_tile, k_VKQ_0_cur/nbatch_fa, nbatch_fa)) {
                continue;
            }
            constexpr bool oob_check = false;
            flash_attn_tile_iter<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap, oob_check, bias_indexed, use_sparse, use_kv_rows, type_K, type_V, c_perm>
                (Qg_base, q_row, Q_tmp, K_h2, V_h2, maskh, ne01, logit_softcap, slope, KQ, KV_tmp,
                stride_K2, stride_V2, stride_mask, derived, KQ_max, KQ_sum, VKQ, k_VKQ_0_cur, k_VKQ_max, col_Q_0, kv_q8, head_bias, rows);
        }
        if (k_VKQ_0 < k_VKQ_max &&
                !(kq_blocks != nullptr && fattn_kq_group_masked(kq_blocks_tile, k_VKQ_0/nbatch_fa, nbatch_fa))) {
            constexpr bool oob_check = true;
            flash_attn_tile_iter<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap, oob_check, bias_indexed, use_sparse, use_kv_rows, type_K, type_V, c_perm>
                (Qg_base, q_row, Q_tmp, K_h2, V_h2, maskh, ne01, logit_softcap, slope, KQ, KV_tmp,
                stride_K2, stride_V2, stride_mask, derived, KQ_max, KQ_sum, VKQ, k_VKQ_0, k_VKQ_max, col_Q_0, kv_q8, head_bias, rows);
        }
    } else {
        // Branch without out-of-bounds checks.  The last tile may extend past k_VKQ_max, where the
        // unchecked loads would read up to nbatch_fa - 1 rows past the KV data.  In a real model that
        // stays inside the KV cache tensor's slack, but an exact-size operand (test-backend-ops) can
        // reach the neighbouring allocation.  On RDNA2 the last tile therefore takes the checked form
        // (zero-fills the tail rows and keeps them out of the softmax; the ncols2 == 1 branch has
        // always checked its tail).  The checked form used to run for the whole loop and spilled
        // registers on gfx1030, which is why this branch avoided it -- as a single tail tile its cost
        // is measured in TODO 72.  Every other target keeps this branch as it was.
        for (int k_VKQ_0 = blockIdx.y*nbatch_fa; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y*nbatch_fa) {
            if (kq_blocks != nullptr && fattn_kq_group_masked(kq_blocks_tile, k_VKQ_0/nbatch_fa, nbatch_fa)) {
                continue;
            }
#if defined(RDNA2)
            if (k_VKQ_0 + nbatch_fa > k_VKQ_max) {
                constexpr bool oob_check_tail = true;
                flash_attn_tile_iter<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap, oob_check_tail, bias_indexed, use_sparse, use_kv_rows, type_K, type_V, c_perm>
                    (Qg_base, q_row, Q_tmp, K_h2, V_h2, maskh, ne01, logit_softcap, slope, KQ, KV_tmp,
                    stride_K2, stride_V2, stride_mask, derived, KQ_max, KQ_sum, VKQ, k_VKQ_0, k_VKQ_max, col_Q_0, kv_q8, head_bias, rows);
                continue;
            }
#endif // defined(RDNA2)
            constexpr bool oob_check = false;
            flash_attn_tile_iter<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap, oob_check, bias_indexed, use_sparse, use_kv_rows, type_K, type_V, c_perm>
                (Qg_base, q_row, Q_tmp, K_h2, V_h2, maskh, ne01, logit_softcap, slope, KQ, KV_tmp,
                stride_K2, stride_V2, stride_mask, derived, KQ_max, KQ_sum, VKQ, k_VKQ_0, k_VKQ_max, col_Q_0, kv_q8, head_bias, rows);
        }
    }

#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        KQ_sum[jc0] = warp_reduce_sum<warp_size>(KQ_sum[jc0]);
    }

    if constexpr (np > 1) {
        static_assert(cpw == 1, "bad cpw");
        static_assert(nbatch_fa*nbatch_K >= nwarps*DVp, "KV_tmp too small");

#ifdef FAST_FP16_AVAILABLE
        using T_VKQ_combine = std::conditional_t<use_bf16, float, half2>;
#else
        using T_VKQ_combine = float;
#endif // FAST_FP16_AVAILABLE
        T_VKQ_combine * VKQ_combine = (T_VKQ_combine *) KV_tmp;
        float * KQ_sum_combine = (float *) Q_tmp;

        if (threadIdx.y % np != 0) {
#ifdef FAST_FP16_AVAILABLE
            if constexpr (!use_bf16) {
                constexpr int cpy_ne_D = cpy_ne < (DVp/2)/warp_size ? cpy_ne : (DVp/2)/warp_size;
#pragma unroll
                for (int i0 = 0; i0 < DVp/2; i0 += warp_size*cpy_ne_D) {
                    ggml_cuda_memcpy_1<cpy_ne_D*4>(&VKQ_combine[threadIdx.y*(DVp/2) + i0 + threadIdx.x*cpy_ne_D], &VKQ[i0/warp_size]);
                }
            } else
#endif // FAST_FP16_AVAILABLE
            {
                constexpr int cpy_ne_D = cpy_ne < DVp/warp_size ? cpy_ne : DVp/warp_size;
#pragma unroll
                for (int i0 = 0; i0 < DVp; i0 += warp_size*cpy_ne_D) {
                    ggml_cuda_memcpy_1<cpy_ne_D*4>(
                        &VKQ_combine[threadIdx.y*DVp + i0 + threadIdx.x*cpy_ne_D], ((const float *) VKQ) + i0/warp_size);
                }
            }

            if (threadIdx.x == 0) {
                KQ_sum_combine[threadIdx.y] = KQ_sum[0];
            }

            return;
        }

        __syncthreads();

#pragma unroll
        for (int ip = 1; ip < np; ++ip) {
#ifdef FAST_FP16_AVAILABLE
            if constexpr (!use_bf16) {
                constexpr int cpy_ne_D = cpy_ne < (DVp/2)/warp_size ? cpy_ne : (DVp/2)/warp_size;
#pragma unroll
                for (int i0 = 0; i0 < DVp/2; i0 += warp_size*cpy_ne_D) {
                    __align__(16) half2 tmp[cpy_ne_D];
                    ggml_cuda_memcpy_1<cpy_ne_D*4>(tmp, &VKQ_combine[(threadIdx.y + ip)*(DVp/2) + i0 + threadIdx.x*cpy_ne_D]);
#pragma unroll
                    for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                        VKQ[i0/warp_size + i1] += tmp[i1];
                    }
                }
            } else
#endif // FAST_FP16_AVAILABLE
            {
                constexpr int cpy_ne_D = cpy_ne < DVp/warp_size ? cpy_ne : DVp/warp_size;
#pragma unroll
                for (int i0 = 0; i0 < DVp; i0 += warp_size*cpy_ne_D) {
                    __align__(16) float tmp[cpy_ne_D];
                    ggml_cuda_memcpy_1<cpy_ne_D*4>(tmp, &VKQ_combine[(threadIdx.y + ip)*DVp + i0 + threadIdx.x*cpy_ne_D]);
#pragma unroll
                    for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                        ((float *)VKQ)[i0/warp_size + i1] += tmp[i1];
                    }
                }
            }

            KQ_sum[0] += KQ_sum_combine[threadIdx.y + ip];
        }
    }

    // Attention sink: adjust KQ max and sum only for the first of all parallel blocks:
    if (sinks && blockIdx.y == 0) {
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc = jc0 + (threadIdx.y/np)*cpw;
            const float sink = ((const float *) sinks)[head0 + jc % ncols2];

            float KQ_max_new_j = fmaxf(KQ_max[jc0], sink);
            const float KQ_max_scale = expf(KQ_max[jc0] - KQ_max_new_j);
            KQ_max[jc0] = KQ_max_new_j;

            const float val = expf(sink - KQ_max[jc0]);
            KQ_sum[jc0] = KQ_sum[jc0]*KQ_max_scale + val;

            flash_attn_tile_rescale_VKQ(&VKQ[jc0*((DVp/2)/warp_size)], KQ_max_scale, (DVp/2)/warp_size);
        }
    }

    // Write back results:
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int jc = jc0 + (threadIdx.y/np)*cpw;

        const int j = jc / ncols2;
        const int c = jc % ncols2;

        if (ncols1 > 1 && col_Q_0 + j >= int(ne01.z)) {
            return;
        }

        const float rowsum = gridDim.y == 1 ? KQ_sum[jc0] : 1.0f;

        const int j_dst_unrolled = ((sequence*int(ne01.z) + col_Q_0 + j)*ne02 + head0 + c)*gridDim.y + blockIdx.y;

#ifdef FAST_FP16_AVAILABLE
        if constexpr (!use_bf16) {
            constexpr int cpy_ne_D = cpy_ne/2 < (DVp/2)/warp_size ? cpy_ne/2 : (DVp/2)/warp_size;
#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size*cpy_ne_D) {
                __align__(16) float2 tmp[cpy_ne_D];
#pragma unroll
                for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                    tmp[i1] = __half22float2(VKQ[jc0*((DVp/2)/warp_size) + i0/warp_size + i1]);
                    tmp[i1].x = fattn_normalize(tmp[i1].x, rowsum);
                    tmp[i1].y = fattn_normalize(tmp[i1].y, rowsum);
                }
                if (i0 + warp_size*cpy_ne_D <= DV/2 || i0 + threadIdx.x*cpy_ne_D < DV/2) {
                    ggml_cuda_memcpy_1<sizeof(tmp)>(&dst[j_dst_unrolled*DV + 2*i0 + threadIdx.x*(2*cpy_ne_D)], tmp);
                }
            }
        } else
#endif // FAST_FP16_AVAILABLE
        {
            constexpr int cpy_ne_D = cpy_ne < DVp/warp_size ? cpy_ne : DVp/warp_size;
#pragma unroll
            for (int i0 = 0; i0 < DVp; i0 += warp_size*cpy_ne_D) {
                if (i0 + warp_size*cpy_ne_D <= DV || i0 + threadIdx.x*cpy_ne_D < DV) {
#pragma unroll
                    for (int i1 = 0; i1 < cpy_ne_D/2; ++i1) {
                        float2 & val = VKQ[jc0*((DVp/2)/warp_size) + i0/(2*warp_size) + i1];
                        val.x = fattn_normalize(val.x, rowsum);
                        val.y = fattn_normalize(val.y, rowsum);
                    }
                    ggml_cuda_memcpy_1<cpy_ne_D*4>(
                        &dst[j_dst_unrolled*DV + i0 + threadIdx.x*cpy_ne_D],
                        &VKQ[jc0*((DVp/2)/warp_size) + i0/(2*warp_size)]);
                }
            }
        }

        if (gridDim.y != 1 && threadIdx.x == 0) {
            dst_meta[j_dst_unrolled] = make_float2(KQ_max[jc0], KQ_sum[jc0]);
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale, max_bias, m0, m1, n_head_log2, logit_softcap, kq_blocks_ptr, cell_pos_ptr, tok_lo_ptr, tok_hi_ptr,
        ne00, ne01, ne02, ne03,
              s01,  s02,  s03,
        ne10, ne11, ne12, ne13,
              s11,  s12,  s13,
              s21,  s22,  s23,
              ne31, ne32, ne33,
              s31,  s32,  s33, bias);
    NO_DEVICE_CODE;
#endif // FLASH_ATTN_AVAILABLE
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif // __clang__

// The padded GQA-6 fold is isolated in fattn-tile-gqa6-fold.cuh, compiled only in the dedicated
// HIP-only TU fattn-tile-gqa6-fold-dkq256-dv256-q8_0.cu. The ordinary tile kernels and launchers above
// are unmodified baseline; only this host dispatch references the fold, gated by RDNA3_0 + a symmetric
// native q8_0 K/V pair + GGML_HIP_FA_TILE_GQA6_FOLD (default ON; `=0` is the kill switch).
template <bool use_logit_softcap>
void ggml_cuda_flash_attn_ext_tile_gqa6_fold_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

extern template void ggml_cuda_flash_attn_ext_tile_gqa6_fold_case<false>(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
extern template void ggml_cuda_flash_attn_ext_tile_gqa6_fold_case<true >(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Default ON (the delivery's default-on policy): `GGML_HIP_FA_TILE_GQA6_FOLD=0` is the kill switch, read
// once per process.  DIAGNOSTIC.md §8 is the catalogue entry.
static inline bool ggml_cuda_fattn_tile_gqa6_fold_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_HIP_FA_TILE_GQA6_FOLD");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

static inline void ggml_cuda_fattn_tile_gqa6_fold_census(const int cc, const int n_q) {
    static const bool logged = [cc, n_q] {
        GGML_LOG_INFO("%s: padded GQA-6 tile fold ON (cc 0x%x, n_q %d, ncols1 1 / ncols2 8)\n", __func__, cc, n_q);
        return true;
    }();
    (void) logged;
}

// GGML_CUDA_FA_TILE_PERM=0: the q8_0 tile without the v_perm dequant.
template <int DKQ, int DV, int ncols1, int ncols2, bool use_logit_softcap, bool bias_indexed, ggml_type type_K, ggml_type type_V, bool use_kv_rows, bool use_sparse = false>
static auto fattn_tile_kernel() {
#ifdef GGML_USE_HIP
    if constexpr (type_K == GGML_TYPE_Q8_0 || type_V == GGML_TYPE_Q8_0) {
        static const bool perm = [] { const char * e = getenv("GGML_CUDA_FA_TILE_PERM"); return e == nullptr || atoi(e) != 0; }();
        if (perm) {
            return flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows, use_sparse, true>;
        }
    }
#endif // GGML_USE_HIP
    return flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows, use_sparse>;
}

template <int DKQ, int DV, int ncols2, bool use_logit_softcap, ggml_type type_K, ggml_type type_V, bool bias_indexed, bool use_kv_rows>
static void launch_fattn_tile_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    // Per operand: a K (or V) whose type is not the instance's own is converted to it by the launcher.
    const bool need_f16_K = K->type != type_K;
    const bool need_f16_V = V->type != type_V;

    // The instance's own native read type, per operand.  FATTN_KV_NATIVE_NONE = the launcher stages.
    // Passing it to launch_fattn is what keeps the launcher from skipping the staging of a q8_0/q4_0
    // operand this F16 instantiation would then read as F16 (mixed K/V pairs, test-backend-ops
    // FLASH_ATTN_EXT).  bf16 is read natively via the kernel's own T_K/T_V (its `kv_q8` type is NONE),
    // but the launcher must still be told not to stage it.
    //
    // Both halves of the pair are counted only when they agree, because launch_fattn takes ONE
    // kv_native_kernel override for the whole launch: a diagonal instance (the only pair the host
    // dispatch selects) passes its own code, and a mixed instance -- reachable only at
    // GGML_CUDA_FA_QUANTS=all, and never selected by ggml_cuda_fattn_tile_type -- passes NONE so the
    // launcher keeps the classic F16 conversion for both operands.
    constexpr int kv_native_cap_K =
        type_K == GGML_TYPE_BF16 ? FATTN_KV_NATIVE_BF16 : ggml_cuda_fattn_native_type_from_kernel<type_K>();
    constexpr int kv_native_cap_V =
        type_V == GGML_TYPE_BF16 ? FATTN_KV_NATIVE_BF16 : ggml_cuda_fattn_native_type_from_kernel<type_V>();

    const int id        = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[id].cc;
    const int warp_size = 32;

    constexpr size_t nbytes_shared = 0;

#ifdef GGML_USE_HIP
    // Upstream `bb5aacd61` (#30370) + `9eb67f8fe` (#32741): the sparse tile arm runs on GCN, CDNA and
    // RDNA1-4.  An F16 instance stages the operands that are not F16 already; a Q8_0 instance reads the raw cache.
    if constexpr (!bias_indexed && !use_kv_rows && ggml_cuda_flash_attn_ext_tile_may_use_sparse(type_K, type_V, DKQ, DV, ncols2, use_logit_softcap)) {
        // The Q8_0 instance only at the decode / verify widths on RDNA4 (measured on gfx1201), dense otherwise.
        // GGML_CUDA_FA_TILE_Q8_SPARSE=0: always dense.
        bool use_sparse = true;
        if constexpr (type_K == GGML_TYPE_Q8_0) {
            static const bool q8_sparse = [] { const char * e = getenv("GGML_CUDA_FA_TILE_Q8_SPARSE"); return e == nullptr || atoi(e) != 0; }();
            use_sparse = q8_sparse && GGML_CUDA_CC_IS_RDNA4(cc) && Q->ne[1] <= 8;
        }
        if (use_sparse && ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, DKQ, DV)) {
            const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, ncols2, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, ncols2, cc);
            fattn_kernel_t fattn_kernel = fattn_tile_kernel<DKQ, DV, 1, ncols2, use_logit_softcap, false, type_K, type_V, false, true>();
            launch_fattn<DV, 1, ncols2, char, char>
                (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa, need_f16_K, need_f16_V, /*stream_k*/ false, /*use_sparse*/ true,
                FATTN_KV_NATIVE_NONE, FATTN_KV_NATIVE_NONE, warp_size);
            return;
        }
    }
#endif // GGML_USE_HIP

    if (Q->ne[1] <= 8) {
        // Speculative verify batches (n_q = n_draft+1 <= 8) must produce the same
        // logits as decode (n_q = 1) for acceptance checks to be sound. The kernel
        // config (nwarps, nbatch_fa) is selected from cols_per_block, so decode and
        // verify must use the same cols_per_block here; use the n_q = 1 config.
        // Larger batches (prefill) keep the tuned configs below.
        constexpr int cols_per_block = ncols2 > 2 ? ncols2 : 2;
        const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
        const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
        fattn_kernel_t fattn_kernel = fattn_tile_kernel<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>();
        // The q_h2 argument must mirror the kernel-side q_global condition
        // (GGML_CUDA_FATTN_TILE_Q_GLOBAL && DKQ <= 256 && ncols >= 64): the wide RDNA2 kernels
        // read Q from the Q_h2 global half2 buffer, and omitting the argument here (default
        // false) passed a null pointer to the kernel -> illegal memory access (decode band).
        launch_fattn<DV, cols_per_block/ncols2, ncols2, char, char>
            (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa,
            need_f16_K, need_f16_V, false, false, kv_native_cap_K, kv_native_cap_V, warp_size, false,
            /*q_h2*/ GGML_CUDA_CC_IS_RDNA2(cc) && fast_fp16_available(cc) && DKQ <= 256 && cols_per_block >= 64);
        return;
    }

    // RDNA2 (gfx1030) took capped cols_per_block values here (D=512 <= 8, D=128 <= 8, D=576 <= 16,
    // D=256 MHA <= 8) as a workaround for kernels whose occupancy query returned 0 and aborted at the
    // GGML_ASSERT in launch_fattn.  That assert is now unreachable on RDNA2: launch_fattn computes the
    // RDNA2 occupancy itself from the kernel's VGPRs and LDS against a WGP (fattn-common.cuh, the
    // regsPerMultiprocessor = 32768 quirk) and only falls back to HIP's figure when that is larger, so
    // RDNA2 takes the same 32/64-column prefill tiles every other arch takes (r334, PR #338 -> folded
    // into block 05).  RDNA3/4 never entered this branch.
    const bool rdna2       = GGML_CUDA_CC_IS_RDNA2(cc);

#ifdef GGML_USE_HIP
    // Limit indexed bias tile widths to avoid spilling registers on AMD (upstream #33063); the
    // consumer path always reads max_cols == 64 here, so its dispatch is unchanged.
    constexpr int max_cols = !bias_indexed ? 64 : DKQ == 64 ? 32 : use_kv_rows ? 16 : 8;
    if constexpr (DKQ <= 128 && max_cols >= 64) {
        if (!(amd_mfma_available(cc) && ncols2 == 1) && Q->ne[1] > 32/ncols2) {
            constexpr int cols_per_block = 64;
            const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
            fattn_kernel_t fattn_kernel = fattn_tile_kernel<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>();
            launch_fattn<DV, cols_per_block/ncols2, ncols2, char, char>
                (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa,
                need_f16_K, need_f16_V, false, false, kv_native_cap_K, kv_native_cap_V, warp_size, false,
                /*q_h2*/ rdna2 && fast_fp16_available(cc) && DKQ <= 256 && cols_per_block >= 64);
            return;
        }
    }
#else
    constexpr int max_cols = DKQ <= 256 ? 32 : 16;
#endif // GGML_USE_HIP

    if constexpr (max_cols >= 32) {
        if (Q->ne[1] > 16/ncols2) {
            constexpr int cols_per_block = 32;
            const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
            fattn_kernel_t fattn_kernel = fattn_tile_kernel<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>();
            launch_fattn<DV, cols_per_block/ncols2, ncols2, char, char>
                (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa,
                need_f16_K, need_f16_V, false, false, kv_native_cap_K, kv_native_cap_V, warp_size, false,
                /*q_h2*/ rdna2 && fast_fp16_available(cc) && DKQ <= 256 && cols_per_block >= 64);
            return;
        }
    }

    if constexpr (ncols2 <= 16 && max_cols >= 16) {
        if (Q->ne[1] > 8/ncols2) {
            constexpr int cols_per_block = 16;
            const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
            fattn_kernel_t fattn_kernel = fattn_tile_kernel<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>();
            launch_fattn<DV, cols_per_block/ncols2, ncols2, char, char>
                (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa,
                need_f16_K, need_f16_V, false, false, kv_native_cap_K, kv_native_cap_V, warp_size, false,
                /*q_h2*/ rdna2 && fast_fp16_available(cc) && DKQ <= 256 && cols_per_block >= 64);
            return;
        }
    }

    if constexpr (ncols2 <= 8) {
        if (Q->ne[1] > 4/ncols2) {
            constexpr int cols_per_block = 8;
            const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
            fattn_kernel_t fattn_kernel = fattn_tile_kernel<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>();
            launch_fattn<DV, cols_per_block/ncols2, ncols2, char, char>
                (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa,
                need_f16_K, need_f16_V, false, false, kv_native_cap_K, kv_native_cap_V, warp_size, false,
                /*q_h2*/ rdna2 && fast_fp16_available(cc) && DKQ <= 256 && cols_per_block >= 64);
            return;
        }
    }

    if constexpr (ncols2 <= 4) {
        if (Q->ne[1] > 2/ncols2) {
            constexpr int cols_per_block = 4;
            const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
            fattn_kernel_t fattn_kernel = fattn_tile_kernel<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>();
            launch_fattn<DV, cols_per_block/ncols2, ncols2, char, char>
                (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa,
                need_f16_K, need_f16_V, false, false, kv_native_cap_K, kv_native_cap_V, warp_size, false,
                /*q_h2*/ rdna2 && fast_fp16_available(cc) && DKQ <= 256 && cols_per_block >= 64);
            return;
        }
    }

    if constexpr (ncols2 <= 2) {
        constexpr int cols_per_block = 2;
        const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
        const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
        fattn_kernel_t fattn_kernel = fattn_tile_kernel<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>();
        launch_fattn<DV, cols_per_block/ncols2, ncols2, char, char>
            (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa,
                need_f16_K, need_f16_V, false, false, kv_native_cap_K, kv_native_cap_V, warp_size, false,
                /*q_h2*/ rdna2 && fast_fp16_available(cc) && DKQ <= 256 && cols_per_block >= 64);
        return;
    }

    GGML_ABORT("fatal error");
}

template <int DKQ, int DV, bool use_logit_softcap, ggml_type type_K, ggml_type type_V>
static void launch_fattn_tile_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    // On NVIDIA (Pascal and older) the GQA optimizations seem to be detrimental in some cases.
    // However, for DKQ == 576, DV == 512 only the kernel variant with GQA optimizations is implemented.
    const int device_cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool nvidia = GGML_CUDA_CC_IS_NVIDIA(device_cc);
    const int gqa_limit = nvidia && gqa_ratio <= 4 && DV <= 256 ? 16 : INT_MAX;
    const ggml_tensor * mask = dst->src[3]; // null for a derived mask (upstream #32217 declaration)
    // A mask with a head dimension is not shared by the Q heads of a K/V head (upstream #32217), and the
    // mask is asked through the one predicate (ggml_cuda_flash_attn_ext_has_mask): a derived op carries
    // no mask tensor at src[3], and asking src[5] (the kv_rows form) alone made the derived form take the
    // ncols2 = 1 variants where the same op with a packed mask takes ncols2 > 1 (r268)
    const bool use_gqa_opt = ggml_cuda_flash_attn_ext_has_mask(KQV) && (mask == nullptr || mask->ne[2] == 1) &&
        max_bias == 0.0f && Q->ne[1] <= gqa_limit && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // RDNA2 (gfx1030) capped ncols2 <= 2 for D=128 (and, earlier, D=256) on the belief that the wider
    // GQA variants overflow the register file and abort; measured 4x8 launches run fine -- the manual
    // occupancy fallback keeps >= 1 block resident even when the kernel spills scratch -- and a GQA-8
    // D=128 decode was re-reading the KV cache 4x for it.  The cap is lifted (r334, PR #338 -> folded
    // into block 05), so RDNA2 takes the same ncols2 the rest of the archs do.

#ifdef GGML_USE_HIP
    // The fold's own kernel reads BOTH operands natively as q8_0 (it is a copy of the tile kernel with one
    // K/V type), so a MIXED pair (optional 0101: type_V != type_K) must never take it.  The check is on the
    // instance's pair AND on the operands, so a later mixed-K/V layer needs no edit here.
    if constexpr (DKQ == 256 && DV == 256 && type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0) {
        if (K->type == GGML_TYPE_Q8_0 && dst->src[2]->type == GGML_TYPE_Q8_0 &&
                GGML_CUDA_CC_IS_RDNA3_0(device_cc) && ggml_cuda_fattn_tile_gqa6_fold_enabled() && use_gqa_opt &&
                Q->ne[1] <= 8 && gqa_ratio == 6) {
            ggml_cuda_fattn_tile_gqa6_fold_census(device_cc, Q->ne[1]);
            ggml_cuda_flash_attn_ext_tile_gqa6_fold_case<use_logit_softcap>(ctx, dst);
            return;
        }
    }
#endif // GGML_USE_HIP

    if constexpr (DKQ == 64 || DKQ == 128) {
        if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
            if (dst->src[5]) {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, type_K, type_V, true, true>(ctx, dst);
            } else {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, type_K, type_V, true, false>(ctx, dst);
            }
            return;
        }
    }

    if constexpr (DKQ == 320) {
        // This branch is only used for Mistral Small 4 which has a GQA ratio of 32.
        // On AMD, simply use that GQA ratio with 32 columns / block since we always have enough SRAM.
        // On NVIDIA however, the tile kernel is only used for GPUs that can't use the mma kernel (Pascal and older).
        // Therefore, use a GQA ratio of 16 with 16 columns / block to stay below 48 kiB of SRAM / block.
#ifdef GGML_USE_HIP
        if (use_gqa_opt && gqa_ratio % 32 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 32, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
#else
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 16, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
#endif // GGML_USE_HIP
        GGML_ABORT("flash-attn tile (320/256): expected GQA ratio multiple of 32");
    }

    if constexpr (DKQ == 576) {
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 16, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 4, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
    }

    if constexpr (DKQ == 192) {
        // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 16, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV,  8, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
        GGML_ABORT("flash-attn tile (192/128): expected GQA ratio multiple of 8");
    }

    if constexpr (DKQ <= 512 && DKQ != 320 && DKQ != 192) {
        if constexpr (DKQ == 64 || DKQ == 80 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
            if (use_gqa_opt && gqa_ratio % 8 == 0) {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 8, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
                return;
            }

            if (use_gqa_opt && gqa_ratio % 4 == 0) {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 4, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
                return;
            }
        }

        if constexpr (DKQ == 64 || DKQ == 96 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
            if (use_gqa_opt && gqa_ratio % 2 == 0) {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 2, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
                return;
            }
        }

        if constexpr (DV <= 256) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
    }
    GGML_ABORT("fatal error");
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
void ggml_cuda_flash_attn_ext_tile_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    float logit_softcap;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap == 0.0f) {
        constexpr bool use_logit_softcap = false;
        launch_fattn_tile_switch_ncols2<DKQ, DV, use_logit_softcap, type_K, type_V>(ctx, dst);
    } else {
        constexpr bool use_logit_softcap = true;
        launch_fattn_tile_switch_ncols2<DKQ, DV, use_logit_softcap, type_K, type_V>(ctx, dst);
    }
}

void ggml_cuda_flash_attn_ext_tile(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Explicit instantiations, used by the autogenerated template-instances/fattn-tile-*.cu.
//
// Since D104 a tile instance is a (type_K, type_V) PAIR carrying every head size inside its TU
// (upstream 94a1e4b72's form), so the definition macro is upstream's
// `DECL_FATTN_TILE_CASE(DKQ, DV, type_K, type_V)` -- which is exactly what generate_cu_files.py
// emits, one file per pair.
//
// Every pair the dispatch in fattn-tile.cu can select has to be DECLARED here rather than instantiated
// implicitly in that TU.  The dispatch names each pair it can reach, so without these declarations the
// dispatch TU instantiates the whole tile family once per pair itself -- that was 509 s of the build's
// 538 s wall time on a 16-core machine (measured 2026-09-15, gfx1201, the delivery's runtime-typed
// form).  Splitting them across the generated files lets them compile in parallel; the kernels
// themselves are byte-identical either way.  A pair the configuration does not compile is a
// declaration with no definition, which is harmless: the dispatch only names a pair under
// `if constexpr (GGML_CUDA_FA_<type_K>_<type_V>)`.
#define DECL_FATTN_TILE_CASE(DKQ, DV, type_K, type_V)                               \
    template void ggml_cuda_flash_attn_ext_tile_case                                \
    <DKQ, DV, type_K, type_V>(ggml_backend_cuda_context & ctx, ggml_tensor * dst)

#define EXTERN_DECL_FATTN_TILE_CASE(DKQ, DV, type_K, type_V)                        \
    extern template void ggml_cuda_flash_attn_ext_tile_case                         \
    <DKQ, DV, type_K, type_V>(ggml_backend_cuda_context & ctx, ggml_tensor * dst)

// The 12 head sizes the generator emits per (type_K, type_V) TU.
#define EXTERN_DECL_FATTN_TILE_HEADS(type_K, type_V)                                \
    EXTERN_DECL_FATTN_TILE_CASE( 40,  40, type_K, type_V);                          \
    EXTERN_DECL_FATTN_TILE_CASE( 64,  64, type_K, type_V);                          \
    EXTERN_DECL_FATTN_TILE_CASE( 72,  72, type_K, type_V);                          \
    EXTERN_DECL_FATTN_TILE_CASE( 80,  80, type_K, type_V);                          \
    EXTERN_DECL_FATTN_TILE_CASE( 96,  96, type_K, type_V);                          \
    EXTERN_DECL_FATTN_TILE_CASE(112, 112, type_K, type_V);                          \
    EXTERN_DECL_FATTN_TILE_CASE(128, 128, type_K, type_V);                          \
    EXTERN_DECL_FATTN_TILE_CASE(192, 128, type_K, type_V);                          \
    EXTERN_DECL_FATTN_TILE_CASE(256, 256, type_K, type_V);                          \
    EXTERN_DECL_FATTN_TILE_CASE(320, 256, type_K, type_V);                          \
    EXTERN_DECL_FATTN_TILE_CASE(512, 512, type_K, type_V);                          \
    EXTERN_DECL_FATTN_TILE_CASE(576, 512, type_K, type_V)

// TYPES_KV x TYPES_KV: the pairs ggml_cuda_fattn_instances() may compile (the 9 diagonal pairs at the
// shipped GGML_CUDA_FA_QUANTS default, all 81 with `=all`).
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F16,     GGML_TYPE_F16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F16,     GGML_TYPE_Q4_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F16,     GGML_TYPE_Q5_1);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F16,     GGML_TYPE_Q8_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F16,     GGML_TYPE_BF16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F16,     GGML_TYPE_IQ4_NL);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F16,     GGML_TYPE_F8_E4M3);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q4_0,    GGML_TYPE_F16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q4_0,    GGML_TYPE_Q4_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q4_0,    GGML_TYPE_Q5_1);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q4_0,    GGML_TYPE_Q8_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q4_0,    GGML_TYPE_BF16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q4_0,    GGML_TYPE_IQ4_NL);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q4_0,    GGML_TYPE_F8_E4M3);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q5_1,    GGML_TYPE_F16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q5_1,    GGML_TYPE_Q4_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q5_1,    GGML_TYPE_Q5_1);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q5_1,    GGML_TYPE_Q8_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q5_1,    GGML_TYPE_BF16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q5_1,    GGML_TYPE_IQ4_NL);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q5_1,    GGML_TYPE_F8_E4M3);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q8_0,    GGML_TYPE_F16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q8_0,    GGML_TYPE_Q4_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q8_0,    GGML_TYPE_Q5_1);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q8_0,    GGML_TYPE_Q8_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q8_0,    GGML_TYPE_BF16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q8_0,    GGML_TYPE_IQ4_NL);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_Q8_0,    GGML_TYPE_F8_E4M3);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_BF16,    GGML_TYPE_F16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_BF16,    GGML_TYPE_Q4_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_BF16,    GGML_TYPE_Q5_1);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_BF16,    GGML_TYPE_Q8_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_BF16,    GGML_TYPE_BF16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_BF16,    GGML_TYPE_IQ4_NL);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_BF16,    GGML_TYPE_F8_E4M3);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_IQ4_NL,  GGML_TYPE_F16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_IQ4_NL,  GGML_TYPE_Q4_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_IQ4_NL,  GGML_TYPE_Q5_1);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_IQ4_NL,  GGML_TYPE_Q8_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_IQ4_NL,  GGML_TYPE_BF16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_IQ4_NL,  GGML_TYPE_IQ4_NL);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_IQ4_NL,  GGML_TYPE_F8_E4M3);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F8_E4M3, GGML_TYPE_F16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F8_E4M3, GGML_TYPE_Q4_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F8_E4M3, GGML_TYPE_Q5_1);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F8_E4M3, GGML_TYPE_IQ4_NL);
EXTERN_DECL_FATTN_TILE_HEADS(GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3);

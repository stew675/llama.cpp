#pragma once
#include "common-reduce.cuh"

#include "common.cuh"

// The GDN output gated norm of one 128-wide head row -- RMS_NORM(x) * w * op(z), quantized to Q8_1 for the ssm_out
// matmul -- in the pieces unary_gated_q8_1_norm_kernel (unary.cu) and the GDN kernel's finisher
// (gated_delta_net.cu, ggml_cuda_gdn_ng_*) share, so both compile the same arithmetic.  Thread `col` owns column col.

// the GDN kernel's finisher (gated_delta_net_cuda<..., NG = true>): the last CTA of a head computes the norm rows
struct gdn_ng_args {
    int *         ctr;      // per (sequence, head) arrival counters: zero between launches, the finisher resets its own
    const float * z;        // the gate operand
    int64_t       z_s1;     // its head stride, in floats
    int64_t       z_s2;     // its token stride, in floats
    const float * w;        // the norm weight [128]
    float         eps;
    block_q8_1 *  y;        // the ssm_out matmul's Q8_1 input (its quantize-cache entry)
    int64_t       row_len;  // that matmul's src1 row length
};

// rms_norm's `tmp += x*x` from 0 for a column value
static __device__ __forceinline__ float gdn_ng_sq(const float xi) {
    float tmp = 0.0f;
    tmp += xi * xi;
    return tmp;
}

// rms_norm's scale from the row's sum of squares
static __device__ __forceinline__ float gdn_ng_scale(const float sum, const float eps) {
    const float mean = sum / 128;
    return rsqrtf(mean + eps);
}

// unary.cu's op_sigmoid
static __device__ __forceinline__ float gdn_ng_sigmoid(const float x) {
    return 1.0f / (1.0f + expf(-x));
}

// column col of row r: (scale * x) * w gated by op(z), and its share of the row's Q8_1 block (one warp = one block)
template <float (*op)(float)>
static __device__ __forceinline__ void gdn_ng_q8_1(const float x, const float z, const float w, const float scale,
        block_q8_1 * y, const int64_t i, const int64_t row_len, const int lane) {
    const float g = scale * x * w;
    const float v = op(z) * g;

    const int64_t blocks_per_row = (GGML_PAD(row_len, MATRIX_ROW_PADDING)) / QK8_1;
    const int64_t ib = (i / row_len) * blocks_per_row + (i % row_len) / QK8_1;

    float amax = fabsf(v);
    amax = warp_reduce_max<32>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    const int sum = warp_reduce_sum<32, true>((int) q);

    y[ib].qs[lane] = q;
    if (lane == 0) {
        y[ib].ds = make_half2(d, d * sum);
    }
}

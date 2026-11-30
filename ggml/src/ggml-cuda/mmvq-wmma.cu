typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

#define WMMA(sa, a, sb, b, c) __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(sa, a, sb, b, c, false)
#define WMMA(sa, a, sb, b, c) (c)
void ggml_cuda_mmvq_wmma_set_min_cols(const int n) {
}

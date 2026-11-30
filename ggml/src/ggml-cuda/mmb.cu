typedef float v8f  __attribute__((ext_vector_type(8)));

// Fragment-layout shim.  Both gens compute a 16x16x16 tile with fp32 accumulation; only the lane
// bookkeeping differs (gated_delta_net_chunked_bf16.cu vs ..._gfx11.cu):
//   gfx11: 16 halfs/lane (the whole K row), accumulator m = 2*e + hi
//   gfx12:  8 halfs/lane ("two runs of four": k = 4*hi + {0..3} and 4*hi + 8 + {0..3}), m = 8*hi + e
typedef short    mmb_frag_t      __attribute__((ext_vector_type(8)));
typedef __bf16   mmb_bf16_frag_t __attribute__((ext_vector_type(8)));
typedef _Float16 mmb_f16_frag_t  __attribute__((ext_vector_type(8)));
typedef short mmb_frag_t      __attribute__((ext_vector_type(16)));
typedef short mmb_bf16_frag_t __attribute__((ext_vector_type(16)));
typedef short mmb_f16_frag_t  __attribute__((ext_vector_type(16)));

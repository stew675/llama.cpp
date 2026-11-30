typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

// The wide-VDR MoE expert entry points (mul_mat_vec_q_moe) are a RDNA4/RDNA3_0
// (gfx12xx / gfx1100) optimisation.  Every other target -- notably RDNA3_5
// (gfx115x), where the wide chunk never verified -- uses the dense VDR, so the
// MoE expert matmul reduces exactly like the rest of that arch.  Scope it here,
// once, for both selectors below: a per-quant gate is how the Q4_K/Q6_K arms
// (the Q4_K_M expert types) once leaked onto gfx1151.

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-rdna-host.cuh"
#include "mmq.cuh"
#include "mmq-config.cuh"
#include "mmq-moe-kq-f16.cuh"
#include "mmq-few.cuh"
#include "mmb.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "graph.cuh"            // ggml_cuda_stream_context (the concurrent-region guard)

#include <climits>
#include <cstdint>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_q_case<GGML_TYPE_TQ1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_q_case<GGML_TYPE_TQ2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Fused gate+up+GLU dispatch (the mul_mat_id_glu_ops pattern). The fused
// kernel is only instantiated for the types listed here; other types fall back
// to the 3-op sequence via the try_fuse gate.
//
// The fused-gate prompt (moe_mmq_type) and the DECL_MMQ_CASE_GATE instantiations only cover
// Q3_K/Q4_K/Q5_K/Q8_0/Q6_K, none of which are FP4, so the activation precision is always Q8_1.
// Keep that explicit: if an FP4 gate type is ever added, its Q4 (W4A4) arm must be threaded here
// like ggml_cuda_mul_mat_q_switch_type does for MXFP4/NVFP4 - a hardcoded Q8 would silently
// disable the Blackwell W4A4 path.  (wip/mmq-prec-gate-fp4.)
static void ggml_cuda_mul_mat_q_switch_type_gate(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    GGML_ASSERT(prec_src1 == GGML_PREC_Q8);
    switch (args.type_x) {
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8, false, true>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8, false, true>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8, false, true>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8, false, true>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8, false, true>(ctx, args, stream);
            break;
        default:
            fprintf(stderr, "gate type = %d\n", (int) args.type_x);
            GGML_ABORT("fatal error: fused gate MMQ not implemented for this type");
            break;
    }
}

static void ggml_cuda_mmq_select_J(const ggml_type type, const bool fallback, const int cc, const size_t smpbo,
        const ggml_prec prec_src1, const int64_t ncols_opt,
        const bool has_ids, const int64_t nchannels_y, const int64_t ncols_dst, const bool has_gate,
        int & J_best, int & nthreads_best);

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
// Upstream's API, answered by the delivery's selector (which is a superset: the RDNA3.5/RDNA4 routed-compact
// bands, GGML_CUDA_MMQ_J_MAX and the fused-gate register cap all live in ggml_cuda_mmq_select_J).
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int nthreads_best_local = 0;
    ggml_cuda_mmq_select_J(type, fallback, cc, smpbo, prec_src1, ncols,
        /*has_ids=*/false, /*nchannels_y=*/1, /*ncols_dst=*/ncols, /*has_gate=*/false, J_best, nthreads_best_local);
    if (nthreads_best != nullptr) {
        *nthreads_best = nthreads_best_local;
    }
    return J_best;
}

// Select the MMQ J tile width + per-tile nthreads.  Upstream #29953 moved this out of
// mul_mat_q_switch_J into the callers; this is the delivery's shared implementation, carrying
// block 04's GGML_CUDA_MMQ_J_MAX cap, block 13's RDNA3.5 routed-compact widths and the
// fused-gate register cap.  `has_ids`/`nchannels_y`/`ncols_dst` drive the routed selection;
// `has_gate` (the fused gate+up single-kernel path) applies the per-type J cap.
static void ggml_cuda_mmq_select_J(const ggml_type type, const bool fallback, const int cc, const size_t smpbo,
        const ggml_prec prec_src1, const int64_t ncols_opt,
        const bool has_ids, const int64_t nchannels_y, const int64_t ncols_dst, const bool has_gate,
        int & J_best, int & nthreads_best) {
    J_best = 0;
    nthreads_best = 0;
    int ntiles_J_best = INT_MAX;

    // RDNA3.5 and RDNA4 (as in r49's mul_mat_q_switch_J: mmq_routed_compact_arch_ok); RDNA4 gets the IQ-type bands
    if (!has_gate && has_ids && mmq_rdna3_5_id_n_experts_ok(nchannels_y) && mmq_routed_compact_arch_ok(cc) && !fallback) {
        // RDNA3.5 mul_mat_id: pick the J width from the rows-per-expert range instead of the generic
        // tile-count loop (which sizes J to the flattened row count and leaves every per-expert tile
        // mostly empty). Mirrors halo-box/strix-llama.cpp mmq_rdna3_5_id_get_J (gfx1151-measured).
        if ((type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ3_XXS) &&
                (ncols_dst + nchannels_y - 1) / nchannels_y == 48) {
            constexpr int J_rdna3_5 = 48;
            const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J_rdna3_5, fallback, cc, prec_src1);
            if (config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, cc) <= smpbo) {
                J_best = J_rdna3_5;
                nthreads_best = config.nthreads;
                ntiles_J_best = 1;
            }
        } else {
            const int64_t rows_per_expert = (ncols_dst + nchannels_y - 1) / nchannels_y;
            const bool use_j48_128e = mmq_rdna3_5_id_use_j48_128e(type, nchannels_y, rows_per_expert);
            int J_rdna3_5 = use_j48_128e ? 48 : mmq_rdna3_5_id_get_J(type, rows_per_expert, mmq_rdna3_id_iq_bands(cc));
            // read once: this runs for every MUL_MAT(_ID) and getenv() is expensive on Windows
            static const int q6_compact_j = [] {
                const char * env = getenv("GGML_Q6_COMPACT_J");
                return env != nullptr ? atoi(env) : -1;
            }();
            if (type == GGML_TYPE_Q6_K && q6_compact_j >= 0) {
                J_rdna3_5 = q6_compact_j;
            }
            if (J_rdna3_5 != 0) {
                const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J_rdna3_5, fallback, cc, prec_src1);
                if (config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, cc) <= smpbo) {
                    J_best = J_rdna3_5;
                    nthreads_best = config.nthreads;
                    ntiles_J_best = 1;
                }
            }
        }
    }

    // GGML_CUDA_MMQ_J_MAX caps the maximum tile width considered (block 04's A/B perf knob;
    // a value < 8 is ignored).  Read once: this runs for every MUL_MAT(_ID).
    static const int mmq_j_max = [] {
        const char * env = getenv("GGML_CUDA_MMQ_J_MAX");
        return env != nullptr ? atoi(env) : 0;
    }();
    int J_cap = 128;
    if (mmq_j_max >= 8) {
        J_cap = std::min(J_cap, mmq_j_max);
    }
    if (has_gate) {
        // The fused gate+up kernel keeps two accumulators live; J_max_gate is per-type, measured
        // on RDNA4 (gfx1151/gfx1100 validation 2026-09-05).
        const int J_max_gate = (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA3_0(cc))
            ? (type == GGML_TYPE_Q6_K ? 64 :
               type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? 96 :
               type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q3_K ? 64 : 128)
            : 128;
        J_cap = std::min(J_cap, J_max_gate);
    }

    for (int J = 8; J <= J_cap && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }
        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }
        const int ntiles_x = (ncols_opt + config.J - 1) / config.J;
        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            nthreads_best = config.nthreads;
            ntiles_J_best = ntiles_x;
        }
    }
}

static moe_cache_l1_src mmq_resolve_prefill_l1(const ggml_tensor * weight, int device, cudaStream_t stream) {
    moe_cache_l1_src l1 = {};
    if (weight == nullptr || !moe_cache_has_prefill_l1_staged()) {
        return l1;
    }
    const void *    arena  = nullptr;
    const int32_t * prs    = nullptr;
    int             slots  = 0;
    size_t          stride = 0;
    if (moe_cache_get_prefill_l1(weight, device, &arena, &prs, &slots, &stride)) {
        l1.arena  = (const char *) arena;
        l1.prs    = prs;
        l1.slots  = slots;
        l1.stride = stride;
    } else {
        moe_cache_materialize_prefill_l1(weight->data, device, stream);
    }
    return l1;
}

static bool ggml_cuda_mul_mat_q_pair_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst0, ggml_tensor * dst1,
                              const ggml_tensor * src0_0, const ggml_tensor * src0_1,
                              const ggml_tensor * ids_o, ggml_tensor * glu_dst) {
    GGML_ASSERT(dst0->src[1] == dst1->src[1]);
    GGML_ASSERT(dst0->src[2] == dst1->src[2]);

    // TODO #327: a cache-served (in-place) table is handed in as `src0_i` -- a shallow copy whose `data` is the
    // arena -- and the routing as `ids_o` (the slot remap when the tier publishes one, the raw ids otherwise).
    // The pair kernel takes both tables and the routing as plain pointers, so the redirect reaches BOTH lanes
    // and the ONE shared quantize/compaction, which is why it is done here and not per lane.
    const ggml_tensor * src0s[] = { src0_0 ? src0_0 : dst0->src[0], src0_1 ? src0_1 : dst1->src[0] };
    ggml_tensor * dsts[] = { dst0, dst1 };
    const ggml_tensor * src1 = dst0->src[1];
    // upstream a38695013: src[2] is the weight scale on a dense MUL_MAT, ids only on MUL_MAT_ID
    const ggml_tensor * ids = ids_o ? ids_o : (dst0->op == GGML_OP_MUL_MAT_ID ? dst0->src[2] : nullptr);
    const ggml_tensor * src0 = src0s[0];

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst0->type == GGML_TYPE_F32 && dst1->type == GGML_TYPE_F32);
    GGML_ASSERT(mmq_get_q8_1_ds_layout(src0->type, cc) == mmq_get_q8_1_ds_layout(src0s[1]->type, cc));
    // The dispatch (ggml_cuda_try_fuse) excludes the native-FP4 types, so this function always
    // quantizes to Q8_1 and the per-tensor prec handed to ggml_cuda_mul_mat_q_switch_type is Q8.
    // An FP4 weight here would need the fp4 quantize + scale path this function does not implement;
    // keep the exclusion explicit.  (wip/mmq-prec-gate-fp4.)
    GGML_ASSERT(src0->type    != GGML_TYPE_NVFP4 && src0->type    != GGML_TYPE_MXFP4);
    GGML_ASSERT(src0s[1]->type != GGML_TYPE_NVFP4 && src0s[1]->type != GGML_TYPE_MXFP4);

    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    cudaStream_t stream = ctx.stream();
    // gfx1151: chunk the q8_1 mmq-feed quantize (see quantize.cuh)
    const int q8_1_chunks = ggml_cuda_quantize_mmq_q8_1_n_chunks(cc);

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t ts_src1 = ggml_type_size(src1->type);
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const float * src1_d = (const float *) src1->data;

    if (ids == nullptr) {
        // dense pair (e.g. shared-expert up+gate): one quantize of the shared activation
        size_t nbytes_src1_q8_1 = ne13*ne12*ne11*ne10_padded * sizeof(block_q8_1_mmq) / QK8_1_MMQ;
        int J_best_i[2]        = {0, 0};
        int nthreads_best_i[2] = {0, 0};
        for (int i = 0; i < 2; ++i) {
            const ggml_tensor * src0_i = src0s[i];
            GGML_ASSERT(dsts[i]->src[1] == src1);
            GGML_ASSERT(src0_i->ne[0] == ne10);
            const bool fallback = src0_i->ne[1] % 128 != 0;
            ggml_cuda_mmq_select_J(src0_i->type, fallback, cc, smpbo, GGML_PREC_Q8, /*ncols_opt=*/ne11,
                /*has_ids=*/false, /*nchannels_y=*/1, /*ncols_dst=*/ne11, /*has_gate=*/false,
                J_best_i[i], nthreads_best_i[i]);
            // On RDNA4 dense Q8_0, J=128 uses I=128; for small-M shapes (e.g. M=512, T=512..1024 -> 16..32 WGs on 64 CUs),
            // dropping to J=64 (I=64 -> 64..128 WGs) fills all CUs without hurting large-M GEMMs.
            // (On RDNA4 HIP, multiProcessorCount reports WGPs = CU/2, so nsm * 2 is the CU count.)
            if (!fallback && GGML_CUDA_CC_IS_RDNA4(cc) && src0_i->type == GGML_TYPE_Q8_0 && J_best_i[i] == 128) {
                const int ncu = ggml_cuda_info().devices[id].nsm * 2;
                if (((src0_i->ne[1] + 127) / 128) * ((ne11 + 127) / 128) < ncu) {
                    const ggml_cuda_mmq_config c64 = ggml_cuda_mmq_get_config(src0_i->type, 64, fallback, cc, GGML_PREC_Q8);
                    if (c64.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(c64, cc) <= smpbo) {
                        J_best_i[i] = 64;
                        nthreads_best_i[i] = c64.nthreads;
                    }
                }
            }
            GGML_ASSERT(J_best_i[i] > 0);
            const size_t chunk = (size_t) nthreads_best_i[i] * sizeof(int);
            const size_t pad   = ((size_t) J_best_i[i]*sizeof(block_q8_1_mmq) + chunk - 1)/chunk*chunk;
            nbytes_src1_q8_1 = std::max(nbytes_src1_q8_1,
                ne13*ne12*ne11*ne10_padded * sizeof(block_q8_1_mmq) / QK8_1_MMQ + pad);
        }
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                               ne10_padded, ne11, ne12, ne13, q8_1_chunks, stream);
        CUDA_CHECK(cudaGetLastError());
        const int64_t s12_q = ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13_q = ne12 * s12_q;
        for (int i = 0; i < 2; ++i) {
            const ggml_tensor * src0_i = src0s[i];
            ggml_tensor * dst_i = dsts[i];
            const size_t ts_src0 = ggml_type_size(src0_i->type);
            const int64_t s01 = src0_i->nb[1] / ts_src0;
            const int64_t s02 = src0_i->nb[2] / ts_src0;
            const int64_t s03 = src0_i->nb[3] / ts_src0;
            const size_t ts_dst = ggml_type_size(dst_i->type);
            const int64_t s1 = dst_i->nb[1] / ts_dst;
            const int64_t s2 = dst_i->nb[2] / ts_dst;
            const int64_t s3 = dst_i->nb[3] / ts_dst;
            // ntj is the number of J-tiles in the ne11 direction (upstream consumes it directly as the
            // grid's x); it used to be `ncols_max`, a column COUNT the launcher divided by J itself.
            const int64_t ntj_i = (ne11 + J_best_i[i] - 1) / J_best_i[i];
            const mmq_args args = {
                (const char *) src0_i->data, src0_i->type, (const int *) src1_q8_1.get(), nullptr, nullptr, (void *) dst_i->data,
                nullptr, nullptr, dst_i->type,
                src0_i->ne[0], src0_i->ne[1], dst_i->ne[1], s01, ne11, s1,
                src0_i->ne[2], ne12, s02, s12_q, s2,
                src0_i->ne[3], ne13, s03, s13_q, s3,
                ntj_i, J_best_i[i]};
            const ggml_prec prec_i = ggml_cuda_mmq_get_prec_src1(src0_i->type, ggml_prec_get_src(dst_i, 1), cc);
            ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_i);
        }
        return false;
    }

    // MUL_MAT_ID pair (sparse-MoE gate+up): one mm_ids_helper + one dedup-scatter quantize
    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(src1->nb[2] % src1->nb[1] == 0);
    GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
    GGML_ASSERT(src0s[0]->ne[2] == src0s[1]->ne[2]);

    // ISOLATION HOOK: run the two muls through the ORIGINAL single-node path (no merge)
    static const bool pair_2x = getenv("GGML_PAIR_2X") != nullptr;
    if (pair_2x) {
        ggml_cuda_mul_mat_q(ctx, src0s[0], src1, ids, dst0, nullptr, nullptr);
        ggml_cuda_mul_mat_q(ctx, src0s[1], src1, ids, dst1, nullptr, nullptr);
        return false;
    }

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12*n_expert_used;
    GGML_ASSERT(ne11 == 1 && n_expert_used > 1);
    const bool dedup_bcast = true;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), src0s[0]->ne[2] + 1);

    size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * sizeof(block_q8_1_mmq) / QK8_1_MMQ;
    int J_best_i[2]        = {0, 0};
    int nthreads_best_i[2] = {0, 0};
    for (int i = 0; i < 2; ++i) {
        const ggml_tensor * src0_i = src0s[i];
        const bool fallback = src0_i->ne[1] % 128 != 0;
        int64_t ncols_opt = ne12;
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) {
            // each expert only sees ne12*n_expert_used/ne02 tokens on average
            ncols_opt = (ne12*n_expert_used + src0_i->ne[2] - 1) / src0_i->ne[2];
        }
        ggml_cuda_mmq_select_J(src0_i->type, fallback, cc, smpbo, GGML_PREC_Q8, ncols_opt,
            /*has_ids=*/true, /*nchannels_y=*/src0_i->ne[2], /*ncols_dst=*/ne_get_rows, /*has_gate=*/false,
            J_best_i[i], nthreads_best_i[i]);
        GGML_ASSERT(J_best_i[i] > 0);
        const size_t chunk = (size_t) nthreads_best_i[i] * sizeof(int);
        const size_t pad   = ((size_t) J_best_i[i]*sizeof(block_q8_1_mmq) + chunk - 1)/chunk*chunk;
        nbytes_src1_q8_1 = std::max(nbytes_src1_q8_1,
            ne12*n_expert_used*ne10_padded * sizeof(block_q8_1_mmq) / QK8_1_MMQ + pad);
    }

    // One tile_spec per arm: its entries are seam-aligned to the J the arm runs with, and the two weight
    // tensors may land in different J bands.  The compaction itself (ids_src1/ids_dst) is J-independent,
    // so both helper calls write the same mapping and only tile_spec/expert_bounds differ.
    int64_t ntj_i[2] = {0, 0};
    for (int i = 0; i < 2; ++i) {
        // ntj = the tile count the helper writes for this J: either one tile per compact column (the
        // per-column layout) or the seam grid of J-tiles + one entry per expert (tile_spec carries the
        // expert, so the grid's channel dimension is 1 -- see args below).
        ntj_i[i] = ggml_cuda_mm_ids_n_tiles(src0s[i]->ne[2], ne_get_rows, J_best_i[i]);
    }
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec_0(ctx.pool(), ntj_i[0]);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec_1(ctx.pool(), ntj_i[1]);
    ggml_cuda_mm_id_tile_spec * tile_spec_i[2] = { tile_spec_0.get(), tile_spec_1.get() };
    const bool will_fuse_glu = glu_dst != nullptr && ggml_cuda_moe_kq_f16_glu_ok(
        src0s, src1, n_expert_used, glu_dst, GGML_CUDA_CC_IS_RDNA4(cc));
    {
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = src1->nb[2] / src1->nb[1];
        if (will_fuse_glu) {
            // Fused gate+up+SwiGLU writes only glu_dst: pass glu_dst to mm_ids_helper so any skipped slot (id -1)
            // is zeroed directly in glu_dst (silu(0)*0 == 0), and skip tile_spec_1 retiling.
            ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec_0.get(), expert_bounds.get(),
                src0s[0]->ne[2], ne12, n_expert_used, ne11, /*tile_width=*/J_best_i[0], si1, sis1, /*write_inverse =*/ dedup_bcast,
                /*dst =*/ (void *) glu_dst->data, glu_dst->ne[0],
                glu_dst->nb[1]/ggml_type_size(glu_dst->type), glu_dst->nb[2]/ggml_type_size(glu_dst->type), stream,
                nullptr, 0, 0, 0, glu_dst->type, GGML_TYPE_F32);
            CUDA_CHECK(cudaGetLastError());
            if (dsts[0]->type == GGML_TYPE_F32 && dsts[1]->type == GGML_TYPE_F32 &&
                    ggml_cuda_moe_kq_f16_mul_mat_id(ctx, src0s, dsts, 2, src1, n_expert_used, ids_dst.get(), expert_bounds.get(),
                    GGML_CUDA_CC_IS_RDNA4(cc), stream, glu_dst)) {
                return true;
            }
        }
        // ONE compaction for both arms: the ids mapping is tile-width independent (only the seams are not),
        // so the second arm's layout is re-emitted from the bounds this call writes instead of walking `ids`
        // again -- the duplicate launch measured +94 launches and ~2.7 % of 30B-A3B prefill (TODO #301).
        // BOTH dsts: this is the delivery's two-dst pair fusion, and a skipped slot (id -1) must read 0 in the two
        // outputs just as the per-op chain leaves it -- one unwritten dst is uninitialised compute memory (a NaN).
        // The helper's zeroing blocks run in this same launch, so this costs no extra launch; a graph with no -1
        // id zeroes nothing.  (r491: test-backend-ops -o MUL_MAT_FUSION's `skip=1` row DOES select this fusion --
        // use_id, n_used=8, b=1, 17 tokens -- so the earlier "unreachable from a test" claim was wrong.)
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec_0.get(), expert_bounds.get(),
            src0s[0]->ne[2], ne12, n_expert_used, ne11, /*tile_width=*/J_best_i[0], si1, sis1, /*write_inverse =*/ dedup_bcast,
            /*dst =*/ (void *) dsts[0]->data, dsts[0]->ne[0],
            dsts[0]->nb[1]/ggml_type_size(dsts[0]->type), dsts[0]->nb[2]/ggml_type_size(dsts[0]->type), stream,
            /*dst2=*/ (void *) dsts[1]->data, dsts[1]->ne[0],
            dsts[1]->nb[1]/ggml_type_size(dsts[1]->type), dsts[1]->nb[2]/ggml_type_size(dsts[1]->type),
            dsts[0]->type, dsts[1]->type);
        CUDA_CHECK(cudaGetLastError());
        if (J_best_i[1] == J_best_i[0]) {
            // identical tile width => identical seams, so arm 1 reuses arm 0's tile_spec
            tile_spec_i[1] = tile_spec_i[0];
        } else {
            ggml_cuda_launch_mm_id_retile(tile_spec_1.get(), expert_bounds.get(), src0s[0]->ne[2], ne12, n_expert_used,
                /*tile_width=*/J_best_i[1], stream);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    // routed-expert GEMM (mmq-moe-kq-f16.cuh): the default-on exact INT8-WMMA k-quant path (opt-in f16 with `GGML_CUDA_MOE_KQ_F16=1`) for Q4_K / Q5_K / Q6_K gate and up, and the default-on exact INT8-WMMA path for Q5_0 / Q8_0 and IQ/Q2_0 (`GGML_CUDA_MOE_KQ_I8_Q50_Q80=0` / `GGML_CUDA_MOE_KQ_I8_IQ=0` off)
    if (dsts[0]->type == GGML_TYPE_F32 && dsts[1]->type == GGML_TYPE_F32 &&
            ggml_cuda_moe_kq_f16_mul_mat_id(ctx, src0s, dsts, 2, src1, n_expert_used, ids_dst.get(), expert_bounds.get(),
            GGML_CUDA_CC_IS_RDNA4(cc), stream, nullptr)) {
        return false;
    }
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                /*stride_token=*/s12, ne10_padded, ne12, ne_get_rows, n_expert_used, q8_1_chunks, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const int64_t s12_q = ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13_q = ne12*s12_q;
    for (int i = 0; i < 2; ++i) {
        const ggml_tensor * src0_i = src0s[i];
        ggml_tensor * dst_i = dsts[i];
        const size_t ts_src0 = ggml_type_size(src0_i->type);
        const int64_t s01 = src0_i->nb[1] / ts_src0;
        const int64_t s02 = src0_i->nb[2] / ts_src0;
        const int64_t s03 = src0_i->nb[3] / ts_src0;
        const size_t ts_dst = ggml_type_size(dst_i->type);
        const int64_t s1 = dst_i->nb[1] / ts_dst;
        const int64_t s2 = dst_i->nb[2] / ts_dst;
        const int64_t s3 = dst_i->nb[3] / ts_dst;
        // ncols_opt drives the MMQ tile-size heuristic (smaller ntiles_x wins, the loop stops at
        // the first J that covers the row).  It must be set like ggml_cuda_mul_mat_q does; leaving
        // it 0 made every J give ntiles_x == 0, so the loop picked J=8 (the slowest tile).
        int64_t ncols_opt = ne12;
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) {
            // each expert only sees ne12*n_expert_used/ne02 tokens on average
            ncols_opt = (ne12*dst_i->ne[1] + src0_i->ne[2] - 1) / src0_i->ne[2];
        }
        mmq_args args = {
            (const char *) src0_i->data, src0_i->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec_i[i], (void *) dst_i->data,
            nullptr, expert_bounds.get(), dst_i->type,
            src0_i->ne[0], src0_i->ne[1], ne_get_rows, s01, ne_get_rows, s1,
            src0_i->ne[2], 1, s02, s12_q, s2,
            src0_i->ne[3], ne13, s03, s13_q, s3,
            ntj_i[i], J_best_i[i]};
        args.l1      = mmq_resolve_prefill_l1(src0_i, id, stream);
        args.l1_src0 = src0_i;
        const ggml_prec prec_i = ggml_cuda_mmq_get_prec_src1(src0_i->type, ggml_prec_get_src(dst_i, 1), cc);
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_i);
    }
    return false;
}

void ggml_cuda_mul_mat_q_pair(ggml_backend_cuda_context & ctx, ggml_tensor * dst0, ggml_tensor * dst1,
                              const ggml_tensor * src0_0, const ggml_tensor * src0_1,
                              const ggml_tensor * ids_o) {
    (void) ggml_cuda_mul_mat_q_pair_impl(ctx, dst0, dst1, src0_0, src0_1, ids_o, nullptr);
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const ggml_tensor * swiglu, bool swiglu_dense) {
    // D105 / T-33: the fused GLU arms below quantize silu(gate) * up through const float * operands
    // (quantize_mmq_q8_1_glu_cuda / _swiglu_cuda are F32-only), so a BF16 src1 must not reach them.
    GGML_ASSERT((!swiglu && !swiglu_dense) || src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        // Bias/scale are the dense arm's (upstream #29948) only.  `ids` is NOT dense-only: the routed
        // arm below (ggml_cuda_mul_mat_q_switch_type_gate, has_gate) reads both expert weight tables
        // with the ids mapping, which is how block 08's MoE gate/up+GLU prefill fusion calls this.
        // Upstream's assert dropped that arm at the r138 re-base and aborted on every model it fired
        // on (issue #241); a routed call can never reach the dense interleaved kernel because the ids
        // branch below only ever dispatches the has_gate kernel.
        // The narrowing is the GATE arm's, so it lives inside `if (gate)` below: upstream's fused-scale
        // arm (#26048, nvfp4 w_s) calls this with gate == nullptr and x_scale set, and the r277 form
        // (`GGML_ASSERT(gate && ...)`) aborted that call.
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            // The delivery's gate-arm narrowing (issue #241); it subsumes upstream's both-or-neither form.
            GGML_ASSERT(!fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    // halo-box merge (gated): chunk the q8_1 mmq-feed quantize on gfx1151 (see quantize.cuh)
    const int q8_1_chunks = ggml_cuda_quantize_mmq_q8_1_n_chunks(cc);

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    // The swiglu (down-projection fold) sources are a different pair from the fused gate weight above.
    const ggml_tensor * swiglu_gate = swiglu ? swiglu->src[0] : nullptr;
    const ggml_tensor * swiglu_up   = swiglu ? swiglu->src[1] : nullptr;
    if (swiglu && swiglu_dense) {
        GGML_ASSERT(!ids && swiglu_gate && swiglu_gate->type == GGML_TYPE_F32 &&
                    (swiglu_up == nullptr || swiglu_up->type == GGML_TYPE_F32));
        GGML_ASSERT(src1->ne[2] == 1 && src1->ne[3] == 1);
    } else if (swiglu) {
        GGML_ASSERT(src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_IQ4_NL);
        GGML_ASSERT(swiglu_gate && swiglu_up && swiglu_gate->type == GGML_TYPE_F32 && swiglu_up->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_are_same_shape(swiglu_gate, swiglu_up) && ggml_are_same_shape(swiglu_gate, src1));
    }

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate, swiglu_gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    int nstages_best  = 0;
    {
        int64_t ncols_opt = ne11;
        int64_t ncols_dst = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;
            ncols_dst = ne12 * n_expert_used;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (cc == GGML_CUDA_CC_BLACKWELL && !fallback && ncols_opt <= 16 &&
                    (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
                ncols_opt = ncols_opt <= 8 ? 16 : 32;
            }
        }

        // MoE: try a 2-stage config first, with tiles wider than the mean tokens per expert.
        auto get_config_pipe = [&](const int J) {
            const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1, 2);
            return config.type != GGML_TYPE_COUNT && (size_t) ggml_cuda_mmq_kq_pipe_nbytes_shared(config) <= smpbo;
        };
        if (ids && !fallback && ne13 == 1 && ncols_opt >= GGML_CUDA_MMQ_KQ_PIPE_J_MIN && ncols_opt <= 128 &&
                get_config_pipe(GGML_PAD(ncols_opt, 8))) {
            for (int J = GGML_PAD(std::min<int64_t>(128, std::max(ncols_opt + 16, 3*ncols_opt/2)), 8); J >= 8; J -= 8) {
                if (!get_config_pipe(J)) {
                    continue;
                }
                const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1, 2);
                if (ggml_cuda_mmq_moe_pipe_ok(config, fusion_device.gate != nullptr, src0->data, fusion_device.gate,
                        ne01, ne00, ne12*ids->ne[0], ne02, ggml_cuda_info().devices[id].nsm)) {
                    J_best        = J;
                    nthreads_best = config.nthreads;
                    nstages_best  = config.nstages;
                }
                break;
            }
        }
        if (nstages_best == 0) {
            ggml_cuda_mmq_select_J(src0->type, fallback, cc, smpbo, prec_src1, ncols_opt,
                /*has_ids=*/ids != nullptr, /*nchannels_y=*/ids != nullptr ? ne02 : 1, ncols_dst,
                /*has_gate=*/(fusion != nullptr && fusion->gate != nullptr), J_best, nthreads_best);
            if (!ids && !fallback && GGML_CUDA_CC_IS_RDNA4(cc) && src0->type == GGML_TYPE_Q8_0 && prec_src1 == GGML_PREC_Q8 && J_best == 128) {
                const int ncu = ggml_cuda_info().devices[id].nsm * 2;
                if (((ne01 + 127) / 128) * ((ne11 + 127) / 128) < ncu) {
                    const ggml_cuda_mmq_config c64 = ggml_cuda_mmq_get_config(src0->type, 64, fallback, cc, prec_src1);
                    if (c64.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(c64, cc) <= smpbo) {
                        J_best = 64;
                        nthreads_best = c64.nthreads;
                    }
                }
            }
        }
    }
    GGML_ASSERT(J_best > 0);

    // A weight that fits a few row tiles (the 48-row ssm_alpha/ssm_beta of a gated delta net) gets only a few tiles at
    // the widest J and leaves most of the GPU idle. On RDNA4 the narrowest tile is then 2-3x faster (512 columns).
    // Each output still sums its K blocks in the same order, so the result does not change.
    if (GGML_CUDA_CC_IS_RDNA4(cc) && !ids) {
        const int nsm = ggml_cuda_info().devices[id].nsm;
        const ggml_cuda_mmq_config config_best = ggml_cuda_mmq_get_config(src0->type, J_best, fallback, cc, prec_src1);
        const int64_t ntiles = (ne01 + config_best.I - 1)/config_best.I * ((ne11 + J_best - 1)/J_best) * ne12*ne13;
        if (4*ntiles < nsm) {
            for (int J = 8; J < J_best; J += 8) {
                const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1);
                if (config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, cc) <= smpbo) {
                    J_best        = J;
                    nthreads_best = config.nthreads;
                    break;
                }
            }
        }
    }

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else if (swiglu && swiglu_dense) {
                // gate/up: the two GLU sources, or the two halves of one (swapped picks which is the gate)
                const bool split = swiglu_up != nullptr;
                const int32_t swapped = ggml_get_op_params_i32(swiglu, 1);
                const float * gate_d = (const float *) swiglu_gate->data + (split ? 0 : (swapped ? ne10 : 0));
                const float * up_d   = split ? (const float *) swiglu_up->data : (const float *) swiglu_gate->data + (swapped ? 0 : ne10);
                quantize_mmq_q8_1_glu_cuda(gate_d, up_d, src1_q8_1.get(), src0->type, ne10,
                    swiglu_gate->nb[1] / sizeof(float), (split ? swiglu_up->nb[1] : swiglu_gate->nb[1]) / sizeof(float),
                    ne10_padded, ne11, q8_1_chunks, stream);
            } else if (swiglu) {
                quantize_mmq_q8_1_swiglu_cuda(
                    (const float *) swiglu_gate->data, (const float *) swiglu_up->data, nullptr, src1_q8_1.get(), src0->type,
                    ne10, ne10_padded, ne11 * ne12 * ne13, /*logical_n1=*/1,
                    swiglu_gate->nb[1] / sizeof(float), swiglu_gate->nb[1] / sizeof(float),
                    swiglu_up->nb[1] / sizeof(float), swiglu_up->nb[1] / sizeof(float), stream);
            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, q8_1_chunks, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, dst_d,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr, nullptr, dst->type,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);
    // the routed-compact dispatch keys on the per-expert compact column bounds; the same compaction emits them
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), ne02 + 1);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(), expert_bounds.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, stream,
            nullptr, 0, 0, 0, dst->type, GGML_TYPE_F32);
        CUDA_CHECK(cudaGetLastError());
    }

    // routed-expert GEMM (mmq-moe-kq-f16.cuh): the default-on exact INT8-WMMA k-quant path (opt-in f16 with `GGML_CUDA_MOE_KQ_F16=1`) for a Q4_K / Q5_K / Q6_K expert matrix, and the default-on exact INT8-WMMA path for Q5_0 / Q8_0 and IQ/Q2_0.  The exact k-quant kernels serve an F32 or BF16 activation/result stream (the BF16 stream replays the unfused chain's gate/up/output BF16 roundings).
    {
        const ggml_tensor * w0[1] = { src0 };
        ggml_tensor * d0[1] = { dst };
        const bool dst_ok = dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16;
        if (dst_ok && !fusion && ggml_cuda_moe_kq_f16_mul_mat_id(ctx, w0, d0, 1, src1, n_expert_used, ids_dst.get(), expert_bounds.get(),
                !swiglu && !use_native_fp4 && GGML_CUDA_CC_IS_RDNA4(cc), stream, nullptr)) {
            return;
        }
        // BF16 gate+up+GLU fusion (the RDNA gate_up_pair fallback for a BF16 stream): the exact
        // INT8-WMMA fused-GLU kernel replaces the stock has_gate MMQ launch.
        if (dst->type == GGML_TYPE_BF16 && fusion && fusion->gate && !swiglu && !use_native_fp4 &&
                fusion->glu_op == GGML_GLU_OP_SWIGLU && ggml_cuda_moe_kq_f16_glu_enabled() &&
                GGML_CUDA_CC_IS_RDNA4(cc)) {
            const ggml_tensor * wg[2] = { fusion->gate, src0 };
            ggml_tensor * dg[2] = { dst, dst };
            if (ggml_cuda_moe_kq_f16_mul_mat_id(ctx, wg, dg, 2, src1, n_expert_used, ids_dst.get(), expert_bounds.get(),
                    /*eligible=*/true, stream, dst)) {
                return;
            }
        }
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (swiglu) {
            quantize_mmq_q8_1_swiglu_cuda(
                (const float *) swiglu_gate->data, (const float *) swiglu_up->data, ids_src1.get(), src1_q8_1.get(), src0->type,
                ne10, ne10_padded, ne11_flat, n_expert_used,
                swiglu_gate->nb[1] / sizeof(float), swiglu_gate->nb[2] / sizeof(float),
                swiglu_up->nb[1] / sizeof(float), swiglu_up->nb[2] / sizeof(float), stream);
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, q8_1_chunks, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, q8_1_chunks, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d,
        src1_scale.ptr, expert_bounds.get(), dst->type,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device, nstages_best};
    args.l1           = mmq_resolve_prefill_l1(src0, id, stream);
    args.l1_gate      = (fusion && fusion->gate) ? mmq_resolve_prefill_l1(fusion->gate, id, stream) : moe_cache_l1_src{};
    args.l1_src0      = src0;
    args.l1_gate_src0 = (fusion && fusion->gate) ? fusion->gate : nullptr;

    if (fusion && fusion->gate) {
        // fused gate+up: the gate weights share the up weights' shape, strides
        // and ids mapping (verified in ggml_cuda_should_fuse_mul_mat), so only
        // the base pointer differs. The kernel reads both streams with the same
        // offset math and applies the GLU epilogue.
        GGML_ASSERT(fusion->gate->type == src0->type);
        GGML_ASSERT(fusion->gate->nb[1] == src0->nb[1] && fusion->gate->nb[2] == src0->nb[2] && fusion->gate->nb[3] == src0->nb[3]);
        GGML_ASSERT(fusion->gate->ne[0] == src0->ne[0] && fusion->gate->ne[1] == src0->ne[1] && fusion->gate->ne[2] == src0->ne[2]);
        mmq_args args_gate = args;
        args_gate.x_gate   = (const char *) fusion->gate->data;
        args_gate.glu_op   = fusion->glu_op;
        args_gate.glu_limit = fusion->glu_limit;
        ggml_cuda_mul_mat_q_switch_type_gate(ctx, args_gate, stream, prec_src1);
        return;
    }

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

void ggml_cuda_mul_mat_q_swiglu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * ids, ggml_tensor * dst, const ggml_tensor * swiglu) {
    ggml_cuda_mul_mat_q(ctx, src0, swiglu, ids, dst, nullptr, swiglu);
}

void ggml_cuda_mul_mat_q_swiglu_dense(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * dst, const ggml_tensor * swiglu) {
    ggml_cuda_mul_mat_q(ctx, src0, swiglu, nullptr, dst, nullptr, swiglu, /*swiglu_dense=*/true);
}

// The RDNA4 dense K-quant large-batch route (r483, contributor PR #476): dequantize the weight ONCE into BF16
// and let hipBLASLt run the GEMM instead of MMQ's per-32-element 6-bit subblock unpacking.
//
// Measured on gfx1201 / ROCm 10.2 (this delivery's line; the submitter's Windows / ROCm 10.0 numbers do NOT
// transfer -- do not re-quote them as this line's): 27B Q6_K +21 % pp1536, +29 % pp2048, +30 % pp3072/4096, and
// +29.8 % / +19.7 % on 2- and 3-GPU `-sm tensor` at pp2048; 27B UD-Q4_K_M +2.4..3.3 % from pp2048 and ~0 at
// pp1536 (on this line the hipBLASLt BF16 GEMM tops out where the delivery's Q4_K MMQ already is); 35B-A3B
// Q4_K_M +0.5 %; Gemma4-12B neutral; decode flat.  Prefill-logit KLD 0.000486 / 99.02 % top-p against the MMQ
// arm at ctx 2048 -ub 2048, i.e. the same class as a benign ubatch reordering (0.000392), and identical over
// fresh processes on this line (no hipBLASLt solution lottery here).
//
// What it must NOT reach, and does not: Q8_0 and every type but Q4_K/Q6_K (the type list below), the whole
// decode/verify band (ne11 >= 1536), routed experts (n_experts == 0), and the determinism control
// `ROCBLAS_USE_HIPBLASLT=0`, which restores MMQ rather than falling back to rocBLAS Tensile.
//
// ONE predicate, TWO call sites: `ggml_cuda_mul_mat_cublas` reads this to pick BF16 for the compute type, and
// `ggml_cuda_should_use_mmq` reads it to route the GEMM there.  Keep them together: a route that sent a Q4_K/Q6_K
// GEMM to cublas while the compute type stayed F16 would pay the dequant and give back the BF16 gain.
bool ggml_cuda_rdna4_kquant_cublas() {
    static const bool on = [] {
        const char * lt = getenv("ROCBLAS_USE_HIPBLASLT");
        if (lt != nullptr && atoi(lt) == 0) {
            return false;
        }
        const char * e = getenv("GGML_CUDA_RDNA4_CUBLAS_KQUANT");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

bool ggml_cuda_rdna3_5_kquant_cublas_shape(int64_t ne0, int64_t ne11) {
    return ne11 >= 1536 && ne0 > 0 && (ne0 % 1024) == 512;
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts, int64_t ne0, int64_t ne1) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            // MMQ configs exist for NVIDIA only.
            mmq_supported = !GGML_CUDA_CC_IS_AMD(cc);
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    // sm_80: MMQ saturates earlier than cuBLAS.
    if (cc == GGML_CUDA_CC_AMPERE && n_experts == 0) {
        switch (type) {
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_TQ1_0:
                return ne11 < 192;
            case GGML_TYPE_Q1_0:
                return ne11 < 512;
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_TQ2_0:
                return ne11 < 384;
            default:
                return ne11 < 256;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        // R1 candidate: gfx1151 dense Q4_K/Q6_K large-batch route to dequant + BF16 hipBLASLt.
        // Scoped to RDNA3_5 and to K = 512 (mod 1024): the blanket RDNA3 arm lost on gfx1100,
        // and on gfx1151 it is a win only for that K residue (Glimmer K=6656/19968, Flash-Next
        // K=2560) while Qwen4 K=2048/4096 and Glimmer K=4096 lose.  Same predicate gates the
        // BF16 compute type in mm.cu.
        if (GGML_CUDA_CC_IS_RDNA3_5(cc) && n_experts == 0 && ggml_cuda_rdna4_kquant_cublas() &&
                (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) &&
                ggml_cuda_rdna3_5_kquant_cublas_shape(ne0, ne11)) {
            return false;
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q6_K:
                    // OPT-IN (GGML_CUDA_Q6K_MMQ=1, issue #374): on RDNA3_0 extend MMQ up to block 06's MMB dense floor
                    // (mmb_min_t, 512) where upstream's 128 cap instead dequantises Q6_K and hands the GEMM to rocBLAS
                    // (297 ms against 161 ms of mul_mat_q<Q6_K> on a reporter's 7900 GRE, +6.2 % prefill).  At and
                    // above that floor MMB's dense tile already takes Q6_K (GGML_CUDA_GCDBG=1 at ub 512/1024 shows 0
                    // cublas GEMMs), so the switch reaches only the 129..511 band (or an MMB-off build).  On this
                    // repo's gfx1100 (7900 XTX) the swap is a wash -- pp4096 at ub 256 1028.2 vs 1027.1 t/s, ub 384
                    // 1093.4 vs 1091.2 -- and mean KLD 0.005112 / same top-1 96.01 % against the rocBLAS arm at
                    // ub 256 (a family switch at a point the model is not confident about, GREEDY-PURITY.md §46).
                    // Hence OPT-IN, not the default.  ENVIRONMENT.md carries it.
                    if (GGML_CUDA_CC_IS_RDNA3_0(cc) && ne11 <= 512) {
                        static const bool q6k_mmq = [] {
                            const char * e = getenv("GGML_CUDA_Q6K_MMQ"); return e != nullptr && atoi(e) != 0;
                        }();
                        if (q6k_mmq) {
                            return true;
                        }
                    }
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // MMQ is faster at small/medium batches and always for Q8_0 (native INT8 WMMA, minimal unpack), so the
        // route is dense Q4_K/Q6_K only and only above the width its dequant amortizes over; see
        // `ggml_cuda_rdna4_kquant_cublas()` for the measurements and for what it must not touch.
        if (GGML_CUDA_CC_IS_RDNA4(cc) && n_experts == 0 && ggml_cuda_rdna4_kquant_cublas() &&
                (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) && ne11 >= 1536) {
            return false;
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}

// Two consecutive MUL_MAT(_ID) nodes sharing src1/ids (the qwen4exp sparse-MoE gate+up pair or the
// shared-expert up+gate pair): merge into one shared activation quantize + one mm_ids_helper.
// Returns 1 when fused, 0 otherwise.  GGML_PAIR_OFF / GGML_PAIR_DENSE_OFF / GGML_PAIR_ROUTED_OFF are
// the A/B kill switches.
//
// PRIORITY CHAIN for a gate+up pair (TODO #115): a pair the MMB dispatch claims is MMB's, so this
// fusion must stand down on exactly that claim -- and on nothing weaker.  The three matchers that can
// serve such a pair are, in order: MMB's fused GLU triple (a strict subset of the individual claim),
// the decode/prefill triple fusions (mmvq/mmq), and this shared-quantize pair, which is the fallback
// for the shapes none of them takes.  Asking the *type-only* question here (the pair stood down for
// any weight type MMB supports) made the pair stand down for shapes MMB does not claim at all
// (T < mmb_min_t(), n_used > 64, a K that is not a whole super-block count, ...), which handed those
// to the mmq triple instead of the pair; and it is also a correctness rule, not only a preference:
// the graph optimizer may mark a shared activation BF16-only (so its F32 buffer is never written)
// when *every* consumer is an MMB reader, and a fusion that preempts such a reader must read F32.
int ggml_cuda_mul_mat_q_pair_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    // The two muls share src1 and may be assigned to different concurrent branch streams (GGML_CUDA_GRAPH_OPT=1).
    if (!ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    static const bool pair_off           = getenv("GGML_PAIR_OFF") != nullptr;
    static const bool disable_pair_dense  = getenv("GGML_PAIR_DENSE_OFF") != nullptr;
    static const bool disable_pair_routed = getenv("GGML_PAIR_ROUTED_OFF") != nullptr;
    ggml_tensor * node = cgraph->nodes[i];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // Stand down only when the MMB dispatch claims BOTH muls (checklist #5): the predicates are the
    // SAME ones ggml_cuda_mul_mat()/_mul_mat_id() dispatch on, so this is the exact claim.  Both
    // nodes' source slots are checked here because the predicates dereference them, and this matcher
    // runs on EVERY node: an op with no src[1] followed by a MUL_MAT must not reach them.
    ggml_tensor * node_next = i + 1 < cgraph->n_nodes ? cgraph->nodes[i + 1] : nullptr;
    const bool both_muls = node->src[0] && node->src[1] && node_next && node_next->src[0] && node_next->src[1] &&
        node_next->op == node->op;
    const bool mmb_pair_taken = both_muls &&
        (node->op == GGML_OP_MUL_MAT_ID
            ? (node->src[2] && node_next->src[2] &&
               ggml_cuda_mmb_supported_mmid(node->src[0], node->src[1], node->src[2], node) &&
               ggml_cuda_mmb_supported_mmid(node_next->src[0], node_next->src[1], node_next->src[2], node_next))
            : (node->op == GGML_OP_MUL_MAT &&
               ggml_cuda_mmb_supported_mm(node->src[0], node->src[1], node) &&
               ggml_cuda_mmb_supported_mm(node_next->src[0], node_next->src[1], node_next)));
    if (pair_off || mmb_pair_taken ||
            !(node->op == GGML_OP_MUL_MAT_ID ? !disable_pair_routed : (node->op == GGML_OP_MUL_MAT && !disable_pair_dense)) ||
            i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * next = cgraph->nodes[i + 1];
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src0_next = next->src[0];
    if ((src0 && node->src[1] && ggml_cuda_q4kw_should_use(src0, node->src[1], node, cc)) ||
            (src0_next && next->src[1] && ggml_cuda_q4kw_should_use(src0_next, next->src[1], next, cc))) {
        return 0;   // Q4KW prefill handles eligible weights above the decode/narrow-width guard
    }
    const bool has_ids = node->op == GGML_OP_MUL_MAT_ID;
    const bool valid_sources = next->op == node->op && src0 && src0_next && node->src[1] && next->src[1] &&
        (!has_ids || (node->src[2] && next->src[2]));
    const bool shared_inputs = valid_sources && node->src[1] == next->src[1] &&
        // The MUL_MAT_ID arm assumes the standard sparse-MoE activation layout with more than one
        // routed expert; require the preconditions here too so other layouts fall back.
        (!has_ids || (node->src[2] == next->src[2] &&
                      node->src[1]->ne[1] == 1 && node->src[2]->ne[0] > 1));
    const int64_t mmq_cols = shared_inputs ? (has_ids ? node->src[1]->ne[2] : node->src[1]->ne[1]) : 0;
    const int64_t n_experts = shared_inputs && has_ids ? src0->ne[2] : 0;
    const bool use_mmq = shared_inputs && node->src[1]->type == GGML_TYPE_F32 &&
        node->type == GGML_TYPE_F32 && next->type == GGML_TYPE_F32 &&
        src0->type != GGML_TYPE_NVFP4 && src0->type != GGML_TYPE_MXFP4 &&
        src0_next->type != GGML_TYPE_NVFP4 && src0_next->type != GGML_TYPE_MXFP4 &&
        ggml_are_same_shape(src0, src0_next) && ggml_are_same_shape(node, next) &&
        // do not fuse a dense pair the few-row MMQ takes in ggml_cuda_mul_mat: the fuse would bypass
        // that arm and fall through to plain MMQ (the RDNA W=9..16 WMMA window, issue #592)
        (has_ids || (!ggml_cuda_should_use_mmq_few(src0, node->src[1], nullptr, node, cc) &&
                     !ggml_cuda_should_use_mmq_few(src0_next, next->src[1], nullptr, next, cc))) &&
        ggml_cuda_should_use_mmq(src0->type, cc, mmq_cols, n_experts, src0->ne[0], src0->ne[1]) &&
        ggml_cuda_should_use_mmq(src0_next->type, cc, mmq_cols, n_experts, src0_next->ne[0], src0_next->ne[1]) &&
        mmq_get_q8_1_ds_layout(src0->type, cc) == mmq_get_q8_1_ds_layout(src0_next->type, cc);
    const int64_t ncols_dst = has_ids ? node->ne[2] : node->ne[1];
    static const bool dense_band_off = getenv("GGML_CUDA_DISABLE_MMVQ_DENSE_BAND") != nullptr;
    const bool mmvq_extended_rows = !dense_band_off && !has_ids && (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) && src0->ne[1] % 128 != 0;
    const int64_t mmvq_band = (has_ids || mmvq_extended_rows) ? MMVQ_MOE_MAX_BATCH_SIZE : MMVQ_MAX_BATCH_SIZE;
    const bool use_mmvq = ncols_dst <= mmvq_band &&
        (!has_ids || ncols_dst <= ggml_cuda_mmvq_get_mmid_max_batch(src0->type, cc) ||
                     ncols_dst <= ggml_cuda_mmvq_get_mmid_max_batch(src0_next->type, cc));
    if (use_mmq && !use_mmvq) {
        if (!has_ids) {
            ggml_cuda_mul_mat_q_pair(ctx, node, next);   // dense pair (e.g. the shared-expert up+gate): no routing
            return 1;
        }
        // Check for triple-fusion {MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU(SwiGLU)} when the routed WMMA path is active on RDNA4.
        ggml_tensor * gate_node = node;
        ggml_tensor * up_node   = next;
        ggml_tensor * glu_dst   = nullptr;
        if (GGML_CUDA_CC_IS_RDNA4(cc) && ggml_cuda_moe_kq_f16_glu_enabled() &&
                src0->type == src0_next->type && ggml_cuda_moe_kq_f16_type_ok(src0->type) &&
                i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu = cgraph->nodes[i + 2];
            const bool pair_match = (glu->src[0] == node && glu->src[1] == next) ||
                                    (glu->src[0] == next && glu->src[1] == node);
            const int out_idx = i + 2;
            if (pair_match && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                    ggml_get_op_params_i32(glu, 1) == 0 && ggml_get_op_params_f32(glu, 3) == 0.0f &&
                    glu->type == GGML_TYPE_F32 && ggml_are_same_shape(glu, node) &&
                    ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU }, { out_idx }) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &out_idx, 1)) {
                gate_node = glu->src[0];
                up_node   = glu->src[1];
                glu_dst   = glu;
            }
        }
        const ggml_tensor * gate_w = gate_node->src[0];
        const ggml_tensor * up_w   = up_node->src[0];

        // TODO #327: the pair reads BOTH expert tables directly, so hand it the arena copies (and the remapped
        // routing) when the cache serves these tables in place.  A mixed/declined answer keeps the graph's
        // staged copies, i.e. exactly the pre-#327 path.
        ggml_tensor src0_c0, ids_c, src0_c1;
        // `op` is the MUL_MAT_ID consumer even when the GLU is folded in: `moe_cache_fusion_serve` derives the expert-cache
        // layer from `op->name` (a "<role>-<layer>" suffix), and the GLU node is the one node in this window whose naming is
        // not guaranteed to carry it -- a name without the numeric suffix resolves to layer -1, which silently declines the
        // semantic lookup and costs the in-place serve.  Passing the gate node keeps the pre-r486 identity.
        const moe_cache_serve_status serve = moe_cache_fusion_serve(gate_node, gate_w, up_w, gate_node->src[2],
                                                                    ctx.device, ctx.stream(),
                                                                    &src0_c0, &ids_c, &src0_c1, /*keep_prefill_l1=*/true);
        if (serve == MOE_CACHE_SERVE_MIXED) {
            moe_cache_fusion_launched(serve, 2);
            return 0;   // one lane would read a table the scheduler never copied: let the per-op chain resolve it
        }
        bool glu_fused = false;
        if (serve == MOE_CACHE_SERVE_IN_PLACE) {
            glu_fused = ggml_cuda_mul_mat_q_pair_impl(ctx, gate_node, up_node, &src0_c0, &src0_c1, &ids_c, glu_dst);
        } else {
            glu_fused = ggml_cuda_mul_mat_q_pair_impl(ctx, gate_node, up_node, nullptr, nullptr, nullptr, glu_dst);
        }
        moe_cache_fusion_launched(serve, 2);
        return glu_fused ? 2 : 1;
    }
    return 0;
}

// Routed (MUL_MAT_ID) SWIGLU -> MMQ: fold silu(gate)*up into the mmq activation quantize (the
// qwen4exp MoE down feed; the GLU output is never materialized).  Returns 1 when fused.
int ggml_cuda_mul_mat_q_swiglu_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_GLU || i + 1 >= cgraph->n_nodes || ggml_get_glu_op(node) != GGML_GLU_OP_SWIGLU || !node->src[1]) {
        return 0;
    }
    // The down projection is the next node: stand down when the MMB dispatch claims it (checklist #5,
    // TODO #115 -- the exact claim, not the type-only one: the GLU output may be marked BF16-only for
    // an MMB reader, in which case folding this GLU into the mmq quantize would read a dead F32 row).
    const ggml_tensor * down = cgraph->nodes[i + 1];
    const bool mmb_glu_taken = down->op == GGML_OP_MUL_MAT_ID && down->src[0] && down->src[1] && down->src[2] &&
        ggml_cuda_mmb_supported_mmid(down->src[0], down->src[1], down->src[2], down);
    if (mmb_glu_taken) {
        return 0;
    }
    ggml_tensor * next = cgraph->nodes[i + 1];
    // the fused launch IS the down matmul's node, so a weight scale on the down has to be refused here: this fold
    // applies none, and the graph node that would have (ggml_cuda_op_mul_mat_scale) is the one it elides (#405, T-47)
    if (ggml_cuda_mm_scaled(next)) {
        return 0;
    }
    const bool has_ids = next->op == GGML_OP_MUL_MAT_ID;
    if (!(has_ids || next->op == GGML_OP_MUL_MAT)) {
        return 0;
    }
    const ggml_tensor * weights = next->src[0];
    const ggml_tensor * ids = has_ids ? next->src[2] : nullptr;
    const ggml_tensor * gate = node->src[0];
    const ggml_tensor * up = node->src[1];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int64_t mmq_cols = has_ids ? node->ne[2] : node->ne[1];
    const int64_t n_experts = has_ids ? weights->ne[2] : 0;
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(weights->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_nbytes(weights) != ggml_backend_buffer_get_alloc_size(weights->buffer, weights) && weights->view_src;

    const bool target_qwen36 = node->ne[0] == 512 && next->ne[0] == 2048 &&
        (!has_ids || (gate->ne[1] == 8 && weights->ne[2] == 256));
    const bool target_qwen4exp = node->ne[0] == 640 && next->ne[0] == 2560 &&
        (!has_ids || (gate->ne[1] == 10 && weights->ne[2] == 512));
    const bool target_shape = target_qwen36 || target_qwen4exp;
    const bool weight_type_ok = weights->type == GGML_TYPE_Q8_0 ||
        (target_qwen4exp && weights->type == GGML_TYPE_IQ4_NL);
    const bool shape_ok = target_shape && next->src[1] == node && gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 &&
        node->type == GGML_TYPE_F32 && next->type == GGML_TYPE_F32 && weight_type_ok &&
        ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, node) && gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) &&
        gate->ne[3] == 1 && (has_ids ? gate->ne[1] == ids->ne[0] && gate->ne[2] == ids->ne[1] : gate->ne[2] == 1);
    const bool use_mmq = shape_ok && !bad_padding_clear && GGML_CUDA_CC_IS_RDNA3_5(cc) &&
        ggml_cuda_should_use_mmq(weights->type, cc, mmq_cols, n_experts, weights->ne[0], weights->ne[1]);

    if (use_mmq && ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_GLU, next->op }, { i + 1 })) {
        if (!has_ids) {
            ggml_cuda_mul_mat_q_swiglu(ctx, weights, ids, next, node);
            return 1;
        }
        // TODO #327: the fold reads the DOWN expert table directly, so a cache-served table must reach it as
        // the arena copy (with the remapped routing) exactly as it reaches the per-op dispatch.  No gate lane
        // here.  MIXED means one lane flipped unserveable mid-call: stand the fold down for the per-op chain.
        ggml_tensor src0_c, ids_c;
        const moe_cache_serve_status serve = moe_cache_fusion_serve(
            next, weights, nullptr, ids, ctx.device, ctx.stream(), &src0_c, &ids_c, nullptr, /*keep_prefill_l1=*/true);
        if (serve == MOE_CACHE_SERVE_MIXED) {
            moe_cache_fusion_launched(serve, 3);
            return 0;
        }
        if (serve == MOE_CACHE_SERVE_IN_PLACE) {
            ggml_cuda_mul_mat_q_swiglu(ctx, &src0_c, &ids_c, next, node);
        } else {
            ggml_cuda_mul_mat_q_swiglu(ctx, weights, ids, next, node);
        }
        moe_cache_fusion_launched(serve, 3);
        return 1;
    }
    return 0;
}

// Dense SWIGLU -> MUL_MAT that runs as mmq (prefill FFN down projection, any weight type): the mmq
// activation quantize computes silu(gate) * up itself.  GGML_CUDA_FUSE_SWIGLU_MMQ=0 turns it off.
int ggml_cuda_mul_mat_q_swiglu_dense_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool fuse_swiglu_mmq = [] { const char * e = getenv("GGML_CUDA_FUSE_SWIGLU_MMQ"); return e == nullptr || atoi(e) != 0; }();
    ggml_tensor * node = cgraph->nodes[i];
    if (!fuse_swiglu_mmq || node->op != GGML_OP_GLU || ggml_get_glu_op(node) != GGML_GLU_OP_SWIGLU ||
            i + 1 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_MUL_MAT ||
            cgraph->nodes[i + 1]->src[1] != node) {
        return 0;
    }
    ggml_tensor * next = cgraph->nodes[i + 1];
    if (next->src[0] && next->src[1] &&
            ggml_cuda_q4kw_should_use(next->src[0], next->src[1], next,
                    ggml_cuda_info().devices[ctx.device].cc)) {
        return 0;   // Q4KW prefill: let the Q4KW dispatch run the down projection when eligible
    }
    if (ggml_cuda_mm_scaled(next)) {
        return 0;   // ... and no weight scale is threaded into this fold either (#405, T-47)
    }
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    const auto rows_ok = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % 16 == 0 &&
               ((uintptr_t) t->data) % 16 == 0 && t->ne[2] == 1 && t->ne[3] == 1;
    };
    const bool shape_ok = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && node->ne[0] % 4 == 0 &&
        node->ne[2] == 1 && node->ne[3] == 1 && rows_ok(a) && (b == nullptr || (rows_ok(b) && ggml_are_same_shape(a, b))) &&
        a->ne[0] == (b ? node->ne[0] : 2*node->ne[0]) && a->ne[1] == node->ne[1];
    if (shape_ok && ggml_is_quantized(next->src[0]->type) && ggml_cuda_mul_mat_takes_mmq(ctx, next->src[0], node, next) &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 1 })) {
        ggml_cuda_mul_mat_q_swiglu_dense(ctx, next->src[0], next, node);
        return 1;
    }
    return 0;
}

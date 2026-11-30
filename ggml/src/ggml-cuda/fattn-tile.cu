#include "common-context.cuh"
#include "fattn-tile.cuh"

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_tile_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    switch (K->ne[0]) {
        case  40: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 40,  40, type_K, type_V>(ctx, dst);
        } break;
        case  64: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 64,  64, type_K, type_V>(ctx, dst);
        } break;
        case  72: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 72,  72, type_K, type_V>(ctx, dst);
        } break;
        case  80: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 80,  80, type_K, type_V>(ctx, dst);
        } break;
        case  96: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 96,  96, type_K, type_V>(ctx, dst);
        } break;
        case 112: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<112, 112, type_K, type_V>(ctx, dst);
        } break;
        case 128: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<128, 128, type_K, type_V>(ctx, dst);
        } break;
        case 192: {
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_tile_case<192, 128, type_K, type_V>(ctx, dst);
        } break;
        case 256: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<256, 256, type_K, type_V>(ctx, dst);
        } break;
        case 320: {
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_tile_case<320, 256, type_K, type_V>(ctx, dst);
        } break;
        case 512: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<512, 512, type_K, type_V>(ctx, dst);
        } break;
        case 576: {
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_tile_case<576, 512, type_K, type_V>(ctx, dst);
        } break;
        default:
            GGML_ABORT("Unsupported head size");
    }
}

    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const bool compiled = (GGML_CUDA_FA_Q4_0_Q4_0 && K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) ||
                          (GGML_CUDA_FA_Q8_0_Q8_0 && K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0);
    if (!compiled || K->ne[0] % ggml_blck_size(K->type) != 0 || V->ne[0] % ggml_blck_size(V->type) != 0) {
        return false;
// ---------------------------------------------------------------------------------------------
// The runtime K/V type select, in upstream 94a1e4b72's typed-instance form (D104).
//
// The delivery's r383 form switched on ggml_cuda_fattn_tile_type(K, V, cc) at run time and called the
// ONE instantiation that type named; the typed form instantiates per (type_K, type_V) pair instead, so
// the same host-side choice now selects a template argument.  That is why the launcher's need_f16_K /
// need_f16_V and the allocator's scratch sizing can keep asking ggml_cuda_fattn_tile_type: it is still
// the one function that says which type BOTH operands are converted to, so the instance it names is
// always a DIAGONAL pair <type, type>.
//
// r443: the instance set is now EXACTLY that diagonal set (7 types -> 6 here; f8_e4m3 has no native arm
// and no BF16/F16 mapping in ggml_cuda_fattn_tile_type, so it is not selectable and its case is gone --
// an f8_e4m3 cache stages both operands to F16 like any other unstaged pair).  The retired Q4_1 and Q5_0
// arms went with their instantiations.  The 36 off-diagonal pairs the generator used to emit were
// unreachable by construction: ggml_cuda_fattn_tile_kv_native_type requires BOTH operands to name the
// same native type, so a mixed cache falls to F16 staging and never reaches a mixed instance.
// optional/0101 (mixed K/V) is the exception and ships its own dedicated dkq256 TUs for the three mixed
// pairs it reaches, so it does not use anything removed here.
//
// A pair with no compiled instance (a starved GGML_CUDA_FA_QUANTS) falls back to f16-f16 with the
// launcher converting, exactly like the vec family.
// ---------------------------------------------------------------------------------------------
#define FATTN_TILE_CASE(TK)                                                                          \
    if constexpr (GGML_CUDA_FA_##TK##_##TK) {                                                        \
        if (tile_type == GGML_TYPE_##TK) {                                                           \
            ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_##TK, GGML_TYPE_##TK>(ctx, dst); \
            return;                                                                                  \
        }                                                                                            \
    }

#ifdef GGML_USE_HIP
    return !ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, K->ne[0], V->ne[0]);
#else
    // with Turing tensor cores the kernel is compiled for quantized K/V only with an indexed bias, see flash_attn_tile
    return !turing_mma_available(cc) || ggml_flash_attn_ext_bias_is_indexed(dst);
#endif // GGML_USE_HIP
}


void ggml_cuda_flash_attn_ext_tile(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    // The one selection function shared with the launcher and the node's scratch sizing (TODO 71).
    const ggml_type tile_type = ggml_cuda_fattn_tile_type_op(K, V, ggml_cuda_info().devices[ggml_cuda_get_device()].cc,
                                                           ggml_flash_attn_ext_bias_is_indexed(dst));

    // optional block 0101 -- MIXED K/V: a q8_0 K with a smaller quantized V (head 256 only, gated by
    // ggml_cuda_fattn_tile_kv_mixed_ok in fattn-rdna.cuh) reads each operand through its OWN arm, so it takes
    // the (type_K, type_V) PAIR instance.  That pair is only compiled when the build's GGML_CUDA_FA_QUANTS
    // lists it, so a build without it must STAGE BOTH OPERANDS TO F16 and NOT fall through to the diagonal
    // q8_0 instance: a diagonal instance read as q8_0 would dequantize a q4_0/q5_0/q5_1 V as q8_0 -- wrong
    // numbers, not a slow path.  (Measured: without this guard the FA_EXT op matrix fails every
    // type_K=q8_0,type_V=q5_1 row against the CPU reference.)
    {
        // The gate is the MIXED PAIR PREDICATE, never a comparison of the two selected types: `tile_type`
        // above is F16 for every indexed-bias case (ggml_cuda_fattn_tile_type_op's override), so comparing the
        // two would fire for a DIAGONAL q4_0/q4_0 case with a bias and dispatch the q8_0/q4_0 instance at it --
        // measured: NaN at index 1 on FLASH_ATTN_EXT(hs=128,...,sinks=1,type_KV=q4_0) as soon as the pair was
        // compiled.  ggml_cuda_fattn_tile_kv_mixed_ok requires a q8_0 K and 256-wide K and V, so a bias or a
        // narrow head can never reach it.
        const int tile_cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (ggml_cuda_fattn_tile_kv_mixed_ok(K, V)) {
            const ggml_type tile_type_V = ggml_cuda_fattn_tile_type_V(K, V, tile_cc);
#define FATTN_TILE_MIXED_CASE(TV)                                                                        \
            if constexpr (GGML_CUDA_FA_Q8_0_##TV) {                                                  \
                if (tile_type_V == GGML_TYPE_##TV) {                                                 \
                    ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_Q8_0, GGML_TYPE_##TV>(  \
                        ctx, dst);                                                                   \
                    return;                                                                              \
                }                                                                                         \
            }
            FATTN_TILE_MIXED_CASE(Q4_0)
            FATTN_TILE_MIXED_CASE(Q5_1)
#undef FATTN_TILE_MIXED_CASE
            // An uncompiled mixed pair never reaches this point: `ggml_cuda_fattn_tile_kv_mixed_ok` requires the
            // compiled instance and `ggml_cuda_flash_attn_ext_supported` refuses the op otherwise (`TODO` #421).
            // The f16-staging fallback that used to live here is DELETED: it wrote past its staged arena and
            // aborted with HSA_STATUS_ERROR_MEMORY_FAULT at head 256 on gfx1201 rather than producing a result.
            GGML_ABORT("a mixed K/V pair reached the tile dispatcher without a compiled instance");
        }
    }

    FATTN_TILE_CASE(F16)
    FATTN_TILE_CASE(Q4_0)
    FATTN_TILE_CASE(Q5_1)
    FATTN_TILE_CASE(Q8_0)
    FATTN_TILE_CASE(BF16)
    FATTN_TILE_CASE(IQ4_NL)

    if (tile_type != GGML_TYPE_F16) {
        static bool warned = false;
        if (!warned) {
            if (tile_type == GGML_TYPE_Q4_1 || tile_type == GGML_TYPE_Q5_0) {
                GGML_LOG_WARN("%s: no FlashAttention tile kernel compiled for K/V type %s, converting K and V to f16 instead (slow). "
                    "K/V types q4_1 and q5_0 are retired; use iq4_nl instead of q4_1 and q5_1 instead of q5_0.\n",
                    __func__, ggml_type_name(tile_type));
            } else {
                GGML_LOG_WARN("%s: no FlashAttention tile kernel compiled for K/V type %s, converting K and V to f16 instead (slow). "
                    "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                    __func__, ggml_type_name(tile_type), ggml_type_name(tile_type), ggml_type_name(tile_type));
            }
            warned = true;
        }
    }

    ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#undef FATTN_TILE_CASE

// Shared host-side graph-shape predicates (patch-restructure T4, LAYER-MAP.md §5.2).
//
// A predicate that BOTH a dispatch TU and a kernel-family TU must ask has to live at or below the dispatch layer,
// or the dispatcher grows an upward reference to the family (this file exists because of exactly one such pair:
// `mmvf.cu` (F2) and `unary.cu` (F3) both ask whether a UNARY(sigmoid) -> MUL -> ADD chain can be folded).  It is
// F2 by decision D-B -- the predicate is read by the layer that dispatches -- and the family TU reads it DOWNWARD.
//
// These are pure functions of the graph's wiring and tensor metadata: no device code, no state, no knob.  A
// predicate that only one layer asks does NOT belong here; keep it with its owner.
#pragma once

#include "common.cuh"

// Can the sigmoid -> MUL -> ADD chain (`sig`, `mul`, `add`) run as one launch?  In-place destinations are allowed
// where the allocator picks them (the ADD may BE x or y), but never over the gate and never partially.
static inline bool ggml_cuda_sigmoid_mul_add_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 + ggml_nbytes(a) <= b0 || b0 + ggml_nbytes(b) <= a0;
}

static inline bool ggml_cuda_sigmoid_mul_add_fusable(const ggml_tensor * sig, const ggml_tensor * mul, const ggml_tensor * add) {
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
        return false;
    }
    const ggml_tensor * g = sig->src[0];
    const ggml_tensor * x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * y = add->src[0] == mul ? add->src[1] : add->src[0];
    const auto rows_ok = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[2] == 1 && t->ne[3] == 1;
    };
    return (mul->src[0] == sig || mul->src[1] == sig) && x != sig && (add->src[0] == mul || add->src[1] == mul) && y != mul &&
        rows_ok(g) && rows_ok(sig) && rows_ok(x) && rows_ok(mul) && rows_ok(y) && rows_ok(add) &&
        g->ne[0] == 1 && sig->ne[0] == 1 && ggml_is_contiguous(sig) && ggml_are_same_shape(g, sig) &&
        ggml_are_same_shape(x, mul) && ggml_are_same_shape(y, mul) && ggml_are_same_shape(add, mul) &&
        sig->ne[1] == mul->ne[1] && mul->ne[0] <= INT_MAX &&
        // each thread reads x[i], y[i] and then writes dst[i]: dst may be x or y exactly (the allocator's in-place ADD),
        // but must not overlap the gate (read by every thread of a row) or partially overlap x / y
        ggml_cuda_sigmoid_mul_add_disjoint(add, g) &&
        (add->data == x->data ? add->nb[1] == x->nb[1] : ggml_cuda_sigmoid_mul_add_disjoint(add, x)) &&
        (add->data == y->data ? add->nb[1] == y->nb[1] : ggml_cuda_sigmoid_mul_add_disjoint(add, y));
}

// The same chain under --act-type bf16 on the qwen4exp shared-expert gate: the gate/sigmoid are F32
// (an F32 weight projection), while the shared-expert output, the MUL and the residual ADD are BF16.
// The kernel replays the chain's BF16 boundary roundings (MUL result rounded to BF16, then the ADD
// rounded to BF16), so only the node fusion is new.
static inline bool ggml_cuda_sigmoid_mul_add_fusable_bf16(const ggml_tensor * sig, const ggml_tensor * mul, const ggml_tensor * add) {
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
        return false;
    }
    const ggml_tensor * g = sig->src[0];
    const ggml_tensor * x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * y = add->src[0] == mul ? add->src[1] : add->src[0];
    const auto rows_f32 = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[2] == 1 && t->ne[3] == 1;
    };
    const auto rows_bf16 = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_BF16 && t->nb[0] == sizeof(ggml_bf16_t) && t->ne[2] == 1 && t->ne[3] == 1;
    };
    return (mul->src[0] == sig || mul->src[1] == sig) && x != sig && (add->src[0] == mul || add->src[1] == mul) && y != mul &&
        rows_f32(g) && rows_f32(sig) && rows_bf16(x) && rows_bf16(mul) && rows_bf16(y) && rows_bf16(add) &&
        g->ne[0] == 1 && sig->ne[0] == 1 && ggml_is_contiguous(sig) && ggml_are_same_shape(g, sig) &&
        ggml_are_same_shape(x, mul) && ggml_are_same_shape(y, mul) && ggml_are_same_shape(add, mul) &&
        sig->ne[1] == mul->ne[1] && mul->ne[0] <= INT_MAX &&
        ggml_cuda_sigmoid_mul_add_disjoint(add, g) &&
        (add->data == x->data ? add->nb[1] == x->nb[1] : ggml_cuda_sigmoid_mul_add_disjoint(add, x)) &&
        (add->data == y->data ? add->nb[1] == y->nb[1] : ggml_cuda_sigmoid_mul_add_disjoint(add, y));
}

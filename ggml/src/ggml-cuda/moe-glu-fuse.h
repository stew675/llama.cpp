#pragma once

// Pure-C++ decisions for the decode MoE gate+up+GLU cache redirect.
// Kept free of CUDA/HIP/ggml headers so CPU unit tests can include this directly.

#include <cstdint>
#include <cstdlib>

struct moe_glu_table_view {
    bool    fill_failed     = false;
    bool    need_full       = false;
    bool    identity        = false;
    bool    has_arena       = false;
    bool    has_remap       = false;
    bool    raw_host_master = false;
    int64_t slots           = 0;
    int64_t n_experts       = 0;
    int64_t remap_n_used    = 0;
    int64_t remap_n_tok     = 0;
};

static inline bool moe_glu_nonid_env_on(const char * env) {
    return env == nullptr || std::atoi(env) != 0;
}

static inline bool moe_glu_identity_serves(const moe_glu_table_view & t) {
    return !t.fill_failed && t.has_arena && t.identity && t.slots >= t.n_experts;
}

static inline bool moe_glu_shape_ok(bool has_remap, int64_t n_used, int64_t n_tok,
                                    int64_t ids_used, int64_t ids_tok) {
    return !has_remap || (n_used == ids_used && n_tok == ids_tok);
}

static inline bool moe_glu_table_fusable(const moe_glu_table_view & t,
                                         int64_t ids_used, int64_t ids_tok,
                                         bool nonid_enabled) {
    if (moe_glu_identity_serves(t)) {
        return true;
    }
    if (!nonid_enabled || t.fill_failed || !t.has_arena || t.need_full || t.slots <= 0 ||
        !t.has_remap || t.remap_n_used <= 0) {
        return false;
    }
    if (!moe_glu_shape_ok(true, t.remap_n_used, t.remap_n_tok, ids_used, ids_tok)) {
        return false;
    }
    return !t.raw_host_master;
}

static inline bool moe_glu_redirect_ok(bool up_has_remap, bool gate_has_remap, bool has_gate,
                                       bool gate_ids_supported,
                                       int64_t up_nu, int64_t up_nt,
                                       int64_t gate_nu, int64_t gate_nt,
                                       int64_t ids_used, int64_t ids_tok) {
    if (!moe_glu_shape_ok(up_has_remap, up_nu, up_nt, ids_used, ids_tok)) {
        return false;
    }
    if (!has_gate) {
        return true;
    }
    if (!moe_glu_shape_ok(gate_has_remap, gate_nu, gate_nt, ids_used, ids_tok)) {
        return false;
    }
    if (!gate_ids_supported && (up_has_remap || gate_has_remap)) {
        return false;
    }
    return true;
}

enum moe_glu_serve_action {
    MOE_GLU_SERVE_STAGED   = 0,
    MOE_GLU_SERVE_REDIRECT = 1,
    MOE_GLU_SERVE_MIXED    = 2,
};

static inline moe_glu_serve_action moe_glu_serve_classify(bool has_gate, bool up_ok, bool gate_ok) {
    if (!up_ok && (!has_gate || !gate_ok)) {
        return MOE_GLU_SERVE_STAGED;
    }
    if (has_gate && (up_ok != gate_ok)) {
        return MOE_GLU_SERVE_MIXED;
    }
    return MOE_GLU_SERVE_REDIRECT;
}

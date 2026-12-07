// tests/test-sched-nosplit.cpp
//
// GGML_SCHED_MOE_IDENTITY_NOSPLIT scheduler split elision, CPU-only:
//   * kill switch (=0): the scheduler never asks the hook and keeps the normal split input copy;
//   * default on (unset): a backend that answers true gets its routed host weight left out of the split inputs (src0
//     stays the host master), two routed consumers of one table stay in ONE split (no boundary), and the pre-compute
//     re-check sees the answer flip true -> false -> true on a reused graph without allocating or swapping any tensor;
//   * after a reset + fresh graph the answer is re-asked: false gives the normal input copy, true collapses again.
//   * the SAME ggml_cgraph object is reused across reset + re-alloc (aux inputs on the mock backend, so no src
//     pointer is rewritten): the collapsed src0 == host master survives and the output stays bit-exact.
//
// A tiny MOCK device backend owns a malloc-backed host buffer type, answers moe_cache_identity_nosplit from a test
// flag, and forwards graph_compute to the CPU backend.  No GPU is needed.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
static void set_env(const char * name, const char * value) {
    _putenv_s(name, value);
}
static void unset_env(const char * name) {
    _putenv_s(name, "");
}
#else
#include <sys/wait.h>
static void set_env(const char * name, const char * value) {
    setenv(name, value, 1);
}
static void unset_env(const char * name) {
    unsetenv(name);
}
#endif

static int g_failures = 0;

static void check(bool ok, const char * case_name, const char * what) {
    if (!ok) {
        g_failures++;
        printf("[FAIL] %s: %s\n", case_name, what);
    }
}

static void pass(const char * case_name, const char * detail) {
    printf("[PASS] %s: %s\n", case_name, detail);
}

// ---- mock device backend -------------------------------------------------------------------------------------------

static ggml_backend_t g_cpu = nullptr;

struct mock_state_t {
    bool nosplit_ok = true;
    int  hook_calls = 0;
};
static mock_state_t g_mock_state;

static ggml_guid         g_mock_guid = { 0x51, 0x4d, 0x4f, 0x43, 0x4b, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa };
static ggml_backend_buffer_type g_mock_buft;
static ggml_backend_device      g_mock_dev;
static ggml_backend             g_mock_backend;

static void * mock_aligned_alloc(size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size ? size : 1, 64);
#else
    void * p = nullptr;
    if (posix_memalign(&p, 64, size ? size : 1) != 0) {
        return nullptr;
    }
    return p;
#endif
}

static void mock_aligned_free(void * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

static void mock_buffer_free(ggml_backend_buffer_t buffer) {
    mock_aligned_free(buffer->context);
}
static void * mock_buffer_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}
static void mock_buffer_memset(ggml_backend_buffer_t, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    memset((char *) tensor->data + offset, value, size);
}
static void mock_buffer_set(ggml_backend_buffer_t, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    memcpy((char *) tensor->data + offset, data, size);
}
static void mock_buffer_get(ggml_backend_buffer_t, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    memcpy(data, (const char *) tensor->data + offset, size);
}
static void mock_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    memset(buffer->context, value, buffer->size);
}

static ggml_backend_buffer_t mock_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = mock_aligned_alloc(size);
    if (data == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_i iface = {};
    iface.free_buffer   = mock_buffer_free;
    iface.get_base      = mock_buffer_base;
    iface.memset_tensor = mock_buffer_memset;
    iface.set_tensor    = mock_buffer_set;
    iface.get_tensor    = mock_buffer_get;
    iface.clear         = mock_buffer_clear;
    return ggml_backend_buffer_init(buft, iface, data, size);
}

static const char * mock_buft_name(ggml_backend_buffer_type_t) { return "MOCK"; }
static size_t mock_buft_alignment(ggml_backend_buffer_type_t) { return 64; }
static bool mock_buft_is_host(ggml_backend_buffer_type_t) { return true; }

static const char * mock_be_name(ggml_backend_t) { return "MOCK"; }
static void mock_be_free(ggml_backend_t) {}
static enum ggml_status mock_be_graph_compute(ggml_backend_t, struct ggml_cgraph * cgraph) {
    return ggml_backend_graph_compute(g_cpu, cgraph);
}
static bool mock_be_identity_nosplit(ggml_backend_t, const struct ggml_tensor *, int64_t,
        size_t, size_t, int, size_t, const struct ggml_backend_moe_slice *, int) {
    g_mock_state.hook_calls++;
    return g_mock_state.nosplit_ok;
}

static const char * mock_dev_name(ggml_backend_dev_t) { return "MOCK0"; }
static const char * mock_dev_desc(ggml_backend_dev_t) { return "mock device backend for the scheduler no-split test"; }
static void mock_dev_memory(ggml_backend_dev_t, size_t * free_mem, size_t * total_mem) { *free_mem = 0; *total_mem = 0; }
static enum ggml_backend_dev_type mock_dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void mock_dev_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = mock_dev_name(dev);
    props->description = mock_dev_desc(dev);
    props->type        = mock_dev_type(dev);
}
static ggml_backend_buffer_type_t mock_dev_buffer_type(ggml_backend_dev_t) { return &g_mock_buft; }
static bool mock_dev_supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) {
    return op->op == GGML_OP_MUL_MAT_ID || op->op == GGML_OP_GET_ROWS || op->op == GGML_OP_ADD ||
           op->op == GGML_OP_NONE || op->op == GGML_OP_VIEW ||
           op->op == GGML_OP_RESHAPE || op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE;
}
static bool mock_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return buft == &g_mock_buft; }
static bool mock_dev_offload_op(ggml_backend_dev_t, const struct ggml_tensor * op) { return op->op == GGML_OP_MUL_MAT_ID; }

static void mock_init() {
    g_mock_buft.iface.get_name      = mock_buft_name;
    g_mock_buft.iface.alloc_buffer  = mock_buft_alloc_buffer;
    g_mock_buft.iface.get_alignment = mock_buft_alignment;
    g_mock_buft.iface.is_host       = mock_buft_is_host;
    g_mock_buft.device              = &g_mock_dev;
    g_mock_buft.context             = nullptr;

    g_mock_dev.iface.get_name        = mock_dev_name;
    g_mock_dev.iface.get_description = mock_dev_desc;
    g_mock_dev.iface.get_memory      = mock_dev_memory;
    g_mock_dev.iface.get_type        = mock_dev_type;
    g_mock_dev.iface.get_props       = mock_dev_props;
    g_mock_dev.iface.get_buffer_type = mock_dev_buffer_type;
    g_mock_dev.iface.supports_op     = mock_dev_supports_op;
    g_mock_dev.iface.supports_buft   = mock_dev_supports_buft;
    g_mock_dev.iface.offload_op      = mock_dev_offload_op;
    g_mock_dev.reg                   = nullptr;
    g_mock_dev.context               = nullptr;

    g_mock_backend.guid                      = &g_mock_guid;
    g_mock_backend.iface.get_name            = mock_be_name;
    g_mock_backend.iface.free                = mock_be_free;
    g_mock_backend.iface.graph_compute       = mock_be_graph_compute;
    g_mock_backend.iface.moe_cache_identity_nosplit = mock_be_identity_nosplit;
    g_mock_backend.device                    = &g_mock_dev;
    g_mock_backend.context                   = nullptr;
}

// ---- Meta all-devices no-split hook test ----------------------------------------------------------------------------

struct meta_mock_dev_state {
    int  index = 0;
    bool nosplit_ok = true;
    int  hook_calls = 0;
    size_t last_expert_bytes = 0;
    size_t last_slice_off = 0;
    int    last_split_axis = -1;
    size_t last_host_pitch = 0;
};
static meta_mock_dev_state g_meta_mock_state[2];
static ggml_backend_buffer_type g_meta_mock_buft;
static ggml_backend_device g_meta_mock_dev[2];
static ggml_backend_reg g_meta_mock_reg;

static const char * meta_mock_dev_name(ggml_backend_dev_t dev) {
    return ((meta_mock_dev_state *) dev->context)->index == 0 ? "MMOCK0" : "MMOCK1";
}
static const char * meta_mock_dev_desc(ggml_backend_dev_t) { return "meta mock simple device"; }
static void meta_mock_dev_memory(ggml_backend_dev_t, size_t * f, size_t * t) { *f = 0; *t = 0; }
static enum ggml_backend_dev_type meta_mock_dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void meta_mock_dev_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name = meta_mock_dev_name(dev);
    props->description = meta_mock_dev_desc(dev);
    props->type = meta_mock_dev_type(dev);
}
static ggml_backend_buffer_type_t meta_mock_dev_buft(ggml_backend_dev_t) { return &g_meta_mock_buft; }
static bool meta_mock_dev_supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) {
    return op->op == GGML_OP_MUL_MAT_ID || op->op == GGML_OP_NONE;
}
static bool meta_mock_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == &g_meta_mock_buft;
}
static bool meta_mock_dev_offload_op(ggml_backend_dev_t, const struct ggml_tensor * op) {
    return op->op == GGML_OP_MUL_MAT_ID;
}
static const char * meta_mock_be_name(ggml_backend_t) { return "MMOCK"; }
static void meta_mock_be_free(ggml_backend_t backend) {
    delete backend;
}
static enum ggml_status meta_mock_be_graph_compute(ggml_backend_t, struct ggml_cgraph *) {
    return GGML_STATUS_SUCCESS;
}
static bool meta_mock_be_identity_nosplit(ggml_backend_t backend, const struct ggml_tensor *, int64_t,
        size_t expert_bytes, size_t slice_off, int split_axis, size_t host_pitch,
        const struct ggml_backend_moe_slice *, int) {
    meta_mock_dev_state * st = (meta_mock_dev_state *) backend->context;
    st->hook_calls++;
    st->last_expert_bytes = expert_bytes;
    st->last_slice_off = slice_off;
    st->last_split_axis = split_axis;
    st->last_host_pitch = host_pitch;
    return st->nosplit_ok;
}
static ggml_backend_t meta_mock_dev_init(ggml_backend_dev_t dev, const char *) {
    meta_mock_dev_state * st = (meta_mock_dev_state *) dev->context;
    ggml_backend_t be = new ggml_backend{};
    be->guid    = &g_mock_guid;
    be->device  = dev;
    be->context = st;
    be->iface.get_name = meta_mock_be_name;
    be->iface.free = meta_mock_be_free;
    be->iface.graph_compute = meta_mock_be_graph_compute;
    be->iface.moe_cache_identity_nosplit = meta_mock_be_identity_nosplit;
    return be;
}
static void * meta_mock_reg_proc(ggml_backend_reg_t, const char *) { return nullptr; }

static struct ggml_backend_meta_split_state meta_mock_split_state(const struct ggml_tensor * tensor, void *) {
    struct ggml_backend_meta_split_state ss = { GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1 };
    ss.ne[0] = tensor->ne[1] / 2;
    ss.ne[1] = tensor->ne[1] - ss.ne[0];
    return ss;
}

static int run_meta_hook_test() {
    g_meta_mock_buft = {};
    g_meta_mock_buft.iface.get_name = mock_buft_name;
    g_meta_mock_buft.iface.alloc_buffer = mock_buft_alloc_buffer;
    g_meta_mock_buft.iface.get_alignment = mock_buft_alignment;
    g_meta_mock_buft.iface.is_host = mock_buft_is_host;
    g_meta_mock_buft.device = &g_meta_mock_dev[0];
    ggml_backend_device_i dev_iface = {};
    dev_iface.get_name = meta_mock_dev_name;
    dev_iface.get_description = meta_mock_dev_desc;
    dev_iface.get_memory = meta_mock_dev_memory;
    dev_iface.get_type = meta_mock_dev_type;
    dev_iface.get_props = meta_mock_dev_props;
    dev_iface.init_backend = meta_mock_dev_init;
    dev_iface.get_buffer_type = meta_mock_dev_buft;
    dev_iface.supports_op = meta_mock_dev_supports_op;
    dev_iface.supports_buft = meta_mock_dev_supports_buft;
    dev_iface.offload_op = meta_mock_dev_offload_op;

    g_meta_mock_reg = {};
    g_meta_mock_reg.iface.get_proc_address = meta_mock_reg_proc;
    for (int i = 0; i < 2; i++) {
        g_meta_mock_state[i] = {};
        g_meta_mock_state[i].index = i;
        g_meta_mock_dev[i] = {};
        g_meta_mock_dev[i].iface = dev_iface;
        g_meta_mock_dev[i].reg = &g_meta_mock_reg;
        g_meta_mock_dev[i].context = &g_meta_mock_state[i];
    }

    ggml_init_params params = {
        /* .mem_size   = */ (size_t) (ggml_tensor_overhead() * 4),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 4, 4);
    ggml_set_name(w, "blk.0.ffn_gate_exps.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(w));
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_alloc(wbuf, w, ggml_backend_buffer_get_base(wbuf));

    ggml_backend_dev_t devs[2] = { &g_meta_mock_dev[0], &g_meta_mock_dev[1] };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs, 2, meta_mock_split_state, nullptr);
    ggml_backend_t meta_be = ggml_backend_dev_init(meta_dev, nullptr);
    check(meta_be != nullptr && meta_be->iface.moe_cache_identity_nosplit != nullptr,
          "meta hook", "meta backend / no-split hook missing");

    bool ok = meta_be != nullptr && meta_be->iface.moe_cache_identity_nosplit != nullptr;
    if (ok) {
        g_meta_mock_state[0].nosplit_ok = true;
        g_meta_mock_state[1].nosplit_ok = true;
        bool r = meta_be->iface.moe_cache_identity_nosplit(meta_be, w, 1, 0, 0, -1, 0, nullptr, 0);
        check(r, "meta hook", "both devices agreeing must collapse");
        check(g_meta_mock_state[0].hook_calls == 1 && g_meta_mock_state[1].hook_calls == 1,
              "meta hook", "meta must ask every simple device");
        check(g_meta_mock_state[0].last_split_axis == 1 && g_meta_mock_state[1].last_split_axis == 1 &&
              g_meta_mock_state[0].last_expert_bytes == 64 && g_meta_mock_state[1].last_expert_bytes == 64 &&
              g_meta_mock_state[0].last_slice_off == 0 && g_meta_mock_state[1].last_slice_off == 64 &&
              g_meta_mock_state[0].last_host_pitch == 0 && g_meta_mock_state[1].last_host_pitch == 0,
              "meta hook", "per-device slice geometry forwarded to simple devices");
        pass("meta hook all-agree", "both devices answer true -> collapse, slice geometry derived per device");

        g_meta_mock_state[1].nosplit_ok = false;
        r = meta_be->iface.moe_cache_identity_nosplit(meta_be, w, 1, 0, 0, -1, 0, nullptr, 0);
        check(!r, "meta hook", "one device declining must keep the whole table on the normal path");
        g_meta_mock_state[1].nosplit_ok = true;
        r = meta_be->iface.moe_cache_identity_nosplit(meta_be, w, 1, 0, 0, -1, 0, nullptr, 0);
        check(r, "meta hook", "true -> false -> true must resume collapse (no sticky decline)");
        pass("meta hook all-or-nothing", "one device false -> decline; restored true -> collapse again");

        // no descriptor allocation / data mutation in the side-effect-free query
        check(w->data == ggml_backend_buffer_get_base(wbuf), "meta hook", "side-effect-free query mutated the host master");
    }

    if (meta_be != nullptr) {
        ggml_backend_free(meta_be);
    }
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    return g_failures == 0 ? 0 : 1;
}

// ---- graph ---------------------------------------------------------------------------------------------------------

static constexpr int k_embd    = 8;
static constexpr int k_ff      = 4;
static constexpr int k_experts = 4;
static constexpr int k_used    = 2;
static constexpr int k_tok     = 1;

struct test_graph_t {
    ggml_context * ctx = nullptr;
    ggml_cgraph *  gf  = nullptr;
    ggml_tensor *  w   = nullptr;
    ggml_tensor *  b   = nullptr;
    ggml_tensor *  ids = nullptr;
    ggml_tensor *  out1 = nullptr;
    ggml_tensor *  out2 = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    ggml_backend_buffer_t ibuf = nullptr;
};

static float test_val(int i) {
    return (float) ((i * 37) % 101) / 101.0f - 0.5f;
}

static bool build_graph(test_graph_t & g, ggml_backend_buffer_type_t aux_buft = nullptr) {
    ggml_init_params params = {
        /* .mem_size   = */ (size_t) (ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(16, false)),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    g.ctx = ggml_init(params);
    if (g.ctx == nullptr) {
        return false;
    }
    g.w   = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, k_embd, k_ff, k_experts);
    g.b   = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, k_embd, k_used, k_tok);
    g.ids = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, k_used, k_tok);
    ggml_set_name(g.w, "blk.0.ffn_gate_exps.weight");
    ggml_set_name(g.b, "act");
    ggml_set_name(g.ids, "ids");
    g.out1 = ggml_mul_mat_id(g.ctx, g.w, g.b, g.ids);
    g.out2 = ggml_mul_mat_id(g.ctx, g.w, g.b, g.ids);
    ggml_set_name(g.out1, "out1");
    ggml_set_name(g.out2, "out2");

    g.gf = ggml_new_graph_custom(g.ctx, 16, false);
    ggml_build_forward_expand(g.gf, g.out1);
    ggml_build_forward_expand(g.gf, g.out2);

    g.wbuf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(g.w));
    ggml_backend_buffer_set_usage(g.wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (ggml_backend_tensor_alloc(g.wbuf, g.w, ggml_backend_buffer_get_base(g.wbuf)) != GGML_STATUS_SUCCESS) {
        return false;
    }
    const size_t nb_b    = ggml_nbytes(g.b);
    const size_t nb_ids  = ggml_nbytes(g.ids);
    const size_t off_ids = (nb_b + 63) & ~(size_t) 63;
    if (aux_buft == nullptr) {
        aux_buft = ggml_backend_cpu_buffer_type();
    }
    g.ibuf = ggml_backend_buft_alloc_buffer(aux_buft, off_ids + nb_ids);
    if (ggml_backend_tensor_alloc(g.ibuf, g.b, (char *) ggml_backend_buffer_get_base(g.ibuf)) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(g.ibuf, g.ids, (char *) ggml_backend_buffer_get_base(g.ibuf) + off_ids) != GGML_STATUS_SUCCESS) {
        return false;
    }

    const int n_w = (int) ggml_nelements(g.w);
    for (int i = 0; i < n_w; i++) {
        ((float *) g.w->data)[i] = test_val(i);
    }
    for (int i = 0; i < k_embd * k_used * k_tok; i++) {
        ((float *) g.b->data)[i] = test_val(i + 7);
    }
    ((int32_t *) g.ids->data)[0] = 0;
    ((int32_t *) g.ids->data)[1] = k_experts - 1;
    return true;
}

static void free_graph(test_graph_t & g) {
    if (g.wbuf != nullptr) {
        ggml_backend_buffer_free(g.wbuf);
    }
    if (g.ibuf != nullptr) {
        ggml_backend_buffer_free(g.ibuf);
    }
    if (g.ctx != nullptr) {
        ggml_free(g.ctx);
    }
}

static bool out_matches(const ggml_tensor * out, const std::vector<float> & ref) {
    if (out->data == nullptr || (size_t) ggml_nelements(out) != ref.size()) {
        return false;
    }
    const float * p = (const float *) out->data;
    for (size_t i = 0; i < ref.size(); i++) {
        if (memcmp(&p[i], &ref[i], sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

static bool compute_reference(std::vector<float> & ref) {
    test_graph_t g;
    if (!build_graph(g)) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_cpu);
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(&g_cpu, &buft, 1, 16, false, false));
    bool ok = ggml_backend_sched_graph_compute(sched.get(), g.gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        ref.resize((size_t) ggml_nelements(g.out1));
        memcpy(ref.data(), g.out1->data, ref.size() * sizeof(float));
        ok = out_matches(g.out2, ref);
    }
    free_graph(g);
    return ok;
}

// ---- tests ---------------------------------------------------------------------------------------------------------

static int run_kill_switch() {
    test_graph_t g;
    if (!build_graph(g)) {
        printf("[FAIL] kill switch: build_graph failed\n");
        return 1;
    }
    std::vector<float> ref;
    if (!compute_reference(ref)) {
        printf("[FAIL] kill switch: CPU reference failed\n");
        return 1;
    }

    ggml_backend_t backends[2] = { &g_mock_backend, g_cpu };
    ggml_backend_buffer_type_t bufts[2] = { &g_mock_buft, ggml_backend_get_default_buffer_type(g_cpu) };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, 16, false, false));
    ggml_backend_sched_set_tensor_backend(sched.get(), g.out1, &g_mock_backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), g.out2, &g_mock_backend);

    g_mock_state.nosplit_ok = true;
    g_mock_state.hook_calls = 0;
    const bool allocated = ggml_backend_sched_alloc_graph(sched.get(), g.gf);
    const enum ggml_status st = allocated ? ggml_backend_sched_graph_compute(sched.get(), g.gf) : GGML_STATUS_FAILED;

    const bool ok = allocated && st == GGML_STATUS_SUCCESS && g_mock_state.hook_calls == 0 &&
                    g.out1->src[0] != g.w && g.out2->src[0] != g.w && out_matches(g.out1, ref) && out_matches(g.out2, ref);
    check(allocated, "kill switch", "alloc_graph failed");
    check(st == GGML_STATUS_SUCCESS, "kill switch", "graph_compute failed");
    check(g_mock_state.hook_calls == 0, "kill switch", "the no-split hook must not be consulted when disabled");
    check(g.out1->src[0] != g.w && g.out2->src[0] != g.w, "kill switch", "disabled must keep the normal split input copy");
    check(out_matches(g.out1, ref) && out_matches(g.out2, ref), "kill switch", "output differs from CPU reference");
    if (ok) {
        pass("kill switch", "GGML_SCHED_MOE_IDENTITY_NOSPLIT=0: hook never consulted, input_cpy kept, output bit-exact");
    }
    ggml_backend_sched_reset(sched.get());
    free_graph(g);
    return g_failures == 0 ? 0 : 1;
}

static int run_default_on() {
    unset_env("GGML_SCHED_MOE_IDENTITY_NOSPLIT");

    test_graph_t g;
    if (!build_graph(g)) {
        printf("[FAIL] opt-in: build_graph failed\n");
        return 1;
    }
    std::vector<float> ref;
    if (!compute_reference(ref)) {
        printf("[FAIL] opt-in: CPU reference failed\n");
        return 1;
    }

    ggml_backend_t backends[2] = { &g_mock_backend, g_cpu };
    ggml_backend_buffer_type_t bufts[2] = { &g_mock_buft, ggml_backend_get_default_buffer_type(g_cpu) };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, 16, false, false));
    ggml_backend_sched_set_tensor_backend(sched.get(), g.out1, &g_mock_backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), g.out2, &g_mock_backend);

    // 1. default-on collapse: both routed consumers of the same identity table stay in ONE split (no input_cpy)
    g_mock_state.nosplit_ok = true;
    g_mock_state.hook_calls = 0;
    bool allocated = ggml_backend_sched_alloc_graph(sched.get(), g.gf);
    const int n_splits_collapsed = ggml_backend_sched_get_n_splits(sched.get());
    enum ggml_status st = allocated ? ggml_backend_sched_graph_compute(sched.get(), g.gf) : GGML_STATUS_FAILED;
    const bool collapse_ok = allocated && st == GGML_STATUS_SUCCESS && n_splits_collapsed == 1 &&
                             g_mock_state.hook_calls >= 2 &&
                             g.out1->src[0] == g.w && g.out2->src[0] == g.w &&
                             out_matches(g.out1, ref) && out_matches(g.out2, ref);
    check(allocated, "collapse", "alloc_graph failed");
    check(st == GGML_STATUS_SUCCESS, "collapse", "graph_compute failed");
    check(n_splits_collapsed == 1, "collapse", "two uncopied routed consumers must share one split");
    check(g_mock_state.hook_calls >= 2, "collapse", "expected split + prepare hook calls");
    check(g.out1->src[0] == g.w && g.out2->src[0] == g.w, "collapse", "weight src0 must stay the host master (uncopied)");
    check(out_matches(g.out1, ref) && out_matches(g.out2, ref), "collapse", "output differs from CPU reference");
    if (collapse_ok) {
        pass("default-on collapse", "2 routed consumers in 1 split (vs 2 when split), src0 == host master, output bit-exact");
    }

    // 2. runtime fallback: the answer flips true -> false -> true on the reused allocated graph
    const int calls_before_fb = g_mock_state.hook_calls;
    g_mock_state.nosplit_ok = false;
    st = ggml_backend_sched_graph_compute(sched.get(), g.gf);
    const int calls_after_fb = g_mock_state.hook_calls;
    const bool fb_down_ok = st == GGML_STATUS_SUCCESS && calls_after_fb == calls_before_fb + 2 &&
                            g.out1->src[0] == g.w && g.out2->src[0] == g.w &&
                            out_matches(g.out1, ref) && out_matches(g.out2, ref);
    check(st == GGML_STATUS_SUCCESS, "fallback", "graph_compute failed on hook flip to false");
    check(calls_after_fb == calls_before_fb + 2, "fallback", "prepare must re-ask the hook for both collapsed consumers");
    check(g.out1->src[0] == g.w && g.out2->src[0] == g.w, "fallback", "src0 must remain the host master (no staged copy)");
    check(out_matches(g.out1, ref) && out_matches(g.out2, ref), "fallback", "output differs from CPU reference");
    g_mock_state.nosplit_ok = true;
    st = ggml_backend_sched_graph_compute(sched.get(), g.gf);
    const int calls_after_restore = g_mock_state.hook_calls;
    const bool fb_up_ok = st == GGML_STATUS_SUCCESS && calls_after_restore == calls_after_fb + 2 &&
                          g.out1->src[0] == g.w && g.out2->src[0] == g.w &&
                          out_matches(g.out1, ref) && out_matches(g.out2, ref);
    check(st == GGML_STATUS_SUCCESS, "fallback restore", "graph_compute failed on hook flip back to true");
    check(calls_after_restore == calls_after_fb + 2, "fallback restore", "prepare must re-ask the hook for both collapsed consumers");
    check(g.out1->src[0] == g.w && g.out2->src[0] == g.w, "fallback restore", "src0 must still be the host master");
    check(out_matches(g.out1, ref) && out_matches(g.out2, ref), "fallback restore", "output differs from CPU reference");
    if (fb_down_ok && fb_up_ok) {
        pass("runtime fallback", "hook true -> false -> true on a reused graph: src0 unchanged, no allocation/swap, output bit-exact");
    }

    // 3. reset + fresh graph: hook false -> normal input copy (2 splits); hook true -> collapsed again (1 split)
    ggml_backend_sched_reset(sched.get());
    free_graph(g);

    test_graph_t g2;
    if (!build_graph(g2)) {
        printf("[FAIL] fresh graph: build_graph failed\n");
        return 1;
    }
    ggml_backend_sched_set_tensor_backend(sched.get(), g2.out1, &g_mock_backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), g2.out2, &g_mock_backend);
    g_mock_state.nosplit_ok = false;
    allocated = ggml_backend_sched_alloc_graph(sched.get(), g2.gf);
    const int n_splits_unserved = ggml_backend_sched_get_n_splits(sched.get());
    st = allocated ? ggml_backend_sched_graph_compute(sched.get(), g2.gf) : GGML_STATUS_FAILED;
    const bool unserved_ok = allocated && st == GGML_STATUS_SUCCESS && n_splits_unserved == 2 &&
                              g2.out1->src[0] != g2.w && g2.out2->src[0] != g2.w &&
                              out_matches(g2.out1, ref) && out_matches(g2.out2, ref);
    check(allocated, "fresh graph unserved", "alloc_graph failed");
    check(st == GGML_STATUS_SUCCESS, "fresh graph unserved", "graph_compute failed");
    check(n_splits_unserved == 2, "fresh graph unserved", "a normal split copy is expected when the hook answers false");
    check(g2.out1->src[0] != g2.w && g2.out2->src[0] != g2.w, "fresh graph unserved", "unserved table must get the input copy");
    check(out_matches(g2.out1, ref) && out_matches(g2.out2, ref), "fresh graph unserved", "output differs from CPU reference");

    ggml_backend_sched_reset(sched.get());
    free_graph(g2);

    test_graph_t g3;
    if (!build_graph(g3)) {
        printf("[FAIL] fresh graph 2: build_graph failed\n");
        return 1;
    }
    ggml_backend_sched_set_tensor_backend(sched.get(), g3.out1, &g_mock_backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), g3.out2, &g_mock_backend);
    g_mock_state.nosplit_ok = true;
    allocated = ggml_backend_sched_alloc_graph(sched.get(), g3.gf);
    const int n_splits_again = ggml_backend_sched_get_n_splits(sched.get());
    st = allocated ? ggml_backend_sched_graph_compute(sched.get(), g3.gf) : GGML_STATUS_FAILED;
    const bool again_ok = allocated && st == GGML_STATUS_SUCCESS && n_splits_again == 1 &&
                          g3.out1->src[0] == g3.w && g3.out2->src[0] == g3.w &&
                          out_matches(g3.out1, ref) && out_matches(g3.out2, ref);
    check(allocated, "fresh graph served again", "alloc_graph failed");
    check(st == GGML_STATUS_SUCCESS, "fresh graph served again", "graph_compute failed");
    check(n_splits_again == 1, "fresh graph served again", "a re-served table must collapse again (no sticky disable)");
    check(g3.out1->src[0] == g3.w && g3.out2->src[0] == g3.w, "fresh graph served again", "src0 must be the host master again");
    check(out_matches(g3.out1, ref) && out_matches(g3.out2, ref), "fresh graph served again", "output differs from CPU reference");
    if (unserved_ok && again_ok) {
        pass("reset + fresh graph", "hook false -> input_cpy + 2 splits, hook true -> collapsed again + 1 split, output bit-exact");
    }

    ggml_backend_sched_reset(sched.get());
    free_graph(g3);

    // 4. SAME ggml_cgraph object across reset + re-alloc: b/ids live in the mock buffer (same backend as the node),
    //    so the split pass rewrites no src pointer and the collapsed state (src0 == host master) survives reset +
    //    re-alloc unchanged.  (A non-collapsed split rewrites src0 to an input copy in sched->ctx, which is
    //    upstream's single-use-per-alloc contract; this is the P7-specific collapsed state under test.)
    test_graph_t g4;
    if (!build_graph(g4, &g_mock_buft)) {
        printf("[FAIL] same graph: build_graph failed\n");
        return 1;
    }
    g_mock_state.nosplit_ok = true;
    ggml_backend_sched_set_tensor_backend(sched.get(), g4.out1, &g_mock_backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), g4.out2, &g_mock_backend);
    bool alloc4 = ggml_backend_sched_alloc_graph(sched.get(), g4.gf);
    const int n_splits_same1 = ggml_backend_sched_get_n_splits(sched.get());
    enum ggml_status st4 = alloc4 ? ggml_backend_sched_graph_compute(sched.get(), g4.gf) : GGML_STATUS_FAILED;
    const bool same_first_ok = alloc4 && st4 == GGML_STATUS_SUCCESS && n_splits_same1 == 1 &&
                               g4.out1->src[0] == g4.w && g4.out2->src[0] == g4.w &&
                               out_matches(g4.out1, ref) && out_matches(g4.out2, ref);
    check(alloc4, "same graph reset + realloc", "first alloc_graph failed");
    check(st4 == GGML_STATUS_SUCCESS, "same graph reset + realloc", "first graph_compute failed");
    check(n_splits_same1 == 1, "same graph reset + realloc", "first split pass must collapse both consumers into 1 split");
    check(g4.out1->src[0] == g4.w && g4.out2->src[0] == g4.w, "same graph reset + realloc", "first src0 must be the host master");
    check(out_matches(g4.out1, ref) && out_matches(g4.out2, ref), "same graph reset + realloc", "first output differs from CPU reference");

    ggml_backend_sched_reset(sched.get());
    ggml_backend_sched_set_tensor_backend(sched.get(), g4.out1, &g_mock_backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), g4.out2, &g_mock_backend);
    bool alloc4b = ggml_backend_sched_alloc_graph(sched.get(), g4.gf);
    const int n_splits_same2 = ggml_backend_sched_get_n_splits(sched.get());
    enum ggml_status st4b = alloc4b ? ggml_backend_sched_graph_compute(sched.get(), g4.gf) : GGML_STATUS_FAILED;
    const bool same_second_ok = alloc4b && st4b == GGML_STATUS_SUCCESS && n_splits_same2 == 1 &&
                                g4.out1->src[0] == g4.w && g4.out2->src[0] == g4.w &&
                                out_matches(g4.out1, ref) && out_matches(g4.out2, ref);
    check(alloc4b, "same graph reset + realloc", "second alloc_graph failed");
    check(st4b == GGML_STATUS_SUCCESS, "same graph reset + realloc", "second graph_compute failed");
    check(n_splits_same2 == 1, "same graph reset + realloc", "second split pass must collapse both consumers into 1 split");
    check(g4.out1->src[0] == g4.w && g4.out2->src[0] == g4.w, "same graph reset + realloc", "second src0 must still be the host master");
    check(out_matches(g4.out1, ref) && out_matches(g4.out2, ref), "same graph reset + realloc", "second output differs from CPU reference");
    if (same_first_ok && same_second_ok) {
        pass("same graph reset + realloc", "same ggml_cgraph object after reset: collapsed again (1 split), src0 == master, output bit-exact");
    }

    ggml_backend_sched_reset(sched.get());
    free_graph(g4);
    return g_failures == 0 ? 0 : 1;
}

// Issue #655: a host-weight GET_ROWS whose index tensor is computed in the same split must start
// a new split at the lookup (the -nkvo shape, where the split has no input yet so the split pass's
// host-weight rule does not fire).  Mirror the shape: an index op on the mock backend followed by
// a GET_ROWS over a host weight, both forced onto the mock backend.
static int run_host_get_rows_split() {
    ggml_init_params params = {
        /* .mem_size   = */ (size_t) (ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(16, false)),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        printf("[FAIL] host get_rows split: ggml_init failed\n");
        return 1;
    }
    ggml_tensor * slot_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 8);
    ggml_tensor * ids_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
    ggml_set_name(slot_map, "moe_cache.slot_map-0");
    ggml_set_name(ids_in, "ids_in");
    ggml_tensor * ids_node = ggml_add(ctx, ids_in, ids_in);
    ggml_set_name(ids_node, "ids_node");
    ggml_tensor * ids      = ggml_reshape_1d(ctx, ids_node, 2);
    ggml_tensor * out      = ggml_get_rows(ctx, slot_map, ids);
    ggml_set_name(out, "slots");

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t wbuf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(slot_map));
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t ibuf = ggml_backend_buft_alloc_buffer(&g_mock_buft, ggml_nbytes(ids_in));
    bool ok = ggml_backend_tensor_alloc(wbuf, slot_map, ggml_backend_buffer_get_base(wbuf)) == GGML_STATUS_SUCCESS &&
              ggml_backend_tensor_alloc(ibuf, ids_in, ggml_backend_buffer_get_base(ibuf)) == GGML_STATUS_SUCCESS;
    if (ok) {
        ((int32_t *) slot_map->data)[0] = 0;
        ((int32_t *) slot_map->data)[1] = 1;
        ((int32_t *) slot_map->data)[2] = 2;
        ((int32_t *) slot_map->data)[3] = 3;
        ((int32_t *) ids_in->data)[0] = 1;
        ((int32_t *) ids_in->data)[1] = 2;
    }

    ggml_backend_t backends[2] = { &g_mock_backend, g_cpu };
    ggml_backend_buffer_type_t bufts[2] = { &g_mock_buft, ggml_backend_get_default_buffer_type(g_cpu) };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, 16, false, false));
    ggml_backend_sched_set_tensor_backend(sched.get(), ids_node, &g_mock_backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), out, &g_mock_backend);

    const bool allocated = ok && ggml_backend_sched_alloc_graph(sched.get(), gf);
    const int n_splits = ggml_backend_sched_get_n_splits(sched.get());
    check(allocated, "host get_rows split", "alloc_graph failed");
    check(n_splits == 2, "host get_rows split", "host-weight GET_ROWS must start a new split after its index op");
    check(out->src[0] != slot_map, "host get_rows split", "host weight must be copied into the lookup's split");
    if (allocated && n_splits == 2 && out->src[0] != slot_map) {
        pass("host get_rows split", "index op and host-weight GET_ROWS are separated into 2 splits");
    }

    ggml_backend_sched_reset(sched.get());
    ggml_backend_buffer_free(wbuf);
    ggml_backend_buffer_free(ibuf);
    ggml_free(ctx);
    return g_failures == 0 ? 0 : 1;
}

static int spawn_kill_switch(const char * self_exe) {
    set_env("GGML_SCHED_MOE_IDENTITY_NOSPLIT", "0");
    const std::string cmd = std::string("\"") + self_exe + "\" --kill-switch";
    int rc = std::system(cmd.c_str());
#ifndef _WIN32
    if (rc != -1 && WIFEXITED(rc)) {
        rc = WEXITSTATUS(rc);
    }
#endif
    return rc;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        printf("[FAIL] no CPU backend device\n");
        return 1;
    }
    g_cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    if (g_cpu == nullptr) {
        printf("[FAIL] CPU backend init failed\n");
        return 1;
    }
    mock_init();

    int rc = 0;
    if (argc > 1 && strcmp(argv[1], "--kill-switch") == 0) {
        rc = run_kill_switch();
    } else {
        rc = spawn_kill_switch(argv[0]);
        if (rc != 0) {
            printf("[FAIL] kill-switch child process exited with %d\n", rc);
            g_failures++;
            rc = 1;
        } else {
            rc = run_default_on();
            if (rc == 0) {
                rc = run_host_get_rows_split();
            }
            if (rc == 0) {
                rc = run_meta_hook_test();
            }
        }
    }

    ggml_backend_free(g_cpu);
    return rc;
}

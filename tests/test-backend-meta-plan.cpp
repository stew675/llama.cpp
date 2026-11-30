// tests/test-backend-meta-plan.cpp
//
// The split plan of a meta (tensor-split) buffer: ggml_backend_buffer_get_tensor_split_plan() must describe EXACTLY
// the row-block copies the buffer's own read of the same window issues, for every shape a split can take.
//
// WHY THIS EXISTS (wip/state-stage-per-device, STEP 1)
//   A state copy's destination was always ONE device's pinned allocation, which every device of a `-sm tensor` split
//   read into at that allocation's row pitch.  The pitch is what forces a strided copy, and a strided device-to-host
//   copy is the thing that must never become a 2-D D2H on ROCm (INVARIANTS r364).  The fix is to give each device a
//   destination it OWNS -- a packed region per device -- so every copy is tight.  The frontend cannot compute that
//   packing: the geometry belongs to the Meta backend (which axis is split, how many segments and repeats, how each
//   device's slice is packed).  Hence the plan query.
//
// WHAT IT CHECKS, and it is a byte oracle rather than an arithmetic one
//   * the plan's pieces TILE the window: every byte of [offset, offset+size) is covered exactly once (a piece that
//     misses bytes loses them silently, and a piece that overlaps one writes it twice -- both are a torn state);
//   * every piece's source run lies inside the READING device's own slice (so a copy never reads another device's
//     memory, which is the whole point of naming the device);
//   * applying the plan BY HAND against the real per-device slices produces the bytes the buffer's own read
//     produces.  The slices are filled with a DEVICE-DEPENDENT pattern, so a wrong device, offset or pitch differs;
//   * and the plan's copy count is reported, with how many pieces are already tight (`src_pitch == size`) and how
//     many would be tight under a packed destination (`dst_pitch == size`) -- that is what STEP 3 has to move.
//
//   It runs on CPU-only meta devices, so it needs no GPU and no model: the geometry is the subject, not the hardware.
//
// Build/run: llama_build_and_test(test-backend-meta-plan.cpp LINK ggml)

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "ggml-meta.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#ifdef _WIN32
#    include <process.h>
#else
#    include <sys/wait.h>
#    include <unistd.h>
#endif

// the split state each case asks the meta device for, keyed by tensor name
struct split_spec {
    ggml_backend_meta_split_state ss;
};

static std::map<std::string, split_spec> g_specs;

static ggml_backend_meta_split_state split_cb(const ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(userdata);
    auto it = g_specs.find(tensor->name);
    if (it == g_specs.end()) {
        return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };
    }
    return it->second.ss;
}

static void spec_axis(ggml_backend_meta_split_state & ss, enum ggml_backend_meta_split_axis axis) {
    ss = { axis, {0}, {1}, 1 };
}

// one device entry of one segment
static void spec_set(ggml_backend_meta_split_state & ss, size_t n_bufs, size_t seg, size_t dev, int64_t ne) {
    ss.ne[seg*n_bufs + dev] = ne;
    if (ss.n_segments < seg + 1) {
        ss.n_segments = (uint32_t) (seg + 1);
    }
}

struct case_result {
    std::string name;
    bool ok = false;
    size_t n_pieces = 0;
    size_t n_tight_now = 0;     // src_pitch and dst_pitch both == size
    size_t n_tight_packed = 0;  // src_pitch == size: one tight copy per piece if the destination is packed
    size_t n_rows = 0;
    bool   write_ok = true;     // the buffer's own WRITE agrees with the same plan, roles swapped
};

static uint8_t pattern(size_t dev, size_t off) {
    return (uint8_t) ((dev*97u + off*13u + 7u) & 0xffu);
}

// run one case: allocate `t`, ask for a window, and compare the plan against the buffer's own read
// `write_only`: the window is one a READ cannot ask for (a mid-row window of a FUSED tensor has always asserted --
// the plan, like the getter it replaced, requires a row-aligned window for that shape), so the case drives the WRITE
// direction alone.  That is where the fused tail zero-fill lives, and it is the only shape that reaches it.
static case_result run_case(const char * name, int ndev, int type, const std::vector<int64_t> & ne,
        ggml_backend_meta_split_state ss, size_t offset, size_t size, bool write_only = false) {
    case_result r;
    r.name = name;

    // a meta device over `ndev` CPU devices (the same device registered N times is enough: each simple buffer is a
    // separate allocation, which is what the per-device pattern needs)
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        printf("  %s: no CPU device\n", name);
        return r;
    }
    std::vector<ggml_backend_dev_t> devs((size_t) ndev, cpu);
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs.data(), devs.size(), split_cb, nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(meta_dev);

    ggml_init_params params = {
        /* .mem_size   = */ 16*1024*1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        printf("  %s: ggml_init failed\n", name);
        return r;
    }

    ggml_tensor * t = nullptr;
    switch (ne.size()) {
        case 1: t = ggml_new_tensor_1d(ctx, (ggml_type) type, ne[0]); break;
        case 2: t = ggml_new_tensor_2d(ctx, (ggml_type) type, ne[0], ne[1]); break;
        case 3: t = ggml_new_tensor_3d(ctx, (ggml_type) type, ne[0], ne[1], ne[2]); break;
        default: GGML_ABORT("unsupported rank in this test");
    }
    ggml_set_name(t, name);
    g_specs[name].ss = ss;

    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, t)));
    if (!buf) {
        printf("  %s: buffer allocation failed\n", name);
        g_specs.erase(name);
        ggml_free(ctx);
        return r;
    }
    ggml_backend_tensor_alloc(buf.get(), t, ggml_backend_buffer_get_base(buf.get()));

    // per-device slices carry a device-dependent pattern, so a wrong device/offset/pitch cannot compare equal
    for (int j = 0; j < ndev; j++) {
        ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(t, (size_t) j);
        std::vector<uint8_t> pat(ggml_nbytes(st));
        for (size_t k = 0; k < pat.size(); k++) {
            pat[k] = pattern((size_t) j, k);
        }
        ggml_backend_tensor_set(st, pat.data(), 0, pat.size());
    }

    const bool fits_window = offset + size <= ggml_nbytes(t);
    if (!fits_window) {
        printf("  %s: BAD CASE (window %zu+%zu > %zu)\n", name, offset, size, ggml_nbytes(t));
        g_specs.erase(name);
        ggml_free(ctx);
        return r;
    }

    // the buffer's own read of the same window: the reference the plan must reproduce
    std::vector<uint8_t> ref(write_only ? 0 : size, 0xAA);
    if (!write_only) {
        ggml_backend_tensor_get(t, ref.data(), offset, size);
    }

    // the plan of the WHOLE window (a write-only case has none: its window is mid-row)
    size_t n = 0;
    std::vector<ggml_backend_split_piece> pcs;
    if (!write_only) {
        if (!ggml_backend_buffer_get_tensor_split_plan(buf.get(), t, offset, size, nullptr, &n) || n == 0) {
            printf("  %s: no plan\n", name);
            g_specs.erase(name);
            ggml_free(ctx);
            return r;
        }
        pcs.resize(n);
        size_t cap = n;
        if (!ggml_backend_buffer_get_tensor_split_plan(buf.get(), t, offset, size, pcs.data(), &cap) || cap != n) {
            printf("  %s: plan count changed between calls (%zu -> %zu)\n", name, n, cap);
            g_specs.erase(name);
            ggml_free(ctx);
            return r;
        }
    }

    // apply the plan by hand, and check the source runs stay inside the reading device's own slice
    std::vector<uint8_t> got(size, 0x55);
    std::vector<uint8_t> cover(size, 0);
    bool src_ok = true;
    size_t n_mirrored = 0;
    for (const auto & p : pcs) {
        n_mirrored += p.mirrored ? 1 : 0;
        if (p.device < 0 || p.device >= ndev || p.n_rows == 0 || p.size == 0) {
            src_ok = false;
            break;
        }
        const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(t, (size_t) p.device);
        const size_t extent_t = p.n_rows > 1 ? (p.n_rows - 1) * p.src_pitch + p.size : p.size;
        const size_t extent_d = p.n_rows > 1 ? (p.n_rows - 1) * p.dst_pitch + p.size : p.size;
        if (p.src_off + extent_t > ggml_nbytes(st) || p.dst_off + extent_d > size) {
            src_ok = false;
            break;
        }
        for (size_t k = 0; k < p.n_rows; k++) {
            const uint8_t * src = (const uint8_t *) st->data + p.src_off + k*p.src_pitch;
            uint8_t * dst = got.data() + p.dst_off + k*p.dst_pitch;
            memcpy(dst, src, p.size);
            for (size_t b = 0; b < p.size; b++) {
                cover[p.dst_off + k*p.dst_pitch + b]++;
            }
        }
        r.n_rows += p.n_rows;
        r.n_tight_now += (p.src_pitch == p.size && p.dst_pitch == p.size) ? 1 : 0;
        r.n_tight_packed += (p.src_pitch == p.size) ? 1 : 0;
    }

    // ---- the WRITE direction against the same plan (roles swapped: the device slice is the destination).
    // A plan that describes only the read is how a restore wrote one device and left the other holding the previous
    // state (the step-4 MIRRORED bug); this is the oracle that makes the two directions one description.
    {
        std::vector<uint8_t> blob(size);
        for (size_t k = 0; k < size; k++) {
            blob[k] = (uint8_t) ((k*31u + 0xB0u) & 0xffu);
        }
        // the expected content of every slice after the write: the slices as they are, scattered by the plan
        std::vector<std::vector<uint8_t>> want((size_t) ndev);
        for (int j = 0; j < ndev; j++) {
            const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(t, (size_t) j);
            want[(size_t) j].resize(ggml_nbytes(st));
            ggml_backend_tensor_get(st, want[(size_t) j].data(), 0, ggml_nbytes(st));
        }
        for (const auto & pc : pcs) {
            if (pc.device < 0 || pc.device >= ndev) { r.write_ok = false; break; }
            // a MIRRORED run is replicated: the write must reach EVERY device, the read names one
            const size_t j_first = pc.mirrored ? 0 : (size_t) pc.device;
            const size_t j_last  = pc.mirrored ? (size_t) ndev : (size_t) pc.device + 1;
            for (size_t j = j_first; j < j_last; j++) {
                for (size_t k = 0; k < pc.n_rows; k++) {
                    const uint8_t * src = blob.data() + pc.dst_off + k*pc.dst_pitch;
                    uint8_t * dst = want[j].data() + pc.src_off + k*pc.src_pitch;
                    memcpy(dst, src, pc.size);
                }
            }
        }
        if (write_only) {
            // ROW BY ROW, exactly as set_tensor decomposes a ragged window: one one-row plan per touched row, clipped
            // to the caller's byte range, and the LAST touched row additionally gets the fused tail zero guard -- the
            // one path in this file that writes bytes the caller did not ask for.
            const size_t row_stride = ss.axis == GGML_BACKEND_SPLIT_AXIS_1 ? t->nb[2] : t->nb[1];
            const bool   fused      = ss.n_segments != 1 || ss.nr[0] != 1;
            const size_t row0 = offset / row_stride;
            const size_t row1 = (offset + size - 1) / row_stride;
            for (size_t row = row0; row <= row1 && r.write_ok; row++) {
                const size_t col_off = row == row0 ? offset % row_stride : 0;
                const size_t col_end = row == row1 ? ((offset + size - 1) % row_stride) + 1 : row_stride;
                size_t rn = 0;
                if (!ggml_backend_buffer_get_tensor_split_plan(buf.get(), t, row*row_stride, row_stride, nullptr, &rn) || rn == 0) {
                    r.write_ok = false;
                    break;
                }
                std::vector<ggml_backend_split_piece> rpcs(rn);
                size_t rcap = rn;
                if (!ggml_backend_buffer_get_tensor_split_plan(buf.get(), t, row*row_stride, row_stride, rpcs.data(), &rcap)) {
                    r.write_ok = false;
                    break;
                }
                r.n_pieces += rn;
                const bool tail = fused && ((offset + size) % row_stride != 0) && row == row1;
                for (const auto & pc : rpcs) {
                    if (pc.device < 0 || pc.device >= ndev) { r.write_ok = false; break; }
                    const size_t lo  = std::max(pc.dst_off, col_off);
                    const size_t hi  = std::min(pc.dst_off + pc.size, col_end);
                    const size_t end = hi > lo ? hi - pc.dst_off : 0;
                    if (hi > lo) {
                        memcpy(want[(size_t) pc.device].data() + pc.src_off + (lo - pc.dst_off),
                               blob.data() + (row*row_stride + lo - offset), hi - lo);
                    }
                    if (tail) {
                        const size_t guard = std::min<size_t>(pc.size, 512);
                        if (end < guard) {
                            memset(want[(size_t) pc.device].data() + pc.src_off + end, 0, guard - end);
                        }
                    }
                }
            }
        }
        ggml_backend_tensor_set(t, blob.data(), offset, size);
        for (int j = 0; j < ndev; j++) {
            const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(t, (size_t) j);
            std::vector<uint8_t> got_j(ggml_nbytes(st), 0);
            ggml_backend_tensor_get(st, got_j.data(), 0, ggml_nbytes(st));
            if (memcmp(got_j.data(), want[(size_t) j].data(), got_j.size()) != 0) {
                r.write_ok = false;
                size_t d = 0;
                while (d < got_j.size() && got_j[d] == want[(size_t) j][d]) {
                    d++;
                }
                printf("  %s: WRITE mismatch on device %d at byte %zu (got 0x%02x, want 0x%02x)\n", name, j, d,
                        d < got_j.size() ? got_j[d] : 0, want[(size_t) j][d]);
                break;
            }
        }
        // put the read pattern back: the caller may reuse the buffer (and `mirrored` slices must agree again)
        for (int j = 0; j < ndev; j++) {
            ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(t, (size_t) j);
            std::vector<uint8_t> pat(ggml_nbytes(st));
            for (size_t k = 0; k < pat.size(); k++) {
                pat[k] = pattern((size_t) j, k);
            }
            ggml_backend_tensor_set(st, pat.data(), 0, pat.size());
        }
    }

    // the window must be tiled EXACTLY once: full coverage AND no byte written twice (a plan that overlapped two pieces
    // would still cover every byte, so `covered == size` alone is not the claim `tile exactly once` makes)
    size_t covered = 0;
    size_t over = 0;
    for (size_t b = 0; b < size; b++) {
        covered += cover[b] == 1 ? 1 : 0;
        over    += cover[b] >  1 ? 1 : 0;
    }
    const bool tile_ok = write_only ? true : (covered == size && over == 0);
    const bool bytes_ok = write_only ? true : (memcmp(ref.data(), got.data(), size) == 0);

    // a replicated run is the ONLY kind whose write must fan out: the flag must be set exactly for a MIRRORED window
    // (measured as torn text when a restore wrote only `device` and the other device kept the previous state)
    const bool mirror_ok = write_only ? true : (ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) == (n_mirrored == n);

    r.ok = src_ok && tile_ok && bytes_ok && mirror_ok && r.write_ok;
    if (!write_only) {
        r.n_pieces = n;
    }

    // four failure slots, four arguments: a label that is never printed is a failure nobody can name
    printf("  %-34s dev %d  pieces %2zu  rows %4zu  tight-now %2zu  tight-packed %2zu  mirrored %zu  %s%s%s%s%s\n",
            name, ndev, r.n_pieces, r.n_rows, r.n_tight_now, r.n_tight_packed, n_mirrored,
            tile_ok ? "" : "TILING-FAIL ", bytes_ok ? "" : "BYTES-FAIL ", src_ok ? "" : "SRC-RANGE-FAIL ",
            mirror_ok ? "" : "MIRRORED-FLAG-FAIL ", r.write_ok ? "" : "WRITE-FAIL ");

    g_specs.erase(name);
    ggml_free(ctx);
    return r;
}

[[noreturn]] static void probe_abort_cb(const char * msg) {
    GGML_UNUSED(msg);
    _exit(42);
}

static ggml_backend_t make_meta_2cpu() {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        return nullptr;
    }
    std::vector<ggml_backend_dev_t> devs(2, cpu);
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs.data(), devs.size(), split_cb, nullptr);
    return ggml_backend_dev_init(meta_dev, nullptr);
}

// Allocate every tensor in `ctx` into a single non-aliasing COMPUTE meta buffer (sets USAGE_COMPUTE
// before init_tensor so computed op tensors derive their split state from ops rather than split_cb,
// and keeps every intermediate tensor's memory disjoint so tests can inspect intermediates without
// ggml_gallocr overwriting them).
static ggml_backend_buffer_t alloc_compute_ctx(ggml_context * ctx, ggml_backend_t meta) {
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(meta);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t total = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src == nullptr) {
            total += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
        }
    }
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, std::max<size_t>(total, align));
    if (buf == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    char * base = (char *) ggml_backend_buffer_get_base(buf);
    size_t off = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src == nullptr) {
            ggml_backend_tensor_alloc(buf, t, base + off);
            off += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
        } else {
            ggml_backend_view_init(t);
        }
    }
    return buf;
}

// Subprocess probe: runs one case that MUST call GGML_ABORT via ggml_backend_buffer_get_tensor_split_plan().
// Exits 42 on expected abort, 0 if split_plan silently succeeded (bug), or 1 on setup failure.
static int run_abort_probe(const char * probe) {
    ggml_backend_load_all();
    ggml_backend_t meta = make_meta_2cpu();
    if (meta == nullptr) {
        return 1;
    }

    const int K = 8, N = 4, M = 2;
    ggml_backend_meta_split_state ss_a0, ss_mir;
    spec_axis(ss_a0, GGML_BACKEND_SPLIT_AXIS_0);
    spec_set(ss_a0, 2, 0, 0, K / 2);
    spec_set(ss_a0, 2, 0, 1, K / 2);
    spec_axis(ss_mir, GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    g_specs["pr_W1"].ss = ss_a0;
    g_specs["pr_X1"].ss = ss_a0;
    g_specs["pr_W2"].ss = ss_a0;
    g_specs["pr_X2"].ss = ss_a0;
    g_specs["pr_S"].ss  = ss_mir;

    ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx_w = ggml_init(p);
    ggml_context * ctx_g = ggml_init(p);
    ggml_tensor * W1 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, N); ggml_set_name(W1, "pr_W1");
    ggml_tensor * X1 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, M); ggml_set_name(X1, "pr_X1");
    ggml_tensor * W2 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, N); ggml_set_name(W2, "pr_W2");
    ggml_tensor * X2 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, M); ggml_set_name(X2, "pr_X2");
    ggml_tensor * S  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N, M); ggml_set_name(S,  "pr_S");

    ggml_tensor * T_mm    = ggml_mul_mat(ctx_g, W1, X1);       ggml_set_name(T_mm,    "pr_T_mm");
    ggml_tensor * T_mul   = ggml_mul(ctx_g, T_mm, S);          ggml_set_name(T_mul,   "pr_T_mul");
    ggml_tensor * T_other = ggml_mul_mat(ctx_g, W2, X2);       ggml_set_name(T_other, "pr_T_other");
    ggml_tensor * T_end   = ggml_add(ctx_g, T_mul, T_other);   ggml_set_name(T_end,   "pr_T_end");

    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, T_end);

    ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors(ctx_w, meta));
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(meta));
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        return 1;
    }

    ggml_tensor * V_mm = ggml_view_tensor(ctx_g, T_mm);        ggml_set_name(V_mm,    "pr_V_mm");
    V_mm->buffer = T_mm->buffer;
    V_mm->data   = T_mm->data;

    std::vector<float> hW1(K * N, 1.0f), hX1(K * M, 1.0f), hW2(K * N, 2.0f), hX2(K * M, 1.0f), hS(N * M, 1.5f);
    ggml_backend_tensor_set(W1, hW1.data(), 0, ggml_nbytes(W1));
    ggml_backend_tensor_set(X1, hX1.data(), 0, ggml_nbytes(X1));
    ggml_backend_tensor_set(W2, hW2.data(), 0, ggml_nbytes(W2));
    ggml_backend_tensor_set(X2, hX2.data(), 0, ggml_nbytes(X2));
    ggml_backend_tensor_set(S,  hS.data(),  0, ggml_nbytes(S));

    const ggml_tensor * target = nullptr;
    if (strcmp(probe, "uncomputed-partial") == 0) {
        target = T_mm;
    } else {
        if (ggml_backend_graph_compute(meta, gf) != GGML_STATUS_SUCCESS) {
            return 1;
        }
        if      (strcmp(probe, "delayed-T_mm")    == 0) { target = T_mm;    }
        else if (strcmp(probe, "delayed-T_mul")   == 0) { target = T_mul;   }
        else if (strcmp(probe, "delayed-T_other") == 0) { target = T_other; }
        else if (strcmp(probe, "delayed-V_mm")    == 0) { target = V_mm;    }
        else { return 1; }
    }

    ggml_set_abort_callback(probe_abort_cb);
    size_t n = 0;
    (void) ggml_backend_buffer_get_tensor_split_plan(target->buffer, target, 0, ggml_nbytes(target), nullptr, &n);
    // If we reach here, split_plan silently accepted an unreduced tensor!
    return 0;
}

static bool expect_abort_probe(const char * self_exe, const char * probe) {
#ifdef _WIN32
    const char * args[4] = { self_exe, "--probe-abort", probe, nullptr };
    const intptr_t rc = _spawnv(_P_WAIT, self_exe, args);
    return rc == 42;
#else
    pid_t pid = fork();
    if (pid == 0) {
        char * args[4] = { const_cast<char *>(self_exe), const_cast<char *>("--probe-abort"), const_cast<char *>(probe), nullptr };
        execv(self_exe, args);
        _exit(127);
    }
    if (pid < 0) {
        return false;
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 42;
#endif
}

int main(int argc, char ** argv) {
    if (argc == 3 && strcmp(argv[1], "--probe-abort") == 0) {
        return run_abort_probe(argv[2]);
    }
    const char * self_exe = argc > 0 ? argv[0] : "test-backend-meta-plan";

    // NOTE: on a box where ggml-cpu is the only registered backend this is enough; the plan and the getter both run
    // entirely on the CPU path (a buffer with no 2-D iface falls back to one 1-D copy per row).
    ggml_backend_load_all();

    std::vector<case_result> results;

    for (int ndev : {2, 3}) {
        // ---- column split (axis 0), one segment, single repeat: the shape a KV cache takes
        {
            const int64_t ne0 = 512*ndev;
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_0);
            for (int j = 0; j < ndev; j++) {
                spec_set(ss, ndev, 0, (size_t) j, ne0/ndev);
            }
            char name[64];
            snprintf(name, sizeof(name), "axis0-rows-whole-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_F32, {ne0, 64}, ss, 0, (size_t) ne0*64*sizeof(float)));
            snprintf(name, sizeof(name), "axis0-rows-subwindow-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_F32, {ne0, 64}, ss,
                        8*(size_t) ne0*sizeof(float), 16*(size_t) ne0*sizeof(float)));
        }

        // ---- column split, several segments and repeats (a fused QKV split per segment, K/V repeating)
        {
            // ne[0] = (512 + 256*2) per device pair
            const int64_t seg0 = 128*ndev;
            const int64_t seg1 =  64*ndev;
            const int64_t ne0  = (seg0 + seg1*2) * ndev;
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_0);
            for (int j = 0; j < ndev; j++) {
                spec_set(ss, ndev, 0, (size_t) j, seg0);
                spec_set(ss, ndev, 1, (size_t) j, seg1);
            }
            ss.nr[0] = 1;
            ss.nr[1] = 2;
            char name[64];
            snprintf(name, sizeof(name), "axis0-segments-whole-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_F32, {ne0, 32}, ss, 0, (size_t) ne0*32*sizeof(float)));
            snprintf(name, sizeof(name), "axis0-segments-subwindow-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_F32, {ne0, 32}, ss,
                        4*(size_t) ne0*sizeof(float), 8*(size_t) ne0*sizeof(float)));
            // MID-ROW, WRITE ONLY: the window starts 300 B into a row and ends 100 B into a later one, so set_tensor's
            // head row, whole rows and FUSED TAIL row all run -- and the tail is the only path here that writes bytes
            // the caller did not ask for.  A read of this shape has never been supported (the plan, like the getter it
            // replaced, requires a row-aligned window for a segmented tensor), so this case exercises the write alone.
            snprintf(name, sizeof(name), "axis0-segments-midrow-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_F32, {ne0, 32}, ss,
                        1*(size_t) ne0*sizeof(float) + 300, 2*(size_t) ne0*sizeof(float) + 100, /*write_only =*/ true));
        }

        // ---- row split (axis 1) of a 2-D tensor: a vocabulary-split head
        {
            const int64_t ne0 = 256, ne1 = 24*ndev;
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_1);
            for (int j = 0; j < ndev; j++) {
                spec_set(ss, ndev, 0, (size_t) j, ne1/ndev);
            }
            char name[64];
            snprintf(name, sizeof(name), "axis1-whole-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_F32, {ne0, ne1}, ss, 0, (size_t) ne0*ne1*sizeof(float)));
            snprintf(name, sizeof(name), "axis1-subwindow-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_F32, {ne0, ne1}, ss,
                        0, (size_t) ne0*ne1*sizeof(float)/2));
        }

        // ---- row split with two segments and two repeats (the rows add up per segment x repeat)
        {
            const int64_t ne0 = 128;
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_1);
            for (int j = 0; j < ndev; j++) {
                spec_set(ss, ndev, 0, (size_t) j, 8);
                spec_set(ss, ndev, 1, (size_t) j, 4);
            }
            ss.nr[0] = 1;
            ss.nr[1] = 2;
            const int64_t ne1 = (int64_t) (8 + 4*2) * ndev;
            char name[64];
            snprintf(name, sizeof(name), "axis1-segments-whole-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_F32, {ne0, ne1}, ss, 0, (size_t) ne0*ne1*sizeof(float)));
        }

        // ---- deep split (axis 2) of a 3-D tensor
        {
            const int64_t ne0 = 64, ne1 = 8, ne2 = 4*ndev;
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_2);
            for (int j = 0; j < ndev; j++) {
                spec_set(ss, ndev, 0, (size_t) j, ne2/ndev);
            }
            char name[64];
            snprintf(name, sizeof(name), "axis2-whole-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_F32, {ne0, ne1, ne2}, ss, 0,
                        (size_t) ne0*ne1*ne2*sizeof(float)));
        }

        // ---- a quantised column split: the axis-0 branch works in blocks, not floats
        {
            const int64_t ne0 = 512*ndev;   // a multiple of Q8_0's 32-value block per device
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_0);
            for (int j = 0; j < ndev; j++) {
                spec_set(ss, ndev, 0, (size_t) j, ne0/ndev);
            }
            char name[64];
            snprintf(name, sizeof(name), "axis0-q8_0-whole-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_Q8_0, {ne0, 8}, ss, 0,
                        ggml_row_size(GGML_TYPE_Q8_0, ne0) * 8));
            snprintf(name, sizeof(name), "axis0-q8_0-subwindow-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_Q8_0, {ne0, 8}, ss,
                        2*ggml_row_size(GGML_TYPE_Q8_0, ne0), 4*ggml_row_size(GGML_TYPE_Q8_0, ne0)));
        }

        // ---- MIRRORED: every device holds the value, the plan must name the one that reads (device 0)
        {
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            char name[64];
            snprintf(name, sizeof(name), "mirrored-whole-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_F32, {512, 16}, ss, 0, 512*16*sizeof(float)));
            snprintf(name, sizeof(name), "mirrored-subwindow-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_F32, {512, 16}, ss, 3*512*sizeof(float), 5*512*sizeof(float)));
        }
    }

    // ---- Collective / split-boundary tests (PR #546 + F-03 + node-0 ALL_GATHER) ----
    auto approx_eq = [](const std::vector<float> & a, const std::vector<float> & b, float tol = 1e-4f) -> bool {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); i++) {
            if (std::fabs(a[i] - b[i]) > tol) {
                return false;
            }
        }
        return true;
    };

    auto ref_mul_mat = [](const std::vector<float> & w, const std::vector<float> & x, int K, int N, int M) {
        // W is [K, N], X is [K, M] -> Y = W^T * X is [N, M] (row-major by dim 0: y[m*N + n])
        std::vector<float> y((size_t) N * M, 0.0f);
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float s = 0.0f;
                for (int k = 0; k < K; k++) {
                    s += w[(size_t) n * K + k] * x[(size_t) m * K + k];
                }
                y[(size_t) m * N + n] = s;
            }
        }
        return y;
    };

    // 1. Final non-delayed PARTIAL node: must abort before compute, and succeed with full sum after compute
    {
        case_result r;
        r.name = "partial-tail-reduced-2d";
        ggml_backend_t meta = make_meta_2cpu();
        const int K = 8, N = 4, M = 2;
        ggml_backend_meta_split_state ss_a0;
        spec_axis(ss_a0, GGML_BACKEND_SPLIT_AXIS_0);
        spec_set(ss_a0, 2, 0, 0, K / 2);
        spec_set(ss_a0, 2, 0, 1, K / 2);
        g_specs["pt_W"].ss = ss_a0;
        g_specs["pt_X"].ss = ss_a0;

        ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_w = ggml_init(p);
        ggml_context * ctx_g = ggml_init(p);
        ggml_tensor * W = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, N); ggml_set_name(W, "pt_W");
        ggml_tensor * X = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, M); ggml_set_name(X, "pt_X");
        ggml_tensor * Y = ggml_mul_mat(ctx_g, W, X);                      ggml_set_name(Y, "pt_Y");

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, Y);

        ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors(ctx_w, meta));
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(meta));
        bool ok = ggml_gallocr_alloc_graph(galloc, gf);

        std::vector<float> hW(K * N), hX(K * M);
        for (int i = 0; i < K * N; i++) { hW[i] = 0.25f * (float) (i + 1); }
        for (int i = 0; i < K * M; i++) { hX[i] = 0.50f * (float) (i + 2); }
        ggml_backend_tensor_set(W, hW.data(), 0, ggml_nbytes(W));
        ggml_backend_tensor_set(X, hX.data(), 0, ggml_nbytes(X));

        // Before compute: unreduced PARTIAL must abort rather than silently returning device 0's bytes.
        if (ok && !expect_abort_probe(self_exe, "uncomputed-partial")) {
            printf("  %s: expected abort before compute\n", r.name.c_str());
            ok = false;
        }

        if (ok && ggml_backend_graph_compute(meta, gf) != GGML_STATUS_SUCCESS) {
            printf("  %s: graph_compute failed\n", r.name.c_str());
            ok = false;
        }
        if (ok) {
            size_t n = 0;
            ok = ggml_backend_buffer_get_tensor_split_plan(Y->buffer, Y, 0, ggml_nbytes(Y), nullptr, &n) && n == 1;
            std::vector<float> got(N * M, 0.0f);
            ggml_backend_tensor_get(Y, got.data(), 0, ggml_nbytes(Y));
            const std::vector<float> ref = ref_mul_mat(hW, hX, K, N, M);
            if (!approx_eq(got, ref)) {
                printf("  %s: reduced output mismatch (got[0]=%f ref[0]=%f)\n", r.name.c_str(), got[0], ref[0]);
                ok = false;
            }
            // Verify both devices received the AllReduced full sum
            for (size_t d = 0; d < 2 && ok; d++) {
                ggml_backend_t sb = nullptr;
                const ggml_tensor * st = nullptr;
                ok = ggml_backend_meta_split_reader(meta, Y, d, &sb, &st) && st != nullptr;
                if (ok) {
                    std::vector<float> dev_got(N * M, 0.0f);
                    ggml_backend_tensor_get(st, dev_got.data(), 0, ggml_nbytes(st));
                    if (!approx_eq(dev_got, ref)) {
                        printf("  %s: device %zu slice mismatch\n", r.name.c_str(), d);
                        ok = false;
                    }
                }
            }
        }
        r.ok = ok;
        printf("  %-32s  %s\n", r.name.c_str(), r.ok ? "PASS" : "FAIL");
        results.push_back(r);

        g_specs.erase("pt_W");
        g_specs.erase("pt_X");
        ggml_gallocr_free(galloc);
        buf_w.reset();
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        ggml_backend_free(meta);
    }

    // 2. Delayed-PARTIAL intermediates (single-use, non-OUTPUT): AllReduce delays to T_end;
    //    T_end reads exact full sum, while T_mm / T_mul / T_other / view(T_mm) MUST abort loudly.
    {
        case_result r;
        r.name = "delayed-partial-unreduced-2d";
        ggml_backend_t meta = make_meta_2cpu();
        const int K = 8, N = 4, M = 2;
        ggml_backend_meta_split_state ss_a0, ss_mir;
        spec_axis(ss_a0, GGML_BACKEND_SPLIT_AXIS_0);
        spec_set(ss_a0, 2, 0, 0, K / 2);
        spec_set(ss_a0, 2, 0, 1, K / 2);
        spec_axis(ss_mir, GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        g_specs["dp_W1"].ss = ss_a0;
        g_specs["dp_X1"].ss = ss_a0;
        g_specs["dp_W2"].ss = ss_a0;
        g_specs["dp_X2"].ss = ss_a0;
        g_specs["dp_S"].ss  = ss_mir;

        ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_w = ggml_init(p);
        ggml_context * ctx_g = ggml_init(p);
        ggml_tensor * W1 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, N); ggml_set_name(W1, "dp_W1");
        ggml_tensor * X1 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, M); ggml_set_name(X1, "dp_X1");
        ggml_tensor * W2 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, N); ggml_set_name(W2, "dp_W2");
        ggml_tensor * X2 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, M); ggml_set_name(X2, "dp_X2");
        ggml_tensor * S  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N, M); ggml_set_name(S,  "dp_S");

        ggml_tensor * T_mm    = ggml_mul_mat(ctx_g, W1, X1);       ggml_set_name(T_mm,    "dp_T_mm");
        ggml_tensor * T_mul   = ggml_mul(ctx_g, T_mm, S);          ggml_set_name(T_mul,   "dp_T_mul");
        ggml_tensor * T_other = ggml_mul_mat(ctx_g, W2, X2);       ggml_set_name(T_other, "dp_T_other");
        ggml_tensor * T_end   = ggml_add(ctx_g, T_mul, T_other);   ggml_set_name(T_end,   "dp_T_end");

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, T_end);

        ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors(ctx_w, meta));
        ggml_backend_buffer_ptr buf_g(alloc_compute_ctx(ctx_g, meta));
        bool ok = buf_w != nullptr && buf_g != nullptr;

        std::vector<float> hW1(K * N), hX1(K * M), hW2(K * N), hX2(K * M), hS(N * M);
        for (int i = 0; i < K * N; i++) { hW1[i] = 0.2f * (float) (i + 1); hW2[i] = 0.3f * (float) (i + 3); }
        for (int i = 0; i < K * M; i++) { hX1[i] = 0.4f * (float) (i + 2); hX2[i] = 0.5f * (float) (i + 1); }
        for (int i = 0; i < N * M; i++) { hS[i]  = 1.5f + 0.1f * (float) i; }
        ggml_backend_tensor_set(W1, hW1.data(), 0, ggml_nbytes(W1));
        ggml_backend_tensor_set(X1, hX1.data(), 0, ggml_nbytes(X1));
        ggml_backend_tensor_set(W2, hW2.data(), 0, ggml_nbytes(W2));
        ggml_backend_tensor_set(X2, hX2.data(), 0, ggml_nbytes(X2));
        ggml_backend_tensor_set(S,  hS.data(),  0, ggml_nbytes(S));

        if (ok) {
            ok = ggml_backend_graph_compute(meta, gf) == GGML_STATUS_SUCCESS;
        }
        if (ok) {
            const std::vector<float> r1 = ref_mul_mat(hW1, hX1, K, N, M);
            const std::vector<float> r2 = ref_mul_mat(hW2, hX2, K, N, M);
            std::vector<float> ref_end(N * M);
            for (int i = 0; i < N * M; i++) { ref_end[i] = r1[i] * hS[i] + r2[i]; }

            std::vector<float> got_end(N * M, 0.0f);
            ggml_backend_tensor_get(T_end, got_end.data(), 0, ggml_nbytes(T_end));
            if (!approx_eq(got_end, ref_end)) {
                printf("  %s: T_end mismatch (got[0]=%f ref[0]=%f)\n", r.name.c_str(), got_end[0], ref_end[0]);
                ok = false;
            }

            // Confirm AllReduce really WAS delayed past T_mm (device 0 != device 1, sum == r1)
            ggml_backend_t sb0 = nullptr, sb1 = nullptr;
            const ggml_tensor * st0 = nullptr, * st1 = nullptr;
            if (ok && ggml_backend_meta_split_reader(meta, T_mm, 0, &sb0, &st0) &&
                    ggml_backend_meta_split_reader(meta, T_mm, 1, &sb1, &st1)) {
                std::vector<float> d0(N * M), d1(N * M), dsum(N * M);
                ggml_backend_tensor_get(st0, d0.data(), 0, ggml_nbytes(st0));
                ggml_backend_tensor_get(st1, d1.data(), 0, ggml_nbytes(st1));
                for (int i = 0; i < N * M; i++) { dsum[i] = d0[i] + d1[i]; }
                if (approx_eq(d0, d1) || !approx_eq(dsum, r1)) {
                    printf("  %s: expected T_mm to stay delayed/unreduced across devices\n", r.name.c_str());
                    ok = false;
                }
            } else {
                ok = false;
            }

            // Every unreduced delayed intermediate (and its view) MUST abort on split_plan
            for (const char * probe : { "delayed-T_mm", "delayed-T_mul", "delayed-T_other", "delayed-V_mm" }) {
                if (ok && !expect_abort_probe(self_exe, probe)) {
                    printf("  %s: expected abort on %s\n", r.name.c_str(), probe);
                    ok = false;
                }
            }
        }
        r.ok = ok;
        printf("  %-32s  %s\n", r.name.c_str(), r.ok ? "PASS" : "FAIL");
        results.push_back(r);

        for (const char * k : { "dp_W1", "dp_X1", "dp_W2", "dp_X2", "dp_S" }) { g_specs.erase(k); }
        buf_g.reset();
        buf_w.reset();
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        ggml_backend_free(meta);
    }

    // 3. Delayed-PARTIAL with GGML_TENSOR_FLAG_OUTPUT on intermediate: must NOT delay past OUTPUT,
    //    so both intermediate and final tensors read exact full sums.
    {
        case_result r;
        r.name = "delayed-partial-output-2d";
        ggml_backend_t meta = make_meta_2cpu();
        const int K = 8, N = 4, M = 2;
        ggml_backend_meta_split_state ss_a0, ss_mir;
        spec_axis(ss_a0, GGML_BACKEND_SPLIT_AXIS_0);
        spec_set(ss_a0, 2, 0, 0, K / 2);
        spec_set(ss_a0, 2, 0, 1, K / 2);
        spec_axis(ss_mir, GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        g_specs["do_W1"].ss = ss_a0;
        g_specs["do_X1"].ss = ss_a0;
        g_specs["do_W2"].ss = ss_a0;
        g_specs["do_X2"].ss = ss_a0;
        g_specs["do_S"].ss  = ss_mir;

        ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_w = ggml_init(p);
        ggml_context * ctx_g = ggml_init(p);
        ggml_tensor * W1 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, N); ggml_set_name(W1, "do_W1");
        ggml_tensor * X1 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, M); ggml_set_name(X1, "do_X1");
        ggml_tensor * W2 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, N); ggml_set_name(W2, "do_W2");
        ggml_tensor * X2 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, M); ggml_set_name(X2, "do_X2");
        ggml_tensor * S  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N, M); ggml_set_name(S,  "do_S");

        ggml_tensor * T_mm    = ggml_mul_mat(ctx_g, W1, X1);       ggml_set_name(T_mm,    "do_T_mm");
        ggml_set_output(T_mm);
        ggml_tensor * T_mul   = ggml_mul(ctx_g, T_mm, S);          ggml_set_name(T_mul,   "do_T_mul");
        ggml_set_output(T_mul);
        ggml_tensor * T_other = ggml_mul_mat(ctx_g, W2, X2);       ggml_set_name(T_other, "do_T_other");
        ggml_set_output(T_other);
        ggml_tensor * T_end   = ggml_add(ctx_g, T_mul, T_other);   ggml_set_name(T_end,   "do_T_end");

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, T_end);

        ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors(ctx_w, meta));
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(meta));
        bool ok = ggml_gallocr_alloc_graph(galloc, gf);

        std::vector<float> hW1(K * N), hX1(K * M), hW2(K * N), hX2(K * M), hS(N * M);
        for (int i = 0; i < K * N; i++) { hW1[i] = 0.2f * (float) (i + 1); hW2[i] = 0.3f * (float) (i + 3); }
        for (int i = 0; i < K * M; i++) { hX1[i] = 0.4f * (float) (i + 2); hX2[i] = 0.5f * (float) (i + 1); }
        for (int i = 0; i < N * M; i++) { hS[i]  = 1.5f + 0.1f * (float) i; }
        ggml_backend_tensor_set(W1, hW1.data(), 0, ggml_nbytes(W1));
        ggml_backend_tensor_set(X1, hX1.data(), 0, ggml_nbytes(X1));
        ggml_backend_tensor_set(W2, hW2.data(), 0, ggml_nbytes(W2));
        ggml_backend_tensor_set(X2, hX2.data(), 0, ggml_nbytes(X2));
        ggml_backend_tensor_set(S,  hS.data(),  0, ggml_nbytes(S));

        if (ok) {
            ok = ggml_backend_graph_compute(meta, gf) == GGML_STATUS_SUCCESS;
        }
        if (ok) {
            const std::vector<float> r1 = ref_mul_mat(hW1, hX1, K, N, M);
            const std::vector<float> r2 = ref_mul_mat(hW2, hX2, K, N, M);
            std::vector<float> r_mul(N * M), r_end(N * M);
            for (int i = 0; i < N * M; i++) { r_mul[i] = r1[i] * hS[i]; r_end[i] = r_mul[i] + r2[i]; }

            std::vector<float> g_mm(N * M), g_mul(N * M), g_other(N * M), g_end(N * M);
            ggml_backend_tensor_get(T_mm,    g_mm.data(),    0, ggml_nbytes(T_mm));
            ggml_backend_tensor_get(T_mul,   g_mul.data(),   0, ggml_nbytes(T_mul));
            ggml_backend_tensor_get(T_other, g_other.data(), 0, ggml_nbytes(T_other));
            ggml_backend_tensor_get(T_end,   g_end.data(),   0, ggml_nbytes(T_end));
            if (!approx_eq(g_mm, r1) || !approx_eq(g_mul, r_mul) || !approx_eq(g_other, r2) || !approx_eq(g_end, r_end)) {
                printf("  %s: OUTPUT intermediate mismatch\n", r.name.c_str());
                ok = false;
            }
        }
        r.ok = ok;
        printf("  %-32s  %s\n", r.name.c_str(), r.ok ? "PASS" : "FAIL");
        results.push_back(r);

        for (const char * k : { "do_W1", "do_X1", "do_W2", "do_X2", "do_S" }) { g_specs.erase(k); }
        ggml_gallocr_free(galloc);
        buf_w.reset();
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        ggml_backend_free(meta);
    }

    // 4. Multi-use PARTIAL before MIRRORED MUL: absorb_muls() must NOT delay past n_used > 1
    {
        case_result r;
        r.name = "delayed-partial-multiuse-2d";
        ggml_backend_t meta = make_meta_2cpu();
        const int K = 8, N = 4, M = 2;
        ggml_backend_meta_split_state ss_a0, ss_mir;
        spec_axis(ss_a0, GGML_BACKEND_SPLIT_AXIS_0);
        spec_set(ss_a0, 2, 0, 0, K / 2);
        spec_set(ss_a0, 2, 0, 1, K / 2);
        spec_axis(ss_mir, GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        g_specs["mu_W"].ss = ss_a0;
        g_specs["mu_X"].ss = ss_a0;
        g_specs["mu_S"].ss = ss_mir;
        g_specs["mu_B"].ss = ss_mir;

        ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_w = ggml_init(p);
        ggml_context * ctx_g = ggml_init(p);
        ggml_tensor * W = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, N); ggml_set_name(W, "mu_W");
        ggml_tensor * X = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, M); ggml_set_name(X, "mu_X");
        ggml_tensor * S = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N, M); ggml_set_name(S, "mu_S");
        ggml_tensor * B = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N, M); ggml_set_name(B, "mu_B");

        ggml_tensor * T_mm  = ggml_mul_mat(ctx_g, W, X);      ggml_set_name(T_mm,  "mu_T_mm");
        ggml_tensor * T_mul = ggml_mul(ctx_g, T_mm, S);       ggml_set_name(T_mul, "mu_T_mul");
        ggml_tensor * T_alt = ggml_add(ctx_g, T_mm, B);       ggml_set_name(T_alt, "mu_T_alt");
        ggml_tensor * T_out = ggml_add(ctx_g, T_mul, T_alt);  ggml_set_name(T_out, "mu_T_out");

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, T_out);

        ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors(ctx_w, meta));
        ggml_backend_buffer_ptr buf_g(alloc_compute_ctx(ctx_g, meta));
        bool ok = buf_w != nullptr && buf_g != nullptr;

        std::vector<float> hW(K * N), hX(K * M), hS(N * M), hB(N * M);
        for (int i = 0; i < K * N; i++) { hW[i] = 0.25f * (float) (i + 1); }
        for (int i = 0; i < K * M; i++) { hX[i] = 0.35f * (float) (i + 2); }
        for (int i = 0; i < N * M; i++) { hS[i] = 2.0f; hB[i] = 0.5f * (float) i; }
        ggml_backend_tensor_set(W, hW.data(), 0, ggml_nbytes(W));
        ggml_backend_tensor_set(X, hX.data(), 0, ggml_nbytes(X));
        ggml_backend_tensor_set(S, hS.data(), 0, ggml_nbytes(S));
        ggml_backend_tensor_set(B, hB.data(), 0, ggml_nbytes(B));

        if (ok) {
            ok = ggml_backend_graph_compute(meta, gf) == GGML_STATUS_SUCCESS;
        }
        if (ok) {
            const std::vector<float> r_mm = ref_mul_mat(hW, hX, K, N, M);
            std::vector<float> r_alt(N * M), r_out(N * M);
            for (int i = 0; i < N * M; i++) { r_alt[i] = r_mm[i] + hB[i]; r_out[i] = r_mm[i] * hS[i] + r_alt[i]; }

            std::vector<float> g_mm(N * M), g_alt(N * M), g_out(N * M);
            ggml_backend_tensor_get(T_mm,  g_mm.data(),  0, ggml_nbytes(T_mm));
            ggml_backend_tensor_get(T_alt, g_alt.data(), 0, ggml_nbytes(T_alt));
            ggml_backend_tensor_get(T_out, g_out.data(), 0, ggml_nbytes(T_out));
            if (!approx_eq(g_mm, r_mm) || !approx_eq(g_alt, r_alt) || !approx_eq(g_out, r_out)) {
                printf("  %s: multi-use partial mismatch\n", r.name.c_str());
                ok = false;
            }
        }
        r.ok = ok;
        printf("  %-32s  %s\n", r.name.c_str(), r.ok ? "PASS" : "FAIL");
        results.push_back(r);

        for (const char * k : { "mu_W", "mu_X", "mu_S", "mu_B" }) { g_specs.erase(k); }
        buf_g.reset();
        buf_w.reset();
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        ggml_backend_free(meta);
    }

    // 5. Node-0 GGML_OP_ALL_GATHER (standalone, followed by op, and consecutive node-0 + node-1 gathers)
    {
        case_result r;
        r.name = "node0-all-gather-2d";
        ggml_backend_t meta = make_meta_2cpu();
        const int ne0 = 8, ne1 = 2;
        ggml_backend_meta_split_state ss_a0, ss_mir;
        spec_axis(ss_a0, GGML_BACKEND_SPLIT_AXIS_0);
        spec_set(ss_a0, 2, 0, 0, ne0 / 2);
        spec_set(ss_a0, 2, 0, 1, ne0 / 2);
        spec_axis(ss_mir, GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        g_specs["ag_X"].ss = ss_a0;
        g_specs["ag_B"].ss = ss_mir;

        ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_w = ggml_init(p);
        ggml_context * ctx_g = ggml_init(p);
        ggml_tensor * X  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, ne0, ne1); ggml_set_name(X,  "ag_X");
        ggml_tensor * B  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, ne0, ne1); ggml_set_name(B,  "ag_B");
        ggml_tensor * G0 = ggml_all_gather(ctx_g, X);                          ggml_set_name(G0, "ag_G0");
        ggml_set_output(G0);
        ggml_tensor * G1 = ggml_all_gather(ctx_g, X);                          ggml_set_name(G1, "ag_G1");
        ggml_set_output(G1);
        ggml_tensor * Y  = ggml_add(ctx_g, G0, B);                             ggml_set_name(Y,  "ag_Y");

        // Sub-case A: [0: G0 (ALL_GATHER), 1: Y (ADD)]
        ggml_cgraph * gf_a = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf_a, Y);

        // Sub-case B: [0: G0 (ALL_GATHER)] only
        ggml_cgraph * gf_b = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf_b, G0);

        // Sub-case C: [0: G0 (ALL_GATHER), 1: G1 (ALL_GATHER)] consecutive starting at node 0
        ggml_cgraph * gf_c = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf_c, G0);
        ggml_build_forward_expand(gf_c, G1);

        ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors(ctx_w, meta));
        ggml_backend_buffer_ptr buf_g(alloc_compute_ctx(ctx_g, meta));

        std::vector<float> hX(ne0 * ne1), hB(ne0 * ne1), rY(ne0 * ne1);
        for (int i = 0; i < ne0 * ne1; i++) {
            hX[i] = 10.0f + (float) i;
            hB[i] = 100.0f + 0.5f * (float) i;
            rY[i] = hX[i] + hB[i];
        }
        ggml_backend_tensor_set(X, hX.data(), 0, ggml_nbytes(X));
        ggml_backend_tensor_set(B, hB.data(), 0, ggml_nbytes(B));

        bool ok = buf_w != nullptr && buf_g != nullptr &&
                ggml_graph_node(gf_a, 0) == G0 && ggml_graph_node(gf_b, 0) == G0 &&
                ggml_graph_node(gf_c, 0) == G0 && ggml_graph_node(gf_c, 1) == G1;
        if (ok && ggml_backend_graph_compute(meta, gf_a) != GGML_STATUS_SUCCESS) { ok = false; }
        if (ok) {
            std::vector<float> gG0(ne0 * ne1), gY(ne0 * ne1);
            ggml_backend_tensor_get(G0, gG0.data(), 0, ggml_nbytes(G0));
            ggml_backend_tensor_get(Y,  gY.data(),  0, ggml_nbytes(Y));
            if (!approx_eq(gG0, hX) || !approx_eq(gY, rY)) {
                printf("  %s: sub-case A ([ALL_GATHER, ADD]) mismatch\n", r.name.c_str());
                ok = false;
            }
            for (size_t d = 0; d < 2 && ok; d++) {
                ggml_backend_t sb = nullptr;
                const ggml_tensor * st = nullptr;
                ok = ggml_backend_meta_split_reader(meta, G0, d, &sb, &st) && st != nullptr;
                if (ok) {
                    std::vector<float> dev_g(ne0 * ne1);
                    ggml_backend_tensor_get(st, dev_g.data(), 0, ggml_nbytes(st));
                    if (!approx_eq(dev_g, hX)) {
                        printf("  %s: device %zu G0 slice mismatch\n", r.name.c_str(), d);
                        ok = false;
                    }
                }
            }
        }
        if (ok) {
            ggml_backend_buffer_clear(buf_g.get(), 0);
            if (ggml_backend_graph_compute(meta, gf_b) != GGML_STATUS_SUCCESS) { ok = false; }
        }
        if (ok) {
            std::vector<float> gG0(ne0 * ne1);
            ggml_backend_tensor_get(G0, gG0.data(), 0, ggml_nbytes(G0));
            if (!approx_eq(gG0, hX)) {
                printf("  %s: sub-case B ([ALL_GATHER]) mismatch\n", r.name.c_str());
                ok = false;
            }
        }
        if (ok) {
            ggml_backend_buffer_clear(buf_g.get(), 0);
            if (ggml_backend_graph_compute(meta, gf_c) != GGML_STATUS_SUCCESS) { ok = false; }
        }
        if (ok) {
            std::vector<float> gG0(ne0 * ne1), gG1(ne0 * ne1);
            ggml_backend_tensor_get(G0, gG0.data(), 0, ggml_nbytes(G0));
            ggml_backend_tensor_get(G1, gG1.data(), 0, ggml_nbytes(G1));
            if (!approx_eq(gG0, hX) || !approx_eq(gG1, hX)) {
                printf("  %s: sub-case C ([ALL_GATHER, ALL_GATHER]) mismatch\n", r.name.c_str());
                ok = false;
            }
        }
        r.ok = ok;
        printf("  %-32s  %s\n", r.name.c_str(), r.ok ? "PASS" : "FAIL");
        results.push_back(r);

        g_specs.erase("ag_X");
        g_specs.erase("ag_B");
        buf_g.reset();
        buf_w.reset();
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        ggml_backend_free(meta);
    }

    // 6. Non-delayed PARTIAL immediately followed by GGML_OP_ALL_GATHER:
    //    must AllReduce PARTIAL first, mark it REDUCED, then run all_gather cleanly.
    {
        case_result r;
        r.name = "partial-before-all-gather-2d";
        ggml_backend_t meta = make_meta_2cpu();
        const int K = 8, N = 4, M = 2;
        ggml_backend_meta_split_state ss_a0;
        spec_axis(ss_a0, GGML_BACKEND_SPLIT_AXIS_0);
        spec_set(ss_a0, 2, 0, 0, K / 2);
        spec_set(ss_a0, 2, 0, 1, K / 2);
        g_specs["pa_W"].ss = ss_a0;
        g_specs["pa_X"].ss = ss_a0;

        ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_w = ggml_init(p);
        ggml_context * ctx_g = ggml_init(p);
        ggml_tensor * W  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, N); ggml_set_name(W,  "pa_W");
        ggml_tensor * X  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, M); ggml_set_name(X,  "pa_X");
        ggml_tensor * MM = ggml_mul_mat(ctx_g, W, X);                      ggml_set_name(MM, "pa_MM");
        ggml_tensor * G  = ggml_all_gather(ctx_g, MM);                     ggml_set_name(G,  "pa_G");

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, G);

        ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors(ctx_w, meta));
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(meta));
        bool ok = ggml_gallocr_alloc_graph(galloc, gf);

        std::vector<float> hW(K * N), hX(K * M);
        for (int i = 0; i < K * N; i++) { hW[i] = 0.25f * (float) (i + 1); }
        for (int i = 0; i < K * M; i++) { hX[i] = 0.50f * (float) (i + 2); }
        ggml_backend_tensor_set(W, hW.data(), 0, ggml_nbytes(W));
        ggml_backend_tensor_set(X, hX.data(), 0, ggml_nbytes(X));

        if (ok) {
            ok = ggml_backend_graph_compute(meta, gf) == GGML_STATUS_SUCCESS;
        }
        if (ok) {
            const std::vector<float> ref = ref_mul_mat(hW, hX, K, N, M);
            std::vector<float> gMM(N * M), gG(N * M);
            ggml_backend_tensor_get(MM, gMM.data(), 0, ggml_nbytes(MM));
            ggml_backend_tensor_get(G,  gG.data(),  0, ggml_nbytes(G));
            if (!approx_eq(gMM, ref) || !approx_eq(gG, ref)) {
                printf("  %s: partial->all_gather mismatch\n", r.name.c_str());
                ok = false;
            }
        }
        r.ok = ok;
        printf("  %-32s  %s\n", r.name.c_str(), r.ok ? "PASS" : "FAIL");
        results.push_back(r);

        g_specs.erase("pa_W");
        g_specs.erase("pa_X");
        ggml_gallocr_free(galloc);
        buf_w.reset();
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        ggml_backend_free(meta);
    }

    // 7. Scratch views created between graph evals (KV parking, issue #232) must not rotate the
    //    per-generation compute container: the next compute of the SAME graph (a renewed graph uid, or
    //    a graph that is rebuilt from its views on every compute) must still find its nodes' simple
    //    tensors.  Regression for PR #692: a scratch view's init_tensor advanced stc_compute_index,
    //    so a reused graph resolved its nodes in the wrong container and aborted at
    //    GGML_ASSERT(bcj.nodes[i]).
    {
        case_result r;
        r.name = "scratch-view-keeps-graph-views";
        ggml_backend_t meta = make_meta_2cpu();
        ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_in  = ggml_init(p);
        ggml_context * ctx_g   = ggml_init(p);
        ggml_context * ctx_tmp = ggml_init(p);
        ggml_tensor * X = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 8, 4); ggml_set_name(X, "sv_X");
        ggml_tensor * B = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 8, 4); ggml_set_name(B, "sv_B");
        ggml_tensor * Y = ggml_add(ctx_g, X, B);                           ggml_set_name(Y, "sv_Y");
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, Y);

        ggml_backend_buffer_ptr buf_in(ggml_backend_alloc_ctx_tensors(ctx_in, meta));
        ggml_backend_buffer_ptr buf_g(alloc_compute_ctx(ctx_g, meta));
        bool ok = buf_in != nullptr && buf_g != nullptr;
        if (ok) {
            std::vector<float> hX(32), hB(32);
            for (int i = 0; i < 32; i++) { hX[i] = (float) i; hB[i] = 0.5f * (float) i; }
            ggml_backend_tensor_set(X, hX.data(), 0, ggml_nbytes(X));
            ggml_backend_tensor_set(B, hB.data(), 0, ggml_nbytes(B));
            ok = ggml_backend_graph_compute(meta, gf) == GGML_STATUS_SUCCESS;
        }
        if (ok) {
            // an external scratch view of a tensor in the graph's compute buffer (what park_move creates)
            ggml_tensor * v = ggml_view_2d(ctx_tmp, Y, Y->ne[0], 1, Y->nb[1], 0);
            ggml_backend_meta_set_scratch_views(true);
            ok = ggml_backend_view_init(v) == GGML_STATUS_SUCCESS;
            ggml_backend_meta_reset_scratch_views(Y->buffer);
            ggml_backend_meta_set_scratch_views(false);
        }
        if (ok) {
            // the same graph computed again (uid renewed by the scheduler, or uid 0): must resolve its
            // views in the container they were registered in
            ok = ggml_backend_graph_compute(meta, gf) == GGML_STATUS_SUCCESS;
        }
        if (ok) {
            std::vector<float> got(32);
            ggml_backend_tensor_get(Y, got.data(), 0, ggml_nbytes(Y));
            for (int i = 0; i < 32; i++) {
                if (std::fabs(got[i] - 1.5f * (float) i) > 1e-4f) {
                    ok = false;
                    break;
                }
            }
        }
        r.ok = ok;
        printf("  %-32s  %s\n", r.name.c_str(), r.ok ? "PASS" : "FAIL");
        results.push_back(r);
        buf_g.reset();
        buf_in.reset();
        ggml_free(ctx_tmp);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
        ggml_backend_free(meta);
    }

    size_t n_ok = 0;
    for (const auto & r : results) {
        n_ok += r.ok ? 1 : 0;
    }
    printf("\n%zu/%zu cases PASSED\n", n_ok, results.size());
    return n_ok == results.size() ? 0 : 1;
}

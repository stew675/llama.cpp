// tests/test-backend-meta-plan.cpp
//
// The split plan of a meta (tensor-split) buffer: ggml_backend_buffer_get_tensor_split_plan() must describe EXACTLY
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
//     misses bytes loses them silently, and a piece that overlaps one writes it twice -- both are a torn state);
//   * every piece's source run lies inside the READING device's own slice (so a copy never reads another device's
//     memory, which is the whole point of naming the device);
//   * applying the plan BY HAND against the real per-device slices produces the bytes the buffer's own read
//     produces.  The slices are filled with a DEVICE-DEPENDENT pattern, so a wrong device, offset or pitch differs;
//
//   It runs on CPU-only meta devices, so it needs no GPU and no model: the geometry is the subject, not the hardware.
//
// Build/run: llama_build_and_test(test-backend-meta-plan.cpp LINK ggml)

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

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
    bool   write_ok = true;     // the buffer's own WRITE agrees with the same plan, roles swapped
};

static uint8_t pattern(size_t dev, size_t off) {
    return (uint8_t) ((dev*97u + off*13u + 7u) & 0xffu);
}

// run one case: allocate `t`, ask for a window, and compare the plan against the buffer's own read
// `write_only`: the window is one a READ cannot ask for (a mid-row window of a FUSED tensor has always asserted --
// the plan, like the getter it replaced, requires a row-aligned window for that shape), so the case drives the WRITE
// direction alone.  That is where the fused tail zero-fill lives, and it is the only shape that reaches it.
    case_result r;
    r.name = name;

    // a meta device over `ndev` CPU devices (the same device registered N times is enough: each simple buffer is a
    // separate allocation, which is what the per-device pattern needs)
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        printf("  %s: no CPU device\n", name);
        return r;
    }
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
        std::vector<uint8_t> pat(ggml_nbytes(st));
    if (!fits_window) {
        g_specs.erase(name);
        ggml_free(ctx);
        return r;
    }

    // the buffer's own read of the same window: the reference the plan must reproduce
    std::vector<ggml_backend_split_piece> pcs;
    if (!write_only) {
            printf("  %s: no plan\n", name);
            g_specs.erase(name);
            ggml_free(ctx);
            return r;
        pcs.resize(n);
            printf("  %s: plan count changed between calls (%zu -> %zu)\n", name, n, cap);
            g_specs.erase(name);
            ggml_free(ctx);
            return r;
    }

    // apply the plan by hand, and check the source runs stay inside the reading device's own slice
    bool src_ok = true;
        n_mirrored += p.mirrored ? 1 : 0;
            src_ok = false;
            break;
        if (p.src_off + extent_t > ggml_nbytes(st) || p.dst_off + extent_d > size) {
            src_ok = false;
            break;
        }
        for (size_t k = 0; k < p.n_rows; k++) {
            const uint8_t * src = (const uint8_t *) st->data + p.src_off + k*p.src_pitch;
            uint8_t * dst = got.data() + p.dst_off + k*p.dst_pitch;
            for (size_t b = 0; b < p.size; b++) {
                cover[p.dst_off + k*p.dst_pitch + b]++;
            }
        }
        r.n_rows += p.n_rows;
        for (size_t k = 0; k < size; k++) {
            blob[k] = (uint8_t) ((k*31u + 0xB0u) & 0xffu);
        }
        // the expected content of every slice after the write: the slices as they are, scattered by the plan
            if (pc.device < 0 || pc.device >= ndev) { r.write_ok = false; break; }
            // a MIRRORED run is replicated: the write must reach EVERY device, the read names one
                    const uint8_t * src = blob.data() + pc.dst_off + k*pc.dst_pitch;
                    uint8_t * dst = want[j].data() + pc.src_off + k*pc.src_pitch;
            // ROW BY ROW, exactly as set_tensor decomposes a ragged window: one one-row plan per touched row, clipped
            // to the caller's byte range, and the LAST touched row additionally gets the fused tail zero guard -- the
            // one path in this file that writes bytes the caller did not ask for.
            const bool   fused      = ss.n_segments != 1 || ss.nr[0] != 1;
                if (!ggml_backend_buffer_get_tensor_split_plan(buf.get(), t, row*row_stride, row_stride, nullptr, &rn) || rn == 0) {
                    r.write_ok = false;
                    break;
                }
                std::vector<ggml_backend_split_piece> rpcs(rn);
                if (!ggml_backend_buffer_get_tensor_split_plan(buf.get(), t, row*row_stride, row_stride, rpcs.data(), &rcap)) {
                    r.write_ok = false;
                    break;
                }
                r.n_pieces += rn;
                    if (pc.device < 0 || pc.device >= ndev) { r.write_ok = false; break; }
                    if (hi > lo) {
                        memcpy(want[(size_t) pc.device].data() + pc.src_off + (lo - pc.dst_off),
                               blob.data() + (row*row_stride + lo - offset), hi - lo);
                    }
        for (int j = 0; j < ndev; j++) {
            std::vector<uint8_t> got_j(ggml_nbytes(st), 0);
            ggml_backend_tensor_get(st, got_j.data(), 0, ggml_nbytes(st));
            if (memcmp(got_j.data(), want[(size_t) j].data(), got_j.size()) != 0) {
                r.write_ok = false;
                    d++;
                break;
            }
        }
        // put the read pattern back: the caller may reuse the buffer (and `mirrored` slices must agree again)
            std::vector<uint8_t> pat(ggml_nbytes(st));
        covered += cover[b] == 1 ? 1 : 0;
        over    += cover[b] >  1 ? 1 : 0;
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

    // NOTE: on a box where ggml-cpu is the only registered backend this is enough; the plan and the getter both run
    // entirely on the CPU path (a buffer with no 2-D iface falls back to one 1-D copy per row).
    ggml_backend_load_all();

    std::vector<case_result> results;

    for (int ndev : {2, 3}) {
        // ---- column split (axis 0), one segment, single repeat: the shape a KV cache takes
            const int64_t ne0 = 512*ndev;
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_0);
            char name[64];
            snprintf(name, sizeof(name), "axis0-rows-whole-%dd", ndev);
            snprintf(name, sizeof(name), "axis0-rows-subwindow-%dd", ndev);
            const int64_t seg0 = 128*ndev;
            const int64_t seg1 =  64*ndev;
            const int64_t ne0  = (seg0 + seg1*2) * ndev;
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_0);
            ss.nr[0] = 1;
            ss.nr[1] = 2;
            char name[64];
            snprintf(name, sizeof(name), "axis0-segments-whole-%dd", ndev);
            snprintf(name, sizeof(name), "axis0-segments-subwindow-%dd", ndev);
            snprintf(name, sizeof(name), "axis0-segments-midrow-%dd", ndev);
            const int64_t ne0 = 256, ne1 = 24*ndev;
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_1);
            char name[64];
            snprintf(name, sizeof(name), "axis1-whole-%dd", ndev);
            snprintf(name, sizeof(name), "axis1-subwindow-%dd", ndev);
            const int64_t ne0 = 128;
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_1);
            ss.nr[0] = 1;
            ss.nr[1] = 2;
            const int64_t ne1 = (int64_t) (8 + 4*2) * ndev;
            char name[64];
            snprintf(name, sizeof(name), "axis1-segments-whole-%dd", ndev);
            const int64_t ne0 = 64, ne1 = 8, ne2 = 4*ndev;
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_2);
            char name[64];
            snprintf(name, sizeof(name), "axis2-whole-%dd", ndev);
            const int64_t ne0 = 512*ndev;   // a multiple of Q8_0's 32-value block per device
            ggml_backend_meta_split_state ss;
            spec_axis(ss, GGML_BACKEND_SPLIT_AXIS_0);
            char name[64];
            snprintf(name, sizeof(name), "axis0-q8_0-whole-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_Q8_0, {ne0, 8}, ss, 0,
                        ggml_row_size(GGML_TYPE_Q8_0, ne0) * 8));
            snprintf(name, sizeof(name), "axis0-q8_0-subwindow-%dd", ndev);
            results.push_back(run_case(name, ndev, GGML_TYPE_Q8_0, {ne0, 8}, ss,
                        2*ggml_row_size(GGML_TYPE_Q8_0, ne0), 4*ggml_row_size(GGML_TYPE_Q8_0, ne0)));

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

    for (const auto & r : results) {
        n_ok += r.ok ? 1 : 0;
    }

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

int main() {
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

    size_t n_ok = 0;
    for (const auto & r : results) {
        n_ok += r.ok ? 1 : 0;
    }
    printf("\n%zu/%zu cases PASSED\n", n_ok, results.size());
    return n_ok == results.size() ? 0 : 1;
}

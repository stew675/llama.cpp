// Standalone host unit test for RDNA4 GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN admission & block partitioning.
// Compiles cleanly with:
//   MSVC:  cl /std:c++17 /W4 /WX /EHsc tests/test-router-shexp-plan.cpp
//   Clang: clang++ -std=c++17 -Wall -Wextra -Werror tests/test-router-shexp-plan.cpp -o test-router-shexp-plan

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t kWarpSize            = 32;
constexpr uint32_t kTopkMoeRowsPerBlock = 8;

enum class DownType {
    Q8_0,
    Q5_0,
    IQ4_NL,
    Q4_K,
};

enum class RouterType {
    F32,
    BF16,
    F16,
};

struct AdmissionQuery {
    bool       shexp_down_on;
    bool       shexp_down_ext;
    bool       is_rdna4;
    DownType   down_type;
    RouterType router_type;
    int        n_tokens;
    int        n_experts;
    bool       reads_down;
    bool       overlap;
};

struct BlockPlan {
    uint32_t blk_off;         // [0, blk_off) run router + topk
    uint32_t down_blocks;     // logical down blocks (standalone grid.x)
    uint32_t grid_down;       // physical down blocks in co-launch
    uint32_t total_grid_x;    // combined launch grid.x (including optional stall pad)
    uint32_t co_block_warps;  // always kTopkMoeRowsPerBlock (8 warps = 256 threads)
    bool     pack_warps;      // true when down uses nwarps == 1
};

// Mirrors ggml_cuda_grid_stall_pad on RDNA4 (common-context.cuh)
bool grid_stall_pad_rdna4(uint32_t nblk, uint32_t nthr) {
    if (nblk == 0) {
        return false;
    }
    const uint64_t total_threads = static_cast<uint64_t>(nblk) * static_cast<uint64_t>(nthr);
    if (nblk % 256u != 0u && total_threads % 65536u != 0u) {
        return false;
    }
    const uint64_t nblk_pad = static_cast<uint64_t>(nblk) + 1u;
    if (nblk_pad % 256u == 0u || (nblk_pad * static_cast<uint64_t>(nthr)) % 65536u == 0u) {
        return false;
    }
    return true;
}

// Mirrors the matcher in ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu
bool router_shexp_admit(const AdmissionQuery & q, bool falsify_bug) {
    if (!q.shexp_down_on || !q.is_rdna4) {
        return false;
    }
    const bool ext = falsify_bug ? true : q.shexp_down_ext;
    const bool down_type_ok =
        q.down_type == DownType::Q8_0 ||
        (ext && (q.down_type == DownType::Q5_0 || q.down_type == DownType::IQ4_NL));
    const bool router_type_ok =
        q.router_type == RouterType::F32 ||
        (ext && q.router_type == RouterType::BF16);
    const bool n_tokens_ok = ext
        ? (q.n_tokens >= 1 && q.n_tokens <= 4)
        : (q.n_tokens == 4);
    const bool n_experts_ok = q.n_experts == 512;
    if (!down_type_ok || !router_type_ok || !n_tokens_ok || !n_experts_ok) {
        return false;
    }
    if (!falsify_bug && q.reads_down) {
        return false;
    }
    if (q.overlap) {
        return false;
    }
    return true;
}

// Independent reference oracle for admission
bool expected_admit(const AdmissionQuery & q) {
    if (!q.shexp_down_on || !q.is_rdna4 || q.reads_down || q.overlap) {
        return false;
    }
    if (!q.shexp_down_ext) {
        return q.down_type == DownType::Q8_0 &&
               q.router_type == RouterType::F32 &&
               q.n_tokens == 4 &&
               q.n_experts == 512;
    }
    const bool dt = (q.down_type == DownType::Q8_0 ||
                     q.down_type == DownType::Q5_0 ||
                     q.down_type == DownType::IQ4_NL);
    const bool rt = (q.router_type == RouterType::F32 ||
                     q.router_type == RouterType::BF16);
    const bool nt = (q.n_tokens >= 1 && q.n_tokens <= 4);
    const bool ne = (q.n_experts == 512);
    return dt && rt && nt && ne;
}

// Mirrors ggml_cuda_router_topk_moe_prepare + mul_mat_vec_q_switch_fusion_ksplit
BlockPlan plan_blocks(uint32_t n_experts, uint32_t down_blocks, uint32_t down_nwarps) {
    const uint32_t co_threads = kWarpSize * kTopkMoeRowsPerBlock;
    uint32_t router_grid_x = n_experts;
    if (grid_stall_pad_rdna4(router_grid_x, co_threads)) {
        router_grid_x++;
    }
    const bool pack = (down_nwarps == 1u);
    const uint32_t grid_down = pack
        ? (down_blocks + kTopkMoeRowsPerBlock - 1u) / kTopkMoeRowsPerBlock
        : down_blocks;
    uint32_t total = router_grid_x + grid_down;
    if (grid_stall_pad_rdna4(total, co_threads)) {
        total++;
    }
    return BlockPlan {
        router_grid_x,
        down_blocks,
        grid_down,
        total,
        kTopkMoeRowsPerBlock,
        pack,
    };
}

int run_admission_matrix(bool falsify) {
    const DownType   down_types[]   = { DownType::Q8_0, DownType::Q5_0, DownType::IQ4_NL, DownType::Q4_K };
    const RouterType router_types[] = { RouterType::F32, RouterType::BF16, RouterType::F16 };
    const int        tokens[]       = { 1, 2, 3, 4, 5 };
    const int        experts[]      = { 512, 256, 128 };
    const bool       bools[]        = { false, true };

    int checked = 0;
    int failures = 0;

    for (bool shexp_on : bools) {
        for (bool ext : bools) {
            for (bool rdna4 : bools) {
                for (DownType dt : down_types) {
                    for (RouterType rt : router_types) {
                        for (int T : tokens) {
                            for (int ne : experts) {
                                for (bool reads_down : bools) {
                                    for (bool overlap : bools) {
                                        const AdmissionQuery q {
                                            shexp_on, ext, rdna4, dt, rt, T, ne, reads_down, overlap
                                        };
                                        const bool got = router_shexp_admit(q, falsify);
                                        const bool exp = expected_admit(q);
                                        checked++;
                                        if (got != exp) {
                                            if (failures < 8) {
                                                std::fprintf(stderr,
                                                    "FAIL admission: on=%d ext=%d rdna4=%d dt=%d rt=%d T=%d ne=%d reads_down=%d overlap=%d got=%d exp=%d\n",
                                                    static_cast<int>(shexp_on), static_cast<int>(ext),
                                                    static_cast<int>(rdna4), static_cast<int>(dt),
                                                    static_cast<int>(rt), T, ne,
                                                    static_cast<int>(reads_down), static_cast<int>(overlap),
                                                    static_cast<int>(got), static_cast<int>(exp));
                                            }
                                            failures++;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    std::printf("admission matrix: checked=%d failures=%d\n", checked, failures);
    return failures;
}

int run_block_partition_checks() {
    const uint32_t experts_list[] = { 512u };
    const uint32_t nwarps_list[]  = { 8u, 1u };
    // Representative down_blocks covering multiples of 8, non-multiples of 8, and combined grid-stall triggers
    // (e.g. blk_off=513 + grid_down=255 -> 768 triggers stall pad; blk_off=257 + grid_down=255 -> 512 triggers stall pad)
    const uint32_t down_blocks_list[] = { 1u, 7u, 8u, 9u, 64u, 65u, 255u, 256u, 512u, 513u, 1024u, 2039u, 2040u, 2048u, 2049u };

    int checked = 0;
    int failures = 0;

    for (uint32_t ne : experts_list) {
        for (uint32_t nw : nwarps_list) {
            for (uint32_t db : down_blocks_list) {
                for (int T = 1; T <= 4; ++T) {
                    (void) T;
                    const BlockPlan p = plan_blocks(ne, db, nw);
                    checked++;

                    // Router blocks are strictly [0, blk_off); down blocks start at blk_off
                    if (p.blk_off < ne) {
                        std::fprintf(stderr, "FAIL partition: blk_off %u < n_experts %u\n", p.blk_off, ne);
                        failures++;
                        continue;
                    }
                    if (p.total_grid_x < p.blk_off + p.grid_down) {
                        std::fprintf(stderr, "FAIL partition: total_grid_x %u < blk_off %u + grid_down %u\n",
                                     p.total_grid_x, p.blk_off, p.grid_down);
                        failures++;
                        continue;
                    }
                    if (p.co_block_warps != kTopkMoeRowsPerBlock) {
                        std::fprintf(stderr, "FAIL partition: co_block_warps %u != %u\n",
                                     p.co_block_warps, kTopkMoeRowsPerBlock);
                        failures++;
                        continue;
                    }
                    // Combined grid must never land on a stall multiple
                    if (grid_stall_pad_rdna4(p.total_grid_x, kWarpSize * p.co_block_warps)) {
                        std::fprintf(stderr, "FAIL partition: combined total_grid_x %u still hits stall multiple\n",
                                     p.total_grid_x);
                        failures++;
                        continue;
                    }

                    // Verify exact 1-to-1 coverage of router blocks [0, ne) and logical down blocks [0, db)
                    std::vector<uint32_t> router_hits(ne, 0u);
                    std::vector<uint32_t> down_hits(db, 0u);

                    for (uint32_t bx = 0; bx < p.total_grid_x; ++bx) {
                        if (bx < p.blk_off) {
                            if (bx < ne) {
                                router_hits[bx]++;
                            }
                        } else if (p.pack_warps) {
                            for (uint32_t ty = 0; ty < kTopkMoeRowsPerBlock; ++ty) {
                                const uint32_t logical_blk = (bx - p.blk_off) * kTopkMoeRowsPerBlock + ty;
                                if (logical_blk < p.down_blocks) {
                                    down_hits[logical_blk]++;
                                }
                            }
                        } else {
                            const uint32_t logical_blk = bx - p.blk_off;
                            if (logical_blk < p.down_blocks) {
                                down_hits[logical_blk]++;
                            }
                        }
                    }

                    for (uint32_t e = 0; e < ne; ++e) {
                        if (router_hits[e] != 1u) {
                            std::fprintf(stderr, "FAIL router coverage: ne=%u e=%u hits=%u\n", ne, e, router_hits[e]);
                            failures++;
                            break;
                        }
                    }
                    for (uint32_t b = 0; b < db; ++b) {
                        if (down_hits[b] != 1u) {
                            std::fprintf(stderr, "FAIL down coverage: nw=%u db=%u b=%u hits=%u\n", nw, db, b, down_hits[b]);
                            failures++;
                            break;
                        }
                    }
                }
            }
        }
    }

    std::printf("block partitioning: checked=%d failures=%d\n", checked, failures);
    return failures;
}

} // namespace

int main(int argc, char ** argv) {
    bool falsify = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--falsify") == 0) {
            falsify = true;
        }
    }

    int failures = 0;
    failures += run_admission_matrix(falsify);
    failures += run_block_partition_checks();

    if (failures != 0) {
        std::fprintf(stderr, "test-router-shexp-plan: FAILED (%d failures, falsify=%d)\n",
                     failures, static_cast<int>(falsify));
        return 1;
    }
    std::printf("test-router-shexp-plan: PASS\n");
    return 0;
}

// tests/kernels/peelsp24_test.cu - CPU exact-peeling / metadata / MMA-layout tests and GPU parity + microbench.
//
// Usage:
//   peelsp24_test --cpu-only   # runs CPU-only exact peeling, ReLU^2 packing, and m16n8k32 metadata/layout tests
//   peelsp24_test              # runs CPU tests + GPU parity vs dense reference + ReLU^2 75%-sparse microbench
#include "basalt/kernels/peelsp24.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using basalt::kernels::peelsp24::Dtype;
using basalt::kernels::peelsp24::Mode;
using basalt::kernels::peelsp24::Peel24Group;
using basalt::kernels::peelsp24::is_valid_ordered_meta;
using basalt::kernels::peelsp24::peel_24_exact;
using basalt::kernels::peelsp24::unpack_24_group;

uint16_t f32_to_f16_bits(float v) {
    constexpr float kFp16Max = 65504.0f;
    const float clamped = std::isnan(v) ? v : std::min(std::max(v, -kFp16Max), kFp16Max);
    __half h = __float2half_rn(clamped);
    uint16_t b = 0;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

float f16_bits_to_f32(uint16_t b) {
    __half h;
    std::memcpy(&h, &b, sizeof(h));
    return __half2float(h);
}

uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16 bf = __float2bfloat16_rn(v);
    uint16_t b = 0;
    std::memcpy(&b, &bf, sizeof(b));
    return b;
}

float bf16_bits_to_f32(uint16_t b) {
    __nv_bfloat16 bf;
    std::memcpy(&bf, &b, sizeof(bf));
    return __bfloat162float(bf);
}

float dtype_to_f32(Dtype dt, uint16_t b) {
    return (dt == Dtype::BF16) ? bf16_bits_to_f32(b) : f16_bits_to_f32(b);
}

uint16_t f32_to_dtype(Dtype dt, float v) {
    return (dt == Dtype::BF16) ? f32_to_bf16_bits(v) : f32_to_f16_bits(v);
}

uint16_t cpu_relu2_bits(Dtype dt, uint16_t bits) {
    const uint16_t exp_mask = (dt == Dtype::BF16) ? 0x7F80u : 0x7C00u;
    if ((bits & 0x7FFFu) > exp_mask) return bits;
    if ((bits & 0x8000u) != 0u || (bits & 0x7FFFu) == 0u) return 0u;
    const float v = dtype_to_f32(dt, bits);
    return f32_to_dtype(dt, v * v);
}

bool check_peel_group(const uint16_t in[4], const char* tag) {
    const Peel24Group g = peel_24_exact(in[0], in[1], in[2], in[3]);
    if (!is_valid_ordered_meta(g.meta_hi) || !is_valid_ordered_meta(g.meta_lo)) {
        std::fprintf(stderr, "FAIL [%s]: invalid ordered meta hi=0x%x lo=0x%x\n", tag, g.meta_hi, g.meta_lo);
        return false;
    }

    const uint32_t i0 = g.meta_hi & 3u;
    const uint32_t i1 = (g.meta_hi >> 2u) & 3u;
    const uint32_t j0 = g.meta_lo & 3u;
    const uint32_t j1 = (g.meta_lo >> 2u) & 3u;
    const uint32_t mask_hi = (1u << i0) | (1u << i1);
    const uint32_t mask_lo = (1u << j0) | (1u << j1);
    if ((mask_hi | mask_lo) != 0xFu || (mask_hi & mask_lo) != 0u) {
        std::fprintf(stderr, "FAIL [%s]: meta_hi=0x%x and meta_lo=0x%x do not partition {0..3}\n",
                     tag, g.meta_hi, g.meta_lo);
        return false;
    }

    uint16_t rec_hi[4];
    uint16_t rec_lo[4];
    unpack_24_group(g.hi[0], g.hi[1], g.meta_hi, rec_hi);
    unpack_24_group(g.lo[0], g.lo[1], g.meta_lo, rec_lo);

    int nz_count = 0;
    for (int t = 0; t < 4; ++t) {
        if ((in[t] & 0x7FFFu) != 0u) ++nz_count;
        const bool in_hi = (mask_hi & (1u << t)) != 0u;
        const uint16_t expected_hi = in_hi ? in[t] : 0u;
        const uint16_t expected_lo = in_hi ? 0u : in[t];
        if (rec_hi[t] != expected_hi || rec_lo[t] != expected_lo) {
            std::fprintf(stderr, "FAIL [%s]: bit-exact mismatch at lane %d\n", tag, t);
            return false;
        }
        // Top-2 magnitude invariant: every hi magnitude >= every lo magnitude.
        const uint16_t min_hi_mag = std::min(static_cast<uint16_t>(g.hi[0] & 0x7FFFu),
                                             static_cast<uint16_t>(g.hi[1] & 0x7FFFu));
        const uint16_t max_lo_mag = std::max(static_cast<uint16_t>(g.lo[0] & 0x7FFFu),
                                             static_cast<uint16_t>(g.lo[1] & 0x7FFFu));
        if (min_hi_mag < max_lo_mag) {
            std::fprintf(stderr, "FAIL [%s]: top-2 magnitude violated (min_hi=0x%x < max_lo=0x%x)\n",
                         tag, min_hi_mag, max_lo_mag);
            return false;
        }
    }

    const uint8_t expected_has_lo = (nz_count > 2) ? 1u : 0u;
    if (g.has_lo != expected_has_lo) {
        std::fprintf(stderr, "FAIL [%s]: has_lo=%u expected=%u (nz=%d)\n",
                     tag, g.has_lo, expected_has_lo, nz_count);
        return false;
    }
    return true;
}

void cpu_peel_pack(Dtype dt,
                   const std::vector<uint16_t>& a_dense,
                   std::vector<uint16_t>& a_hi,
                   std::vector<uint16_t>& a_lo,
                   std::vector<uint32_t>& e_hi,
                   std::vector<uint32_t>& e_lo,
                   std::vector<uint8_t>& tile_has_lo,
                   int m,
                   int k,
                   bool apply_relu2) {
    const int num_kb = k / 32;
    const int half_k = k / 2;
    const int m_tiles = (m + 15) / 16;
    a_hi.assign(static_cast<size_t>(m) * half_k, 0u);
    a_lo.assign(static_cast<size_t>(m) * half_k, 0u);
    e_hi.assign(static_cast<size_t>(m) * num_kb, 0u);
    e_lo.assign(static_cast<size_t>(m) * num_kb, 0u);
    tile_has_lo.assign(static_cast<size_t>(m_tiles) * num_kb, 0u);

    for (int r = 0; r < m; ++r) {
        const int mt = r / 16;
        for (int kb = 0; kb < num_kb; ++kb) {
            uint32_t eh = 0u;
            uint32_t el = 0u;
            for (int g = 0; g < 8; ++g) {
                const size_t base = static_cast<size_t>(r) * k + kb * 32 + g * 4;
                uint16_t v0 = a_dense[base + 0];
                uint16_t v1 = a_dense[base + 1];
                uint16_t v2 = a_dense[base + 2];
                uint16_t v3 = a_dense[base + 3];
                if (apply_relu2) {
                    v0 = cpu_relu2_bits(dt, v0);
                    v1 = cpu_relu2_bits(dt, v1);
                    v2 = cpu_relu2_bits(dt, v2);
                    v3 = cpu_relu2_bits(dt, v3);
                }
                const Peel24Group grp = peel_24_exact(v0, v1, v2, v3);
                const size_t cbase = static_cast<size_t>(r) * half_k + kb * 16 + g * 2;
                a_hi[cbase + 0] = grp.hi[0];
                a_hi[cbase + 1] = grp.hi[1];
                a_lo[cbase + 0] = grp.lo[0];
                a_lo[cbase + 1] = grp.lo[1];
                eh |= static_cast<uint32_t>(grp.meta_hi) << (g * 4);
                el |= static_cast<uint32_t>(grp.meta_lo) << (g * 4);
                if (grp.has_lo) {
                    tile_has_lo[static_cast<size_t>(mt) * num_kb + kb] = 1u;
                }
            }
            e_hi[static_cast<size_t>(r) * num_kb + kb] = eh;
            e_lo[static_cast<size_t>(r) * num_kb + kb] = el;
        }
    }
}

void cpu_dense_gemm_fp64(Dtype dt,
                         const std::vector<uint16_t>& a_dense,
                         const std::vector<uint16_t>& w_dense,
                         std::vector<float>& y_out,
                         int m,
                         int n,
                         int k,
                         bool apply_relu2) {
    y_out.assign(static_cast<size_t>(m) * n, 0.0f);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            double acc = 0.0;
            for (int kk = 0; kk < k; ++kk) {
                uint16_t ab = a_dense[static_cast<size_t>(r) * k + kk];
                if (apply_relu2) ab = cpu_relu2_bits(dt, ab);
                const double av = static_cast<double>(dtype_to_f32(dt, ab));
                const double wv = static_cast<double>(dtype_to_f32(dt, w_dense[static_cast<size_t>(c) * k + kk]));
                acc += av * wv;
            }
            y_out[static_cast<size_t>(r) * n + c] = static_cast<float>(acc);
        }
    }
}

// Software verifier of the exact PTX mma.sp::ordered_metadata.sync.aligned.m16n8k32 warp fragment & metadata mapping.
void cpu_sim_mma_sp_m16n8k32(Dtype dt,
                             const uint16_t* a_comp_16x16,
                             const uint32_t* e_rows_16,
                             const uint16_t* w_8x32,
                             float c_16x8[16][8]) {
    // Replicate exact lane fragment construction of peelsp24.cu.
    uint32_t a_reg[32][4];
    uint32_t b_reg[32][4];
    uint32_t e_reg[32];

    for (int lane = 0; lane < 32; ++lane) {
        const int gid = lane >> 2;
        const int lid = lane & 3;
        auto pack2 = [](uint16_t lo, uint16_t hi) {
            return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
        };
        a_reg[lane][0] = pack2(a_comp_16x16[gid * 16 + lid * 2], a_comp_16x16[gid * 16 + lid * 2 + 1]);
        a_reg[lane][1] = pack2(a_comp_16x16[(gid + 8) * 16 + lid * 2], a_comp_16x16[(gid + 8) * 16 + lid * 2 + 1]);
        a_reg[lane][2] = pack2(a_comp_16x16[gid * 16 + 8 + lid * 2], a_comp_16x16[gid * 16 + 8 + lid * 2 + 1]);
        a_reg[lane][3] =
            pack2(a_comp_16x16[(gid + 8) * 16 + 8 + lid * 2], a_comp_16x16[(gid + 8) * 16 + 8 + lid * 2 + 1]);

        b_reg[lane][0] = pack2(w_8x32[gid * 32 + lid * 2], w_8x32[gid * 32 + lid * 2 + 1]);
        b_reg[lane][1] = pack2(w_8x32[gid * 32 + 8 + lid * 2], w_8x32[gid * 32 + 8 + lid * 2 + 1]);
        b_reg[lane][2] = pack2(w_8x32[gid * 32 + 16 + lid * 2], w_8x32[gid * 32 + 16 + lid * 2 + 1]);
        b_reg[lane][3] = pack2(w_8x32[gid * 32 + 24 + lid * 2], w_8x32[gid * 32 + 24 + lid * 2 + 1]);

        const uint32_t e0 = e_rows_16[gid];
        const uint32_t e1 = e_rows_16[gid + 8];
        if (lid == 0) {
            e_reg[lane] = (e0 & 0xFFFFu) | ((e1 & 0xFFFFu) << 16u);
        } else if (lid == 1) {
            e_reg[lane] = (e0 >> 16u) | (e1 & 0xFFFF0000u);
        } else {
            e_reg[lane] = 0u;
        }
    }

    // Execute PTX ISA m16n8k32 semantics with selector f = 0x0 (lanes % 4 == 0 and 1 supply metadata).
    for (int gid = 0; gid < 8; ++gid) {
        const uint32_t meta_t0 = e_reg[gid * 4 + 0];
        const uint32_t meta_t1 = e_reg[gid * 4 + 1];
        const uint32_t row_meta[2] = {
            (meta_t0 & 0xFFFFu) | ((meta_t1 & 0xFFFFu) << 16u),
            (meta_t0 >> 16u) | (meta_t1 & 0xFFFF0000u),
        };
        for (int half = 0; half < 2; ++half) {
            const int row = gid + half * 8;
            for (int col = 0; col < 8; ++col) {
                float acc = c_16x8[row][col];
                for (int g = 0; g < 8; ++g) {
                    const uint32_t nib = (row_meta[half] >> (g * 4)) & 0xFu;
                    const uint32_t i0 = nib & 3u;
                    const uint32_t i1 = (nib >> 2u) & 3u;
                    const int src_lane = gid * 4 + (g & 3);
                    const uint32_t a_word = a_reg[src_lane][half + (g >= 4 ? 2 : 0)];
                    const float a0 = dtype_to_f32(dt, static_cast<uint16_t>(a_word & 0xFFFFu));
                    const float a1 = dtype_to_f32(dt, static_cast<uint16_t>(a_word >> 16u));

                    auto read_b = [&](int k_idx) {
                        const int b_lane = col * 4 + ((k_idx & 7) >> 1);
                        const uint32_t bw = b_reg[b_lane][k_idx >> 3];
                        const uint16_t bits = static_cast<uint16_t>((k_idx & 1) ? (bw >> 16u) : (bw & 0xFFFFu));
                        return dtype_to_f32(dt, bits);
                    };
                    acc += a0 * read_b(g * 4 + static_cast<int>(i0)) + a1 * read_b(g * 4 + static_cast<int>(i1));
                }
                c_16x8[row][col] = acc;
            }
        }
    }
}

bool run_cpu_tests() {
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Deterministic edge cases for peel_24_exact.
    const uint16_t edge_cases[][4] = {
        {0x0000, 0x0000, 0x0000, 0x0000},  // all +0
        {0x8000, 0x0000, 0x8000, 0x0000},  // mixed +-0
        {0x3C00, 0x0000, 0x0000, 0x0000},  // 1 nonzero
        {0x0000, 0xBC00, 0x0000, 0x4000},  // 2 nonzeros
        {0x3C00, 0x3C00, 0x3C00, 0x3C00},  // all equal (tie-breaking)
        {0x3C00, 0xBC00, 0x3C00, 0xBC00},  // equal magnitude alternating signs
        {0x0001, 0x7BFF, 0x8001, 0xFBFF},  // subnormals + FP16 max
        {0x7E00, 0xFE00, 0x7C00, 0xFC00},  // +-NaN + +-Inf
        {0x3800, 0x3C00, 0x4000, 0x4200},  // strictly increasing
        {0x4200, 0x4000, 0x3C00, 0x3800},  // strictly decreasing
        {0x0000, 0x3C00, 0x4000, 0x4200},  // 3 nonzeros
    };
    for (size_t i = 0; i < sizeof(edge_cases) / sizeof(edge_cases[0]); ++i) {
        if (!check_peel_group(edge_cases[i], "edge")) return false;
    }

    // 2. Randomized bit-exact peeling across 20,000 groups (both FP16 and BF16).
    std::mt19937 rng(20270102u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    for (int trial = 0; trial < 10000; ++trial) {
        uint16_t grp_f16[4];
        uint16_t grp_bf16[4];
        for (int j = 0; j < 4; ++j) {
            const float v = (rng() % 3 == 0) ? 0.0f : dist(rng);
            grp_f16[j] = f32_to_f16_bits(v);
            grp_bf16[j] = f32_to_bf16_bits(v);
        }
        if (!check_peel_group(grp_f16, "rand_f16")) return false;
        if (!check_peel_group(grp_bf16, "rand_bf16")) return false;
    }

    // 3. Verify PTX m16n8k32 fragment/metadata mapping via software simulation for both FP16 & BF16:
    //    (a) Arbitrary dense A with 2-pass peeling (A == A_hi + A_lo)
    //    (b) ReLU^2 sparse A (<= 2 nonzeros per 4-group) with 1-pass sparse MMA
    for (Dtype dt : {Dtype::F16, Dtype::BF16}) {
        constexpr int M = 16, N = 8, K = 64;
        std::vector<uint16_t> a_dense(M * K), a_sparse(M * K), w_dense(N * K);
        for (int i = 0; i < M * K; ++i) {
            a_dense[i] = f32_to_dtype(dt, dist(rng));
        }
        // Construct guaranteed <=2:4 ReLU^2-like sparse activation.
        for (int r = 0; r < M; ++r) {
            for (int g = 0; g < K / 4; ++g) {
                const int keep0 = static_cast<int>(rng() % 4);
                const int keep1 = (keep0 + 1 + static_cast<int>(rng() % 3)) % 4;
                for (int j = 0; j < 4; ++j) {
                    const float v = (j == keep0 || j == keep1) ? std::abs(dist(rng)) : -std::abs(dist(rng));
                    a_sparse[r * K + g * 4 + j] = f32_to_dtype(dt, v);
                }
            }
        }
        for (int i = 0; i < N * K; ++i) {
            w_dense[i] = f32_to_dtype(dt, dist(rng) * 0.25f);
        }

        // (a) Dense 2-pass exact check.
        std::vector<uint16_t> a_hi, a_lo;
        std::vector<uint32_t> e_hi, e_lo;
        std::vector<uint8_t> tile_has_lo;
        cpu_peel_pack(dt, a_dense, a_hi, a_lo, e_hi, e_lo, tile_has_lo, M, K, false);

        std::vector<float> y_ref;
        cpu_dense_gemm_fp64(dt, a_dense, w_dense, y_ref, M, N, K, false);

        float c_sim[16][8] = {};
        for (int kb = 0; kb < K / 32; ++kb) {
            uint16_t sub_hi[16 * 16], sub_lo[16 * 16], sub_w[8 * 32];
            uint32_t sub_eh[16], sub_el[16];
            for (int r = 0; r < 16; ++r) {
                std::memcpy(&sub_hi[r * 16], &a_hi[r * (K / 2) + kb * 16], 16 * sizeof(uint16_t));
                std::memcpy(&sub_lo[r * 16], &a_lo[r * (K / 2) + kb * 16], 16 * sizeof(uint16_t));
                sub_eh[r] = e_hi[r * (K / 32) + kb];
                sub_el[r] = e_lo[r * (K / 32) + kb];
            }
            for (int c = 0; c < 8; ++c) {
                std::memcpy(&sub_w[c * 32], &w_dense[c * K + kb * 32], 32 * sizeof(uint16_t));
            }
            cpu_sim_mma_sp_m16n8k32(dt, sub_hi, sub_eh, sub_w, c_sim);
            cpu_sim_mma_sp_m16n8k32(dt, sub_lo, sub_el, sub_w, c_sim);
        }

        double max_abs = 0.0;
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < N; ++c) {
                max_abs = std::max(max_abs, std::abs(static_cast<double>(c_sim[r][c]) - static_cast<double>(y_ref[r * N + c])));
            }
        }
        if (max_abs > 1e-4) {
            std::fprintf(stderr, "FAIL [cpu_sim_2pass dt=%d]: max_abs=%.6g\n", static_cast<int>(dt), max_abs);
            return false;
        }

        // (b) ReLU^2 <=2:4 1-pass exact check.
        cpu_peel_pack(dt, a_sparse, a_hi, a_lo, e_hi, e_lo, tile_has_lo, M, K, true);
        for (uint8_t flag : tile_has_lo) {
            if (flag != 0u) {
                std::fprintf(stderr, "FAIL [cpu_sim_relu2_1pass dt=%d]: expected tile_has_lo==0\n", static_cast<int>(dt));
                return false;
            }
        }
        cpu_dense_gemm_fp64(dt, a_sparse, w_dense, y_ref, M, N, K, true);

        float c_sp[16][8] = {};
        for (int kb = 0; kb < K / 32; ++kb) {
            uint16_t sub_hi[16 * 16], sub_w[8 * 32];
            uint32_t sub_eh[16];
            for (int r = 0; r < 16; ++r) {
                std::memcpy(&sub_hi[r * 16], &a_hi[r * (K / 2) + kb * 16], 16 * sizeof(uint16_t));
                sub_eh[r] = e_hi[r * (K / 32) + kb];
            }
            for (int c = 0; c < 8; ++c) {
                std::memcpy(&sub_w[c * 32], &w_dense[c * K + kb * 32], 32 * sizeof(uint16_t));
            }
            cpu_sim_mma_sp_m16n8k32(dt, sub_hi, sub_eh, sub_w, c_sp);
        }
        double max_abs_sp = 0.0;
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < N; ++c) {
                max_abs_sp = std::max(max_abs_sp, std::abs(static_cast<double>(c_sp[r][c]) - static_cast<double>(y_ref[r * N + c])));
            }
        }
        if (max_abs_sp > 1e-4) {
            std::fprintf(stderr, "FAIL [cpu_sim_1pass dt=%d]: max_abs=%.6g\n", static_cast<int>(dt), max_abs_sp);
            return false;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("PASS peelsp24 CPU tests (20k exact-peel groups + FP16/BF16 m16n8k32 layout sim) in %.2f ms\n", ms);
    return true;
}

#define CHECK_CUDA(expr)                                                                                  \
    do {                                                                                                  \
        cudaError_t err__ = (expr);                                                                       \
        if (err__ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__), __FILE__, __LINE__); \
            return false;                                                                                 \
        }                                                                                                 \
    } while (0)

enum class SparsityPattern : uint8_t {
    Dense = 0,
    Relu2Sparse = 1,
    MixedStrips = 2,  // alternating dense and <=2:4 16-row strips so tile_has_lo is mixed within 64x32 blocks
};

bool run_gpu_parity_case(Dtype dt, int m, int n, int k, SparsityPattern pat) {
    const bool apply_relu2 = (pat == SparsityPattern::Relu2Sparse);
    std::mt19937 rng(static_cast<uint32_t>(m * 131 + n * 17 + k + static_cast<int>(pat) * 7 + static_cast<int>(dt)));
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<uint16_t> h_a(static_cast<size_t>(m) * k);
    std::vector<uint16_t> h_w(static_cast<size_t>(n) * k);
    for (int r = 0; r < m; ++r) {
        const bool sparse_row = (pat == SparsityPattern::Relu2Sparse) ||
                                (pat == SparsityPattern::MixedStrips && (((r / 16) & 1) == 0));
        for (int g = 0; g < k / 4; ++g) {
            if (sparse_row) {
                // <=2 nonzeros per 4-group (positive when apply_relu2, zeroed otherwise).
                const int nz = static_cast<int>(rng() % 3);  // 0, 1, or 2 nonzeros
                const int p0 = static_cast<int>(rng() % 4);
                const int p1 = (p0 + 1 + static_cast<int>(rng() % 3)) % 4;
                for (int j = 0; j < 4; ++j) {
                    const bool keep = (nz >= 1 && j == p0) || (nz >= 2 && j == p1);
                    const float v = keep ? (0.25f + std::abs(dist(rng)) * 0.5f)
                                         : (apply_relu2 ? (-0.25f - std::abs(dist(rng))) : 0.0f);
                    h_a[static_cast<size_t>(r) * k + g * 4 + j] = f32_to_dtype(dt, v);
                }
            } else {
                for (int j = 0; j < 4; ++j) {
                    h_a[static_cast<size_t>(r) * k + g * 4 + j] = f32_to_dtype(dt, dist(rng) * 0.5f);
                }
            }
        }
    }
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = f32_to_dtype(dt, dist(rng) * 0.25f);
    }

    // CPU reference packing and FP64 GEMM.
    std::vector<uint16_t> ref_ahi, ref_alo;
    std::vector<uint32_t> ref_ehi, ref_elo;
    std::vector<uint8_t> ref_has_lo;
    cpu_peel_pack(dt, h_a, ref_ahi, ref_alo, ref_ehi, ref_elo, ref_has_lo, m, k, apply_relu2);

    std::vector<float> y_fp64;
    cpu_dense_gemm_fp64(dt, h_a, h_w, y_fp64, m, n, k, apply_relu2);

    // Prepare dense ReLU^2 input for GPU dense reference when apply_relu2 is enabled.
    std::vector<uint16_t> h_a_for_dense = h_a;
    if (apply_relu2) {
        for (uint16_t& b : h_a_for_dense) b = cpu_relu2_bits(dt, b);
    }

    const size_t a_bytes = h_a.size() * sizeof(uint16_t);
    const size_t comp_bytes = static_cast<size_t>(m) * (k / 2) * sizeof(uint16_t);
    const size_t meta_bytes = static_cast<size_t>(m) * (k / 32) * sizeof(uint32_t);
    const size_t flag_bytes = static_cast<size_t>((m + 15) / 16) * (k / 32) * sizeof(uint8_t);
    const size_t w_bytes = h_w.size() * sizeof(uint16_t);
    const size_t y_bytes = static_cast<size_t>(m) * n * sizeof(float);

    uint16_t *d_a = nullptr, *d_a_dense_ref = nullptr, *d_ahi = nullptr, *d_alo = nullptr, *d_w = nullptr;
    uint32_t *d_ehi = nullptr, *d_elo = nullptr;
    uint8_t* d_has_lo = nullptr;
    float *d_y_sp = nullptr, *d_y_dense = nullptr;

    CHECK_CUDA(cudaMalloc(&d_a, a_bytes));
    CHECK_CUDA(cudaMalloc(&d_a_dense_ref, a_bytes));
    CHECK_CUDA(cudaMalloc(&d_ahi, comp_bytes));
    CHECK_CUDA(cudaMalloc(&d_alo, comp_bytes));
    CHECK_CUDA(cudaMalloc(&d_ehi, meta_bytes));
    CHECK_CUDA(cudaMalloc(&d_elo, meta_bytes));
    CHECK_CUDA(cudaMalloc(&d_has_lo, flag_bytes));
    CHECK_CUDA(cudaMalloc(&d_w, w_bytes));
    CHECK_CUDA(cudaMalloc(&d_y_sp, y_bytes));
    CHECK_CUDA(cudaMalloc(&d_y_dense, y_bytes));

    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), a_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_a_dense_ref, h_a_for_dense.data(), a_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice));

    basalt::kernels::peelsp24::peel_pack_24(dt, d_a, d_ahi, d_alo, d_ehi, d_elo, d_has_lo, m, k, apply_relu2, nullptr);
    CHECK_CUDA(cudaGetLastError());

    // Verify GPU peel_pack_24 matches CPU peel_24_exact bit-for-bit.
    std::vector<uint16_t> gpu_ahi(ref_ahi.size()), gpu_alo(ref_alo.size());
    std::vector<uint32_t> gpu_ehi(ref_ehi.size()), gpu_elo(ref_elo.size());
    std::vector<uint8_t> gpu_has_lo(ref_has_lo.size());
    CHECK_CUDA(cudaMemcpy(gpu_ahi.data(), d_ahi, comp_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_alo.data(), d_alo, comp_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_ehi.data(), d_ehi, meta_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_elo.data(), d_elo, meta_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_has_lo.data(), d_has_lo, flag_bytes, cudaMemcpyDeviceToHost));

    bool ok = (gpu_ahi == ref_ahi && gpu_alo == ref_alo && gpu_ehi == ref_ehi &&
               gpu_elo == ref_elo && gpu_has_lo == ref_has_lo);
    if (!ok) {
        std::fprintf(stderr, "FAIL [gpu pack parity dt=%d %dx%dx%d pat=%d]\n",
                     static_cast<int>(dt), m, n, k, static_cast<int>(pat));
    }

    // Dense GPU reference.
    basalt::kernels::peelsp24::dense_ref_gemm(dt, d_a_dense_ref, d_w, d_y_dense, m, n, k, nullptr);
    CHECK_CUDA(cudaGetLastError());
    std::vector<float> y_dense(static_cast<size_t>(m) * n);
    CHECK_CUDA(cudaMemcpy(y_dense.data(), d_y_dense, y_bytes, cudaMemcpyDeviceToHost));

    // Sparse GEMM: test Sparse1Pass (when Relu2Sparse), Adaptive2Pass, and Peeled2Pass.
    const Mode modes[] = {Mode::Peeled2Pass, Mode::Adaptive2Pass, Mode::Sparse1Pass};
    const int num_modes = apply_relu2 ? 3 : 2;
    std::vector<float> y_sp(static_cast<size_t>(m) * n);

    for (int mi = 0; mi < num_modes && ok; ++mi) {
        basalt::kernels::peelsp24::gemm(dt, modes[mi], d_ahi, d_ehi, d_alo, d_elo, d_has_lo, d_w, d_y_sp, m, n, k, nullptr);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(y_sp.data(), d_y_sp, y_bytes, cudaMemcpyDeviceToHost));

        double max_abs_fp64 = 0.0;
        double max_abs_dense = 0.0;
        double max_ref = 1e-6;
        for (size_t i = 0; i < y_sp.size(); ++i) {
            max_abs_fp64 = std::max(max_abs_fp64, std::abs(static_cast<double>(y_sp[i]) - static_cast<double>(y_fp64[i])));
            max_abs_dense = std::max(max_abs_dense, std::abs(static_cast<double>(y_sp[i]) - static_cast<double>(y_dense[i])));
            max_ref = std::max(max_ref, std::abs(static_cast<double>(y_fp64[i])));
        }
        const double rel_fp64 = max_abs_fp64 / max_ref;
        const double tol = (dt == Dtype::BF16) ? 1e-2 : 2e-3;
        if (rel_fp64 > tol) {
            std::fprintf(stderr, "FAIL [gpu gemm dt=%d mode=%d %dx%dx%d pat=%d]: max_abs_fp64=%.6g rel=%.6g max_abs_dense=%.6g\n",
                         static_cast<int>(dt), static_cast<int>(modes[mi]), m, n, k, static_cast<int>(pat),
                         max_abs_fp64, rel_fp64, max_abs_dense);
            ok = false;
        }
    }

    cudaFree(d_a);
    cudaFree(d_a_dense_ref);
    cudaFree(d_ahi);
    cudaFree(d_alo);
    cudaFree(d_ehi);
    cudaFree(d_elo);
    cudaFree(d_has_lo);
    cudaFree(d_w);
    cudaFree(d_y_sp);
    cudaFree(d_y_dense);
    return ok;
}

bool run_gpu_bench(Dtype dt) {
    constexpr int M = 1024, N = 4096, K = 4096;
    constexpr int kWarmup = 10, kIters = 50;

    std::mt19937 rng(42u + static_cast<uint32_t>(dt));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<uint16_t> h_a(static_cast<size_t>(M) * K);
    std::vector<uint16_t> h_w(static_cast<size_t>(N) * K);
    // 75%-sparse ReLU^2 activation (1 positive per 4-group on average -> exact 1-pass).
    for (int r = 0; r < M; ++r) {
        for (int g = 0; g < K / 4; ++g) {
            const int p0 = static_cast<int>(rng() % 4);
            for (int j = 0; j < 4; ++j) {
                const float v = (j == p0) ? (0.5f + std::abs(dist(rng)) * 0.5f) : (-0.5f - std::abs(dist(rng)));
                h_a[static_cast<size_t>(r) * K + g * 4 + j] = f32_to_dtype(dt, v);
            }
        }
    }
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = f32_to_dtype(dt, dist(rng) * 0.1f);

    uint16_t *d_a = nullptr, *d_ahi = nullptr, *d_alo = nullptr, *d_w = nullptr;
    uint32_t *d_ehi = nullptr, *d_elo = nullptr;
    uint8_t* d_has_lo = nullptr;
    float* d_y = nullptr;

    CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_ahi, static_cast<size_t>(M) * (K / 2) * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_alo, static_cast<size_t>(M) * (K / 2) * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_ehi, static_cast<size_t>(M) * (K / 32) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_elo, static_cast<size_t>(M) * (K / 32) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_has_lo, static_cast<size_t>((M + 15) / 16) * (K / 32) * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(M) * N * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    auto time_us = [&](auto&& fn, float& out_us) -> bool {
        for (int i = 0; i < kWarmup; ++i) {
            fn();
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kIters; ++i) {
            fn();
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        out_us = (ms * 1000.0f) / static_cast<float>(kIters);
        return true;
    };

    float us_dense = 0.0f, us_pack = 0.0f, us_sp1 = 0.0f, us_adapt = 0.0f, us_peel2 = 0.0f;
    bool ok = true;
    ok = ok && time_us([&] { basalt::kernels::peelsp24::dense_ref_gemm(dt, d_a, d_w, d_y, M, N, K, nullptr); }, us_dense);
    ok = ok && time_us([&] {
        basalt::kernels::peelsp24::peel_pack_24(dt, d_a, d_ahi, d_alo, d_ehi, d_elo, d_has_lo, M, K, true, nullptr);
    }, us_pack);
    ok = ok && time_us([&] {
        basalt::kernels::peelsp24::gemm(dt, Mode::Sparse1Pass, d_ahi, d_ehi, d_alo, d_elo, d_has_lo, d_w, d_y, M, N, K, nullptr);
    }, us_sp1);
    ok = ok && time_us([&] {
        basalt::kernels::peelsp24::gemm(dt, Mode::Adaptive2Pass, d_ahi, d_ehi, d_alo, d_elo, d_has_lo, d_w, d_y, M, N, K, nullptr);
    }, us_adapt);
    ok = ok && time_us([&] {
        basalt::kernels::peelsp24::gemm(dt, Mode::Peeled2Pass, d_ahi, d_ehi, d_alo, d_elo, d_has_lo, d_w, d_y, M, N, K, nullptr);
    }, us_peel2);

    if (ok) {
        const double flops = 2.0 * static_cast<double>(M) * N * K;
        const float safe_dense = std::max(us_dense, 1e-6f);
        const float safe_sp1 = std::max(us_sp1, 1e-6f);
        const float safe_e2e = std::max(us_pack + us_sp1, 1e-6f);
        const double tflops_dense = flops / (safe_dense * 1e6);
        const double tflops_sp1 = flops / (safe_sp1 * 1e6);
        const double tflops_sp1_e2e = flops / (safe_e2e * 1e6);
        std::printf("BENCH [%s %dx%dx%d ReLU^2 75%%-sparse]: dense=%.1f us (%.1f TF/s) | pack=%.1f us | "
                    "sp1=%.1f us (%.1f TF/s, %.2fx) | pack+sp1=%.1f us (%.1f TF/s, %.2fx) | adapt=%.1f us | peel2=%.1f us\n",
                    dt == Dtype::BF16 ? "BF16" : "FP16", M, N, K,
                    us_dense, tflops_dense, us_pack,
                    us_sp1, tflops_sp1, us_dense / safe_sp1,
                    us_pack + us_sp1, tflops_sp1_e2e, us_dense / safe_e2e,
                    us_adapt, us_peel2);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_a);
    cudaFree(d_ahi);
    cudaFree(d_alo);
    cudaFree(d_ehi);
    cudaFree(d_elo);
    cudaFree(d_has_lo);
    cudaFree(d_w);
    cudaFree(d_y);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        }
    }

    if (!run_cpu_tests()) return 1;
    if (cpu_only) return 0;

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP peelsp24 GPU tests: no CUDA device available\n");
        return 77;
    }

    const struct {
        int m, n, k;
    } shapes[] = {
        {13, 7, 32},
        {64, 64, 64},
        {77, 93, 128},
        {128, 256, 512},
    };
    for (Dtype dt : {Dtype::F16, Dtype::BF16}) {
        for (const auto& s : shapes) {
            if (!run_gpu_parity_case(dt, s.m, s.n, s.k, SparsityPattern::Dense)) return 1;
            if (!run_gpu_parity_case(dt, s.m, s.n, s.k, SparsityPattern::Relu2Sparse)) return 1;
        }
        // Mixed-sparsity Adaptive2Pass parity: alternating dense and <=2:4 16-row strips inside 64x32 blocks.
        if (!run_gpu_parity_case(dt, 77, 93, 128, SparsityPattern::MixedStrips)) return 1;
        if (!run_gpu_bench(dt)) return 1;
    }

    std::printf("PASS peelsp24 GPU parity and microbench\n");
    return 0;
}

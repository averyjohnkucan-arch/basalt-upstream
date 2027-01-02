// src/kernels/cuda/peelsp24.cu - dynamic 2:4 activation peeling and hardware sparse tensor-core GEMM.
//
// Uses mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.{f16,bf16}.{f16,bf16}.f32 on sm_120 and sm_80+.
// Stage functions take block/warp indices explicitly so they compose into fused callers, with thin __global__ wrappers.
#include "basalt/kernels/peelsp24.hpp"
#include "basalt/kernels/ptx_async.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::peelsp24 {
namespace {

constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
constexpr int kWarpM = 32;
constexpr int kWarpN = 32;
constexpr int kMmaM = kWarpM / 16;  // 2
constexpr int kMmaN = kWarpN / 8;   // 4
constexpr int kThreads = 128;       // 4 warps (2x2)

// Padded shared-memory row strides (16-byte aligned, bank-conflict-free for ldmatrix.m8n8.x4).
constexpr int kSmemAStride = 24;    // 16 compressed elements + 8 padding (48 bytes)
constexpr int kSmemBStride = 40;    // 32 dense elements + 8 padding (80 bytes)
constexpr int kSmemDenseAStride = 40;

template <bool IsBf16>
__device__ __forceinline__ float bits_to_f32(uint16_t bits) {
    if constexpr (IsBf16) {
        return __bfloat162float(__ushort_as_bfloat16(bits));
    } else {
        return __half2float(__ushort_as_half(bits));
    }
}

template <bool IsBf16>
__device__ __forceinline__ uint16_t f32_to_bits(float v) {
    if constexpr (IsBf16) {
        return __bfloat16_as_ushort(__float2bfloat16_rn(v));
    } else {
        constexpr float kFp16Max = 65504.0f;
        const float clamped = isnan(v) ? v : fminf(fmaxf(v, -kFp16Max), kFp16Max);
        return __half_as_ushort(__float2half_rn(clamped));
    }
}

template <bool IsBf16>
__device__ __forceinline__ uint16_t apply_relu2_bits(uint16_t bits) {
    constexpr uint16_t kExpMask = IsBf16 ? 0x7F80u : 0x7C00u;
    if ((bits & 0x7FFFu) > kExpMask) return bits;
    if ((bits & 0x8000u) != 0u || (bits & 0x7FFFu) == 0u) return 0u;
    const float v = bits_to_f32<IsBf16>(bits);
    return f32_to_bits<IsBf16>(v * v);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(ptx::smem_u32(ptr)));
}

template <bool IsBf16>
__device__ __forceinline__ void mma_sp_m16n8k32(
    float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[4], uint32_t e) {
#if (__CUDA_ARCH__ >= 1200) || !defined(__CUDACC_VER_MAJOR__) || (__CUDACC_VER_MAJOR__ > 12) || \
    (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 5)
    if constexpr (IsBf16) {
        asm volatile(
            "mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
              "r"(e));
    } else {
        asm volatile(
            "mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
              "r"(e));
    }
#else
    // CUDA 12.0-12.4 fallback on sm_80/sm_89 before PTX 8.5 introduced ::ordered_metadata.
    if constexpr (IsBf16) {
        asm volatile(
            "mma.sp.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
              "r"(e));
    } else {
        asm volatile(
            "mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
              "r"(e));
    }
#endif
}

template <bool IsBf16>
__device__ __forceinline__ void mma_dense_m16n8k16(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (IsBf16) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

#endif  // __CUDA_ARCH__ >= 800

// Stage: pack one 16x32 tile (128 threads = 16 rows x 8 groups of 4 elements).
template <bool IsBf16, bool ApplyRelu2>
__device__ __forceinline__ void peel_pack_tile_stage(
    const uint16_t* __restrict__ a_dense,
    uint16_t* __restrict__ a_hi,
    uint16_t* __restrict__ a_lo,
    uint32_t* __restrict__ e_hi,
    uint32_t* __restrict__ e_lo,
    uint8_t* __restrict__ tile_has_lo,
    int m,
    int k,
    int m_tile,
    int kb,
    int tid) {
    const int row_in_tile = tid >> 3;  // 0..15
    const int g = tid & 7;             // 0..7
    const int r = m_tile * 16 + row_in_tile;
    const int num_kb = k >> 5;
    const int half_k = k >> 1;

    uint16_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    if (r < m) {
        const uint64_t row_off = static_cast<uint64_t>(r) * static_cast<uint64_t>(k) +
                                 static_cast<uint64_t>(kb * 32 + g * 4);
        const uint2 v = *reinterpret_cast<const uint2*>(a_dense + row_off);
        a0 = static_cast<uint16_t>(v.x & 0xFFFFu);
        a1 = static_cast<uint16_t>(v.x >> 16u);
        a2 = static_cast<uint16_t>(v.y & 0xFFFFu);
        a3 = static_cast<uint16_t>(v.y >> 16u);
        if constexpr (ApplyRelu2) {
            a0 = apply_relu2_bits<IsBf16>(a0);
            a1 = apply_relu2_bits<IsBf16>(a1);
            a2 = apply_relu2_bits<IsBf16>(a2);
            a3 = apply_relu2_bits<IsBf16>(a3);
        }
    }

    const Peel24Group grp = peel_24_exact(a0, a1, a2, a3);

    if (r < m) {
        const uint64_t comp_off = static_cast<uint64_t>(r) * static_cast<uint64_t>(half_k) +
                                  static_cast<uint64_t>(kb * 16 + g * 2);
        const uint32_t hi_pair = static_cast<uint32_t>(grp.hi[0]) | (static_cast<uint32_t>(grp.hi[1]) << 16u);
        *reinterpret_cast<uint32_t*>(a_hi + comp_off) = hi_pair;
        if (a_lo != nullptr) {
            const uint32_t lo_pair = static_cast<uint32_t>(grp.lo[0]) | (static_cast<uint32_t>(grp.lo[1]) << 16u);
            *reinterpret_cast<uint32_t*>(a_lo + comp_off) = lo_pair;
        }
    }

    // Pack the 8 ordered 4-bit nibbles for this row's 32-element K-block via 8-lane sub-warp shuffles.
    uint32_t e_hi_word = static_cast<uint32_t>(grp.meta_hi) << (g * 4);
    e_hi_word |= __shfl_xor_sync(0xFFFFFFFFu, e_hi_word, 1);
    e_hi_word |= __shfl_xor_sync(0xFFFFFFFFu, e_hi_word, 2);
    e_hi_word |= __shfl_xor_sync(0xFFFFFFFFu, e_hi_word, 4);

    uint32_t e_lo_word = static_cast<uint32_t>(grp.meta_lo) << (g * 4);
    e_lo_word |= __shfl_xor_sync(0xFFFFFFFFu, e_lo_word, 1);
    e_lo_word |= __shfl_xor_sync(0xFFFFFFFFu, e_lo_word, 2);
    e_lo_word |= __shfl_xor_sync(0xFFFFFFFFu, e_lo_word, 4);

    if (g == 0 && r < m) {
        const uint64_t meta_off = static_cast<uint64_t>(r) * static_cast<uint64_t>(num_kb) + static_cast<uint64_t>(kb);
        e_hi[meta_off] = e_hi_word;
        if (e_lo != nullptr) e_lo[meta_off] = e_lo_word;
    }

    if (tile_has_lo != nullptr) {
        const int any_lo = __syncthreads_or(r < m ? static_cast<int>(grp.has_lo) : 0);
        if (tid == 0) {
            tile_has_lo[static_cast<uint64_t>(m_tile) * static_cast<uint64_t>(num_kb) + static_cast<uint64_t>(kb)] =
                any_lo ? 1u : 0u;
        }
    }
}

template <bool IsBf16, bool ApplyRelu2>
__global__ __launch_bounds__(128) void peel_pack_24_kernel(
    const uint16_t* __restrict__ a_dense,
    uint16_t* __restrict__ a_hi,
    uint16_t* __restrict__ a_lo,
    uint32_t* __restrict__ e_hi,
    uint32_t* __restrict__ e_lo,
    uint8_t* __restrict__ tile_has_lo,
    int m,
    int k) {
    peel_pack_tile_stage<IsBf16, ApplyRelu2>(
        a_dense, a_hi, a_lo, e_hi, e_lo, tile_has_lo, m, k,
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x));
}

// Helper: build the m16n8k32 metadata register `e` for rows [r0 + gid] and [r0 + gid + 8] from shared sE[64].
__device__ __forceinline__ uint32_t pack_mma_meta(const uint32_t* sE, int r0, int gid, int lid) {
    const uint32_t e0 = sE[r0 + gid];
    const uint32_t e1 = sE[r0 + gid + 8];
    if (lid == 0) {
        return (e0 & 0xFFFFu) | ((e1 & 0xFFFFu) << 16u);
    }
    if (lid == 1) {
        return (e0 >> 16u) | (e1 & 0xFFFF0000u);
    }
    return 0u;
}

// Stage: 64x64 output tile of 2:4 sparse tensor-core GEMM (1-pass, 2-pass exact, or adaptive 2-pass).
template <bool IsBf16, Mode kMode>
__device__ __forceinline__ void peelsp24_gemm_tile_stage(
    const uint16_t* __restrict__ a_hi,
    const uint32_t* __restrict__ e_hi,
    const uint16_t* __restrict__ a_lo,
    const uint32_t* __restrict__ e_lo,
    const uint8_t* __restrict__ tile_has_lo,
    const uint16_t* __restrict__ w_dense,
    float* __restrict__ y_out,
    int m,
    int n,
    int k,
    int bx,
    int by,
    int tid) {
    constexpr int kSmemLoElems = (kMode == Mode::Sparse1Pass) ? 1 : (kBlockM * kSmemAStride);
    constexpr int kSmemLoMeta = (kMode == Mode::Sparse1Pass) ? 1 : kBlockM;
    __shared__ alignas(16) uint16_t sA_hi[kBlockM * kSmemAStride];
    __shared__ alignas(16) uint16_t sA_lo[kSmemLoElems];
    __shared__ alignas(16) uint16_t sB[kBlockN * kSmemBStride];
    __shared__ uint32_t sE_hi[kBlockM];
    __shared__ uint32_t sE_lo[kSmemLoMeta];

    const int m0 = by * kBlockM;
    const int n0 = bx * kBlockN;
    const int num_kb = k >> 5;
    const int half_k = k >> 1;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;  // 0..1
    const int wn = warp & 1;   // 0..1
    const int gid = lane >> 2; // 0..7
    const int lid = lane & 3;  // 0..3

    float acc[kMmaM][kMmaN][4];
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    // Cooperative load mapping for 128 threads:
    // sA_hi / sA_lo: 64 rows x 16 uint16 = 64 rows x 2 uint4 -> 128 uint4 loads (1 per thread).
    const int a_row = tid >> 1;        // 0..63
    const int a_col = (tid & 1) << 3;  // 0 or 8
    // sB: 64 rows x 32 uint16 = 64 rows x 4 uint4 -> 256 uint4 loads (2 per thread).
    const int b_row0 = tid >> 2;       // 0..31
    const int b_row1 = b_row0 + 32;    // 32..63
    const int b_col = (tid & 3) << 3;  // 0, 8, 16, 24

    for (int kb = 0; kb < num_kb; ++kb) {
        // Load A_hi tile [64 x 16] and E_hi [64].
        const int gr_a = m0 + a_row;
        uint4 a_vec = make_uint4(0u, 0u, 0u, 0u);
        if (gr_a < m) {
            const uint64_t off = static_cast<uint64_t>(gr_a) * static_cast<uint64_t>(half_k) +
                                 static_cast<uint64_t>(kb * 16 + a_col);
            a_vec = *reinterpret_cast<const uint4*>(a_hi + off);
        }
        *reinterpret_cast<uint4*>(&sA_hi[a_row * kSmemAStride + a_col]) = a_vec;

        if (tid < kBlockM) {
            const int gr_e = m0 + tid;
            sE_hi[tid] = (gr_e < m) ? e_hi[static_cast<uint64_t>(gr_e) * static_cast<uint64_t>(num_kb) + kb]
                                    : 0x44444444u;
        }

        // Load B tile [64 x 32] (dense W rows [n0..n0+63], cols [kb*32..kb*32+31]).
        {
            const int gn0 = n0 + b_row0;
            uint4 bv0 = make_uint4(0u, 0u, 0u, 0u);
            if (gn0 < n) {
                const uint64_t off = static_cast<uint64_t>(gn0) * static_cast<uint64_t>(k) +
                                     static_cast<uint64_t>(kb * 32 + b_col);
                bv0 = *reinterpret_cast<const uint4*>(w_dense + off);
            }
            *reinterpret_cast<uint4*>(&sB[b_row0 * kSmemBStride + b_col]) = bv0;

            const int gn1 = n0 + b_row1;
            uint4 bv1 = make_uint4(0u, 0u, 0u, 0u);
            if (gn1 < n) {
                const uint64_t off = static_cast<uint64_t>(gn1) * static_cast<uint64_t>(k) +
                                     static_cast<uint64_t>(kb * 32 + b_col);
                bv1 = *reinterpret_cast<const uint4*>(w_dense + off);
            }
            *reinterpret_cast<uint4*>(&sB[b_row1 * kSmemBStride + b_col]) = bv1;
        }

        bool need_lo_block = (kMode == Mode::Peeled2Pass);
        if constexpr (kMode == Mode::Adaptive2Pass) {
            if (tile_has_lo == nullptr) {
                need_lo_block = true;
            } else {
                const int m_tile_base = by * 4;
                const int max_m_tiles = (m + 15) >> 4;
                uint32_t any = 0u;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int mt = m_tile_base + t;
                    if (mt < max_m_tiles) {
                        any |= tile_has_lo[static_cast<uint64_t>(mt) * static_cast<uint64_t>(num_kb) + kb];
                    }
                }
                need_lo_block = (any != 0u);
            }
        }

        if constexpr (kMode != Mode::Sparse1Pass) {
            if (need_lo_block) {
                uint4 alo_vec = make_uint4(0u, 0u, 0u, 0u);
                if (gr_a < m) {
                    const uint64_t off = static_cast<uint64_t>(gr_a) * static_cast<uint64_t>(half_k) +
                                         static_cast<uint64_t>(kb * 16 + a_col);
                    alo_vec = *reinterpret_cast<const uint4*>(a_lo + off);
                }
                *reinterpret_cast<uint4*>(&sA_lo[a_row * kSmemAStride + a_col]) = alo_vec;

                if (tid < kBlockM) {
                    const int gr_e = m0 + tid;
                    sE_lo[tid] = (gr_e < m) ? e_lo[static_cast<uint64_t>(gr_e) * static_cast<uint64_t>(num_kb) + kb]
                                            : 0xEEEEEEEEu;
                }
            }
        }

        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // Load B fragments once per warp (4 x m8n32 = 32x32) and reuse across A_hi and A_lo.
        uint32_t b_frag[kMmaN][4];
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int b_r = wn * kWarpN + ni * 8 + (lane & 7);
            const int b_c = (lane >> 3) << 3;  // 0, 8, 16, 24
            ldmatrix_x4(b_frag[ni], &sB[b_r * kSmemBStride + b_c]);
        }

        // Pass 1: A_hi * B^T
#pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
            const int a_r0 = wm * kWarpM + mi * 16;
            const int ld_r = a_r0 + (lane & 15);
            const int ld_c = (lane >> 4) << 3;  // 0 or 8
            uint32_t a_frag[4];
            ldmatrix_x4(a_frag, &sA_hi[ld_r * kSmemAStride + ld_c]);
            const uint32_t e_reg = pack_mma_meta(sE_hi, a_r0, gid, lid);
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                mma_sp_m16n8k32<IsBf16>(acc[mi][ni], a_frag, b_frag[ni], e_reg);
            }
        }

        // Pass 2: A_lo * B^T (skipped in Sparse1Pass or when Adaptive2Pass tile_has_lo == 0)
        if constexpr (kMode != Mode::Sparse1Pass) {
            if (need_lo_block) {
#pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    bool need_lo_mi = true;
                    if constexpr (kMode == Mode::Adaptive2Pass) {
                        if (tile_has_lo != nullptr) {
                            const int mt = by * 4 + wm * 2 + mi;
                            const int max_m_tiles = (m + 15) >> 4;
                            need_lo_mi = (mt < max_m_tiles) &&
                                         (tile_has_lo[static_cast<uint64_t>(mt) * static_cast<uint64_t>(num_kb) + kb] != 0u);
                        }
                    }
                    if (need_lo_mi) {
                        const int a_r0 = wm * kWarpM + mi * 16;
                        const int ld_r = a_r0 + (lane & 15);
                        const int ld_c = (lane >> 4) << 3;
                        uint32_t a_frag[4];
                        ldmatrix_x4(a_frag, &sA_lo[ld_r * kSmemAStride + ld_c]);
                        const uint32_t e_reg = pack_mma_meta(sE_lo, a_r0, gid, lid);
#pragma unroll
                        for (int ni = 0; ni < kMmaN; ++ni) {
                            mma_sp_m16n8k32<IsBf16>(acc[mi][ni], a_frag, b_frag[ni], e_reg);
                        }
                    }
                }
            }
        }
#else
        // Scalar fallback for < sm_80 targets.
#pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
            const int r_lo = wm * kWarpM + mi * 16 + gid;
            const int r_hi = r_lo + 8;
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int c0 = wn * kWarpN + ni * 8 + lid * 2;
                const int c1 = c0 + 1;
                const uint32_t eh0 = sE_hi[r_lo], eh1 = sE_hi[r_hi];
                for (int g = 0; g < 8; ++g) {
                    const uint32_t nh0 = (eh0 >> (g * 4)) & 0xFu;
                    const uint32_t nh1 = (eh1 >> (g * 4)) & 0xFu;
                    const int k00 = g * 4 + static_cast<int>(nh0 & 3u);
                    const int k01 = g * 4 + static_cast<int>((nh0 >> 2u) & 3u);
                    const int k10 = g * 4 + static_cast<int>(nh1 & 3u);
                    const int k11 = g * 4 + static_cast<int>((nh1 >> 2u) & 3u);
                    const float a00 = bits_to_f32<IsBf16>(sA_hi[r_lo * kSmemAStride + g * 2]);
                    const float a01 = bits_to_f32<IsBf16>(sA_hi[r_lo * kSmemAStride + g * 2 + 1]);
                    const float a10 = bits_to_f32<IsBf16>(sA_hi[r_hi * kSmemAStride + g * 2]);
                    const float a11 = bits_to_f32<IsBf16>(sA_hi[r_hi * kSmemAStride + g * 2 + 1]);
                    acc[mi][ni][0] += a00 * bits_to_f32<IsBf16>(sB[c0 * kSmemBStride + k00]) +
                                      a01 * bits_to_f32<IsBf16>(sB[c0 * kSmemBStride + k01]);
                    acc[mi][ni][1] += a00 * bits_to_f32<IsBf16>(sB[c1 * kSmemBStride + k00]) +
                                      a01 * bits_to_f32<IsBf16>(sB[c1 * kSmemBStride + k01]);
                    acc[mi][ni][2] += a10 * bits_to_f32<IsBf16>(sB[c0 * kSmemBStride + k10]) +
                                      a11 * bits_to_f32<IsBf16>(sB[c0 * kSmemBStride + k11]);
                    acc[mi][ni][3] += a10 * bits_to_f32<IsBf16>(sB[c1 * kSmemBStride + k10]) +
                                      a11 * bits_to_f32<IsBf16>(sB[c1 * kSmemBStride + k11]);
                }
                if constexpr (kMode != Mode::Sparse1Pass) {
                    if (need_lo_block) {
                        const uint32_t el0 = sE_lo[r_lo], el1 = sE_lo[r_hi];
                        for (int g = 0; g < 8; ++g) {
                            const uint32_t nl0 = (el0 >> (g * 4)) & 0xFu;
                            const uint32_t nl1 = (el1 >> (g * 4)) & 0xFu;
                            const int k00 = g * 4 + static_cast<int>(nl0 & 3u);
                            const int k01 = g * 4 + static_cast<int>((nl0 >> 2u) & 3u);
                            const int k10 = g * 4 + static_cast<int>(nl1 & 3u);
                            const int k11 = g * 4 + static_cast<int>((nl1 >> 2u) & 3u);
                            const float a00 = bits_to_f32<IsBf16>(sA_lo[r_lo * kSmemAStride + g * 2]);
                            const float a01 = bits_to_f32<IsBf16>(sA_lo[r_lo * kSmemAStride + g * 2 + 1]);
                            const float a10 = bits_to_f32<IsBf16>(sA_lo[r_hi * kSmemAStride + g * 2]);
                            const float a11 = bits_to_f32<IsBf16>(sA_lo[r_hi * kSmemAStride + g * 2 + 1]);
                            acc[mi][ni][0] += a00 * bits_to_f32<IsBf16>(sB[c0 * kSmemBStride + k00]) +
                                              a01 * bits_to_f32<IsBf16>(sB[c0 * kSmemBStride + k01]);
                            acc[mi][ni][1] += a00 * bits_to_f32<IsBf16>(sB[c1 * kSmemBStride + k00]) +
                                              a01 * bits_to_f32<IsBf16>(sB[c1 * kSmemBStride + k01]);
                            acc[mi][ni][2] += a10 * bits_to_f32<IsBf16>(sB[c0 * kSmemBStride + k10]) +
                                              a11 * bits_to_f32<IsBf16>(sB[c0 * kSmemBStride + k11]);
                            acc[mi][ni][3] += a10 * bits_to_f32<IsBf16>(sB[c1 * kSmemBStride + k10]) +
                                              a11 * bits_to_f32<IsBf16>(sB[c1 * kSmemBStride + k11]);
                        }
                    }
                }
            }
        }
#endif

        __syncthreads();
    }

    // Store FP32 output tile [64 x 64] with bounds checks.
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
        const int r0 = m0 + wm * kWarpM + mi * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int c0 = n0 + wn * kWarpN + ni * 8 + lid * 2;
            const int c1 = c0 + 1;
            if (r0 < m) {
                const uint64_t row_base = static_cast<uint64_t>(r0) * static_cast<uint64_t>(n);
                if (c0 < n) y_out[row_base + c0] = acc[mi][ni][0];
                if (c1 < n) y_out[row_base + c1] = acc[mi][ni][1];
            }
            if (r1 < m) {
                const uint64_t row_base = static_cast<uint64_t>(r1) * static_cast<uint64_t>(n);
                if (c0 < n) y_out[row_base + c0] = acc[mi][ni][2];
                if (c1 < n) y_out[row_base + c1] = acc[mi][ni][3];
            }
        }
    }
}

template <bool IsBf16, Mode kMode>
__global__ __launch_bounds__(kThreads) void peelsp24_gemm_kernel(
    const uint16_t* __restrict__ a_hi,
    const uint32_t* __restrict__ e_hi,
    const uint16_t* __restrict__ a_lo,
    const uint32_t* __restrict__ e_lo,
    const uint8_t* __restrict__ tile_has_lo,
    const uint16_t* __restrict__ w_dense,
    float* __restrict__ y_out,
    int m,
    int n,
    int k) {
    peelsp24_gemm_tile_stage<IsBf16, kMode>(
        a_hi, e_hi, a_lo, e_lo, tile_has_lo, w_dense, y_out, m, n, k,
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x));
}

// Dense reference GEMM stage (m16n8k16, same 64x64x32 tile) for apples-to-apples GPU parity and microbenchmarking.
template <bool IsBf16>
__device__ __forceinline__ void dense_ref_tile_stage(
    const uint16_t* __restrict__ a_dense,
    const uint16_t* __restrict__ w_dense,
    float* __restrict__ y_out,
    int m,
    int n,
    int k,
    int bx,
    int by,
    int tid) {
    __shared__ alignas(16) uint16_t sA[kBlockM * kSmemDenseAStride];
    __shared__ alignas(16) uint16_t sB[kBlockN * kSmemBStride];

    const int m0 = by * kBlockM;
    const int n0 = bx * kBlockN;
    const int num_kb = k >> 5;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int lid = lane & 3;

    float acc[kMmaM][kMmaN][4];
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int row0 = tid >> 2;        // 0..31
    const int row1 = row0 + 32;       // 32..63
    const int col = (tid & 3) << 3;   // 0, 8, 16, 24

    for (int kb = 0; kb < num_kb; ++kb) {
        const int ga0 = m0 + row0;
        uint4 av0 = make_uint4(0u, 0u, 0u, 0u);
        if (ga0 < m) {
            av0 = *reinterpret_cast<const uint4*>(
                a_dense + static_cast<uint64_t>(ga0) * static_cast<uint64_t>(k) + kb * 32 + col);
        }
        *reinterpret_cast<uint4*>(&sA[row0 * kSmemDenseAStride + col]) = av0;

        const int ga1 = m0 + row1;
        uint4 av1 = make_uint4(0u, 0u, 0u, 0u);
        if (ga1 < m) {
            av1 = *reinterpret_cast<const uint4*>(
                a_dense + static_cast<uint64_t>(ga1) * static_cast<uint64_t>(k) + kb * 32 + col);
        }
        *reinterpret_cast<uint4*>(&sA[row1 * kSmemDenseAStride + col]) = av1;

        const int gb0 = n0 + row0;
        uint4 bv0 = make_uint4(0u, 0u, 0u, 0u);
        if (gb0 < n) {
            bv0 = *reinterpret_cast<const uint4*>(
                w_dense + static_cast<uint64_t>(gb0) * static_cast<uint64_t>(k) + kb * 32 + col);
        }
        *reinterpret_cast<uint4*>(&sB[row0 * kSmemBStride + col]) = bv0;

        const int gb1 = n0 + row1;
        uint4 bv1 = make_uint4(0u, 0u, 0u, 0u);
        if (gb1 < n) {
            bv1 = *reinterpret_cast<const uint4*>(
                w_dense + static_cast<uint64_t>(gb1) * static_cast<uint64_t>(k) + kb * 32 + col);
        }
        *reinterpret_cast<uint4*>(&sB[row1 * kSmemBStride + col]) = bv1;

        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // Load all four 8x8 B subtiles (k = 0..31) once per warp, then run two m16n8k16 steps.
        uint32_t b_frag[kMmaN][4];
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int b_r = wn * kWarpN + ni * 8 + (lane & 7);
            const int b_c = (lane >> 3) << 3;
            ldmatrix_x4(b_frag[ni], &sB[b_r * kSmemBStride + b_c]);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16;
            const int b_idx0 = ks * 2;
            const int b_idx1 = ks * 2 + 1;
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
                const int a_r0 = wm * kWarpM + mi * 16;
                const int ld_r = a_r0 + (lane & 15);
                const int ld_c = k_off + ((lane >> 4) << 3);
                uint32_t a_frag[4];
                ldmatrix_x4(a_frag, &sA[ld_r * kSmemDenseAStride + ld_c]);
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    mma_dense_m16n8k16<IsBf16>(acc[mi][ni], a_frag, b_frag[ni][b_idx0], b_frag[ni][b_idx1]);
                }
            }
        }
#else
#pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
            const int r_lo = wm * kWarpM + mi * 16 + gid;
            const int r_hi = r_lo + 8;
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int c0 = wn * kWarpN + ni * 8 + lid * 2;
                const int c1 = c0 + 1;
                for (int kk = 0; kk < 32; ++kk) {
                    const float al = bits_to_f32<IsBf16>(sA[r_lo * kSmemDenseAStride + kk]);
                    const float ah = bits_to_f32<IsBf16>(sA[r_hi * kSmemDenseAStride + kk]);
                    const float b0 = bits_to_f32<IsBf16>(sB[c0 * kSmemBStride + kk]);
                    const float b1 = bits_to_f32<IsBf16>(sB[c1 * kSmemBStride + kk]);
                    acc[mi][ni][0] += al * b0;
                    acc[mi][ni][1] += al * b1;
                    acc[mi][ni][2] += ah * b0;
                    acc[mi][ni][3] += ah * b1;
                }
            }
        }
#endif

        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
        const int r0 = m0 + wm * kWarpM + mi * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int c0 = n0 + wn * kWarpN + ni * 8 + lid * 2;
            const int c1 = c0 + 1;
            if (r0 < m) {
                const uint64_t row_base = static_cast<uint64_t>(r0) * static_cast<uint64_t>(n);
                if (c0 < n) y_out[row_base + c0] = acc[mi][ni][0];
                if (c1 < n) y_out[row_base + c1] = acc[mi][ni][1];
            }
            if (r1 < m) {
                const uint64_t row_base = static_cast<uint64_t>(r1) * static_cast<uint64_t>(n);
                if (c0 < n) y_out[row_base + c0] = acc[mi][ni][2];
                if (c1 < n) y_out[row_base + c1] = acc[mi][ni][3];
            }
        }
    }
}

template <bool IsBf16>
__global__ __launch_bounds__(kThreads) void dense_ref_gemm_kernel(
    const uint16_t* __restrict__ a_dense,
    const uint16_t* __restrict__ w_dense,
    float* __restrict__ y_out,
    int m,
    int n,
    int k) {
    dense_ref_tile_stage<IsBf16>(
        a_dense, w_dense, y_out, m, n, k,
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x));
}

}  // namespace

void peel_pack_24(Dtype dtype,
                  const void* a_dense,
                  void* a_hi,
                  void* a_lo,
                  uint32_t* e_hi,
                  uint32_t* e_lo,
                  uint8_t* tile_has_lo,
                  int m,
                  int k,
                  bool apply_relu2,
                  void* stream) {
    if (m <= 0 || k <= 0 || (k & 31) != 0) return;
    const dim3 grid(static_cast<unsigned>(k >> 5), static_cast<unsigned>((m + 15) >> 4), 1u);
    const dim3 block(128u, 1u, 1u);
    auto s = static_cast<cudaStream_t>(stream);
    const auto* a_in = static_cast<const uint16_t*>(a_dense);
    auto* hi_out = static_cast<uint16_t*>(a_hi);
    auto* lo_out = static_cast<uint16_t*>(a_lo);
    if (dtype == Dtype::BF16) {
        if (apply_relu2) {
            peel_pack_24_kernel<true, true><<<grid, block, 0, s>>>(a_in, hi_out, lo_out, e_hi, e_lo, tile_has_lo, m, k);
        } else {
            peel_pack_24_kernel<true, false><<<grid, block, 0, s>>>(a_in, hi_out, lo_out, e_hi, e_lo, tile_has_lo, m, k);
        }
    } else {
        if (apply_relu2) {
            peel_pack_24_kernel<false, true><<<grid, block, 0, s>>>(a_in, hi_out, lo_out, e_hi, e_lo, tile_has_lo, m, k);
        } else {
            peel_pack_24_kernel<false, false><<<grid, block, 0, s>>>(a_in, hi_out, lo_out, e_hi, e_lo, tile_has_lo, m, k);
        }
    }
}

void gemm(Dtype dtype,
          Mode mode,
          const void* a_hi,
          const uint32_t* e_hi,
          const void* a_lo,
          const uint32_t* e_lo,
          const uint8_t* tile_has_lo,
          const void* w_dense,
          float* y_out,
          int m,
          int n,
          int k,
          void* stream) {
    if (m <= 0 || n <= 0 || k <= 0 || (k & 31) != 0) return;
    const dim3 grid(static_cast<unsigned>((n + kBlockN - 1) / kBlockN),
                    static_cast<unsigned>((m + kBlockM - 1) / kBlockM), 1u);
    const dim3 block(kThreads, 1u, 1u);
    auto s = static_cast<cudaStream_t>(stream);
    const auto* hi_in = static_cast<const uint16_t*>(a_hi);
    const auto* lo_in = static_cast<const uint16_t*>(a_lo);
    const auto* w_in = static_cast<const uint16_t*>(w_dense);

    auto launch = [&]<bool IsBf16>() {
        switch (mode) {
            case Mode::Sparse1Pass:
                peelsp24_gemm_kernel<IsBf16, Mode::Sparse1Pass>
                    <<<grid, block, 0, s>>>(hi_in, e_hi, lo_in, e_lo, tile_has_lo, w_in, y_out, m, n, k);
                break;
            case Mode::Peeled2Pass:
                peelsp24_gemm_kernel<IsBf16, Mode::Peeled2Pass>
                    <<<grid, block, 0, s>>>(hi_in, e_hi, lo_in, e_lo, tile_has_lo, w_in, y_out, m, n, k);
                break;
            case Mode::Adaptive2Pass:
                peelsp24_gemm_kernel<IsBf16, Mode::Adaptive2Pass>
                    <<<grid, block, 0, s>>>(hi_in, e_hi, lo_in, e_lo, tile_has_lo, w_in, y_out, m, n, k);
                break;
        }
    };

    if (dtype == Dtype::BF16) {
        launch.template operator()<true>();
    } else {
        launch.template operator()<false>();
    }
}

void dense_ref_gemm(Dtype dtype,
                    const void* a_dense,
                    const void* w_dense,
                    float* y_out,
                    int m,
                    int n,
                    int k,
                    void* stream) {
    if (m <= 0 || n <= 0 || k <= 0 || (k & 31) != 0) return;
    const dim3 grid(static_cast<unsigned>((n + kBlockN - 1) / kBlockN),
                    static_cast<unsigned>((m + kBlockM - 1) / kBlockM), 1u);
    const dim3 block(kThreads, 1u, 1u);
    auto s = static_cast<cudaStream_t>(stream);
    const auto* a_in = static_cast<const uint16_t*>(a_dense);
    const auto* w_in = static_cast<const uint16_t*>(w_dense);
    if (dtype == Dtype::BF16) {
        dense_ref_gemm_kernel<true><<<grid, block, 0, s>>>(a_in, w_in, y_out, m, n, k);
    } else {
        dense_ref_gemm_kernel<false><<<grid, block, 0, s>>>(a_in, w_in, y_out, m, n, k);
    }
}

}  // namespace basalt::kernels::peelsp24

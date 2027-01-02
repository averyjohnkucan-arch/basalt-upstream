// src/kernels/cuda/native_mmvq_mx_sm120.cu - SM120 native block-scaled tensor-core decode/verify kernels:
//   1. Dual-E4M3 bit-exact int8 decomposition for MXFP8 (e4m3.e4m3) and MXFP4 (e2m1.e4m3)
//      using kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 with zero weight dequantization.
//   2. Outlier-peeling Ozaki-NVFP4 activation encoder and kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
//      GEMV reusing raw NVFP4 weight planes directly.
#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sm120_dual_basis.hpp"
#include "basalt/throw.hpp"
#include "mx_dual_e4m3.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace basalt::kernels {
namespace {

int device_cc_major(cudaStream_t stream) noexcept {
    static std::atomic<int> cache[cuda_launch::kMaxDevices];
    const int dev = cuda_launch::stream_device(stream);
    if (dev < 0 || dev >= cuda_launch::kMaxDevices) return 0;
    int v = cache[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj > 0) {
            v = maj;
            cache[dev].store(v, std::memory_order_release);
        } else {
            (void) cudaGetLastError();
        }
    }
    return v;
}

constexpr int kRowsPerBlock = 16;

struct alignas(16) OzakiBlock64 {
    uint4 lane_codes[4];  // t in 0..3: .x=codes0[t], .y=codes0[4+t], .z=codes1[t], .w=codes1[4+t]
    uint2 scales;         // .x=scales0 (4 UE4M3), .y=scales1 (4 UE4M3)
    uint2 pad;
};
static_assert(sizeof(OzakiBlock64) == 80, "OzakiBlock64 must be 80 bytes (16-byte aligned)");

constexpr std::size_t ozaki_gs_bytes(int ncols) {
    return (static_cast<std::size_t>(ncols) * sizeof(float) + 127u) & ~static_cast<std::size_t>(127u);
}

#if BASALT_SM120_BLOCK_SCALE_PTX

constexpr int kMx8Block = 132;  // 4 UE8M0 scales + 128 E4M3 codes
constexpr int kMx4Block = 17;   // 1 UE8M0 scale + 16 E2M1 nibble bytes

template <int WPB>
__device__ __forceinline__ uint32_t ld_mx_u32(const void* p) {
    if constexpr (WPB >= 16) {
        uint32_t v;
        asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
        return v;
    } else {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
}

__device__ __forceinline__ uint32_t ld_u32_safe(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return __ldg(reinterpret_cast<const uint32_t*>(p));
    const uint32_t b0 = __ldg(p);
    const uint32_t b1 = __ldg(p + 1);
    const uint32_t b2 = __ldg(p + 2);
    const uint32_t b3 = __ldg(p + 3);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

template <int CT, int WPB>
__device__ __forceinline__ void reduce_and_store_16(const float (&acc)[CT][4], float* __restrict__ y_base, int ncols,
                                                    int64_t y_col_stride, int row0, int col0, int tid, float* s_part,
                                                    const float* __restrict__ col_scales = nullptr,
                                                    float global_scale = 1.0f) {
    static_assert(WPB == 8 || WPB == 16 || WPB == 32);
    constexpr int kThreads = 32 * WPB;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break;
        if (ct > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
            s_part[(col * kRowsPerBlock + row) * (WPB + 1) + wp] = acc[ct][q];
        }
        __syncthreads();
        for (int idx = tid; idx < 8 * kRowsPerBlock; idx += kThreads) {
            const int row = idx & (kRowsPerBlock - 1), col = idx / kRowsPerBlock;
            const int gcol = col0 + 8 * ct + col;
            if (gcol >= ncols) continue;
            const float* p = s_part + (col * kRowsPerBlock + row) * (WPB + 1);
            float wv[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if constexpr (WPB == 8) {
                    wv[w] = p[w];
                } else if constexpr (WPB == 16) {
                    wv[w] = __fadd_rn(p[w], p[8 + w]);
                } else {
                    const float u0 = __fadd_rn(p[w], p[16 + w]);
                    const float u1 = __fadd_rn(p[8 + w], p[24 + w]);
                    wv[w] = __fadd_rn(u0, u1);
                }
            }
            const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
            const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
            float sum = __fadd_rn(r0, r1);
            if (col_scales) sum = __fmul_rn(sum, __fmul_rn(global_scale, col_scales[gcol]));
            y_base[static_cast<int64_t>(gcol) * y_col_stride + row0 + row] = sum;
        }
    }
}

#endif  // BASALT_SM120_BLOCK_SCALE_PTX

// -----------------------------------------------------------------------------
// 1. SM120 Dual-E4M3 MXFP8 MMVQ (block_mxfp8 weights, Q8_1 activations)
// -----------------------------------------------------------------------------

template <int CT, int WPB>
__global__ void __launch_bounds__(32 * WPB)
mx8_dual_e4m3_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X, float* __restrict__ Y, int n_in,
                     int n_out, int ncols) {
#if BASALT_SM120_BLOCK_SCALE_PTX
    __shared__ float s_part[8 * kRowsPerBlock * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = static_cast<int>(blockIdx.x) * kRowsPerBlock;
    const int col0 = static_cast<int>(blockIdx.y) * 8 * CT;
    const int nb = n_in / 32;
    const int64_t rb = static_cast<int64_t>(n_in / 128) * kMx8Block;
    const int64_t x_col_words = static_cast<int64_t>(nb) * 9;

    const uint8_t* wra = W + static_cast<int64_t>(row0 + g) * rb;
    const uint8_t* wrb = wra + 8 * rb;

    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = cg < ncols ? X + static_cast<int64_t>(cg) * x_col_words : nullptr;
        x0[ct] = c0 < ncols ? X + static_cast<int64_t>(c0) * x_col_words : nullptr;
        x1[ct] = c0 + 1 < ncols ? X + static_cast<int64_t>(c0 + 1) * x_col_words : nullptr;
    }

    float acc[CT][4] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 4
    for (int u = wp; u < nb; u += WPB) {
        const uint8_t* ba = wra + static_cast<int64_t>(u >> 2) * kMx8Block;
        const uint8_t* bb = wrb + static_cast<int64_t>(u >> 2) * kMx8Block;
        const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
        const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;

        const uint32_t ha = __ldg(ba + (u & 3));
        const uint32_t hb = __ldg(bb + (u & 3));
        const uint32_t wa0 = ld_mx_u32<WPB>(qa);
        const uint32_t wb0 = ld_mx_u32<WPB>(qb);
        const uint32_t wa1 = ld_mx_u32<WPB>(qa + 16);
        const uint32_t wb1 = ld_mx_u32<WPB>(qb + 16);

        uint32_t q0_arr[CT], q1_arr[CT];
        float d0_arr[CT], d1_arr[CT];
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;
            q0_arr[ct] = xg[ct] ? __ldg(xg[ct] + 9 * u + 1 + t) : 0u;
            q1_arr[ct] = xg[ct] ? __ldg(xg[ct] + 9 * u + 5 + t) : 0u;
            d0_arr[ct] =
                x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
            d1_arr[ct] =
                x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
        }

        const uint32_t mask_a = (ha == 0xFFu) ? 0u : 0xFFFFFFFFu;
        const uint32_t mask_b = (hb == 0xFFu) ? 0u : 0xFFFFFFFFu;
        const uint32_t sa_clean = (ha == 0xFFu) ? 127u : ha;
        const uint32_t sb_clean = (hb == 0xFFu) ? 127u : hb;

        uint32_t a[4];
        a[0] = wa0 & mask_a;
        a[1] = wb0 & mask_b;
        a[2] = wa1 & mask_a;
        a[3] = wb1 & mask_b;
        const uint32_t sfa = (t & 1) ? sb_clean : sa_clean;

#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;
            uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
            mxmma::s8x4_dual_e4m3(q0_arr[ct], b0_hi, b0_lo);
            mxmma::s8x4_dual_e4m3(q1_arr[ct], b1_hi, b1_lo);

            float c[4];
            mxmma::mma_mxfp8_k32(c, a, b0_hi, b1_hi, kZero, sfa, 127u);
            mxmma::mma_mxfp8_k32(c, a, b0_lo, b1_lo, c, sfa, 127u);

            acc[ct][0] = __fmaf_rn(d0_arr[ct], c[0], acc[ct][0]);
            acc[ct][1] = __fmaf_rn(d1_arr[ct], c[1], acc[ct][1]);
            acc[ct][2] = __fmaf_rn(d0_arr[ct], c[2], acc[ct][2]);
            acc[ct][3] = __fmaf_rn(d1_arr[ct], c[3], acc[ct][3]);
        }
    }

    reduce_and_store_16<CT, WPB>(acc, Y, ncols, static_cast<int64_t>(n_out), row0, col0, tid, s_part);
#else
    (void) W; (void) X; (void) Y; (void) n_in; (void) n_out; (void) ncols;
    __trap();
#endif
}

// -----------------------------------------------------------------------------
// 2. SM120 Dual-E4M3 MXFP4 MMVQ (ggml block_mxfp4 weights, Q8_1 activations)
// -----------------------------------------------------------------------------

template <int CT, int WPB>
__global__ void __launch_bounds__(32 * WPB)
mx4_dual_e4m3_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X, float* __restrict__ Y, int n_in,
                     int n_out, int ncols) {
#if BASALT_SM120_BLOCK_SCALE_PTX
    __shared__ float s_part[8 * kRowsPerBlock * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = static_cast<int>(blockIdx.x) * kRowsPerBlock;
    const int col0 = static_cast<int>(blockIdx.y) * 8 * CT;
    const int nb = n_in / 32;
    const int64_t rb = static_cast<int64_t>(nb) * kMx4Block;
    const int64_t x_col_words = static_cast<int64_t>(nb) * 9;

    const uint8_t* wra = W + static_cast<int64_t>(row0 + g) * rb;
    const uint8_t* wrb = wra + 8 * rb;

    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = cg < ncols ? X + static_cast<int64_t>(cg) * x_col_words : nullptr;
        x0[ct] = c0 < ncols ? X + static_cast<int64_t>(c0) * x_col_words : nullptr;
        x1[ct] = c0 + 1 < ncols ? X + static_cast<int64_t>(c0 + 1) * x_col_words : nullptr;
    }

    float acc[CT][4] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 4
    for (int u = wp; u < nb; u += WPB) {
        const uint8_t* ba = wra + static_cast<int64_t>(u) * kMx4Block;
        const uint8_t* bb = wrb + static_cast<int64_t>(u) * kMx4Block;

        const uint32_t ha = __ldg(ba);
        const uint32_t hb = __ldg(bb);
        const uint32_t xa = ld_u32_safe(ba + 1 + 4 * t);
        const uint32_t xb = ld_u32_safe(bb + 1 + 4 * t);

        uint32_t q0_arr[CT], q1_arr[CT];
        float d0_arr[CT], d1_arr[CT];
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;
            q0_arr[ct] = xg[ct] ? __ldg(xg[ct] + 9 * u + 1 + t) : 0u;
            q1_arr[ct] = xg[ct] ? __ldg(xg[ct] + 9 * u + 5 + t) : 0u;
            d0_arr[ct] =
                x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
            d1_arr[ct] =
                x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
        }

        const uint32_t mask_a = (ha == 0xFFu) ? 0u : 0x3C3C3C3Cu;
        const uint32_t mask_b = (hb == 0xFFu) ? 0u : 0x3C3C3C3Cu;
        const uint32_t sa_clean = (ha == 0xFFu) ? 127u : ha;
        const uint32_t sb_clean = (hb == 0xFFu) ? 127u : hb;

        uint32_t a[4];
        a[0] = (xa << 2) & mask_a;  // low nibbles (k = 4t..4t+3) in bits 5..2
        a[1] = (xb << 2) & mask_b;
        a[2] = (xa >> 2) & mask_a;  // high nibbles (k = 16+4t..16+4t+3) in bits 5..2
        a[3] = (xb >> 2) & mask_b;
        const uint32_t sfa = (t & 1) ? sb_clean : sa_clean;

#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;
            uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
            mxmma::s8x4_dual_e4m3(q0_arr[ct], b0_hi, b0_lo);
            mxmma::s8x4_dual_e4m3(q1_arr[ct], b1_hi, b1_lo);

            float c[4];
            mxmma::mma_mxfp4_e2m1_e4m3_k32(c, a, b0_hi, b1_hi, kZero, sfa, 127u);
            mxmma::mma_mxfp4_e2m1_e4m3_k32(c, a, b0_lo, b1_lo, c, sfa, 127u);

            acc[ct][0] = __fmaf_rn(d0_arr[ct], c[0], acc[ct][0]);
            acc[ct][1] = __fmaf_rn(d1_arr[ct], c[1], acc[ct][1]);
            acc[ct][2] = __fmaf_rn(d0_arr[ct], c[2], acc[ct][2]);
            acc[ct][3] = __fmaf_rn(d1_arr[ct], c[3], acc[ct][3]);
        }
    }

    reduce_and_store_16<CT, WPB>(acc, Y, ncols, static_cast<int64_t>(n_out), row0, col0, tid, s_part);
#else
    (void) W; (void) X; (void) Y; (void) n_in; (void) n_out; (void) ncols;
    __trap();
#endif
}

// -----------------------------------------------------------------------------
// 3. Outlier-Peeling Ozaki-NVFP4 Activation Encoder + SM120 mxf4nvf4 GEMV
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
ozaki_nvfp4_encode_kernel(const float* __restrict__ x, float* __restrict__ gs_out, OzakiBlock64* __restrict__ blocks,
                          int n_in) {
#if BASALT_SM120_BLOCK_SCALE_PTX
    __shared__ float s_warp_max[8];
    __shared__ float s_inv_gs;

    const int c = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31;
    const float* x_row = x + static_cast<int64_t>(c) * n_in;
    const int nb64 = n_in / 64;

    // Pass 1: per-token amax -> global scale gs = amax / (6 * 448) so Term 0 uses top of UE4M3 range
    // and Term 1 retains the full 2^17x UE4M3 dynamic range below it to peel non-outlier channels.
    float local_max = 0.0f;
    for (int i = tid; i < n_in / 2; i += 256) {
        const float2 v = *reinterpret_cast<const float2*>(x_row + 2 * i);
        local_max = fmaxf(local_max, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    if (lane == 0) s_warp_max[wp] = local_max;
    __syncthreads();
    if (wp == 0) {
        float m = lane < 8 ? s_warp_max[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o >= 1; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) {
            const float gs = (isfinite(m) && m > 1e-30f) ? m * (1.0f / (6.0f * 448.0f)) : 1.0f;
            const float raw_inv_gs = (isfinite(m) && m > 1e-30f && gs > 0.0f) ? 1.0f / gs : 0.0f;
            gs_out[c] = gs;
            s_inv_gs = isfinite(raw_inv_gs) ? raw_inv_gs : 0.0f;
        }
    }
    __syncthreads();
    const float inv_gs = s_inv_gs;

    // Pass 2: one warp per 64-element block (4 groups of 16, 8 lanes per group, 2 elements per lane).
    OzakiBlock64* row_blocks = blocks + static_cast<size_t>(c) * nb64;
    for (int kb = wp; kb < nb64; kb += 8) {
        const float2 uv = *reinterpret_cast<const float2*>(x_row + 64 * kb + 2 * lane);
        const float u0 = uv.x * inv_gs;
        const float u1 = uv.y * inv_gs;

        // Term 0: coarse / outlier-capturing E2M1 + independent UE4M3 scale per 16 elements
        float a0 = fmaxf(fabsf(u0), fabsf(u1));
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 4));
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 2));
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 1));
        const __nv_fp8_storage_t s0_u8 = __nv_cvt_float_to_fp8(a0 * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float s0_f = __half2float(__half(__nv_cvt_fp8_to_halfraw(s0_u8, __NV_E4M3)));
        const float inv_s0 = s0_f > 0.0f ? 1.0f / s0_f : 0.0f;
        const uint32_t c0 = mxmma::cvt_f32x2_e2m1x2(u0 * inv_s0, u1 * inv_s0);
        const float2 q0 = mxmma::cvt_e2m1x2_f32x2(c0);

        // Term 1: outlier-peeled residual E2M1 + independent UE4M3 scale per 16 elements
        const float r0 = __fmaf_rn(-s0_f, q0.x, u0);
        const float r1 = __fmaf_rn(-s0_f, q0.y, u1);
        float a1 = fmaxf(fabsf(r0), fabsf(r1));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 4));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 2));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 1));
        const __nv_fp8_storage_t s1_u8 = __nv_cvt_float_to_fp8(a1 * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float s1_f = __half2float(__half(__nv_cvt_fp8_to_halfraw(s1_u8, __NV_E4M3)));
        const float inv_s1 = s1_f > 0.0f ? 1.0f / s1_f : 0.0f;
        const uint32_t c1 = mxmma::cvt_f32x2_e2m1x2(r0 * inv_s1, r1 * inv_s1);

        // Pack 4 consecutive bytes per uint32_t across lanes 4*w .. 4*w + 3, then pair w=t and w=4+t into one uint4
        const uint32_t c0_1 = __shfl_down_sync(0xffffffffu, c0, 1);
        const uint32_t c0_2 = __shfl_down_sync(0xffffffffu, c0, 2);
        const uint32_t c0_3 = __shfl_down_sync(0xffffffffu, c0, 3);
        const uint32_t c1_1 = __shfl_down_sync(0xffffffffu, c1, 1);
        const uint32_t c1_2 = __shfl_down_sync(0xffffffffu, c1, 2);
        const uint32_t c1_3 = __shfl_down_sync(0xffffffffu, c1, 3);
        const uint32_t w0 = c0 | (c0_1 << 8) | (c0_2 << 16) | (c0_3 << 24);
        const uint32_t w1 = c1 | (c1_1 << 8) | (c1_2 << 16) | (c1_3 << 24);
        const uint32_t w0_hi = __shfl_xor_sync(0xffffffffu, w0, 16);
        const uint32_t w1_hi = __shfl_xor_sync(0xffffffffu, w1, 16);
        if (lane < 16 && (lane & 3) == 0) {
            row_blocks[kb].lane_codes[lane >> 2] = make_uint4(w0, w0_hi, w1, w1_hi);
        }

        const uint32_t sc0_0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(s0_u8), 0);
        const uint32_t sc0_1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(s0_u8), 8);
        const uint32_t sc0_2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(s0_u8), 16);
        const uint32_t sc0_3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(s0_u8), 24);
        const uint32_t sc1_0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(s1_u8), 0);
        const uint32_t sc1_1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(s1_u8), 8);
        const uint32_t sc1_2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(s1_u8), 16);
        const uint32_t sc1_3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(s1_u8), 24);
        if (lane == 0) {
            row_blocks[kb].scales = make_uint2(sc0_0 | (sc0_1 << 8) | (sc0_2 << 16) | (sc0_3 << 24),
                                               sc1_0 | (sc1_1 << 8) | (sc1_2 << 16) | (sc1_3 << 24));
        }
    }
#else
    (void) x; (void) gs_out; (void) blocks; (void) n_in;
    __trap();
#endif
}

template <int CT, int WPB>
__global__ void __launch_bounds__(32 * WPB)
ozaki_nvfp4_gemv_kernel(const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
                        const float* __restrict__ w_scale, const float* __restrict__ gs,
                        const OzakiBlock64* __restrict__ x_blocks, float* __restrict__ Y, int n_in, int n_out,
                        int ncols) {
#if BASALT_SM120_BLOCK_SCALE_PTX
    __shared__ float s_part[8 * kRowsPerBlock * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = static_cast<int>(blockIdx.x) * kRowsPerBlock;
    const int col0 = static_cast<int>(blockIdx.y) * 8 * CT;
    const int nb64 = n_in / 64;
    const int64_t code_row_bytes = n_in / 2;

    const uint8_t* wra = w_codes + static_cast<int64_t>(row0 + g) * code_row_bytes;
    const uint8_t* wrb = wra + 8 * code_row_bytes;
    const int sfa_row = row0 + g + ((t & 1) << 3);

    const OzakiBlock64* xg[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g;
        xg[ct] = cg < ncols ? x_blocks + static_cast<size_t>(cg) * nb64 : nullptr;
    }

    float acc[CT][4] = {};

#pragma unroll 4
    for (int kb = wp; kb < nb64; kb += WPB) {
        const uint32_t* pa = reinterpret_cast<const uint32_t*>(wra + kb * 32);
        const uint32_t* pb = reinterpret_cast<const uint32_t*>(wrb + kb * 32);
        uint32_t a[4];
        a[0] = ld_mx_u32<WPB>(pa + t);
        a[1] = ld_mx_u32<WPB>(pb + t);
        a[2] = ld_mx_u32<WPB>(pa + 4 + t);
        a[3] = ld_mx_u32<WPB>(pb + 4 + t);
        const uint32_t sfa =
            __ldg(reinterpret_cast<const uint32_t*>(w_scales + nvfp4p::scale_index(sfa_row, 4 * kb, n_in)));

        uint4 xc[CT];
        uint2 xs[CT];
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;
            if (xg[ct]) {
                const OzakiBlock64* blk = xg[ct] + kb;
                xc[ct] = __ldg(&blk->lane_codes[t]);
                xs[ct] = __ldg(&blk->scales);
            } else {
                xc[ct] = make_uint4(0u, 0u, 0u, 0u);
                xs[ct] = make_uint2(0u, 0u);
            }
        }

#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;
            // Reuse raw E2M1 weight registers a[0..3] and sfa directly across both Ozaki terms.
            mxmma::mma_nvfp4_k64(acc[ct], a, xc[ct].x, xc[ct].y, acc[ct], sfa, xs[ct].x);
            mxmma::mma_nvfp4_k64(acc[ct], a, xc[ct].z, xc[ct].w, acc[ct], sfa, xs[ct].y);
        }
    }

    const float ws = w_scale ? *w_scale : 1.0f;
    reduce_and_store_16<CT, WPB>(acc, Y, ncols, static_cast<int64_t>(n_out), row0, col0, tid, s_part, gs, ws);
#else
    (void) w_codes; (void) w_scales; (void) w_scale; (void) gs; (void) x_blocks; (void) Y;
    (void) n_in; (void) n_out; (void) ncols;
    __trap();
#endif
}

}  // namespace

void mx8_dual_e4m3_sm120(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                         void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    const cuda_launch::DeviceAttrs dev = cuda_launch::device_attrs(s);

    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const dim3 grid(static_cast<unsigned>(row_blocks), static_cast<unsigned>(y_tiles));
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const int blocks = row_blocks * y_tiles;
    const bool wide_32w = ct <= 2 && nb >= 128 && dev.sms > 0 && blocks <= dev.sms;
    const bool mid_16w = ct <= 2 && dev.sms > 0 && ((blocks <= 2 * dev.sms && nb >= 48) || nb >= 96);

    if (ct == 1) {
        if (wide_32w) launch_pdl(mx8_dual_e4m3_kernel<1, 32>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
        else if (mid_16w) launch_pdl(mx8_dual_e4m3_kernel<1, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
        else launch_pdl(mx8_dual_e4m3_kernel<1, 8>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
    } else if (ct == 2) {
        if (wide_32w) launch_pdl(mx8_dual_e4m3_kernel<2, 32>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
        else if (mid_16w) launch_pdl(mx8_dual_e4m3_kernel<2, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
        else launch_pdl(mx8_dual_e4m3_kernel<2, 8>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
    } else {
        launch_pdl(mx8_dual_e4m3_kernel<4, 8>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("native_mxfp8_mmvq_dual_e4m3 launch: %s", cudaGetErrorString(e));
}

void native_mxfp4_mmvq_dual_e4m3(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                                 void* stream) {
    if (n_in <= 0 || n_in % 32 != 0)
        basalt::throw_invalid("native_mxfp4_mmvq_dual_e4m3 requires n_in a positive multiple of 32");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        basalt::throw_invalid("native_mxfp4_mmvq_dual_e4m3 requires n_out a positive multiple of 16");
    if (ncols <= 0) basalt::throw_invalid("native_mxfp4_mmvq_dual_e4m3 requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0u)
        basalt::throw_invalid("native_mxfp4_mmvq_dual_e4m3: null or misaligned pointer");

    const auto s = static_cast<cudaStream_t>(stream);
    if (device_cc_major(s) < 12) basalt::throw_runtime("native_mxfp4_mmvq_dual_e4m3 requires compute capability >= 12.0");
    const cuda_launch::DeviceAttrs dev = cuda_launch::device_attrs(s);

    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const dim3 grid(static_cast<unsigned>(row_blocks), static_cast<unsigned>(y_tiles));
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const int blocks = row_blocks * y_tiles;
    const bool wide_32w = ct <= 2 && nb >= 128 && dev.sms > 0 && blocks <= dev.sms;
    const bool mid_16w = ct <= 2 && dev.sms > 0 && ((blocks <= 2 * dev.sms && nb >= 48) || nb >= 96);

    if (ct == 1) {
        if (wide_32w) launch_pdl(mx4_dual_e4m3_kernel<1, 32>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
        else if (mid_16w) launch_pdl(mx4_dual_e4m3_kernel<1, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
        else launch_pdl(mx4_dual_e4m3_kernel<1, 8>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
    } else if (ct == 2) {
        if (wide_32w) launch_pdl(mx4_dual_e4m3_kernel<2, 32>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
        else if (mid_16w) launch_pdl(mx4_dual_e4m3_kernel<2, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
        else launch_pdl(mx4_dual_e4m3_kernel<2, 8>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
    } else {
        launch_pdl(mx4_dual_e4m3_kernel<4, 8>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("native_mxfp4_mmvq_dual_e4m3 launch: %s", cudaGetErrorString(e));
}

std::size_t ozaki_nvfp4_act_bytes(int n_in, int ncols) {
    if (n_in <= 0 || n_in % 64 != 0) basalt::throw_invalid("ozaki_nvfp4_act_bytes requires n_in a positive multiple of 64");
    if (ncols <= 0) basalt::throw_invalid("ozaki_nvfp4_act_bytes requires ncols > 0");
    return ozaki_gs_bytes(ncols) + static_cast<std::size_t>(ncols) * static_cast<std::size_t>(n_in / 64) * sizeof(OzakiBlock64);
}

void ozaki_nvfp4_encode_act(const float* x, void* ozaki_act, int n_in, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 64 != 0) basalt::throw_invalid("ozaki_nvfp4_encode_act requires n_in a positive multiple of 64");
    if (ncols <= 0) basalt::throw_invalid("ozaki_nvfp4_encode_act requires ncols > 0");
    if (!x || !ozaki_act || (reinterpret_cast<uintptr_t>(x) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(ozaki_act) & 15u) != 0u)
        basalt::throw_invalid("ozaki_nvfp4_encode_act: null or misaligned pointer");

    const auto s = static_cast<cudaStream_t>(stream);
    if (device_cc_major(s) < 12) basalt::throw_runtime("ozaki_nvfp4_encode_act requires compute capability >= 12.0");
    auto* base = static_cast<uint8_t*>(ozaki_act);
    auto* gs = reinterpret_cast<float*>(base);
    auto* blocks = reinterpret_cast<OzakiBlock64*>(base + ozaki_gs_bytes(ncols));
    ozaki_nvfp4_encode_kernel<<<static_cast<unsigned>(ncols), 256u, 0, s>>>(x, gs, blocks, n_in);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("ozaki_nvfp4_encode_act launch: %s", cudaGetErrorString(e));
}

void ozaki_nvfp4_gemv(const void* w_planes, const float* w_scale, const void* ozaki_act, float* y, int n_in, int n_out,
                      int ncols, void* stream) {
    if (n_in <= 0 || n_in % 64 != 0) basalt::throw_invalid("ozaki_nvfp4_gemv requires n_in a positive multiple of 64");
    if (n_out <= 0 || n_out % 128 != 0) basalt::throw_invalid("ozaki_nvfp4_gemv requires n_out a positive multiple of 128");
    if (ncols <= 0) basalt::throw_invalid("ozaki_nvfp4_gemv requires ncols > 0");
    if (!w_planes || !ozaki_act || !y || (reinterpret_cast<uintptr_t>(w_planes) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(ozaki_act) & 15u) != 0u || (reinterpret_cast<uintptr_t>(y) & 3u) != 0u)
        basalt::throw_invalid("ozaki_nvfp4_gemv: null or misaligned pointer");

    const auto s = static_cast<cudaStream_t>(stream);
    if (device_cc_major(s) < 12) basalt::throw_runtime("ozaki_nvfp4_gemv requires compute capability >= 12.0");
    const cuda_launch::DeviceAttrs dev = cuda_launch::device_attrs(s);

    const auto* w_codes = static_cast<const uint8_t*>(w_planes);
    const uint8_t* w_scales = w_codes + nvfp4p::scale_offset(n_out, n_in);
    const auto* act_base = static_cast<const uint8_t*>(ozaki_act);
    const auto* gs = reinterpret_cast<const float*>(act_base);
    const auto* x_blocks = reinterpret_cast<const OzakiBlock64*>(act_base + ozaki_gs_bytes(ncols));

    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb64 = n_in / 64;
    const dim3 grid(static_cast<unsigned>(row_blocks), static_cast<unsigned>(y_tiles));
    const int blocks = row_blocks * y_tiles;
    const bool wide_32w = ct == 1 && nb64 >= 64 && dev.sms > 0 && blocks <= dev.sms;
    const bool mid_16w = (ct == 1 && dev.sms > 0 && ((blocks <= 2 * dev.sms && nb64 >= 32) || nb64 >= 48)) ||
                         (ct == 2 && dev.sms > 0 && nb64 >= 64);

    if (ct == 1) {
        if (wide_32w)
            launch_pdl(ozaki_nvfp4_gemv_kernel<1, 32>, grid, dim3(1024), 0, s, w_codes, w_scales, w_scale, gs, x_blocks,
                       y, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(ozaki_nvfp4_gemv_kernel<1, 16>, grid, dim3(512), 0, s, w_codes, w_scales, w_scale, gs, x_blocks,
                       y, n_in, n_out, ncols);
        else
            launch_pdl(ozaki_nvfp4_gemv_kernel<1, 8>, grid, dim3(256), 0, s, w_codes, w_scales, w_scale, gs, x_blocks,
                       y, n_in, n_out, ncols);
    } else if (ct == 2) {
        if (mid_16w)
            launch_pdl(ozaki_nvfp4_gemv_kernel<2, 16>, grid, dim3(512), 0, s, w_codes, w_scales, w_scale, gs, x_blocks,
                       y, n_in, n_out, ncols);
        else
            launch_pdl(ozaki_nvfp4_gemv_kernel<2, 8>, grid, dim3(256), 0, s, w_codes, w_scales, w_scale, gs, x_blocks,
                       y, n_in, n_out, ncols);
    } else {
        launch_pdl(ozaki_nvfp4_gemv_kernel<4, 8>, grid, dim3(256), 0, s, w_codes, w_scales, w_scale, gs, x_blocks, y,
                   n_in, n_out, ncols);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("ozaki_nvfp4_gemv launch: %s", cudaGetErrorString(e));
}

}  // namespace basalt::kernels

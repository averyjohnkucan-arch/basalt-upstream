#pragma once
// src/kernels/cuda/mx_dual_e4m3.cuh - bit-exact int8 -> (e4m3_hi, e4m3_lo) decomposition and SM120 block-scaled
// tensor-core MMA primitives for Dual-E4M3 (MXFP8 / MXFP4) and Ozaki-NVFP4 decode/verify kernels.

#include "mx_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace basalt::kernels::mxmma {

/// Bit-exact decomposition of four packed signed int8 values in `q` into two packed E4M3 words (`hi`, `lo`):
/// for every signed int8 value v in [-128, 127], |v - e4m3(v)| <= 4 and every integer in [-16, 16] is exact in E4M3,
/// so e4m3(hi_i) + e4m3(lo_i) == float(v_i) with zero error for all 256 int8 values.
__device__ __forceinline__ void s8x4_dual_e4m3(uint32_t q, uint32_t& hi, uint32_t& lo) {
    uint32_t h0_u, h1_u;
    s8x4_half2(q, h0_u, h1_u);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&h0_u);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&h1_u);

    const __nv_fp8x2_storage_t hi0 = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h0), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi1 = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h1), __NV_SATFINITE, __NV_E4M3);
    hi = static_cast<uint32_t>(hi0) | (static_cast<uint32_t>(hi1) << 16);

    const __half2_raw hi0_hr = __nv_cvt_fp8x2_to_halfraw2(hi0, __NV_E4M3);
    const __half2_raw hi1_hr = __nv_cvt_fp8x2_to_halfraw2(hi1, __NV_E4M3);
    const __half2 r0 = __hsub2(h0, *reinterpret_cast<const __half2*>(&hi0_hr));
    const __half2 r1 = __hsub2(h1, *reinterpret_cast<const __half2*>(&hi1_hr));

    const __nv_fp8x2_storage_t lo0 = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&r0), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t lo1 = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&r1), __NV_SATFINITE, __NV_E4M3);
    lo = static_cast<uint32_t>(lo0) | (static_cast<uint32_t>(lo1) << 16);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define BASALT_SM120_BLOCK_SCALE_PTX 1
#else
#define BASALT_SM120_BLOCK_SCALE_PTX 0
#endif

#if BASALT_SM120_BLOCK_SCALE_PTX

/// SM120 block-scaled MMA: d = (A * sfa) * (B * sfb) + c on m16n8k32 with E4M3 weights (A), E4M3 activations (B),
/// and UE8M0 block scales (1 scale per 32 elements, scale_vec::1X, byte 0, tid 0).
__device__ __forceinline__ void mma_mxfp8_k32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                              const float (&c)[4], uint32_t sfa, uint32_t sfb) {
    constexpr unsigned short kBid = 0;
    constexpr unsigned short kTid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, {%14}, {%15,%16}, {%17}, {%18,%19};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
                   "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}

/// SM120 block-scaled MMA: d = (A * sfa) * (B * sfb) + c on m16n8k32 with E2M1 weights (A, each 4-bit code in bits
/// 5..2 of its byte) and E4M3 activations (B), UE8M0 block scales (scale_vec::1X, byte 0, tid 0).
__device__ __forceinline__ void mma_mxfp4_e2m1_e4m3_k32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                                        const float (&c)[4], uint32_t sfa, uint32_t sfb) {
    constexpr unsigned short kBid = 0;
    constexpr unsigned short kTid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, {%14}, {%15,%16}, {%17}, {%18,%19};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
                   "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}

/// SM120 block-scaled MMA: d = (A * sfa) * (B * sfb) + c on m16n8k64 with packed E2M1 operands (low nibble = even k,
/// high nibble = odd k) and UE4M3 block scales (4 scales per 64 elements, scale_vec::4X).
__device__ __forceinline__ void mma_nvfp4_k64(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                              const float (&c)[4], uint32_t sfa, uint32_t sfb) {
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, {%14}, {%15,%16}, {%17}, {%18,%19};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
                   "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}

/// Convert two floats (lo, hi) to one packed E2M1x2 byte (lo in low nibble, hi in high nibble).
__device__ __forceinline__ uint32_t cvt_f32x2_e2m1x2(float lo, float hi) {
    unsigned short out;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(out)
        : "f"(lo), "f"(hi));
    return static_cast<uint32_t>(out & 0xFFu);
}

/// Decode one packed E2M1x2 byte (low nibble -> .x, high nibble -> .y) to float2 exactly via f16x2.
__device__ __forceinline__ float2 cvt_e2m1x2_f32x2(uint32_t byte_val) {
    unsigned h2_u;
    const unsigned short s = static_cast<unsigned short>(byte_val & 0xFFu);
    asm("{ .reg .b8 b; cvt.u8.u16 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }"
        : "=r"(h2_u)
        : "h"(s));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
}

#endif  // BASALT_SM120_BLOCK_SCALE_PTX

}  // namespace basalt::kernels::mxmma

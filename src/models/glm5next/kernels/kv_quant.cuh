// src/models/glm5next/kernels/kv_quant.cuh - block-scaled FP8 (E4M3 + UE8M0/32) and NVFP4 (E2M1 + E4M3/16)
// cache row writers and readers for glm5next MLA latents and DSA pooled indexer keys.
// Mirrors basalt::models::deepseek41::rows (src/models/deepseek41/kernels/cache_rows.cuh).
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::glm5next::kvq {

// 2^ceil(log2(x)) for a positive normal x
__device__ __forceinline__ float pow2_ceil(float x) {
    const uint32_t b = __float_as_uint(x);
    const int e = (int) ((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return __uint_as_float((uint32_t) (e + 127) << 23);
}

// Nearest E4M3 code, ties to even, saturated at +-448
__device__ __forceinline__ uint32_t e4m3_code(float v) {
    return (uint32_t) __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float e4m3_value(uint32_t q) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) q, __NV_E4M3)));
}

// Nearest E2M1 code (magnitudes 0 .5 1 1.5 2 3 4 6 as 0..7, bit 3 sign), ties to even
__device__ __forceinline__ uint32_t e2m1_code(float v) {
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return m | ((__float_as_uint(v) >> 31) << 3);
}

// E2M1 code value * 2^-14 (exact in fp16)
__device__ __forceinline__ float e2m1_value14(uint32_t c) {
    return __half2float(__ushort_as_half((unsigned short) (((c & 8u) << 12) | ((c & 7u) << 9))));
}

// UE8M0 scale byte: 2^(b - 127)
__device__ __forceinline__ float ue8m0_value(uint32_t b) { return __uint_as_float(b << 23); }

// Largest magnitude over `group` consecutive lanes of a warp (group a power of two <= 32)
__device__ __forceinline__ float group_amax(float v, int group) {
    float a = fabsf(v);
    for (int o = group / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    return a;
}

// Block-scaled FP8: E4M3 with UE8M0 power-of-two scale per 32 values.
// Codes at row[c], scales at row[d + c / 32]. Requires full warps; lanes with c >= d pass v = 0.0f.
__device__ __forceinline__ void put_fp8(float v, int c, int d, uint8_t* row) {
    const float s = pow2_ceil(fmaxf(group_amax(v, 32), 1e-4f) * (1.0f / 448.0f));
    if (c < d) row[c] = (uint8_t) e4m3_code(fminf(fmaxf(v / s, -448.0f), 448.0f));
    if ((c & 31) == 0 && c < d) row[d + c / 32] = (uint8_t) (__float_as_uint(s) >> 23);
}

// Pack E2M1 nibble pairs: even value in low nibble of byte c / 2
__device__ __forceinline__ void put_e2m1(uint32_t code, int c, int d, uint8_t* row) {
    const uint32_t hi = __shfl_down_sync(0xffffffffu, code, 1);
    if ((c & 1) == 0 && c < d) row[c / 2] = (uint8_t) (code | (hi << 4));
}

// Block-scaled NVFP4: E2M1 with E4M3 scale per 16 values.
// Codes at row[c / 2], scales at row[d / 2 + c / 16]. Requires full warps; lanes with c >= d pass v = 0.0f.
__device__ __forceinline__ void put_fp4(float v, int c, int d, uint8_t* row) {
    const uint32_t sc = e4m3_code(fmaxf(group_amax(v, 16), 6.0f * 0.001953125f) / 6.0f);
    const float s = e4m3_value(sc);
    put_e2m1(e2m1_code(fminf(fmaxf(v / s, -6.0f), 6.0f)), c, d, row);
    if ((c & 15) == 0 && c < d) row[d / 2 + c / 16] = (uint8_t) sc;
}

// Decode n (2 or 4) E4M3 codes with a UE8M0 scale byte
template <int n>
__device__ __forceinline__ void fp8_values(uint32_t codes, uint32_t scale, float* k) {
    const float s = ue8m0_value(scale);
#pragma unroll
    for (int i = 0; i < n; i += 2) {
        const __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) ((codes >> (8 * i)) & 0xffffu), __NV_E4M3));
        const float2 f = __half22float2(h);
        k[i] = f.x * s;
        k[i + 1] = f.y * s;
    }
}

// Decode n (2, 4, or 8) E2M1 codes with an E4M3 scale byte
template <int n>
__device__ __forceinline__ void fp4_values(uint32_t codes, uint32_t scale, float* k) {
    const __half2 s = __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) scale, __NV_E4M3)));
    const uint32_t lo = codes & 0x0f0f0f0fu, hi = (codes >> 4) & 0x0f0f0f0fu;
    const uint32_t l = ((lo & 0x07070707u) << 1) | ((lo & 0x08080808u) << 4);
    const uint32_t h = ((hi & 0x07070707u) << 1) | ((hi & 0x08080808u) << 4);
    const uint32_t a = __byte_perm(l, h, 0x5140), b = __byte_perm(l, h, 0x7362);
#pragma unroll
    for (int p = 0; p < n / 2; ++p) {
        const uint32_t bits = __byte_perm(p < 2 ? a : b, 0u, (p & 1) ? 0x3424 : 0x1404);
        const float2 f = __half22float2(__hmul2(__hmul2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(16384.0f)), s));
        k[2 * p] = f.x;
        k[2 * p + 1] = f.y;
    }
}

}  // namespace basalt::models::glm5next::kvq

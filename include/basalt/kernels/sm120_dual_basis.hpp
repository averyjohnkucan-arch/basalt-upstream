#pragma once
// include/basalt/kernels/sm120_dual_basis.hpp - SM120 native block-scaled tensor-core decode/verify paths:
//   1. Dual-E4M3 bit-exact int8 activation decomposition for MXFP8 (e4m3.e4m3) and MXFP4 (e2m1.e4m3)
//      using kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 with zero weight dequantization.
//   2. Outlier-peeling Ozaki-NVFP4 two-term activation encoder and kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
//      GEMV reusing raw NVFP4 weight planes (nvfp4p) directly.

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Decode an OCP E4M3 byte (1 sign, 4 exponent bias 7, 3 mantissa; 0x7F/0xFF NaN -> 0.0f) to float on host.
inline float e4m3_to_f32_host(uint8_t b) noexcept {
    const int e = (b >> 3) & 0xF;
    const int m = b & 0x7;
    if (e == 15 && m == 7) return 0.0f;
    float v = 0.0f;
    if (e == 0) {
        v = static_cast<float>(m) * (1.0f / 512.0f);
    } else {
        const float base = 1.0f + static_cast<float>(m) * 0.125f;
        const int exp = e - 7;
        v = exp >= 0 ? base * static_cast<float>(1 << exp) : base / static_cast<float>(1 << (-exp));
    }
    return (b & 0x80u) ? -v : v;
}

/// Round a finite float in [-448, 448] to nearest-even OCP E4M3 byte on host.
inline uint8_t f32_to_e4m3_rn_host(float x) noexcept {
    if (x == 0.0f) return 0u;
    const uint8_t sign = x < 0.0f ? 0x80u : 0x00u;
    const float ax = std::fabs(x);
    uint8_t best = 0u;
    float best_err = 1e30f;
    for (int code = 0; code < 127; ++code) {
        const float v = e4m3_to_f32_host(static_cast<uint8_t>(code));
        const float err = std::fabs(ax - v);
        if (err < best_err || (err == best_err && ((code & 1) == 0))) {
            best_err = err;
            best = static_cast<uint8_t>(code);
        }
    }
    return static_cast<uint8_t>(sign | best);
}

/// Bit-exact decomposition of signed int8 q in [-128, 127] into two OCP E4M3 codes (hi, lo)
/// such that e4m3_to_f32(hi) + e4m3_to_f32(lo) == float(q) with zero error for all 256 inputs.
inline void decompose_int8_dual_e4m3_host(int8_t q, uint8_t& hi, uint8_t& lo) noexcept {
    const float fq = static_cast<float>(q);
    hi = f32_to_e4m3_rn_host(fq);
    const float rem = fq - e4m3_to_f32_host(hi);
    lo = f32_to_e4m3_rn_host(rem);
}

/// SM120 Dual-E4M3 native block-scaled MXFP8 MMVQ (block_mxfp8 weights, Q8_1 activations).
/// Falls back to native_mxfp8_mmvq on architectures < sm_120.
/// n_in: positive multiple of 128; n_out: positive multiple of 16; ncols >= 1.
void native_mxfp8_mmvq_dual_e4m3(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                                 void* stream);

/// SM120 Dual-E4M3 native block-scaled MXFP4 MMVQ (ggml block_mxfp4 weights, 17 B / 32 vals; Q8_1 activations).
/// n_in: positive multiple of 32; n_out: positive multiple of 16; ncols >= 1.
void native_mxfp4_mmvq_dual_e4m3(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                                 void* stream);

/// Byte size of the Ozaki-NVFP4 two-term encoded activation buffer for ncols tokens of length n_in (multiple of 64).
std::size_t ozaki_nvfp4_act_bytes(int n_in, int ncols);

/// Encode FP32 activations x[ncols][n_in] into two independent UE4M3-scaled E2M1 streams (outlier-peeling Ozaki-NVFP4).
/// n_in: positive multiple of 64; ncols >= 1; ozaki_act: 16-byte aligned, ozaki_nvfp4_act_bytes(n_in, ncols) bytes.
void ozaki_nvfp4_encode_act(const float* x, void* ozaki_act, int n_in, int ncols, void* stream);

/// SM120 Ozaki-NVFP4 GEMV: raw NVFP4 weight planes (nvfp4p, [n_out][n_in]) with device scalar w_scale (may be null for 1.0)
/// times ozaki_act encoded by ozaki_nvfp4_encode_act, writing y[ncols][n_out].
/// n_in: positive multiple of 64; n_out: positive multiple of 128; ncols >= 1.
void ozaki_nvfp4_gemv(const void* w_planes, const float* w_scale, const void* ozaki_act, float* y, int n_in, int n_out,
                      int ncols, void* stream);

}  // namespace basalt::kernels

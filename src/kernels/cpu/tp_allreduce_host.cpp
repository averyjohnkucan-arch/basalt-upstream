// src/kernels/cpu/tp_allreduce_host.cpp - Portable scalar bit-exact CPU FP16 host all-reduce and runtime dispatch.
//
// Compiled with baseline flags (no AVX2/AVX-512) so it is safe on every x86-64 and Arm64 host; dispatches to
// tp_allreduce_fp16_host_avx2 behind cpu_avx2_ok() (AVX2 + FMA + F16C). Adapted from Project Maya 1.2.16 (MIT).
#include "basalt/kernels/cpu/tp_allreduce_host.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {

float fp16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (uint32_t) ((h >> 10) & 0x1fu);
    const uint32_t mant = (uint32_t) (h & 0x03ffu);
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Exact normalization of FP16 subnormal: (-1)^sign * mant * 2^-24.
            uint32_t m = mant;
            uint32_t e = 113u;  // 127 - 14
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((m & 0x03ffu) << 13);
        }
    } else if (exp == 31u) {
        if (mant == 0) {
            bits = sign | 0x7f800000u;  // +-Inf
        } else {
            bits = sign | 0x7fc00000u | (mant << 13);  // quiet NaN matching vcvtph2ps
        }
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32_to_fp16_rne_scalar(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint16_t sign = (uint16_t) ((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) {
        // Quiet NaN, preserving payload bits matching vcvtps2ph.
        return (uint16_t) (sign | 0x7e00u | (uint16_t) ((abs_u >> 13) & 0x03ffu));
    }
    if (abs_u >= 0x47800000u) {
        // >= 65536.0f or +-Inf -> +-Inf.
        return (uint16_t) (sign | 0x7c00u);
    }
    if (abs_u < 0x38800000u) {
        // < 2^-14: FP16 subnormal or underflow to +-0.
        if (abs_u < 0x33000000u) {
            // < 2^-25 (strictly below half of smallest subnormal 2^-24) -> +-0.
            return sign;
        }
        const uint32_t exp = abs_u >> 23;  // in [102, 112]
        const uint32_t rshift = 126u - exp;  // in [14, 24]
        const uint32_t mant = 0x00800000u | (abs_u & 0x007fffffu);
        uint32_t q = mant >> rshift;
        const uint32_t rem = mant & ((1u << rshift) - 1u);
        const uint32_t half = 1u << (rshift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
        return (uint16_t) (sign | q);
    }
    // Normal binary16 range [2^-14, 65536).
    const uint32_t h_exp_mant = abs_u - 0x38000000u;
    uint32_t q = h_exp_mant >> 13;
    const uint32_t rem = h_exp_mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) ++q;
    return (uint16_t) (sign | q);
}

void tp_allreduce_fp16_host_scalar(const uint16_t* const* partials, int n_ranks, uint16_t* out,
                                   size_t n_elems) noexcept {
    if (n_elems == 0 || n_ranks <= 0 || partials == nullptr || out == nullptr) return;
    for (size_t i = 0; i < n_elems; ++i) {
        float acc = fp16_to_f32_scalar(partials[0][i]);
        for (int r = 1; r < n_ranks; ++r) {
            acc += fp16_to_f32_scalar(partials[r][i]);
        }
        acc = std::fmax(-kFp16Max, std::fmin(kFp16Max, acc));
        out[i] = f32_to_fp16_rne_scalar(acc);
    }
}

void tp_allreduce_fp16_host(const uint16_t* const* partials, int n_ranks, uint16_t* out, size_t n_elems) noexcept {
    if (n_elems == 0 || n_ranks <= 0 || partials == nullptr || out == nullptr) return;
    static const bool avx2 = cpu_avx2_ok();
    if (avx2 && n_elems >= 8) {
        tp_allreduce_fp16_host_avx2(partials, n_ranks, out, n_elems);
        return;
    }
    tp_allreduce_fp16_host_scalar(partials, n_ranks, out, n_elems);
}

}  // namespace basalt::kernels::cpu

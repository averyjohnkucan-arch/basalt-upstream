#pragma once
// include/basalt/kernels/cpu/tp_allreduce_host.hpp - Bit-exact CPU FP16 host all-reduce fallback.
//
// Converts each rank's IEEE-754 FP16 partial to exact FP32, sums strictly in rank order (0, 1, ..., n_ranks - 1),
// clamps to [-65504.0f, +65504.0f], and rounds to nearest-even back to FP16 — bitwise identical to the CUDA kernel.
// Adapted from Project Maya 1.2.16 (MIT).
#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

/// Maximum finite IEEE-754 binary16 magnitude.
inline constexpr float kFp16Max = 65504.0f;

/// Portable exact IEEE-754 binary16 -> binary32 conversion (bitwise identical to F16C vcvtph2ps and CUDA __half2float).
float fp16_to_f32_scalar(uint16_t h) noexcept;

/// Portable IEEE-754 binary32 -> binary16 round-to-nearest-even (bitwise identical to F16C vcvtps2ph RNE and CUDA __float2half_rn).
uint16_t f32_to_fp16_rne_scalar(float f) noexcept;

/// Portable scalar FP16 host all-reduce across `n_ranks` partials (in-place safe when `out == partials[0]`).
void tp_allreduce_fp16_host_scalar(const uint16_t* const* partials, int n_ranks, uint16_t* out,
                                   size_t n_elems) noexcept;

/// AVX2 + F16C FP16 host all-reduce across `n_ranks` partials (caller must guard with `cpu_avx2_ok()`).
void tp_allreduce_fp16_host_avx2(const uint16_t* const* partials, int n_ranks, uint16_t* out,
                                 size_t n_elems) noexcept;

/// Dispatched bit-exact CPU FP16 host all-reduce: uses AVX2/F16C when `cpu_avx2_ok()`, else portable scalar fallback.
void tp_allreduce_fp16_host(const uint16_t* const* partials, int n_ranks, uint16_t* out, size_t n_elems) noexcept;

/// Convenience 2-rank overload: out[i] = fp16_rne(clamp(fp32(rank0[i]) + fp32(rank1[i]), -65504, 65504)).
inline void tp_allreduce_fp16_host(const uint16_t* rank0, const uint16_t* rank1, uint16_t* out,
                                   size_t n_elems) noexcept {
    const uint16_t* const partials[2] = {rank0, rank1};
    tp_allreduce_fp16_host(partials, 2, out, n_elems);
}

}  // namespace basalt::kernels::cpu

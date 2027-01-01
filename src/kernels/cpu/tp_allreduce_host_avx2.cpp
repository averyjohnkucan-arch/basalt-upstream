// src/kernels/cpu/tp_allreduce_host_avx2.cpp - AVX2/F16C bit-exact CPU FP16 host all-reduce.
//
// Compiled with AVX2 + F16C flags (-mno-avx512f) and reached only behind cpu_avx2_ok().
// Operand order for _mm256_min_ps(acc, vmax) and _mm256_max_ps(clamped, vmin) matches
// fmaxf(-kFp16Max, fminf(kFp16Max, acc)) bitwise even for NaN and -0.0f.
// Adapted from Project Maya 1.2.16 (MIT).
#include "basalt/kernels/cpu/tp_allreduce_host.hpp"

#include <immintrin.h>

namespace basalt::kernels::cpu {

void tp_allreduce_fp16_host_avx2(const uint16_t* const* partials, int n_ranks, uint16_t* out,
                                 size_t n_elems) noexcept {
    if (n_elems == 0 || n_ranks <= 0 || partials == nullptr || out == nullptr) return;
    const __m256 vmax = _mm256_set1_ps(kFp16Max);
    const __m256 vmin = _mm256_set1_ps(-kFp16Max);
    const size_t vec_end = n_elems & ~(size_t) 7;

    if (n_ranks == 2) {
        const uint16_t* const p0 = partials[0];
        const uint16_t* const p1 = partials[1];
        for (size_t i = 0; i < vec_end; i += 8) {
            const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
            const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
            const __m256 sum = _mm256_add_ps(_mm256_cvtph_ps(h0), _mm256_cvtph_ps(h1));
            const __m256 clamped = _mm256_max_ps(_mm256_min_ps(sum, vmax), vmin);
            const __m128i ho = _mm256_cvtps_ph(clamped, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), ho);
        }
    } else {
        for (size_t i = 0; i < vec_end; i += 8) {
            __m256 acc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(partials[0] + i)));
            for (int r = 1; r < n_ranks; ++r) {
                const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(partials[r] + i)));
                acc = _mm256_add_ps(acc, v);
            }
            const __m256 clamped = _mm256_max_ps(_mm256_min_ps(acc, vmax), vmin);
            const __m128i ho = _mm256_cvtps_ph(clamped, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), ho);
        }
    }

    if (vec_end < n_elems) {
        const size_t rem = n_elems - vec_end;
        // Up to 8 ranks on the stack for the tail without heap allocation.
        if (n_ranks <= 8) {
            const uint16_t* tail[8];
            for (int r = 0; r < n_ranks; ++r) tail[r] = partials[r] + vec_end;
            tp_allreduce_fp16_host_scalar(tail, n_ranks, out + vec_end, rem);
        } else {
            for (size_t i = vec_end; i < n_elems; ++i) {
                float acc = fp16_to_f32_scalar(partials[0][i]);
                for (int r = 1; r < n_ranks; ++r) acc += fp16_to_f32_scalar(partials[r][i]);
                if (acc > kFp16Max || acc != acc) acc = kFp16Max;
                else if (acc < -kFp16Max) acc = -kFp16Max;
                out[i] = f32_to_fp16_rne_scalar(acc);
            }
        }
    }
}

}  // namespace basalt::kernels::cpu

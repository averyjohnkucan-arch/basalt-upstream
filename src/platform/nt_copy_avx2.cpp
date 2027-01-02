// src/platform/nt_copy_avx2.cpp - AVX2 non-temporal streaming copy (compiled with -mavx2 -mno-avx512f).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace basalt::platform::detail {

void nt_copy_avx2_impl(void* dst, const void* src, size_t bytes) noexcept {
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);

    // Peel leading bytes to align dst to 32 bytes (required by _mm256_stream_si256).
    const size_t misalign = reinterpret_cast<uintptr_t>(d) & 31u;
    if (misalign != 0) {
        const size_t head = std::min(bytes, 32u - misalign);
        std::memcpy(d, s, head);
        d += head;
        s += head;
        bytes -= head;
    }
    if (bytes < 32u) {
        if (bytes != 0) std::memcpy(d, s, bytes);
        return;
    }

    while (bytes >= 128u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 96), v3);
        s += 128;
        d += 128;
        bytes -= 128;
    }
    while (bytes >= 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v);
        s += 32;
        d += 32;
        bytes -= 32;
    }
    _mm_sfence();
    if (bytes != 0) std::memcpy(d, s, bytes);
}

}  // namespace basalt::platform::detail

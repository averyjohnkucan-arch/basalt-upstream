// src/platform/nt_copy_avx512.cpp - AVX-512F non-temporal streaming copy (ISA-isolated TU).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace basalt::platform::detail {

void nt_copy_avx512_impl(void* dst, const void* src, size_t bytes) noexcept {
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);

    // Peel leading bytes to align dst to 64 bytes (required by _mm512_stream_si512).
    const size_t misalign = reinterpret_cast<uintptr_t>(d) & 63u;
    if (misalign != 0) {
        const size_t head = std::min(bytes, 64u - misalign);
        std::memcpy(d, s, head);
        d += head;
        s += head;
        bytes -= head;
    }
    if (bytes < 64u) {
        if (bytes != 0) std::memcpy(d, s, bytes);
        return;
    }

    while (bytes >= 256u) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
        const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 128));
        const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 192));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(d), v0);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(d + 64), v1);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(d + 128), v2);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(d + 192), v3);
        s += 256;
        d += 256;
        bytes -= 256;
    }
    while (bytes >= 64u) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(d), v);
        s += 64;
        d += 64;
        bytes -= 64;
    }
    _mm_sfence();
    if (bytes != 0) std::memcpy(d, s, bytes);
}

}  // namespace basalt::platform::detail

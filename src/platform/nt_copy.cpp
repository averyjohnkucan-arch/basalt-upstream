// src/platform/nt_copy.cpp - runtime CPUID dispatch for non-temporal streaming copy.
#include "basalt/platform/nt_copy.hpp"
#include "basalt/platform/compiler.hpp"

#include <cstring>

namespace basalt::platform {

#if defined(BASALT_HAVE_NT_COPY_X86)
namespace detail {
void nt_copy_avx2_impl(void* dst, const void* src, size_t bytes) noexcept;
void nt_copy_avx512_impl(void* dst, const void* src, size_t bytes) noexcept;
}  // namespace detail
#endif

namespace {

enum class NtBackend : int { Scalar = 0, Avx2 = 1, Avx512 = 2 };

NtBackend detect_nt_backend() noexcept {
#if defined(BASALT_HAVE_NT_COPY_X86) && defined(BASALT_ARCH_X86)
    unsigned r[4]{};
    cpuid(0, 0, r);
    const unsigned max_leaf = r[0];
    if (max_leaf < 7) return NtBackend::Scalar;

    cpuid(1, 0, r);
    const bool osxsave = (r[2] & (1u << 27)) != 0;
    const bool avx = (r[2] & (1u << 28)) != 0;
    if (!osxsave || !avx) return NtBackend::Scalar;
#if defined(_MSC_VER)
    // MSVC /arch:AVX2 enables FMA and F16C codegen across the TU.
    const bool fma = (r[2] & (1u << 12)) != 0;
    const bool f16c = (r[2] & (1u << 29)) != 0;
    if (!fma || !f16c) return NtBackend::Scalar;
#endif

    const unsigned long long xcr0 = xgetbv0();
    const bool ymm_ok = (xcr0 & 0x6ull) == 0x6ull;
    if (!ymm_ok) return NtBackend::Scalar;

    cpuid(7, 0, r);
    const bool avx2 = (r[1] & (1u << 5)) != 0;
    if (!avx2) return NtBackend::Scalar;

    const bool zmm_ok = (xcr0 & 0xE6ull) == 0xE6ull;
#if defined(_MSC_VER)
    // MSVC /arch:AVX512 permits AVX512F, DQ, CD, BW, and VL instructions anywhere in the TU.
    constexpr unsigned kMsvcAvx512Mask = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
    const bool avx512_ok = (r[1] & kMsvcAvx512Mask) == kMsvcAvx512Mask;
#else
    const bool avx512_ok = (r[1] & (1u << 16)) != 0;
#endif
    if (zmm_ok && avx512_ok) return NtBackend::Avx512;
    return NtBackend::Avx2;
#else
    return NtBackend::Scalar;
#endif
}

NtBackend active_backend() noexcept {
    static const NtBackend backend = detect_nt_backend();
    return backend;
}

}  // namespace

const char* nt_copy_backend() noexcept {
    switch (active_backend()) {
        case NtBackend::Avx512: return "avx512";
        case NtBackend::Avx2:   return "avx2";
        case NtBackend::Scalar: return "scalar";
    }
    return "scalar";
}

void nt_memcpy(void* dst, const void* src, size_t bytes, size_t threshold) noexcept {
    if (bytes == 0 || dst == src) return;
    if (bytes < threshold) {
        std::memcpy(dst, src, bytes);
        return;
    }
#if defined(BASALT_HAVE_NT_COPY_X86)
    switch (active_backend()) {
        case NtBackend::Avx512:
            detail::nt_copy_avx512_impl(dst, src, bytes);
            return;
        case NtBackend::Avx2:
            detail::nt_copy_avx2_impl(dst, src, bytes);
            return;
        case NtBackend::Scalar:
            break;
    }
#endif
    std::memcpy(dst, src, bytes);
}

}  // namespace basalt::platform

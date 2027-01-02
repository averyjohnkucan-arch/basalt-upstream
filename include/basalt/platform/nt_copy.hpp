// include/basalt/platform/nt_copy.hpp - non-temporal streaming memory copy for cold large blobs.
//
// Copies cold data (such as NVMe expert reads landing from a staging slab) without polluting
// L1/L2/L3 caches holding hot CPU-MoE weights. Runtime-dispatched to AVX-512 (_mm512_stream_si512)
// or AVX2 (_mm256_stream_si256) on x86-64, with transparent std::memcpy fallback for small copies,
// non-x86 hosts, or CPUs without AVX2.
#pragma once

#include <cstddef>

namespace basalt::platform {

/// Default minimum byte count for which `nt_memcpy` uses non-temporal streaming stores instead of
/// regular `std::memcpy`. Below this threshold the trailing `sfence` and write-combining flush
/// outweigh L3 cache-pollution savings.
inline constexpr size_t kNtCopyThreshold = 64u << 10;

/// Copies `bytes` non-overlapping bytes from `src` to `dst`. Uses non-temporal streaming stores
/// (followed by an `sfence`) when `bytes >= threshold` and the CPU supports AVX-512F or AVX2;
/// handles arbitrary `dst` and `src` alignments and arbitrary tail lengths.
void nt_memcpy(void* dst, const void* src, size_t bytes, size_t threshold = kNtCopyThreshold) noexcept;

/// Active runtime-dispatched NT-copy backend: "avx512", "avx2", or "scalar".
const char* nt_copy_backend() noexcept;

}  // namespace basalt::platform

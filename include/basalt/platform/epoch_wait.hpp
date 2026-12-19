// Bounded hardware wait for publication of a new worker epoch.
#pragma once

#include <atomic>
#include <cstdint>
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__)
#include <immintrin.h>
#include <cpuid.h>
#define BASALT_POOL_WAITPKG 1
#endif

namespace basalt::platform {

#ifdef BASALT_POOL_WAITPKG
// A short, bounded wait on the existing publication word. A store between the
// loop check and UMONITOR must be detected before UMWAIT. A wake (including
// a spurious wake) always goes through the worker's acquire load again.
__attribute__((target("waitpkg")))
inline void wait_for_epoch(std::atomic<uint32_t>& epoch, uint32_t seen) {
    const auto deadline = __rdtsc() + 24000;
    _umonitor(&epoch);
    if (epoch.load(std::memory_order_acquire) == seen)
        _umwait(0, deadline);
}

inline bool use_epoch_wait() {
    unsigned a, b, c, d;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (c & (1u << 5));
}
#else
inline bool use_epoch_wait() { return false; }
inline void wait_for_epoch(std::atomic<uint32_t>&, uint32_t) {}
#endif
#undef BASALT_POOL_WAITPKG

}  // namespace basalt::platform

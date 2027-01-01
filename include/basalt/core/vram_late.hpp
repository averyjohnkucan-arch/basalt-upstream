// include/basalt/core/vram_late.hpp - self-calibrating post-plan VRAM reserve (pure host policy and cache).
//
// Adapted from Project Maya 1.2.16 (MIT).
//
// After a model loads and finishes its first warmup or request, post-plan allocations (CUDA graphs, lazy kernel
// modules, scratch buffers) may dip free VRAM below the configured reserve. Observing the minimum free VRAM against
// the planned reserve (`short_bytes = max(0, target_reserve - min_free)`), quantizing upward in 32 MiB steps, capping
// strictly at `min(1024 MiB, total_vram / 4)` so an unrelated desktop app cannot starve the model, and applying a
// 128 MiB deadband lets subsequent runs reserve the measured headroom automatically without placement churn.
// Explicitly passing `--vram-reserve-mib` opts out of both loading and recording.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::core {

inline constexpr uint64_t kVramLateMiB = 1024ULL * 1024ULL;
inline constexpr int kVramLateStepMib = 32;
inline constexpr uint64_t kVramLateStepBytes = uint64_t(kVramLateStepMib) * kVramLateMiB;
inline constexpr int kVramLateDeadbandMib = 128;
inline constexpr int kVramLateCapMib = 1024;
inline constexpr int kVramLateCapDivisor = 4;

/// Cache key identifying a device, model pack, context length, and KV cache format.
struct VramLateKey {
    std::string gpu_uuid;
    std::string pack_id;
    int64_t ctx = 0;
    std::string kv_fmt;

    bool empty() const { return gpu_uuid.empty() || pack_id.empty(); }
    bool operator==(const VramLateKey& o) const {
        return gpu_uuid == o.gpu_uuid && pack_id == o.pack_id && ctx == o.ctx && kv_fmt == o.kv_fmt;
    }
};

/// Result of evaluating observed post-plan free VRAM against the configured reserve.
struct VramLateUpdate {
    int extra_mib = 0;         ///< new saved headroom after deadband and cap
    int candidate_mib = 0;     ///< quantized and capped shortfall before deadband
    int cap_mib = 0;           ///< strict upper bound: min(1024 MiB, total_vram / 4)
    uint64_t short_bytes = 0;  ///< max(0, target_reserve - min_free)
    bool changed = false;      ///< true when extra_mib differs from prev_extra_mib past the deadband
};

/// Strict upper bound on self-calibrated post-plan headroom: min(1024 MiB, total_vram / 4).
int vram_late_cap_mib(uint64_t total_vram_bytes);

/// Quantizes `short_bytes` upward in 32 MiB steps (0 when `short_bytes == 0`).
int vram_late_quantize_mib(uint64_t short_bytes);

/// Pure policy evaluation: computes `short_bytes = max(0, target_reserve_bytes - min_free_bytes)`, quantizes upward
/// in 32 MiB steps, caps at `min(1024 MiB, total_vram_bytes / 4)`, and holds `prev_extra_mib` whenever the delta is
/// smaller than the 128 MiB deadband.
VramLateUpdate vram_late_evaluate(uint64_t target_reserve_bytes, uint64_t min_free_bytes, uint64_t total_vram_bytes,
                                  int prev_extra_mib);

/// Tracks minimum free VRAM observed across post-load and first warmup/request checkpoints.
class VramLateObserver {
public:
    void reset(bool enabled, uint64_t target_reserve_bytes, uint64_t total_vram_bytes, int prev_extra_mib);
    void sample(uint64_t free_bytes);

    bool enabled() const { return enabled_; }
    bool has_sample() const { return has_sample_; }
    uint64_t min_free_bytes() const { return min_free_bytes_; }

    /// Evaluates the minimum observed free VRAM. Returns an unchanged update when disabled or no sample was recorded.
    VramLateUpdate finish() const;

private:
    bool enabled_ = false;
    bool has_sample_ = false;
    uint64_t target_reserve_bytes_ = 0;
    uint64_t total_vram_bytes_ = 0;
    uint64_t min_free_bytes_ = 0;
    int prev_extra_mib_ = 0;
};

/// Default cache file path in Basalt's per-user cache directory (`platform::cache_dir() + "/vram_late.tsv"`).
std::string default_vram_late_cache_path();

/// Loads saved post-plan headroom (in MiB) for `key` from `cache_path` (defaulting to `default_vram_late_cache_path()`).
/// Returns 0 when missing, empty, or unreadable. When `total_vram_bytes > 0`, clamps to `vram_late_cap_mib(total_vram_bytes)`.
int load_vram_late_mib(const VramLateKey& key, uint64_t total_vram_bytes = 0, const std::string& cache_path = "");

/// Atomically persists `(key -> extra_mib)` to `cache_path` (defaulting to `default_vram_late_cache_path()`) via a
/// sibling `.tmp` file and `platform::rename_replace`. Passing `extra_mib <= 0` removes the entry.
bool save_vram_late_mib(const VramLateKey& key, int extra_mib, const std::string& cache_path = "");

/// Evaluates an observation and atomically updates the cache when the change clears the deadband.
/// Opts out (returns false without touching disk) whenever `reserve_given` is true or `key.empty()`.
bool record_vram_late_observation(const VramLateKey& key, bool reserve_given, uint64_t target_reserve_bytes,
                                  uint64_t min_free_bytes, uint64_t total_vram_bytes, int prev_extra_mib,
                                  VramLateUpdate* out_update = nullptr, const std::string& cache_path = "");

}  // namespace basalt::core

// include/basalt/kernels/cpu/photofinish_plan.hpp - Predictive Photo-Finish Hetero-Scheduler planner:
//   Level 1: Closed-form asymmetric P/E row split + exact gap-free/overlap-free row-slice distributor.
//   Level 2: 3-way minimax PCIe / CPU expert water-filling planner.
//   Level 3: Shared-TDP / thermal probe bucketed by token width (T=1, 2..3, 4..8) and quant class,
//            re-probing candidate execution modes every N=64 layers with explicit bypass for
//            --reproducible / --diag-tier-frozen.
//
// Pure CPU header (<100 ns/layer), zero CUDA dependencies.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace basalt::kernels::cpu {

/// Throughput and wake-overhead model for one heterogeneous CPU core class (P-cores or E-cores).
struct ClassCost {
    double alpha_us = 0.0;      ///< fixed wake / barrier / dispatch overhead in microseconds
    double rows_per_us = 0.0;   ///< aggregate class throughput in rows per microsecond
    int n_units = 0;            ///< number of active execution units in this class
};

/// Planned row split across P/E core classes.
struct SplitPlan {
    int p_rows = 0;
    int e_rows = 0;
    bool wake_e = false;
};

/// One contiguous row range [r0, r1) assigned to a P-class or E-class unit.
struct RowSlice {
    int r0 = 0;
    int r1 = 0;
    bool is_e = false;
    int unit = 0;
};

/// Level 1: Exact closed-form photo-finish row split across P and E core classes.
///
/// Solves P.alpha_us + r_p / P.rows_per_us = E.alpha_us + (total_rows - r_p) / E.rows_per_us,
/// cuts off E-cores when P-only finishes no later than P+E (t_p_only <= t_pe or t_pe <= E.alpha_us),
/// and snaps the split boundary to a multiple of `tile` minimizing max(T_P, T_E).
/// Always guarantees p_rows >= 0, e_rows >= 0, p_rows + e_rows == max(0, total_rows), and wake_e == (e_rows > 0).
inline SplitPlan plan_pe_photofinish(int total_rows, int tile, const ClassCost& P, const ClassCost& E) {
    SplitPlan plan{};
    if (total_rows <= 0) return plan;
    const int step = tile > 1 ? tile : 1;

    const bool p_ok = P.n_units > 0 && std::isfinite(P.rows_per_us) && P.rows_per_us > 0.0;
    const bool e_ok = E.n_units > 0 && std::isfinite(E.rows_per_us) && E.rows_per_us > 0.0;
    if (!p_ok) {
        if (e_ok) {
            plan.e_rows = total_rows;
            plan.wake_e = true;
        } else {
            plan.p_rows = total_rows;
        }
        return plan;
    }
    if (!e_ok) {
        plan.p_rows = total_rows;
        return plan;
    }

    const double p_alpha = (std::isfinite(P.alpha_us) && P.alpha_us > 0.0) ? P.alpha_us : 0.0;
    const double e_alpha = (std::isfinite(E.alpha_us) && E.alpha_us > 0.0) ? E.alpha_us : 0.0;
    const double t_p_only = p_alpha + (double) total_rows / P.rows_per_us;
    const double sum_rate = P.rows_per_us + E.rows_per_us;
    const double t_pe = ((double) total_rows + p_alpha * P.rows_per_us + e_alpha * E.rows_per_us) / sum_rate;

    // P-only cutoff: if P alone is at least as fast as P+E, or photo-finish lands before E even wakes.
    if (t_p_only <= t_pe || t_pe <= e_alpha) {
        plan.p_rows = total_rows;
        plan.e_rows = 0;
        plan.wake_e = false;
        return plan;
    }

    const double r_p_ideal = std::clamp((t_pe - p_alpha) * P.rows_per_us, 0.0, (double) total_rows);
    const int p0 = std::clamp((int) std::floor(r_p_ideal / (double) step) * step, 0, total_rows);
    const int p1 = std::min(total_rows, p0 + step);

    auto makespan = [&](int p_rows) -> double {
        const int e_rows = total_rows - p_rows;
        if (e_rows <= 0) return t_p_only;
        const double t_e = e_alpha + (double) e_rows / E.rows_per_us;
        if (p_rows <= 0) return t_e;
        const double t_p = p_alpha + (double) p_rows / P.rows_per_us;
        return t_p > t_e ? t_p : t_e;
    };

    // Start from P-only; only wake E-cores if a tile-aligned split strictly improves makespan.
    int best_p = total_rows;
    double best_t = t_p_only;
    const int cands[2] = {p1, p0};
    for (int cand : cands) {
        if (cand >= total_rows) continue;
        const double t = makespan(cand);
        if (t < best_t) {
            best_t = t;
            best_p = cand;
        }
    }

    plan.p_rows = best_p;
    plan.e_rows = total_rows - best_p;
    plan.wake_e = plan.e_rows > 0;
    return plan;
}

namespace detail {

inline int emit_class_slices(int base, int count, int n_units, int tile, bool is_e, RowSlice* out, int cap) {
    if (count <= 0 || cap <= 0) return 0;
    const int step = tile > 1 ? tile : 1;
    const int units = n_units > 1 ? n_units : 1;
    const int chunks = (count + step - 1) / step;
    int emitted = 0;
    int prev = base;
    const int end = base + count;
    for (int u = 0; u < units && prev < end; ++u) {
        int r1;
        if (u + 1 == units || emitted + 1 == cap) {
            r1 = end;
        } else {
            const int c1 = (int) (((int64_t) chunks * (u + 1)) / units);
            const int target = base + std::min(count, c1 * step);
            r1 = target > prev ? target : prev;
        }
        if (r1 > prev) {
            out[emitted++] = RowSlice{prev, r1, is_e, u};
            prev = r1;
        }
    }
    return emitted;
}

}  // namespace detail

/// Exact gap-free, overlap-free row-slice distributor writing into caller-supplied buffer `out[0..cap)`.
/// Guarantees that emitted slices partition `[0, total_rows)` with zero gaps and zero overlaps for all
/// odd `total_rows`, `tile`, `n_p`, and `n_e`. Returns the number of emitted non-empty slices.
inline int assign_pe_slices(int total_rows, int tile, const SplitPlan& plan, int n_p, int n_e, RowSlice* out, int cap) {
    if (total_rows <= 0 || out == nullptr || cap <= 0) return 0;
    int p_rows = std::clamp(plan.p_rows, 0, total_rows);
    int e_rows = total_rows - p_rows;
    if (n_p <= 0 && n_e > 0) {
        p_rows = 0;
        e_rows = total_rows;
    } else if (n_e <= 0 && n_p > 0) {
        p_rows = total_rows;
        e_rows = 0;
    } else if (n_p <= 0 && n_e <= 0) {
        out[0] = RowSlice{0, total_rows, false, 0};
        return 1;
    }
    if (cap == 1) {
        out[0] = RowSlice{0, total_rows, p_rows == 0, 0};
        return 1;
    }

    int count = 0;
    if (p_rows > 0) {
        const int p_cap = e_rows > 0 ? std::max(1, cap - 1) : cap;
        count += detail::emit_class_slices(0, p_rows, n_p, tile, false, out + count, p_cap);
    }
    if (e_rows > 0 && count < cap) {
        count += detail::emit_class_slices(p_rows, e_rows, n_e, tile, true, out + count, cap - count);
    }
    return count;
}

/// Convenience vector-returning overload of `assign_pe_slices`.
inline std::vector<RowSlice> assign_pe_slices(int total_rows, int tile, const SplitPlan& plan, int n_p, int n_e) {
    if (total_rows <= 0) return {};
    const int cap = std::max(1, std::max(0, n_p) + std::max(0, n_e));
    std::vector<RowSlice> slices((size_t) cap);
    const int n = assign_pe_slices(total_rows, tile, plan, n_p, n_e, slices.data(), cap);
    slices.resize((size_t) n);
    return slices;
}

/// Level 2: 3-way minimax PCIe vs CPU expert water-filling.
///
/// Chooses `m in [0..M]` experts to stream over PCIe (leaving `M - m` for the CPU pool) to minimize:
///     max(T_pcie(m), T_cpu(M - m))
/// where:
///     T_pcie(0) = 0,
///     T_pcie(m) = max(0, m * (exp_bytes / (pcie_gbps * 1e3) + gpu_gemv_us) - overlap_slack_us) for m > 0,
///     T_cpu(0)  = 0,
///     T_cpu(k)  = cpu_doorbell_us + k * cpu_exp_us for k > 0.
inline int plan_pcie_experts(int M, double exp_bytes, double pcie_gbps, double gpu_gemv_us, double overlap_slack_us,
                             double cpu_exp_us, double cpu_doorbell_us) {
    if (M <= 0 || !std::isfinite(pcie_gbps) || pcie_gbps <= 0.0 || !std::isfinite(exp_bytes) || exp_bytes < 0.0 ||
        !std::isfinite(cpu_exp_us) || cpu_exp_us <= 0.0)
        return 0;

    const double pcie_us = exp_bytes / (pcie_gbps * 1e3);   // bytes / (GB/s * 1e3) = us
    const double gemv = (std::isfinite(gpu_gemv_us) && gpu_gemv_us > 0.0) ? gpu_gemv_us : 0.0;
    const double per_pcie = pcie_us + gemv;
    const double slack = (std::isfinite(overlap_slack_us) && overlap_slack_us > 0.0) ? overlap_slack_us : 0.0;
    const double doorbell = (std::isfinite(cpu_doorbell_us) && cpu_doorbell_us > 0.0) ? cpu_doorbell_us : 0.0;

    if (!std::isfinite(per_pcie) || per_pcie <= 0.0) return M;

    auto obj = [&](int m) -> double {
        const double t_pcie = m <= 0 ? 0.0 : std::max(0.0, (double) m * per_pcie - slack);
        const int k = M - m;
        const double t_cpu = k <= 0 ? 0.0 : doorbell + (double) k * cpu_exp_us;
        return t_pcie > t_cpu ? t_pcie : t_cpu;
    };

    const double m_star_raw = (doorbell + (double) M * cpu_exp_us + slack) / (per_pcie + cpu_exp_us);
    const double m_star = std::isfinite(m_star_raw) ? std::clamp(m_star_raw, 0.0, (double) M) : 0.0;
    const int m_lo = std::clamp((int) std::floor(m_star), 0, M);
    const int m_hi = std::clamp((int) std::ceil(m_star), 0, M);

    const int cands[6] = {0, 1 < M ? 1 : M, m_lo, m_hi, M > 1 ? M - 1 : 0, M};
    int best_m = 0;
    double best_t = obj(0);
    for (int m : cands) {
        const double t = obj(m);
        if (t < best_t || (t == best_t && m < best_m)) {
            best_t = t;
            best_m = m;
        }
    }
    return best_m;
}

/// Candidate heterogeneous execution modes probed under current thermals / shared-TDP.
enum class ExecMode : uint8_t {
    POnly = 0,
    PE = 1,
    PPcie = 2,
    PEPcie = 3,
    kCount = 4,
};

constexpr uint8_t kModeBitPOnly = 1u << 0;
constexpr uint8_t kModeBitPE = 1u << 1;
constexpr uint8_t kModeBitPPcie = 1u << 2;
constexpr uint8_t kModeBitPEPcie = 1u << 3;
constexpr uint8_t kModeMaskAll = kModeBitPOnly | kModeBitPE | kModeBitPPcie | kModeBitPEPcie;

/// Token-width bucket index: 0 for T=1, 1 for T=2..3, 2 for T=4..8+.
inline int token_width_bucket(int n_tokens) {
    if (n_tokens <= 1) return 0;
    if (n_tokens <= 3) return 1;
    return 2;
}

/// Coarse quant-class bucket index in [0, 8) for TDP probing.
inline int quant_class_bucket(int gu_type) {
    if (gu_type < 0) return 0;
    return gu_type & 7;
}

/// Level 3: Shared-TDP / thermal mode probe bucketed by token width (T=1, 2..3, 4..8) and quant class.
///
/// Probes candidate modes (P-only, P+E, P+PCIe, P+E+PCIe) on cold start and every `probe_interval` (default 64)
/// layers using actual wall-clock us/row, selecting the lowest-latency mode for each bucket.
/// Under `--reproducible` or `--diag-tier-frozen`, `bypassed` disables all probing and returns `default_mode`.
class TdpProbe {
public:
    static constexpr int kTokenBuckets = 3;
    static constexpr int kQuantBuckets = 8;
    static constexpr int kModes = (int) ExecMode::kCount;
    static constexpr int kProbeInterval = 64;

    explicit TdpProbe(bool bypassed = false, int probe_interval = kProbeInterval,
                      ExecMode default_mode = ExecMode::PEPcie)
        : bypassed_(bypassed),
          probe_interval_(probe_interval > 0 ? probe_interval : kProbeInterval),
          default_mode_(default_mode) {}

    void set_bypass(bool bypassed) { bypassed_ = bypassed; }
    bool bypassed() const { return bypassed_; }
    int probe_interval() const { return probe_interval_; }

    /// Select the execution mode to run for this layer.
    ExecMode select_mode(int n_tokens, int quant_bucket, uint8_t allowed_mask = kModeMaskAll) const {
        const uint8_t mask = (allowed_mask & kModeMaskAll) ? (uint8_t) (allowed_mask & kModeMaskAll) : kModeBitPOnly;
        if (bypassed_) return clamp_mode(default_mode_, mask);
        const Bucket& b = buckets_[(size_t) bucket_index(n_tokens, quant_bucket)];
        if (b.probe_idx >= 0) {
            for (int k = b.probe_idx; k < kModes; ++k) {
                if (mask & (1u << k)) return (ExecMode) k;
            }
        }
        return clamp_mode(b.active, mask);
    }

    /// Record actual wall-clock elapsed microseconds and total rows processed for this layer.
    void record(int n_tokens, int quant_bucket, ExecMode mode, double elapsed_us, int rows,
                uint8_t allowed_mask = kModeMaskAll) {
        if (bypassed_ || rows <= 0 || !std::isfinite(elapsed_us) || elapsed_us <= 0.0) return;
        const int mi = (int) mode;
        if (mi < 0 || mi >= kModes) return;

        Bucket& b = buckets_[(size_t) bucket_index(n_tokens, quant_bucket)];
        const double us_per_row = elapsed_us / (double) rows;
        const uint8_t mask = (allowed_mask & kModeMaskAll) ? (uint8_t) (allowed_mask & kModeMaskAll) : kModeBitPOnly;
        const bool probing_this = b.probe_idx >= 0 && (mask & (1u << b.probe_idx)) && mi == b.probe_idx;
        if (b.obs[mi] == 0) {
            b.ema_us_per_row[mi] = us_per_row;
        } else {
            // Higher weight during active probe sweeps so thermal/TDP shifts converge rapidly.
            const double alpha = probing_this ? 0.5 : 0.25;
            b.ema_us_per_row[mi] = (1.0 - alpha) * b.ema_us_per_row[mi] + alpha * us_per_row;
        }
        ++b.obs[mi];

        if (b.probe_idx >= 0) {
            if (!probing_this) return;   // keep b.probe_idx pending until a layer allows probing that mode
            int next = b.probe_idx + 1;
            while (next < kModes && !(mask & (1u << next))) ++next;
            if (next < kModes) {
                b.probe_idx = next;
            } else {
                // Probe sweep finished: commit the fastest observed allowed mode.
                b.active = pick_best_mode(b, mask, default_mode_);
                b.probe_idx = -1;
            }
        } else {
            ++b.layer_count;
            if (b.layer_count % probe_interval_ == 0) {
                b.probe_idx = first_allowed(mask);
            }
        }
    }

    ExecMode active_mode(int n_tokens, int quant_bucket) const {
        if (bypassed_) return default_mode_;
        return buckets_[(size_t) bucket_index(n_tokens, quant_bucket)].active;
    }

    double mode_us_per_row(int n_tokens, int quant_bucket, ExecMode mode) const {
        const int mi = (int) mode;
        if (mi < 0 || mi >= kModes) return 0.0;
        return buckets_[(size_t) bucket_index(n_tokens, quant_bucket)].ema_us_per_row[mi];
    }

    uint32_t mode_observations(int n_tokens, int quant_bucket, ExecMode mode) const {
        const int mi = (int) mode;
        if (mi < 0 || mi >= kModes) return 0;
        return buckets_[(size_t) bucket_index(n_tokens, quant_bucket)].obs[mi];
    }

private:
    struct Bucket {
        ExecMode active = ExecMode::PEPcie;
        int layer_count = 0;
        int probe_idx = 0;   ///< start with one cold-start sweep across allowed modes
        std::array<double, kModes> ema_us_per_row{};
        std::array<uint32_t, kModes> obs{};
    };

    static int bucket_index(int n_tokens, int quant_bucket) {
        const int tb = token_width_bucket(n_tokens);
        const int qb = (quant_bucket >= 0 ? quant_bucket : 0) % kQuantBuckets;
        return tb * kQuantBuckets + qb;
    }

    static int first_allowed(uint8_t mask) {
        for (int k = 0; k < kModes; ++k)
            if (mask & (1u << k)) return k;
        return 0;
    }

    static ExecMode clamp_mode(ExecMode mode, uint8_t mask) {
        const int mi = (int) mode;
        if (mi >= 0 && mi < kModes && (mask & (1u << mi))) return mode;
        // Fallback to highest allowed mode.
        for (int k = kModes - 1; k >= 0; --k)
            if (mask & (1u << k)) return (ExecMode) k;
        return ExecMode::POnly;
    }

    static ExecMode pick_best_mode(const Bucket& b, uint8_t mask, ExecMode fallback) {
        int best = -1;
        double best_us = std::numeric_limits<double>::infinity();
        for (int k = 0; k < kModes; ++k) {
            if (!(mask & (1u << k)) || b.obs[k] == 0) continue;
            if (b.ema_us_per_row[k] < best_us) {
                best_us = b.ema_us_per_row[k];
                best = k;
            }
        }
        return best >= 0 ? (ExecMode) best : clamp_mode(fallback, mask);
    }

    bool bypassed_ = false;
    int probe_interval_ = kProbeInterval;
    ExecMode default_mode_ = ExecMode::PEPcie;
    std::array<Bucket, (size_t) (kTokenBuckets * kQuantBuckets)> buckets_{};
};

}  // namespace basalt::kernels::cpu

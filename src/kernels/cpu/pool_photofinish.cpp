// src/kernels/cpu/pool_photofinish.cpp - Level 1 asymmetric P/E photo-finish row slicing for ExpertPool (mode 11).
#include "basalt/kernels/cpu/pool.hpp"

#include "basalt/kernels/cpu/iq_planes.hpp"
#include "basalt/kernels/cpu/pool_balance.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::kernels::cpu {

namespace {

constexpr uint64_t pack_pf_head(uint32_t epoch, uint32_t n, uint32_t i) {
    return ((uint64_t) epoch << 32) | ((uint64_t) n << 16) | (uint64_t) i;
}

int64_t pf_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

class PfStallClock {
public:
    bool expired(uint32_t progress) {
        if ((++spins_ & 1023u) != 0) return false;
        const auto now = std::chrono::steady_clock::now();
        if (!armed_ || progress != seen_) {
            armed_ = true;
            seen_ = progress;
            t0_ = now;
            return false;
        }
        return now - t0_ > ExpertPool::kStall;
    }

private:
    uint32_t spins_ = 0, seen_ = 0;
    bool armed_ = false;
    std::chrono::steady_clock::time_point t0_{};
};

}  // namespace

void ExpertPool::configure_photofinish(const ClassCost& p_cost, const ClassCost& e_cost, int p_workers) {
    batch_gate_.acquire();
    idle_stop();
    wait_parked("before configuring photo-finish");
    pf_enabled_ = true;
    pf_override_ = true;
    pf_p_cost_ = p_cost;
    pf_e_cost_ = e_cost;
    pf_override_p_workers_ = p_workers;
    batch_gate_.release();
}

void ExpertPool::disable_photofinish() {
    batch_gate_.acquire();
    idle_stop();
    wait_parked("before disabling photo-finish");
    pf_enabled_ = false;
    pf_override_ = false;
    pf_override_p_workers_ = -1;
    batch_gate_.release();
}

bool ExpertPool::setup_photofinish_batch(const NativeFmt& f, int nb) {
    if (!pf_enabled_ || n_groups_ != 0 || fused_stq_ || nb <= 0) return false;
    const int active = active_.load(std::memory_order_relaxed);
    ClassCost p_cost{};
    ClassCost e_cost{};
    int p_workers = 0;

    if (pf_override_) {
        p_cost = pf_p_cost_;
        e_cost = pf_e_cost_;
        const int want_p = pf_override_p_workers_ >= 0 ? pf_override_p_workers_ : (p_cost.n_units - 1);
        p_workers = std::clamp(want_p, 0, active);
    } else {
        // Homogeneous-CPU fallback: only engage asymmetric P/E slicing on real hybrid topologies.
        if (!topo_.is_hybrid || topo_.p_cores <= 0 || topo_.e_cores <= 0 || active <= 1) return false;
        const int total_threads = active + 1;
        const int p_units = std::clamp(topo_.p_cores, 1, total_threads);
        const int e_units = std::max(0, total_threads - p_units);
        if (e_units <= 0) return false;
        p_workers = std::clamp(p_units - 1, 0, active);
        p_cost = ClassCost{1.5, 2.0 * (double) p_units, p_units};
        e_cost = ClassCost{4.5, 1.0 * (double) e_units, e_units};
    }

    if (!pf_e_allowed_.load(std::memory_order_relaxed)) {
        e_cost.rows_per_us = 0.0;
        e_cost.n_units = 0;
    }

    const SplitPlan gu_plan = plan_pe_photofinish((int) f.n_ff, fused_gu_gran_, p_cost, e_cost);
    const SplitPlan d_plan = plan_pe_photofinish((int) f.n_embd, fused_d_gran_, p_cost, e_cost);

    RowSlice gu_all[kMaxPfSlices];
    RowSlice d_all[kMaxPfSlices];
    const int n_gu = assign_pe_slices((int) f.n_ff, fused_gu_gran_, gu_plan, p_cost.n_units, e_cost.n_units,
                                      gu_all, kMaxPfSlices);
    const int n_d = assign_pe_slices((int) f.n_embd, fused_d_gran_, d_plan, p_cost.n_units, e_cost.n_units,
                                     d_all, kMaxPfSlices);
    if (n_gu <= 0 || n_d <= 0) return false;

    int gu_p = 0, gu_e = 0, d_p = 0, d_e = 0;
    for (int i = 0; i < n_gu; ++i) {
        if (gu_all[i].is_e) pf_gu_e_slices_[gu_e++] = gu_all[i];
        else pf_gu_p_slices_[gu_p++] = gu_all[i];
    }
    for (int i = 0; i < n_d; ++i) {
        if (d_all[i].is_e) pf_d_e_slices_[d_e++] = d_all[i];
        else pf_d_p_slices_[d_p++] = d_all[i];
    }

    const int p_per = nb * (gu_p + d_p);
    const int e_per = nb * (gu_e + d_e);
    if (p_per > 0xffff || e_per > 0xffff || p_per + e_per <= 0) return false;

    pf_batch_p_workers_ = p_workers;
    pf_gu_p_ = gu_p;
    pf_gu_e_ = gu_e;
    pf_d_p_ = d_p;
    pf_d_e_ = d_e;
    pf_batch_wake_e_ = (e_per > 0);

    const int gu_total_parts = gu_p + gu_e;
    for (int e = 0; e < nb; ++e) {
        fused_[(size_t) e].gu_left.store(gu_total_parts, std::memory_order_relaxed);
        fused_[(size_t) e].ready.store(0, std::memory_order_relaxed);
    }
    return true;
}

uint32_t ExpertPool::launch_photofinish_batch(int nb, int& total_tasks) {
    const int p_per = nb * (pf_gu_p_ + pf_d_p_);
    const int e_per = nb * (pf_gu_e_ + pf_d_e_);
    total_tasks = p_per + e_per;
    mode_.store(11, std::memory_order_release);
    pf_p_workers_.store(pf_batch_p_workers_, std::memory_order_release);
    pf_wake_e_.store(pf_batch_wake_e_, std::memory_order_release);
    njobs_ = total_tasks;
    done_.store(0, std::memory_order_relaxed);
    const uint32_t ep = epoch_.load(std::memory_order_relaxed) + 1;
    head_.store(pack_pf_head(ep, 0, 0), std::memory_order_relaxed);
    ghead_[0].h.store(pack_pf_head(ep, (uint32_t) p_per, 0), std::memory_order_release);
    ghead_[1].h.store(pack_pf_head(ep, (uint32_t) e_per, 0), std::memory_order_release);
    publish();
    return ep;
}

void ExpertPool::drain_photofinish(int id, uint32_t epoch) {
    const int p_workers = pf_p_workers_.load(std::memory_order_acquire);
    const bool wake_e = pf_wake_e_.load(std::memory_order_acquire);
    const bool is_e_worker = id >= 0 && id >= p_workers;
    if (is_e_worker && !wake_e) return;

    const int q0 = is_e_worker ? 1 : 0;
    const int q1 = 1 - q0;
    for (;;) {
        int q = q0;
        int i = claim_from(ghead_[q0].h, epoch, 0xffffu);
        if (i < 0) {
            q = q1;
            i = claim_from(ghead_[q1].h, epoch, 0xffffu);
        }
        if (i < 0) break;
        if (id >= 0) {
            wstate_[(size_t) id].s.store(i, std::memory_order_relaxed);
        } else {
            hstate_.store(i, std::memory_order_relaxed);
            hstate_ms_.store(pf_now_ms(), std::memory_order_relaxed);
        }
        run_photofinish_task(q == 1, i, epoch);
        done_.fetch_add(1, std::memory_order_release);
    }
}

void ExpertPool::run_photofinish_task(bool is_e, int i, uint32_t epoch) {
    const int n = fused_n_;
    const int pg = is_e ? pf_gu_e_ : pf_gu_p_;
    const int pd = is_e ? pf_d_e_ : pf_d_p_;
    if (i < n * pg) {
        const int e = i / pg;
        const int part = i % pg;
        const RowSlice& s = is_e ? pf_gu_e_slices_[part] : pf_gu_p_slices_[part];
        native_gu_range(e, s.r0, s.r1, -1);
        gu_rows_done(e, s.r0, s.r1, -1);
        return;
    }
    const int k = i - n * pg;
    const int e = k / pd;
    const int part = k % pd;
    const RowSlice& s = is_e ? pf_d_e_slices_[part] : pf_d_p_slices_[part];
    const NativeFmt& jf = mjobs_[e].fmt ? *mjobs_[e].fmt : *nfmt_;
    if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
        const ExpertJobMulti& mj = mjobs_[e];
        const uint8_t* down_ptr = nullptr;
        size_t down_bytes = 0;
        if (mj.planes && !mj.planes_fill) {
            const IqPlanesLayout g = iq_planes_layout(jf);
            down_ptr = mj.planes + g.down_off + (size_t) s.r0 * g.down_row;
            down_bytes = (size_t) (s.r1 - s.r0) * g.down_row;
        } else if (!jf.sparse_down) {
            down_ptr = mj.blob + jf.down_off + (size_t) s.r0 * jf.d_row;
            down_bytes = (size_t) (s.r1 - s.r0) * jf.d_row;
        }
        help_photofinish_ready(e, epoch, down_ptr, down_bytes);
    }
    native_down_range(e, s.r0, s.r1);
}

void ExpertPool::help_photofinish_ready(int e, uint32_t epoch, const uint8_t* down, size_t down_bytes) {
    PfStallClock clock;
    YieldSpin spin(kYieldEvery);
    const uint32_t p_gu_lim = (uint32_t) (fused_n_ * pf_gu_p_);
    const uint32_t e_gu_lim = (uint32_t) (fused_n_ * pf_gu_e_);
    bool loaded = false;
    while (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
        int i = claim_from(ghead_[0].h, epoch, p_gu_lim);
        if (i >= 0) {
            run_photofinish_task(false, i, epoch);
            done_.fetch_add(1, std::memory_order_release);
            continue;
        }
        i = claim_from(ghead_[1].h, epoch, e_gu_lim);
        if (i >= 0) {
            run_photofinish_task(true, i, epoch);
            done_.fetch_add(1, std::memory_order_release);
            continue;
        }
        if (!loaded && down != nullptr && down_bytes > 0) {
            prefetch_until_ready(e, down, down_bytes);
            loaded = true;
            continue;
        }
        spin();
        if (clock.expired(done_.load(std::memory_order_relaxed))) {
            basalt::log::error("basalt",
                               "the CPU expert pool stalled: the gate/up rows of expert %d of the photo-finish batch "
                               "did not finish (%u of %d tasks done) - stopping the engine so the server can start it again",
                               e, done_.load(), njobs_);
            stalled();
        }
    }
}

}  // namespace basalt::kernels::cpu

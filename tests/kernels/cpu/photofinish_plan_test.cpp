// tests/kernels/cpu/photofinish_plan_test.cpp - Unit tests for Predictive Photo-Finish Hetero-Scheduler:
//   1. Exact gap-free/overlap-free row coverage across odd total_rows, tile, n_P, n_E, and M.
//   2. P-only cutoff when t_p_only <= t_pe or t_pe <= E.alpha_us.
//   3. 3-way minimax optimality of plan_pcie_experts across edge cases and full brute-force sweep.
//   4. TDP probe convergence across T buckets + thermal shift re-probe + --reproducible bypass.
//   5. Bit-exactness (memcmp == 0) of asymmetric P/E ExpertPool execution against serial reference.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/photofinish_plan.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg, int a = 0, int b = 0, int c = 0) {
    if (!cond) {
        std::printf("FAIL: %s (a=%d b=%d c=%d)\n", msg, a, b, c);
        ++g_fail;
    }
}

void test_row_coverage() {
    const int totals[] = {1, 2, 3, 7, 13, 16, 31, 32, 63, 127, 255, 513, 1023, 2049, 4097};
    const int tiles[] = {1, 3, 7, 16, 32, 64};
    const int nps[] = {0, 1, 2, 3, 5, 7, 8};
    const int nes[] = {0, 1, 2, 3, 5, 9, 16};
    const double ratios[] = {0.25, 0.5, 1.0, 2.5};

    for (int total : totals) {
        for (int tile : tiles) {
            for (int np : nps) {
                for (int ne : nes) {
                    for (double ratio : ratios) {
                        const cpu::ClassCost p_cost{1.5, np > 0 ? 4.0 * np : 0.0, np};
                        const cpu::ClassCost e_cost{3.5, ne > 0 ? 4.0 * ratio * ne : 0.0, ne};
                        const cpu::SplitPlan plan = cpu::plan_pe_photofinish(total, tile, p_cost, e_cost);
                        check(plan.p_rows >= 0 && plan.e_rows >= 0, "non-negative rows", total, tile, np);
                        check(plan.p_rows + plan.e_rows == total, "p_rows + e_rows == total", total, plan.p_rows, plan.e_rows);
                        check(plan.wake_e == (plan.e_rows > 0), "wake_e matches e_rows > 0", total, plan.e_rows, plan.wake_e);

                        const std::vector<cpu::RowSlice> slices = cpu::assign_pe_slices(total, tile, plan, np, ne);
                        check(!slices.empty(), "non-empty slices", total, np, ne);
                        if (slices.empty()) continue;

                        std::vector<int> seen((size_t) total, 0);
                        check(slices.front().r0 == 0, "first slice starts at 0", total, slices.front().r0, tile);
                        check(slices.back().r1 == total, "last slice ends at total", total, slices.back().r1, tile);
                        for (size_t i = 0; i < slices.size(); ++i) {
                            const auto& s = slices[i];
                            check(s.r0 < s.r1, "strictly non-empty slice", s.r0, s.r1, total);
                            if (i > 0) check(slices[i - 1].r1 == s.r0, "contiguous slices", slices[i - 1].r1, s.r0, total);
                            for (int r = s.r0; r < s.r1; ++r) ++seen[(size_t) r];
                        }
                        for (int r = 0; r < total; ++r) {
                            if (seen[(size_t) r] != 1) {
                                check(false, "row covered exactly once", r, seen[(size_t) r], total);
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
}

void test_p_only_cutoff() {
    // Case 1: t_p_only <= E.alpha_us -> P finishes before E wakes up.
    {
        const cpu::ClassCost P{1.0, 20.0, 8};     // 64 rows -> t_p_only = 1.0 + 3.2 = 4.2 us
        const cpu::ClassCost E{10.0, 10.0, 16};   // E.alpha_us = 10.0 us > t_p_only
        const cpu::SplitPlan plan = cpu::plan_pe_photofinish(64, 16, P, E);
        check(!plan.wake_e && plan.p_rows == 64 && plan.e_rows == 0, "cutoff when t_p_only <= E.alpha_us",
              plan.p_rows, plan.e_rows, plan.wake_e);
    }
    // Case 2: Exact boundary t_p_only == E.alpha_us -> t_pe == E.alpha_us -> P-only.
    {
        const cpu::ClassCost P{2.0, 10.0, 4};     // 80 rows -> t_p_only = 10.0 us
        const cpu::ClassCost E{10.0, 5.0, 8};     // E.alpha_us = 10.0 us
        const cpu::SplitPlan plan = cpu::plan_pe_photofinish(80, 16, P, E);
        check(!plan.wake_e && plan.p_rows == 80 && plan.e_rows == 0, "cutoff at exact boundary t_pe == E.alpha_us",
              plan.p_rows, plan.e_rows, plan.wake_e);
    }
    // Case 3: E.n_units == 0 or E.rows_per_us == 0 -> homogeneous P-only fallback.
    {
        const cpu::ClassCost P{1.0, 16.0, 8};
        const cpu::ClassCost E{2.0, 0.0, 0};
        const cpu::SplitPlan plan = cpu::plan_pe_photofinish(2048, 32, P, E);
        check(!plan.wake_e && plan.p_rows == 2048 && plan.e_rows == 0, "homogeneous P-only fallback",
              plan.p_rows, plan.e_rows, plan.wake_e);
    }
    // Case 4: Large row count where E genuinely reduces makespan -> wake_e == true and makespan < t_p_only.
    {
        const cpu::ClassCost P{1.0, 20.0, 8};     // t_p_only(4096) = 205.8 us
        const cpu::ClassCost E{5.0, 12.0, 16};    // t_pe ~ (4096 + 20 + 60) / 32 = 130.5 us
        const cpu::SplitPlan plan = cpu::plan_pe_photofinish(4096, 32, P, E);
        check(plan.wake_e && plan.p_rows > 0 && plan.e_rows > 0 && plan.p_rows + plan.e_rows == 4096,
              "P+E active on large workload", plan.p_rows, plan.e_rows, plan.wake_e);
        check(plan.p_rows % 32 == 0, "tile-aligned P/E split boundary", plan.p_rows, 32, 0);
        const double t_p = P.alpha_us + (double) plan.p_rows / P.rows_per_us;
        const double t_e = E.alpha_us + (double) plan.e_rows / E.rows_per_us;
        const double t_p_only = P.alpha_us + 4096.0 / P.rows_per_us;
        check(std::max(t_p, t_e) < t_p_only, "P+E makespan strictly beats P-only");
    }
}

void test_pcie_minimax() {
    // Edge cases: M == 0, pcie_gbps == 0.
    check(cpu::plan_pcie_experts(0, 4e6, 32.0, 10.0, 0.0, 150.0, 5.0) == 0, "M=0 returns 0");
    check(cpu::plan_pcie_experts(8, 4e6, 0.0, 10.0, 0.0, 150.0, 5.0) == 0, "pcie_gbps=0 returns 0");
    check(cpu::plan_pcie_experts(8, 4e6, -1.0, 10.0, 0.0, 150.0, 5.0) == 0, "negative pcie_gbps returns 0");

    // Very fast PCIe vs slow CPU -> offload all M experts.
    check(cpu::plan_pcie_experts(8, 1e6, 64.0, 2.0, 0.0, 500.0, 10.0) == 8, "fast PCIe takes all experts");
    // Very slow PCIe vs fast CPU -> offload 0 experts.
    check(cpu::plan_pcie_experts(8, 16e6, 1.0, 20.0, 0.0, 20.0, 2.0) == 0, "slow PCIe takes 0 experts");

    // Brute-force minimax verification across diverse parameter regimes.
    const double exp_bytes_list[] = {1.5e6, 4.0e6, 12.0e6};
    const double pcie_gbps_list[] = {4.0, 16.0, 32.0, 64.0};
    const double gpu_gemv_list[] = {0.0, 10.0, 40.0};
    const double slack_list[] = {0.0, 50.0, 300.0};
    const double cpu_exp_list[] = {40.0, 150.0, 400.0};
    const double doorbell_list[] = {0.0, 8.0, 30.0};

    for (int M : {1, 2, 3, 5, 8, 13, 24, 64}) {
        for (double eb : exp_bytes_list) {
            for (double bw : pcie_gbps_list) {
                for (double gg : gpu_gemv_list) {
                    for (double sl : slack_list) {
                        for (double ce : cpu_exp_list) {
                            for (double db : doorbell_list) {
                                const int got = cpu::plan_pcie_experts(M, eb, bw, gg, sl, ce, db);
                                check(got >= 0 && got <= M, "m in [0..M]", got, M, 0);

                                const double per_pcie = eb / (bw * 1e3) + gg;
                                auto obj = [&](int m) {
                                    const double tp = m <= 0 ? 0.0 : std::max(0.0, (double) m * per_pcie - sl);
                                    const int k = M - m;
                                    const double tc = k <= 0 ? 0.0 : db + (double) k * ce;
                                    return std::max(tp, tc);
                                };
                                double brute_best = obj(0);
                                for (int m = 1; m <= M; ++m) brute_best = std::min(brute_best, obj(m));
                                const double got_obj = obj(got);
                                check(got_obj <= brute_best + 1e-9, "exact minimax optimality", got, M, 0);
                            }
                        }
                    }
                }
            }
        }
    }
}

void test_tdp_probe() {
    // Verify independent convergence across T=1, T=2..3, T=4..8 buckets and quant classes.
    cpu::TdpProbe probe(/*bypassed=*/false, /*probe_interval=*/64);

    // Bucket (T=1, q=0): POnly is fastest (e.g. light decode, shared-TDP favors P-only).
    // Bucket (T=2, q=0): PE is fastest.
    // Bucket (T=6, q=0): PEPcie is fastest.
    // Bucket (T=1, q=3): PPcie is fastest.
    auto sim_us = [](int tok, int q, cpu::ExecMode m, bool thermal_shift) -> double {
        if (tok == 1 && q == 0) {
            if (thermal_shift) {
                // After thermal shift, PPcie becomes fastest.
                const double t[4] = {180.0, 210.0, 110.0, 150.0};
                return t[(int) m];
            }
            const double t[4] = {100.0, 140.0, 160.0, 180.0};
            return t[(int) m];
        }
        if (tok == 2 && q == 0) {
            const double t[4] = {200.0, 110.0, 190.0, 150.0};
            return t[(int) m];
        }
        if (tok == 6 && q == 0) {
            const double t[4] = {300.0, 220.0, 180.0, 120.0};
            return t[(int) m];
        }
        const double t[4] = {250.0, 240.0, 115.0, 170.0};
        return t[(int) m];
    };

    // Cold-start sweep (4 layers per bucket) should converge immediately.
    for (int step = 0; step < 8; ++step) {
        for (auto [tok, q] : {std::pair{1, 0}, std::pair{2, 0}, std::pair{6, 0}, std::pair{1, 3}}) {
            const cpu::ExecMode m = probe.select_mode(tok, q);
            probe.record(tok, q, m, sim_us(tok, q, m, false), 1000);
        }
    }
    check(probe.active_mode(1, 0) == cpu::ExecMode::POnly, "T=1 q=0 converges to POnly", (int) probe.active_mode(1, 0));
    check(probe.active_mode(2, 0) == cpu::ExecMode::PE, "T=2..3 q=0 converges to PE", (int) probe.active_mode(2, 0));
    check(probe.active_mode(6, 0) == cpu::ExecMode::PEPcie, "T=4..8 q=0 converges to PEPcie", (int) probe.active_mode(6, 0));
    check(probe.active_mode(1, 3) == cpu::ExecMode::PPcie, "T=1 q=3 converges to PPcie", (int) probe.active_mode(1, 3));

    // Simulate thermal/TDP shift on (T=1, q=0): re-probes every N=64 layers and switches to PPcie.
    for (int step = 0; step < 140; ++step) {
        const cpu::ExecMode m = probe.select_mode(1, 0);
        probe.record(1, 0, m, sim_us(1, 0, m, true), 1000);
    }
    check(probe.active_mode(1, 0) == cpu::ExecMode::PPcie, "TDP probe re-converges after N=64 thermal shift",
          (int) probe.active_mode(1, 0));

    // Verify --reproducible / --diag-tier-frozen bypass: deterministic default, zero state mutation.
    cpu::TdpProbe repro(/*bypassed=*/true, /*probe_interval=*/64, cpu::ExecMode::PEPcie);
    check(repro.bypassed(), "reproducible bypass flag is set");
    for (int step = 0; step < 100; ++step) {
        const cpu::ExecMode m = repro.select_mode(1, 0);
        check(m == cpu::ExecMode::PEPcie, "bypass returns deterministic default mode", (int) m);
        repro.record(1, 0, m, 50.0, 1000);
    }
    check(repro.mode_observations(1, 0, cpu::ExecMode::PEPcie) == 0, "bypass records zero observations");

    // Verify pending probe stays pending when a layer mask disallows the mode being probed.
    cpu::TdpProbe masked(/*bypassed=*/false, /*probe_interval=*/64);
    const uint8_t p_and_e = cpu::kModeBitPOnly | cpu::kModeBitPE;
    const uint8_t all_modes = cpu::kModeMaskAll;
    // Step 0 probes POnly (mode 0) -> advances probe_idx to 1 (PE).
    check(masked.select_mode(1, 2, all_modes) == cpu::ExecMode::POnly, "masked probe starts at POnly");
    masked.record(1, 2, cpu::ExecMode::POnly, 200.0, 1000, all_modes);
    // Step 1: mask only allows POnly (mode 0), so PE (probe_idx=1) is disallowed; recording POnly must NOT advance probe_idx.
    masked.record(1, 2, cpu::ExecMode::POnly, 190.0, 1000, cpu::kModeBitPOnly);
    check(masked.select_mode(1, 2, p_and_e) == cpu::ExecMode::PE, "pending probe_idx=PE preserved across disallowed mask");
}

void test_ubsan_and_cap_guards() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // plan_pe_photofinish with NaN / Inf inputs must never produce negative or out-of-range rows.
    for (double bad : {nan, inf, -inf}) {
        const cpu::SplitPlan p1 = cpu::plan_pe_photofinish(256, 16, {bad, bad, 4}, {2.0, 10.0, 4});
        check(p1.p_rows >= 0 && p1.e_rows >= 0 && p1.p_rows + p1.e_rows == 256, "plan_pe_photofinish bad P guard");
        const cpu::SplitPlan p2 = cpu::plan_pe_photofinish(256, 16, {1.0, 20.0, 4}, {bad, bad, 4});
        check(p2.p_rows == 256 && p2.e_rows == 0 && !p2.wake_e, "plan_pe_photofinish bad E guard");
        const cpu::SplitPlan p3 = cpu::plan_pe_photofinish(256, 16, {bad, 20.0, 4}, {bad, 10.0, 4});
        check(p3.p_rows >= 0 && p3.e_rows >= 0 && p3.p_rows + p3.e_rows == 256, "plan_pe_photofinish bad alpha guard");
    }

    // plan_pcie_experts with NaN / Inf inputs must return in [0..M] with zero UB.
    for (double bad : {nan, inf, -inf}) {
        const int m1 = cpu::plan_pcie_experts(8, bad, 32.0, 10.0, 0.0, 100.0, 5.0);
        const int m2 = cpu::plan_pcie_experts(8, 4e6, bad, 10.0, 0.0, 100.0, 5.0);
        const int m3 = cpu::plan_pcie_experts(8, 4e6, 32.0, bad, bad, 100.0, bad);
        const int m4 = cpu::plan_pcie_experts(8, 4e6, 32.0, 10.0, 0.0, bad, 5.0);
        check(m1 == 0 && m2 == 0 && m4 == 0, "plan_pcie_experts non-finite core inputs return 0");
        check(m3 >= 0 && m3 <= 8, "plan_pcie_experts non-finite aux inputs clamped to [0..M]", m3);
    }

    // assign_pe_slices with cap == 1 must cover [0, total_rows) in a single slice.
    cpu::RowSlice one{};
    const cpu::SplitPlan split_pe{100, 156, true};
    check(cpu::assign_pe_slices(256, 16, split_pe, 4, 4, &one, 1) == 1, "cap=1 emits 1 slice (P+E)");
    check(one.r0 == 0 && one.r1 == 256 && !one.is_e, "cap=1 covers [0, 256) with is_e=false");
    const cpu::SplitPlan split_e_only{0, 256, true};
    check(cpu::assign_pe_slices(256, 16, split_e_only, 4, 4, &one, 1) == 1, "cap=1 emits 1 slice (E-only)");
    check(one.r0 == 0 && one.r1 == 256 && one.is_e, "cap=1 covers [0, 256) with is_e=true");

    // TdpProbe::record with NaN / Inf elapsed_us must ignore without corrupting EMA or observations.
    cpu::TdpProbe probe(false, 64);
    probe.record(1, 0, cpu::ExecMode::POnly, nan, 1000);
    probe.record(1, 0, cpu::ExecMode::POnly, inf, 1000);
    probe.record(1, 0, cpu::ExecMode::POnly, -inf, 1000);
    check(probe.mode_observations(1, 0, cpu::ExecMode::POnly) == 0, "TdpProbe ignores non-finite elapsed_us");
}

void fill_q5k_blob(uint8_t* p, const cpu::NativeFmt& f, uint64_t seed) {
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= f.bytes; i += 8) {
        const uint64_t v = rng();
        std::memcpy(p + i, &v, 8);
    }
    auto fix_scales = [&](size_t off, size_t len) {
        const size_t bs = ggml_type_size(GGML_TYPE_Q5_K);
        for (size_t b = 0; b + bs <= len; b += bs) {
            const uint16_t sc[2] = {(uint16_t) (0x2800 + (p[off + b] & 0xff)),
                                    (uint16_t) (0x2800 + (p[off + b + 2] & 0xff))};
            std::memcpy(p + off + b, sc, sizeof(sc));
        }
    };
    fix_scales(0, 2 * f.up_off);
    fix_scales(f.down_off, f.bytes - f.down_off);
}

void serial_native_expert(const cpu::NativeFmt& f, const uint8_t* blob, const void* const* nact, int nt,
                          float* const* out) {
    std::vector<float> ff_buf((size_t) nt * (size_t) f.n_ff);
    std::vector<uint8_t> hq_buf((size_t) nt * cpu::kNativeHBytes);
    float* ffp[cpu::MAXT] = {};
    const void* hqp[cpu::MAXT] = {};
    for (int t = 0; t < nt; ++t) ffp[t] = ff_buf.data() + (size_t) t * (size_t) f.n_ff;
    cpu::native_gu_rows(f, blob, nact, nt, ffp, 0, (int) f.n_ff);
    for (int t = 0; t < nt; ++t) {
        uint8_t* dst = hq_buf.data() + (size_t) t * cpu::kNativeHBytes;
        cpu::native_quant_h(f, ffp[t], dst);
        hqp[t] = dst;
    }
    cpu::native_down_rows(f, blob, hqp, nt, out, 0, (int) f.n_embd);
}

void test_pool_bit_exactness() {
    if (!cpu::cpu_kernels_ok()) {
        std::printf("photofinish_plan_test: skipping ExpertPool bit-exactness (no AVX2/NEON)\n");
        return;
    }
    constexpr int kEmbd = 512;
    constexpr int kFF = 512;
    constexpr int kExperts = 7;
    constexpr int kMaxTok = 4;

    cpu::NativeFmt f{};
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, kEmbd, kFF, f, err)) {
        std::printf("FAIL: native_fmt(Q5_K): %s\n", err.c_str());
        ++g_fail;
        return;
    }

    std::vector<std::vector<uint8_t>> blobs((size_t) kExperts, std::vector<uint8_t>(f.bytes));
    for (int e = 0; e < kExperts; ++e) fill_q5k_blob(blobs[(size_t) e].data(), f, 0x12345678ull + (uint64_t) e);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<uint8_t>> nact((size_t) kMaxTok, std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<float> x((size_t) kEmbd);
    for (int t = 0; t < kMaxTok; ++t) {
        for (float& v : x) v = nd(rng);
        cpu::native_quant_act(f, x.data(), nact[(size_t) t].data());
    }

    // Reference outputs from single-threaded serial execution.
    const int nts[kExperts] = {1, 2, 3, 4, 1, 3, 2};
    std::vector<std::vector<float>> ref((size_t) kExperts * kMaxTok, std::vector<float>((size_t) kEmbd, 0.f));
    for (int e = 0; e < kExperts; ++e) {
        const void* act_ptrs[cpu::MAXT] = {};
        float* out_ptrs[cpu::MAXT] = {};
        for (int t = 0; t < nts[e]; ++t) {
            act_ptrs[t] = nact[(size_t) t].data();
            out_ptrs[t] = ref[(size_t) e * kMaxTok + (size_t) t].data();
        }
        serial_native_expert(f, blobs[(size_t) e].data(), act_ptrs, nts[e], out_ptrs);
    }

    const int hw = (int) std::thread::hardware_concurrency();
    const int workers = std::max(3, std::min(7, hw > 1 ? hw - 1 : 3));
    cpu::ExpertPool pool(workers);

    // Test both asymmetric P+E active and P-only cutoff, across both sync and async pool paths.
    struct Case {
        const char* name;
        cpu::ClassCost p;
        cpu::ClassCost e;
        int p_workers;
        bool async_path;
    };
    const Case cases[] = {
        {"P+E asymmetric sync (3P+5E)", {1.0, 24.0, 3}, {3.0, 10.0, 5}, 2, false},
        {"P+E asymmetric async (2P+3E)", {1.0, 18.0, 2}, {2.5, 9.0, 3}, 1, true},
        {"P-only cutoff sync (high E alpha)", {1.0, 50.0, 4}, {500.0, 10.0, 4}, 2, false},
        {"P-only cutoff async (E disabled)", {1.0, 20.0, 3}, {2.0, 0.0, 0}, 2, true},
    };

    for (const Case& tc : cases) {
        pool.configure_photofinish(tc.p, tc.e, tc.p_workers);
        std::vector<std::vector<float>> got((size_t) kExperts * kMaxTok, std::vector<float>((size_t) kEmbd, -999.0f));
        std::vector<cpu::ExpertJobMulti> jobs((size_t) kExperts);
        for (int e = 0; e < kExperts; ++e) {
            jobs[(size_t) e].blob = blobs[(size_t) e].data();
            jobs[(size_t) e].nt = nts[e];
            for (int t = 0; t < nts[e]; ++t) {
                jobs[(size_t) e].nact[t] = nact[(size_t) t].data();
                jobs[(size_t) e].out[t] = got[(size_t) e * kMaxTok + (size_t) t].data();
            }
        }
        if (tc.async_path) {
            if (pool.start_split_multi_native(f, jobs.data(), kExperts)) pool.finish_split_multi_native();
        } else {
            pool.run_split_multi_native(f, jobs.data(), kExperts, /*decode=*/true);
        }
        for (int e = 0; e < kExperts; ++e) {
            for (int t = 0; t < nts[e]; ++t) {
                const auto& w = ref[(size_t) e * kMaxTok + (size_t) t];
                const auto& g = got[(size_t) e * kMaxTok + (size_t) t];
                const int cmp = std::memcmp(w.data(), g.data(), w.size() * sizeof(float));
                if (cmp != 0) {
                    std::printf("FAIL: bit-exactness mismatch in %s expert=%d tok=%d\n", tc.name, e, t);
                    ++g_fail;
                    break;
                }
            }
        }
    }
    pool.disable_photofinish();
}

void bench_planner_ns() {
    const cpu::ClassCost P{1.5, 24.0, 8};
    const cpu::ClassCost E{4.5, 14.0, 16};
    cpu::RowSlice slices[32];
    volatile int sink = 0;
    constexpr int kIters = 100000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        const cpu::SplitPlan plan = cpu::plan_pe_photofinish(2048 + (i & 31), 32, P, E);
        const int n = cpu::assign_pe_slices(2048 + (i & 31), 32, plan, 8, 16, slices, 32);
        const int m = cpu::plan_pcie_experts(8, 4.0e6, 32.0, 12.0, 0.0, 160.0, 5.0);
        sink += n + m;
    }
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / kIters;
    std::printf("photofinish_plan_test: planner latency %.1f ns/layer (sink=%d)\n", ns, (int) sink);
}

}  // namespace

int main() {
    test_row_coverage();
    test_p_only_cutoff();
    test_pcie_minimax();
    test_tdp_probe();
    test_ubsan_and_cap_guards();
    test_pool_bit_exactness();
    bench_planner_ns();
    if (g_fail == 0) std::printf("photofinish_plan_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}

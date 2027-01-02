// tests/models/glm5next/kda_anisowy_test.cu - Parity, extreme-decay stability, and latency microbench for
// AnisoWY-KDA (midpoint-anchored Tensor-Core chunkwise WY linear attention) against sequential kda_scan.
#include "models/glm5next/kernels/kda.hpp"

#include "basalt/core/diag_names.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

struct Lcg {
    unsigned long long s = 14695981039346656037ull;
    float uniform() {  // [0, 1)
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (float) (double) (s >> 11) / 9007199254740992.0f;
    }
    float sym() { return uniform() * 2.0f - 1.0f; }  // [-1, 1)
};

enum class DecayMode { Normal, ExtremeFast, Zero, DegenerateZeroFactor, BetaZero, BetaTwo };

const char* decay_name(DecayMode m) {
    switch (m) {
        case DecayMode::Normal: return "normal [-0.5, 0]";
        case DecayMode::ExtremeFast: return "extreme [-20, -5]";
        case DecayMode::Zero: return "zero (g=1)";
        case DecayMode::DegenerateZeroFactor: return "degenerate (g=0)";
        case DecayMode::BetaZero: return "beta=0";
        case DecayMode::BetaTwo: return "beta=2";
    }
    return "?";
}

void build_fronts(std::vector<float>& fronts, int rows, int n_heads, int dk, DecayMode mode, Lcg& rng) {
    const size_t n = (size_t) n_heads * dk;
    const size_t stride = 4 * n + 2 * (size_t) n_heads;
    fronts.assign((size_t) rows * stride, 0.0f);
    const float qscale = 1.0f / std::sqrt((float) dk);

    for (int t = 0; t < rows; ++t) {
        float* f = fronts.data() + (size_t) t * stride;
        for (int h = 0; h < n_heads; ++h) {
            float* qh = f + (size_t) h * dk;
            float* kh = f + n + (size_t) h * dk;
            float* vh = f + 2 * n + (size_t) h * dk;
            float* gh = f + 3 * n + (size_t) h * dk;
            float sq = 0.0f, sk = 0.0f;
            for (int j = 0; j < dk; ++j) {
                qh[j] = rng.sym();
                kh[j] = rng.sym();
                vh[j] = rng.sym();
                sq += qh[j] * qh[j];
                sk += kh[j] * kh[j];
            }
            const float iq = qscale / std::sqrt(sq + 1e-6f);
            const float ik = 1.0f / std::sqrt(sk + 1e-6f);
            float dotqk = 0.0f;
            for (int j = 0; j < dk; ++j) {
                qh[j] *= iq;
                kh[j] *= ik;
                dotqk = fmaf(qh[j], kh[j], dotqk);
                if (mode == DecayMode::Normal || mode == DecayMode::BetaZero || mode == DecayMode::BetaTwo) {
                    const float glog = -0.5f * rng.uniform();
                    gh[j] = std::exp(glog);
                } else if (mode == DecayMode::ExtremeFast) {
                    const float glog = -5.0f - 15.0f * rng.uniform();  // [-20, -5]
                    gh[j] = std::exp(glog);
                } else if (mode == DecayMode::Zero) {
                    gh[j] = 1.0f;
                } else {
                    gh[j] = (j % 3 == 0) ? 0.0f : std::exp(-10.0f * rng.uniform());
                }
            }
            if (mode == DecayMode::BetaZero) {
                f[4 * n + h] = 0.0f;
            } else if (mode == DecayMode::BetaTwo) {
                f[4 * n + h] = 2.0f;
            } else {
                f[4 * n + h] = 0.1f + 0.8f * rng.uniform();
            }
            f[4 * n + n_heads + h] = dotqk;
        }
    }
}

struct Metrics {
    double max_abs = 0.0;
    double rel_rms = 0.0;
    double sqnr_db = 0.0;
    bool all_finite = true;
};

Metrics compare(const std::vector<float>& ref, const std::vector<float>& got) {
    Metrics m;
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            m.all_finite = false;
            continue;
        }
        const double d = (double) got[i] - (double) ref[i];
        const double ad = std::fabs(d);
        if (ad > m.max_abs) m.max_abs = ad;
        err2 += d * d;
        ref2 += (double) ref[i] * (double) ref[i];
    }
    m.rel_rms = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    m.sqnr_db = (err2 > 0.0 && ref2 > 0.0) ? (10.0 * std::log10(ref2 / err2)) : 120.0;
    return m;
}

float* d_alloc(size_t floats) {
    void* p = nullptr;
    if (cudaMalloc(&p, floats * sizeof(float)) != cudaSuccess) {
        std::printf("FAIL: cudaMalloc(%zu floats)\n", floats);
        std::exit(1);
    }
    return static_cast<float*>(p);
}

void run_parity_case(int rows, int n_heads, DecayMode mode, bool via_dispatch, Lcg& rng) {
    constexpr int kDk = 128;
    const size_t n_state = (size_t) n_heads * kDk * kDk;
    const size_t n_out = (size_t) rows * n_heads * kDk;

    std::vector<float> h_state0(n_state), h_fronts;
    for (auto& x : h_state0) x = 0.25f * rng.sym();
    build_fronts(h_fronts, rows, n_heads, kDk, mode, rng);

    float* d_fronts = d_alloc(h_fronts.size());
    float* d_state_ref = d_alloc(n_state);
    float* d_state_got = d_alloc(n_state);
    float* d_out_ref = d_alloc(n_out);
    float* d_out_got = d_alloc(n_out);

    cudaMemcpy(d_fronts, h_fronts.data(), h_fronts.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_state_ref, h_state0.data(), n_state * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_state_got, h_state0.data(), n_state * sizeof(float), cudaMemcpyHostToDevice);

    const bool ok_ref = basalt::models::glm5next::kda_scan_sequential(d_state_ref, d_fronts, d_out_ref, rows, n_heads,
                                                                      kDk, kDk, 0);
    const bool ok_got =
        via_dispatch ? basalt::models::glm5next::kda_scan(d_state_got, d_fronts, d_out_got, rows, n_heads, kDk, kDk, 0)
                     : basalt::models::glm5next::kda_scan_anisowy(d_state_got, d_fronts, d_out_got, rows, n_heads, kDk,
                                                                  kDk, 0);
    check(ok_ref && ok_got, "kda scan launch returned true");
    check(cudaGetLastError() == cudaSuccess, "no CUDA launch error");
    check(cudaDeviceSynchronize() == cudaSuccess, "CUDA synchronize succeeded");

    std::vector<float> h_out_ref(n_out), h_out_got(n_out), h_state_ref(n_state), h_state_got(n_state);
    cudaMemcpy(h_out_ref.data(), d_out_ref, n_out * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_got.data(), d_out_got, n_out * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_state_ref.data(), d_state_ref, n_state * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_state_got.data(), d_state_got, n_state * sizeof(float), cudaMemcpyDeviceToHost);

    const Metrics mo = compare(h_out_ref, h_out_got);
    const Metrics ms = compare(h_state_ref, h_state_got);
    std::printf("T=%3d %-18s (%s): out[max=%.2e rel=%.2e sqnr=%.1fdB] state[max=%.2e rel=%.2e sqnr=%.1fdB]\n", rows,
                decay_name(mode), via_dispatch ? "dispatch" : "anisowy ", mo.max_abs, mo.rel_rms, mo.sqnr_db,
                ms.max_abs, ms.rel_rms, ms.sqnr_db);

    check(mo.all_finite && ms.all_finite, "all outputs and states finite (no NaN/Inf)");
    if (via_dispatch && rows < 32) {
        check(mo.max_abs == 0.0 && ms.max_abs == 0.0, "T < 32 preserves exact sequential decode path");
    } else {
        check(mo.rel_rms < 5e-3 && ms.rel_rms < 5e-3, "rel_rms within TF32 tolerance (< 5e-3)");
        check(mo.sqnr_db > 45.0 && ms.sqnr_db > 45.0, "SQNR > 45 dB");
    }

    cudaFree(d_fronts);
    cudaFree(d_state_ref);
    cudaFree(d_state_got);
    cudaFree(d_out_ref);
    cudaFree(d_out_got);
}

void run_microbench(int rows, int n_heads, Lcg& rng) {
    constexpr int kDk = 128;
    constexpr int kWarmup = 5;
    constexpr int kIters = 25;
    const size_t n_state = (size_t) n_heads * kDk * kDk;
    const size_t n_out = (size_t) rows * n_heads * kDk;

    std::vector<float> h_state0(n_state, 0.05f), h_fronts;
    build_fronts(h_fronts, rows, n_heads, kDk, DecayMode::Normal, rng);

    float* d_fronts = d_alloc(h_fronts.size());
    float* d_state = d_alloc(n_state);
    float* d_out = d_alloc(n_out);
    cudaMemcpy(d_fronts, h_fronts.data(), h_fronts.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_state, h_state0.data(), n_state * sizeof(float), cudaMemcpyHostToDevice);

    auto time_us = [&](auto fn) -> float {
        for (int i = 0; i < kWarmup; ++i) fn();
        cudaDeviceSynchronize();
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0, 0);
        for (int i = 0; i < kIters; ++i) fn();
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        return (ms * 1000.0f) / (float) kIters;
    };

    const float us_seq = time_us([&] {
        basalt::models::glm5next::kda_scan_sequential(d_state, d_fronts, d_out, rows, n_heads, kDk, kDk, 0);
    });
    cudaMemcpy(d_state, h_state0.data(), n_state * sizeof(float), cudaMemcpyHostToDevice);
    const float us_wy = time_us([&] {
        basalt::models::glm5next::kda_scan_anisowy(d_state, d_fronts, d_out, rows, n_heads, kDk, kDk, 0);
    });
    std::printf("BENCH T=%3d H=%d D=%d: seq=%7.1f us  anisowy=%7.1f us  speedup=%.2fx\n", rows, n_heads, kDk, us_seq,
                us_wy, us_wy > 0.0f ? us_seq / us_wy : 0.0f);

    cudaFree(d_fronts);
    cudaFree(d_state);
    cudaFree(d_out);
}

}  // namespace

int main() {
    int n_gpus = 0;
    if (cudaGetDeviceCount(&n_gpus) != cudaSuccess) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    bool have_device = false;
    for (int d = 0; d < n_gpus; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        if (prop.major == 12) {
            if (cudaSetDevice(d) != cudaSuccess) continue;
            have_device = true;
            break;
        }
    }
    if (!have_device) {
        std::printf("SKIP: no sm_120 device\n");
        return 77;
    }

    Lcg rng;
    constexpr int kTestHeads = 8;

    // 1. Decay & beta regime matrix at T = 64 (normal, extreme fast decay, zero decay, degenerate g = 0, beta = 0 / 2).
    run_parity_case(64, kTestHeads, DecayMode::Normal, false, rng);
    run_parity_case(64, kTestHeads, DecayMode::ExtremeFast, false, rng);
    run_parity_case(64, kTestHeads, DecayMode::Zero, false, rng);
    run_parity_case(64, kTestHeads, DecayMode::DegenerateZeroFactor, false, rng);
    run_parity_case(64, kTestHeads, DecayMode::BetaZero, false, rng);
    run_parity_case(64, kTestHeads, DecayMode::BetaTwo, false, rng);

    // 2. Mixed sequence lengths via kda_scan dispatch (preserving exact T < 32 decode path).
    const int lengths[] = {1, 15, 32, 33, 63, 64, 65, 128, 256};
    for (int T : lengths) {
        run_parity_case(T, kTestHeads, DecayMode::Normal, true, rng);
    }
    run_parity_case(128, kTestHeads, DecayMode::ExtremeFast, true, rng);

    // 3. Verify exp_flag("anisowy_kda", 0) opt-out routes cleanly to exact sequential scan.
    basalt::core::diagnostic_names().exp["anisowy_kda"] = 0.0;
    {
        const int rows = 64;
        constexpr int kDk = 128;
        const size_t n_state = (size_t) kTestHeads * kDk * kDk;
        const size_t n_out = (size_t) rows * kTestHeads * kDk;
        std::vector<float> h_state0(n_state, 0.1f), h_fronts;
        build_fronts(h_fronts, rows, kTestHeads, kDk, DecayMode::Normal, rng);
        float* d_f = d_alloc(h_fronts.size());
        float* d_s1 = d_alloc(n_state);
        float* d_s2 = d_alloc(n_state);
        float* d_o1 = d_alloc(n_out);
        float* d_o2 = d_alloc(n_out);
        cudaMemcpy(d_f, h_fronts.data(), h_fronts.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_s1, h_state0.data(), n_state * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_s2, h_state0.data(), n_state * sizeof(float), cudaMemcpyHostToDevice);
        basalt::models::glm5next::kda_scan_sequential(d_s1, d_f, d_o1, rows, kTestHeads, kDk, kDk, 0);
        basalt::models::glm5next::kda_scan(d_s2, d_f, d_o2, rows, kTestHeads, kDk, kDk, 0);
        cudaDeviceSynchronize();
        std::vector<float> o1(n_out), o2(n_out);
        cudaMemcpy(o1.data(), d_o1, n_out * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(o2.data(), d_o2, n_out * sizeof(float), cudaMemcpyDeviceToHost);
        const Metrics m = compare(o1, o2);
        check(m.max_abs == 0.0, "exp_flag anisowy_kda=0 forces exact sequential scan");
        cudaFree(d_f);
        cudaFree(d_s1);
        cudaFree(d_s2);
        cudaFree(d_o1);
        cudaFree(d_o2);
    }
    basalt::core::diagnostic_names().exp.erase("anisowy_kda");

    // 4. Latency microbench at n_head = 32, head_dim = 128 for T = 64, 128, 256.
    run_microbench(64, 32, rng);
    run_microbench(128, 32, rng);
    run_microbench(256, 32, rng);

    if (g_failures != 0) {
        std::printf("KDA ANISOWY TEST: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("KDA ANISOWY TEST: ok\n");
    return 0;
}

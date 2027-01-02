// tests/core/graph_while_test.cu - Unit, parity, early-exit, reuse, and latency microbench for WhileGraph (GhostLoop).
#include "basalt/core/graph_while.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include "basalt/platform/clock.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kVecLen = 1024;
constexpr int kMaxIters = 32;
constexpr int kThreads = 256;

// Deterministic stateful step kernel: updates `state[i]` in-place and records a per-iteration trace.
__global__ void step_update_kernel(float* __restrict__ state, float* __restrict__ trace,
                                   const basalt::core::WhileControl* __restrict__ ctrl, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int iter = ctrl->iter;
    const float x = state[idx];
    const float scale = 0.997f + 0.0001f * static_cast<float>(iter);
    const float bias = 0.0125f * static_cast<float>((idx + iter) & 31);
    const float y = fmaf(scale, x, bias);
    state[idx] = y;
    trace[static_cast<size_t>(iter) * static_cast<size_t>(n) + static_cast<size_t>(idx)] = y;
}

// Host-loop equivalent taking `iter` as an explicit scalar argument (exact same arithmetic).
__global__ void step_update_host_iter_kernel(float* __restrict__ state, float* __restrict__ trace, int iter, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float x = state[idx];
    const float scale = 0.997f + 0.0001f * static_cast<float>(iter);
    const float bias = 0.0125f * static_cast<float>((idx + iter) & 31);
    const float y = fmaf(scale, x, bias);
    state[idx] = y;
    trace[static_cast<size_t>(iter) * static_cast<size_t>(n) + static_cast<size_t>(idx)] = y;
}

// Device-side early-exit predicate run in prelude (for stop_at == 0).
__global__ void prelude_stop_check_kernel(const int32_t* __restrict__ stop_at_dev,
                                          basalt::core::WhileControl* __restrict__ ctrl) {
    if (*stop_at_dev <= 0) ctrl->early_exit = 1;
}

// Device-side early-exit predicate run inside loop body (breaks after iteration `stop_at - 1`).
__global__ void body_stop_check_kernel(const int32_t* __restrict__ stop_at_dev,
                                       basalt::core::WhileControl* __restrict__ ctrl) {
    if (ctrl->iter + 1 >= *stop_at_dev) ctrl->early_exit = 1;
}

// Minimal 1-thread workload for launch-overhead microbench.
__global__ void bench_noop_kernel(int32_t* __restrict__ acc) {
    acc[0] = acc[0] + 1;
}

bool check_cuda(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

std::vector<float> make_initial_state() {
    std::vector<float> v(kVecLen);
    for (int i = 0; i < kVecLen; ++i) v[static_cast<size_t>(i)] = static_cast<float>((i % 67) - 33) * 0.03125f;
    return v;
}

bool run_host_reference(cudaStream_t s, const std::vector<float>& init, int n_iters, float* d_state, float* d_trace,
                        std::vector<float>& h_state, std::vector<float>& h_trace) {
    const size_t state_bytes = init.size() * sizeof(float);
    const size_t trace_bytes = static_cast<size_t>(kMaxIters) * init.size() * sizeof(float);
    if (!check_cuda(cudaMemcpyAsync(d_state, init.data(), state_bytes, cudaMemcpyHostToDevice, s), "ref state H2D"))
        return false;
    if (!check_cuda(cudaMemsetAsync(d_trace, 0x5A, trace_bytes, s), "ref trace memset")) return false;
    const unsigned blocks = static_cast<unsigned>((kVecLen + kThreads - 1) / kThreads);
    for (int it = 0; it < n_iters; ++it) {
        step_update_host_iter_kernel<<<blocks, kThreads, 0, s>>>(d_state, d_trace, it, kVecLen);
    }
    if (!check_cuda(cudaGetLastError(), "ref kernel launch")) return false;
    h_state.resize(init.size());
    h_trace.resize(static_cast<size_t>(kMaxIters) * init.size());
    if (!check_cuda(cudaMemcpyAsync(h_state.data(), d_state, state_bytes, cudaMemcpyDeviceToHost, s), "ref state D2H") ||
        !check_cuda(cudaMemcpyAsync(h_trace.data(), d_trace, trace_bytes, cudaMemcpyDeviceToHost, s), "ref trace D2H") ||
        !check_cuda(cudaStreamSynchronize(s), "ref sync")) {
        return false;
    }
    return true;
}

bool verify_bit_exact(const char* label, int expected_iters, const basalt::core::WhileControl& ctrl_out,
                      const std::vector<float>& got_state, const std::vector<float>& ref_state,
                      const std::vector<float>& got_trace, const std::vector<float>& ref_trace) {
    if (ctrl_out.iter != expected_iters) {
        std::fprintf(stderr, "FAIL %s: expected iter=%d, got iter=%d\n", label, expected_iters, ctrl_out.iter);
        return false;
    }
    if (std::memcmp(got_state.data(), ref_state.data(), got_state.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL %s: final state bit mismatch\n", label);
        return false;
    }
    if (std::memcmp(got_trace.data(), ref_trace.data(), got_trace.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL %s: per-iteration trace bit mismatch\n", label);
        return false;
    }
    return true;
}

double median_us(std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

bool run_microbench(cudaStream_t s) {
    int32_t* d_acc = nullptr;
    if (!check_cuda(cudaMalloc(&d_acc, sizeof(int32_t)), "bench malloc")) return false;

    basalt::core::WhileGraph wg;
    std::string err;
    auto body = [&](void* cap_s, basalt::core::WhileControl*, std::string&) -> bool {
        bench_noop_kernel<<<1, 1, 0, static_cast<cudaStream_t>(cap_s)>>>(d_acc);
        return true;
    };
    if (!wg.capture(s, body, err)) {
        std::fprintf(stderr, "FAIL bench capture: %s\n", err.c_str());
        cudaFree(d_acc);
        return false;
    }

    const int bench_ns[2] = {8, 16};
    constexpr int kWarmup = 25;
    constexpr int kTrials = 200;

    for (int n : bench_ns) {
        // Warmup both paths and sanity-check counter.
        for (int w = 0; w < kWarmup; ++w) {
            if (!check_cuda(cudaMemsetAsync(d_acc, 0, sizeof(int32_t), s), "bench warmup memset")) {
                cudaFree(d_acc);
                return false;
            }
            if (!wg.launch(s, n, err)) {
                std::fprintf(stderr, "FAIL bench while launch: %s\n", err.c_str());
                cudaFree(d_acc);
                return false;
            }
            for (int i = 0; i < n; ++i) bench_noop_kernel<<<1, 1, 0, s>>>(d_acc);
        }
        if (!check_cuda(cudaStreamSynchronize(s), "bench warmup sync")) {
            cudaFree(d_acc);
            return false;
        }

        // Verify counter value after one WhileGraph launch.
        int32_t h_acc = 0;
        if (!check_cuda(cudaMemsetAsync(d_acc, 0, sizeof(int32_t), s), "bench check memset") ||
            !wg.launch(s, n, err) ||
            !check_cuda(cudaMemcpyAsync(&h_acc, d_acc, sizeof(int32_t), cudaMemcpyDeviceToHost, s), "bench check D2H") ||
            !check_cuda(cudaStreamSynchronize(s), "bench check sync")) {
            cudaFree(d_acc);
            return false;
        }
        if (h_acc != n) {
            std::fprintf(stderr, "FAIL bench counter: N=%d got %d\n", n, h_acc);
            cudaFree(d_acc);
            return false;
        }

        std::vector<double> while_us(kTrials), host_us(kTrials);
        using Clock = std::chrono::steady_clock;

        for (int t = 0; t < kTrials; ++t) {
            const auto t0 = Clock::now();
            if (!wg.launch(s, n, err)) {
                std::fprintf(stderr, "FAIL bench while timed launch: %s\n", err.c_str());
                cudaFree(d_acc);
                return false;
            }
            if (!check_cuda(cudaStreamSynchronize(s), "bench while sync")) {
                cudaFree(d_acc);
                return false;
            }
            const auto t1 = Clock::now();
            while_us[static_cast<size_t>(t)] =
                std::chrono::duration<double, std::micro>(t1 - t0).count();

            const auto t2 = Clock::now();
            for (int i = 0; i < n; ++i) bench_noop_kernel<<<1, 1, 0, s>>>(d_acc);
            if (!check_cuda(cudaStreamSynchronize(s), "bench host sync")) {
                cudaFree(d_acc);
                return false;
            }
            const auto t3 = Clock::now();
            host_us[static_cast<size_t>(t)] =
                std::chrono::duration<double, std::micro>(t3 - t2).count();
        }

        const double med_while = median_us(while_us);
        const double med_host = median_us(host_us);
        const double speedup = med_while > 0.0 ? med_host / med_while : 0.0;
        std::printf("[bench] N=%2d  while_graph=%.2f us  host_loop=%.2f us  speedup=%.2fx\n",
                    n, med_while, med_host, speedup);
    }

    cudaFree(d_acc);
    return true;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP: no CUDA GPU available\n");
        return 77;
    }
    if (!basalt::core::WhileGraph::supported()) {
        std::printf("SKIP: WhileGraph not supported (CUDA < 12.4 or BASALT_NO_WHILE_GRAPH=1)\n");
        return 77;
    }

    cudaStream_t s = nullptr;
    if (!check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate")) return 1;

    float* d_state = nullptr;
    float* d_trace = nullptr;
    float* d_ref_state = nullptr;
    float* d_ref_trace = nullptr;
    int32_t* d_stop_at = nullptr;

    const size_t state_bytes = static_cast<size_t>(kVecLen) * sizeof(float);
    const size_t trace_bytes = static_cast<size_t>(kMaxIters) * static_cast<size_t>(kVecLen) * sizeof(float);
    if (!check_cuda(cudaMalloc(&d_state, state_bytes), "malloc state") ||
        !check_cuda(cudaMalloc(&d_trace, trace_bytes), "malloc trace") ||
        !check_cuda(cudaMalloc(&d_ref_state, state_bytes), "malloc ref state") ||
        !check_cuda(cudaMalloc(&d_ref_trace, trace_bytes), "malloc ref trace") ||
        !check_cuda(cudaMalloc(&d_stop_at, sizeof(int32_t)), "malloc stop_at")) {
        return 1;
    }

    const std::vector<float> init = make_initial_state();
    std::vector<float> got_state(kVecLen), ref_state(kVecLen);
    std::vector<float> got_trace(static_cast<size_t>(kMaxIters) * kVecLen);
    std::vector<float> ref_trace(static_cast<size_t>(kMaxIters) * kVecLen);
    const unsigned blocks = static_cast<unsigned>((kVecLen + kThreads - 1) / kThreads);

    // ---- 1. Exact bit-identity across N = 0, 1, 2, 4, 8, 16, 32 + repeated reuse without recapture ----
    basalt::core::WhileGraph wg;
    std::string err;
    auto body = [&](void* cap_s, basalt::core::WhileControl* ctrl_dev, std::string&) -> bool {
        step_update_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(cap_s)>>>(d_state, d_trace, ctrl_dev, kVecLen);
        return true;
    };
    if (!wg.capture(s, body, err)) {
        std::fprintf(stderr, "FAIL capture(parity): %s\n", err.c_str());
        return 1;
    }

    const int parity_ns[] = {0, 1, 2, 4, 8, 16, 32};
    for (int n : parity_ns) {
        if (!run_host_reference(s, init, n, d_ref_state, d_ref_trace, ref_state, ref_trace)) return 1;
        if (!check_cuda(cudaMemcpyAsync(d_state, init.data(), state_bytes, cudaMemcpyHostToDevice, s), "state H2D") ||
            !check_cuda(cudaMemsetAsync(d_trace, 0x5A, trace_bytes, s), "trace memset") ||
            !wg.launch(s, n, err)) {
            std::fprintf(stderr, "FAIL launch(N=%d): %s\n", n, err.c_str());
            return 1;
        }
        basalt::core::WhileControl ctrl_out{};
        if (!check_cuda(cudaMemcpyAsync(&ctrl_out, wg.ctrl_dev(), sizeof(ctrl_out), cudaMemcpyDeviceToHost, s), "ctrl D2H") ||
            !check_cuda(cudaMemcpyAsync(got_state.data(), d_state, state_bytes, cudaMemcpyDeviceToHost, s), "state D2H") ||
            !check_cuda(cudaMemcpyAsync(got_trace.data(), d_trace, trace_bytes, cudaMemcpyDeviceToHost, s), "trace D2H") ||
            !check_cuda(cudaStreamSynchronize(s), "sync")) {
            return 1;
        }
        char label[64];
        std::snprintf(label, sizeof label, "parity N=%d", n);
        if (!verify_bit_exact(label, n, ctrl_out, got_state, ref_state, got_trace, ref_trace)) return 1;
    }
    std::printf("PASS: bit-exact parity across N = {0, 1, 2, 4, 8, 16, 32}\n");

    // ---- 2. Repeated launches with varying runtime N (same captured graph, zero recaptures) ----
    const int reuse_seq[] = {8, 0, 1, 16, 4, 32, 2, 0, 7, 13};
    for (int n : reuse_seq) {
        if (!run_host_reference(s, init, n, d_ref_state, d_ref_trace, ref_state, ref_trace)) return 1;
        if (!check_cuda(cudaMemcpyAsync(d_state, init.data(), state_bytes, cudaMemcpyHostToDevice, s), "reuse H2D") ||
            !check_cuda(cudaMemsetAsync(d_trace, 0x5A, trace_bytes, s), "reuse memset") ||
            !wg.launch(s, n, err)) {
            std::fprintf(stderr, "FAIL reuse launch(N=%d): %s\n", n, err.c_str());
            return 1;
        }
        basalt::core::WhileControl ctrl_out{};
        if (!check_cuda(cudaMemcpyAsync(&ctrl_out, wg.ctrl_dev(), sizeof(ctrl_out), cudaMemcpyDeviceToHost, s), "reuse ctrl") ||
            !check_cuda(cudaMemcpyAsync(got_state.data(), d_state, state_bytes, cudaMemcpyDeviceToHost, s), "reuse state") ||
            !check_cuda(cudaMemcpyAsync(got_trace.data(), d_trace, trace_bytes, cudaMemcpyDeviceToHost, s), "reuse trace") ||
            !check_cuda(cudaStreamSynchronize(s), "reuse sync")) {
            return 1;
        }
        char label[64];
        std::snprintf(label, sizeof label, "reuse N=%d", n);
        if (!verify_bit_exact(label, n, ctrl_out, got_state, ref_state, got_trace, ref_trace)) return 1;
    }
    std::printf("PASS: repeated launches with varying runtime N without recapture\n");

    // ---- 3. Device-side early-exit break: stop_at = {0, 1, 3, N-1, N} ----
    basalt::core::WhileGraph wg_break;
    auto prelude_break = [&](void* cap_s, basalt::core::WhileControl* ctrl_dev, std::string&) -> bool {
        prelude_stop_check_kernel<<<1, 1, 0, static_cast<cudaStream_t>(cap_s)>>>(d_stop_at, ctrl_dev);
        return true;
    };
    auto body_break = [&](void* cap_s, basalt::core::WhileControl* ctrl_dev, std::string&) -> bool {
        cudaStream_t cs = static_cast<cudaStream_t>(cap_s);
        step_update_kernel<<<blocks, kThreads, 0, cs>>>(d_state, d_trace, ctrl_dev, kVecLen);
        body_stop_check_kernel<<<1, 1, 0, cs>>>(d_stop_at, ctrl_dev);
        return true;
    };
    if (!wg_break.capture(s, prelude_break, body_break, err)) {
        std::fprintf(stderr, "FAIL capture(early_exit): %s\n", err.c_str());
        return 1;
    }

    for (int n : {8, 16}) {
        const int stops[] = {0, 1, 3, n - 1, n};
        for (int stop_at : stops) {
            if (!run_host_reference(s, init, stop_at, d_ref_state, d_ref_trace, ref_state, ref_trace)) return 1;
            if (!check_cuda(cudaMemcpyAsync(d_stop_at, &stop_at, sizeof(int32_t), cudaMemcpyHostToDevice, s), "stop H2D") ||
                !check_cuda(cudaMemcpyAsync(d_state, init.data(), state_bytes, cudaMemcpyHostToDevice, s), "break state H2D") ||
                !check_cuda(cudaMemsetAsync(d_trace, 0x5A, trace_bytes, s), "break trace memset") ||
                !wg_break.launch(s, n, err)) {
                std::fprintf(stderr, "FAIL early_exit launch(N=%d, stop_at=%d): %s\n", n, stop_at, err.c_str());
                return 1;
            }
            basalt::core::WhileControl ctrl_out{};
            if (!check_cuda(cudaMemcpyAsync(&ctrl_out, wg_break.ctrl_dev(), sizeof(ctrl_out), cudaMemcpyDeviceToHost, s), "break ctrl") ||
                !check_cuda(cudaMemcpyAsync(got_state.data(), d_state, state_bytes, cudaMemcpyDeviceToHost, s), "break state") ||
                !check_cuda(cudaMemcpyAsync(got_trace.data(), d_trace, trace_bytes, cudaMemcpyDeviceToHost, s), "break trace") ||
                !check_cuda(cudaStreamSynchronize(s), "break sync")) {
                return 1;
            }
            char label[64];
            std::snprintf(label, sizeof label, "early_exit N=%d stop_at=%d", n, stop_at);
            if (!verify_bit_exact(label, stop_at, ctrl_out, got_state, ref_state, got_trace, ref_trace)) return 1;
        }
    }
    std::printf("PASS: device-side early-exit break across stop_at = {0, 1, 3, N-1, N}\n");

    // ---- 4. Launch latency microbench (N = 8 and N = 16) ----
    if (!run_microbench(s)) return 1;

    cudaFree(d_stop_at);
    cudaFree(d_ref_trace);
    cudaFree(d_ref_state);
    cudaFree(d_trace);
    cudaFree(d_state);
    cudaStreamDestroy(s);
    return 0;
}

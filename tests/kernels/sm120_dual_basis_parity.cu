// tests/kernels/sm120_dual_basis_parity.cu - Parity and microbenchmark suite for SM120 Dual-E4M3 (MXFP8/MXFP4)
// and outlier-peeling Ozaki-NVFP4 decode/verify kernels.
//
// Usage:
//   sm120_dual_basis_parity             Run host exhaustive test + GPU parity + microbenchmarks (T in {1,4,8,16,32})
//   sm120_dual_basis_parity --cpu-only  Run host exhaustive 256-value int8 -> (e4m3_hi, e4m3_lo) check only (no GPU)
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/sm120_dual_basis.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "kernels/cuda/mx_dual_e4m3.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint32_t next_u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
    float uniform() { return static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f); }
    float normal() {
        const float u1 = fmaxf(uniform(), 1e-7f);
        const float u2 = uniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

struct ErrorStats {
    double max_abs = 0.0;
    double rms_rel = 0.0;
    double sqnr_db = 0.0;
};

ErrorStats compute_stats(const float* ref, const float* got, std::size_t n) {
    ErrorStats st;
    double sig2 = 0.0, err2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double r = ref[i], g = got[i];
        const double e = std::fabs(r - g);
        if (e > st.max_abs) st.max_abs = e;
        sig2 += r * r;
        err2 += e * e;
    }
    const double rms = n > 0 ? std::sqrt(sig2 / static_cast<double>(n)) : 1.0;
    st.rms_rel = rms > 0.0 ? st.max_abs / rms : st.max_abs;
    st.sqnr_db = (err2 > 0.0) ? 10.0 * std::log10(sig2 / err2) : 200.0;
    return st;
}

template <class Fn>
double bench_us(Fn&& fn, cudaStream_t s, int warmup = 10, int iters = 50) {
    for (int i = 0; i < warmup; ++i) fn();
    ck(cudaStreamSynchronize(s), "warmup sync");
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "event create");
    ck(cudaEventCreate(&t1), "event create");
    ck(cudaEventRecord(t0, s), "event record");
    for (int i = 0; i < iters; ++i) fn();
    ck(cudaEventRecord(t1, s), "event record");
    ck(cudaEventSynchronize(t1), "event sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
}

// -----------------------------------------------------------------------------
// Host + Device exhaustive 256-value int8 -> (e4m3_hi, e4m3_lo) exactness test
// -----------------------------------------------------------------------------

bool test_host_dual_e4m3_exhaustive() {
    for (int v = -128; v <= 127; ++v) {
        uint8_t hi = 0, lo = 0;
        basalt::kernels::decompose_int8_dual_e4m3_host(static_cast<int8_t>(v), hi, lo);
        if ((hi & 0x7Fu) == 0x7Fu || (lo & 0x7Fu) == 0x7Fu) {
            std::fprintf(stderr, "FAIL host dual_e4m3: NaN code for q=%d (hi=0x%02x lo=0x%02x)\n", v, hi, lo);
            return false;
        }
        const float sum = basalt::kernels::e4m3_to_f32_host(hi) + basalt::kernels::e4m3_to_f32_host(lo);
        if (sum != static_cast<float>(v)) {
            std::fprintf(stderr, "FAIL host dual_e4m3: q=%d -> hi=%g lo=%g sum=%g\n", v,
                         basalt::kernels::e4m3_to_f32_host(hi), basalt::kernels::e4m3_to_f32_host(lo), sum);
            return false;
        }
    }
    std::printf("[PASS] Host exhaustive int8 -> (e4m3_hi, e4m3_lo): all 256 values bit-exact (0.0 error)\n");
    return true;
}

template <class Fn>
bool expect_invalid_arg(const char* name, Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        std::fprintf(stderr, "FAIL %s: expected std::invalid_argument, got other exception\n", name);
        return false;
    }
    std::fprintf(stderr, "FAIL %s: expected std::invalid_argument, did not throw\n", name);
    return false;
}

bool test_host_invalid_args() {
    alignas(16) uint8_t dummy_buf[64] = {};
    alignas(16) float dummy_f[16] = {};
    bool ok = true;
    ok = expect_invalid_arg("native_mxfp8_mmvq_dual_e4m3(T=0)", [&] {
             basalt::kernels::native_mxfp8_mmvq_dual_e4m3(dummy_buf, dummy_buf, dummy_f, 128, 16, 0, nullptr);
         }) &&
         ok;
    ok = expect_invalid_arg("native_mxfp4_mmvq_dual_e4m3(T=0)", [&] {
             basalt::kernels::native_mxfp4_mmvq_dual_e4m3(dummy_buf, dummy_buf, dummy_f, 32, 16, 0, nullptr);
         }) &&
         ok;
    ok = expect_invalid_arg("ozaki_nvfp4_act_bytes(T=0)", [&] { (void) basalt::kernels::ozaki_nvfp4_act_bytes(64, 0); }) &&
         ok;
    ok = expect_invalid_arg("ozaki_nvfp4_encode_act(T=0)", [&] {
             basalt::kernels::ozaki_nvfp4_encode_act(dummy_f, dummy_buf, 64, 0, nullptr);
         }) &&
         ok;
    ok = expect_invalid_arg("ozaki_nvfp4_gemv(T=0)", [&] {
             basalt::kernels::ozaki_nvfp4_gemv(dummy_buf, nullptr, dummy_buf, dummy_f, 64, 128, 0, nullptr);
         }) &&
         ok;
    if (ok) std::printf("[PASS] Host T=0 validation: all 5 entry points throw std::invalid_argument\n");
    return ok;
}

__global__ void verify_device_dual_e4m3_kernel(uint8_t* out_hi, uint8_t* out_lo) {
    const int idx = static_cast<int>(threadIdx.x);
    if (idx >= 64) return;
    const int b0 = idx * 4 - 128;
    const uint32_t q = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(b0)))) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(b0 + 1))) << 8) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(b0 + 2))) << 16) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(b0 + 3))) << 24);
    uint32_t hi, lo;
    basalt::kernels::mxmma::s8x4_dual_e4m3(q, hi, lo);
    for (int k = 0; k < 4; ++k) {
        out_hi[idx * 4 + k] = static_cast<uint8_t>((hi >> (8 * k)) & 0xFFu);
        out_lo[idx * 4 + k] = static_cast<uint8_t>((lo >> (8 * k)) & 0xFFu);
    }
}

bool test_device_dual_e4m3_exhaustive(cudaStream_t s) {
    uint8_t *d_hi = nullptr, *d_lo = nullptr;
    ck(cudaMalloc(&d_hi, 256), "malloc d_hi");
    ck(cudaMalloc(&d_lo, 256), "malloc d_lo");
    verify_device_dual_e4m3_kernel<<<1, 64, 0, s>>>(d_hi, d_lo);
    ck(cudaGetLastError(), "verify_device_dual_e4m3_kernel");
    uint8_t h_hi[256], h_lo[256];
    ck(cudaMemcpyAsync(h_hi, d_hi, 256, cudaMemcpyDeviceToHost, s), "copy hi");
    ck(cudaMemcpyAsync(h_lo, d_lo, 256, cudaMemcpyDeviceToHost, s), "copy lo");
    ck(cudaStreamSynchronize(s), "sync");
    cudaFree(d_hi);
    cudaFree(d_lo);
    for (int i = 0; i < 256; ++i) {
        const int v = i - 128;
        const float sum = basalt::kernels::e4m3_to_f32_host(h_hi[i]) + basalt::kernels::e4m3_to_f32_host(h_lo[i]);
        if ((h_hi[i] & 0x7Fu) == 0x7Fu || (h_lo[i] & 0x7Fu) == 0x7Fu || sum != static_cast<float>(v)) {
            std::fprintf(stderr, "FAIL device dual_e4m3: q=%d -> hi=0x%02x lo=0x%02x sum=%g\n", v, h_hi[i], h_lo[i], sum);
            return false;
        }
    }
    std::printf("[PASS] Device s8x4_dual_e4m3: all 256 values bit-exact (0.0 error)\n");
    return true;
}

// -----------------------------------------------------------------------------
// Test 1: Dual-E4M3 MXFP8 vs native_mxfp8_mmvq
// -----------------------------------------------------------------------------

bool test_mxfp8_dual_e4m3(cudaStream_t s) {
    constexpr int M = 3072, K = 3072;
    constexpr int kWidths[] = {1, 4, 8, 16, 32};
    constexpr int kMaxT = 32;
    const std::size_t w_bytes = static_cast<std::size_t>(M) * (K / 128) * 132;
    std::vector<uint8_t> h_w(w_bytes);
    Rng rng{0x123456789ABCDEF0ull};
    for (int r = 0; r < M; ++r) {
        for (int sb = 0; sb < K / 128; ++sb) {
            uint8_t* blk = h_w.data() + (static_cast<std::size_t>(r) * (K / 128) + sb) * 132;
            for (int j = 0; j < 4; ++j) {
                // Include occasional 0xFF (NaN scale -> 0) blocks to test masking
                blk[j] = ((r + sb + j) % 97 == 0) ? 0xFFu : static_cast<uint8_t>(122 + (rng.next_u32() % 11));
            }
            for (int j = 0; j < 128; ++j) {
                uint8_t c = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                if ((c & 0x7Fu) == 0x7Fu) c = 0u;  // avoid E4M3 NaN
                blk[4 + j] = c;
            }
        }
    }
    std::vector<float> h_x(static_cast<std::size_t>(kMaxT) * K);
    for (float& v : h_x) v = rng.normal();

    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_y_ref = nullptr, *d_y_got = nullptr;
    void* d_xq = nullptr;
    ck(cudaMalloc(&d_w, w_bytes), "malloc d_w");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc d_x");
    ck(cudaMalloc(&d_xq, basalt::kernels::native_q8_1_bytes(K, kMaxT)), "malloc d_xq");
    ck(cudaMalloc(&d_y_ref, static_cast<std::size_t>(kMaxT) * M * sizeof(float)), "malloc d_y_ref");
    ck(cudaMalloc(&d_y_got, static_cast<std::size_t>(kMaxT) * M * sizeof(float)), "malloc d_y_got");
    ck(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice), "copy d_w");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy d_x");
    basalt::kernels::native_quantize_q8_1(d_x, d_xq, K, kMaxT, s);
    ck(cudaStreamSynchronize(s), "quantize sync");

    bool ok = true;
    std::printf("\n=== Dual-E4M3 MXFP8 vs native_mxfp8_mmvq [%d x %d] ===\n", M, K);
    for (int T : kWidths) {
        basalt::kernels::native_mxfp8_mmvq(d_w, d_xq, d_y_ref, K, M, T, s);
        basalt::kernels::native_mxfp8_mmvq_dual_e4m3(d_w, d_xq, d_y_got, K, M, T, s);
        std::vector<float> ref(static_cast<std::size_t>(T) * M), got(static_cast<std::size_t>(T) * M);
        ck(cudaMemcpyAsync(ref.data(), d_y_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "copy ref");
        ck(cudaMemcpyAsync(got.data(), d_y_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "copy got");
        ck(cudaStreamSynchronize(s), "sync");

        const ErrorStats st = compute_stats(ref.data(), got.data(), ref.size());
        const double us_ref = bench_us([&] { basalt::kernels::native_mxfp8_mmvq(d_w, d_xq, d_y_ref, K, M, T, s); }, s);
        const double us_got =
            bench_us([&] { basalt::kernels::native_mxfp8_mmvq_dual_e4m3(d_w, d_xq, d_y_got, K, M, T, s); }, s);
        const double gb_s = static_cast<double>(w_bytes) / (us_got * 1e3);
        const bool pass = st.sqnr_db >= 120.0 && st.rms_rel < 1e-4;
        std::printf("  T=%2d: max_abs=%.3e abs/rms=%.3e SQNR=%6.1f dB | ref=%6.1f us dual=%6.1f us (%.2fx, %.0f GB/s) [%s]\n",
                    T, st.max_abs, st.rms_rel, st.sqnr_db, us_ref, us_got, us_ref / us_got, gb_s,
                    pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_y_ref);
    cudaFree(d_y_got);
    return ok;
}

// -----------------------------------------------------------------------------
// Test 2: Dual-E4M3 MXFP4 vs exact CPU FP32 reference
// -----------------------------------------------------------------------------

bool test_mxfp4_dual_e4m3(cudaStream_t s) {
    constexpr int M = 3072, K = 3072;
    constexpr int kWidths[] = {1, 4, 8, 16, 32};
    constexpr int kMaxT = 32;
    const int nb = K / 32;
    const std::size_t w_bytes = static_cast<std::size_t>(M) * nb * 17;
    std::vector<uint8_t> h_w(w_bytes);
    Rng rng{0xFEDCBA9876543210ull};
    for (int r = 0; r < M; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = h_w.data() + (static_cast<std::size_t>(r) * nb + b) * 17;
            blk[0] = ((r + b) % 101 == 0) ? 0xFFu : static_cast<uint8_t>(122 + (rng.next_u32() % 11));
            for (int j = 0; j < 16; ++j) blk[1 + j] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        }
    }
    std::vector<float> h_x(static_cast<std::size_t>(kMaxT) * K);
    for (float& v : h_x) v = rng.normal();

    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_y_got = nullptr;
    void* d_xq = nullptr;
    const std::size_t xq_bytes = basalt::kernels::native_q8_1_bytes(K, kMaxT);
    ck(cudaMalloc(&d_w, w_bytes), "malloc d_w");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc d_x");
    ck(cudaMalloc(&d_xq, xq_bytes), "malloc d_xq");
    ck(cudaMalloc(&d_y_got, static_cast<std::size_t>(kMaxT) * M * sizeof(float)), "malloc d_y_got");
    ck(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice), "copy d_w");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy d_x");
    basalt::kernels::native_quantize_q8_1(d_x, d_xq, K, kMaxT, s);
    std::vector<uint8_t> h_xq(xq_bytes);
    ck(cudaMemcpyAsync(h_xq.data(), d_xq, xq_bytes, cudaMemcpyDeviceToHost, s), "copy h_xq");
    ck(cudaStreamSynchronize(s), "sync");

    // Dequantize Q8_1 blocks on host for exact reference against Q8_1 inputs
    std::vector<float> h_xq_f32(static_cast<std::size_t>(kMaxT) * K);
    for (int t = 0; t < kMaxT; ++t) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* qb = h_xq.data() + (static_cast<std::size_t>(t) * nb + b) * 36;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, qb, 2);
            const float d = basalt::fp16_to_fp32(d_bits);
            const int8_t* qs = reinterpret_cast<const int8_t*>(qb + 4);
            for (int j = 0; j < 32; ++j) h_xq_f32[static_cast<std::size_t>(t) * K + 32 * b + j] = d * static_cast<float>(qs[j]);
        }
    }

    // Exact FP32 host reference for all kMaxT tokens (check first 256 rows + full GPU timing)
    constexpr int kCheckRows = 256;
    std::vector<float> h_ref(static_cast<std::size_t>(kMaxT) * kCheckRows, 0.0f);
    float w_blk[32];
    for (int r = 0; r < kCheckRows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = h_w.data() + (static_cast<std::size_t>(r) * nb + b) * 17;
            if (blk[0] == 0xFFu) continue;
            basalt::dequantize_mxfp4(blk, w_blk);
            for (int t = 0; t < kMaxT; ++t) {
                const float* xp = h_xq_f32.data() + static_cast<std::size_t>(t) * K + 32 * b;
                double acc = 0.0;
                for (int j = 0; j < 32; ++j) acc += static_cast<double>(w_blk[j]) * static_cast<double>(xp[j]);
                h_ref[static_cast<std::size_t>(t) * kCheckRows + r] += static_cast<float>(acc);
            }
        }
    }

    bool ok = true;
    std::printf("\n=== Dual-E4M3 MXFP4 vs exact FP32 ref [%d x %d] ===\n", M, K);
    for (int T : kWidths) {
        basalt::kernels::native_mxfp4_mmvq_dual_e4m3(d_w, d_xq, d_y_got, K, M, T, s);
        std::vector<float> got_full(static_cast<std::size_t>(T) * M);
        ck(cudaMemcpyAsync(got_full.data(), d_y_got, got_full.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "copy got");
        ck(cudaStreamSynchronize(s), "sync");

        std::vector<float> got_sub(static_cast<std::size_t>(T) * kCheckRows);
        for (int t = 0; t < T; ++t)
            std::memcpy(got_sub.data() + static_cast<std::size_t>(t) * kCheckRows,
                        got_full.data() + static_cast<std::size_t>(t) * M, kCheckRows * sizeof(float));

        const ErrorStats st = compute_stats(h_ref.data(), got_sub.data(), got_sub.size());
        const double us_got =
            bench_us([&] { basalt::kernels::native_mxfp4_mmvq_dual_e4m3(d_w, d_xq, d_y_got, K, M, T, s); }, s);
        const double gb_s = static_cast<double>(w_bytes) / (us_got * 1e3);
        const bool pass = st.sqnr_db >= 120.0 && st.rms_rel < 1e-4;
        std::printf("  T=%2d: max_abs=%.3e abs/rms=%.3e SQNR=%6.1f dB | dual=%6.1f us (%.0f GB/s) [%s]\n",
                    T, st.max_abs, st.rms_rel, st.sqnr_db, us_got, gb_s, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_y_got);
    return ok;
}

// -----------------------------------------------------------------------------
// Test 3: Outlier-Peeling Ozaki-NVFP4 vs wgemm::gemm(Format::Nvfp4) & FP32 ref
// -----------------------------------------------------------------------------

bool test_ozaki_nvfp4(cudaStream_t s) {
    constexpr int M = 3072, K = 3072;
    constexpr int kWidths[] = {1, 4, 8, 16, 32};
    constexpr int kMaxT = 32;
    const std::size_t w_bytes = basalt::kernels::nvfp4p::bytes(M, K);

    // Generate valid random ggml NVFP4 blocks (36 B per 64 values) and convert to nvfp4p planes
    std::vector<uint8_t> h_blk(w_bytes);
    Rng rng{0xCAFEBABE12345678ull};
    for (std::size_t b = 0; b < static_cast<std::size_t>(M) * (K / 64); ++b) {
        uint8_t* p = h_blk.data() + b * 36;
        for (int j = 0; j < 4; ++j) p[j] = static_cast<uint8_t>(0x30 + (rng.next_u32() % 24));  // positive UE4M3 scales
        for (int j = 0; j < 32; ++j) p[4 + j] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    }

    uint8_t *d_blk = nullptr, *d_planes = nullptr;
    float* d_wscale = nullptr;
    const float h_wscale = 0.25f;
    ck(cudaMalloc(&d_blk, w_bytes), "malloc d_blk");
    ck(cudaMalloc(&d_planes, w_bytes), "malloc d_planes");
    ck(cudaMalloc(&d_wscale, sizeof(float)), "malloc d_wscale");
    ck(cudaMemcpy(d_blk, h_blk.data(), w_bytes, cudaMemcpyHostToDevice), "copy d_blk");
    ck(cudaMemcpy(d_wscale, &h_wscale, sizeof(float), cudaMemcpyHostToDevice), "copy d_wscale");
    basalt::kernels::nvfp4p::from_blocks(d_blk, M, K, d_planes, s);
    ck(cudaStreamSynchronize(s), "from_blocks sync");

    // Prepare wgemm workspace for reference NVFP4 BF16-act GEMM
    basalt::kernels::wgemm::Call call{};
    call.fmt = basalt::kernels::wgemm::Format::Nvfp4;
    call.K = K;
    call.n = 1;
    call.m[0].w = d_planes;
    call.m[0].rows = M;
    call.m[0].scale = d_wscale;
    call.m[0].ld_y = M;
    std::size_t part_floats = 0, tickets_n = 0;
    basalt::kernels::wgemm::workspace_need(call, part_floats, tickets_n);
    basalt::kernels::wgemm::Workspace ws{};
    ws.partial_floats = part_floats;
    ws.tickets_n = tickets_n;
    ck(cudaMalloc(&ws.partial, part_floats * sizeof(float)), "malloc ws.partial");
    ck(cudaMalloc(&ws.tickets, tickets_n * sizeof(int32_t)), "malloc ws.tickets");
    ck(cudaMemset(ws.tickets, 0, tickets_n * sizeof(int32_t)), "memset tickets");

    float *d_x = nullptr, *d_y_ref = nullptr, *d_y_oz = nullptr;
    void *d_bf16_act = nullptr, *d_oz_act = nullptr;
    ck(cudaMalloc(&d_x, static_cast<std::size_t>(kMaxT) * K * sizeof(float)), "malloc d_x");
    ck(cudaMalloc(&d_y_ref, static_cast<std::size_t>(kMaxT) * M * sizeof(float)), "malloc d_y_ref");
    ck(cudaMalloc(&d_y_oz, static_cast<std::size_t>(kMaxT) * M * sizeof(float)), "malloc d_y_oz");
    ck(cudaMalloc(&d_bf16_act, static_cast<std::size_t>(kMaxT) * K * sizeof(uint16_t)), "malloc d_bf16_act");
    ck(cudaMalloc(&d_oz_act, basalt::kernels::ozaki_nvfp4_act_bytes(K, kMaxT)), "malloc d_oz_act");
    call.m[0].y = d_y_ref;

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        const char* label = mode == 0 ? "Gaussian" : "Heavy-Outlier (100x spike / 16ch)";
        std::vector<float> h_x(static_cast<std::size_t>(kMaxT) * K);
        for (int t = 0; t < kMaxT; ++t) {
            for (int k = 0; k < K; ++k) {
                float v = rng.normal();
                if (mode == 1 && (k & 15) == 0) v = (v >= 0.0f ? 100.0f : -100.0f) + v;
                h_x[static_cast<std::size_t>(t) * K + k] = v;
            }
        }
        ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy d_x");

        std::printf("\n=== Outlier-Peeling Ozaki-NVFP4 vs wgemm(Nvfp4) [%d x %d, %s] ===\n", M, K, label);
        for (int T : kWidths) {
            basalt::kernels::wgemm::pack(d_x, K, K, T, d_bf16_act, s);
            basalt::kernels::wgemm::gemm(call, d_bf16_act, T, ws, s);
            basalt::kernels::ozaki_nvfp4_encode_act(d_x, d_oz_act, K, T, s);
            basalt::kernels::ozaki_nvfp4_gemv(d_planes, d_wscale, d_oz_act, d_y_oz, K, M, T, s);

            std::vector<float> ref(static_cast<std::size_t>(T) * M), got(static_cast<std::size_t>(T) * M);
            ck(cudaMemcpyAsync(ref.data(), d_y_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "copy ref");
            ck(cudaMemcpyAsync(got.data(), d_y_oz, got.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "copy got");
            ck(cudaStreamSynchronize(s), "sync");

            const ErrorStats st = compute_stats(ref.data(), got.data(), ref.size());
            const double us_ref = bench_us([&] { basalt::kernels::wgemm::gemm(call, d_bf16_act, T, ws, s); }, s);
            const double us_gemv = bench_us(
                [&] { basalt::kernels::ozaki_nvfp4_gemv(d_planes, d_wscale, d_oz_act, d_y_oz, K, M, T, s); }, s);
            const double us_e2e = bench_us(
                [&] {
                    basalt::kernels::ozaki_nvfp4_encode_act(d_x, d_oz_act, K, T, s);
                    basalt::kernels::ozaki_nvfp4_gemv(d_planes, d_wscale, d_oz_act, d_y_oz, K, M, T, s);
                },
                s);
            const double gb_s = static_cast<double>(w_bytes) / (us_gemv * 1e3);
            const bool pass = st.sqnr_db >= 40.0;
            std::printf("  T=%2d: max_abs=%.3e abs/rms=%.3e SQNR=%5.1f dB | wgemm=%6.1f us ozaki=%6.1f us (e2e=%6.1f us, %.0f GB/s) [%s]\n",
                        T, st.max_abs, st.rms_rel, st.sqnr_db, us_ref, us_gemv, us_e2e, gb_s, pass ? "PASS" : "FAIL");
            ok = ok && pass;
        }
    }

    cudaFree(ws.partial);
    cudaFree(ws.tickets);
    cudaFree(d_blk);
    cudaFree(d_planes);
    cudaFree(d_wscale);
    cudaFree(d_x);
    cudaFree(d_y_ref);
    cudaFree(d_y_oz);
    cudaFree(d_bf16_act);
    cudaFree(d_oz_act);
    return ok;
}

// -----------------------------------------------------------------------------
// Test 4: Edge cases — T in {9, 33}, minimal valid (M, K), all-zero & subnormal tokens
// -----------------------------------------------------------------------------

bool test_edge_cases(cudaStream_t s) {
    bool ok = true;
    constexpr int kEdgeWidths[] = {1, 9, 33};
    constexpr int kMaxT = 33;
    Rng rng{0x2468ACE113579BDFull};
    std::printf("\n=== Edge cases: T in {1, 9, 33}, minimal (M, K), all-zero & subnormal tokens ===\n");

    // 4a. MXFP8 Dual-E4M3 minimal valid (M=16, K=128) with token 0 all-zero
    {
        constexpr int M = 16, K = 128;
        const std::size_t w_bytes = static_cast<std::size_t>(M) * (K / 128) * 132;
        std::vector<uint8_t> h_w(w_bytes);
        for (int r = 0; r < M; ++r) {
            uint8_t* blk = h_w.data() + static_cast<std::size_t>(r) * 132;
            for (int j = 0; j < 4; ++j) blk[j] = static_cast<uint8_t>(124 + ((r + j) % 7));
            for (int j = 0; j < 128; ++j) {
                uint8_t c = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                if ((c & 0x7Fu) == 0x7Fu) c = 0u;
                blk[4 + j] = c;
            }
        }
        std::vector<float> h_x(static_cast<std::size_t>(kMaxT) * K, 0.0f);
        for (int t = 1; t < kMaxT; ++t) {
            for (int k = 0; k < K; ++k) h_x[static_cast<std::size_t>(t) * K + k] = rng.normal();
        }
        uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_y_ref = nullptr, *d_y_got = nullptr;
        void* d_xq = nullptr;
        ck(cudaMalloc(&d_w, w_bytes), "edge mx8 d_w");
        ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "edge mx8 d_x");
        ck(cudaMalloc(&d_xq, basalt::kernels::native_q8_1_bytes(K, kMaxT)), "edge mx8 d_xq");
        ck(cudaMalloc(&d_y_ref, static_cast<std::size_t>(kMaxT) * M * sizeof(float)), "edge mx8 d_y_ref");
        ck(cudaMalloc(&d_y_got, static_cast<std::size_t>(kMaxT) * M * sizeof(float)), "edge mx8 d_y_got");
        ck(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice), "edge mx8 copy w");
        ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "edge mx8 copy x");
        basalt::kernels::native_quantize_q8_1(d_x, d_xq, K, kMaxT, s);

        for (int T : kEdgeWidths) {
            basalt::kernels::native_mxfp8_mmvq(d_w, d_xq, d_y_ref, K, M, T, s);
            basalt::kernels::native_mxfp8_mmvq_dual_e4m3(d_w, d_xq, d_y_got, K, M, T, s);
            std::vector<float> ref(static_cast<std::size_t>(T) * M), got(static_cast<std::size_t>(T) * M);
            ck(cudaMemcpyAsync(ref.data(), d_y_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "edge mx8 ref");
            ck(cudaMemcpyAsync(got.data(), d_y_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "edge mx8 got");
            ck(cudaStreamSynchronize(s), "edge mx8 sync");
            bool zero_ok = true;
            for (int r = 0; r < M; ++r) {
                if (!std::isfinite(got[r]) || got[r] != 0.0f) zero_ok = false;
            }
            const ErrorStats st = compute_stats(ref.data(), got.data(), ref.size());
            const bool pass = zero_ok && (T == 1 ? st.max_abs == 0.0 : (st.sqnr_db >= 120.0 && st.rms_rel < 1e-4));
            std::printf("  MXFP8 min(16x128) T=%2d (tok0=0): max_abs=%.3e SQNR=%6.1f dB [%s]\n", T, st.max_abs,
                        st.sqnr_db, pass ? "PASS" : "FAIL");
            ok = ok && pass;
        }
        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_xq);
        cudaFree(d_y_ref);
        cudaFree(d_y_got);
    }

    // 4b. MXFP4 Dual-E4M3 minimal valid (M=16, K=32) with token 0 all-zero
    {
        constexpr int M = 16, K = 32;
        const std::size_t w_bytes = static_cast<std::size_t>(M) * 17;
        std::vector<uint8_t> h_w(w_bytes);
        for (int r = 0; r < M; ++r) {
            uint8_t* blk = h_w.data() + static_cast<std::size_t>(r) * 17;
            blk[0] = static_cast<uint8_t>(124 + (r % 7));
            for (int j = 0; j < 16; ++j) blk[1 + j] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        }
        std::vector<float> h_x(static_cast<std::size_t>(kMaxT) * K, 0.0f);
        for (int t = 1; t < kMaxT; ++t) {
            for (int k = 0; k < K; ++k) h_x[static_cast<std::size_t>(t) * K + k] = rng.normal();
        }
        const std::size_t xq_bytes = basalt::kernels::native_q8_1_bytes(K, kMaxT);
        uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_y_got = nullptr;
        void* d_xq = nullptr;
        ck(cudaMalloc(&d_w, w_bytes), "edge mx4 d_w");
        ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "edge mx4 d_x");
        ck(cudaMalloc(&d_xq, xq_bytes), "edge mx4 d_xq");
        ck(cudaMalloc(&d_y_got, static_cast<std::size_t>(kMaxT) * M * sizeof(float)), "edge mx4 d_y_got");
        ck(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice), "edge mx4 copy w");
        ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "edge mx4 copy x");
        basalt::kernels::native_quantize_q8_1(d_x, d_xq, K, kMaxT, s);
        std::vector<uint8_t> h_xq(xq_bytes);
        ck(cudaMemcpyAsync(h_xq.data(), d_xq, xq_bytes, cudaMemcpyDeviceToHost, s), "edge mx4 h_xq");
        ck(cudaStreamSynchronize(s), "edge mx4 quant sync");

        std::vector<float> h_ref(static_cast<std::size_t>(kMaxT) * M, 0.0f);
        float w_blk[32];
        for (int r = 0; r < M; ++r) {
            basalt::dequantize_mxfp4(h_w.data() + static_cast<std::size_t>(r) * 17, w_blk);
            for (int t = 0; t < kMaxT; ++t) {
                const uint8_t* qb = h_xq.data() + static_cast<std::size_t>(t) * 36;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, qb, 2);
                const float d = basalt::fp16_to_fp32(d_bits);
                const int8_t* qs = reinterpret_cast<const int8_t*>(qb + 4);
                double acc = 0.0;
                for (int j = 0; j < 32; ++j) acc += static_cast<double>(w_blk[j]) * static_cast<double>(d * qs[j]);
                h_ref[static_cast<std::size_t>(t) * M + r] = static_cast<float>(acc);
            }
        }

        for (int T : kEdgeWidths) {
            basalt::kernels::native_mxfp4_mmvq_dual_e4m3(d_w, d_xq, d_y_got, K, M, T, s);
            std::vector<float> got(static_cast<std::size_t>(T) * M);
            ck(cudaMemcpyAsync(got.data(), d_y_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "edge mx4 got");
            ck(cudaStreamSynchronize(s), "edge mx4 sync");
            bool zero_ok = true;
            for (int r = 0; r < M; ++r) {
                if (!std::isfinite(got[r]) || got[r] != 0.0f) zero_ok = false;
            }
            const ErrorStats st = compute_stats(h_ref.data(), got.data(), got.size());
            const bool pass = zero_ok && (T == 1 ? st.max_abs == 0.0 : (st.sqnr_db >= 120.0 && st.rms_rel < 1e-4));
            std::printf("  MXFP4 min(16x32)  T=%2d (tok0=0): max_abs=%.3e SQNR=%6.1f dB [%s]\n", T, st.max_abs,
                        st.sqnr_db, pass ? "PASS" : "FAIL");
            ok = ok && pass;
        }
        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_xq);
        cudaFree(d_y_got);
    }

    // 4c. Ozaki-NVFP4 minimal valid (M=128, K=64) with token 0 all-zero, token 1 subnormal (1e-38f), T in {1, 9, 33}
    {
        constexpr int M = 128, K = 64;
        const std::size_t w_bytes = basalt::kernels::nvfp4p::bytes(M, K);
        std::vector<uint8_t> h_blk(w_bytes);
        for (int r = 0; r < M; ++r) {
            uint8_t* p = h_blk.data() + static_cast<std::size_t>(r) * 36;
            for (int j = 0; j < 4; ++j) p[j] = static_cast<uint8_t>(0x30 + (rng.next_u32() % 24));
            for (int j = 0; j < 32; ++j) p[4 + j] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        }
        std::vector<float> h_x(static_cast<std::size_t>(kMaxT) * K, 0.0f);
        for (int k = 0; k < K; ++k) h_x[K + k] = 1e-38f;  // token 1: subnormal/tiny amax guard
        for (int t = 2; t < kMaxT; ++t) {
            for (int k = 0; k < K; ++k) h_x[static_cast<std::size_t>(t) * K + k] = rng.normal();
        }
        static constexpr float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        std::vector<float> h_ref(static_cast<std::size_t>(kMaxT) * M, 0.0f);
        for (int r = 0; r < M; ++r) {
            const uint8_t* p = h_blk.data() + static_cast<std::size_t>(r) * 36;
            float w_row[64];
            for (int sb = 0; sb < 4; ++sb) {
                const float sc = basalt::kernels::e4m3_to_f32_host(p[sb]);
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b = p[4 + 8 * sb + j];
                    w_row[16 * sb + j] = sc * kE2M1[b & 0xFu];
                    w_row[16 * sb + j + 8] = sc * kE2M1[b >> 4];
                }
            }
            for (int t = 0; t < kMaxT; ++t) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k)
                    acc += static_cast<double>(w_row[k]) * static_cast<double>(h_x[static_cast<std::size_t>(t) * K + k]);
                h_ref[static_cast<std::size_t>(t) * M + r] = static_cast<float>(acc);
            }
        }

        uint8_t *d_blk = nullptr, *d_planes = nullptr;
        float *d_x = nullptr, *d_y_oz = nullptr;
        void* d_oz_act = nullptr;
        ck(cudaMalloc(&d_blk, w_bytes), "edge oz d_blk");
        ck(cudaMalloc(&d_planes, w_bytes), "edge oz d_planes");
        ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "edge oz d_x");
        ck(cudaMalloc(&d_y_oz, static_cast<std::size_t>(kMaxT) * M * sizeof(float)), "edge oz d_y_oz");
        ck(cudaMalloc(&d_oz_act, basalt::kernels::ozaki_nvfp4_act_bytes(K, kMaxT)), "edge oz d_oz_act");
        ck(cudaMemcpy(d_blk, h_blk.data(), w_bytes, cudaMemcpyHostToDevice), "edge oz copy blk");
        ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "edge oz copy x");
        basalt::kernels::nvfp4p::from_blocks(d_blk, M, K, d_planes, s);

        for (int T : kEdgeWidths) {
            basalt::kernels::ozaki_nvfp4_encode_act(d_x, d_oz_act, K, T, s);
            basalt::kernels::ozaki_nvfp4_gemv(d_planes, nullptr, d_oz_act, d_y_oz, K, M, T, s);
            std::vector<float> got(static_cast<std::size_t>(T) * M);
            ck(cudaMemcpyAsync(got.data(), d_y_oz, got.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "edge oz got");
            ck(cudaStreamSynchronize(s), "edge oz sync");
            bool finite_zero_ok = true;
            for (std::size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) finite_zero_ok = false;
            }
            for (int r = 0; r < M; ++r) {
                if (got[r] != 0.0f) finite_zero_ok = false;  // token 0 all-zero
            }
            if (T > 1) {
                for (int r = 0; r < M; ++r) {
                    if (got[M + r] != 0.0f) finite_zero_ok = false;  // token 1 subnormal guarded to 0
                }
            }
            const ErrorStats st = compute_stats(h_ref.data(), got.data(), got.size());
            const bool pass = finite_zero_ok && (T == 1 ? st.max_abs == 0.0 : st.sqnr_db >= 40.0);
            std::printf("  Ozaki min(128x64) T=%2d (tok0=0,tok1=1e-38): max_abs=%.3e SQNR=%5.1f dB [%s]\n", T, st.max_abs,
                        st.sqnr_db, pass ? "PASS" : "FAIL");
            ok = ok && pass;
        }
        cudaFree(d_blk);
        cudaFree(d_planes);
        cudaFree(d_x);
        cudaFree(d_y_oz);
        cudaFree(d_oz_act);
    }

    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }

    if (!test_host_dual_e4m3_exhaustive()) return 1;
    if (!test_host_invalid_args()) return 1;
    if (cpu_only) return 0;

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("No CUDA device available; skipping GPU tests.\n");
        return 77;
    }
    int cc_major = 0;
    ck(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0), "cc_major");
    if (cc_major < 12) {
        std::printf("SM%d0 < SM120; skipping SM120 block-scaled tensor-core tests.\n", cc_major);
        return 77;
    }

    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream create");
    bool ok = true;
    ok = test_device_dual_e4m3_exhaustive(s) && ok;
    ok = test_mxfp8_dual_e4m3(s) && ok;
    ok = test_mxfp4_dual_e4m3(s) && ok;
    ok = test_ozaki_nvfp4(s) && ok;
    ok = test_edge_cases(s) && ok;
    cudaStreamDestroy(s);

    std::printf("\nsm120_dual_basis_parity: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}

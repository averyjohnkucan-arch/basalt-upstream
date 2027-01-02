// tests/kernels/bitplane_q8_parity.cu - exhaustive lossless 4+4 Q8_0 bit-plane split parity, GPU GEMV parity
// (Raw & Centered modes, VRAM & mapped pinned host RAM), cosine similarity of MSB draft, and latency microbench.
// Supports --cpu-only (host tests only, no CUDA calls). Exits 77 if GPU mode is requested with no CUDA device.
#include "basalt/kernels/bitplane_q8.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace bk = basalt::kernels;

namespace {

struct Q80HostBlock {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(Q80HostBlock) == 34);

uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

bool check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::printf("CUDA FAIL (%s): %s\n", what, cudaGetErrorString(err));
        return false;
    }
    return true;
}

double compute_sqnr_db(const float* ref, const float* got, std::size_t n, double& max_abs_err) {
    double sig = 0.0;
    double err = 0.0;
    max_abs_err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double r = double(ref[i]);
        const double g = double(got[i]);
        const double d = r - g;
        sig += r * r;
        err += d * d;
        max_abs_err = std::max(max_abs_err, std::abs(d));
    }
    if (err == 0.0) return 200.0;
    if (sig == 0.0) return 0.0;
    return 10.0 * std::log10(sig / err);
}

double compute_cosine(const float* a, const float* b, std::size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double da = double(a[i]);
        const double db = double(b[i]);
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

bool run_cpu_tests() {
    // 1. Exhaustive scalar check over all 256 int8_t values [-128, 127].
    for (int v = -128; v <= 127; ++v) {
        const int8_t w = static_cast<int8_t>(v);
        int8_t w_hi = 0;
        uint8_t w_lo = 0;
        bk::bitplane_split_i8(w, w_hi, w_lo);
        if (w_hi < -8 || w_hi > 7 || w_lo > 15) {
            std::printf("FAIL scalar range: w=%d -> w_hi=%d w_lo=%u\n", v, int(w_hi), unsigned(w_lo));
            return false;
        }
        const int recon_i32 = 16 * int(w_hi) + int(w_lo);
        const int8_t recon_i8 = bk::bitplane_reconstruct_i8(w_hi, w_lo);
        if (recon_i32 != v || recon_i8 != w) {
            std::printf("FAIL scalar identity: w=%d -> 16*%d + %u = %d (i8=%d)\n", v, int(w_hi), unsigned(w_lo),
                        recon_i32, int(recon_i8));
            return false;
        }
    }

    // 2. Exhaustive block split + reconstruct round-trip covering all 256 int8 values.
    std::vector<Q80HostBlock> src(8);
    for (int b = 0; b < 8; ++b) {
        src[b].d = static_cast<uint16_t>(0x3C00u + b * 0x0111u);
        for (int j = 0; j < 32; ++j) {
            src[b].qs[j] = static_cast<int8_t>(-128 + b * 32 + j);
        }
    }
    std::vector<bk::BitPlaneMsb> msb(8);
    std::vector<bk::BitPlaneLsb> lsb(8);
    std::vector<Q80HostBlock> recon(8);
    bk::bitplane_split_q8_0_host(src.data(), msb.data(), lsb.data(), src.size());
    bk::bitplane_reconstruct_q8_0_host(msb.data(), lsb.data(), recon.data(), src.size());
    if (std::memcmp(src.data(), recon.data(), src.size() * sizeof(Q80HostBlock)) != 0) {
        std::printf("FAIL host block round-trip mismatch\n");
        return false;
    }

    // 3. Exact integer dot-product identity across 1024 random blocks.
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(-128, 127);
    for (int b = 0; b < 1024; ++b) {
        int32_t dot_full = 0, dot_hi = 0, dot_lo = 0, sum_q = 0;
        for (int j = 0; j < 32; ++j) {
            const int8_t w = static_cast<int8_t>(dist(rng));
            const int8_t qx = static_cast<int8_t>(dist(rng));
            int8_t w_hi = 0;
            uint8_t w_lo = 0;
            bk::bitplane_split_i8(w, w_hi, w_lo);
            dot_full += int32_t(w) * int32_t(qx);
            dot_hi += int32_t(w_hi) * int32_t(qx);
            dot_lo += int32_t(w_lo) * int32_t(qx);
            sum_q += int32_t(qx);
        }
        if (16 * dot_hi + dot_lo != dot_full) {
            std::printf("FAIL int32 dot identity at block %d: 16*%d + %d != %d\n", b, dot_hi, dot_lo, dot_full);
            return false;
        }
        const double centered_sum = (16.0 * dot_hi + 7.5 * sum_q) + (double(dot_lo) - 7.5 * sum_q);
        if (centered_sum != double(dot_full)) {
            std::printf("FAIL centered dot identity at block %d: %.1f != %d\n", b, centered_sum, dot_full);
            return false;
        }
    }

    std::printf("CPU bitplane_q8_parity: PASS (256/256 scalar identity, block round-trip, 1024 exact int32 dots)\n");
    return true;
}

template <typename Fn>
bool bench_median_us(cudaStream_t s, int warmup, int iters, Fn&& fn, float& out_us) {
    for (int i = 0; i < warmup; ++i) fn();
    if (!check_cuda(cudaStreamSynchronize(s), "bench warmup sync")) return false;

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (!check_cuda(cudaEventCreate(&ev0), "cudaEventCreate ev0")) return false;
    if (!check_cuda(cudaEventCreate(&ev1), "cudaEventCreate ev1")) {
        cudaEventDestroy(ev0);
        return false;
    }
    bool ok = true;
    std::vector<float> times_ms(iters);
    for (int i = 0; i < iters; ++i) {
        if (!check_cuda(cudaEventRecord(ev0, s), "cudaEventRecord ev0")) { ok = false; break; }
        fn();
        if (!check_cuda(cudaEventRecord(ev1, s), "cudaEventRecord ev1")) { ok = false; break; }
        if (!check_cuda(cudaEventSynchronize(ev1), "cudaEventSynchronize ev1")) { ok = false; break; }
        if (!check_cuda(cudaEventElapsedTime(&times_ms[i], ev0, ev1), "cudaEventElapsedTime")) { ok = false; break; }
    }
    const bool d0 = check_cuda(cudaEventDestroy(ev0), "cudaEventDestroy ev0");
    const bool d1 = check_cuda(cudaEventDestroy(ev1), "cudaEventDestroy ev1");
    if (!ok || !d0 || !d1) return false;
    std::sort(times_ms.begin(), times_ms.end());
    out_us = times_ms[iters / 2] * 1000.0f;
    return true;
}

void compute_ref_q8_0(const void* d_w, const void* d_x_q8_1, float* d_y, int n_in, int n_out, int ncols,
                      cudaStream_t s) {
    const std::size_t x_col_bytes = bk::native_q8_1_bytes(n_in, 1);
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        const auto* xc = static_cast<const uint8_t*>(d_x_q8_1) + std::size_t(c0) * x_col_bytes;
        bk::native_q8_0_mmvq(d_w, xc, d_y + std::size_t(c0) * n_out, n_in, n_out, nc, s);
    }
}

bool run_gpu_tests() {
    cudaStream_t stream = nullptr;
    if (!check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate")) return false;

    // 1. GPU exhaustive 256-value bitplane_split_q8_0 parity against host split.
    {
        std::vector<Q80HostBlock> h_src(8);
        for (int b = 0; b < 8; ++b) {
            h_src[b].d = f32_to_f16_bits(0.01f * float(b + 1));
            for (int j = 0; j < 32; ++j) h_src[b].qs[j] = static_cast<int8_t>(-128 + b * 32 + j);
        }
        std::vector<bk::BitPlaneMsb> h_msb_ref(8), h_msb_gpu(8);
        std::vector<bk::BitPlaneLsb> h_lsb_ref(8), h_lsb_gpu(8);
        bk::bitplane_split_q8_0_host(h_src.data(), h_msb_ref.data(), h_lsb_ref.data(), 8);

        void* d_src = nullptr;
        bk::BitPlaneMsb* d_msb = nullptr;
        bk::BitPlaneLsb* d_lsb = nullptr;
        bool split_ok = check_cuda(cudaMalloc(&d_src, 8 * sizeof(Q80HostBlock)), "cudaMalloc d_src") &&
                        check_cuda(cudaMalloc(&d_msb, 8 * sizeof(bk::BitPlaneMsb)), "cudaMalloc d_msb") &&
                        check_cuda(cudaMalloc(&d_lsb, 8 * sizeof(bk::BitPlaneLsb)), "cudaMalloc d_lsb") &&
                        check_cuda(cudaMemcpy(d_src, h_src.data(), 8 * sizeof(Q80HostBlock), cudaMemcpyHostToDevice),
                                   "cudaMemcpy d_src");
        if (split_ok) {
            bk::bitplane_split_q8_0(d_src, d_msb, d_lsb, 8, stream);
            split_ok = check_cuda(cudaStreamSynchronize(stream), "split sync") &&
                       check_cuda(cudaMemcpy(h_msb_gpu.data(), d_msb, 8 * sizeof(bk::BitPlaneMsb),
                                             cudaMemcpyDeviceToHost),
                                  "cudaMemcpy h_msb_gpu") &&
                       check_cuda(cudaMemcpy(h_lsb_gpu.data(), d_lsb, 8 * sizeof(bk::BitPlaneLsb),
                                             cudaMemcpyDeviceToHost),
                                  "cudaMemcpy h_lsb_gpu");
        }
        cudaFree(d_src);
        cudaFree(d_msb);
        cudaFree(d_lsb);

        if (!split_ok) {
            cudaStreamDestroy(stream);
            return false;
        }
        if (std::memcmp(h_msb_ref.data(), h_msb_gpu.data(), 8 * sizeof(bk::BitPlaneMsb)) != 0 ||
            std::memcmp(h_lsb_ref.data(), h_lsb_gpu.data(), 8 * sizeof(bk::BitPlaneLsb)) != 0) {
            std::printf("FAIL GPU bitplane_split_q8_0 mismatch vs host reference\n");
            cudaStreamDestroy(stream);
            return false;
        }
        std::printf("GPU bitplane_split_q8_0 (all 256 int8 values): PASS (byte-exact)\n");
    }

    // 2. GPU matrix GEMV parity & microbench on [4096 x 4096].
    constexpr int kNIn = 4096;
    constexpr int kNOut = 4096;
    constexpr int kMaxT = 32;
    const int64_t n_blocks = int64_t(kNOut) * (kNIn / 32);

    std::mt19937 rng(12345);
    std::normal_distribution<float> w_dist(0.0f, 0.04f);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);

    std::vector<Q80HostBlock> h_w(static_cast<std::size_t>(n_blocks));
    for (std::size_t b = 0; b < h_w.size(); ++b) {
        float vals[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            vals[j] = w_dist(rng);
            amax = std::max(amax, std::abs(vals[j]));
        }
        const float d = amax / 127.0f;
        h_w[b].d = f32_to_f16_bits(d);
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (int j = 0; j < 32; ++j) {
            int q = int(std::lrintf(vals[j] * inv_d));
            q = std::max(-127, std::min(127, q));
            h_w[b].qs[j] = static_cast<int8_t>(q);
        }
    }

    std::vector<float> h_x(std::size_t(kMaxT) * kNIn);
    for (float& v : h_x) v = x_dist(rng);

    void* d_w = nullptr;
    bk::BitPlaneMsb* d_msb = nullptr;
    bk::BitPlaneLsb* d_lsb = nullptr;
    bk::BitPlaneLsb* h_lsb_pinned = nullptr;
    bk::BitPlaneLsb* d_lsb_mapped = nullptr;
    float* d_x_f32 = nullptr;
    void* d_x_q8_1 = nullptr;
    float* d_y_ref = nullptr;
    float* d_y_msb = nullptr;
    float* d_y_out = nullptr;

    auto cleanup = [&] {
        if (d_w) cudaFree(d_w);
        if (d_msb) cudaFree(d_msb);
        if (d_lsb) cudaFree(d_lsb);
        if (h_lsb_pinned) cudaFreeHost(h_lsb_pinned);
        if (d_x_f32) cudaFree(d_x_f32);
        if (d_x_q8_1) cudaFree(d_x_q8_1);
        if (d_y_ref) cudaFree(d_y_ref);
        if (d_y_msb) cudaFree(d_y_msb);
        if (d_y_out) cudaFree(d_y_out);
        if (stream) cudaStreamDestroy(stream);
    };

    bool ok = check_cuda(cudaMalloc(&d_w, h_w.size() * sizeof(Q80HostBlock)), "cudaMalloc d_w") &&
              check_cuda(cudaMalloc(&d_msb, bk::bitplane_msb_bytes(kNIn, kNOut)), "cudaMalloc d_msb") &&
              check_cuda(cudaMalloc(&d_lsb, bk::bitplane_lsb_bytes(kNIn, kNOut)), "cudaMalloc d_lsb") &&
              check_cuda(cudaHostAlloc(&h_lsb_pinned, bk::bitplane_lsb_bytes(kNIn, kNOut), cudaHostAllocMapped),
                         "cudaHostAlloc h_lsb_pinned") &&
              check_cuda(cudaHostGetDevicePointer(&d_lsb_mapped, h_lsb_pinned, 0), "cudaHostGetDevicePointer") &&
              check_cuda(cudaMalloc(&d_x_f32, h_x.size() * sizeof(float)), "cudaMalloc d_x_f32") &&
              check_cuda(cudaMalloc(&d_x_q8_1, bk::native_q8_1_bytes(kNIn, kMaxT)), "cudaMalloc d_x_q8_1") &&
              check_cuda(cudaMalloc(&d_y_ref, std::size_t(kMaxT) * kNOut * sizeof(float)), "cudaMalloc d_y_ref") &&
              check_cuda(cudaMalloc(&d_y_msb, std::size_t(kMaxT) * kNOut * sizeof(float)), "cudaMalloc d_y_msb") &&
              check_cuda(cudaMalloc(&d_y_out, std::size_t(kMaxT) * kNOut * sizeof(float)), "cudaMalloc d_y_out") &&
              check_cuda(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(Q80HostBlock), cudaMemcpyHostToDevice),
                         "cudaMemcpy d_w") &&
              check_cuda(cudaMemcpy(d_x_f32, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice),
                         "cudaMemcpy d_x_f32");
    if (!ok) {
        cleanup();
        return false;
    }

    bk::native_quantize_q8_1(d_x_f32, d_x_q8_1, kNIn, kMaxT, stream);
    bk::bitplane_split_q8_0(d_w, d_msb, d_lsb, n_blocks, stream);
    if (!check_cuda(cudaMemcpyAsync(h_lsb_pinned, d_lsb, bk::bitplane_lsb_bytes(kNIn, kNOut), cudaMemcpyDeviceToHost,
                                    stream),
                    "cudaMemcpyAsync h_lsb_pinned") ||
        !check_cuda(cudaStreamSynchronize(stream), "setup sync")) {
        cleanup();
        return false;
    }

    const int test_ts[] = {1, 4, 8, 16, 32};
    for (int T : test_ts) {
        const std::size_t n_out_el = std::size_t(T) * kNOut;
        std::vector<float> y_ref(n_out_el), y_msb(n_out_el), y_raw(n_out_el), y_cent(n_out_el), y_pin(n_out_el);

        compute_ref_q8_0(d_w, d_x_q8_1, d_y_ref, kNIn, kNOut, T, stream);

        // Compute MSB in chunks of <= 8 columns (for T=16, 32 verifying batched LSB verify-add).
        auto run_msb_all = [&](bk::BitPlaneMode mode) {
            const std::size_t x_col_bytes = bk::native_q8_1_bytes(kNIn, 1);
            for (int c0 = 0; c0 < T; c0 += 8) {
                const int nc = std::min(8, T - c0);
                const auto* xc = static_cast<const uint8_t*>(d_x_q8_1) + std::size_t(c0) * x_col_bytes;
                bk::bitplane_msb_gemv(d_msb, xc, d_y_msb + std::size_t(c0) * kNOut, kNIn, kNOut, nc, stream, mode);
            }
        };

        // Raw mode parity
        run_msb_all(bk::BitPlaneMode::Raw);
        bk::bitplane_lsb_verify_add(d_msb, d_lsb, d_x_q8_1, d_y_msb, d_y_out, kNIn, kNOut, T, stream,
                                    bk::BitPlaneMode::Raw);
        if (!check_cuda(cudaMemcpyAsync(y_ref.data(), d_y_ref, n_out_el * sizeof(float), cudaMemcpyDeviceToHost,
                                        stream),
                        "cudaMemcpyAsync y_ref") ||
            !check_cuda(cudaMemcpyAsync(y_raw.data(), d_y_out, n_out_el * sizeof(float), cudaMemcpyDeviceToHost,
                                        stream),
                        "cudaMemcpyAsync y_raw") ||
            !check_cuda(cudaStreamSynchronize(stream), "raw sync")) {
            cleanup();
            return false;
        }

        double max_err_raw = 0.0;
        const double sqnr_raw = compute_sqnr_db(y_ref.data(), y_raw.data(), n_out_el, max_err_raw);

        // Centered mode parity (draft cosine + exact in-place verify + mapped pinned RAM verify)
        run_msb_all(bk::BitPlaneMode::Centered);
        if (!check_cuda(cudaMemcpyAsync(y_msb.data(), d_y_msb, n_out_el * sizeof(float), cudaMemcpyDeviceToHost,
                                        stream),
                        "cudaMemcpyAsync y_msb")) {
            cleanup();
            return false;
        }
        // Mapped pinned RAM out-of-place verify
        bk::bitplane_lsb_verify_add(d_msb, d_lsb_mapped, d_x_q8_1, d_y_msb, d_y_out, kNIn, kNOut, T, stream,
                                    bk::BitPlaneMode::Centered);
        if (!check_cuda(cudaMemcpyAsync(y_pin.data(), d_y_out, n_out_el * sizeof(float), cudaMemcpyDeviceToHost,
                                        stream),
                        "cudaMemcpyAsync y_pin")) {
            cleanup();
            return false;
        }
        // VRAM in-place verify (y_out == y_msb)
        bk::bitplane_lsb_verify_add(d_msb, d_lsb, d_x_q8_1, d_y_msb, d_y_msb, kNIn, kNOut, T, stream,
                                    bk::BitPlaneMode::Centered);
        if (!check_cuda(cudaMemcpyAsync(y_cent.data(), d_y_msb, n_out_el * sizeof(float), cudaMemcpyDeviceToHost,
                                        stream),
                        "cudaMemcpyAsync y_cent") ||
            !check_cuda(cudaStreamSynchronize(stream), "centered sync")) {
            cleanup();
            return false;
        }

        const double cos_draft = compute_cosine(y_ref.data(), y_msb.data(), n_out_el);
        double max_err_cent = 0.0, max_err_pin = 0.0;
        const double sqnr_cent = compute_sqnr_db(y_ref.data(), y_cent.data(), n_out_el, max_err_cent);
        const double sqnr_pin = compute_sqnr_db(y_ref.data(), y_pin.data(), n_out_el, max_err_pin);

        std::printf("T=%2d [4096x4096]: draft_cos=%.6f | Raw SQNR=%.1f dB (max_err=%.2e) | "
                    "Centered SQNR=%.1f dB (max_err=%.2e) | PinnedRAM SQNR=%.1f dB\n",
                    T, cos_draft, sqnr_raw, max_err_raw, sqnr_cent, max_err_cent, sqnr_pin);

        if (cos_draft < 0.995 || sqnr_raw < 130.0 || sqnr_cent < 130.0 || sqnr_pin < 130.0) {
            std::printf("FAIL parity threshold at T=%d\n", T);
            ok = false;
        }
    }

    // 3. Latency microbench on [4096 x 4096].
    const double q8_bytes = double(n_blocks) * 34.0;
    const double msb_bytes = double(n_blocks) * 18.0;
    const double lsb_bytes = double(n_blocks) * 16.0;

    float q8_t1_us = 0.0f, msb_t1_us = 0.0f;
    if (!bench_median_us(stream, 10, 50,
                         [&] { bk::native_q8_0_mmvq(d_w, d_x_q8_1, d_y_ref, kNIn, kNOut, 1, stream); }, q8_t1_us) ||
        !bench_median_us(
            stream, 10, 50,
            [&] { bk::bitplane_msb_gemv(d_msb, d_x_q8_1, d_y_msb, kNIn, kNOut, 1, stream, bk::BitPlaneMode::Centered); },
            msb_t1_us)) {
        cleanup();
        return false;
    }
    std::printf("\nMicrobench [4096x4096] T=1 Draft:\n");
    std::printf("  native_q8_0_mmvq  (34 B/blk): %7.2f us  (%6.1f GB/s)\n",
                q8_t1_us, (q8_bytes / 1e9) / (q8_t1_us * 1e-6));
    std::printf("  bitplane_msb_gemv (18 B/blk): %7.2f us  (%6.1f GB/s)  speedup=%.2fx\n",
                msb_t1_us, (msb_bytes / 1e9) / (msb_t1_us * 1e-6), q8_t1_us / msb_t1_us);

    std::printf("\nMicrobench [4096x4096] Batched LSB Verify-Add (16 B/blk):\n");
    const int bench_ts[] = {1, 4, 8, 16, 32};
    for (int T : bench_ts) {
        float vram_us = 0.0f, ram_us = 0.0f;
        if (!bench_median_us(
                stream, 5, 30,
                [&] {
                    bk::bitplane_lsb_verify_add(d_msb, d_lsb, d_x_q8_1, d_y_msb, d_y_out, kNIn, kNOut, T, stream,
                                                bk::BitPlaneMode::Centered);
                },
                vram_us) ||
            !bench_median_us(
                stream, 3, 15,
                [&] {
                    bk::bitplane_lsb_verify_add(d_msb, d_lsb_mapped, d_x_q8_1, d_y_msb, d_y_out, kNIn, kNOut, T, stream,
                                                bk::BitPlaneMode::Centered);
                },
                ram_us)) {
            cleanup();
            return false;
        }
        std::printf("  T=%2d: VRAM %7.2f us (%6.1f GB/s, %5.2f us/tok) | PinnedRAM %7.2f us (%5.1f GB/s, %5.2f us/tok)\n",
                    T, vram_us, (lsb_bytes / 1e9) / (vram_us * 1e-6), vram_us / float(T),
                    ram_us, (lsb_bytes / 1e9) / (ram_us * 1e-6), ram_us / float(T));
    }

    cleanup();
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }

    if (!run_cpu_tests()) return 1;
    if (cpu_only) return 0;

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    return run_gpu_tests() ? 0 : 1;
}

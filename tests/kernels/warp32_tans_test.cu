// tests/kernels/warp32_tans_test.cu - Bit-exactness, compression stats, and GPU decode microbench for warp32_tans.
//
// Supports --cpu-only to run all CPU encoder/decoder, block split/merge, and compression ratio checks without
// touching CUDA. Without --cpu-only, also runs full GPU round-trip verification (memcmp == 0) across all edge cases
// and a 16 MiB GPU decode throughput microbenchmark (exits 77 if no CUDA device is available).
#include "basalt/kernels/warp32_tans.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace basalt::kernels;

struct TestCase {
    const char* name;
    std::vector<uint8_t> data;
    uint32_t chunk_bytes;
    bool expect_zero_words = false;
    double min_exp_ratio = 0.0;
};

uint16_t float_to_bf16_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4u);
    return static_cast<uint16_t>(u >> 16u);
}

uint16_t float_to_fp16_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4u);
    const uint32_t sign = (u >> 16u) & 0x8000u;
    int exp = static_cast<int>((u >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13u) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | mant);
}

std::vector<uint8_t> make_gaussian_bf16_blocks(size_t n_weights, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.02f);
    std::vector<uint8_t> blocks(n_weights * 2u);
    for (size_t i = 0; i < n_weights; ++i) {
        const uint16_t bits = float_to_bf16_bits(dist(rng));
        std::memcpy(blocks.data() + i * 2u, &bits, 2u);
    }
    return blocks;
}

std::vector<uint8_t> make_laplacian_bf16_blocks(size_t n_weights, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> udist(-0.499999, 0.499999);
    std::vector<uint8_t> blocks(n_weights * 2u);
    constexpr double kScale = 0.015;
    for (size_t i = 0; i < n_weights; ++i) {
        const double u = udist(rng);
        const double sgn = (u < 0.0) ? -1.0 : 1.0;
        const float val = static_cast<float>(-kScale * sgn * std::log(1.0 - 2.0 * std::abs(u)));
        const uint16_t bits = float_to_bf16_bits(val);
        std::memcpy(blocks.data() + i * 2u, &bits, 2u);
    }
    return blocks;
}

std::vector<uint8_t> make_mxfp8_blocks(size_t n_blocks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> exp_dist(124.0, 1.35);
    std::uniform_int_distribution<uint32_t> code_dist(0u, 255u);
    std::vector<uint8_t> blocks(n_blocks * 132u);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* dst = blocks.data() + b * 132u;
        for (size_t j = 0; j < 4u; ++j) {
            int e = static_cast<int>(std::llround(exp_dist(rng)));
            if (e < 1) e = 1;
            if (e > 254) e = 254;
            dst[j] = static_cast<uint8_t>(e);
        }
        for (size_t j = 4u; j < 132u; ++j) {
            dst[j] = static_cast<uint8_t>(code_dist(rng));
        }
    }
    return blocks;
}

std::vector<uint8_t> make_q8_0_blocks(size_t n_blocks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> scale_dist(0.012f, 0.003f);
    std::uniform_int_distribution<uint32_t> qs_dist(0u, 255u);
    std::vector<uint8_t> blocks(n_blocks * 34u);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* dst = blocks.data() + b * 34u;
        const float d = std::abs(scale_dist(rng)) + 1e-4f;
        const uint16_t d16 = float_to_fp16_bits(d);
        std::memcpy(dst, &d16, 2u);
        for (size_t j = 2u; j < 34u; ++j) {
            dst[j] = static_cast<uint8_t>(qs_dist(rng));
        }
    }
    return blocks;
}

std::vector<uint8_t> make_q6_k_blocks(size_t n_blocks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> sc_dist(0.0, 2.2);
    std::normal_distribution<float> d_dist(0.004f, 0.001f);
    std::uniform_int_distribution<uint32_t> q_dist(0u, 255u);
    std::vector<uint8_t> blocks(n_blocks * 210u);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* dst = blocks.data() + b * 210u;
        for (size_t j = 0; j < 192u; ++j) {
            dst[j] = static_cast<uint8_t>(q_dist(rng));
        }
        for (size_t j = 0; j < 16u; ++j) {
            int s = static_cast<int>(std::llround(sc_dist(rng)));
            if (s < -127) s = -127;
            if (s > 127) s = 127;
            dst[192u + j] = static_cast<uint8_t>(static_cast<int8_t>(s));
        }
        const uint16_t d16 = float_to_fp16_bits(std::abs(d_dist(rng)) + 1e-4f);
        std::memcpy(dst + 208u, &d16, 2u);
    }
    return blocks;
}

std::vector<uint8_t> make_uniform_bytes(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> dist(0u, 255u);
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<uint8_t>(dist(rng));
    }
    return out;
}

std::vector<uint8_t> make_e8m0_exponents(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(123.0, 1.4);
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        int e = static_cast<int>(std::llround(dist(rng)));
        if (e < 1) e = 1;
        if (e > 254) e = 254;
        out[i] = static_cast<uint8_t>(e);
    }
    return out;
}

bool verify_gpu_roundtrip(const Warp32TansStream& stream, const std::vector<uint8_t>& expected, const char* label) {
    if (expected.empty()) {
        Warp32TansDeviceView empty_view = {};
        warp32_tans_decode_exponents(empty_view, nullptr, nullptr);
        return true;
    }

    uint32_t* d_table = nullptr;
    Warp32TansChunkDesc* d_chunks = nullptr;
    uint32_t* d_words = nullptr;
    uint8_t* d_out = nullptr;

    const size_t table_bytes = sizeof(stream.decode_table);
    const size_t chunk_bytes = stream.chunks.size() * sizeof(Warp32TansChunkDesc);
    const size_t word_bytes = stream.words.size() * sizeof(uint32_t);

    if (cudaMalloc(&d_table, table_bytes) != cudaSuccess ||
        cudaMalloc(&d_chunks, chunk_bytes) != cudaSuccess ||
        (word_bytes > 0 && cudaMalloc(&d_words, word_bytes) != cudaSuccess) ||
        cudaMalloc(&d_out, expected.size()) != cudaSuccess) {
        std::printf("FAIL [%s]: cudaMalloc failed\n", label);
        cudaFree(d_table);
        cudaFree(d_chunks);
        cudaFree(d_words);
        cudaFree(d_out);
        return false;
    }

    cudaMemcpy(d_table, stream.decode_table, table_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_chunks, stream.chunks.data(), chunk_bytes, cudaMemcpyHostToDevice);
    if (word_bytes > 0) {
        cudaMemcpy(d_words, stream.words.data(), word_bytes, cudaMemcpyHostToDevice);
    }
    cudaMemset(d_out, 0xA5, expected.size());

    Warp32TansDeviceView view = {};
    view.decode_table = d_table;
    view.chunks = d_chunks;
    view.words = d_words;
    view.num_chunks = static_cast<uint32_t>(stream.chunks.size());
    view.total_bytes = stream.total_bytes;
    view.total_words = static_cast<uint32_t>(stream.words.size());

    warp32_tans_decode_exponents(view, d_out, nullptr);
    const cudaError_t sync_err = cudaDeviceSynchronize();

    std::vector<uint8_t> got(expected.size(), 0u);
    if (sync_err == cudaSuccess) {
        cudaMemcpy(got.data(), d_out, expected.size(), cudaMemcpyDeviceToHost);
    }

    cudaFree(d_table);
    cudaFree(d_chunks);
    cudaFree(d_words);
    cudaFree(d_out);

    if (sync_err != cudaSuccess) {
        std::printf("FAIL [%s]: GPU sync error: %s\n", label, cudaGetErrorString(sync_err));
        return false;
    }
    if (std::memcmp(got.data(), expected.data(), expected.size()) != 0) {
        for (size_t i = 0; i < expected.size(); ++i) {
            if (got[i] != expected[i]) {
                std::printf("FAIL [%s]: GPU mismatch at byte %zu (want 0x%02x, got 0x%02x)\n",
                            label, i, expected[i], got[i]);
                break;
            }
        }
        return false;
    }
    return true;
}

bool test_format_roundtrip(const char* name, ExponentFormat fmt, const std::vector<uint8_t>& blocks,
                           size_t n_blocks, bool run_gpu, double min_exp_ratio, double min_total_red_pct) {
    std::vector<uint8_t> exponents;
    std::vector<uint8_t> mantissas;
    warp32_tans_split_blocks(fmt, blocks.data(), n_blocks, exponents, mantissas);

    const Warp32TansStream enc = warp32_tans_encode(exponents.data(), exponents.size());
    std::vector<uint8_t> dec_exp(exponents.size(), 0xEEu);
    warp32_tans_decode_cpu(enc, dec_exp.data(), dec_exp.size());

    if (!exponents.empty() && std::memcmp(dec_exp.data(), exponents.data(), exponents.size()) != 0) {
        std::printf("FAIL [%s]: CPU exponent decode mismatch\n", name);
        return false;
    }

    std::vector<uint8_t> merged(blocks.size(), 0u);
    warp32_tans_merge_blocks(fmt, dec_exp.data(), mantissas.data(), n_blocks, merged.data());
    if (!blocks.empty() && std::memcmp(merged.data(), blocks.data(), blocks.size()) != 0) {
        std::printf("FAIL [%s]: block merge round-trip mismatch\n", name);
        return false;
    }

    if (run_gpu && !verify_gpu_roundtrip(enc, exponents, name)) {
        return false;
    }

    const Warp32TansStats st = warp32_tans_compute_stats(exponents.data(), exponents.size(), enc, mantissas.size());
    std::printf("  %-24s exp_bytes=%8zu -> %8zu (%.2fx, %.2f b/sym vs H=%.2f b/sym) | total_weight_red=%.2f%%\n",
                name, st.raw_exponent_bytes, st.compressed_exponent_bytes, st.exponent_ratio,
                st.exponent_bits_per_symbol, st.shannon_entropy_bits, st.total_weight_reduction_pct);

    if (st.exponent_ratio < min_exp_ratio) {
        std::printf("FAIL [%s]: exponent_ratio %.3f < min %.3f\n", name, st.exponent_ratio, min_exp_ratio);
        return false;
    }
    if (st.total_weight_reduction_pct < min_total_red_pct) {
        std::printf("FAIL [%s]: total_weight_reduction_pct %.2f%% < min %.2f%%\n",
                    name, st.total_weight_reduction_pct, min_total_red_pct);
        return false;
    }
    return true;
}

bool run_gpu_microbench() {
    constexpr size_t kBenchBytes = 16u * 1024u * 1024u;
    const std::vector<uint8_t> exp_data = make_e8m0_exponents(kBenchBytes, 2027u);
    const Warp32TansStream enc = warp32_tans_encode(exp_data.data(), exp_data.size());
    const Warp32TansStats st = warp32_tans_compute_stats(exp_data.data(), exp_data.size(), enc, 0u);

    uint32_t* d_table = nullptr;
    Warp32TansChunkDesc* d_chunks = nullptr;
    uint32_t* d_words = nullptr;
    uint8_t* d_out = nullptr;

    if (cudaMalloc(&d_table, sizeof(enc.decode_table)) != cudaSuccess ||
        cudaMalloc(&d_chunks, enc.chunks.size() * sizeof(Warp32TansChunkDesc)) != cudaSuccess ||
        cudaMalloc(&d_words, enc.words.size() * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_out, exp_data.size()) != cudaSuccess) {
        std::printf("FAIL [gpu_bench]: cudaMalloc failed\n");
        cudaFree(d_table);
        cudaFree(d_chunks);
        cudaFree(d_words);
        cudaFree(d_out);
        return false;
    }

    cudaMemcpy(d_table, enc.decode_table, sizeof(enc.decode_table), cudaMemcpyHostToDevice);
    cudaMemcpy(d_chunks, enc.chunks.data(), enc.chunks.size() * sizeof(Warp32TansChunkDesc), cudaMemcpyHostToDevice);
    cudaMemcpy(d_words, enc.words.data(), enc.words.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

    Warp32TansDeviceView view = {};
    view.decode_table = d_table;
    view.chunks = d_chunks;
    view.words = d_words;
    view.num_chunks = static_cast<uint32_t>(enc.chunks.size());
    view.total_bytes = enc.total_bytes;
    view.total_words = static_cast<uint32_t>(enc.words.size());

    const Warp32TansBenchResult res = warp32_tans_decode_stream_bench(view, d_out, 5u, 50u, nullptr);

    std::vector<uint8_t> got(exp_data.size());
    cudaMemcpy(got.data(), d_out, exp_data.size(), cudaMemcpyDeviceToHost);

    cudaFree(d_table);
    cudaFree(d_chunks);
    cudaFree(d_words);
    cudaFree(d_out);

    if (std::memcmp(got.data(), exp_data.data(), exp_data.size()) != 0) {
        std::printf("FAIL [gpu_bench]: 16 MiB output mismatch\n");
        return false;
    }

    std::printf("GPU bench (16 MiB E8M0, ratio %.2fx): %.3f ms/iter (wall %.3f ms) | %.1f GB/s out | %.1f GB/s eff BW\n",
                st.exponent_ratio, res.elapsed_ms, res.host_wall_ms, res.throughput_gb_s, res.effective_bw_gb_s);
    return true;
}

template <typename Fn>
bool expect_invalid_arg(const char* label, Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    std::printf("FAIL [neg:%s]: expected std::invalid_argument, none thrown\n", label);
    return false;
}

bool run_negative_validation_tests() {
    const std::vector<uint8_t> sample = make_e8m0_exponents(256u, 999u);
    const Warp32TansStream valid = warp32_tans_encode(sample.data(), sample.size(), 64u);
    std::vector<uint8_t> out(sample.size(), 0u);

    if (!expect_invalid_arg("chunk_bytes_0", [&]() { (void) warp32_tans_encode(sample.data(), sample.size(), 0u); })) {
        return false;
    }
    if (!expect_invalid_arg("chunk_bytes_33", [&]() { (void) warp32_tans_encode(sample.data(), sample.size(), 33u); })) {
        return false;
    }
    if (!expect_invalid_arg("out_bytes_short", [&]() { warp32_tans_decode_cpu(valid, out.data(), sample.size() - 1u); })) {
        return false;
    }
    if (!expect_invalid_arg("empty_chunks_nonzero", [&]() {
            Warp32TansStream bad = valid;
            bad.chunks.clear();
            warp32_tans_decode_cpu(bad, out.data(), out.size());
        })) {
        return false;
    }
    if (!expect_invalid_arg("truncated_words_vec", [&]() {
            Warp32TansStream bad = valid;
            bad.words.pop_back();
            warp32_tans_decode_cpu(bad, out.data(), out.size());
        })) {
        return false;
    }
    if (!expect_invalid_arg("truncated_chunk_word_count", [&]() {
            Warp32TansStream bad = valid;
            bad.chunks[0].word_count = 0u;
            warp32_tans_decode_cpu(bad, out.data(), out.size());
        })) {
        return false;
    }
    if (!expect_invalid_arg("oob_out_range", [&]() {
            Warp32TansStream bad = valid;
            bad.chunks[0].out_offset = bad.total_bytes;
            bad.chunks[0].out_len = 1u;
            warp32_tans_decode_cpu(bad, out.data(), out.size());
        })) {
        return false;
    }
    if (!expect_invalid_arg("oob_out_overflow", [&]() {
            Warp32TansStream bad = valid;
            bad.chunks[0].out_offset = 0xFFFFFFFFu;
            bad.chunks[0].out_len = 2u;
            warp32_tans_decode_cpu(bad, out.data(), out.size());
        })) {
        return false;
    }
    if (!expect_invalid_arg("oob_init_state", [&]() {
            Warp32TansStream bad = valid;
            bad.chunks[0].init_state[0] = static_cast<uint16_t>(kWarp32TansTableSize);
            warp32_tans_decode_cpu(bad, out.data(), out.size());
        })) {
        return false;
    }
    if (!expect_invalid_arg("corrupt_table_nb32", [&]() {
            Warp32TansStream bad = valid;
            bad.decode_table[0] = (32u << 8u);
            warp32_tans_decode_cpu(bad, out.data(), out.size());
        })) {
        return false;
    }
    if (!expect_invalid_arg("corrupt_table_base1024", [&]() {
            Warp32TansStream bad = valid;
            bad.decode_table[0] = (kWarp32TansTableSize << 16u);
            warp32_tans_decode_cpu(bad, out.data(), out.size());
        })) {
        return false;
    }
    if (!expect_invalid_arg("stats_null_raw", [&]() {
            (void) warp32_tans_compute_stats(nullptr, sample.size(), valid);
        })) {
        return false;
    }
    if (!expect_invalid_arg("gpu_entry_zero_chunks", [&]() {
            Warp32TansDeviceView v = {};
            v.total_bytes = 64u;
            v.num_chunks = 0u;
            warp32_tans_decode_exponents(v, nullptr, nullptr);
        })) {
        return false;
    }
    std::printf("  negative validation: 13/13 invalid-argument checks passed\n");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        }
    }

    bool run_gpu = !cpu_only;
    if (run_gpu) {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
            std::printf("warp32_tans_test: no CUDA device available; skipping GPU tests (exit 77)\n");
            return 77;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();

    std::vector<TestCase> cases;
    cases.push_back({"empty_0", {}, kWarp32TansDefaultChunkBytes, true, 0.0});
    cases.push_back({"single_byte_1", {0x7Fu}, kWarp32TansDefaultChunkBytes, true, 0.0});
    cases.push_back({"constant_64k", std::vector<uint8_t>(65536u, 0x7Eu), kWarp32TansDefaultChunkBytes, true, 10.0});
    cases.push_back({"odd_17", make_e8m0_exponents(17u, 11u), 64u});
    cases.push_back({"exact_warp_32", make_e8m0_exponents(32u, 12u), 64u});
    cases.push_back({"odd_33", make_e8m0_exponents(33u, 13u), 64u});
    cases.push_back({"single_block_4095", make_e8m0_exponents(4095u, 14u), 8192u});
    cases.push_back({"exact_chunk_8192", make_e8m0_exponents(8192u, 15u), 8192u});
    cases.push_back({"odd_multi_65537", make_e8m0_exponents(65537u, 16u), 4096u, false, 2.0});
    cases.push_back({"uniform_256_64k", make_uniform_bytes(65536u, 17u), 8192u, false, 0.85});

    {
        std::vector<uint8_t> skewed(32768u, 0x80u);
        for (size_t i = 0; i < skewed.size(); i += 197u) {
            skewed[i] = static_cast<uint8_t>((i * 31u) & 0xFFu);
        }
        cases.push_back({"skewed_rare_tail", std::move(skewed), 4096u, false, 2.0});
    }

    std::printf("warp32_tans_test (%s): running %zu edge-case round-trips...\n",
                cpu_only ? "cpu-only" : "cpu+gpu", cases.size());

    for (const TestCase& tc : cases) {
        const Warp32TansStream enc = warp32_tans_encode(tc.data.data(), tc.data.size(), tc.chunk_bytes);
        if (tc.expect_zero_words && !enc.words.empty()) {
            std::printf("FAIL [%s]: expected 0 payload words, got %zu\n", tc.name, enc.words.size());
            return 1;
        }
        std::vector<uint8_t> dec(tc.data.size(), 0xCCu);
        warp32_tans_decode_cpu(enc, dec.data(), dec.size());
        if (!tc.data.empty() && std::memcmp(dec.data(), tc.data.data(), tc.data.size()) != 0) {
            std::printf("FAIL [%s]: CPU decode mismatch\n", tc.name);
            return 1;
        }
        if (run_gpu && !verify_gpu_roundtrip(enc, tc.data, tc.name)) {
            return 1;
        }
        const Warp32TansStats st = warp32_tans_compute_stats(tc.data.data(), tc.data.size(), enc);
        if (tc.min_exp_ratio > 0.0 && st.exponent_ratio < tc.min_exp_ratio) {
            std::printf("FAIL [%s]: ratio %.3f < %.3f\n", tc.name, st.exponent_ratio, tc.min_exp_ratio);
            return 1;
        }
        std::printf("  %-24s len=%7zu words=%6zu ratio=%.2fx (%.2f b/sym)\n",
                    tc.name, tc.data.size(), enc.words.size(), st.exponent_ratio, st.exponent_bits_per_symbol);
    }

    std::printf("warp32_tans_test: running format split/encode/decode/merge checks...\n");
    constexpr size_t kBf16Weights = 262144u;
    if (!test_format_roundtrip("bf16_gaussian", ExponentFormat::kBf16,
                               make_gaussian_bf16_blocks(kBf16Weights, 101u), kBf16Weights, run_gpu, 2.5, 25.0)) {
        return 1;
    }
    if (!test_format_roundtrip("bf16_laplacian", ExponentFormat::kBf16,
                               make_laplacian_bf16_blocks(kBf16Weights, 102u), kBf16Weights, run_gpu, 2.3, 25.0)) {
        return 1;
    }
    constexpr size_t kMxfp8Blocks = 32768u;
    if (!test_format_roundtrip("mxfp8_ue8m0", ExponentFormat::kMxfp8,
                               make_mxfp8_blocks(kMxfp8Blocks, 103u), kMxfp8Blocks, run_gpu, 2.0, 1.5)) {
        return 1;
    }
    constexpr size_t kQ80Blocks = 65536u;
    if (!test_format_roundtrip("q8_0_scales", ExponentFormat::kQ8_0,
                               make_q8_0_blocks(kQ80Blocks, 104u), kQ80Blocks, run_gpu, 1.3, 1.0)) {
        return 1;
    }
    constexpr size_t kQ6KBlocks = 8192u;
    if (!test_format_roundtrip("q6_k_scales", ExponentFormat::kQ6_K,
                               make_q6_k_blocks(kQ6KBlocks, 105u), kQ6KBlocks, run_gpu, 1.8, 3.0)) {
        return 1;
    }

    std::printf("warp32_tans_test: running negative validation checks...\n");
    if (!run_negative_validation_tests()) {
        return 1;
    }

    if (run_gpu) {
        if (!run_gpu_microbench()) return 1;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("PASS (warp32_tans_test, %.1f ms)\n", total_ms);
    return 0;
}

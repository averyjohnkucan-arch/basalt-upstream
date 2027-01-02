// include/basalt/kernels/warp32_tans.hpp - Register-shadow warp-32 tANS entropy coding for exponent streams.
//
// Compresses 8-bit exponent/scale streams (MXFP8 UE8M0 scales, Q8_0/Q6_K scales, BF16/FP16 exponents, or arbitrary
// byte streams) using a 32-lane warp-interleaved tabled Asymmetric Numeral Systems (tANS) coder with table log L = 10
// (1024 states = 4 KiB shared memory, zero bank conflicts on cooperative load). The GPU decoder keeps every lane's
// state, 64-bit bit-buffer, bit-count, and stream cursor strictly in registers (LOCAL:0 STACK:0) and uses warp ballot
// prefix-sum refills for coalesced, zero-padding sequential reads with 100% bit-exact round-trip fidelity.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::kernels {

inline constexpr uint32_t kWarp32TansTableLog = 10u;
inline constexpr uint32_t kWarp32TansTableSize = 1u << kWarp32TansTableLog;  // 1024 states = 4 KiB shared memory
inline constexpr uint32_t kWarp32TansAlphabetSize = 256u;
inline constexpr uint32_t kWarp32TansWarpLanes = 32u;
inline constexpr uint32_t kWarp32TansDefaultChunkBytes = 8192u;

/// Per-chunk descriptor for warp-32 tANS decoding. Each warp decodes one chunk independently.
struct alignas(16) Warp32TansChunkDesc {
    uint32_t out_offset;
    uint32_t out_len;
    uint32_t word_offset;
    uint32_t word_count;
    uint16_t init_state[kWarp32TansWarpLanes];
};
static_assert(sizeof(Warp32TansChunkDesc) == 80, "Warp32TansChunkDesc must be 80 bytes (16-byte aligned)");
static_assert(alignof(Warp32TansChunkDesc) == 16, "Warp32TansChunkDesc must be 16-byte aligned");

/// Host-side compressed exponent stream produced by warp32_tans_encode.
struct Warp32TansStream {
    uint32_t total_bytes = 0u;
    uint32_t chunk_bytes = kWarp32TansDefaultChunkBytes;
    uint32_t decode_table[kWarp32TansTableSize] = {};
    uint16_t norm_freq[kWarp32TansAlphabetSize] = {};
    std::vector<Warp32TansChunkDesc> chunks;
    std::vector<uint32_t> words;

    size_t payload_bytes() const {
        return words.size() * sizeof(uint32_t);
    }

    size_t metadata_bytes() const {
        return sizeof(decode_table) + chunks.size() * sizeof(Warp32TansChunkDesc);
    }

    size_t compressed_bytes() const {
        return payload_bytes() + metadata_bytes();
    }
};

/// Non-owning device view of a compressed stream for zero-allocation GPU launches.
struct Warp32TansDeviceView {
    const uint32_t* decode_table = nullptr;
    const Warp32TansChunkDesc* chunks = nullptr;
    const uint32_t* words = nullptr;
    uint32_t num_chunks = 0u;
    uint32_t total_bytes = 0u;
    uint32_t total_words = 0u;
};

/// Compression statistics for an exponent stream and optional raw mantissa companion stream.
struct Warp32TansStats {
    size_t raw_exponent_bytes = 0;
    size_t compressed_exponent_bytes = 0;
    size_t payload_only_bytes = 0;
    size_t raw_mantissa_bytes = 0;
    double exponent_ratio = 1.0;
    double exponent_bits_per_symbol = 8.0;
    double shannon_entropy_bits = 0.0;
    double total_weight_reduction_pct = 0.0;
};

/// Timing and throughput summary returned by warp32_tans_decode_stream_bench.
struct Warp32TansBenchResult {
    uint32_t iters = 0u;
    uint32_t total_bytes = 0u;
    double elapsed_ms = 0.0;
    double host_wall_ms = 0.0;
    double throughput_gb_s = 0.0;
    double effective_bw_gb_s = 0.0;
};

/// Weight block layouts supported by the bit-exact exponent/mantissa split and merge helpers.
enum class ExponentFormat : uint32_t {
    kRawBytes = 0u,  // 1 exponent byte per unit, 0 mantissa bytes
    kMxfp8    = 1u,  // 132-byte block_mxfp8: 4 UE8M0 exponent bytes + 128 E4M3 code bytes
    kQ8_0     = 2u,  // 34-byte block_q8_0: 1 FP16 high (exponent) byte + 33 raw bytes (FP16 low mantissa + 32 qs)
    kQ6_K     = 3u,  // 210-byte block_q6_K: 17 exponent/scale bytes (16 scales + FP16 d hi) + 193 raw bytes (ql+qh+d lo)
    kBf16     = 4u,  // 2-byte BF16 weight: 1 exact 8-bit exponent byte + 1 sign/mantissa byte
};

/// CPU encoder: builds normalized L=10 tANS tables and warp-32 ballot-interleaved bitstream.
/// `chunk_bytes` must be a positive multiple of 32.
Warp32TansStream warp32_tans_encode(const uint8_t* data, size_t n_bytes,
                                    uint32_t chunk_bytes = kWarp32TansDefaultChunkBytes);

/// Validates a compressed stream's decode table, chunk bounds, and initial states; throws std::invalid_argument on
/// corruption or truncation.
void warp32_tans_validate_stream(const Warp32TansStream& stream);

/// CPU reference decoder: exact bit-for-bit mirror of the GPU warp-32 decoder.
void warp32_tans_decode_cpu(const Warp32TansStream& stream, uint8_t* out, size_t out_bytes);

/// Computes compression ratio, bits/symbol, Shannon entropy, and combined weight reduction %.
Warp32TansStats warp32_tans_compute_stats(const uint8_t* raw_exponents, size_t n_bytes,
                                          const Warp32TansStream& encoded,
                                          size_t raw_mantissa_bytes = 0);

/// Splits raw weight blocks into a contiguous exponent stream and a raw mantissa stream (bit-exact).
void warp32_tans_split_blocks(ExponentFormat fmt, const uint8_t* blocks, size_t n_blocks,
                              std::vector<uint8_t>& exponents_out, std::vector<uint8_t>& mantissas_out);

/// Reassembles weight blocks from decoded exponents and raw mantissas (100% bit-exact inverse).
void warp32_tans_merge_blocks(ExponentFormat fmt, const uint8_t* exponents, const uint8_t* mantissas,
                              size_t n_blocks, uint8_t* blocks_out);

/// Pure-register warp-32 GPU decoder: decompresses exponent stream on the fly into `d_out`.
/// Asynchronous on `stream`; no host allocations or synchronization.
void warp32_tans_decode_exponents(const Warp32TansDeviceView& view, uint8_t* d_out, void* stream);

/// Fused GPU stream decode benchmark (warmup + timed iterations).
Warp32TansBenchResult warp32_tans_decode_stream_bench(const Warp32TansDeviceView& view, uint8_t* d_out,
                                                      uint32_t warmup_iters, uint32_t bench_iters, void* stream);

}  // namespace basalt::kernels

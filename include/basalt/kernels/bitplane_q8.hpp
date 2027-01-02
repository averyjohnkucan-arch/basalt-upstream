// include/basalt/kernels/bitplane_q8.hpp - lossless 4+4 bit-plane split of Q8_0 weights for MSB-draft / LSB-verify.
//
// Every int8_t weight w in [-128, 127] in a 32-weight Q8_0 block (34 bytes) splits with zero error into:
//   w_hi = w >> 4          in [-8, 7]  (4-bit signed MSB, stored biased as u_hi = w_hi + 8 in [0, 15])
//   w_lo = w & 0x0F        in [0, 15]  (4-bit unsigned LSB residual)
// satisfying the exact integer identity:
//   16 * w_hi + w_lo == w   for all 256 values w in [-128, 127],
// and therefore for any int8 activation block q_x[0..31]:
//   16 * dot(w_hi, q_x) + dot(w_lo, q_x) == dot(w, q_x)   (100% bit-exact int32 identity).
//
// Storage split (34 B/block total, zero overhead vs block_q8_0):
//   BitPlaneMsb (18 B/block, VRAM-resident): fp16 scale d + 16 B packed 4-bit biased MSBs (~1.89x smaller than Q8_0).
//   BitPlaneLsb (16 B/block, RAM/VRAM):      16 B packed 4-bit unsigned LSBs, streamed only during batched verify.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace basalt::kernels {

/// 4-bit MSB plane of one 32-weight Q8_0 block (18 bytes, 2-byte aligned).
/// Quarter p in 0..3 packs weights [8p..8p+7] into qs[4p..4p+3]:
///   low  nibble of qs[4p + j] = u_hi(8p + j)     = ((uint8_t(w) >> 4) ^ 0x08) & 0x0F
///   high nibble of qs[4p + j] = u_hi(8p + 4 + j) = ((uint8_t(w) >> 4) ^ 0x08) & 0x0F
struct BitPlaneMsb {
    uint16_t d;      // IEEE-754 binary16 scale (identical bits to block_q8_0::d)
    uint8_t qs[16];  // 32 biased 4-bit signed MSBs u_hi = w_hi + 8 in [0, 15]
};
static_assert(sizeof(BitPlaneMsb) == 18 && alignof(BitPlaneMsb) == 2);

/// 4-bit LSB residual plane of one 32-weight Q8_0 block (16 bytes).
/// Same quarter-paired nibble order as BitPlaneMsb::qs, storing w_lo = uint8_t(w) & 0x0F in [0, 15].
struct alignas(16) BitPlaneLsb {
    uint8_t qs[16];  // 32 unsigned 4-bit LSBs w_lo in [0, 15]
};
static_assert(sizeof(BitPlaneLsb) == 16 && alignof(BitPlaneLsb) == 16);

/// Controls whether the MSB draft centers each 4-bit quantization bin at its midpoint (+7.5):
///   Raw:      y_msb = d_w * d_x * (16 * dot(w_hi, q_x))
///             y_lsb = d_w * d_x * dot(w_lo, q_x)
///   Centered: y_msb = d_w * d_x * (16 * dot(w_hi, q_x) + 7.5 * sum(q_x))   (zero-mean 4-bit draft)
///             y_lsb = d_w * d_x * (dot(w_lo, q_x) - 7.5 * sum(q_x))        (exact bias-cancelling verify delta)
/// In both modes, y_msb + y_lsb reconstructs the exact Q8_0 dot product.
enum class BitPlaneMode : int {
    Raw = 0,
    Centered = 1,
};

/// Exact scalar 4+4 split for all int8_t w in [-128, 127].
constexpr void bitplane_split_i8(int8_t w, int8_t& w_hi, uint8_t& w_lo) noexcept {
    const uint8_t u = static_cast<uint8_t>(w);
    const uint8_t hi_nib = static_cast<uint8_t>(u >> 4);
    w_hi = static_cast<int8_t>((hi_nib & 0x08u) ? (int(hi_nib) - 16) : int(hi_nib));
    w_lo = static_cast<uint8_t>(u & 0x0Fu);
}

/// Exact scalar reconstruction: returns 16 * w_hi + w_lo as int8_t.
constexpr int8_t bitplane_reconstruct_i8(int8_t w_hi, uint8_t w_lo) noexcept {
    return static_cast<int8_t>(int(w_hi) * 16 + int(w_lo));
}

/// Byte size of the MSB plane for an [n_out, n_in] Q8_0 weight matrix (n_in a multiple of 32).
inline std::size_t bitplane_msb_bytes(int n_in, int64_t n_out) noexcept {
    return static_cast<std::size_t>(n_out) * static_cast<std::size_t>(n_in / 32) * sizeof(BitPlaneMsb);
}

/// Byte size of the LSB plane for an [n_out, n_in] Q8_0 weight matrix (n_in a multiple of 32).
inline std::size_t bitplane_lsb_bytes(int n_in, int64_t n_out) noexcept {
    return static_cast<std::size_t>(n_out) * static_cast<std::size_t>(n_in / 32) * sizeof(BitPlaneLsb);
}

/// Host reference splitter: converts `n_blocks` contiguous block_q8_0 (34 B each) into (dst_msb, dst_lsb).
inline void bitplane_split_q8_0_host(const void* src_q8_0, BitPlaneMsb* dst_msb, BitPlaneLsb* dst_lsb,
                                     std::size_t n_blocks) noexcept {
    const auto* src = static_cast<const uint8_t*>(src_q8_0);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = src + b * 34;
        std::memcpy(&dst_msb[b].d, blk, sizeof(uint16_t));
        const uint8_t* qs = blk + 2;
        for (int p = 0; p < 4; ++p) {
            for (int j = 0; j < 4; ++j) {
                const uint8_t u0 = qs[8 * p + j];
                const uint8_t u1 = qs[8 * p + 4 + j];
                const uint8_t hi0 = static_cast<uint8_t>(((u0 >> 4) ^ 0x08u) & 0x0Fu);
                const uint8_t hi1 = static_cast<uint8_t>(((u1 >> 4) ^ 0x08u) & 0x0Fu);
                dst_msb[b].qs[4 * p + j] = static_cast<uint8_t>(hi0 | (hi1 << 4));
                const uint8_t lo0 = static_cast<uint8_t>(u0 & 0x0Fu);
                const uint8_t lo1 = static_cast<uint8_t>(u1 & 0x0Fu);
                dst_lsb[b].qs[4 * p + j] = static_cast<uint8_t>(lo0 | (lo1 << 4));
            }
        }
    }
}

/// Host reference reconstructor: recovers exact block_q8_0 bytes from (src_msb, src_lsb).
inline void bitplane_reconstruct_q8_0_host(const BitPlaneMsb* src_msb, const BitPlaneLsb* src_lsb, void* dst_q8_0,
                                           std::size_t n_blocks) noexcept {
    auto* dst = static_cast<uint8_t*>(dst_q8_0);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        uint8_t* blk = dst + b * 34;
        std::memcpy(blk, &src_msb[b].d, sizeof(uint16_t));
        uint8_t* qs = blk + 2;
        for (int p = 0; p < 4; ++p) {
            for (int j = 0; j < 4; ++j) {
                const uint8_t pm = src_msb[b].qs[4 * p + j];
                const uint8_t pl = src_lsb[b].qs[4 * p + j];
                const int8_t hi0 = static_cast<int8_t>(int(pm & 0x0Fu) - 8);
                const int8_t hi1 = static_cast<int8_t>(int((pm >> 4) & 0x0Fu) - 8);
                const uint8_t lo0 = static_cast<uint8_t>(pl & 0x0Fu);
                const uint8_t lo1 = static_cast<uint8_t>((pl >> 4) & 0x0Fu);
                qs[8 * p + j] = static_cast<uint8_t>(bitplane_reconstruct_i8(hi0, lo0));
                qs[8 * p + 4 + j] = static_cast<uint8_t>(bitplane_reconstruct_i8(hi1, lo1));
            }
        }
    }
}

/// GPU splitter: converts `n_blocks` contiguous Q8_0 blocks (34 B each) to (dst_msb, dst_lsb) on `stream`.
void bitplane_split_q8_0(const void* src_q8_0, BitPlaneMsb* dst_msb, BitPlaneLsb* dst_lsb, int64_t n_blocks,
                         void* stream);

/// VRAM-resident 4-bit MSB draft GEMV (18 B/block = ~1.89x less HBM traffic than Q8_0).
/// Supports ncols in [1, 8], n_in > 0 multiple of 32, n_out > 0.
/// Column c reads Q8_1 activations at x_q8_1 + c * (n_in / 32) and writes y + c * n_out.
void bitplane_msb_gemv(const BitPlaneMsb* msb, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                       void* stream, BitPlaneMode mode = BitPlaneMode::Centered);

/// Lossless batched LSB verify-add: streams 16 B/block BitPlaneLsb (from VRAM or mapped pinned host RAM),
/// reads fp16 scales from VRAM-resident `msb`, and computes y_out = y_msb + y_lsb.
/// Supports ncols in [1, 32], n_in > 0 multiple of 32, n_out > 0, and in-place y_out == y_msb.
void bitplane_lsb_verify_add(const BitPlaneMsb* msb, const BitPlaneLsb* lsb, const void* x_q8_1, const float* y_msb,
                             float* y_out, int n_in, int n_out, int ncols, void* stream,
                             BitPlaneMode mode = BitPlaneMode::Centered);

}  // namespace basalt::kernels

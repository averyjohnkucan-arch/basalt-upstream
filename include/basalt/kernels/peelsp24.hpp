// include/basalt/kernels/peelsp24.hpp - dynamic 2:4 activation peeling and hardware sparse tensor-core GEMM.
//
// Splits each 4-element FP16/BF16 group into two bit-exact 2:4-sparse halves (A == A_hi + A_lo) with 2-bit ordered
// metadata (idx0 < idx1), or packs a single 2:4-sparse half when <= 2 elements are nonzero (e.g. ReLU^2 activations).
// Multiplies against dense row-major weights W[N][K] using mma.sp::ordered_metadata.sync.aligned.m16n8k32.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define BASALT_PEELSP24_HD __host__ __device__ __forceinline__
#else
#define BASALT_PEELSP24_HD inline
#endif

namespace basalt::kernels::peelsp24 {

enum class Dtype : uint8_t {
    F16 = 0,
    BF16 = 1,
};

enum class Mode : uint8_t {
    Sparse1Pass = 0,   // Y = A_hi * W^T (exact when every 4-group has <= 2 nonzeros)
    Peeled2Pass = 1,   // Y = (A_hi + A_lo) * W^T (exact for arbitrary dense A)
    Adaptive2Pass = 2, // skips A_lo per (16x32) tile when tile_has_lo == 0
};

/// Result of exact 2:4 peeling of a 4-element 16-bit floating-point group [a0, a1, a2, a3].
struct Peel24Group {
    uint16_t hi[2];   // top-2 by magnitude in ascending index order (i0 < i1)
    uint16_t lo[2];   // complementary 2 in ascending index order (j0 < j1)
    uint8_t meta_hi;  // 4-bit ordered nibble: i0 | (i1 << 2)
    uint8_t meta_lo;  // 4-bit ordered nibble: j0 | (j1 << 2)
    uint8_t has_lo;   // 1 if either lo[0] or lo[1] is nonzero (ignoring sign of -0.0), else 0
};

namespace detail {

BASALT_PEELSP24_HD uint16_t select4_u16(uint16_t a0, uint16_t a1, uint16_t a2, uint16_t a3, uint32_t idx) {
    return (idx == 0u) ? a0 : ((idx == 1u) ? a1 : ((idx == 2u) ? a2 : a3));
}

}  // namespace detail

/// True iff `nibble` is one of the 6 valid ordered 2:4 metadata encodings (idx0 < idx1 in {0..3}).
BASALT_PEELSP24_HD bool is_valid_ordered_meta(uint8_t nibble) {
    const uint32_t i0 = nibble & 3u;
    const uint32_t i1 = (nibble >> 2u) & 3u;
    return (nibble < 16u) && (i0 < i1);
}

/// Bit-exact 2:4 peeling of 4 IEEE-754 FP16 or BF16 elements (raw 16-bit patterns).
/// Both FP16 and BF16 preserve magnitude order in `(bits & 0x7FFF)` for all finite values.
/// Deterministic tie-breaking: lower element index wins.
/// Guarantees A == unpack(hi, meta_hi) + unpack(lo, meta_lo) bit-for-bit on every element.
BASALT_PEELSP24_HD Peel24Group peel_24_exact(uint16_t a0, uint16_t a1, uint16_t a2, uint16_t a3) {
    const uint16_t m0 = static_cast<uint16_t>(a0 & 0x7FFFu);
    const uint16_t m1 = static_cast<uint16_t>(a1 & 0x7FFFu);
    const uint16_t m2 = static_cast<uint16_t>(a2 & 0x7FFFu);
    const uint16_t m3 = static_cast<uint16_t>(a3 & 0x7FFFu);

    const uint32_t w01 = (m0 >= m1) ? 0u : 1u;
    const uint32_t l01 = w01 ^ 1u;
    const uint16_t mw01 = (m0 >= m1) ? m0 : m1;
    const uint16_t ml01 = (m0 >= m1) ? m1 : m0;

    const uint32_t w23 = (m2 >= m3) ? 2u : 3u;
    const uint32_t l23 = w23 ^ 1u;
    const uint16_t mw23 = (m2 >= m3) ? m2 : m3;
    const uint16_t ml23 = (m2 >= m3) ? m3 : m2;

    uint32_t top1 = 0u;
    uint32_t top2 = 1u;
    if (mw01 >= mw23) {
        top1 = w01;
        // l01 < w23 always holds (l01 in {0,1}, w23 in {2,3}), so >= gives lower-index tie-break.
        top2 = (ml01 >= mw23) ? l01 : w23;
    } else {
        top1 = w23;
        // w01 < l23 always holds (w01 in {0,1}, l23 in {2,3}), so >= gives lower-index tie-break.
        top2 = (mw01 >= ml23) ? w01 : l23;
    }

    const uint32_t i0 = (top1 < top2) ? top1 : top2;
    const uint32_t i1 = (top1 < top2) ? top2 : top1;

    const uint32_t rem = 0xFu ^ ((1u << i0) | (1u << i1));
    const uint32_t j0 = (rem & 1u) ? 0u : ((rem & 2u) ? 1u : 2u);
    const uint32_t j1 = (rem & 8u) ? 3u : ((rem & 4u) ? 2u : 1u);

    Peel24Group out{};
    out.hi[0] = detail::select4_u16(a0, a1, a2, a3, i0);
    out.hi[1] = detail::select4_u16(a0, a1, a2, a3, i1);
    out.lo[0] = detail::select4_u16(a0, a1, a2, a3, j0);
    out.lo[1] = detail::select4_u16(a0, a1, a2, a3, j1);
    out.meta_hi = static_cast<uint8_t>(i0 | (i1 << 2u));
    out.meta_lo = static_cast<uint8_t>(j0 | (j1 << 2u));
    out.has_lo = (((out.lo[0] & 0x7FFFu) != 0u) || ((out.lo[1] & 0x7FFFu) != 0u)) ? 1u : 0u;
    return out;
}

/// Unpacks a 2:4 sparse half `(vals[2], meta_nibble)` back into a 4-element dense group with +0.0 in empty slots.
BASALT_PEELSP24_HD void unpack_24_group(uint16_t v0, uint16_t v1, uint8_t meta_nibble, uint16_t (&out)[4]) {
    out[0] = 0u;
    out[1] = 0u;
    out[2] = 0u;
    out[3] = 0u;
    const uint32_t i0 = meta_nibble & 3u;
    const uint32_t i1 = (meta_nibble >> 2u) & 3u;
    out[i0] = v0;
    out[i1] = v1;
}

/// Packs dense A[m, k] (FP16 or BF16) into 2:4 compressed halves (a_hi, e_hi) and optional residual (a_lo, e_lo).
/// When `apply_relu2` is true, applies ReLU^2(x) = max(x, 0)^2 before peeling.
/// `a_hi` and `a_lo`: [m, k / 2] of uint16_t.
/// `e_hi` and `e_lo`: [m, k / 32] of uint32_t (8 ordered 4-bit nibbles per 32 logical elements).
/// `tile_has_lo` (optional): [ceil(m / 16), k / 32] of uint8_t (1 if any element in the 16x32 tile has nonzero a_lo).
/// Requires k > 0 and k % 32 == 0.
void peel_pack_24(Dtype dtype,
                  const void* a_dense,
                  void* a_hi,
                  void* a_lo,
                  uint32_t* e_hi,
                  uint32_t* e_lo,
                  uint8_t* tile_has_lo,
                  int m,
                  int k,
                  bool apply_relu2,
                  void* stream);

/// Hardware 2:4 sparse tensor-core GEMM: Y[m, n] = A * W^T in FP32.
/// `w_dense`: row-major [n, k] of FP16 or BF16.
/// `y_out`: row-major [m, n] of float.
/// Requires k > 0 and k % 32 == 0.
void gemm(Dtype dtype,
          Mode mode,
          const void* a_hi,
          const uint32_t* e_hi,
          const void* a_lo,
          const uint32_t* e_lo,
          const uint8_t* tile_has_lo,
          const void* w_dense,
          float* y_out,
          int m,
          int n,
          int k,
          void* stream);

/// Dense tensor-core reference GEMM (m16n8k16, same 64x64x32 block tile): Y[m, n] = A * W^T in FP32.
/// Requires k > 0 and k % 32 == 0.
void dense_ref_gemm(Dtype dtype,
                    const void* a_dense,
                    const void* w_dense,
                    float* y_out,
                    int m,
                    int n,
                    int k,
                    void* stream);

}  // namespace basalt::kernels::peelsp24

#undef BASALT_PEELSP24_HD

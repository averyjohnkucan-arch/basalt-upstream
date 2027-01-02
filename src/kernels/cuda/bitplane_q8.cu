// src/kernels/cuda/bitplane_q8.cu - CUDA kernels for lossless 4+4 Q8_0 bit-plane split, MSB draft GEMV,
// and batched LSB verify-add. See include/basalt/kernels/bitplane_q8.hpp for the exact mathematical identity.
#include "basalt/kernels/bitplane_q8.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kSplitThreads = 256;

struct Q80RawBlock {
    uint16_t d;
    uint8_t qs[32];
};
struct Q81RawBlock {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80RawBlock) == 34 && alignof(Q80RawBlock) == 2);
static_assert(sizeof(Q81RawBlock) == 36 && alignof(Q81RawBlock) == 4);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset, kWarp);
    }
    return x;
}

// 2-byte aligned 32-bit load (BitPlaneMsb::qs and Q80RawBlock::qs are guaranteed 2-byte aligned).
__device__ __forceinline__ uint32_t load_u32_align2(const uint8_t* p) {
    const auto* h = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(__ldg(h)) | (uint32_t(__ldg(h + 1)) << 16);
}

__device__ __forceinline__ void store_u32_align2(uint8_t* p, uint32_t v) {
    auto* h = reinterpret_cast<uint16_t*>(p);
    h[0] = static_cast<uint16_t>(v & 0xFFFFu);
    h[1] = static_cast<uint16_t>(v >> 16);
}

__global__ void __launch_bounds__(kSplitThreads)
bitplane_split_q8_0_kernel(const Q80RawBlock* __restrict__ src, BitPlaneMsb* __restrict__ dst_msb,
                           BitPlaneLsb* __restrict__ dst_lsb, int64_t n_blocks) {
    const int64_t idx = int64_t(blockIdx.x) * kSplitThreads + threadIdx.x;
    if (idx >= n_blocks) return;

    const Q80RawBlock* s = src + idx;
    BitPlaneMsb* dm = dst_msb + idx;
    dm->d = __ldg(&s->d);

    uint4 lsb_vec;
    uint32_t lsb_w[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t w0 = load_u32_align2(s->qs + 8 * p);
        const uint32_t w1 = load_u32_align2(s->qs + 8 * p + 4);
        const uint32_t hi0 = ((w0 >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
        const uint32_t hi1 = ((w1 >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
        store_u32_align2(dm->qs + 4 * p, hi0 | (hi1 << 4));
        const uint32_t lo0 = w0 & 0x0F0F0F0Fu;
        const uint32_t lo1 = w1 & 0x0F0F0F0Fu;
        lsb_w[p] = lo0 | (lo1 << 4);
    }
    lsb_vec.x = lsb_w[0];
    lsb_vec.y = lsb_w[1];
    lsb_vec.z = lsb_w[2];
    lsb_vec.w = lsb_w[3];
    reinterpret_cast<uint4*>(dst_lsb)[idx] = lsb_vec;
}

// 1 warp per output row, 4 warps per CTA (128 threads).
// Lanes (lane / 4) iterate 8 blocks at a time; (lane % 4) handles quarter p of each block (8 weights).
template <int NCOLS, bool CENTERED>
__global__ void __launch_bounds__(kWarp * kWarpsPerBlock, 2)
bitplane_msb_gemv_kernel(const BitPlaneMsb* __restrict__ msb, const Q81RawBlock* __restrict__ x_q8_1,
                         float* __restrict__ y, int nb, int n_out, int ncols) {
    const int warp = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int row = int(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= n_out) return;

    const int p = lane & 3;
    const int kb0 = lane >> 2;
    const BitPlaneMsb* w_row = msb + std::size_t(row) * nb;

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    for (int kbx = kb0; kbx < nb; kbx += 8) {
        const BitPlaneMsb* bw = w_row + kbx;
        const uint32_t packed = load_u32_align2(bw->qs + 4 * p);
        const int v0 = int(packed & 0x0F0F0F0Fu);
        const int v1 = int((packed >> 4) & 0x0F0F0F0Fu);
        const uint16_t d_bits = __ldg(&bw->d);
        const float d_w = __half2float(__ushort_as_half(d_bits));

#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols) {
                const Q81RawBlock* bx = x_q8_1 + std::size_t(c) * nb + kbx;
                const int* qx = reinterpret_cast<const int*>(bx->qs) + 2 * p;
                const int x0 = __ldg(qx);
                const int x1 = __ldg(qx + 1);
                const float d_x = __low2float(__ldg(&bx->ds));
                const int dot_u = DP4A(v0, x0, DP4A(v1, x1, 0));
                const int sum_q = DP4A(0x01010101, x0, DP4A(0x01010101, x1, 0));
                if constexpr (CENTERED) {
                    // 16 * (dot_u - 8 * sum_q) + 7.5 * sum_q = 16 * dot_u - 120.5 * sum_q
                    acc[c] += d_w * d_x * (16.0f * float(dot_u) - 120.5f * float(sum_q));
                } else {
                    const int dot_hi = 16 * (dot_u - 8 * sum_q);
                    acc[c] += d_w * d_x * float(dot_hi);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (c < ncols) {
            const float total = warp_sum(acc[c]);
            if (lane == 0) y[std::size_t(c) * n_out + row] = total;
        }
    }
}

// Batched LSB verify-add: streams 16 B/block BitPlaneLsb once across all `ncols` tokens via __ldcs.
template <int NCOLS, bool CENTERED>
__global__ void __launch_bounds__(kWarp * kWarpsPerBlock, 2)
bitplane_lsb_verify_add_kernel(const BitPlaneMsb* __restrict__ msb, const BitPlaneLsb* __restrict__ lsb,
                               const Q81RawBlock* __restrict__ x_q8_1, const float* y_msb,
                               float* y_out, int nb, int n_out, int ncols) {
    const int warp = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int row = int(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= n_out) return;

    const int p = lane & 3;
    const int kb0 = lane >> 2;
    const std::size_t row_off = std::size_t(row) * nb;
    const BitPlaneMsb* msb_row = msb + row_off;
    const BitPlaneLsb* lsb_row = lsb + row_off;

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    for (int kbx = kb0; kbx < nb; kbx += 8) {
        const uint32_t packed = __ldcs(reinterpret_cast<const uint32_t*>(lsb_row[kbx].qs) + p);
        const int lo0 = int(packed & 0x0F0F0F0Fu);
        const int lo1 = int((packed >> 4) & 0x0F0F0F0Fu);
        const uint16_t d_bits = __ldg(&msb_row[kbx].d);
        const float d_w = __half2float(__ushort_as_half(d_bits));

#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols) {
                const Q81RawBlock* bx = x_q8_1 + std::size_t(c) * nb + kbx;
                const int* qx = reinterpret_cast<const int*>(bx->qs) + 2 * p;
                const int x0 = __ldg(qx);
                const int x1 = __ldg(qx + 1);
                const float d_x = __low2float(__ldg(&bx->ds));
                const int dot_lo = DP4A(lo0, x0, DP4A(lo1, x1, 0));
                if constexpr (CENTERED) {
                    const int sum_q = DP4A(0x01010101, x0, DP4A(0x01010101, x1, 0));
                    acc[c] += d_w * d_x * (float(dot_lo) - 7.5f * float(sum_q));
                } else {
                    acc[c] += d_w * d_x * float(dot_lo);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (c < ncols) {
            const float delta = warp_sum(acc[c]);
            if (lane == 0) {
                const std::size_t idx = std::size_t(c) * n_out + row;
                y_out[idx] = y_msb[idx] + delta;
            }
        }
    }
}

void check_cuda_launch(const char* name) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        basalt::throw_runtime("%s: %s", name, cudaGetErrorString(err));
    }
}

void validate_alignment(const void* ptr, std::size_t align, const char* name, const char* arg) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & (align - 1)) != 0) {
        basalt::throw_invalid("%s: %s must be %zu-byte aligned", name, arg, align);
    }
}

void validate_gemv_args(int n_in, int n_out, int ncols, int max_ncols, const char* name) {
    if (n_in <= 0 || (n_in % 32) != 0) {
        basalt::throw_invalid("%s: n_in must be a positive multiple of 32", name);
    }
    if (n_out <= 0) {
        basalt::throw_invalid("%s: n_out must be positive", name);
    }
    if (ncols < 1 || ncols > max_ncols) {
        basalt::throw_invalid("%s: ncols out of supported range", name);
    }
}

template <bool CENTERED>
void launch_msb(const BitPlaneMsb* msb, const Q81RawBlock* x, float* y, int nb, int n_out, int ncols, cudaStream_t s) {
    const dim3 grid(unsigned((std::size_t(n_out) + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 threads(kWarp, kWarpsPerBlock);
    if (ncols == 1) {
        bitplane_msb_gemv_kernel<1, CENTERED><<<grid, threads, 0, s>>>(msb, x, y, nb, n_out, ncols);
    } else if (ncols == 2) {
        bitplane_msb_gemv_kernel<2, CENTERED><<<grid, threads, 0, s>>>(msb, x, y, nb, n_out, ncols);
    } else if (ncols <= 4) {
        bitplane_msb_gemv_kernel<4, CENTERED><<<grid, threads, 0, s>>>(msb, x, y, nb, n_out, ncols);
    } else {
        bitplane_msb_gemv_kernel<8, CENTERED><<<grid, threads, 0, s>>>(msb, x, y, nb, n_out, ncols);
    }
}

template <bool CENTERED>
void launch_lsb(const BitPlaneMsb* msb, const BitPlaneLsb* lsb, const Q81RawBlock* x, const float* y_msb, float* y_out,
                int nb, int n_out, int ncols, cudaStream_t s) {
    const dim3 grid(unsigned((std::size_t(n_out) + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 threads(kWarp, kWarpsPerBlock);
    if (ncols == 1) {
        bitplane_lsb_verify_add_kernel<1, CENTERED><<<grid, threads, 0, s>>>(msb, lsb, x, y_msb, y_out, nb, n_out, ncols);
    } else if (ncols == 2) {
        bitplane_lsb_verify_add_kernel<2, CENTERED><<<grid, threads, 0, s>>>(msb, lsb, x, y_msb, y_out, nb, n_out, ncols);
    } else if (ncols <= 4) {
        bitplane_lsb_verify_add_kernel<4, CENTERED><<<grid, threads, 0, s>>>(msb, lsb, x, y_msb, y_out, nb, n_out, ncols);
    } else if (ncols <= 8) {
        bitplane_lsb_verify_add_kernel<8, CENTERED><<<grid, threads, 0, s>>>(msb, lsb, x, y_msb, y_out, nb, n_out, ncols);
    } else if (ncols <= 16) {
        bitplane_lsb_verify_add_kernel<16, CENTERED><<<grid, threads, 0, s>>>(msb, lsb, x, y_msb, y_out, nb, n_out, ncols);
    } else {
        bitplane_lsb_verify_add_kernel<32, CENTERED><<<grid, threads, 0, s>>>(msb, lsb, x, y_msb, y_out, nb, n_out, ncols);
    }
}

}  // namespace

void bitplane_split_q8_0(const void* src_q8_0, BitPlaneMsb* dst_msb, BitPlaneLsb* dst_lsb, int64_t n_blocks,
                         void* stream) {
    if (n_blocks < 0) basalt::throw_invalid("bitplane_split_q8_0: n_blocks must be non-negative");
    if (n_blocks == 0) return;
    if (!src_q8_0 || !dst_msb || !dst_lsb) basalt::throw_invalid("bitplane_split_q8_0: null pointer");
    validate_alignment(src_q8_0, 2, "bitplane_split_q8_0", "src_q8_0");
    validate_alignment(dst_msb, 2, "bitplane_split_q8_0", "dst_msb");
    validate_alignment(dst_lsb, 16, "bitplane_split_q8_0", "dst_lsb");
    const unsigned grid = unsigned((n_blocks + kSplitThreads - 1) / kSplitThreads);
    bitplane_split_q8_0_kernel<<<grid, kSplitThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Q80RawBlock*>(src_q8_0), dst_msb, dst_lsb, n_blocks);
    check_cuda_launch("bitplane_split_q8_0");
}

void bitplane_msb_gemv(const BitPlaneMsb* msb, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                       void* stream, BitPlaneMode mode) {
    validate_gemv_args(n_in, n_out, ncols, 8, "bitplane_msb_gemv");
    if (!msb || !x_q8_1 || !y) basalt::throw_invalid("bitplane_msb_gemv: null pointer");
    validate_alignment(msb, 2, "bitplane_msb_gemv", "msb");
    validate_alignment(x_q8_1, 4, "bitplane_msb_gemv", "x_q8_1");
    const int nb = n_in / 32;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* x = static_cast<const Q81RawBlock*>(x_q8_1);
    if (mode == BitPlaneMode::Centered) {
        launch_msb<true>(msb, x, y, nb, n_out, ncols, s);
    } else {
        launch_msb<false>(msb, x, y, nb, n_out, ncols, s);
    }
    check_cuda_launch("bitplane_msb_gemv");
}

void bitplane_lsb_verify_add(const BitPlaneMsb* msb, const BitPlaneLsb* lsb, const void* x_q8_1, const float* y_msb,
                             float* y_out, int n_in, int n_out, int ncols, void* stream, BitPlaneMode mode) {
    validate_gemv_args(n_in, n_out, ncols, 32, "bitplane_lsb_verify_add");
    if (!msb || !lsb || !x_q8_1 || !y_msb || !y_out) basalt::throw_invalid("bitplane_lsb_verify_add: null pointer");
    validate_alignment(msb, 2, "bitplane_lsb_verify_add", "msb");
    validate_alignment(lsb, 16, "bitplane_lsb_verify_add", "lsb");
    validate_alignment(x_q8_1, 4, "bitplane_lsb_verify_add", "x_q8_1");
    const int nb = n_in / 32;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* x = static_cast<const Q81RawBlock*>(x_q8_1);
    if (mode == BitPlaneMode::Centered) {
        launch_lsb<true>(msb, lsb, x, y_msb, y_out, nb, n_out, ncols, s);
    } else {
        launch_lsb<false>(msb, lsb, x, y_msb, y_out, nb, n_out, ncols, s);
    }
    check_cuda_launch("bitplane_lsb_verify_add");
}

}  // namespace basalt::kernels

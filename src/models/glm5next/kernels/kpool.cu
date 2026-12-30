// src/models/glm5next/kernels/kpool.cu - see kpool.hpp: the DSA indexer's key pooling.
#include "models/glm5next/kernels/kpool.hpp"
#include "models/glm5next/kernels/kv_quant.cuh"

#include <cuda_runtime.h>

namespace basalt::models::glm5next {
namespace {

__device__ __forceinline__ float kpool_channel_value(const float* __restrict__ key, const float* __restrict__ gate,
                                                     const float* __restrict__ ape, int pool, int d, int kpool,
                                                     int head_dim) {
    const size_t base = (size_t) pool * kpool * head_dim + d;
    const float* krow = key + base;
    const float* grow = gate + base;

    float m = -3.402823466e+38f;  // -FLT_MAX
    for (int s = 0; s < kpool; ++s) {
        const float sc = grow[(size_t) s * head_dim] + ape[(size_t) s * head_dim + d];
        m = fmaxf(m, sc);
    }
    float den = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < kpool; ++s) {
        const float sc = grow[(size_t) s * head_dim] + ape[(size_t) s * head_dim + d];
        const float e = expf(sc - m);
        den += e;
        acc = fmaf(e, krow[(size_t) s * head_dim], acc);
    }
    return acc / den;
}

__global__ void kpool_compress_kernel(const float* __restrict__ key, const float* __restrict__ gate,
                                      const float* __restrict__ ape, float* __restrict__ out, int n_pools, int kpool,
                                      int head_dim) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_pools * head_dim;
    if (gid >= total) return;
    const int pool = gid / head_dim;
    const int d = gid - pool * head_dim;
    out[(size_t) pool * head_dim + d] = kpool_channel_value(key, gate, ape, pool, d, kpool, head_dim);
}

// One block per pool, full warps covering `head_dim` (consecutive channels on consecutive warp lanes).
template <KvFormat Fmt>
__global__ void kpool_compress_quant_kernel(const float* __restrict__ key, const float* __restrict__ gate,
                                            const float* __restrict__ ape, uint8_t* __restrict__ out,
                                            int64_t pool_offset, int kpool, int head_dim, size_t row_bytes) {
    const int pool = blockIdx.x;
    const int d = threadIdx.x;
    const float val = d < head_dim ? kpool_channel_value(key, gate, ape, pool, d, kpool, head_dim) : 0.0f;
    uint8_t* row = out + (size_t) (pool_offset + pool) * row_bytes;
    if constexpr (Fmt == KvFormat::Fp8) {
        kvq::put_fp8(val, d, head_dim, row);
    } else if constexpr (Fmt == KvFormat::Fp8Idx4) {
        kvq::put_fp4(val, d, head_dim, row);
    }
}

// Pool j of the window: its kpool rows, the ones before the window from the pending slots, the rest from the window.
__global__ void kpool_stage_kernel(const float* __restrict__ key, const float* __restrict__ gate,
                                   const float* __restrict__ pend, size_t pend_rows, float* __restrict__ stage_k,
                                   float* __restrict__ stage_g, long long first, long long pos, int n_new, int kpool,
                                   int head_dim) {
    const long long gid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (long long) n_new * kpool * head_dim) return;
    const int d = (int) (gid % head_dim);
    const int r = (int) ((gid / head_dim) % kpool);
    const int j = (int) (gid / ((long long) head_dim * kpool));
    const long long q = first + (long long) j * kpool - (kpool - 1) + r;
    const size_t at = (size_t) gid;
    if (q >= pos) {
        stage_k[at] = key[(size_t) (q - pos) * head_dim + d];
        stage_g[at] = gate[(size_t) (q - pos) * head_dim + d];
    } else {
        const int slot = (int) (q % kpool);
        stage_k[at] = pend[(size_t) slot * head_dim + d];
        stage_g[at] = pend[(pend_rows + slot) * head_dim + d];
    }
}

// Pending slot s: the window's last token in it, if the window has one.
__global__ void kpool_pend_kernel(const float* __restrict__ key, const float* __restrict__ gate, float* __restrict__ pend,
                                  size_t pend_rows, long long pos, int T, int kpool, int head_dim) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (kpool - 1) * head_dim) return;
    const int s = gid / head_dim, d = gid % head_dim;
    const long long last = pos + T - 1;
    const long long g = last - (((last % kpool) - s + kpool) % kpool);
    if (g < pos) return;
    pend[(size_t) s * head_dim + d] = key[(size_t) (g - pos) * head_dim + d];
    pend[(pend_rows + s) * head_dim + d] = gate[(size_t) (g - pos) * head_dim + d];
}

}  // namespace

void kpool_stage(const float* key, const float* gate, float* pend, size_t pend_rows, float* stage_k, float* stage_g,
                 long long pos, int T, int kpool, int head_dim, cudaStream_t stream) {
    if (T <= 0 || kpool <= 0 || head_dim <= 0) return;
    const long long r = (pos + 1) % kpool;
    const long long first = pos + (r == 0 ? 0 : kpool - r);
    const int n_new = (int) ((pos + T) / kpool - pos / kpool);
    const int block = 256;
    if (n_new > 0) {
        const long long total = (long long) n_new * kpool * head_dim;
        kpool_stage_kernel<<<(unsigned) ((total + block - 1) / block), block, 0, stream>>>(
            key, gate, pend, pend_rows, stage_k, stage_g, first, pos, n_new, kpool, head_dim);
    }
    if (kpool > 1) {
        const int total = (kpool - 1) * head_dim;
        kpool_pend_kernel<<<(total + block - 1) / block, block, 0, stream>>>(key, gate, pend, pend_rows, pos, T, kpool,
                                                                            head_dim);
    }
}

void kpool_compress(const float* key, const float* gate, const float* ape, float* out, int n_pools, int kpool,
                    int head_dim, cudaStream_t stream) {
    if (n_pools <= 0 || kpool <= 0 || kpool > kPoolMax || head_dim <= 0) return;
    const int total = n_pools * head_dim;
    const int block = 256;
    kpool_compress_kernel<<<(total + block - 1) / block, block, 0, stream>>>(key, gate, ape, out, n_pools, kpool,
                                                                              head_dim);
}

void kpool_compress_kv(const float* key, const float* gate, const float* ape, uint8_t* out, int64_t pool_offset,
                       int n_pools, int kpool, int head_dim, KvFormat fmt, cudaStream_t stream) {
    if (n_pools <= 0 || kpool <= 0 || kpool > kPoolMax || head_dim <= 0) return;
    if (fmt == KvFormat::F32) {
        kpool_compress(key, gate, ape, reinterpret_cast<float*>(out) + (size_t) pool_offset * head_dim, n_pools, kpool,
                       head_dim, stream);
        return;
    }
    const size_t rb = idx_row_bytes(head_dim, fmt);
    const int threads = ((head_dim + 31) / 32) * 32;
    if (fmt == KvFormat::Fp8) {
        kpool_compress_quant_kernel<KvFormat::Fp8><<<n_pools, threads, 0, stream>>>(
            key, gate, ape, out, pool_offset, kpool, head_dim, rb);
    } else {
        kpool_compress_quant_kernel<KvFormat::Fp8Idx4><<<n_pools, threads, 0, stream>>>(
            key, gate, ape, out, pool_offset, kpool, head_dim, rb);
    }
}

}  // namespace basalt::models::glm5next

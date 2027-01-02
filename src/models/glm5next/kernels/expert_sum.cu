// src/models/glm5next/kernels/expert_sum.cu - see expert_sum.hpp.
//
// One block of the model's width per token of the window: a thread owns one channel of one token's row and walks the
// token's K expert rows in order, so the sum comes out in the same order as the host reference the port was checked
// against. The rows arrive as pointers because they are made in three different places; every load is issued before
// any of them is used, which is what keeps the mapped host rows off the critical path.
#include "models/glm5next/kernels/expert_sum.hpp"

#include <cuda_runtime.h>

#include <cstring>

namespace basalt::models::glm5next {
namespace {

__global__ void k_weighted_sum_block(RowPtrs r, const float* __restrict__ w, int n_tokens, int K, int n,
                                     float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[kMaxExpertsPerToken];
#pragma unroll
    for (int k = 0; k < kMaxExpertsPerToken; ++k) v[k] = k < K ? r.p[t * K + k][i] : 0.f;   // all loads in flight first
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxExpertsPerToken; ++k)
        if (k < K) s += w[(size_t) t * K + k] * v[k];
    out[(size_t) t * n + i] = s;
}

__global__ void k_weighted_sum_map(const float* __restrict__ rows, const int32_t* __restrict__ map,
                                   const float* __restrict__ w, int K, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[kMaxExpertsPerToken];
#pragma unroll
    for (int k = 0; k < kMaxExpertsPerToken; ++k) {
        const int32_t r = k < K ? map[(size_t) t * K + k] : -1;
        v[k] = r >= 0 ? rows[(size_t) r * n + i] : 0.f;
    }
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxExpertsPerToken; ++k)
        if (k < K && map[(size_t) t * K + k] >= 0) s += w[(size_t) t * K + k] * v[k];
    out[(size_t) t * n + i] = s;
}

constexpr int kPutThreads = 256;
struct PutWords {
    int w[kPlanWords];
};

__global__ void k_put_words(const PutWords s, int* __restrict__ dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = s.w[i];
}

__global__ void k_scatter_weighted_add_v4(const float4* __restrict__ src, const int32_t* __restrict__ tok,
                                          const float* __restrict__ w, int n_rows, int n4, float4* __restrict__ dst) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows || i >= n4) return;
    const int32_t t = tok[r];
    if (t < 0) return;
    const float scale = w[r];
    const float4 s = src[(size_t) r * n4 + i];
    float4 d = dst[(size_t) t * n4 + i];
    d.x += scale * s.x;
    d.y += scale * s.y;
    d.z += scale * s.z;
    d.w += scale * s.w;
    dst[(size_t) t * n4 + i] = d;
}

__global__ void k_scatter_weighted_add(const float* __restrict__ src, const int32_t* __restrict__ tok,
                                       const float* __restrict__ w, int n_rows, int n, float* __restrict__ dst) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows || i >= n) return;
    const int32_t t = tok[r];
    if (t < 0) return;
    dst[(size_t) t * n + i] += w[r] * src[(size_t) r * n + i];
}

}  // namespace

void weighted_sum_block(const RowPtrs& rows, const float* w, int n_tokens, int K, int n, float* out,
                        cudaStream_t stream) {
    k_weighted_sum_block<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tokens), 256, 0, stream>>>(
        rows, w, n_tokens, K, n, out);
}

void weighted_sum_map(const float* rows, const int32_t* map, const float* w, int n_tokens, int K, int n, float* out,
                      cudaStream_t stream) {
    if (n_tokens <= 0) return;
    k_weighted_sum_map<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tokens), 256, 0, stream>>>(rows, map, w, K, n,
                                                                                                    out);
}

void scatter_weighted_add(const float* src, const int32_t* tok, const float* w, int n_rows, int n, float* dst,
                          cudaStream_t stream) {
    if (n_rows <= 0 || n <= 0) return;
    if ((n & 3) == 0) {
        const int n4 = n >> 2;
        k_scatter_weighted_add_v4<<<dim3((unsigned) ((n4 + 255) / 256), (unsigned) n_rows), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(src), tok, w, n_rows, n4, reinterpret_cast<float4*>(dst));
    } else {
        k_scatter_weighted_add<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_rows), 256, 0, stream>>>(
            src, tok, w, n_rows, n, dst);
    }
}

void put_words(const void* src, void* dst, int n_words, cudaStream_t stream) {
    PutWords s;
    std::memcpy(s.w, src, (size_t) n_words * 4);
    k_put_words<<<1, kPutThreads, 0, stream>>>(s, (int*) dst, n_words);
}

}  // namespace basalt::models::glm5next

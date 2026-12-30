// src/models/glm5next/kernels/idx_score.cu - see idx_score.hpp: the DSA indexer's pool scores.
#include "models/glm5next/kernels/idx_score.hpp"
#include "models/glm5next/kernels/kv_quant.cuh"

#include "basalt/kernels/mqa_chunk.cuh"

#include <cuda_runtime.h>

namespace basalt::models::glm5next {
namespace {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

template <KvFormat Fmt>
__device__ __forceinline__ float4 load_pooled4_128(const uint8_t* prow, int lane) {
    if constexpr (Fmt == KvFormat::F32) {
        return reinterpret_cast<const float4*>(prow)[lane];
    } else if constexpr (Fmt == KvFormat::Fp8) {
        // 128 E4M3 codes + 4 UE8M0 scales (1 per 32 values): lane owns values 4*lane .. 4*lane+3 -> block (lane >> 3)
        const uint32_t codes = reinterpret_cast<const uint32_t*>(prow)[lane];
        const uint32_t sc = (uint32_t) prow[128 + (lane >> 3)];
        float k[4];
        kvq::fp8_values<4>(codes, sc, k);
        return make_float4(k[0], k[1], k[2], k[3]);
    } else {
        // Fp8Idx4: 64 packed E2M1 bytes + 8 E4M3 scales (1 per 16 values): lane owns 4 nibbles -> block (lane >> 2)
        const uint32_t codes = (uint32_t) reinterpret_cast<const uint16_t*>(prow)[lane];
        const uint32_t sc = (uint32_t) prow[64 + (lane >> 2)];
        float k[4];
        kvq::fp4_values<4>(codes, sc, k);
        return make_float4(k[0], k[1], k[2], k[3]);
    }
}

template <KvFormat Fmt>
__device__ __forceinline__ float load_pooled1(const uint8_t* prow, int d, int head_dim) {
    if constexpr (Fmt == KvFormat::F32) {
        return reinterpret_cast<const float*>(prow)[d];
    } else if constexpr (Fmt == KvFormat::Fp8) {
        return kvq::e4m3_value((uint32_t) prow[d]) * kvq::ue8m0_value((uint32_t) prow[head_dim + (d >> 5)]);
    } else {
        const uint32_t b = (uint32_t) prow[d >> 1];
        const uint32_t nib = (d & 1) ? (b >> 4) : (b & 0xfu);
        return kvq::e2m1_value14(nib) * 16384.0f * kvq::e4m3_value((uint32_t) prow[(head_dim >> 1) + (d >> 4)]);
    }
}

template <KvFormat Fmt>
__global__ void __launch_bounds__(kThreads)
idx_score_kernel(const float* __restrict__ iq, const float* __restrict__ w, const uint8_t* __restrict__ pooled,
                 const int32_t* __restrict__ pos, float* __restrict__ scores, int n_pool, int n_head, int head_dim,
                 int pool, float w_scale, size_t row_bytes) {
    extern __shared__ float smem[];
    float* q = smem;                          // [n_head][head_dim]
    float* ww = smem + n_head * head_dim;     // [n_head]
    float* heads = ww + n_head;               // [kWarps][32]: a pool's head dots, by warp
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < n_head * head_dim; i += kThreads) q[i] = iq[(size_t) t * n_head * head_dim + i];
    if (threadIdx.x < n_head) ww[threadIdx.x] = w[(size_t) t * n_head + threadIdx.x] * w_scale;
    __syncthreads();

    const int nv = (int) ((pos[t] + 1) / pool);  // pools a token at pos[t] can see
    float* out = scores + (size_t) t * n_pool;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int p = blockIdx.y * kWarps + warp; p < n_pool; p += gridDim.y * kWarps) {
        if (p >= nv) {
            if (lane == 0) out[p] = -INFINITY;
            continue;
        }
        const uint8_t* prow = pooled + (size_t) p * row_bytes;
        float s = 0.0f;
        if (head_dim == 128 && n_head == 32) {
            const float4 pv = load_pooled4_128<Fmt>(prow, lane);
            float v[32];
#pragma unroll
            for (int h = 0; h < 32; ++h) {
                const float4 qv = reinterpret_cast<const float4*>(q + h * 128)[lane];
                v[h] = qv.x * pv.x + qv.y * pv.y + qv.z * pv.z + qv.w * pv.w;
            }
            namespace mqa = basalt::kernels::mqa;
            mqa::halve_heads<16>(v, lane, 16);
            mqa::halve_heads<8>(v, lane, 8);
            mqa::halve_heads<4>(v, lane, 4);
            mqa::halve_heads<2>(v, lane, 2);
            mqa::halve_heads<1>(v, lane, 1);
            float* hs = heads + warp * 32;
            __syncwarp();
            hs[lane] = v[0];
            __syncwarp();
            if (lane == 0)
                for (int h = 0; h < 32; ++h) {
                    const float acc = hs[h];
                    s += fmaxf(acc, 0.0f) * ww[h];
                }
        } else if (head_dim == 128) {
            const float4 pv = load_pooled4_128<Fmt>(prow, lane);
            for (int h = 0; h < n_head; ++h) {
                const float4 qv = reinterpret_cast<const float4*>(q + h * 128)[lane];
                const float acc = warp_sum(qv.x * pv.x + qv.y * pv.y + qv.z * pv.z + qv.w * pv.w);
                if (lane == 0) s += fmaxf(acc, 0.0f) * ww[h];
            }
        } else {
            for (int h = 0; h < n_head; ++h) {
                const float* qrow = q + h * head_dim;
                float acc = 0.0f;
                for (int d = lane; d < head_dim; d += 32) acc += qrow[d] * load_pooled1<Fmt>(prow, d, head_dim);
                acc = warp_sum(acc);
                if (lane == 0) s += fmaxf(acc, 0.0f) * ww[h];
            }
        }
        if (lane == 0) out[p] = s;
    }
}

}  // namespace

void idx_score(const float* iq, const float* w, const uint8_t* pooled, const int32_t* pos, float* scores, int n_tokens,
               int n_pool, int n_head, int head_dim, int pool, float w_scale, KvFormat fmt, cudaStream_t stream) {
    if (n_tokens <= 0 || n_pool <= 0 || n_head <= 0 || head_dim <= 0 || pool <= 0) return;
    constexpr int kBlocks = 2048;
    const int row_groups = (n_pool + kWarps - 1) / kWarps;
    const int want = (kBlocks + n_tokens - 1) / n_tokens;
    const int gy = row_groups < want ? row_groups : want < 65535 ? want : 65535;
    const size_t smem = (size_t) (n_head * head_dim + n_head + kWarps * 32) * sizeof(float);
    const dim3 grid(n_tokens, gy);
    const size_t rb = idx_row_bytes(head_dim, fmt);
    if (fmt == KvFormat::F32) {
        idx_score_kernel<KvFormat::F32><<<grid, kThreads, smem, stream>>>(iq, w, pooled, pos, scores, n_pool, n_head,
                                                                          head_dim, pool, w_scale, rb);
    } else if (fmt == KvFormat::Fp8) {
        idx_score_kernel<KvFormat::Fp8><<<grid, kThreads, smem, stream>>>(iq, w, pooled, pos, scores, n_pool, n_head,
                                                                          head_dim, pool, w_scale, rb);
    } else {
        idx_score_kernel<KvFormat::Fp8Idx4><<<grid, kThreads, smem, stream>>>(iq, w, pooled, pos, scores, n_pool,
                                                                              n_head, head_dim, pool, w_scale, rb);
    }
}

}  // namespace basalt::models::glm5next

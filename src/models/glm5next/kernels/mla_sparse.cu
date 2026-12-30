// src/models/glm5next/kernels/mla_sparse.cu - see mla_sparse.hpp: nope sparse-MQA attention.
#include "models/glm5next/kernels/mla_sparse.hpp"
#include "models/glm5next/kernels/kv_quant.cuh"

#include "basalt/kernels/mqa_chunk.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::glm5next {
namespace {

namespace mqa = basalt::kernels::mqa;

// The fp32 latent row: 512 contiguous floats, key == value, no rope half, no scales.
struct RowF32 {
    using Raw4 = float4;
    using Raw2 = float2;
    using Scales = mqa::NoScales;
    static constexpr int kRowBytes = mqa::kLatent * 4;
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const float4*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const float2*>(r)[i]; }
    static __device__ __forceinline__ void cvt4(const float4& v, float k[4]) { k[0] = v.x; k[1] = v.y; k[2] = v.z; k[3] = v.w; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales&, int, float k[4]) { cvt4(v, k); }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) { k[0] = v.x; k[1] = v.y; }
};

// Block-scaled FP8 latent row: 512 E4M3 codes + 16 UE8M0 power-of-two scales (one per 32 values) = 528 bytes.
struct RowFp8 {
    using Raw4 = uint32_t;
    using Raw2 = uint32_t;   // low 16 bits: 2 E4M3 codes; bits 16..23: UE8M0 scale byte
    struct Scales {
        uint32_t s[4];
    };
    static constexpr int kRowBytes = mqa::kLatent + mqa::kLatent / 32;  // 528 bytes (16-byte aligned)
    static __device__ __forceinline__ Scales scales(const uint8_t* r) {
        const int lane = threadIdx.x & 31;
        // mqa::score_keys loads 4*(lane + 32*j) .. +3; group of 32 is (lane >> 3) + 4*j.
        const int g0 = lane >> 3;
        Scales sc;
        sc.s[0] = r[mqa::kLatent + g0];
        sc.s[1] = r[mqa::kLatent + g0 + 4];
        sc.s[2] = r[mqa::kLatent + g0 + 8];
        sc.s[3] = r[mqa::kLatent + g0 + 12];
        return sc;
    }
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) {
        return reinterpret_cast<const uint32_t*>(r)[i];
    }
    static __device__ __forceinline__ void cvt4(Raw4 v, const Scales& sc, int j, float k[4]) {
        kvq::fp8_values<4>(v, sc.s[j], k);
    }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) {
        // mqa::pv_rows passes i = threadIdx.x in [0..255] for values 2*i, 2*i+1; group of 32 is i >> 4.
        const uint32_t codes = (uint32_t) reinterpret_cast<const uint16_t*>(r)[i];
        const uint32_t scale = (uint32_t) r[mqa::kLatent + (i >> 4)];
        return codes | (scale << 16);
    }
    static __device__ __forceinline__ void cvt2(Raw2 v, float k[2]) {
        kvq::fp8_values<2>(v & 0xffffu, v >> 16, k);
    }
};

__global__ void mla_store_fp8_kernel(const float* __restrict__ src, uint8_t* __restrict__ dst, int64_t first_pos,
                                     int kv_lora, size_t row_bytes) {
    const int t = blockIdx.x;
    const int c = threadIdx.x;
    const float v = c < kv_lora ? src[(size_t) t * kv_lora + c] : 0.0f;
    uint8_t* row = dst + (size_t) (first_pos + t) * row_bytes;
    kvq::put_fp8(v, c, kv_lora, row);
}

// One block per (chunk of cells, group of HB heads, token). All chunks gather from the one latent cache by ids.
template <class RowT, int kHeadsPerBlock>
__global__ void __launch_bounds__(mqa::kThreads) mla_partial_kernel(const float* __restrict__ q_abs,
                                                                    const uint8_t* __restrict__ latent,
                                                                    const int32_t* __restrict__ ids,
                                                                    const int32_t* __restrict__ cache_len, float scale,
                                                                    int n_head, int n_sel, int n_chunks, float* o_part,
                                                                    float* ml) {
    const int slot = blockIdx.x;
    const int c = slot;
    const int head0 = blockIdx.y * kHeadsPerBlock;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;

    __shared__ float4 qs[kHeadsPerBlock * mqa::kLatent / 4];
    __shared__ float sc[kHeadsPerBlock][mqa::kChunk];
    __shared__ int rowid[mqa::kChunk];

    int r = -1;
    if (tid < mqa::kChunk) {
        const int j = c * mqa::kChunk + tid;
        if (j < n_sel) {
            const int id = ids[(size_t) t * n_sel + j];
            if (id >= 0 && id < cache_len[t]) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < mqa::kChunk && r >= 0);
    float* mlp0 = ml + (((size_t) t * n_head + head0) * n_chunks + slot) * 2;
    if (!any) {
        if (tid < kHeadsPerBlock) {
            float* m = mlp0 + (size_t) tid * n_chunks * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }

    const float4* qg = reinterpret_cast<const float4*>(q_abs + ((size_t) t * n_head + head0) * mqa::kLatent);
    for (int i = tid; i < kHeadsPerBlock * mqa::kLatent / 4; i += mqa::kThreads) qs[i] = qg[i];
    __syncthreads();

    float* o0 = o_part + (((size_t) t * n_head + head0) * n_chunks + slot) * mqa::kLatent;
    mqa::chunk<RowT, RowT, kHeadsPerBlock, 0>(false, latent, scale, qs, sc, rowid, mlp0,
                                              (size_t) n_chunks * 2, o0, (size_t) n_chunks * mqa::kLatent);
}

// Merge one head's chunks into its weighted latent (no sink, no rope). Thread tid takes latent values 2*tid, 2*tid+1.
__global__ void __launch_bounds__(mqa::kLatent / 2) mla_merge_kernel(const float* __restrict__ o_part,
                                                                     const float* __restrict__ ml, int n_chunks,
                                                                     int n_head, float* __restrict__ out) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t head = (size_t) t * n_head + h;
    const float* mlp = ml + head * n_chunks * 2;
    const float* op = o_part + head * n_chunks * mqa::kLatent;

    float M = -INFINITY;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, mlp[2 * c]);
    float denom = 0.f, acc0 = 0.f, acc1 = 0.f;
    for (int c = 0; c < n_chunks; ++c) {
        const float m = mlp[2 * c];
        if (m == -INFINITY) continue;
        const float e = expf(m - M);
        denom = fmaf(mlp[2 * c + 1], e, denom);
        const float2 v = *reinterpret_cast<const float2*>(op + (size_t) c * mqa::kLatent + 2 * tid);
        acc0 = fmaf(v.x, e, acc0);
        acc1 = fmaf(v.y, e, acc1);
    }
    const float inv = denom > 0.f ? 1.0f / denom : 0.f;
    reinterpret_cast<float2*>(out + head * mqa::kLatent)[tid] = make_float2(acc0 * inv, acc1 * inv);
}

}  // namespace

void mla_store_latent(const float* src, uint8_t* dst, int64_t first_pos, int n_tokens, int kv_lora, KvFormat fmt,
                      cudaStream_t stream) {
    if (n_tokens <= 0 || kv_lora <= 0) return;
    const size_t rb = mla_row_bytes(kv_lora, fmt);
    if (fmt == KvFormat::F32) {
        cudaMemcpyAsync(dst + (size_t) first_pos * rb, src, (size_t) n_tokens * rb, cudaMemcpyDeviceToDevice, stream);
        return;
    }
    const int threads = ((kv_lora + 31) / 32) * 32;
    mla_store_fp8_kernel<<<n_tokens, threads, 0, stream>>>(src, dst, first_pos, kv_lora, rb);
}

size_t mla_sparse_workspace_floats(int n_tokens, int n_head, int n_sel) {
    const size_t n_chunks = (size_t) (n_sel + mqa::kChunk - 1) / mqa::kChunk;
    return (size_t) n_tokens * n_head * n_chunks * (mqa::kLatent + 2);
}

void mla_sparse(const float* q_abs, const uint8_t* latent, const int32_t* ids, const int32_t* cache_len, float* out,
                float scale, int n_tokens, int n_head, int n_sel, float* workspace, KvFormat fmt, cudaStream_t stream) {
    if (n_tokens <= 0 || n_head <= 0 || n_sel <= 0 || n_head % 8 != 0) return;
    const int n_chunks = (n_sel + mqa::kChunk - 1) / mqa::kChunk;
    float* o_part = workspace;
    float* ml = workspace + (size_t) n_tokens * n_head * n_chunks * mqa::kLatent;
    if (fmt == KvFormat::F32) {
        if (n_head % 16 == 0)
            mla_partial_kernel<RowF32, 16><<<dim3(n_chunks, n_head / 16, n_tokens), mqa::kThreads, 0, stream>>>(
                q_abs, latent, ids, cache_len, scale, n_head, n_sel, n_chunks, o_part, ml);
        else
            mla_partial_kernel<RowF32, 8><<<dim3(n_chunks, n_head / 8, n_tokens), mqa::kThreads, 0, stream>>>(
                q_abs, latent, ids, cache_len, scale, n_head, n_sel, n_chunks, o_part, ml);
    } else {
        if (n_head % 16 == 0)
            mla_partial_kernel<RowFp8, 16><<<dim3(n_chunks, n_head / 16, n_tokens), mqa::kThreads, 0, stream>>>(
                q_abs, latent, ids, cache_len, scale, n_head, n_sel, n_chunks, o_part, ml);
        else
            mla_partial_kernel<RowFp8, 8><<<dim3(n_chunks, n_head / 8, n_tokens), mqa::kThreads, 0, stream>>>(
                q_abs, latent, ids, cache_len, scale, n_head, n_sel, n_chunks, o_part, ml);
    }
    mla_merge_kernel<<<dim3(n_head, n_tokens), mqa::kLatent / 2, 0, stream>>>(o_part, ml, n_chunks, n_head, out);
}

}  // namespace basalt::models::glm5next

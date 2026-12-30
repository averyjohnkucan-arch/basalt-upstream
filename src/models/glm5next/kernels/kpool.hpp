// src/models/glm5next/kernels/kpool.hpp - see kpool.cu: the DSA indexer's key pooling (kpool).
#pragma once

#include "models/glm5next/cache.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::glm5next {

constexpr int kPoolMax = 8;

/// FP32 key pooling into `out` `[n_pools][head_dim]` (kept for existing callers and parity tests).
void kpool_compress(const float* key, const float* gate, const float* ape, float* out, int n_pools, int kpool,
                    int head_dim, cudaStream_t stream);

/// Fused key pooling + quantization directly into `out` at pool offset `pool_offset` in format `fmt`:
///   - `KvFormat::F32`: FP32 rows
///   - `KvFormat::Fp8`: block-scaled FP8 (E4M3 + UE8M0/32)
///   - `KvFormat::Fp8Idx4`: block-scaled NVFP4 (E2M1 + E4M3/16)
void kpool_compress_kv(const float* key, const float* gate, const float* ape, uint8_t* out, int64_t pool_offset,
                       int n_pools, int kpool, int head_dim, KvFormat fmt, cudaStream_t stream);

void kpool_stage(const float* key, const float* gate, float* pend, size_t pend_rows, float* stage_k, float* stage_g,
                 long long pos, int T, int kpool, int head_dim, cudaStream_t stream);

}  // namespace basalt::models::glm5next

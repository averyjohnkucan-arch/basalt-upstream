// src/models/glm5next/kernels/idx_score.hpp - see idx_score.cu: the DSA indexer's pool scores.
#pragma once

#include "models/glm5next/cache.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::glm5next {

/// Scores pooled indexer keys stored in format `fmt` (`F32`, block-scaled `Fp8`, or block-scaled NVFP4 `Fp8Idx4`).
void idx_score(const float* iq, const float* w, const uint8_t* pooled, const int32_t* pos, float* scores, int n_tokens,
               int n_pool, int n_head, int head_dim, int pool, float w_scale, KvFormat fmt, cudaStream_t stream);

/// FP32 convenience overload (kept for existing callers and parity tests).
inline void idx_score(const float* iq, const float* w, const float* pooled, const int32_t* pos, float* scores,
                      int n_tokens, int n_pool, int n_head, int head_dim, int pool, float w_scale,
                      cudaStream_t stream) {
    idx_score(iq, w, reinterpret_cast<const uint8_t*>(pooled), pos, scores, n_tokens, n_pool, n_head, head_dim, pool,
              w_scale, KvFormat::F32, stream);
}

}  // namespace basalt::models::glm5next

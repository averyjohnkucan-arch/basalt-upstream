// src/models/glm5next/kernels/mla_sparse.hpp - see mla_sparse.cu: the nope sparse-MQA attention core of GLM-5.3-Flash.
#pragma once

#include "models/glm5next/cache.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::glm5next {

/// Stores `n_tokens` normed FP32 latent rows `[n_tokens][kv_lora]` into the latent cache starting at `first_pos`,
/// converting to block-scaled FP8 (E4M3 + UE8M0/32) when `fmt != KvFormat::F32`.
void mla_store_latent(const float* src, uint8_t* dst, int64_t first_pos, int n_tokens, int kv_lora, KvFormat fmt,
                      cudaStream_t stream);

/// Sparse MQA attention over `latent` rows stored in format `fmt` (`F32` or block-scaled `Fp8`).
void mla_sparse(const float* q_abs, const uint8_t* latent, const int32_t* ids, const int32_t* cache_len, float* out,
                float scale, int n_tokens, int n_head, int n_sel, float* workspace, KvFormat fmt, cudaStream_t stream);

/// FP32 convenience overload (kept for existing callers and parity tests).
inline void mla_sparse(const float* q_abs, const float* latent, const int32_t* ids, const int32_t* cache_len,
                       float* out, float scale, int n_tokens, int n_head, int n_sel, float* workspace,
                       cudaStream_t stream) {
    mla_sparse(q_abs, reinterpret_cast<const uint8_t*>(latent), ids, cache_len, out, scale, n_tokens, n_head, n_sel,
               workspace, KvFormat::F32, stream);
}

size_t mla_sparse_workspace_floats(int n_tokens, int n_head, int n_sel);

}  // namespace basalt::models::glm5next

// src/models/glm5next/cache_buf.hpp - the allocated three caches, sized from CacheDims and laid out for the kernels.
#pragma once

#include "models/glm5next/cache.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::glm5next {

class GlmCaches {
public:
    GlmCaches() = default;
    ~GlmCaches();
    GlmCaches(const GlmCaches&) = delete;
    GlmCaches& operator=(const GlmCaches&) = delete;

    /// Allocates all buffers for `dims` at `context` tokens over `n_seq` sequences and zeroes the recurrent state.
    bool alloc(const CacheDims& dims, uint64_t context, int n_seq, std::string& err, KvFormat fmt = KvFormat::F32);
    void free();

    void reset(int seq, cudaStream_t stream);

    bool empty() const { return state_ == nullptr; }
    uint64_t bytes() const { return bytes_; }
    uint64_t context() const { return context_; }
    int n_seq() const { return n_seq_; }
    KvFormat kv_format() const { return kv_fmt_; }
    size_t mla_row_bytes() const { return mla_row_bytes_; }
    size_t idx_row_bytes() const { return idx_row_bytes_; }

    /// kda_layer indexes the KDA blocks [0,n_kda); mla_layer / idx_layer the sparse blocks [0,n_mla).
    float* kda_state(int seq, int kda_layer) const;
    float* kda_conv(int seq, int kda_layer) const;
    /// Token t of the sequence is at byte offset t * mla_row_bytes().
    uint8_t* mla_latent_bytes(int seq, int mla_layer) const;
    float* mla_latent(int seq, int mla_layer) const { return reinterpret_cast<float*>(mla_latent_bytes(seq, mla_layer)); }
    /// The drafter block's own latents, laid out the same way. Null when the pack has no drafter.
    uint8_t* draft_latent_bytes(int seq, int draft_mla_layer) const;
    float* draft_latent(int seq, int draft_mla_layer) const { return reinterpret_cast<float*>(draft_latent_bytes(seq, draft_mla_layer)); }
    /// Pool p of the sequence is at byte offset p * idx_row_bytes().
    uint8_t* idx_pooled_bytes(int seq, int idx_layer) const;
    float* idx_pooled(int seq, int idx_layer) const { return reinterpret_cast<float*>(idx_pooled_bytes(seq, idx_layer)); }
    /// The pool being filled: its keys at slot s (stride idx_dim), its gates kpool-1 slots further (always FP32).
    float* idx_pending(int seq, int idx_layer) const;
    /// Sequence `seq`'s state that is not indexed by position, as (device block, floats).
    std::vector<std::pair<float*, size_t>> running_blocks(int seq) const;
    /// Floats (for F32 compat) or bytes per (sequence, layer).
    size_t latent_floats() const { return mla_stride_bytes_ / sizeof(float); }
    size_t pooled_floats() const { return pooled_stride_bytes_ / sizeof(float); }
    size_t latent_bytes() const { return mla_stride_bytes_; }
    size_t pooled_bytes() const { return pooled_stride_bytes_; }
    const CacheDims& dims() const { return dims_; }

private:
    float* state_ = nullptr;
    float* conv_ = nullptr;
    uint8_t* latent_ = nullptr;
    uint8_t* dlat_ = nullptr;
    uint8_t* pooled_ = nullptr;
    float* pend_ = nullptr;
    CacheDims dims_;
    KvFormat kv_fmt_ = KvFormat::F32;
    uint64_t context_ = 0;
    int n_seq_ = 0;
    uint64_t bytes_ = 0;
    size_t mla_row_bytes_ = 0, idx_row_bytes_ = 0;
    size_t state_stride_ = 0, conv_stride_ = 0, pend_stride_ = 0;   // floats per (sequence, layer)
    size_t mla_stride_bytes_ = 0, dlat_stride_bytes_ = 0, pooled_stride_bytes_ = 0;   // bytes per (sequence, layer)
};

}  // namespace basalt::models::glm5next

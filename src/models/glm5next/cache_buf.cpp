// src/models/glm5next/cache_buf.cpp - allocating and addressing the three caches.
#include "models/glm5next/cache_buf.hpp"

#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::models::glm5next {

namespace {
bool alloc_bytes(void** out, size_t bytes, const char* what, std::string& err) {
    const cudaError_t e = cudaMalloc(out, bytes);
    if (e != cudaSuccess) {
        err = std::string("out of device memory for the ") + what + " cache";
        return false;
    }
    return true;
}
}  // namespace

GlmCaches::~GlmCaches() { free(); }

bool GlmCaches::alloc(const CacheDims& d, uint64_t context, int n_seq, std::string& err, KvFormat fmt) {
    free();
    if (n_seq <= 0 || context == 0 || (d.n_kda == 0 && d.n_mla == 0)) {
        err = "glm5next: cache alloc with an empty geometry";
        return false;
    }
    dims_ = d;
    kv_fmt_ = fmt;
    context_ = context;
    n_seq_ = n_seq;

    mla_row_bytes_ = basalt::models::glm5next::mla_row_bytes(d.kv_lora, fmt);
    idx_row_bytes_ = basalt::models::glm5next::idx_row_bytes(d.idx_dim, fmt);

    state_stride_ = (size_t) d.n_head * d.head_dim * d.head_dim;
    conv_stride_ = 3ull * (d.conv > 0 ? d.conv - 1 : 0) * d.n_head * d.head_dim;
    mla_stride_bytes_ = (size_t) context * mla_row_bytes_;
    // one pool slot at least, so the accessor is never a null pointer on a context shorter than a pool
    const size_t pools = d.n_pools(context) ? (size_t) d.n_pools(context) : 1;
    pooled_stride_bytes_ = pools * idx_row_bytes_;
    pend_stride_ = (size_t) kIndexerPendingRows * (d.kpool > 1 ? d.kpool - 1 : 0) * d.idx_dim;

    const size_t n = (size_t) n_seq;
    const size_t b_state = n * d.n_kda * state_stride_ * sizeof(float);
    const size_t b_conv = n * d.n_kda * conv_stride_ * sizeof(float);
    const size_t b_latent = n * d.n_mla * mla_stride_bytes_;
    dlat_stride_bytes_ = mla_stride_bytes_;   // same rows, its own block
    const size_t b_dlat = n * (size_t) d.n_mla_draft * dlat_stride_bytes_;
    const size_t b_pooled = n * d.n_idx * pooled_stride_bytes_;
    const size_t b_pend = n * d.n_idx * pend_stride_ * sizeof(float);

    if (b_state && !alloc_bytes(reinterpret_cast<void**>(&state_), b_state, "KDA state", err)) goto fail;
    if (b_conv && !alloc_bytes(reinterpret_cast<void**>(&conv_), b_conv, "KDA conv", err)) goto fail;
    if (b_latent && !alloc_bytes(reinterpret_cast<void**>(&latent_), b_latent, "MLA latent", err)) goto fail;
    if (b_dlat && !alloc_bytes(reinterpret_cast<void**>(&dlat_), b_dlat, "drafter latent", err)) goto fail;
    if (b_pooled && !alloc_bytes(reinterpret_cast<void**>(&pooled_), b_pooled, "indexer pooled keys", err)) goto fail;
    if (b_pend && !alloc_bytes(reinterpret_cast<void**>(&pend_), b_pend, "indexer pending rows", err)) goto fail;

    bytes_ = (uint64_t) (b_state + b_conv + b_latent + b_dlat + b_pooled + b_pend);

    // a fresh sequence: the recurrent state and conv history start empty
    if (b_state) cudaMemset(state_, 0, b_state);
    if (b_conv) cudaMemset(conv_, 0, b_conv);
    // The first drafter latent has no predecessor hidden and remains the empty causal origin.
    for (int seq = 0; seq < n_seq; ++seq)
        for (int layer = 0; layer < d.n_mla_draft; ++layer)
            if (cudaMemset(draft_latent_bytes(seq, layer), 0, mla_row_bytes_) != cudaSuccess) {
                err = "glm5next: the empty drafter latent could not be initialized";
                goto fail;
            }
    return true;

fail:
    free();
    return false;
}

void GlmCaches::free() {
    cudaFree(state_);
    cudaFree(conv_);
    cudaFree(latent_);
    cudaFree(dlat_);
    cudaFree(pooled_);
    cudaFree(pend_);
    state_ = conv_ = pend_ = nullptr;
    latent_ = dlat_ = pooled_ = nullptr;
    context_ = 0;
    n_seq_ = 0;
    bytes_ = 0;
    mla_row_bytes_ = idx_row_bytes_ = 0;
    mla_stride_bytes_ = dlat_stride_bytes_ = pooled_stride_bytes_ = 0;
}

void GlmCaches::reset(int seq, cudaStream_t stream) {
    if (!state_ || seq < 0 || seq >= n_seq_) return;
    const size_t f_state = (size_t) dims_.n_kda * state_stride_;
    const size_t f_conv = (size_t) dims_.n_kda * conv_stride_;
    if (cudaMemsetAsync(state_ + (size_t) seq * f_state, 0, f_state * sizeof(float), stream) != cudaSuccess ||
        (f_conv && cudaMemsetAsync(conv_ + (size_t) seq * f_conv, 0, f_conv * sizeof(float), stream) != cudaSuccess)) {
        basalt::log::warn("basalt glm5next caches", "reset of sequence %d did not run: %s", seq,
                          cudaGetErrorString(cudaGetLastError()));
    }
}

float* GlmCaches::kda_state(int seq, int kda_layer) const {
    return state_ + ((size_t) seq * dims_.n_kda + kda_layer) * state_stride_;
}
float* GlmCaches::kda_conv(int seq, int kda_layer) const {
    return conv_ + ((size_t) seq * dims_.n_kda + kda_layer) * conv_stride_;
}
uint8_t* GlmCaches::mla_latent_bytes(int seq, int mla_layer) const {
    return latent_ + ((size_t) seq * dims_.n_mla + mla_layer) * mla_stride_bytes_;
}
uint8_t* GlmCaches::draft_latent_bytes(int seq, int draft_mla_layer) const {
    return dlat_ ? dlat_ + ((size_t) seq * (size_t) dims_.n_mla_draft + draft_mla_layer) * dlat_stride_bytes_ : nullptr;
}
uint8_t* GlmCaches::idx_pooled_bytes(int seq, int idx_layer) const {
    return pooled_ + ((size_t) seq * dims_.n_idx + idx_layer) * pooled_stride_bytes_;
}
float* GlmCaches::idx_pending(int seq, int idx_layer) const {
    return pend_ + ((size_t) seq * dims_.n_idx + idx_layer) * pend_stride_;
}

std::vector<std::pair<float*, size_t>> GlmCaches::running_blocks(int seq) const {
    std::vector<std::pair<float*, size_t>> out;
    if (!state_ || seq < 0 || seq >= n_seq_) return out;
    const size_t n_kda = (size_t) dims_.n_kda, n_idx = (size_t) dims_.n_idx;
    if (n_kda) out.push_back({state_ + (size_t) seq * n_kda * state_stride_, n_kda * state_stride_});
    if (n_kda && conv_stride_) out.push_back({conv_ + (size_t) seq * n_kda * conv_stride_, n_kda * conv_stride_});
    if (n_idx && pend_stride_) out.push_back({pend_ + (size_t) seq * n_idx * pend_stride_, n_idx * pend_stride_});
    return out;
}

}  // namespace basalt::models::glm5next

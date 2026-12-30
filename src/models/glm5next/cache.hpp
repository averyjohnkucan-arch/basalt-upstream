// src/models/glm5next/cache.hpp - sizing for the three caches a glm5-next session keeps per sequence.
//
// The memory is derived wholly from the pack geometry (no per-tensor shapes, so it holds for the real pack). There are
// three caches; the recurrent one is context-independent (linear attention), the other two grow with the context:
//
//   KDA  (linear-attn layers): a per-head delta-rule matrix h [n_head][head_dim][head_dim] plus a causal-conv window of
//        (conv_kernel-1) positions over the 3 q|k|v streams of n_head*head_dim channels - constant per sequence, FP32.
//   MLA  (sparse layers): one compressed latent row per cached token per layer, kv_lora wide (nope: no rope half, and MQA
//        so all heads share the row). Stored as block-scaled FP8 (E4M3 + UE8M0/32) or FP32.
//   DSA  (the indexer over the sparse layers): the indexer scores POOLS, not tokens. Every `kpool` consecutive tokens
//        collapse into one pool, and idx_score reads every pool's pooled key as one contiguous [n_pool][idx_dim]
//        array. Stored as block-scaled FP8 (E4M3 + UE8M0/32), block-scaled NVFP4 (E2M1 + E4M3/16), or FP32.
//        What is per token is only the not-yet-pooled remainder (FP32).
#pragma once

#include "models/glm5next/pack.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::models::glm5next {

/// An un-pooled token's cached indexer rows: its LayerNormed key and its compressor gate, both idx_dim wide.
constexpr int kIndexerPendingRows = 2;

/// KV cache storage precision for MLA compressed latents and DSA pooled indexer keys.
/// KDA recurrent state, conv windows, and pending indexer rows always stay FP32.
enum class KvFormat : int {
    Fp8 = 0,       ///< Block-scaled FP8 (E4M3 + UE8M0/32) MLA latents + block-scaled FP8 (E4M3 + UE8M0/32) indexer keys
    Fp8Idx4 = 1,   ///< Block-scaled FP8 (E4M3 + UE8M0/32) MLA latents + block-scaled NVFP4 (E2M1 + E4M3/16) indexer keys
    F32 = 2,       ///< Exact FP32 MLA latents + FP32 indexer keys
};

inline KvFormat parse_kv_format(const std::string& kv) {
    if (kv.empty() || kv == "fp8") return KvFormat::Fp8;
    if (kv == "fp8-idx4") return KvFormat::Fp8Idx4;
    if (kv == "f32" || kv == "fp32") return KvFormat::F32;
    return KvFormat::Fp8;
}

inline const char* kv_format_name(KvFormat fmt) {
    switch (fmt) {
        case KvFormat::Fp8: return "fp8";
        case KvFormat::Fp8Idx4: return "fp8-idx4";
        case KvFormat::F32: return "f32";
    }
    return "fp8";
}

/// Bytes per stored MLA latent row (aligned to 16 bytes for quantized formats).
inline size_t mla_row_bytes(int kv_lora, KvFormat fmt) {
    if (kv_lora <= 0) return 0;
    if (fmt == KvFormat::F32) return (size_t) kv_lora * sizeof(float);
    // Block-scaled FP8: kv_lora E4M3 codes + (kv_lora / 32) UE8M0 scale bytes (528 B for kv_lora == 512).
    const size_t raw = (size_t) kv_lora + (size_t) ((kv_lora + 31) / 32);
    return (raw + 15u) & ~size_t(15u);
}

/// Bytes per stored pooled indexer key row (aligned to 4 bytes for quantized formats).
inline size_t idx_row_bytes(int idx_dim, KvFormat fmt) {
    if (idx_dim <= 0) return 0;
    if (fmt == KvFormat::F32) return (size_t) idx_dim * sizeof(float);
    if (fmt == KvFormat::Fp8) {
        // Block-scaled FP8: idx_dim E4M3 codes + (idx_dim / 32) UE8M0 scale bytes (132 B for idx_dim == 128).
        const size_t raw = (size_t) idx_dim + (size_t) ((idx_dim + 31) / 32);
        return (raw + 3u) & ~size_t(3u);
    }
    // Fp8Idx4: Block-scaled NVFP4: (idx_dim / 2) packed E2M1 nibble bytes + (idx_dim / 16) E4M3 scale bytes (72 B for 128).
    const size_t raw = (size_t) ((idx_dim + 1) / 2) + (size_t) ((idx_dim + 15) / 16);
    return (raw + 3u) & ~size_t(3u);
}

struct CacheDims {
    int n_kda = 0, n_mla = 0, n_idx = 0;   // model blocks of each kind (the drafter is excluded); n_idx = the indexer layers
    int n_head = 0, head_dim = 0, conv = 0, kv_lora = 0, idx_dim = 0, kpool = 0;
    /// The drafter's own MLA layers: one per next-n block, 0 when the pack has no drafter.
    int n_mla_draft = 0;

    uint64_t kda_state_elems = 0;     // delta-rule matrices h, all KDA layers, one sequence
    uint64_t kda_conv_elems = 0;      // causal-conv windows, all KDA layers, one sequence
    uint64_t mla_latent_elems = 0;    // compressed latents, all MLA layers, one token
    uint64_t draft_latent_elems = 0;  // ... the drafter's own, all its MLA layers, one token
    uint64_t idx_pooled_elems = 0;    // pooled indexer keys, all indexer layers, one POOL
    uint64_t idx_pending_elems = 0;   // the incomplete pool's keys and gates, all indexer layers, one sequence

    /// The pools a `context`-token sequence can fill. A trailing partial pool is not scored, so it is not reserved.
    uint64_t n_pools(uint64_t context) const { return kpool > 0 ? context / (uint64_t) kpool : 0; }
};

/// Sizes from the model geometry. The indexer cache exists on the sparse (MLA) layers, so n_idx = n_mla.
CacheDims cache_dims(const Geometry& g);

/// The bytes the three caches take for `context` tokens across `n_seq` sequences (0 when the geometry has none).
uint64_t cache_bytes(const CacheDims& d, uint64_t context, int n_seq, KvFormat fmt = KvFormat::F32);

}  // namespace basalt::models::glm5next

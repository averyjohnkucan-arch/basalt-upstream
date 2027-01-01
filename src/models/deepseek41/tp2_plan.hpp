// src/models/deepseek41/tp2_plan.hpp - Pure-CPU 2-card Tensor Parallel (--gpu-mode tensor) sharding plan for DeepSeek-V4.1.
//
// Classifies every dense tensor into Replicated / RowSplit / ColSplit / StripedHead / Skip, validates geometry
// divisibility, computes per-rank shard dimensions & byte offsets, and partitions routed experts whole across rank 0
// and rank 1 (following mistral5/model_tp2.cpp). Reuses basalt::kernels::tp_head_striped (129280 % 256 == 0).
// Adapted from Project Maya 1.2.16 (MIT).
#pragma once

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/tp_allreduce.hpp"
#include "models/deepseek41/pack.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>

namespace basalt::models::deepseek41 {

enum class Tp2ShardKind {
    Skip,        ///< Stays on disk / host (token_embd.weight, per_layer_token_embd.weight)
    Replicated,  ///< Identical copy on both rank 0 and rank 1
    RowSplit,    ///< Column-parallel (output-row split): rank 0 gets [0, rows/2), rank 1 gets [rows/2, rows)
    ColSplit,    ///< Row-parallel (K-split along inner dim): rank 0 gets [0, K/2), rank 1 gets [K/2, K) + tp_allreduce
    StripedHead, ///< 128-row alternating stripes across ranks (basalt::kernels::tp_head_striped)
};

inline std::string_view tp2_tensor_suffix(std::string_view name) noexcept {
    if (name.rfind("blk.", 0) == 0) {
        const size_t dot = name.find('.', 4);
        if (dot != std::string_view::npos && dot + 1 < name.size()) return name.substr(dot + 1);
    }
    return name;
}

/// Classifies a DeepSeek-V4.1 pack tensor for 2-card TP sharding:
///   - Column-sharded (RowSplit): Q heads (attn_q_b, attn_sinks), grouped output first stage (attn_output_a),
///     indexer heads (indexer.attn_q_b, indexer.proj), shared-expert gate/up (ffn_gate_shexp, ffn_up_shexp).
///   - Row-sharded (ColSplit + tp_allreduce): attn_output_b, ffn_down_shexp.
///   - Output head (output.weight): StripedHead when tp_head_striped(n_vocab) is true (129280 -> true), else RowSplit.
///   - KV latent (single MQA head), compressor, norms, router, mHC, Engram: Replicated.
inline Tp2ShardKind tp2_classify_tensor(std::string_view name, const Geometry& g) noexcept {
    if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") return Tp2ShardKind::Skip;
    if (name == "output.weight") {
        return basalt::kernels::tp_head_striped(g.n_vocab) ? Tp2ShardKind::StripedHead : Tp2ShardKind::RowSplit;
    }
    const std::string_view suf = tp2_tensor_suffix(name);
    if (suf == "attn_q_b.weight" || suf == "attn_sinks.weight" || suf == "attn_output_a.weight" ||
        suf == "indexer.attn_q_b.weight" || suf == "indexer.proj.weight" ||
        suf == "ffn_gate_shexp.weight" || suf == "ffn_up_shexp.weight") {
        return Tp2ShardKind::RowSplit;
    }
    if (suf == "attn_output_b.weight" || suf == "ffn_down_shexp.weight") {
        return Tp2ShardKind::ColSplit;
    }
    return Tp2ShardKind::Replicated;
}

/// Validates that DeepSeek-V4.1 geometry divides cleanly across 2 TP ranks.
inline bool tp2_geometry_ok(const Geometry& g, std::string& err) {
    if (g.n_head <= 0 || (g.n_head % 2) != 0) {
        err = "n_head (" + std::to_string(g.n_head) + ") must be even for --gpu-mode tensor";
        return false;
    }
    if (g.o_groups <= 0 || (g.o_groups % 2) != 0) {
        err = "o_groups (" + std::to_string(g.o_groups) + ") must be even for --gpu-mode tensor";
        return false;
    }
    if (g.idx_heads < 0 || (g.idx_heads % 2) != 0) {
        err = "idx_heads (" + std::to_string(g.idx_heads) + ") must be even for --gpu-mode tensor";
        return false;
    }
    if (g.n_expert <= 0 || (g.n_expert % 2) != 0) {
        err = "n_expert (" + std::to_string(g.n_expert) + ") must be even for --gpu-mode tensor";
        return false;
    }
    const int64_t sh_ff = (int64_t) g.n_ff_exp * (int64_t) std::max(g.n_shared, 1);
    if (sh_ff <= 0 || (sh_ff % 2) != 0) {
        err = "shared expert width (" + std::to_string(sh_ff) + ") must be even for --gpu-mode tensor";
        return false;
    }
    if (g.n_embd <= 0 || (g.n_embd % 4) != 0) {
        err = "n_embd (" + std::to_string(g.n_embd) + ") must be divisible by 4 for --gpu-mode tensor";
        return false;
    }
    if (g.n_vocab <= 0 || (g.n_vocab % 8) != 0) {
        err = "n_vocab (" + std::to_string(g.n_vocab) + ") must be divisible by 8 for --gpu-mode tensor";
        return false;
    }
    return true;
}

/// Per-rank local geometry for TP=2 (halved attention heads, output groups, indexer heads, and owned routed experts).
inline Geometry tp2_local_geometry(const Geometry& g) {
    Geometry loc = g;
    loc.n_head = g.n_head / 2;
    loc.o_groups = g.o_groups / 2;
    loc.idx_heads = g.idx_heads / 2;
    loc.n_expert = g.n_expert / 2;
    return loc;
}

/// Whole-expert partitioning across 2 TP ranks: [0, n_expert/2) on rank 0, [n_expert/2, n_expert) on rank 1.
inline constexpr int tp2_expert_owner(int expert_id, int n_expert) noexcept {
    return expert_id < (n_expert / 2) ? 0 : 1;
}

inline constexpr int tp2_expert_local(int expert_id, int n_expert) noexcept {
    return expert_id < (n_expert / 2) ? expert_id : expert_id - (n_expert / 2);
}

inline constexpr int tp2_expert_global(int rank, int local_id, int n_expert) noexcept {
    return rank * (n_expert / 2) + local_id;
}

/// Bytes per row for a GGUF tensor of `type` with `cols` innermost elements. Returns 0 if `cols` is not block-aligned.
inline uint64_t tp2_row_bytes(int type, uint64_t cols) noexcept {
    const uint64_t blck = (uint64_t) ::ggml_blck_size(static_cast<enum ggml_type>(type));
    const uint64_t tsz = (uint64_t) ::ggml_type_size(static_cast<enum ggml_type>(type));
    if (blck == 0 || tsz == 0 || (cols % blck) != 0) return 0;
    return (cols / blck) * tsz;
}

struct Tp2TensorLayout {
    Tp2ShardKind kind = Tp2ShardKind::Replicated;
    uint64_t full_rows = 0;
    uint64_t full_cols = 0;
    uint64_t shard_rows = 0;
    uint64_t shard_cols = 0;
    uint64_t row_bytes = 0;
    uint64_t shard_row_bytes = 0;
    uint64_t shard_bytes = 0;
    bool valid = false;
};

/// Computes per-rank tensor dimensions and byte sizes for `t` under TP=2.
/// In GGUF shape order (innermost first): 1D tensor has shape [cols]; 2D tensor has shape [cols, rows].
inline Tp2TensorLayout tp2_tensor_layout(std::string_view name, const TensorRef& t, const Geometry& g,
                                         bool narrow_bf16_router = false) noexcept {
    Tp2TensorLayout out;
    out.kind = tp2_classify_tensor(name, g);
    if (out.kind == Tp2ShardKind::Skip) {
        out.valid = true;
        return out;
    }
    const int eff_type = (narrow_bf16_router && t.type == 0) ? 30 : t.type;
    const uint64_t eff_bytes = (narrow_bf16_router && t.type == 0) ? (t.bytes / 2) : t.bytes;
    if (t.shape.empty()) return out;
    if (t.shape.size() == 1) {
        out.full_cols = t.shape[0];
        out.full_rows = 1;
    } else {
        out.full_cols = t.shape[0];
        out.full_rows = 1;
        for (size_t i = 1; i < t.shape.size(); ++i) out.full_rows *= t.shape[i];
    }
    if (out.kind == Tp2ShardKind::Replicated) {
        out.shard_rows = out.full_rows;
        out.shard_cols = out.full_cols;
        out.row_bytes = out.full_rows ? eff_bytes / out.full_rows : 0;
        out.shard_row_bytes = out.row_bytes;
        out.shard_bytes = eff_bytes;
        out.valid = true;
        return out;
    }
    if (out.kind == Tp2ShardKind::RowSplit || out.kind == Tp2ShardKind::StripedHead) {
        if (t.shape.size() == 1) {
            // 1D per-head vector such as attn_sinks.weight [n_head]
            if ((out.full_cols % 2) != 0 || (eff_bytes % 2) != 0) return out;
            out.shard_rows = 1;
            out.shard_cols = out.full_cols / 2;
            out.row_bytes = eff_bytes;
            out.shard_row_bytes = eff_bytes / 2;
            out.shard_bytes = eff_bytes / 2;
            out.valid = true;
            return out;
        }
        if ((out.full_rows % 2) != 0 || (eff_bytes % out.full_rows) != 0) return out;
        if (out.kind == Tp2ShardKind::StripedHead && (out.full_rows % 256) != 0) return out;
        out.row_bytes = eff_bytes / out.full_rows;
        out.shard_rows = out.full_rows / 2;
        out.shard_cols = out.full_cols;
        out.shard_row_bytes = out.row_bytes;
        out.shard_bytes = out.shard_rows * out.shard_row_bytes;
        out.valid = true;
        return out;
    }
    // ColSplit (K-split along innermost dimension `full_cols`)
    if ((out.full_cols % 2) != 0) return out;
    const uint64_t half_cols = out.full_cols / 2;
    const uint64_t full_rb = tp2_row_bytes(eff_type, out.full_cols);
    const uint64_t half_rb = tp2_row_bytes(eff_type, half_cols);
    if (full_rb == 0 || half_rb == 0 || half_rb * 2 != full_rb || full_rb * out.full_rows != eff_bytes) return out;
    out.shard_rows = out.full_rows;
    out.shard_cols = half_cols;
    out.row_bytes = full_rb;
    out.shard_row_bytes = half_rb;
    out.shard_bytes = out.shard_rows * out.shard_row_bytes;
    out.valid = true;
    return out;
}

}  // namespace basalt::models::deepseek41

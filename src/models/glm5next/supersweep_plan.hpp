// src/models/glm5next/supersweep_plan.hpp - host-pinned layer-major MoE prefill (SuperSweep-LM) planning and global CSR.
//
// Free of CUDA, so CPU unit tests can verify eligibility, host-RAM budgeting, global CSR construction, and per-launch
// expert grouping without a device.
#pragma once

#include "models/glm5next/pack.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::glm5next::supersweep {

/// Minimum host RAM left free beside SuperSweep's temporary pinned buffers so the RAM guard is never tripped.
inline constexpr uint64_t kHostRamHeadroom = 2ull << 30;  // 2 GiB

struct EligibilityInput {
    Geometry geo{};
    int n_tokens = 0;
    int chunk_cap = 0;
    int min_chunk_for_prompt_moe = 8;
    int off_card_experts = 0;
    bool flag_enabled = true;
    bool prompt_moe_ready = false;
    bool has_peer = false;
    bool has_drafts = false;
    bool ram_known = false;
    uint64_t ram_budget_bytes = 0;
    /// True when the MMQ q8_1 buffer for all N tokens fits in scratch streams[0] (computed by caller via mmq::q8_bytes).
    bool gpu_xq_fits = false;
};

struct Eligibility {
    bool use = false;
    bool gpu_acc = false;
    bool gpu_xq = false;
    int chunks = 0;
    uint64_t host_bytes = 0;
    const char* reason = "";
};

/// Total host-pinned bytes SuperSweep allocates for `n_tokens` tokens with chunk cap `chunk_cap`.
inline uint64_t host_pinned_bytes(const Geometry& g, int n_tokens, int chunk_cap, bool gpu_xq, bool gpu_acc) {
    if (n_tokens <= 0 || chunk_cap <= 0 || g.n_embd <= 0 || g.n_used <= 0) return 0;
    const uint64_t N = (uint64_t) n_tokens;
    const uint64_t C = (uint64_t) chunk_cap;
    const uint64_t E = (uint64_t) g.n_embd;
    const uint64_t K = (uint64_t) g.n_used;
    const bool has_shared = g.shared_ffn() * g.n_shared > 0;

    uint64_t bytes = 0;
    bytes += N * 4ull * E * sizeof(float);                  // h_res: 4-stream FP32 residual [N, 4, E]
    bytes += N * E * sizeof(float);                         // h_x_moe: FFN input activations [N, E]
    bytes += N * E * sizeof(float);                         // h_ffn_out: FFN routed+shared output [N, E]
    if (has_shared) bytes += N * E * sizeof(float);         // h_shared: shared expert output [N, E]
    bytes += N * 24ull * sizeof(float);                     // h_coef_f: mHC FFN coefficients [N, 24]
    bytes += N * K * sizeof(int32_t);                       // h_ids: router expert ids [N, K]
    bytes += N * K * sizeof(float);                         // h_w: router expert weights [N, K]
    bytes += 3ull * C * (sizeof(int32_t) + sizeof(float));  // triple-buffered launch tok/w staging
    if (!gpu_xq) bytes += C * E * sizeof(float);            // streaming x_moe gather staging
    if (!gpu_acc) bytes += C * E * sizeof(float);           // streaming launch output D2H staging
    return bytes;
}

/// Decides whether a multi-chunk prefill should run host-pinned layer-major (SuperSweep-LM) or fall back to chunk-major.
inline Eligibility decide(const EligibilityInput& in) {
    Eligibility out;
    if (!in.flag_enabled) {
        out.reason = "disabled by --exp supersweep=0";
        return out;
    }
    if (!in.prompt_moe_ready) {
        out.reason = "prompt MoE path unavailable";
        return out;
    }
    if (in.has_peer) {
        out.reason = "multi-GPU peer mode uses chunk-major peer share";
        return out;
    }
    if (in.has_drafts) {
        out.reason = "MTP drafter active";
        return out;
    }
    if (in.chunk_cap <= in.min_chunk_for_prompt_moe) {
        out.reason = "chunk cap too small for prompt MoE";
        return out;
    }
    if (in.n_tokens <= in.chunk_cap) {
        out.chunks = in.n_tokens > 0 ? 1 : 0;
        out.reason = "single-chunk prompt";
        return out;
    }
    if (in.off_card_experts <= 0) {
        out.reason = "all experts fit in VRAM";
        return out;
    }
    out.chunks = (in.n_tokens + in.chunk_cap - 1) / in.chunk_cap;
    out.gpu_acc = (int64_t) in.n_tokens <= (int64_t) in.chunk_cap * (int64_t) in.geo.n_used;
    out.gpu_xq = out.gpu_acc && in.gpu_xq_fits;
    out.host_bytes = host_pinned_bytes(in.geo, in.n_tokens, in.chunk_cap, out.gpu_xq, out.gpu_acc);
    if (in.ram_known) {
        const uint64_t cap_budget = in.ram_budget_bytes > kHostRamHeadroom ? in.ram_budget_bytes - kHostRamHeadroom : 0;
        if (out.host_bytes > cap_budget) {
            out.reason = "insufficient pinnable host RAM headroom";
            return out;
        }
    }
    out.use = true;
    out.reason = "ok";
    return out;
}

/// Global CSR inverted index over all N * K routed (token, slot) pairs of a layer.
struct GlobalCsr {
    int n_expert = 0;
    int64_t total_pairs = 0;
    int active_experts = 0;
    int64_t max_rows = 0;
    std::vector<int32_t> start;   // [n_expert + 1]
    std::vector<int32_t> tok;     // [total_pairs], token index in [0, N)
    std::vector<float> w;         // [total_pairs], router weight
};

/// Builds a global CSR inverted index across all N * K pairs in ascending token/slot order per expert.
/// Negative ids (dropped picks) are skipped; ids >= n_expert return false with `err`.
inline bool build_global_csr(int N, int K, int n_expert, const int32_t* ids, const float* weights, GlobalCsr& out,
                             std::string& err) {
    out.n_expert = n_expert;
    out.total_pairs = 0;
    out.active_experts = 0;
    out.max_rows = 0;
    out.start.assign((size_t) n_expert + 1, 0);
    const int64_t P = (int64_t) N * (int64_t) K;
    for (int64_t p = 0; p < P; ++p) {
        const int32_t e = ids[p];
        if (e < 0) continue;
        if (e >= n_expert) {
            err = "glm5next supersweep: router returned expert " + std::to_string(e);
            return false;
        }
        ++out.start[(size_t) e + 1];
    }
    for (int e = 0; e < n_expert; ++e) {
        const int32_t c = out.start[(size_t) e + 1];
        if (c > 0) {
            ++out.active_experts;
            if (c > out.max_rows) out.max_rows = c;
        }
        out.start[(size_t) e + 1] += out.start[(size_t) e];
    }
    out.total_pairs = out.start[(size_t) n_expert];
    out.tok.resize((size_t) out.total_pairs);
    out.w.resize((size_t) out.total_pairs);
    std::vector<int32_t> fill(out.start.begin(), out.start.end() - 1);
    for (int64_t p = 0; p < P; ++p) {
        const int32_t e = ids[p];
        if (e < 0) continue;
        const int32_t dst = fill[(size_t) e]++;
        out.tok[(size_t) dst] = (int32_t) (p / K);
        out.w[(size_t) dst] = weights[p];
    }
    return true;
}

/// One staged group of experts to execute in Phase B.
/// When `tiled` is true, `experts.size() == 1` and `rows > chunk_cap`: the expert is staged once and sliced into
/// tiles of at most `chunk_cap` rows.
struct ExpertLaunch {
    std::vector<int32_t> experts;
    int64_t rows = 0;
    int64_t max_rows = 0;
    bool tiled = false;
};

/// Groups active experts from `csr` into launches so every active expert is visited exactly once.
inline std::vector<ExpertLaunch> plan_expert_launches(const GlobalCsr& csr, int chunk_cap, int max_stage_experts) {
    std::vector<ExpertLaunch> launches;
    if (chunk_cap <= 0 || max_stage_experts <= 0) return launches;
    std::vector<int32_t> active;
    active.reserve((size_t) csr.active_experts);
    for (int e = 0; e < csr.n_expert; ++e)
        if (csr.start[(size_t) e + 1] > csr.start[(size_t) e]) active.push_back(e);

    for (size_t i = 0; i < active.size();) {
        const int32_t e0 = active[i];
        const int64_t c0 = (int64_t) (csr.start[(size_t) e0 + 1] - csr.start[(size_t) e0]);
        if (c0 > chunk_cap) {
            ExpertLaunch l;
            l.experts.push_back(e0);
            l.rows = c0;
            l.max_rows = c0;
            l.tiled = true;
            launches.push_back(std::move(l));
            ++i;
            continue;
        }
        ExpertLaunch l;
        while (i < active.size() && (int) l.experts.size() < max_stage_experts) {
            const int32_t e = active[i];
            const int64_t c = (int64_t) (csr.start[(size_t) e + 1] - csr.start[(size_t) e]);
            if (c > chunk_cap) break;
            if (!l.experts.empty() && l.rows + c > chunk_cap) break;
            l.experts.push_back(e);
            l.rows += c;
            l.max_rows = std::max(l.max_rows, c);
            ++i;
        }
        launches.push_back(std::move(l));
    }
    return launches;
}

}  // namespace basalt::models::glm5next::supersweep

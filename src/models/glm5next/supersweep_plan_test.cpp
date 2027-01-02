// src/models/glm5next/supersweep_plan_test.cpp - CPU unit tests for SuperSweep-LM planning, CSR, and launch grouping.
#include "models/glm5next/supersweep_plan.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::models::glm5next;
using namespace basalt::models::glm5next::supersweep;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

Geometry real_geo() {
    Geometry g;
    g.n_layers = 46;
    g.nextn = 1;
    g.leading_dense = 3;
    g.n_embd = 4096;
    g.n_vocab = 154880;
    g.n_head = 64;
    g.qk_dim = 512;
    g.v_dim = 512;
    g.q_lora = 1536;
    g.kv_lora = 512;
    g.kda_head_dim = 128;
    g.conv = 4;
    g.idx_heads = 32;
    g.idx_dim = 128;
    g.idx_top_k = 2048;
    g.kpool = 4;
    g.n_expert = 288;
    g.n_used = 8;
    g.n_shared = 1;
    g.n_ff_exp = 2048;
    g.n_ff = 12288;
    return g;
}

void test_eligibility() {
    EligibilityInput base;
    base.geo = real_geo();
    base.n_tokens = 16384;
    base.chunk_cap = 2048;
    base.off_card_experts = 200;
    base.flag_enabled = true;
    base.prompt_moe_ready = true;
    base.ram_known = true;
    base.ram_budget_bytes = 64ull << 30;
    base.gpu_xq_fits = true;

    const Eligibility ok = decide(base);
    check(ok.use, "eligible multi-chunk spilling prompt activates supersweep");
    check(ok.chunks == 8, "16384 / 2048 = 8 chunks");
    check(ok.gpu_acc && ok.gpu_xq, "N <= cap * K uses GPU-resident accumulator and q8_1");
    check(ok.host_bytes > (1500ull << 20) && ok.host_bytes < (2100ull << 20),
          "16K GLM-5.3-Flash host pinned footprint is ~1.75 GiB");

    // Streaming fallback when N > cap * K
    {
        EligibilityInput big = base;
        big.n_tokens = 32768;
        const Eligibility r = decide(big);
        check(r.use, "32K prompt with 64 GiB RAM is still eligible");
        check(!r.gpu_acc && !r.gpu_xq, "N > cap * K switches to streaming host accumulator");
        check(r.chunks == 16, "32768 / 2048 = 16 chunks");
    }

    // Disabled by flag
    {
        EligibilityInput off = base;
        off.flag_enabled = false;
        check(!decide(off).use, "flag_enabled=false disables supersweep");
    }

    // Single chunk
    {
        EligibilityInput single = base;
        single.n_tokens = 2048;
        check(!decide(single).use, "single chunk (N == cap) stays on chunk-major");
    }

    // All experts in VRAM
    {
        EligibilityInput vram = base;
        vram.off_card_experts = 0;
        check(!decide(vram).use, "zero off-card experts stays on chunk-major");
    }

    // Multi-GPU peer or MTP drafts
    {
        EligibilityInput peer = base;
        peer.has_peer = true;
        check(!decide(peer).use, "peer mode falls back to chunk-major");
        EligibilityInput drafts = base;
        drafts.has_drafts = true;
        check(!decide(drafts).use, "active MTP drafter falls back to chunk-major");
    }

    // Tight host RAM budget
    {
        EligibilityInput tight = base;
        tight.ram_budget_bytes = kHostRamHeadroom + ok.host_bytes - 1;
        check(!decide(tight).use, "tight host RAM budget falls back cleanly");
        tight.ram_budget_bytes = kHostRamHeadroom + ok.host_bytes;
        check(decide(tight).use, "exact host RAM budget + headroom is accepted");
    }
}

void test_csr_and_launches() {
    const int C = 16;
    const int N = 3 * C + 17;  // 65 tokens
    const int K = 4;
    const int NE = 12;

    std::vector<int32_t> ids((size_t) N * K);
    std::vector<float> weights((size_t) N * K);
    for (int t = 0; t < N; ++t) {
        // Force expert 0 to be oversized (> C = 16 rows: every token routes to expert 0),
        // expert 11 to be unused, and sprinkle dropped (-1) picks.
        ids[(size_t) t * K + 0] = 0;
        ids[(size_t) t * K + 1] = 1 + (t % 5);
        ids[(size_t) t * K + 2] = 6 + (t % 5);
        ids[(size_t) t * K + 3] = (t % 7 == 0) ? -1 : (1 + ((t + 2) % 10));
        for (int k = 0; k < K; ++k) weights[(size_t) t * K + k] = 0.25f + 0.01f * (float) ((t + k) % 13);
    }

    GlobalCsr csr;
    std::string err;
    check(build_global_csr(N, K, NE, ids.data(), weights.data(), csr, err), "build_global_csr succeeds");
    check(csr.start[1] - csr.start[0] == N, "expert 0 received all N tokens");
    check(csr.start[12] - csr.start[11] == 0, "expert 11 received zero tokens");
    check(csr.max_rows == N, "max_rows matches oversized expert 0");

    // Verify every active pair appears with exact weight and token id
    int64_t expected_active = 0;
    for (int32_t id : ids)
        if (id >= 0) ++expected_active;
    check(csr.total_pairs == expected_active, "CSR total_pairs equals non-dropped pairs");

    std::vector<int> seen_per_tok((size_t) N, 0);
    for (int e = 0; e < NE; ++e) {
        for (int32_t i = csr.start[(size_t) e]; i < csr.start[(size_t) e + 1]; ++i) {
            const int32_t t = csr.tok[(size_t) i];
            check(t >= 0 && t < N, "CSR token index in range");
            ++seen_per_tok[(size_t) t];
            bool matched = false;
            for (int k = 0; k < K; ++k) {
                if (ids[(size_t) t * K + k] == e && std::fabs(weights[(size_t) t * K + k] - csr.w[(size_t) i]) < 1e-7f) {
                    matched = true;
                    break;
                }
            }
            check(matched, "CSR (expert, tok, weight) matches original router output");
        }
    }

    // Verify out-of-range expert id is rejected
    {
        std::vector<int32_t> bad = ids;
        bad[5] = NE;
        GlobalCsr bad_csr;
        std::string bad_err;
        check(!build_global_csr(N, K, NE, bad.data(), weights.data(), bad_csr, bad_err) && !bad_err.empty(),
              "out-of-range expert id fails cleanly");
    }

    // Verify launch grouping visits every active expert exactly once and respects chunk_cap / tiled flags
    const std::vector<ExpertLaunch> launches = plan_expert_launches(csr, C, /*max_stage_experts=*/4);
    std::vector<int> visits((size_t) NE, 0);
    int64_t sum_rows = 0;
    bool saw_tiled_e0 = false;
    for (const ExpertLaunch& l : launches) {
        check(!l.experts.empty(), "launch is non-empty");
        check((int) l.experts.size() <= 4, "launch respects max_stage_experts");
        if (l.tiled) {
            check(l.experts.size() == 1 && l.rows > C, "tiled launch is solo oversized expert");
            if (l.experts[0] == 0) saw_tiled_e0 = true;
        } else {
            check(l.rows <= C, "normal launch stays within chunk_cap rows");
        }
        sum_rows += l.rows;
        for (int32_t e : l.experts) ++visits[(size_t) e];
    }
    check(saw_tiled_e0, "oversized expert 0 planned as single tiled launch");
    check(sum_rows == csr.total_pairs, "launches cover every active pair");
    bool exact_once = true;
    for (int e = 0; e < NE; ++e) {
        const int want = (csr.start[(size_t) e + 1] > csr.start[(size_t) e]) ? 1 : 0;
        if (visits[(size_t) e] != want) exact_once = false;
    }
    check(exact_once, "every active expert is swept exactly once");
}

}  // namespace

int main() {
    test_eligibility();
    test_csr_and_launches();
    if (g_failures != 0) {
        std::printf("SUPERSWEEP PLAN: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("SUPERSWEEP PLAN: ok\n");
    return 0;
}

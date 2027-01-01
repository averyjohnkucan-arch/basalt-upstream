// include/basalt/core/prefill_catchup.hpp - CUDA-free state-machine and policy helpers for post-prefill VRAM expert
// cache catch-up and cancellable tail page-cache background warming.
// Adapted from Project Maya 1.2.16 (MIT).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {

inline constexpr int kDefaultCatchupBudgetMs = 120;
inline constexpr int kCatchupBatchSwaps = 8;
inline constexpr int kTailWarmTokens = 32;
inline constexpr uint64_t kTailWarmMaxBytes = 32ull << 30;
inline constexpr uint64_t kTailWarmMinMarginBytes = 4ull << 30;
inline constexpr uint32_t kCatchupCountCap = 1024u;

/// Accumulates per-layer expert routing counts across chunked prefill and retains the final `kTailWarmTokens` tokens'
/// routed expert ids per layer for reverse-order tail page-cache warming.
struct PrefillRouteAccumulator {
    int n_layers = 0;
    int n_expert = 0;
    std::vector<uint32_t> counts;               ///< [layer * n_expert + e] routed count across prompt chunks
    std::vector<std::vector<int32_t>> tail_ids; ///< [layer] flat [n_tok][k] ids for the final <= kTailWarmTokens tokens
    std::vector<int> tail_k;                    ///< [layer] experts per token recorded in tail_ids[layer]

    void clear() {
        counts.clear();
        tail_ids.clear();
        tail_k.clear();
        n_layers = 0;
        n_expert = 0;
    }

    bool has_counts() const { return !counts.empty(); }
    bool has_tail() const { return !tail_ids.empty(); }

    void record(int layer, int layers, int experts, const int32_t* ids, int T, int k, bool want_counts,
                bool want_tail) {
        if ((!want_counts && !want_tail) || !ids || T <= 0 || k <= 0 || layer < 0 || layer >= layers || experts <= 0)
            return;
        if (n_layers != layers || n_expert != experts) {
            clear();
            n_layers = layers;
            n_expert = experts;
        }
        if (want_counts) {
            if (counts.empty()) counts.assign((size_t) layers * (size_t) experts, 0u);
            const size_t base = (size_t) layer * (size_t) experts;
            const int total = T * k;
            for (int r = 0; r < total; ++r) {
                const int32_t e = ids[r];
                if (e >= 0 && e < experts) ++counts[base + (size_t) e];
            }
        }
        if (want_tail) {
            if (tail_ids.empty()) {
                tail_ids.resize((size_t) layers);
                tail_k.assign((size_t) layers, 0);
            }
            auto& dst = tail_ids[(size_t) layer];
            if (tail_k[(size_t) layer] != k) {
                dst.clear();
                tail_k[(size_t) layer] = k;
            }
            const int take_t = std::min(T, kTailWarmTokens);
            const int32_t* src = ids + (size_t) (T - take_t) * (size_t) k;
            const size_t take_n = (size_t) take_t * (size_t) k;
            const size_t cap_n = (size_t) kTailWarmTokens * (size_t) k;
            if (take_n >= cap_n) {
                dst.assign(src, src + take_n);
            } else {
                const size_t keep = std::min(dst.size(), cap_n - take_n);
                if (keep < dst.size()) dst.erase(dst.begin(), dst.end() - (ptrdiff_t) keep);
                dst.insert(dst.end(), src, src + take_n);
            }
        }
    }
};

/// Folds accumulated prompt routing counts into `looks` (when non-empty) and `stamp`, then advances `tick` strictly
/// past every updated stamp so subsequent `oldest_slot` queries do not skip prompt-stamped victims as in-flight.
inline void fold_prefill_heat(int n_layers, int n_expert, const std::vector<uint32_t>& counts,
                              std::vector<uint16_t>& looks, std::vector<uint64_t>& stamp, uint64_t& tick) {
    const size_t total = (size_t) n_layers * (size_t) n_expert;
    if (total == 0 || counts.size() < total || stamp.size() < total) return;
    uint32_t max_add = 0;
    const bool has_looks = looks.size() >= total;
    for (size_t i = 0; i < total; ++i) {
        const uint32_t c = counts[i];
        if (c == 0) continue;
        const uint32_t add = std::min(c, kCatchupCountCap);
        if (has_looks) looks[i] = (uint16_t) std::min<uint32_t>(65535u, (uint32_t) looks[i] + add);
        stamp[i] = tick + (uint64_t) add;
        if (add > max_add) max_add = add;
    }
    if (max_add > 0) tick += (uint64_t) max_add + 1u;
}

struct CatchupStats {
    int swaps = 0;
    int rounds = 0;
    bool budget_hit = false;
    bool cancelled = false;
};

/// Runs bounded round-robin catch-up swaps across layers, promoting each layer's hottest eligible off-VRAM experts
/// into its coldest fitting VRAM slots until all layers converge, `budget_ms` elapses, or `is_cancelled()` fires.
/// `victim_count(layer, expert)` returns:
///   - `< -1`: no fitting victim slot exists for this expert (skip candidate)
///   - `-1`: an empty fitting slot is available (always promote)
///   - `>= 0`: the coldest fitting slot holds an expert with this prompt count (promote only if strictly hotter)
template <class EligibleFn, class VictimCountFn, class SwapFn, class FlushFn, class ElapsedMsFn, class CancelFn>
CatchupStats run_catchup_rounds(int n_layers, int n_expert, const std::vector<uint32_t>& counts, int budget_ms,
                                int batch_size, EligibleFn&& is_eligible, VictimCountFn&& victim_count,
                                SwapFn&& do_swap, FlushFn&& flush_batch, ElapsedMsFn&& elapsed_ms,
                                CancelFn&& is_cancelled) {
    CatchupStats st;
    if (n_layers <= 0 || n_expert <= 0 || counts.size() < (size_t) n_layers * (size_t) n_expert) return st;
    if (is_cancelled()) {
        st.cancelled = true;
        return st;
    }
    if (budget_ms <= 0) {
        st.budget_hit = true;
        return st;
    }

    std::vector<std::vector<int32_t>> cands((size_t) n_layers);
    bool any = false;
    for (int l = 0; l < n_layers; ++l) {
        const size_t base = (size_t) l * (size_t) n_expert;
        auto& cl = cands[(size_t) l];
        for (int e = 0; e < n_expert; ++e) {
            if (counts[base + (size_t) e] > 0 && is_eligible(l, e)) cl.push_back(e);
        }
        if (cl.empty()) continue;
        std::sort(cl.begin(), cl.end(), [&](int32_t a, int32_t b) {
            const uint32_t ca = counts[base + (size_t) a], cb = counts[base + (size_t) b];
            return ca != cb ? ca > cb : a < b;
        });
        any = true;
    }
    if (!any) return st;

    const int eff_batch = std::max(batch_size, 1);
    std::vector<size_t> cursor((size_t) n_layers, 0);
    int in_batch = 0;
    auto flush_if_needed = [&] {
        if (in_batch > 0) {
            flush_batch();
            in_batch = 0;
        }
    };

    for (;;) {
        if (is_cancelled()) {
            st.cancelled = true;
            flush_if_needed();
            return st;
        }
        if (elapsed_ms() >= (double) budget_ms) {
            st.budget_hit = true;
            flush_if_needed();
            return st;
        }

        bool round_progress = false;
        for (int l = 0; l < n_layers; ++l) {
            if (is_cancelled()) {
                st.cancelled = true;
                flush_if_needed();
                return st;
            }
            if (elapsed_ms() >= (double) budget_ms) {
                st.budget_hit = true;
                flush_if_needed();
                return st;
            }
            const auto& cl = cands[(size_t) l];
            size_t& cur = cursor[(size_t) l];
            const size_t base = (size_t) l * (size_t) n_expert;
            while (cur < cl.size()) {
                const int32_t e = cl[cur++];
                if (!is_eligible(l, e)) continue;
                const int64_t vc = victim_count(l, e);
                if (vc < -1) continue;   // no fitting slot for this expert's size
                if (vc >= 0 && (int64_t) counts[base + (size_t) e] <= vc) {
                    cur = cl.size();     // remaining candidates in this layer are no hotter
                    break;
                }
                if (do_swap(l, e)) {
                    ++st.swaps;
                    ++in_batch;
                    round_progress = true;
                    if (in_batch >= eff_batch) {
                        flush_if_needed();
                        if (is_cancelled()) {
                            st.cancelled = true;
                            return st;
                        }
                        if (elapsed_ms() >= (double) budget_ms) {
                            st.budget_hit = true;
                            return st;
                        }
                    }
                    break;   // at most one swap per layer per round
                }
            }
        }
        flush_if_needed();
        if (!round_progress) break;
        ++st.rounds;
    }
    return st;
}

/// True when OS page-cache warming is useful and permitted: SSD-backed pack (`file_homes > 0`), tier not frozen,
/// reads do not bypass the OS page cache (`!reads_open || !reads_unbuffered`), and a file handle or mapping exists.
inline bool tail_warm_eligible(int file_homes, bool frozen, bool reads_open, bool reads_unbuffered, bool has_backing) {
    return file_homes > 0 && !frozen && (!reads_open || !reads_unbuffered) && has_backing;
}

/// Maximum bytes the background tail warmer may advise into the OS page cache: `min(32 GiB, (avail - margin) / 2)`.
inline uint64_t tail_warm_budget_bytes(uint64_t avail_ram, uint64_t margin_bytes = kTailWarmMinMarginBytes) {
    if (avail_ram <= margin_bytes) return 0;
    return std::min<uint64_t>(kTailWarmMaxBytes, (avail_ram - margin_bytes) / 2u);
}

struct TailWarmItem {
    uint64_t off = 0;
    uint64_t bytes = 0;
    const void* mapped = nullptr;
};

/// Builds a deduplicated, reverse-order (last prompt token first) list of file-only expert ranges to warm.
template <class IsFileOnlyFn, class RangeOfFn>
std::vector<TailWarmItem> build_tail_warm_plan(const PrefillRouteAccumulator& acc, IsFileOnlyFn&& is_file_only,
                                               RangeOfFn&& range_of) {
    std::vector<TailWarmItem> out;
    if (!acc.has_tail() || acc.n_layers <= 0 || acc.n_expert <= 0) return out;
    int max_tok = 0;
    for (int l = 0; l < acc.n_layers; ++l) {
        const int k = acc.tail_k[(size_t) l];
        if (k > 0) max_tok = std::max(max_tok, (int) (acc.tail_ids[(size_t) l].size() / (size_t) k));
    }
    if (max_tok <= 0) return out;

    std::vector<uint8_t> seen((size_t) acc.n_layers * (size_t) acc.n_expert, 0u);
    for (int d = 0; d < max_tok; ++d) {
        for (int l = 0; l < acc.n_layers; ++l) {
            const int k = acc.tail_k[(size_t) l];
            if (k <= 0) continue;
            const auto& ids = acc.tail_ids[(size_t) l];
            const int n_tok = (int) (ids.size() / (size_t) k);
            const int t = n_tok - 1 - d;
            if (t < 0) continue;
            const size_t base = (size_t) l * (size_t) acc.n_expert;
            for (int j = 0; j < k; ++j) {
                const int32_t e = ids[(size_t) t * (size_t) k + (size_t) j];
                if (e < 0 || e >= acc.n_expert) continue;
                if (seen[base + (size_t) e]) continue;
                seen[base + (size_t) e] = 1u;
                if (!is_file_only(l, e)) continue;
                const TailWarmItem item = range_of(l, e);
                if (item.bytes > 0) out.push_back(item);
            }
        }
    }
    return out;
}

struct TailWarmStats {
    uint64_t advised_bytes = 0;
    size_t advised_count = 0;
    size_t skipped_resident = 0;
    bool cancelled = false;
    bool budget_hit = false;
};

/// Advises ranges in `plan` into the OS page cache up to `budget_bytes`, skipping already-resident ranges and
/// stopping immediately if `is_cancelled()` returns true.
template <class IsResidentFn, class AdviseFn, class IsCancelledFn>
TailWarmStats execute_tail_warm(const std::vector<TailWarmItem>& plan, uint64_t budget_bytes,
                                IsResidentFn&& is_resident, AdviseFn&& advise, IsCancelledFn&& is_cancelled) {
    TailWarmStats st;
    if (budget_bytes == 0 || plan.empty()) return st;
    for (const TailWarmItem& item : plan) {
        if (is_cancelled()) {
            st.cancelled = true;
            break;
        }
        if (item.bytes == 0) continue;
        if (is_resident(item)) {
            ++st.skipped_resident;
            continue;
        }
        if (st.advised_bytes + item.bytes > budget_bytes) {
            st.budget_hit = true;
            break;
        }
        advise(item);
        st.advised_bytes += item.bytes;
        ++st.advised_count;
    }
    return st;
}

}  // namespace basalt::core

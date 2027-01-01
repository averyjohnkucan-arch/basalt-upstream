// src/model/multi_gpu.cpp - see include/basalt/model/multi_gpu.hpp.
#include "basalt/model/multi_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace basalt::model {

namespace {

std::vector<double> normalized(const std::vector<double>& w) {
    double sum = 0;
    bool known = !w.empty();
    for (double v : w) {
        known = known && v > 0;
        sum += v;
    }
    std::vector<double> out(w.size(), w.empty() ? 0.0 : 1.0 / (double) w.size());
    if (known)
        for (size_t i = 0; i < w.size(); ++i) out[i] = w[i] / sum;
    return out;
}

std::string share_text(double v) {
    char b[16];
    std::snprintf(b, sizeof b, "%.2f", v);
    return b;
}

// "RTX 5060 Ti (nvidia-smi 1)"
std::string card_name(const GpuCards::Card& c) {
    return (c.info.name.empty() ? std::string("GPU") : c.info.name) +
           (c.info.smi >= 0 ? " (nvidia-smi " + std::to_string(c.info.smi) + ")" : std::string());
}

// The byte-share cut left a card short of room. `first` becomes the cut that fits whose boundaries sit nearest it. Every
// card still holds at least one layer. False when no cut fits (`first` is left as it was).
bool nearest_fit(int L, size_t n, const std::vector<uint64_t>& below, const std::vector<uint64_t>& fixed,
                 const std::vector<uint64_t>& room, const std::vector<int>& prefer, std::vector<int>& first) {
    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<std::vector<int64_t>> dp(n + 1, std::vector<int64_t>((size_t) L + 1, INF));
    std::vector<std::vector<int>> prev(n + 1, std::vector<int>((size_t) L + 1, -1));
    auto fits = [&](size_t card, int a, int e) {
        return fixed[card] + below[(size_t) e] - below[(size_t) a] <= room[card];
    };
    for (int end = 1; end <= L - (int) n + 1; ++end)
        if (fits(0, 0, end)) dp[1][(size_t) end] = 0;
    for (size_t k = 2; k <= n; ++k) {
        const int end_hi = k == n ? L : L - (int) (n - k);
        for (int end = (int) k; end <= end_hi; ++end) {
            if (k == n && end != L) continue;
            for (int start = (int) k - 1; start < end; ++start) {
                if (dp[k - 1][(size_t) start] >= INF || !fits(k - 1, start, end)) continue;
                const int d = start - prefer[k - 1];
                const int64_t cost = dp[k - 1][(size_t) start] + (d < 0 ? -d : d);
                if (cost < dp[k][(size_t) end]) {
                    dp[k][(size_t) end] = cost;
                    prev[k][(size_t) end] = start;
                }
            }
        }
    }
    if (dp[n][(size_t) L] >= INF) return false;
    std::vector<int> got(n, 0);
    for (size_t k = n, end = (size_t) L; k >= 2; --k) {
        const int start = prev[k][end];
        got[k - 1] = start;
        end = (size_t) start;
    }
    first = std::move(got);
    return true;
}

// the mode's name as the settings spell it (gpu_select.cpp's, which this library does not link)
const char* mode_name(program::GpuMode m) {
    return m == program::GpuMode::Peer ? "peer" : m == program::GpuMode::Split ? "split" : m == program::GpuMode::Tensor ? "tensor" : "";
}

bool cards_vram_matched(const GpuCards::Card& a, const GpuCards::Card& b) {
    if (a.info.vram > 0 && b.info.vram > 0) return same_kind_vram(a.info.vram, b.info.vram);
    if (a.free > 0 && b.free > 0) return same_kind_vram(a.free, b.free);
    return true;
}

uint64_t card_vram_for_msg(const GpuCards::Card& k) {
    return k.info.vram > 0 ? k.info.vram : k.free;
}

struct PairMatchCost {
    int vram_mismatches = 0;
    int non_p2p = 0;
    int total_rank = 0;
    int max_rank = 0;
    std::vector<int> order;

    bool operator<(const PairMatchCost& o) const {
        if (vram_mismatches != o.vram_mismatches) return vram_mismatches < o.vram_mismatches;
        if (non_p2p != o.non_p2p) return non_p2p < o.non_p2p;
        if (total_rank != o.total_rank) return total_rank < o.total_rank;
        if (max_rank != o.max_rank) return max_rank < o.max_rank;
        return order < o.order;
    }
};

constexpr int kUnknownP2pRank = 1000;

bool nearest_fit_allowed(int L, size_t P, const std::vector<uint64_t>& below, const std::vector<uint64_t>& fixed,
                         const std::vector<uint64_t>& room, const std::vector<int>& allowed,
                         const std::vector<int>& prefer, std::vector<int>& first) {
    // Nodes are boundary layers: 0, allowed[0..m-1], L.
    std::vector<int> nodes;
    nodes.reserve(allowed.size() + 2);
    nodes.push_back(0);
    for (int b : allowed) nodes.push_back(b);
    nodes.push_back(L);
    const size_t M = nodes.size();
    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<std::vector<int64_t>> dp(P + 1, std::vector<int64_t>(M, INF));
    std::vector<std::vector<int>> prev(P + 1, std::vector<int>(M, -1));
    auto fits = [&](size_t p, int a, int e) {
        return a < e && fixed[p] + below[(size_t) e] - below[(size_t) a] <= room[p];
    };
    for (size_t j = 1; j + 1 < M; ++j)
        if (fits(0, 0, nodes[j])) dp[1][j] = 0;
    for (size_t k = 2; k <= P; ++k) {
        const size_t j_lo = k == P ? M - 1 : k;
        const size_t j_hi = k == P ? M - 1 : M - 1 - (P - k);
        for (size_t j = j_lo; j <= j_hi; ++j) {
            for (size_t i = k - 1; i < j; ++i) {
                if (dp[k - 1][i] >= INF || !fits(k - 1, nodes[i], nodes[j])) continue;
                const int d = nodes[i] - prefer[k - 1];
                const int64_t cost = dp[k - 1][i] + (d < 0 ? -d : d);
                if (cost < dp[k][j]) {
                    dp[k][j] = cost;
                    prev[k][j] = (int) i;
                }
            }
        }
    }
    if (dp[P][M - 1] >= INF) return false;
    std::vector<int> got(P, 0);
    for (size_t k = P, j = M - 1; k >= 2; --k) {
        const int i = prev[k][j];
        got[k - 1] = nodes[(size_t) i];
        j = (size_t) i;
    }
    first = std::move(got);
    return true;
}

}  // namespace

std::vector<int> GpuCards::peers() const {
    std::vector<int> out;
    for (size_t i = 1; i < cards.size(); ++i) out.push_back(cards[i].device);
    return out;
}

Shares shares_for(const GpuCards& c, ShareUse use) {
    Shares s;
    if (!c.given.empty() && c.given.size() == c.cards.size()) {
        s.of = c.given;
        s.from = "gpu-share";
        return s;
    }
    std::vector<double> w;
    for (const GpuCards::Card& k : c.cards) w.push_back(use == ShareUse::Stages ? k.info.mem_gbps : (double) k.free);
    bool known = !w.empty();
    for (double v : w) known = known && v > 0;
    s.of = normalized(w);
    s.from = !known ? "equal" : use == ShareUse::Stages ? "bandwidth" : "free VRAM";
    return s;
}

std::vector<double> peer_shares(const GpuCards& c, ShareUse use) {
    const Shares s = shares_for(c, use);
    if (s.of.size() < 2) return {};
    return normalized(std::vector<double>(s.of.begin() + 1, s.of.end()));
}

std::string gib(uint64_t bytes) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f GiB", (double) bytes / 1073741824.0);
    return b;
}

std::string cut_layers(const SplitCut& cut, size_t i, int n_layers) {
    const int a = cut.first[i], e = i + 1 < cut.first.size() ? cut.first[i + 1] : n_layers;
    return "layers " + std::to_string(a) + "-" + std::to_string(e - 1);
}

SplitCut split_cut(const GpuCards& c, const SplitSpec& s) {
    SplitCut cut;
    const size_t n = c.cards.size();
    const int L = (int) s.layer.size();
    auto fixed = [&](size_t i) { return i < s.fixed.size() ? s.fixed[i] : 0; };
    auto room = [&](size_t i) { return i < s.room.size() ? s.room[i] : 0; };
    if (n < 2 || L < (int) n) {
        cut.error = "gpu-mode split: " + std::to_string(L) + " layers over " + std::to_string(n) + " cards";
        return cut;
    }
    std::vector<uint64_t> below((size_t) L + 1, 0);
    for (int l = 0; l < L; ++l) below[(size_t) l + 1] = below[(size_t) l] + s.layer[(size_t) l];
    const Shares sh = shares_for(c, ShareUse::Split);
    cut.first.assign(n, 0);
    if (c.diag_cut > 0) {
        if (n != 2 || c.diag_cut >= L) {
            cut.error = "--diag-gpu-cut " + std::to_string(c.diag_cut) + ": expected a layer from 1 to " + std::to_string(L - 1) +
                        " with two cards";
            return cut;
        }
        cut.first[1] = c.diag_cut;
    } else if (c.main_first && sh.from != "gpu-share") {
        // each card in turn takes the layers its room holds, leaving every card after it one at least
        for (size_t i = 0; i + 1 < n; ++i) {
            int e = cut.first[i] + 1;
            while (e < L - (int) (n - 1 - i) && fixed(i) + below[(size_t) e + 1] - below[(size_t) cut.first[i]] <= room(i)) ++e;
            cut.first[i + 1] = e;
        }
    } else {
        uint64_t total = below[(size_t) L];
        for (size_t i = 0; i < n; ++i) total += fixed(i);
        double want = 0;
        uint64_t fixed_upto = 0;
        auto nothing = [&](size_t i) {
            cut.error = "gpu-mode split: " + c.cards[i].label + " would hold nothing: its share " + share_text(sh.of[i]) + " (" +
                        sh.from + ") is less than a layer; raise its gpu-share or leave it out of gpu";
            return cut;
        };
        for (size_t i = 0; i + 1 < n; ++i) {
            // card i ends where cards 0..i come nearest their shares of every card's bytes, fixed included
            want += sh.of[i] * (double) total;
            fixed_upto += fixed(i);
            int best = cut.first[i];
            double best_off = -1;
            for (int b = cut.first[i]; b <= L; ++b) {
                const double off = std::fabs((double) (fixed_upto + below[(size_t) b]) - want);
                if (best_off < 0 || off < best_off) {
                    best_off = off;
                    best = b;
                }
            }
            if (best == cut.first[i]) return nothing(i);
            if (best == L) return nothing(i + 1);
            cut.first[i + 1] = best;
        }
        // the share's cut, the same one two cards already used. When a card's part does not fit, take the nearest cut
        // that does. gpu-share asked for its own division: a part that does not fit stays refused.
        if (sh.from != "gpu-share") {
            bool fits_now = true;
            for (size_t i = 0; i < n && fits_now; ++i) {
                const int e = i + 1 < n ? cut.first[i + 1] : L;
                if (fixed(i) + below[(size_t) e] - below[(size_t) cut.first[i]] > room(i)) fits_now = false;
            }
            if (!fits_now) {
                std::vector<uint64_t> fx(n), rm(n);
                for (size_t i = 0; i < n; ++i) {
                    fx[i] = fixed(i);
                    rm[i] = room(i);
                }
                std::vector<int> moved = cut.first;
                if (nearest_fit(L, n, below, fx, rm, cut.first, moved)) cut.first = std::move(moved);
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        const int e = i + 1 < n ? cut.first[i + 1] : L;
        cut.need.push_back(fixed(i) + below[(size_t) e] - below[(size_t) cut.first[i]]);
    }
    for (size_t i = 0; i < n; ++i)
        if (cut.need[i] > room(i)) {
            cut.error = "gpu-mode split: " + c.cards[i].label + " takes " + cut_layers(cut, i, L) +
                        (c.diag_cut > 0                              ? " at --diag-gpu-cut " + std::to_string(c.diag_cut)
                         : c.main_first && sh.from != "gpu-share" ? std::string(" with the cards before it full")
                                                                  : " at share " + share_text(sh.of[i])) +
                        " and needs " + gib(cut.need[i]) + ", " + gib(room(i)) +
                        " free; lower its gpu-share, max-context or parallel";
            return cut;
        }
    return cut;
}

std::vector<int> deal_experts(const std::vector<uint64_t>& bytes, const std::vector<uint64_t>& room,
                              const std::vector<double>& shares) {
    std::vector<int> owner(bytes.size(), -1);
    const size_t n = room.size();
    std::vector<uint64_t> used(n, 0);
    std::vector<int64_t> taken(n, 0);
    std::vector<bool> open(n, true);
    for (size_t i = 0; i < bytes.size(); ++i) {
        // the least loaded open peer for its share takes it; one it no longer fits closes, and the next is asked
        for (;;) {
            int best = -1;
            double best_load = 0;
            for (size_t t = 0; t < n; ++t) {
                if (!open[t]) continue;
                const double share = t < shares.size() && shares[t] > 0 ? shares[t] : 1.0 / (double) n;
                const double load = (double) taken[t] / share;
                if (best < 0 || load < best_load) {
                    best = (int) t;
                    best_load = load;
                }
            }
            if (best < 0) return owner;
            const size_t b = (size_t) best;
            if (used[b] + bytes[i] > room[b]) {
                open[b] = false;
                continue;
            }
            owner[i] = best;
            used[b] += bytes[i];
            ++taken[b];
            break;
        }
    }
    return owner;
}

std::string peer_holds_nothing(const GpuCards& c, size_t card, const std::string& why) {
    const std::string label = card < c.cards.size() ? c.cards[card].label : "GPU " + std::to_string(card);
    return "gpu-mode peer: " + label + " would hold nothing: " + why +
           (c.cards.size() == 2 ? "; use gpu " + std::to_string(c.cards[0].index) : std::string("; leave it out of gpu"));
}

std::vector<int> stage_cuts(const GpuCards& c, int n_layers, int lo) {
    const size_t n = c.cards.size();
    std::vector<int> first(n, 0);
    if (n < 2) return first;
    const Shares sh = shares_for(c, ShareUse::Stages);
    double cum = 0;
    for (size_t i = 1; i < n; ++i) {
        cum += sh.of[i - 1];
        const int floor = std::max(first[i - 1] + 1, i == 1 ? std::max(lo, 1) : 0);
        const int ceil = n_layers - (int) (n - i);
        first[i] = std::clamp((int) std::lround(cum * (double) n_layers), floor, std::max(floor, ceil));
    }
    return first;
}

std::vector<int> validate_drafter_gpus(const GpuCards& c, const std::vector<int>& explicit_devices, std::string& err) {
    err.clear();
    if (explicit_devices.empty()) {
        err = "drafter GPU list is empty";
        return {};
    }
    std::vector<int> resolved;
    resolved.reserve(explicit_devices.size());
    std::vector<bool> seen(c.cards.size(), false);
    for (int dev : explicit_devices) {
        if (dev < 0) {
            err = "drafter GPU " + std::to_string(dev) + " is negative";
            return {};
        }
        int match = -1;
        for (size_t i = 0; i < c.cards.size(); ++i) {
            if (c.cards[i].device == dev) {
                match = (int) i;
                break;
            }
        }
        if (match < 0) {
            err = "drafter GPU " + std::to_string(dev) + " is not among the " + std::to_string(c.cards.size()) +
                  " selected GPU(s)";
            return {};
        }
        if (seen[(size_t) match]) {
            err = "drafter GPU " + std::to_string(dev) + " is listed more than once";
            return {};
        }
        seen[(size_t) match] = true;
        resolved.push_back(match);
    }
    return resolved;
}

DrafterPlacement choose_drafter_gpu(const GpuCards& c, const std::vector<uint64_t>& free_after_split,
                                    const std::vector<uint64_t>& drafter_bytes,
                                    const std::vector<uint64_t>& min_headroom, int explicit_device, int prefer_card) {
    DrafterPlacement out;
    if (c.cards.empty()) return out;
    if (explicit_device >= 0) {
        std::string err;
        const std::vector<int> idx = validate_drafter_gpus(c, {explicit_device}, err);
        if (idx.empty()) {
            out.error = std::move(err);
            return out;
        }
        out.card = idx[0];
        out.device = c.cards[(size_t) out.card].device;
        return out;
    }
    const int pref = std::clamp(prefer_card, 0, (int) c.cards.size() - 1);
    if (c.cards.size() == 1 || c.diag_same) {
        out.card = pref;
        out.device = c.cards[(size_t) pref].device;
        return out;
    }
    int best = -1;
    uint64_t best_rem = 0;
    for (size_t i = 0; i < c.cards.size(); ++i) {
        const uint64_t free_b = i < free_after_split.size() ? free_after_split[i] : c.cards[i].free;
        const uint64_t need_b =
            i < drafter_bytes.size() ? drafter_bytes[i] : (drafter_bytes.empty() ? 0 : drafter_bytes[0]);
        const uint64_t head_b = i < min_headroom.size() ? min_headroom[i] : 0;
        if (need_b > free_b || head_b > free_b - need_b) continue;
        const uint64_t rem = free_b - need_b;
        const bool better = best < 0 || rem > best_rem || (rem == best_rem && (int) i == pref);
        if (better) {
            best = (int) i;
            best_rem = rem;
        }
    }
    out.card = best >= 0 ? best : pref;
    out.device = c.cards[(size_t) out.card].device;
    return out;
}

std::string gpu_start_line(const GpuCards& c) {
    if (c.cards.empty()) return "gpus: none";
    if (c.cards.size() == 1) return "gpus: " + card_name(c.cards[0]);
    const char* mode = mode_name(c.mode);
    Shares sh;
    if (c.mode == program::GpuMode::Peer) sh = shares_for(c, ShareUse::Stages);
    else if (c.mode == program::GpuMode::Split) sh = shares_for(c, ShareUse::Split);
    else if (!c.given.empty()) sh = shares_for(c, ShareUse::Split);
    else sh = {std::vector<double>(c.cards.size(), 1.0 / (double) c.cards.size()), "equal"};
    std::string line = std::string("gpus: ") + mode;
    if (c.mode == program::GpuMode::Split && c.main_first && c.given.empty()) {   // the cut comes with the layers' bytes
        for (size_t i = 0; i < c.cards.size(); ++i) line += "; " + card_name(c.cards[i]) + (i == 0 ? " main" : " split");
        return line + " (main card first)";
    }
    for (size_t i = 0; i < c.cards.size(); ++i)
        line += "; " + card_name(c.cards[i]) + (i == 0 ? " main" : std::string(" ") + mode) + ", share " + share_text(sh.of[i]);
    return line + " (" + sh.from + ")";
}

std::string gpu_parts_line(const GpuCards& c, const std::vector<std::string>& parts) {
    std::string line;
    for (size_t i = 0; i < c.cards.size() && i < parts.size(); ++i)
        if (!parts[i].empty())
            line += (line.empty() ? "gpus: " : "; ") + (c.cards[i].info.name.empty() ? std::string("GPU") : c.cards[i].info.name) + " " +
                    parts[i];
    return line;
}

bool same_kind_vram(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return true;
    const uint64_t hi = std::max(a, b);
    const uint64_t lo = std::min(a, b);
    return (double) (hi - lo) <= (double) hi * kSameKindVramTol;
}

NvlinkPairOrder order_nvlink_pairs(const GpuCards& c, const core::PeerTopology& topo) {
    NvlinkPairOrder out;
    const size_t n = c.cards.size();
    if (n < 2 || (n % 2) != 0) {
        out.error = "hybrid TP-2 pairing requires an even number of GPUs (at least 2), got " + std::to_string(n);
        return out;
    }

    auto edge_info = [&](int a, int b, bool& matched, bool& has_p2p, int& rank_cost) {
        matched = cards_vram_matched(c.cards[(size_t) a], c.cards[(size_t) b]);
        has_p2p = topo.symmetric_peer(a, b);
        const int r = has_p2p ? topo.symmetric_rank(a, b) : -1;
        rank_cost = has_p2p ? (r >= 0 ? r : kUnknownP2pRank) : 0;
    };

    std::vector<int> best_order;
    if (n <= 12) {
        bool have_best = false;
        PairMatchCost best;
        PairMatchCost cur;
        cur.order.reserve(n);
        std::vector<uint8_t> used(n, 0);

        auto dfs = [&](auto&& self) -> void {
            size_t first = 0;
            while (first < n && used[first]) ++first;
            if (first == n) {
                if (!have_best || cur < best) {
                    best = cur;
                    have_best = true;
                }
                return;
            }
            used[first] = 1;
            for (size_t second = first + 1; second < n; ++second) {
                if (used[second]) continue;
                used[second] = 1;
                bool matched = true, has_p2p = false;
                int rank_cost = 0;
                edge_info((int) first, (int) second, matched, has_p2p, rank_cost);

                const int prev_max = cur.max_rank;
                if (!matched) ++cur.vram_mismatches;
                if (!has_p2p) ++cur.non_p2p;
                cur.total_rank += rank_cost;
                if (has_p2p && rank_cost > cur.max_rank) cur.max_rank = rank_cost;
                cur.order.push_back((int) first);
                cur.order.push_back((int) second);

                self(self);

                cur.order.pop_back();
                cur.order.pop_back();
                cur.max_rank = prev_max;
                cur.total_rank -= rank_cost;
                if (!has_p2p) --cur.non_p2p;
                if (!matched) --cur.vram_mismatches;
                used[second] = 0;
            }
            used[first] = 0;
        };
        dfs(dfs);
        best_order = std::move(best.order);
    } else {
        std::vector<uint8_t> used(n, 0);
        best_order.reserve(n);
        for (size_t first = 0; first < n; ++first) {
            if (used[first]) continue;
            used[first] = 1;
            int pick = -1;
            int best_vm = 2, best_np = 2, best_rc = std::numeric_limits<int>::max();
            for (size_t second = first + 1; second < n; ++second) {
                if (used[second]) continue;
                bool matched = true, has_p2p = false;
                int rank_cost = 0;
                edge_info((int) first, (int) second, matched, has_p2p, rank_cost);
                const int vm = matched ? 0 : 1;
                const int np = has_p2p ? 0 : 1;
                if (pick < 0 || vm < best_vm || (vm == best_vm && np < best_np) ||
                    (vm == best_vm && np == best_np && rank_cost < best_rc)) {
                    pick = (int) second;
                    best_vm = vm;
                    best_np = np;
                    best_rc = rank_cost;
                }
            }
            used[(size_t) pick] = 1;
            best_order.push_back((int) first);
            best_order.push_back(pick);
        }
    }

    out.order = std::move(best_order);
    for (size_t i = 0; i < n; ++i) {
        if (out.order[i] != (int) i) {
            out.reordered = true;
            break;
        }
    }

    out.pairs.reserve(n / 2);
    for (size_t i = 0; i < n; i += 2) {
        const int a = out.order[i];
        const int b = out.order[i + 1];
        const GpuCards::Card& ca = c.cards[(size_t) a];
        const GpuCards::Card& cb = c.cards[(size_t) b];
        NvlinkPairOrder::Pair p;
        p.a = a;
        p.b = b;
        p.has_p2p = topo.symmetric_peer(a, b);
        p.perf_rank = p.has_p2p ? topo.symmetric_rank(a, b) : -1;
        p.min_free = std::min(ca.free, cb.free);
        p.min_vram = std::min(ca.info.vram, cb.info.vram);
        p.vram_matched = cards_vram_matched(ca, cb);
        out.pairs.push_back(p);
        if (!p.vram_matched && out.error.empty()) {
            const std::string la = ca.label.empty() ? "GPU " + std::to_string(a) : ca.label;
            const std::string lb = cb.label.empty() ? "GPU " + std::to_string(b) : cb.label;
            out.error = "hybrid TP-2 pair " + std::to_string(i / 2) + ": " + la + " (" + gib(card_vram_for_msg(ca)) +
                        ") and " + lb + " (" + gib(card_vram_for_msg(cb)) + ") differ by more than 0.5% VRAM";
        }
    }
    return out;
}

HybridSplitPlan plan_hybrid_split_tp2(const GpuCards& c, const core::PeerTopology& topo, const HybridSplitSpec& spec) {
    HybridSplitPlan plan;
    plan.topology = order_nvlink_pairs(c, topo);
    if (!plan.topology.error.empty()) {
        plan.error = plan.topology.error;
        return plan;
    }

    const size_t P = plan.topology.pairs.size();
    const int L = (int) spec.layer.size();
    if (L < (int) P) {
        plan.error = "hybrid split x TP-2: " + std::to_string(L) + " layers over " + std::to_string(P) + " TP-2 pairs";
        return plan;
    }

    std::vector<uint64_t> below((size_t) L + 1, 0);
    for (int l = 0; l < L; ++l) below[(size_t) l + 1] = below[(size_t) l] + spec.layer[(size_t) l];

    auto card_room = [&](int idx) -> uint64_t {
        if (spec.card_room.size() == c.cards.size()) return spec.card_room[(size_t) idx];
        return c.cards[(size_t) idx].free;
    };

    std::vector<uint64_t> fixed(P, 0);
    plan.pair_room.assign(P, 0);
    for (size_t p = 0; p < P; ++p) {
        const auto& pr = plan.topology.pairs[p];
        plan.pair_room[p] = std::min(card_room(pr.a), card_room(pr.b));
        fixed[p] = p < spec.pair_fixed.size() ? spec.pair_fixed[p] : 0;
    }

    const bool user_given = !c.given.empty() && c.given.size() == c.cards.size();
    std::vector<double> w(P, 0.0);
    if (user_given) {
        for (size_t p = 0; p < P; ++p) {
            const auto& pr = plan.topology.pairs[p];
            w[p] = c.given[(size_t) pr.a] + c.given[(size_t) pr.b];
        }
    } else {
        bool all_room = true;
        for (size_t p = 0; p < P; ++p) {
            w[p] = (double) plan.pair_room[p];
            all_room = all_room && plan.pair_room[p] > 0;
        }
        if (!all_room) {
            for (size_t p = 0; p < P; ++p) w[p] = (double) plan.topology.pairs[p].min_vram;
        }
    }
    plan.pair_shares = normalized(w);

    auto pair_label = [&](size_t p) -> std::string {
        const auto& pr = plan.topology.pairs[p];
        const std::string la = c.cards[(size_t) pr.a].label.empty() ? "GPU " + std::to_string(pr.a) : c.cards[(size_t) pr.a].label;
        const std::string lb = c.cards[(size_t) pr.b].label.empty() ? "GPU " + std::to_string(pr.b) : c.cards[(size_t) pr.b].label;
        return "TP-2 pair " + std::to_string(p) + " (" + la + " + " + lb + ")";
    };

    if (P == 1) {
        plan.pair_first = {0};
        plan.pair_need = {fixed[0] + below[(size_t) L]};
        if (plan.pair_need[0] > plan.pair_room[0]) {
            plan.error = "hybrid split x TP-2: " + pair_label(0) + " takes layers 0-" + std::to_string(L - 1) +
                         " and needs " + gib(plan.pair_need[0]) + ", " + gib(plan.pair_room[0]) + " free";
        }
        return plan;
    }

    std::vector<int> allowed;
    if (spec.allowed_cuts.empty()) {
        allowed.reserve((size_t) (L - 1));
        for (int b = 1; b < L; ++b) allowed.push_back(b);
    } else {
        for (int b : spec.allowed_cuts)
            if (b > 0 && b < L) allowed.push_back(b);
        std::sort(allowed.begin(), allowed.end());
        allowed.erase(std::unique(allowed.begin(), allowed.end()), allowed.end());
    }
    if (allowed.size() < P - 1) {
        plan.error = "hybrid split x TP-2: not enough allowed cut boundaries (" + std::to_string(allowed.size()) +
                     ") for " + std::to_string(P) + " TP-2 pairs";
        return plan;
    }

    auto is_allowed = [&](int b) { return std::binary_search(allowed.begin(), allowed.end(), b); };
    auto fits_all = [&](const std::vector<int>& first) {
        for (size_t p = 0; p < P; ++p) {
            const int e = p + 1 < P ? first[p + 1] : L;
            if (first[p] >= e) return false;
            if (fixed[p] + below[(size_t) e] - below[(size_t) first[p]] > plan.pair_room[p]) return false;
        }
        return true;
    };

    if (P == 2 && !user_given && spec.preferred_cut > 0 && spec.preferred_cut < L && is_allowed(spec.preferred_cut)) {
        std::vector<int> cand = {0, spec.preferred_cut};
        if (fits_all(cand)) {
            plan.pair_first = std::move(cand);
            plan.used_preferred_cut = true;
        }
    }

    if (plan.pair_first.empty()) {
        uint64_t total = below[(size_t) L];
        for (size_t p = 0; p < P; ++p) total += fixed[p];
        plan.pair_first.assign(P, 0);
        double want = 0.0;
        uint64_t fixed_upto = 0;
        for (size_t p = 0; p + 1 < P; ++p) {
            want += plan.pair_shares[p] * (double) total;
            fixed_upto += fixed[p];
            const size_t remain_cuts = P - 2 - p;
            int best = -1;
            double best_off = -1.0;
            for (size_t idx = 0; idx + remain_cuts < allowed.size(); ++idx) {
                const int b = allowed[idx];
                if (b <= plan.pair_first[p]) continue;
                const double off = std::fabs((double) (fixed_upto + below[(size_t) b]) - want);
                if (best_off < 0.0 || off < best_off) {
                    best_off = off;
                    best = b;
                }
            }
            if (best < 0) {
                plan.error = "hybrid split x TP-2: " + pair_label(p) + " has no valid layer cut";
                return plan;
            }
            plan.pair_first[p + 1] = best;
        }
        if (!user_given && !fits_all(plan.pair_first)) {
            std::vector<int> moved = plan.pair_first;
            if (nearest_fit_allowed(L, P, below, fixed, plan.pair_room, allowed, plan.pair_first, moved))
                plan.pair_first = std::move(moved);
        }
    }

    plan.pair_need.reserve(P);
    for (size_t p = 0; p < P; ++p) {
        const int e = p + 1 < P ? plan.pair_first[p + 1] : L;
        plan.pair_need.push_back(fixed[p] + below[(size_t) e] - below[(size_t) plan.pair_first[p]]);
    }
    for (size_t p = 0; p < P; ++p) {
        if (plan.pair_need[p] > plan.pair_room[p]) {
            const int a = plan.pair_first[p];
            const int e = p + 1 < P ? plan.pair_first[p + 1] : L;
            plan.error = "hybrid split x TP-2: " + pair_label(p) + " takes layers " + std::to_string(a) + "-" +
                         std::to_string(e - 1) + " and needs " + gib(plan.pair_need[p]) + ", " +
                         gib(plan.pair_room[p]) + " free";
            return plan;
        }
    }
    return plan;
}

}  // namespace basalt::model

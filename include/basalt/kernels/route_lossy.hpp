// include/basalt/kernels/route_lossy.hpp - the opt-in routing changes that trade accuracy for fewer missed experts
// (--route-tail-skip, --route-tail-share, --route-prior; basalt/model/route_flags.hpp): which experts the GPUs hold, and the tail skip's rule.
//
// Both change the output, so a model applies them to its decode windows only.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define ROUTE_LOSSY_HD __host__ __device__
#else
#define ROUTE_LOSSY_HD
#endif

namespace basalt::kernels {

/// One layer's residency tables, one per GPU tier ([n_expert]: the expert's slot, or -1 in RAM, or kInFile on disk).
/// A GPU holds an expert when any table has a slot for it.
struct ResidentTabs {
    static constexpr int kMax = 4;
    static constexpr int32_t kInFile = -2;
    const int32_t* t[kMax] = {};
    int n = 0;
    void add(const int32_t* tab) { if (tab != nullptr && n < kMax) t[n++] = tab; }
    ROUTE_LOSSY_HD bool held(int32_t e) const {
        bool in = false;
        for (int q = 0; q < n; ++q) in |= t[q][e] >= 0;
        return in;
    }
};

/// The most window entries (tokens x k) one route_tail_skip call takes.
constexpr int kRouteTailSkipMax = 128;

/// The rank (0-based) of entry i by router weight among its token's k entries: the heavier first, a tie to the lower slot.
ROUTE_LOSSY_HD inline int route_weight_rank(const float* w, int i, int k) {
    const float wi = w[i];
    const int base = i - i % k;
    int rank = 0;
    for (int j = 0; j < k; ++j) {
        const float wj = w[base + j];
        rank += wj > wi || (wj == wi && base + j < i);
    }
    return rank;
}

/// Whether entry i is dropped: its expert `miss`es every GPU and every entry of the window naming that expert is in its
/// token's tail (`tail[j]`: rank R or lower).
ROUTE_LOSSY_HD inline bool route_tail_drop(const int32_t* ids, const uint8_t* tail, int n, int i, bool miss) {
    bool drop = miss;
    for (int j = 0; drop && j < n; ++j)
        if (ids[j] == ids[i] && !tail[j]) drop = false;
    return drop;
}

/// Whether entry i's weight is below `share` of its token's k-entry weight sum while biasing toward ground truth when
/// router weights are close (entries at or above half of the token's top weight, including rank 0, are kept).
/// Non-finite or negative weights, or a non-positive/non-finite sum, are never marked as tail.
ROUTE_LOSSY_HD inline bool route_weight_below_share(const float* w, int i, int k, float share) {
    if (!(share > 0.0f)) return false;
    const float wi = w[i];
    const int base = i - i % k;
    float sum = 0.0f, wmax = 0.0f;
    bool ok = (wi - wi == 0.0f) && wi >= 0.0f;
    for (int j = 0; j < k; ++j) {
        const float wj = w[base + j];
        ok = ok && (wj - wj == 0.0f) && wj >= 0.0f;
        sum += wj;
        if (wj > wmax) wmax = wj;
    }
    if (!ok || !(sum > 0.0f) || !(sum - sum == 0.0f)) return false;
    return route_weight_rank(w, i, k) > 0 && wi < 0.5f * wmax && wi < share * sum;
}

/// --route-tail-skip: an entry whose expert no GPU holds and that every entry naming that expert ranks `rank` or lower by
/// router weight in its token (0-based, of k) gets id -1 and weight 0; the other weights are kept. n_entries <= 128;
/// rank outside 1..k-1 leaves the window as it is.
/// counts (device, optional): [0] entries, [1] entries no GPU holds, [2] entries dropped (added to).
void route_tail_skip(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int rank, int n_expert,
                     unsigned long long* counts, void* stream);

/// --route-tail-share: an entry whose expert no GPU holds and whose every window entry carries less than `ram_share`
/// (in RAM) or `file_share` (on disk, marked ResidentTabs::kInFile in held.t[0]) of its token's router weight sum
/// and less than half of its token's top weight (never dropping a token's rank-0 expert) gets id -1 and weight 0;
/// the other weights are kept. n_entries <= 128.
/// counts (device, optional): [0] entries, [1] entries no GPU holds, [2] entries dropped (added to).
void route_tail_share(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, float ram_share,
                      float file_share, int n_expert, unsigned long long* counts, void* stream);

}  // namespace basalt::kernels

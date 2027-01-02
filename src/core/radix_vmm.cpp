// src/core/radix_vmm.cpp - content-addressed VMM granule prefix radix index (radix_vmm.hpp).
#include "basalt/core/radix_vmm.hpp"

#include <algorithm>

namespace basalt::core {

namespace {

inline uint64_t fmix64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

inline uint64_t rotl64(uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

// Advance a 128-bit chained state over one complete granule's token block `[0, len)`.
inline void hash_granule_block(uint64_t& lo, uint64_t& hi, const int32_t* tokens, size_t len, uint64_t granule_idx) noexcept {
    uint64_t a = lo ^ fmix64(granule_idx + 0x9e3779b97f4a7c15ull);
    uint64_t b = hi ^ fmix64((uint64_t) len * 0xbf58476d1ce4e5b9ull + granule_idx);
    for (size_t i = 0; i < len; ++i) {
        const uint64_t t = (uint64_t) (uint32_t) tokens[i];
        a ^= fmix64(t + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2));
        b ^= fmix64(t * 0x94d049bb133111ebull + (uint64_t) i);
        a = rotl64(a, 27) + b;
        b = rotl64(b, 31) ^ a;
    }
    lo = fmix64(a ^ (b >> 17));
    hi = fmix64(b ^ (a >> 23));
}

}  // namespace

RadixVmmIndex::RadixVmmIndex(size_t tokens_per_granule, size_t max_entries)
    : tokens_per_granule_(tokens_per_granule), max_entries_(max_entries) {
    stats_.max_entries = max_entries;
}

std::vector<PrefixKey> RadixVmmIndex::hash_prefix(const int32_t* tokens, size_t n_tokens) const {
    std::vector<PrefixKey> keys;
    if (tokens_per_granule_ == 0 || tokens == nullptr || n_tokens < tokens_per_granule_) return keys;
    const size_t n_gran = n_tokens / tokens_per_granule_;
    keys.reserve(n_gran);
    uint64_t lo = 0x243f6a8885a308d3ull;
    uint64_t hi = 0x13198a2e03707344ull;
    for (size_t g = 0; g < n_gran; ++g) {
        hash_granule_block(lo, hi, tokens + g * tokens_per_granule_, tokens_per_granule_, (uint64_t) g);
        keys.push_back({lo, hi, (uint64_t) g});
    }
    return keys;
}

void RadixVmmIndex::touch(std::list<Node>::iterator it) {
    if (it != lru_.begin()) lru_.splice(lru_.begin(), lru_, it);
}

void RadixVmmIndex::drop_page(VmmPageRef& page) {
    const bool last = page && page.use_count() == 1;
    page.reset();
    if (last && on_last_release_) on_last_release_(1);
}

size_t RadixVmmIndex::insert(const int32_t* tokens, size_t n_tokens, const std::vector<VmmPageRef>& pages) {
    if (tokens_per_granule_ == 0 || max_entries_ == 0 || tokens == nullptr || n_tokens < tokens_per_granule_ || pages.empty())
        return 0;
    const std::vector<PrefixKey> keys = hash_prefix(tokens, n_tokens);
    // Cap at max_entries_ so a single oversized prompt keeps its prefix [0, max_entries_) rather than an unmatchable tail.
    const size_t limit = std::min({keys.size(), pages.size(), max_entries_});
    std::vector<std::list<Node>::iterator> touched;
    touched.reserve(limit);
    size_t count = 0;
    for (size_t g = 0; g < limit; ++g) {
        if (!pages[g]) break;
        auto it = map_.find(keys[g]);
        if (it != map_.end()) {
            if (it->second->page != pages[g]) {
                drop_page(it->second->page);
                it->second->page = pages[g];
            }
            // Move hit to MRU front immediately so a subsequent miss in this loop cannot evict it.
            touch(it->second);
            touched.push_back(it->second);
            ++count;
            continue;
        }
        if (map_.size() >= max_entries_) evict_to(max_entries_ - 1);
        lru_.push_front(Node{keys[g], pages[g]});
        map_.emplace(keys[g], lru_.begin());
        touched.push_back(lru_.begin());
        ++stats_.inserts;
        ++count;
    }
    // Touch deepest-to-root so prefix roots sit at MRU front and deeper suffixes evict first.
    for (auto it = touched.rbegin(); it != touched.rend(); ++it) touch(*it);
    stats_.entries = map_.size();
    return count;
}

RadixVmmMatch RadixVmmIndex::lookup(const int32_t* tokens, size_t n_tokens) {
    ++stats_.lookups;
    RadixVmmMatch match{};
    if (tokens_per_granule_ == 0 || tokens == nullptr || n_tokens < tokens_per_granule_ || map_.empty()) return match;
    const std::vector<PrefixKey> keys = hash_prefix(tokens, n_tokens);
    std::vector<std::list<Node>::iterator> hit_iters;
    hit_iters.reserve(keys.size());
    match.pages.reserve(keys.size());
    for (const PrefixKey& key : keys) {
        auto it = map_.find(key);
        if (it == map_.end()) break;
        hit_iters.push_back(it->second);
        match.pages.push_back(it->second->page);
    }
    // Touch deepest-to-root so shared prefix roots remain fresher than deeper suffixes.
    for (auto it = hit_iters.rbegin(); it != hit_iters.rend(); ++it) touch(*it);
    match.matched_granules = match.pages.size();
    match.matched_tokens = match.matched_granules * tokens_per_granule_;
    stats_.granule_hits += match.matched_granules;
    return match;
}

size_t RadixVmmIndex::evict_to(size_t target_entries) {
    size_t evicted = 0;
    while (map_.size() > target_entries && !lru_.empty()) {
        const PrefixKey key = lru_.back().key;
        VmmPageRef victim = std::move(lru_.back().page);
        map_.erase(key);
        lru_.pop_back();
        drop_page(victim);
        ++evicted;
        ++stats_.evictions;
    }
    stats_.entries = map_.size();
    return evicted;
}

void RadixVmmIndex::clear() {
    std::list<Node> old = std::move(lru_);
    map_.clear();
    lru_.clear();
    stats_.entries = 0;
    for (Node& n : old) drop_page(n.page);
}

long RadixVmmIndex::refcount(const PrefixKey& key) const {
    auto it = map_.find(key);
    return it != map_.end() && it->second->page ? it->second->page.use_count() : 0;
}

}  // namespace basalt::core

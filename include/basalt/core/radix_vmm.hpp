// include/basalt/core/radix_vmm.hpp - content-addressed VMM granule prefix radix index with LRU eviction and refcounting.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

namespace basalt::core {

/// 128-bit chained rolling hash identifying an exact token prefix `[0, (granule_idx + 1) * T_gran)`.
struct PrefixKey {
    uint64_t lo = 0;
    uint64_t hi = 0;
    uint64_t granule_idx = 0;
    bool operator==(const PrefixKey& o) const {
        return lo == o.lo && hi == o.hi && granule_idx == o.granule_idx;
    }
};

struct PrefixKeyHash {
    size_t operator()(const PrefixKey& k) const noexcept {
        uint64_t h = k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull) ^ (k.granule_idx * 0xbf58476d1ce4e5b9ull);
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebull;
        return (size_t) (h ^ (h >> 31));
    }
};

/// Opaque shared reference to a physical VMM granule page (e.g. `ElasticArray::PageRef`).
using VmmPageRef = std::shared_ptr<const void>;

struct RadixVmmMatch {
    size_t matched_granules = 0;
    size_t matched_tokens = 0;
    std::vector<VmmPageRef> pages;   // contiguous granule prefix `[0, matched_granules)`
};

struct RadixVmmStats {
    size_t entries = 0;
    size_t max_entries = 0;
    uint64_t lookups = 0;
    uint64_t granule_hits = 0;
    uint64_t inserts = 0;
    uint64_t evictions = 0;
};

/// Maps chained token-prefix hashes at complete VMM granule boundaries `(g + 1) * T_gran` to shared physical VMM page
/// handles (`VmmPageRef`). Maintains prefix-preserving LRU ordering (roots fresher than suffixes) so deeper tail
/// granules evict before shared ancestor prefixes.
class RadixVmmIndex {
public:
    RadixVmmIndex(size_t tokens_per_granule, size_t max_entries);

    size_t tokens_per_granule() const { return tokens_per_granule_; }
    size_t max_entries() const { return max_entries_; }
    size_t size() const { return map_.size(); }
    bool empty() const { return map_.empty(); }
    RadixVmmStats stats() const { return stats_; }

    /// Computes chained prefix keys for every complete granule boundary `(g + 1) * tokens_per_granule <= n_tokens`.
    std::vector<PrefixKey> hash_prefix(const int32_t* tokens, size_t n_tokens) const;

    /// Inserts complete-granule pages for `tokens[0..n_tokens)`.
    /// `pages[g]` corresponds to granule `g` covering `[g * T_gran, (g + 1) * T_gran)`.
    /// Partial tail tokens (`n_tokens % T_gran`) and null pages are ignored.
    /// Returns the number of granules inserted or refreshed.
    size_t insert(const int32_t* tokens, size_t n_tokens, const std::vector<VmmPageRef>& pages);

    /// Finds the longest contiguous prefix of complete granules cached for `tokens[0..n_tokens)`.
    /// Stops at the first missing granule and updates LRU recency (prefix roots freshest).
    RadixVmmMatch lookup(const int32_t* tokens, size_t n_tokens);

    /// Evicts least-recently-used entries until `size() <= target_entries`. Returns evicted count.
    size_t evict_to(size_t target_entries);

    /// Drops all cached granule references.
    void clear();

    /// Returns `use_count()` of the cached `VmmPageRef` for `key`, or 0 if not cached.
    long refcount(const PrefixKey& key) const;

    /// Optional callback invoked whenever a cached granule is dropped (via eviction, overwrite, or `clear()`) while
    /// `RadixVmmIndex` held the last reference (`use_count() == 1`), receiving the count of newly-freed granules (1).
    /// Callers can use this to credit `SharedKvPool::pool.give(count * gran)`.
    using LastReleaseCallback = std::function<void(uint64_t)>;
    void set_on_last_release(LastReleaseCallback cb) { on_last_release_ = std::move(cb); }

private:
    struct Node {
        PrefixKey key;
        VmmPageRef page;
    };
    void touch(std::list<Node>::iterator it);
    void drop_page(VmmPageRef& page);

    size_t tokens_per_granule_ = 0;
    size_t max_entries_ = 0;
    std::list<Node> lru_;   // front = MRU, back = LRU
    std::unordered_map<PrefixKey, std::list<Node>::iterator, PrefixKeyHash> map_;
    RadixVmmStats stats_{};
    LastReleaseCallback on_last_release_;
};

}  // namespace basalt::core

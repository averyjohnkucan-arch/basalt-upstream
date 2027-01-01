// include/basalt/core/table_event_ring.hpp - per-slot event ring for host-mapped expert table updates
// and transactional swap commit/rollback helpers.
// Inspired by Project Maya 1.2.16 (MIT).
#pragma once

#include <array>
#include <cstddef>
#include <utility>
#include <vector>

namespace basalt::core {

/// Fixed-size ring of host-mapped table-update staging slots paired with completion events.
/// In steady state, advancing to `k = next_ % kSlots` finds the event from `kSlots` updates ago
/// already complete (`query_fn(k) == true`, 0 us host stall), falling back to `sync_fn(k)` only
/// when the GPU is still reading that slot.
template <int kSlots = 4>
class TableEventRing {
    static_assert(kSlots >= 2, "TableEventRing requires at least 2 slots");

public:
    static constexpr int kSlotCount = kSlots;

    /// Returns the next staging slot index `k`. If `k` is still marked in flight, polls `query_fn(k)`
    /// first and falls back to `sync_fn(k)` only when still busy.
    template <class QueryFn, class SyncFn>
    int acquire(QueryFn&& query_fn, SyncFn&& sync_fn) {
        const int k = next_;
        if (in_flight_[(size_t) k]) {
            if (!query_fn(k)) sync_fn(k);
            in_flight_[(size_t) k] = false;
        }
        return k;
    }

    /// Marks slot `k` in flight after its completion event has been recorded on the card's stream,
    /// and advances the ring head to the next slot.
    void commit(int k) {
        in_flight_[(size_t) k] = true;
        next_ = (k + 1) % kSlots;
    }

    /// Synchronizes every slot currently marked in flight and clears its flag.
    template <class SyncFn>
    void drain(SyncFn&& sync_fn) {
        for (int k = 0; k < kSlots; ++k) {
            if (in_flight_[(size_t) k]) {
                sync_fn(k);
                in_flight_[(size_t) k] = false;
            }
        }
    }

    void reset() {
        in_flight_.fill(false);
        next_ = 0;
    }

    int next_slot() const { return next_; }
    bool in_flight(int k) const { return in_flight_[(size_t) k]; }

private:
    std::array<bool, (size_t) kSlots> in_flight_{};
    int next_ = 0;
};

/// Transactional batch for cache swaps: accumulates pending reservations as copies are queued.
/// A spare slot is never published until all members' copies succeed and `commit()` is called;
/// on failure, `rollback()` releases only the pending reservations in reverse order.
template <class Entry>
class SwapTransaction {
public:
    void reserve(Entry e) { pending_.push_back(std::move(e)); }
    bool empty() const { return pending_.empty(); }
    size_t size() const { return pending_.size(); }
    const std::vector<Entry>& pending() const { return pending_; }
    std::vector<Entry>& pending() { return pending_; }

    template <class CommitFn>
    void commit(CommitFn&& fn) {
        for (auto& e : pending_) fn(e);
        pending_.clear();
        committed_ = true;
    }

    template <class RollbackFn>
    void rollback(RollbackFn&& fn) {
        for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) fn(*it);
        pending_.clear();
        committed_ = false;
    }

    bool committed() const { return committed_; }

private:
    std::vector<Entry> pending_;
    bool committed_ = false;
};

}  // namespace basalt::core

// tests/core/table_event_ring_test.cpp - per-slot event ring wraparound and transactional swap rollback (CPU only).
#include "basalt/core/table_event_ring.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace basalt::core;

namespace {

int g_checks = 0;

void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: table_event_ring: %s\n", label);
        std::exit(1);
    }
}

}  // namespace

int run_table_event_ring_test() {
    // 1. Steady-state wraparound over 4 full cycles (16 publishes): 0 host stalls when query_fn returns true.
    {
        TableEventRing<4> ring;
        int queries = 0;
        int syncs = 0;
        for (int step = 0; step < 16; ++step) {
            const int k = ring.acquire(
                [&](int slot) {
                    ++queries;
                    check(slot == step % 4, "steady-state query targets expected wrapped slot");
                    return true;
                },
                [&](int) { ++syncs; });
            check(k == step % 4, "steady-state slot advances modulo kSlots");
            check(!ring.in_flight(k), "acquired slot is cleared before commit");
            ring.commit(k);
            check(ring.in_flight(k), "committed slot is marked in flight");
            check(ring.next_slot() == (step + 1) % 4, "next_slot advances modulo kSlots");
        }
        check(queries == 12, "first 4 publishes do not query; next 12 query on wraparound");
        check(syncs == 0, "steady-state wraparound performs zero blocking syncs");

        int drained = 0;
        ring.drain([&](int) { ++drained; });
        check(drained == 4, "drain syncs all 4 in-flight slots");
        for (int s = 0; s < 4; ++s) check(!ring.in_flight(s), "drained slot is no longer in flight");
    }

    // 2. Busy-slot fallback: when slot k is still in flight on wraparound, fall back to sync_fn(k) once.
    {
        TableEventRing<4> ring;
        std::array<bool, 4> ready = {false, true, true, true};
        int sync_slot = -1;
        int sync_calls = 0;
        for (int step = 0; step < 4; ++step) {
            const int k = ring.acquire([&](int) { return true; }, [&](int) { ++sync_calls; });
            ring.commit(k);
        }
        check(sync_calls == 0, "initial fill requires no sync");
        // Wrap around to slot 0, which is still busy: must fall back to sync_fn(0).
        const int k0 = ring.acquire(
            [&](int slot) { return ready[(size_t) slot]; },
            [&](int slot) {
                sync_slot = slot;
                ++sync_calls;
                ready[(size_t) slot] = true;
            });
        check(k0 == 0, "wraparound returns slot 0");
        check(sync_calls == 1 && sync_slot == 0, "busy slot 0 triggers fallback sync");
        ring.commit(k0);
        // Next slot (slot 1) is already ready: 0 additional syncs.
        const int k1 = ring.acquire([&](int slot) { return ready[(size_t) slot]; }, [&](int) { ++sync_calls; });
        check(k1 == 1 && sync_calls == 1, "ready slot 1 avoids fallback sync");
    }

    // 3. No-op acquire without commit does not advance the ring or mark slot in flight.
    {
        TableEventRing<4> ring;
        const int k0 = ring.acquire([](int) { return true; }, [](int) {});
        check(k0 == 0 && ring.next_slot() == 0 && !ring.in_flight(0), "uncommitted acquire leaves ring unchanged");
        const int k0_again = ring.acquire([](int) { return true; }, [](int) {});
        check(k0_again == 0, "subsequent acquire reuses uncommitted slot");
    }

    // 4. Transactional swap commit: publishes all members once all copies succeed.
    {
        struct SwapEntry { int layer, in, out, spare; };
        std::vector<int> free_spares = {10, 11, 12};
        std::vector<int> published_spares;
        SwapTransaction<SwapEntry> tx;
        for (int i = 0; i < 2; ++i) {
            const int sp = free_spares.back();
            free_spares.pop_back();
            tx.reserve({0, 20 + i, 30 + i, sp});
        }
        check(published_spares.empty(), "spares are not published before commit");
        check(tx.size() == 2 && !tx.committed(), "transaction holds 2 pending reservations");
        tx.commit([&](const SwapEntry& e) { published_spares.push_back(e.spare); });
        check(tx.committed() && tx.empty(), "committed transaction clears pending list");
        check(published_spares.size() == 2 && published_spares[0] == 12 && published_spares[1] == 11,
              "commit publishes all reserved spares in order");
        check(free_spares.size() == 1 && free_spares[0] == 10, "unreserved spare remains free");
    }

    // 5. Transactional swap rollback on mid-batch failure: releases ONLY pending reservations, never publishes.
    {
        struct SwapEntry { int layer, in, out, spare; };
        std::vector<int> free_spares = {10, 11, 12};
        std::vector<int> published_spares = {99};   // pre-existing published state must stay untouched
        std::vector<int> rollback_order;
        SwapTransaction<SwapEntry> tx;
        bool failed = false;
        for (int i = 0; i < 3; ++i) {
            const int sp = free_spares.back();
            free_spares.pop_back();
            if (i == 2) {
                // Simulated copy failure on the 3rd member: return current spare and roll back pending 0..1.
                free_spares.push_back(sp);
                tx.rollback([&](const SwapEntry& e) {
                    rollback_order.push_back(e.spare);
                    free_spares.push_back(e.spare);
                });
                failed = true;
                break;
            }
            tx.reserve({0, 40 + i, 50 + i, sp});
        }
        check(failed, "simulated copy failure triggered rollback");
        check(!tx.committed() && tx.empty(), "rolled-back transaction is not committed and has no pending entries");
        check(published_spares.size() == 1 && published_spares[0] == 99,
              "rollback never publishes pending spares and preserves pre-existing published state");
        check(rollback_order.size() == 2 && rollback_order[0] == 11 && rollback_order[1] == 12,
              "rollback releases pending reservations in reverse order");
        check(free_spares.size() == 3, "all 3 spares are returned to free pool after rollback");
    }

    std::printf("table_event_ring_test: %d checks ok\n", g_checks);
    return 0;
}

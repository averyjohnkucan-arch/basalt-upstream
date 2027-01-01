// include/basalt/core/card_link.hpp - what the cards of a run need to move data between them and from the host: peer
// access for every pair, the host link's measured bandwidth and a card's free memory (architecture/multi-gpu.md).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::core {

/// How peer access is established for an ordered device pair.
enum class PeerAccessMode : uint8_t {
    None,
    Legacy,   ///< Context-wide cudaDeviceEnablePeerAccess
    PeerVmm,  ///< Per-allocation CUDA VMM peer access via cuMemSetAccess (Project Maya 1.2.16, MIT)
};

/// N x N peer-to-peer topology matrix over CUDA devices `[0, n)`, probed via
/// `cudaDeviceCanAccessPeer` and `cudaDeviceGetP2PAttribute(cudaDevP2PAttrPerformanceRank)`.
/// Inspired by Project Maya 1.2.16 (MIT) NVLink-pair topology discovery.
struct PeerTopology {
    int n = 0;
    /// Row-major `n x n`: `can_access[a * n + b]` is non-zero iff device `a` can access `b` (0 on diagonal).
    std::vector<uint8_t> can_access;
    /// Row-major `n x n`: `perf_rank[a * n + b]` is CUDA's `cudaDevP2PAttrPerformanceRank` (lower is faster,
    /// e.g. 0 for direct NVLink vs higher for PCIe hops; -1 when unavailable or on diagonal).
    std::vector<int> perf_rank;

    static PeerTopology empty(int count) {
        PeerTopology t;
        if (count <= 0) return t;
        t.n = count;
        const size_t total = (size_t) count * (size_t) count;
        t.can_access.assign(total, 0);
        t.perf_rank.assign(total, -1);
        return t;
    }

    bool valid() const {
        if (n < 0) return false;
        const size_t total = (size_t) n * (size_t) n;
        return can_access.size() == total && perf_rank.size() == total;
    }

    void set_link(int a, int b, bool access, int r = -1) {
        if (a < 0 || b < 0 || a >= n || b >= n || a == b || !valid()) return;
        const size_t idx = (size_t) a * (size_t) n + (size_t) b;
        can_access[idx] = access ? 1 : 0;
        perf_rank[idx] = access ? r : -1;
    }

    void set_symmetric_link(int a, int b, bool access, int r = -1) {
        set_link(a, b, access, r);
        set_link(b, a, access, r);
    }

    bool peer(int a, int b) const {
        if (a < 0 || b < 0 || a >= n || b >= n || a == b || !valid()) return false;
        return can_access[(size_t) a * (size_t) n + (size_t) b] != 0;
    }

    int rank(int a, int b) const {
        if (a < 0 || b < 0 || a >= n || b >= n || a == b || !valid()) return -1;
        return perf_rank[(size_t) a * (size_t) n + (size_t) b];
    }

    /// True iff both directions `a <-> b` are peer-capable.
    bool symmetric_peer(int a, int b) const { return peer(a, b) && peer(b, a); }

    /// Combined symmetric performance rank (max of both directions when both are >= 0; -1 if unavailable).
    int symmetric_rank(int a, int b) const {
        if (!symmetric_peer(a, b)) return -1;
        const int r_ab = rank(a, b);
        const int r_ba = rank(b, a);
        if (r_ab < 0 || r_ba < 0) return -1;
        return r_ab > r_ba ? r_ab : r_ba;
    }
};

/// Probes the `n x n` peer-to-peer capability and performance-rank matrix for devices `[0, n)`.
/// Returns an empty topology (`n = 0`) when `n <= 0`; for `n == 1`, returns `n = 1` with no links without
/// calling into CUDA. Never enables peer access or allocates device memory.
PeerTopology probe_peer_topology(int n);
/// Opts the ordered pair `from -> to` into CUDA peer access once per process and verifies data integrity over the
/// link (`cudaMemcpyPeer` DMA in both directions plus direct UVA kernel read/write). If the integrity probe fails
/// (e.g. silent PCIe/IOMMU corruption), peer access is immediately disabled for both directions of the pair, both
/// directions are cached as unusable, and a warning is logged. Returns true iff verified peer access `from -> to`
/// is active.
bool enable_peer_access_pair(int from, int to);

/// Verifies per-allocation CUDA VMM peer access (`from -> to`) once per process using `vmm::vmm_alloc_peer`
/// (DMA pull/push + direct UVA kernel read/write) without calling context-wide `cudaDeviceEnablePeerAccess`.
/// Returns true iff verified VMM peer access is active for `from -> to`.
bool verify_vmm_peer_pair(int from, int to);

/// True iff ordered pair `from -> to` has verified per-allocation CUDA VMM peer access available (cached after probe).
bool can_access_peer_vmm(int from, int to);

/// Best verified peer access mode for `from -> to`: prefers `PeerVmm` when supported and verified, falling back to
/// `Legacy` (`cudaDeviceEnablePeerAccess`), or `None` if neither is available.
PeerAccessMode peer_access_mode(int from, int to);

/// True iff ordered pair `from -> to` has verified peer access available. Returns false immediately for `from == to`,
/// negative device indices, or when the pair previously failed verification. For an untested
/// pair, enables and verifies it once via `enable_peer_access_pair(from, to)`.
bool can_access_peer(int from, int to);

/// Opts every ordered pair of devices [0, n) into verified peer access, once per process; a pair the driver refuses
/// or that fails the integrity probe is left disabled and its copies go through page-locked host memory. Returns the
/// pairs enabled; `tried` gets the pairs the driver reported as peer-capable.
int enable_peer_access(int n, int& tried);

/// The current device's host->device bandwidth in GB/s from page-locked memory: the fastest burst over up to sixteen
/// rounds of four timed bursts (a disturbance only slows a copy); rounds repeat while the round best keeps moving
/// by more than a tenth, and a plateau counts only after a second of rounds, so a link still stepping up from idle
/// reaches its top speed. -1 when the probe cannot
/// run. `samples`, when given, gets every accepted burst's reading, rounds separated by |.
/// `quiet` drains concurrent host reads before the last round so at least one round has the link to itself.
double probe_h2d_gbps(std::string* samples = nullptr, const std::function<void()>& quiet = {});
/// What it page-locks while it runs.
inline constexpr uint64_t kLinkProbeBytes = 256ull << 20;

/// Bytes free on `device` now; 0 when it cannot be read.
uint64_t card_free_bytes(int device);

}  // namespace basalt::core

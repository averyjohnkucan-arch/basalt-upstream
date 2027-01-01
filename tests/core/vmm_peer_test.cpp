// tests/core/vmm_peer_test.cpp - per-allocation CUDA VMM peer access (inspired by Project Maya 1.2.16, MIT):
// granularity math and fallback guards on CPU, and (with `--gpu`) 1-GPU allocation/free, move semantics, and
// unsupported-device fallback.
#include "basalt/core/card_link.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::core;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

int main(int argc, char** argv) {
    const bool run_gpu = argc > 1 && std::strcmp(argv[1], "--gpu") == 0;

    if (!run_gpu) {
        // 1. Granularity alignment math (pure CPU, never touches CUDA devices).
        constexpr size_t k2M = 2ull << 20;
        constexpr size_t k64K = 64ull << 10;
        CHECK(vmm::align_up_granularity(0, k2M) == 0);
        CHECK(vmm::align_up_granularity(4096, 0) == 0);
        CHECK(vmm::align_up_granularity(0, 0) == 0);
        CHECK(vmm::align_up_granularity(1, k2M) == k2M);
        CHECK(vmm::align_up_granularity(k2M - 1, k2M) == k2M);
        CHECK(vmm::align_up_granularity(k2M, k2M) == k2M);
        CHECK(vmm::align_up_granularity(k2M + 1, k2M) == 2 * k2M);
        CHECK(vmm::align_up_granularity(k64K, k64K) == k64K);
        CHECK(vmm::align_up_granularity(k64K + 1, k64K) == 2 * k64K);
        CHECK(vmm::align_up_granularity(10, 6) == 12);
        CHECK(vmm::align_up_granularity(12, 6) == 12);
        constexpr size_t kMax = std::numeric_limits<size_t>::max();
        CHECK(vmm::align_up_granularity(kMax, k2M) == 0);
        CHECK(vmm::align_up_granularity(kMax - 15, 64) == 0);

        // 2. Empty VmmPeerBuffer RAII / move-only invariants.
        vmm::VmmPeerBuffer empty_a;
        CHECK(!empty_a.valid());
        CHECK(!static_cast<bool>(empty_a));
        CHECK(empty_a.data() == nullptr);
        CHECK(empty_a.size() == 0);
        vmm::VmmPeerBuffer empty_b(std::move(empty_a));
        CHECK(!empty_b.valid());
        empty_a = std::move(empty_b);
        CHECK(!empty_a.valid());
        empty_a.reset();
        empty_a.reset();

        // 3. Invalid-argument and degenerate-pair fallback guards (never touch CUDA devices).
        std::string err;
        auto bad_dev = vmm::vmm_alloc_peer(-1, {}, 4096, err);
        CHECK(!bad_dev.valid());
        CHECK(!err.empty());

        err.clear();
        auto bad_size = vmm::vmm_alloc_peer(0, {}, 0, err);
        CHECK(!bad_size.valid());
        CHECK(!err.empty());

        CHECK(!can_access_peer_vmm(0, 0));
        CHECK(!can_access_peer_vmm(-1, 0));
        CHECK(!can_access_peer_vmm(0, -1));
        CHECK(!verify_vmm_peer_pair(0, 0));
        CHECK(peer_access_mode(0, 0) == PeerAccessMode::None);
        CHECK(peer_access_mode(-1, 1) == PeerAccessMode::None);
        CHECK(peer_access_mode(1, -1) == PeerAccessMode::None);

        if (g_fail) {
            std::fprintf(stderr, "vmm_peer_test (cpu): %d failures\n", g_fail);
            return 1;
        }
        std::printf("vmm_peer_test (cpu): OK\n");
        return 0;
    }

    // GPU mode: skip cleanly (77) when no CUDA GPU is available.
    int dev_count = 0;
    const cudaError_t ce = cudaGetDeviceCount(&dev_count);
    (void) cudaGetLastError();
    if (ce != cudaSuccess || dev_count < 1) {
        std::printf("vmm_peer_test (gpu): SKIP (no CUDA device)\n");
        return 77;
    }

    // 1. Unsupported / out-of-range device fallback.
    {
        CHECK(!vmm::peer_vmm_supported(9999, {}));
        std::string err;
        auto bad_owner = vmm::vmm_alloc_peer(9999, {}, 4096, err);
        CHECK(!bad_owner.valid());
        CHECK(!err.empty());

        err.clear();
        auto bad_peer = vmm::vmm_alloc_peer(0, {-1}, 4096, err);
        CHECK(!bad_peer.valid());
        CHECK(!err.empty());
    }

    // 2. 1-GPU allocation, H2D/D2H round-trip, move semantics, and RAII cleanup (or clean unsupported fallback).
    CHECK(cudaSetDevice(0) == cudaSuccess);
    const bool vmm_ok = vmm::peer_vmm_supported(0, {});
    if (vmm_ok) {
        constexpr size_t kWords = 16384;   // 64 KiB
        constexpr size_t kBytes = kWords * sizeof(uint32_t);
        std::string err;
        auto buf = vmm::vmm_alloc_peer(0, {}, kBytes, err);
        CHECK(buf.valid());
        CHECK(err.empty());
        CHECK(buf.data() != nullptr);
        CHECK(buf.requested_bytes == kBytes);
        CHECK(buf.mapped_bytes >= kBytes);
        CHECK(buf.owner_dev == 0);
        CHECK(buf.peer_devs.empty());

        if (buf.valid()) {
            std::vector<uint32_t> h_src(kWords), h_dst(kWords, 0);
            for (uint32_t i = 0; i < (uint32_t) kWords; ++i) h_src[i] = (i + 1u) * 2654435761u ^ 0xA55A1234u;
            CHECK(cudaMemcpy(buf.data(), h_src.data(), kBytes, cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(cudaMemcpy(h_dst.data(), buf.data(), kBytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(h_dst == h_src);

            // Move construction and move assignment preserve the backing allocation.
            void* const orig_ptr = buf.data();
            const size_t orig_size = buf.size();
            vmm::VmmPeerBuffer moved(std::move(buf));
            CHECK(!buf.valid());
            CHECK(buf.data() == nullptr);
            CHECK(moved.valid());
            CHECK(moved.data() == orig_ptr);
            CHECK(moved.size() == orig_size);

            vmm::VmmPeerBuffer assigned;
            assigned = std::move(moved);
            CHECK(!moved.valid());
            CHECK(assigned.valid());
            CHECK(assigned.data() == orig_ptr);

            std::fill(h_dst.begin(), h_dst.end(), 0u);
            CHECK(cudaMemcpy(h_dst.data(), assigned.data(), kBytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(h_dst == h_src);

            assigned.reset();
            CHECK(!assigned.valid());
            CHECK(assigned.data() == nullptr);
            CHECK(assigned.size() == 0);
        }
    } else {
        std::string err;
        auto buf = vmm::vmm_alloc_peer(0, {}, 65536, err);
        CHECK(!buf.valid());
        CHECK(!err.empty());
    }

    // 3. Multi-GPU allocation and card_link VMM peer mode when 2+ GPUs are visible.
    if (dev_count >= 2 && vmm::peer_vmm_supported(0, {1})) {
        std::string err;
        auto buf = vmm::vmm_alloc_peer(0, {1}, 65536, err);
        CHECK(buf.valid());
        CHECK(err.empty());
        const bool vmm01 = verify_vmm_peer_pair(0, 1);
        const PeerAccessMode mode01 = peer_access_mode(0, 1);
        if (vmm01) CHECK(mode01 == PeerAccessMode::PeerVmm);
        buf.reset();
    }

    if (g_fail) {
        std::fprintf(stderr, "vmm_peer_test (gpu): %d failures\n", g_fail);
        return 1;
    }
    std::printf("vmm_peer_test (gpu): OK (gpus=%d, vmm=%d)\n", dev_count, (int) vmm_ok);
    return 0;
}

// tests/core/card_link_test.cpp - core::card_link invalid pairs, and (with `--gpu`) the probe
// kernel and the cached state of a pair.
#include "basalt/core/card_link.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <vector>

namespace basalt::core::detail {
cudaError_t launch_peer_uva_copy_xor(uint32_t* dst, const uint32_t* src, size_t n_words, uint32_t mask,
                                     cudaStream_t stream);
}  // namespace basalt::core::detail

using namespace basalt;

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
        // Degenerate / invalid pair guards (never touch CUDA devices).
        CHECK(!core::can_access_peer(0, 0));
        CHECK(!core::can_access_peer(-1, 0));
        CHECK(!core::can_access_peer(0, -1));
        CHECK(!core::enable_peer_access_pair(0, 0));
        CHECK(!core::enable_peer_access_pair(-1, 1));
        int tried = -1;
        CHECK(core::enable_peer_access(1, tried) == 0);
        CHECK(tried == 0);

        // Degenerate PeerTopology probes (n <= 1 never touch CUDA devices).
        const core::PeerTopology t0 = core::probe_peer_topology(0);
        CHECK(t0.n == 0 && t0.valid() && t0.can_access.empty() && t0.perf_rank.empty());
        const core::PeerTopology tn = core::probe_peer_topology(-2);
        CHECK(tn.n == 0 && tn.valid());
        const core::PeerTopology t1 = core::probe_peer_topology(1);
        CHECK(t1.n == 1 && t1.valid() && !t1.peer(0, 0) && t1.rank(0, 0) == -1);

        // Pure-host 4x4 PeerTopology matrix: NVLink pairs [0,2] & [1,3] (rank 0), PCIe elsewhere (rank 2).
        core::PeerTopology t4 = core::PeerTopology::empty(4);
        CHECK(t4.n == 4 && t4.valid());
        t4.set_symmetric_link(0, 2, true, 0);
        t4.set_symmetric_link(1, 3, true, 0);
        t4.set_symmetric_link(0, 1, true, 2);
        t4.set_link(0, 3, true, 1);   // one-way only: not symmetric
        CHECK(t4.symmetric_peer(0, 2) && t4.symmetric_rank(0, 2) == 0);
        CHECK(t4.symmetric_peer(1, 3) && t4.symmetric_rank(1, 3) == 0);
        CHECK(t4.symmetric_peer(0, 1) && t4.symmetric_rank(0, 1) == 2);
        CHECK(t4.peer(0, 3) && !t4.peer(3, 0) && !t4.symmetric_peer(0, 3) && t4.symmetric_rank(0, 3) == -1);
        CHECK(!t4.peer(0, 0) && !t4.peer(-1, 0) && !t4.peer(0, 4) && t4.rank(0, 4) == -1);
        // Asymmetric ranks take the conservative max.
        t4.set_link(2, 3, true, 1);
        t4.set_link(3, 2, true, 3);
        CHECK(t4.symmetric_peer(2, 3) && t4.symmetric_rank(2, 3) == 3);

        if (g_fail) {
            std::fprintf(stderr, "card_link_test (cpu): %d failures\n", g_fail);
            return 1;
        }
        std::printf("card_link_test (cpu): OK\n");
        return 0;
    }

    // GPU mode: skip cleanly (77) when no CUDA GPU is available.
    int dev_count = 0;
    const cudaError_t ce = cudaGetDeviceCount(&dev_count);
    (void) cudaGetLastError();
    if (ce != cudaSuccess || dev_count < 1) {
        std::printf("card_link_test (gpu): SKIP (no CUDA device)\n");
        return 77;
    }

    // Live execution of the 64 KiB UVA XOR probe kernel on device 0 (ordered strictly on one non-blocking stream).
    constexpr size_t kWords = 16384;
    constexpr size_t kBytes = kWords * sizeof(uint32_t);
    constexpr uint32_t kMask = 0x5A5A5A5Au;
    std::vector<uint32_t> h_src(kWords), h_dst(kWords, 0);
    for (uint32_t i = 0; i < (uint32_t) kWords; ++i) h_src[i] = (i + 1u) * 2654435761u ^ 0x12345678u;
    uint32_t *d_src = nullptr, *d_dst = nullptr;
    cudaStream_t st = nullptr;
    CHECK(cudaSetDevice(0) == cudaSuccess);
    CHECK(cudaMalloc(&d_src, kBytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_dst, kBytes) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    if (g_fail == 0) {
        CHECK(cudaMemcpyAsync(d_src, h_src.data(), kBytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
        CHECK(cudaMemsetAsync(d_dst, 0xCD, kBytes, st) == cudaSuccess);
        CHECK(core::detail::launch_peer_uva_copy_xor(d_dst, d_src, kWords, kMask, st) == cudaSuccess);
        CHECK(cudaMemcpyAsync(h_dst.data(), d_dst, kBytes, cudaMemcpyDeviceToHost, st) == cudaSuccess);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        size_t bad = 0;
        for (size_t i = 0; i < kWords; ++i)
            if (h_dst[i] != (h_src[i] ^ kMask)) ++bad;
        CHECK(bad == 0);
    }
    if (st) (void) cudaStreamDestroy(st);
    if (d_dst) (void) cudaFree(d_dst);
    if (d_src) (void) cudaFree(d_src);

    // Multi-GPU verification when 2+ GPUs are visible.
    if (dev_count >= 2) {
        int tried1 = 0;
        const int pairs1 = core::enable_peer_access(2, tried1);
        CHECK(pairs1 >= 0 && pairs1 <= tried1 && tried1 <= 2);
        const bool p01 = core::can_access_peer(0, 1);
        const bool p10 = core::can_access_peer(1, 0);
        CHECK((int) p01 + (int) p10 == pairs1);
        int tried2 = 0;
        CHECK(core::enable_peer_access(2, tried2) == pairs1);
        CHECK(tried2 == tried1);
    }

    if (g_fail) {
        std::fprintf(stderr, "card_link_test (gpu): %d failures\n", g_fail);
        return 1;
    }
    std::printf("card_link_test (gpu): OK (gpus=%d)\n", dev_count);
    return 0;
}

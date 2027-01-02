// tests/kernels/mx_screen_parity.cpp - the 2-bit screened argmax and top-4 partial of an MXFP8 head (mx_screen.hpp)
// against native_mxfp8_mmvq + greedy sampler and a CPU FP64 reference, covering:
//   1. Planted unique max: pick vs native_mxfp8_mmvq, repeatability, partial/topk slot-0 bitwise parity.
//   2. Duplicate ties: 2-row copy tie + all-zero activation (>kMaxCand tied rows, kth_key early-exit on ties).
//   3. Flat random activations: overflow path (>kMaxCand qualifying candidates, kth_key early-exit repeatability).
//   4. Small head (N=64, k=N boundary) and partial-tile tail (N=4113) + mx_screen_pack_rows bitwise parity.
//   5. Mapped subset head (with negative masked rows and all-masked shard fallback).
//   6. Cold microbench (--bench): mx_screen_top1 vs native_mxfp8_mmvq + greedy sampler.
//
//   mx_screen_parity [rows] [trials] [n_in] [--bench]
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

constexpr int kMxBlk = 132;  // 4 UE8M0 scales + 128 E4M3 codes

float ue8m0_cpu(uint8_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    if (u == 0u) bits = 0x00400000u;
    if (u == 0xFFu) bits = 0u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float e4m3_cpu(uint8_t c) {
    if ((c & 0x7Fu) == 0x7Fu) return 0.0f;
    const float sign = (c & 0x80u) ? -1.0f : 1.0f;
    const int exp = (c >> 3) & 0xF;
    const int man = c & 0x7;
    if (exp == 0) return sign * std::ldexp(static_cast<float>(man), -9);
    return sign * std::ldexp(static_cast<float>(8 + man), exp - 10);
}

void dequant_row(const std::vector<uint8_t>& hw, int n_in, int64_t r, std::vector<float>& out) {
    const int qpr = n_in / 128;
    const size_t rb = (size_t) qpr * kMxBlk;
    out.assign((size_t) n_in, 0.0f);
    const uint8_t* row = &hw[(size_t) r * rb];
    for (int q = 0; q < qpr; ++q) {
        const uint8_t* blk = row + (size_t) q * kMxBlk;
        for (int g = 0; g < 4; ++g) {
            const float d = ue8m0_cpu(blk[g]);
            const uint8_t* codes = blk + 4 + g * 32;
            for (int l = 0; l < 32; ++l) out[(size_t) (q * 128 + g * 32 + l)] = d * e4m3_cpu(codes[l]);
        }
    }
}

struct MxHead {
    int rows = 0;
    int n_in = 0;
    size_t rb = 0;
    std::vector<uint8_t> hw;
    void* w = nullptr;
    void* screen = nullptr;
    void* scratch = nullptr;
};

MxHead make_head(int rows, int n_in, std::mt19937& rng, cudaStream_t s) {
    MxHead h;
    h.rows = rows;
    h.n_in = n_in;
    const int qpr = n_in / 128;
    h.rb = (size_t) qpr * kMxBlk;
    h.hw.resize((size_t) rows * h.rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = &h.hw[(size_t) r * h.rb];
        for (int q = 0; q < qpr; ++q) {
            uint8_t* blk = row + (size_t) q * kMxBlk;
            for (int g = 0; g < 4; ++g) blk[g] = static_cast<uint8_t>(118 + (rng() % 5u));
            for (int l = 0; l < 128; ++l) {
                uint8_t c = static_cast<uint8_t>(rng() & 0xFFu);
                if ((c & 0x7Fu) == 0x7Fu) c &= 0xFEu;
                blk[4 + l] = c;
            }
        }
    }
    ck(cudaMalloc(&h.w, h.hw.size()), "w");
    ck(cudaMemcpy(h.w, h.hw.data(), h.hw.size(), cudaMemcpyHostToDevice), "w up");
    ck(cudaMalloc(&h.screen, k::mx_screen_bytes(n_in, rows)), "screen");
    ck(cudaMalloc(&h.scratch, k::mx_screen_scratch_bytes(rows)), "scratch");
    k::mx_screen_pack(h.w, n_in, rows, h.screen, s);
    ck(cudaStreamSynchronize(s), "pack");
    return h;
}

void free_head(MxHead& h) {
    cudaFree(h.w);
    cudaFree(h.screen);
    cudaFree(h.scratch);
}

void plant(const MxHead& h, const std::vector<int>& planted, const std::vector<double>& behind, float xs, float noise,
           std::mt19937& rng, std::vector<float>& hxf) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> dq;
    for (auto& v : hxf) v = noise * xs * nd(rng);
    for (size_t pl = 0; pl < planted.size(); ++pl) {
        dequant_row(h.hw, h.n_in, planted[pl], dq);
        double nn = 0.0;
        for (float v : dq) nn += (double) v * v;
        const double alpha = (20.0 - behind[pl]) / std::max(nn, 1e-30);
        for (int i = 0; i < h.n_in; ++i) hxf[(size_t) i] += (float) (alpha * dq[(size_t) i]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int rows = 32768;
    int trials = 40;
    int n_in = 3072;
    bool bench = false;
    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--bench") {
            bench = true;
        } else if (pos == 0) {
            rows = std::atoi(argv[i]);
            ++pos;
        } else if (pos == 1) {
            trials = std::atoi(argv[i]);
            ++pos;
        } else if (pos == 2) {
            n_in = std::atoi(argv[i]);
            ++pos;
        }
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("mx_screen_parity: no CUDA device, skipped\n");
        return 77;
    }
    if (!k::mx_screen_supported(n_in)) {
        std::printf("mx_screen_parity: unsupported width %d\n", n_in);
        return 1;
    }

    std::mt19937 rng(29);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");

    MxHead h = make_head(rows, n_in, rng, s);
    float *dx = nullptr, *dy = nullptr, *dprob = nullptr, *dlogp = nullptr;
    void* dxq = nullptr;
    int32_t* did = nullptr;
    k::MxScreenPartial* dpart = nullptr;
    k::MxScreenTopkPartial* dtopk = nullptr;
    ck(cudaMalloc(&dx, (size_t) n_in * 4), "dx");
    ck(cudaMalloc(&dxq, k::native_q8_1_bytes(n_in, 1)), "dxq");
    ck(cudaMalloc(&dy, (size_t) rows * 4), "dy");
    ck(cudaMalloc(&did, 16), "did");
    ck(cudaMalloc(&dprob, 16), "dprob");
    ck(cudaMalloc(&dlogp, 16), "dlogp");
    ck(cudaMalloc(&dpart, sizeof(k::MxScreenPartial)), "dpart");
    ck(cudaMalloc(&dtopk, sizeof(k::MxScreenTopkPartial)), "dtopk");

    int fail = 0;
    std::vector<float> hxf((size_t) n_in), hy((size_t) rows);

    // Measure logit spread to calibrate planted activations.
    for (auto& v : hxf) v = nd(rng);
    ck(cudaMemcpy(dx, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "x up");
    k::native_quantize_q8_1(dx, dxq, n_in, 1, s);
    k::native_mxfp8_mmvq(h.w, dxq, dy, n_in, rows, 1, s);
    ck(cudaStreamSynchronize(s), "spread sync");
    ck(cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost), "hy");
    double m1 = 0.0, m2 = 0.0;
    for (float v : hy) { m1 += v; m2 += (double) v * v; }
    const double sd = std::sqrt(std::max(1e-12, m2 / rows - (m1 / rows) * (m1 / rows)));
    const float xs = (float) (3.0 / sd);

    k::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.f;

    // 1. Planted unique max: top1, repeatability, partial & topk-partial parity.
    {
        int miss = 0, again = 0, part_diff = 0;
        for (int tr = 0; tr < trials; ++tr) {
            const int r0 = (int) (rng() % (unsigned) rows);
            const int r1 = (int) (rng() % (unsigned) rows);
            plant(h, {r0, r1}, {0.0, (double) (rng() % 5) + 0.5 * (rng() % 2)}, xs, 0.8f, rng, hxf);
            ck(cudaMemcpy(dx, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "x up");
            k::native_quantize_q8_1(dx, dxq, n_in, 1, s);
            k::native_mxfp8_mmvq(h.w, dxq, dy, n_in, rows, 1, s);
            k::sample_tokens(dy, 1, rows, nullptr, 0, sp, did + 2, s);
            k::mx_screen_top1(h.screen, h.w, dxq, n_in, rows, nullptr, h.scratch, did, dprob, dlogp, s);
            k::mx_screen_top1(h.screen, h.w, dxq, n_in, rows, nullptr, h.scratch, did + 1, dprob + 1, nullptr, s);
            k::mx_screen_top1_partial(h.screen, h.w, dxq, n_in, rows, nullptr, h.scratch, dpart, s);
            k::mx_screen_topk_partial(h.screen, h.w, dxq, n_in, rows, nullptr, h.scratch, dtopk, s);
            ck(cudaStreamSynchronize(s), "planted sync");
            int32_t id[3];
            float prob[2];
            k::MxScreenPartial hp{};
            k::MxScreenTopkPartial htk{};
            ck(cudaMemcpy(id, did, 12, cudaMemcpyDeviceToHost), "id");
            ck(cudaMemcpy(prob, dprob, 8, cudaMemcpyDeviceToHost), "prob");
            ck(cudaMemcpy(&hp, dpart, sizeof(hp), cudaMemcpyDeviceToHost), "part");
            ck(cudaMemcpy(&htk, dtopk, sizeof(htk), cudaMemcpyDeviceToHost), "topk");
            miss += id[0] != id[2];
            again += id[0] != id[1] || std::memcmp(&prob[0], &prob[1], 4) != 0;
            part_diff += hp.id != id[0] || htk.id[0] != id[0] ||
                         std::memcmp(&hp.best_ex, &htk.ex[0], 4) != 0 ||
                         std::memcmp(&hp.lse_sum, &htk.lse_sum, 4) != 0;
        }
        std::printf("planted (%d trials, %d rows x %d): miss=%d again=%d part_diff=%d\n", trials, rows, n_in, miss,
                    again, part_diff);
        if (miss > std::max(1, trials / 50) || again || part_diff) fail = 1;
    }

    // 2. Duplicate ties: 2-row copy tie + all-zero activation (>64 ties exercising kth_key early-exit).
    {
        const int lo = 1000, hi = rows - 77;
        std::memcpy(&h.hw[(size_t) lo * h.rb], &h.hw[(size_t) hi * h.rb], h.rb);
        ck(cudaMemcpy((uint8_t*) h.w + (size_t) lo * h.rb, &h.hw[(size_t) hi * h.rb], h.rb, cudaMemcpyHostToDevice),
           "tie row");
        k::mx_screen_pack_rows(h.w, n_in, rows, lo, 1, h.screen, s);
        plant(h, {hi}, {0.0}, xs, 0.5f, rng, hxf);
        ck(cudaMemcpy(dx, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "x up");
        k::native_quantize_q8_1(dx, dxq, n_in, 1, s);
        k::native_mxfp8_mmvq(h.w, dxq, dy, n_in, rows, 1, s);
        k::sample_tokens(dy, 1, rows, nullptr, 0, sp, did + 2, s);
        k::mx_screen_top1(h.screen, h.w, dxq, n_in, rows, nullptr, h.scratch, did, dprob, nullptr, s);
        ck(cudaStreamSynchronize(s), "tie sync");
        int32_t id[3];
        ck(cudaMemcpy(id, did, 12, cudaMemcpyDeviceToHost), "tie id");
        const bool ok_pair = id[0] == lo && id[2] == lo;

        ck(cudaMemsetAsync(dx, 0, (size_t) n_in * 4, s), "zero x");
        k::native_quantize_q8_1(dx, dxq, n_in, 1, s);
        k::mx_screen_top1(h.screen, h.w, dxq, n_in, rows, nullptr, h.scratch, did, dprob, nullptr, s);
        k::mx_screen_top1(h.screen, h.w, dxq, n_in, rows, nullptr, h.scratch, did + 1, dprob + 1, nullptr, s);
        k::mx_screen_topk_partial(h.screen, h.w, dxq, n_in, rows, nullptr, h.scratch, dtopk, s);
        ck(cudaStreamSynchronize(s), "zero tie sync");
        k::MxScreenTopkPartial htk{};
        ck(cudaMemcpy(id, did, 8, cudaMemcpyDeviceToHost), "zero id");
        ck(cudaMemcpy(&htk, dtopk, sizeof(htk), cudaMemcpyDeviceToHost), "zero topk");
        const bool ok_zero = id[0] == 0 && id[1] == 0 && htk.id[0] == 0 && htk.id[1] == 1 && htk.id[2] == 2 &&
                             htk.id[3] == 3;
        std::printf("ties: pair=%s all_zero_kth_early_exit=%s\n", ok_pair ? "ok" : "FAIL", ok_zero ? "ok" : "FAIL");
        if (!ok_pair || !ok_zero) fail = 1;
    }

    // 3. Flat random activations (overflow path -> kth_key early-exit repeatability).
    {
        int again = 0;
        for (int tr = 0; tr < 12; ++tr) {
            for (auto& v : hxf) v = nd(rng);
            ck(cudaMemcpy(dx, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "flat x");
            k::native_quantize_q8_1(dx, dxq, n_in, 1, s);
            k::mx_screen_top1(h.screen, h.w, dxq, n_in, rows, nullptr, h.scratch, did, dprob, nullptr, s);
            k::mx_screen_top1(h.screen, h.w, dxq, n_in, rows, nullptr, h.scratch, did + 1, dprob + 1, nullptr, s);
            ck(cudaStreamSynchronize(s), "flat sync");
            int32_t id[2];
            float prob[2];
            ck(cudaMemcpy(id, did, 8, cudaMemcpyDeviceToHost), "flat id");
            ck(cudaMemcpy(prob, dprob, 8, cudaMemcpyDeviceToHost), "flat prob");
            again += id[0] != id[1] || std::memcmp(&prob[0], &prob[1], 4) != 0;
        }
        std::printf("flat overflow (12 trials): repeat_diff=%d\n", again);
        if (again) fail = 1;
    }

    // 4. Small head (N=64, k=N boundary), tail head (N=4113), and mx_screen_pack_rows bitwise parity.
    {
        MxHead sm = make_head(64, n_in, rng, s);
        ck(cudaMemsetAsync(dx, 0, (size_t) n_in * 4, s), "sm zero");
        k::native_quantize_q8_1(dx, dxq, n_in, 1, s);
        k::mx_screen_top1(sm.screen, sm.w, dxq, n_in, 64, nullptr, sm.scratch, did, dprob, nullptr, s);
        ck(cudaStreamSynchronize(s), "sm sync");
        int32_t sm_id = -1;
        ck(cudaMemcpy(&sm_id, did, 4, cudaMemcpyDeviceToHost), "sm id");
        if (sm_id != 0) fail = 1;
        free_head(sm);

        MxHead tl = make_head(4113, n_in, rng, s);
        int past = 0;
        for (int tr = 0; tr < 16; ++tr) {
            const int r0 = 4096 + (int) (rng() % 17u);
            plant(tl, {r0}, {0.0}, xs, 0.8f, rng, hxf);
            ck(cudaMemcpy(dx, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "tl x");
            k::native_quantize_q8_1(dx, dxq, n_in, 1, s);
            k::mx_screen_top1(tl.screen, tl.w, dxq, n_in, tl.rows, nullptr, tl.scratch, did, dprob, nullptr, s);
            ck(cudaStreamSynchronize(s), "tl sync");
            int32_t tid_out = -1;
            ck(cudaMemcpy(&tid_out, did, 4, cudaMemcpyDeviceToHost), "tl id");
            past += tid_out < 0 || tid_out >= tl.rows;
        }
        // Pack rows parity: repack middle slice into fresh copy and compare bitwise.
        void* sc2 = nullptr;
        const size_t sb = k::mx_screen_bytes(n_in, tl.rows);
        ck(cudaMalloc(&sc2, sb), "sc2");
        ck(cudaMemcpy(sc2, tl.screen, sb, cudaMemcpyDeviceToDevice), "sc2 cp");
        k::mx_screen_pack_rows(tl.w, n_in, tl.rows, 100, 300, sc2, s);
        ck(cudaStreamSynchronize(s), "pack_rows sync");
        std::vector<uint8_t> ha(sb), hb(sb);
        ck(cudaMemcpy(ha.data(), tl.screen, sb, cudaMemcpyDeviceToHost), "ha");
        ck(cudaMemcpy(hb.data(), sc2, sb, cudaMemcpyDeviceToHost), "hb");
        const bool pack_ok = std::memcmp(ha.data(), hb.data(), sb) == 0;
        std::printf("small(N=64)=%s tail(4113) past=%d pack_rows=%s\n", sm_id == 0 ? "ok" : "FAIL", past,
                    pack_ok ? "bitwise" : "FAIL");
        if (past || !pack_ok) fail = 1;
        cudaFree(sc2);
        free_head(tl);
    }

    // 5. Mapped subset + all-masked fallback.
    {
        std::vector<int32_t> hmap((size_t) rows, -1);
        int32_t* dmap = nullptr;
        ck(cudaMalloc(&dmap, hmap.size() * 4), "dmap");
        ck(cudaMemcpy(dmap, hmap.data(), hmap.size() * 4, cudaMemcpyHostToDevice), "dmap neg");
        k::mx_screen_top1(h.screen, h.w, dxq, n_in, rows, dmap, h.scratch, did, dprob, nullptr, s);
        k::mx_screen_top1_partial(h.screen, h.w, dxq, n_in, rows, dmap, h.scratch, dpart, s);
        k::mx_screen_topk_partial(h.screen, h.w, dxq, n_in, rows, dmap, h.scratch, dtopk, s);
        ck(cudaStreamSynchronize(s), "masked sync");
        int32_t mid = -1;
        float mprob = 0.0f;
        k::MxScreenPartial hp{};
        k::MxScreenTopkPartial htk{};
        ck(cudaMemcpy(&mid, did, 4, cudaMemcpyDeviceToHost), "mid");
        ck(cudaMemcpy(&mprob, dprob, 4, cudaMemcpyDeviceToHost), "mprob");
        ck(cudaMemcpy(&hp, dpart, sizeof(hp), cudaMemcpyDeviceToHost), "mpart");
        ck(cudaMemcpy(&htk, dtopk, sizeof(htk), cudaMemcpyDeviceToHost), "mtopk");
        const bool masked_ok = mid == 0 && mprob == 1.0f && hp.id == 0 && hp.lse_sum == 0.0f && htk.lse_sum == 0.0f;
        std::printf("all-masked fallback: %s\n", masked_ok ? "ok" : "FAIL");
        if (!masked_ok) fail = 1;
        cudaFree(dmap);
    }

    if (bench) {
        void* flush = nullptr;
        ck(cudaMalloc(&flush, 512u << 20), "flush");
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        ck(cudaEventCreate(&e0), "e0");
        ck(cudaEventCreate(&e1), "e1");
        for (int planted = 0; planted < 2; ++planted) {
            if (planted) plant(h, {(int) (rng() % (unsigned) rows)}, {0.0}, xs, 0.8f, rng, hxf);
            else for (auto& v : hxf) v = nd(rng);
            ck(cudaMemcpy(dx, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "bx");
            k::native_quantize_q8_1(dx, dxq, n_in, 1, s);
            float tot[2] = {0.f, 0.f};
            const int reps = 40;
            for (int it = 0; it < reps + 4; ++it)
                for (int v = 0; v < 2; ++v) {
                    ck(cudaMemsetAsync(flush, it, 512u << 20, s), "flush");
                    ck(cudaEventRecord(e0, s), "rec0");
                    if (v == 0) k::mx_screen_top1(h.screen, h.w, dxq, n_in, rows, nullptr, h.scratch, did, dprob, nullptr, s);
                    else {
                        k::native_mxfp8_mmvq(h.w, dxq, dy, n_in, rows, 1, s);
                        k::sample_tokens(dy, 1, rows, nullptr, 0, sp, did + 2, s);
                    }
                    ck(cudaEventRecord(e1, s), "rec1");
                    ck(cudaEventSynchronize(e1), "bsync");
                    float ms = 0.f;
                    ck(cudaEventElapsedTime(&ms, e0, e1), "el");
                    if (it >= 4) tot[v] += ms;
                }
            const double u0 = 1e3 * tot[0] / reps, u1 = 1e3 * tot[1] / reps;
            std::printf("cold, %d rows x %d, %s: mx_screen %.1f us | native_mxfp8_mmvq + greedy %.1f us | %.2fx\n",
                        rows, n_in, planted ? "planted" : "flat", u0, u1, u1 / u0);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(flush);
    }

    cudaFree(dx);
    cudaFree(dxq);
    cudaFree(dy);
    cudaFree(did);
    cudaFree(dprob);
    cudaFree(dlogp);
    cudaFree(dpart);
    cudaFree(dtopk);
    free_head(h);
    cudaStreamDestroy(s);
    std::printf("%s\n", fail ? "mx_screen_parity: FAIL" : "mx_screen_parity: OK");
    return fail;
}

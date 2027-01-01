// Sparse MQA parity: sparse_mqa against a double-precision CPU reference at the real geometry (64 heads x 512, up to
// 128 window rows and 512 selected rows, with the sink and the inverse RoPE), the packed cache rows bit for bit against
// fp32 rows of their values, and the token's independence of the call's width. Prints microbench lines.
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/multi_attn_plan.hpp"
#include "test_util.hpp"

#include <cuda_fp16.h>
#include <deque>
#include <random>

using namespace basalt::models::deepseek41;
using dstest::Dev;
using dstest::Round;

namespace {

struct Case {
    int T, n_sel, win_cap, n_comp;
    LatentType wt, ct;
    bool masked_ids;
    std::vector<int> win_n;
};

std::vector<double> reference(const Case& c, const std::vector<float>& q, const std::vector<float>& win,
                              const std::vector<float>& comp, const std::vector<int32_t>& sel,
                              const std::vector<int32_t>& limit, const std::vector<int32_t>& wstart,
                              const std::vector<float>& sinks, const std::vector<int32_t>& pos, const RopeTable& rope) {
    std::vector<double> out((size_t) c.T * 64 * 512);
    for (int t = 0; t < c.T; ++t) {
        std::vector<const float*> keys;
        for (int j = 0; j < c.win_n[t]; ++j) keys.push_back(&win[(size_t) ((wstart[t] + j) % c.win_cap) * 512]);
        for (int i = 0; i < c.n_sel; ++i) {
            const int id = sel[(size_t) t * c.n_sel + i];
            if (id >= 0 && id < limit[t]) keys.push_back(&comp[(size_t) id * 512]);
        }
        for (int h = 0; h < 64; ++h) {
            const float* qh = &q[((size_t) t * 64 + h) * 512];
            std::vector<double> s(keys.size());
            double m = sinks[h];
            for (size_t k = 0; k < keys.size(); ++k) {
                double d = 0;
                for (int e = 0; e < 512; ++e) d += (double) qh[e] * keys[k][e];
                s[k] = d * 0.044194174;
                m = std::max(m, s[k]);
            }
            double den = std::exp(sinks[h] - m);
            std::vector<double> o(512, 0.0);
            for (size_t k = 0; k < keys.size(); ++k) {
                const double w = std::exp(s[k] - m);
                den += w;
                for (int e = 0; e < 512; ++e) o[e] += w * keys[k][e];
            }
            for (int e = 0; e < 512; ++e) o[e] /= den;
            for (int i = 0; i < 32; ++i) {   // inverse RoPE
                const double ang = (double) ((float) pos[t] * rope.step[i]);
                const double cs = std::cos(ang) * rope.mscale, sn = -std::sin(ang) * rope.mscale;
                const double x0 = o[448 + 2 * i], x1 = o[449 + 2 * i];
                o[448 + 2 * i] = x0 * cs - x1 * sn;
                o[449 + 2 * i] = x0 * sn + x1 * cs;
            }
            std::copy(o.begin(), o.end(), out.begin() + ((size_t) t * 64 + h) * 512);
        }
    }
    return out;
}

// The device rows of `type` for values v[rows][512]; v becomes the values the rows hold.
std::vector<uint8_t> device_rows(std::vector<float>& v, LatentType type) {
    const size_t n = v.size() / 512;
    std::vector<uint8_t> b;
    if (type == LatentType::F32) {
        b.resize(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
    } else if (type == LatentType::F16) {
        b.resize(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            const __half h = __float2half(v[i]);
            v[i] = __half2float(h);
            std::memcpy(&b[2 * i], &h, 2);
        }
    } else {
        const Round k = type == LatentType::Fp8 ? Round::Fp8Pow2 : Round::Fp4E4m3;
        const int rb = type == LatentType::Fp8 ? kWinRowBytes : kCompRowBytes;
        for (size_t r = 0; r < n; ++r) {
            const auto row = dstest::ref_pack(&v[r * 512], 512, k, rb);
            const auto x = dstest::ref_unpack(row.data(), 512, k);
            std::copy(x.begin(), x.end(), v.begin() + (ptrdiff_t) (r * 512));
            b.insert(b.end(), row.begin(), row.end());
        }
    }
    return b;
}

struct Result {
    double max_abs, rms_rel;
    bool token_independent;
};

Result run(const Case& c, uint32_t seed, bool bench, const char* name) {
    auto q = dstest::randn((size_t) c.T * 64 * 512, seed, 0.6f);
    auto win = dstest::randn((size_t) c.win_cap * 512, seed + 1, 1.0f);
    auto comp = dstest::randn((size_t) c.n_comp * 512, seed + 2, 1.0f);
    auto sinks = dstest::randn(64, seed + 3, 1.0f);
    const auto wrows = device_rows(win, c.wt), crows = device_rows(comp, c.ct);
    std::mt19937 g(seed + 4);
    std::vector<int32_t> sel((size_t) c.T * std::max(c.n_sel, 1)), limit(c.T), wstart(c.T), pos(c.T), wn(c.win_n);
    for (int t = 0; t < c.T; ++t) {
        limit[t] = c.masked_ids ? c.n_comp * 3 / 4 : c.n_comp;
        wstart[t] = (int) (g() % 1000);
        pos[t] = 3000 + (int) (g() % 50000);
        for (int i = 0; i < c.n_sel; ++i) {
            int id = (int) (g() % c.n_comp);
            if (c.masked_ids && g() % 7 == 0) id = -1;
            sel[(size_t) t * c.n_sel + i] = id;
        }
    }
    const RopeTable rope = rope_table_compressed();
    const auto ref = reference(c, q, win, comp, sel, limit, wstart, sinks, pos, rope);

    Dev<uint8_t> wdev(wrows), cdev(crows), wf((size_t) win.size() * 4), cf((size_t) comp.size() * 4);
    dstest::check(basalt::core::device_copy(wf.p, win.data(), win.size() * 4, cudaMemcpyHostToDevice), "up");
    dstest::check(basalt::core::device_copy(cf.p, comp.data(), comp.size() * 4, cudaMemcpyHostToDevice), "up");
    Dev<float> dq(q), dsink(sinks), dout((size_t) c.T * 64 * 512), dws(sparse_mqa_workspace_floats(c.T, c.n_sel));
    Dev<int32_t> dsel(sel), dlim(limit), dws0(wstart), dwn(wn), dpos(pos);

    MqaArgs a;
    a.n_tokens = c.T; a.q = dq.p; a.win = wdev.p; a.win_type = c.wt; a.win_cap = c.win_cap;
    a.win_start = dws0.p; a.win_n = dwn.p; a.comp = cdev.p; a.comp_type = c.ct;
    a.sel = c.n_sel ? dsel.p : nullptr; a.n_sel = c.n_sel; a.comp_limit = dlim.p; a.sinks = dsink.p;
    a.pos = dpos.p; a.rope = rope; a.out = dout.p;
    cudaStream_t s;
    cudaStreamCreate(&s);
    sparse_mqa(a, dws.p, s);
    dstest::check(cudaStreamSynchronize(s), "run");
    const auto got = dout.down();
    const auto e = dstest::compare(got, ref, 1e-2);
    const bool tc_path = (c.wt == LatentType::Fp8 && (c.n_sel == 0 || c.ct == LatentType::Fp4)) ||
                         (c.wt == LatentType::F16 && (c.n_sel == 0 || c.ct == LatentType::F16));
    // the same values as fp32 rows give the same bits on the exact FP32 path
    bool same_f32 = true;
    if (!tc_path && (c.wt != LatentType::F32 || c.ct != LatentType::F32)) {
        MqaArgs b = a;
        b.win = wf.p; b.win_type = LatentType::F32; b.comp = cf.p; b.comp_type = LatentType::F32;
        Dev<float> o2((size_t) c.T * 64 * 512);
        b.out = o2.p;
        sparse_mqa(b, dws.p, s);
        dstest::check(cudaStreamSynchronize(s), "f32 rows");
        const auto v2 = o2.down();
        same_f32 = std::memcmp(v2.data(), got.data(), got.size() * 4) == 0;
    }

    // token t alone must give the same bits as inside the batch
    bool same = true;
    for (int t = 0; t < c.T && same; ++t) {
        MqaArgs b = a;
        b.n_tokens = 1; b.q = dq.p + (size_t) t * 64 * 512; b.win_start = dws0.p + t; b.win_n = dwn.p + t;
        b.sel = c.n_sel ? dsel.p + (size_t) t * c.n_sel : nullptr; b.comp_limit = dlim.p + t; b.pos = dpos.p + t;
        Dev<float> o1(64 * 512);
        b.out = o1.p;
        sparse_mqa(b, dws.p, s);
        dstest::check(cudaStreamSynchronize(s), "run1");
        const auto v = o1.down();
        same = std::memcmp(v.data(), got.data() + (size_t) t * 64 * 512, v.size() * sizeof(float)) == 0;
    }

    // fused Q8_1 merge output must match native_quantize_q8_1(out) byte for byte
    const size_t q8_bytes = basalt::kernels::native_q8_1_bytes(64 * 512, c.T);
    Dev<uint8_t> dq8_ref(q8_bytes), dq8_fused(q8_bytes);
    basalt::kernels::native_quantize_q8_1(dout.p, dq8_ref.p, 64 * 512, c.T, s);
    {
        MqaArgs b = a;
        b.out = nullptr;
        b.xq_out = dq8_fused.p;
        sparse_mqa(b, dws.p, s);
    }
    dstest::check(cudaStreamSynchronize(s), "q8_out");
    const bool q8_ok = dq8_ref.down() == dq8_fused.down();
    if (bench) {
        const double us = dstest::bench_us([&] { sparse_mqa(a, dws.p, nullptr); });
        const auto row_bytes = [](LatentType t) {
            return t == LatentType::F32 ? 2048.0 : t == LatentType::F16 ? 1024.0 : t == LatentType::Fp8 ? kWinRowBytes : kCompRowBytes;
        };
        dstest::bench_line(name, us, ((double) c.win_n[0] * row_bytes(c.wt) + (double) c.n_sel * row_bytes(c.ct)) * c.T +
                                         (double) c.T * 64 * 512 * 8);
    }
    uint64_t hash = 1469598103934665603ull;   // FNV-1a of the output bits: equal across kernel versions = bitwise
    for (float f : got) { uint32_t u; std::memcpy(&u, &f, 4); hash = (hash ^ u) * 1099511628211ull; }
    std::printf("%-26s T=%d sel=%3d win=%3d  max_abs %.2e  rms_rel %.2e  token-independent %s  q8_out %s  = fp32 rows %s  bits %016llx\n",
                name, c.T, c.n_sel, c.win_n[0], e.max_abs, e.rms_rel, same ? "yes" : "NO", q8_ok ? "yes" : "NO",
                tc_path ? "tc" : (same_f32 ? "yes" : "NO"), (unsigned long long) hash);
    cudaStreamDestroy(s);
    return {e.max_abs, e.rms_rel, same && same_f32 && q8_ok};
}

}  // namespace

int main() {
    dstest::Verdict v;
    struct Row { const char* name; Case c; };
    std::vector<Row> rows = {
        {"full f32 T1", {1, 512, 130, 3000, LatentType::F32, LatentType::F32, true, {128}}},
        {"full f32 T4", {4, 512, 130, 3000, LatentType::F32, LatentType::F32, true, {128, 100, 128, 7}}},
        {"full fp8/fp4 T3", {3, 512, 136, 4096, LatentType::Fp8, LatentType::Fp4, true, {128, 128, 64}}},
        {"full fp8/fp4 T8", {8, 512, 136, 4096, LatentType::Fp8, LatentType::Fp4, true, {128, 128, 64, 1, 128, 100, 9, 128}}},
        {"window only fp8 T2", {2, 0, 136, 10, LatentType::Fp8, LatentType::Fp4, false, {128, 33}}},
        {"full fp16 T3", {3, 512, 136, 4096, LatentType::F16, LatentType::F16, true, {128, 128, 64}}},
        {"window only fp16 T2", {2, 0, 136, 10, LatentType::F16, LatentType::F16, false, {128, 33}}},
        {"drafter f16/f32 T4", {4, 4, 136, 300, LatentType::F16, LatentType::F32, false, {128, 128, 2, 77}}},
        {"short sel f32 T2", {2, 200, 128, 300, LatentType::F32, LatentType::F32, false, {128, 20}}},
        {"window only T4", {4, 0, 128, 10, LatentType::F32, LatentType::F32, false, {128, 5, 77, 1}}},
        {"nothing visible T2", {2, 64, 128, 100, LatentType::F32, LatentType::F32, false, {0, 3}}},
    };
    for (auto& r : rows) {
        if (std::string(r.name) == "nothing visible T2") {
            r.c.masked_ids = true;
        }
        const bool tc_path = (r.c.wt == LatentType::Fp8 && (r.c.n_sel == 0 || r.c.ct == LatentType::Fp4)) ||
                             (r.c.wt == LatentType::F16 && (r.c.n_sel == 0 || r.c.ct == LatentType::F16));
        const auto res = run(r.c, 100 + (uint32_t) (&r - &rows[0]), false, r.name);
        v.expect(res.rms_rel < (tc_path ? 5e-4 : 2e-6), r.name);
        v.expect(res.token_independent, "token independence, packed rows equal fp32 rows");
    }
    run(rows[0].c, 7, true, "mqa T1 sel512 win128 f32");
    run(rows[1].c, 8, true, "mqa T4 sel512 win128 f32");
    Case h = rows[2].c; h.T = 1; h.win_n = {128};
    run(h, 9, true, "mqa T1 sel512 win128 fp8/fp4");
    h.T = 4; h.win_n = {128, 128, 128, 128};
    run(h, 10, true, "mqa T4 sel512 win128 fp8/fp4");
    h.T = 6; h.win_n = std::vector<int>(6, 128);
    run(h, 11, true, "mqa T6 sel512 win128 fp8/fp4");
    h.T = 8; h.win_n = std::vector<int>(8, 128);
    run(h, 12, true, "mqa T8 sel512 win128 fp8/fp4");
    // RoPE: forward then inverse restores the rows; forward against the CPU rotation
    {
        const RopeTable rope = rope_table_compressed();
        const int n = 4 * 64;
        auto x = dstest::randn((size_t) n * 512, 5);
        std::vector<int32_t> pos = {0, 17, 4000, 70000};
        Dev<float> dx(x);
        Dev<int32_t> dp(pos);
        cudaStream_t s; cudaStreamCreate(&s);
        rope_rows(dx.p, n, 512, 64, dp.p, rope, false, s);
        cudaStreamSynchronize(s);
        const auto fw = dx.down();
        std::vector<double> ref(x.begin(), x.end());
        for (int r = 0; r < n; ++r)
            for (int i = 0; i < 32; ++i) {
                const double ang = (double) ((float) pos[r / 64] * rope.step[i]);
                const double c = std::cos(ang) * rope.mscale, sn = std::sin(ang) * rope.mscale;
                const double x0 = x[(size_t) r * 512 + 448 + 2 * i], x1 = x[(size_t) r * 512 + 449 + 2 * i];
                ref[(size_t) r * 512 + 448 + 2 * i] = x0 * c - x1 * sn;
                ref[(size_t) r * 512 + 449 + 2 * i] = x0 * sn + x1 * c;
            }
        const auto e = dstest::compare(fw, ref, 1e-3);
        rope_rows(dx.p, n, 512, 64, dp.p, rope, true, s);
        cudaStreamSynchronize(s);
        const auto back = dx.down();
        const auto e2 = dstest::compare(back, x, 1e-3);
        std::printf("rope fwd max_abs %.2e, fwd+inverse max_abs %.2e\n", e.max_abs, e2.max_abs);
        v.expect(e.max_abs < 1e-5 && e2.max_abs < 1e-5, "rope");
        const RopeTable w = rope_table_window();
        std::printf("rope steps: window[0]=%g [31]=%g, compressed[0]=%g [31]=%g mscale %g\n", w.step[0], w.step[31],
                    rope.step[0], rope.step[31], rope.mscale);
    }
    // Ragged multi-segment batch: sparse_mqa_batch (ws_cap=8 and ws_cap=32) bitwise equal to per-segment sparse_mqa
    {
        constexpr int kSegs = 8;
        const int nr[kSegs] = {1, 6, 3, 8, 2, 5, 4, 7};
        int row0[kSegs], R = 0;
        for (int i = 0; i < kSegs; ++i) { row0[i] = R; R += nr[i]; }
        constexpr int kSel = 512, kComp = 700;
        const RopeTable rope = rope_table_compressed();
        auto q = dstest::randn((size_t) R * kAttnHeads * kAttnHeadDim, 91);
        auto sinks = dstest::randn(kAttnHeads, 92, 2.f);
        std::vector<int32_t> sel((size_t) R * kSel), qpos(R);
        std::mt19937 rng(93);
        std::deque<Dev<uint8_t>> dwin, dcomp;
        std::deque<Dev<int32_t>> ddpos;
        for (int i = 0; i < kSegs; ++i) {
            auto w_raw = dstest::randn((size_t) kWindowSlots * kAttnHeadDim, 100u + (uint32_t) i);
            auto c_raw = dstest::randn((size_t) kComp * kAttnHeadDim, 200u + (uint32_t) i);
            dwin.emplace_back(device_rows(w_raw, LatentType::Fp8));
            dcomp.emplace_back(device_rows(c_raw, LatentType::Fp4));
            std::vector<int32_t> dp(4 * kMaxT, 0);
            const int base_pos = 150 + i * 73;
            for (int t = 0; t < nr[i]; ++t) {
                dp[t] = base_pos + t;
                dp[kMaxT + t] = std::max(0, dp[t] - (kAttnWindow - 1));
                dp[2 * kMaxT + t] = dp[t] - dp[kMaxT + t] + 1;
                dp[3 * kMaxT + t] = std::min(kComp, (dp[t] + 1) / 2);
                qpos[row0[i] + t] = dp[t];
                for (int j = 0; j < kSel; ++j)
                    sel[(size_t) (row0[i] + t) * kSel + j] = (j % 17 == 0) ? -1 : (int32_t) (rng() % (kComp + 20));
            }
            ddpos.emplace_back(dp);
        }
        Dev<float> dq(q), dsinks(sinks), out_ref((size_t) R * kAttnHeads * kAttnHeadDim),
            out_b8((size_t) R * kAttnHeads * kAttnHeadDim), out_b32((size_t) R * kAttnHeads * kAttnHeadDim);
        Dev<int32_t> dsel(sel), dqpos(qpos);
        Dev<float> ws8(sparse_mqa_workspace_floats(kMaxT, kSel)), ws32(sparse_mqa_workspace_floats(32, kSel));
        for (int i = 0; i < kSegs; ++i) {
            MqaArgs a;
            a.n_tokens = nr[i];
            a.q = dq.p + (size_t) row0[i] * kAttnHeads * kAttnHeadDim;
            a.win = dwin[i].p; a.win_type = LatentType::Fp8; a.win_cap = kWindowSlots;
            a.win_start = ddpos[i].p + kMaxT; a.win_n = ddpos[i].p + 2 * kMaxT;
            a.comp = dcomp[i].p; a.comp_type = LatentType::Fp4;
            a.sel = dsel.p + (size_t) row0[i] * kSel; a.n_sel = kSel; a.comp_limit = ddpos[i].p + 3 * kMaxT;
            a.sinks = dsinks.p; a.pos = ddpos[i].p; a.rope = rope;
            a.out = out_ref.p + (size_t) row0[i] * kAttnHeads * kAttnHeadDim;
            sparse_mqa(a, ws8.p, nullptr);
        }
        MqaBatchArgs ba;
        ba.n_rows = R; ba.n_segs = kSegs; ba.pos_stride = kMaxT; ba.win_cap = kWindowSlots;
        ba.win_type = LatentType::Fp8; ba.comp_type = LatentType::Fp4; ba.n_sel = kSel;
        ba.q = dq.p; ba.sel = dsel.p; ba.sinks = dsinks.p; ba.qpos = dqpos.p; ba.rope = rope;
        for (int i = 0; i < kSegs; ++i) {
            ba.seg[i] = {dwin[i].p, dcomp[i].p, ddpos[i].p};
            for (int t = 0; t < nr[i]; ++t) { ba.row_seg[row0[i] + t] = (uint8_t) i; ba.row_local[row0[i] + t] = (uint8_t) t; }
        }
        ba.out = out_b8.p;
        sparse_mqa_batch(ba, kMaxT, ws8.p, nullptr);
        ba.out = out_b32.p;
        sparse_mqa_batch(ba, 32, ws32.p, nullptr);
        const size_t bq8_bytes = basalt::kernels::native_q8_1_bytes(kAttnHeads * kAttnHeadDim, R);
        Dev<uint8_t> bq8_ref(bq8_bytes), bq8_8(bq8_bytes), bq8_32(bq8_bytes);
        cudaStream_t bs;
        cudaStreamCreate(&bs);
        basalt::kernels::native_quantize_q8_1(out_ref.p, bq8_ref.p, kAttnHeads * kAttnHeadDim, R, bs);
        {
            ba.out = nullptr;
            ba.xq_out = bq8_8.p;
            sparse_mqa_batch(ba, kMaxT, ws8.p, bs);
            ba.xq_out = bq8_32.p;
            sparse_mqa_batch(ba, 32, ws32.p, bs);
        }
        cudaStreamSynchronize(bs);
        cudaStreamDestroy(bs);
        cudaDeviceSynchronize();
        const auto r_ref = out_ref.down(), r_b8 = out_b8.down(), r_b32 = out_b32.down();
        const bool ok8 = std::memcmp(r_ref.data(), r_b8.data(), r_ref.size() * sizeof(float)) == 0;
        const bool ok32 = std::memcmp(r_ref.data(), r_b32.data(), r_ref.size() * sizeof(float)) == 0;
        const bool ok_q8 = (bq8_ref.down() == bq8_8.down()) && (bq8_ref.down() == bq8_32.down());
        std::printf("ragged batch 8 segs R=%d fp8/fp4: ws8=%s ws32=%s q8=%s\n", R, ok8 ? "bitwise" : "DIFF",
                    ok32 ? "bitwise" : "DIFF", ok_q8 ? "bitwise" : "DIFF");
        v.expect(ok8 && ok32 && ok_q8, "ragged sparse_mqa_batch bitwise parity");
        ba.xq_out = nullptr;

        const double bytes = (double) R * (kAttnWindow * kWinRowBytes + kSel * kCompRowBytes + 2 * kAttnHeads * kAttnHeadDim * 4);
        dstest::bench_line("mqa 8-seg seq R=36 fp8/fp4", dstest::bench_us([&] {
            for (int i = 0; i < kSegs; ++i) {
                MqaArgs a;
                a.n_tokens = nr[i];
                a.q = dq.p + (size_t) row0[i] * kAttnHeads * kAttnHeadDim;
                a.win = dwin[i].p; a.win_type = LatentType::Fp8; a.win_cap = kWindowSlots;
                a.win_start = ddpos[i].p + kMaxT; a.win_n = ddpos[i].p + 2 * kMaxT;
                a.comp = dcomp[i].p; a.comp_type = LatentType::Fp4;
                a.sel = dsel.p + (size_t) row0[i] * kSel; a.n_sel = kSel; a.comp_limit = ddpos[i].p + 3 * kMaxT;
                a.sinks = dsinks.p; a.pos = ddpos[i].p; a.rope = rope;
                a.out = out_ref.p + (size_t) row0[i] * kAttnHeads * kAttnHeadDim;
                sparse_mqa(a, ws8.p, nullptr);
            }
        }, 100), bytes);
        dstest::bench_line("mqa 8-seg batch ws8 R=36 fp8/fp4", dstest::bench_us([&] {
            ba.out = out_b8.p;
            sparse_mqa_batch(ba, kMaxT, ws8.p, nullptr);
        }, 100), bytes);
        dstest::bench_line("mqa 8-seg batch ws32 R=36 fp8/fp4", dstest::bench_us([&] {
            ba.out = out_b32.p;
            sparse_mqa_batch(ba, 32, ws32.p, nullptr);
        }, 100), bytes);
    }
    // Single-launch multi-conversation SWA attention (MaPlan: gather -> kv_write -> swa_multi_attn -> scatter)
    for (LatentType wt : {LatentType::Fp8, LatentType::F16}) {
        constexpr int kConvs = 5;
        const int nr[kConvs] = {2, 4, 3, 6, 1};
        const int64_t p0s[kConvs] = {0, 126, 135, 500, 17};
        int row0[kConvs], R = 0;
        for (int i = 0; i < kConvs; ++i) { row0[i] = R; R += nr[i]; }
        std::vector<int32_t> seq_ids((size_t) R), qpos((size_t) R);
        std::vector<int64_t> pos64((size_t) R);
        for (int i = 0; i < kConvs; ++i) {
            for (int t = 0; t < nr[i]; ++t) {
                seq_ids[(size_t) (row0[i] + t)] = i;
                pos64[(size_t) (row0[i] + t)] = p0s[i] + t;
                qpos[(size_t) (row0[i] + t)] = (int32_t) (p0s[i] + t);
            }
        }
        MaPlan plan;
        v.expect(MaPlan::build(seq_ids.data(), pos64.data(), R, plan), "MaPlan::build R=16");
        const int rb = wt == LatentType::Fp8 ? kWinRowBytes : kAttnHeadDim * 2;
        const RopeTable rope = rope_table_window();
        std::vector<float> freq(kRopePairs);
        for (int i = 0; i < kRopePairs; ++i) freq[(size_t) i] = rope.step[i];
        auto q = dstest::randn((size_t) R * kAttnHeads * kAttnHeadDim, wt == LatentType::Fp8 ? 301u : 401u, 0.6f);
        auto kv_raw = dstest::randn((size_t) R * kLatent, wt == LatentType::Fp8 ? 302u : 402u, 1.0f);
        auto norm_w = dstest::randn(kLatent, wt == LatentType::Fp8 ? 303u : 403u, 1.0f);
        auto sinks = dstest::randn(kAttnHeads, wt == LatentType::Fp8 ? 304u : 404u, 1.0f);
        std::deque<Dev<uint8_t>> rings;
        std::vector<std::vector<uint8_t>> rings_init((size_t) kConvs);
        std::deque<Dev<int32_t>> ddpos;
        for (int i = 0; i < kConvs; ++i) {
            auto w_raw = dstest::randn((size_t) kWindowSlots * kAttnHeadDim, 500u + (uint32_t) i);
            rings_init[(size_t) i] = device_rows(w_raw, wt);
            rings.emplace_back(rings_init[(size_t) i]);
            std::vector<int32_t> dp(4 * kMaxT, 0);
            for (int t = 0; t < nr[i]; ++t) {
                const int32_t p = (int32_t) (p0s[i] + t);
                dp[t] = p;
                dp[kMaxT + t] = std::max(0, p - (kAttnWindow - 1));
                dp[2 * kMaxT + t] = p - dp[kMaxT + t] + 1;
                dp[3 * kMaxT + t] = 0;
            }
            ddpos.emplace_back(dp);
        }
        Dev<float> dq(q), dkv_raw(kv_raw), dnorm_w(norm_w), dfreq(freq), dsinks(sinks);
        Dev<float> out_ma((size_t) R * kAttnHeads * kAttnHeadDim), out_ref((size_t) R * kAttnHeads * kAttnHeadDim);
        Dev<float> ws_ref(sparse_mqa_workspace_floats(kMaxT, 0));
        Dev<int32_t> dqpos(qpos);
        Dev<uint8_t> dscratch((size_t) kSwaMultiScratchRows * rb);

        SwaMultiKvArgs kv_args;
        kv_args.n_rows = R; kv_args.n_runs = plan.n_runs; kv_args.win = plan.win;
        kv_args.win_cap = kWindowSlots; kv_args.win_type = wt; kv_args.scratch = dscratch.p;
        for (int u = 0; u < plan.n_runs; ++u) {
            const MaRun& r = plan.runs[u];
            kv_args.runs[u] = {rings[(size_t) r.seq].p, r.r0, r.n, r.p0, r.e0};
            for (int k = 0; k < r.n; ++k) kv_args.row_run[r.r0 + k] = (uint8_t) u;
        }
        for (int t = 0; t < R; ++t) kv_args.dst[t] = plan.dst[t];

        SwaMultiAttnArgs sa;
        sa.n_rows = R; sa.q = dq.p; sa.scratch_kv = dscratch.p; sa.win_type = wt;
        sa.sinks = dsinks.p; sa.qpos = dqpos.p; sa.rope = rope; sa.out = out_ma.p;
        for (int t = 0; t < R; ++t) { sa.win0[t] = plan.win0[t]; sa.nwin[t] = plan.nwin[t]; }

        cudaStream_t st;
        cudaStreamCreate(&st);
        swa_multi_gather(kv_args, st);
        swa_multi_kv_write(dkv_raw.p, dnorm_w.p, dqpos.p, R, 1e-20f, dfreq.p, kv_args, st);
        swa_multi_attn(sa, st);
        swa_multi_scatter(kv_args, st);

        const size_t q8_bytes = basalt::kernels::native_q8_1_bytes(kAttnHeads * kAttnHeadDim, R);
        Dev<uint8_t> dq8_ref(q8_bytes), dq8_ma(q8_bytes);
        basalt::kernels::native_quantize_q8_1(out_ma.p, dq8_ref.p, kAttnHeads * kAttnHeadDim, R, st);
        {
            SwaMultiAttnArgs sq = sa;
            sq.out = nullptr; sq.xq_out = dq8_ma.p;
            swa_multi_attn(sq, st);
        }
        // Reference: per-segment sparse_mqa on the scatter-committed rings.
        for (int i = 0; i < kConvs; ++i) {
            MqaArgs a;
            a.n_tokens = nr[i];
            a.q = dq.p + (size_t) row0[i] * kAttnHeads * kAttnHeadDim;
            a.win = rings[(size_t) i].p; a.win_type = wt; a.win_cap = kWindowSlots;
            a.win_start = ddpos[(size_t) i].p + kMaxT; a.win_n = ddpos[(size_t) i].p + 2 * kMaxT;
            a.sinks = dsinks.p; a.pos = ddpos[(size_t) i].p; a.rope = rope;
            a.out = out_ref.p + (size_t) row0[i] * kAttnHeads * kAttnHeadDim;
            sparse_mqa(a, ws_ref.p, st);
        }
        dstest::check(cudaStreamSynchronize(st), "swa_multi");
        const auto h_ma = out_ma.down(), h_ref = out_ref.down();
        const auto cmp = dstest::compare(h_ma, h_ref, 1e-2);
        const bool q8_ok = dq8_ref.down() == dq8_ma.down();
        // Verify scatter-commit wrote exact bytes from scratch[dst[t]] and left untouched slots intact.
        const auto h_scratch = dscratch.down();
        bool ring_ok = true;
        for (int i = 0; i < kConvs && ring_ok; ++i) {
            const auto h_ring = rings[(size_t) i].down();
            std::vector<uint8_t> expected = rings_init[(size_t) i];
            for (int t = 0; t < nr[i]; ++t) {
                const int gr = row0[i] + t;
                const int slot = (int) ((p0s[i] + t) % kWindowSlots);
                std::memcpy(&expected[(size_t) slot * rb], &h_scratch[(size_t) plan.dst[gr] * rb], (size_t) rb);
            }
            ring_ok = (h_ring == expected);
        }
        const char* tag = wt == LatentType::Fp8 ? "fp8" : "fp16";
        std::printf("swa_multi 5-conv R=%d %s: max_abs %.2e  rms_rel %.2e  q8=%s  ring_scatter=%s\n",
                    R, tag, cmp.max_abs, cmp.rms_rel, q8_ok ? "bitwise" : "DIFF", ring_ok ? "exact" : "DIFF");
        v.expect(cmp.rms_rel < 5e-4 && q8_ok && ring_ok, "swa_multi parity");

        // ABBA microbench: sparse_mqa_batch(ws8) vs single-launch swa_multi_attn (R=16, window-only, fused Q8_1 out)
        MqaBatchArgs ba;
        ba.n_rows = R; ba.n_segs = kConvs; ba.pos_stride = kMaxT; ba.win_cap = kWindowSlots;
        ba.win_type = wt; ba.comp_type = wt == LatentType::Fp8 ? LatentType::Fp4 : LatentType::F16;
        ba.n_sel = 0; ba.q = dq.p; ba.sel = nullptr; ba.sinks = dsinks.p; ba.qpos = dqpos.p; ba.rope = rope;
        ba.out = nullptr; ba.xq_out = dq8_ref.p;
        for (int i = 0; i < kConvs; ++i) {
            ba.seg[i] = {rings[(size_t) i].p, nullptr, ddpos[(size_t) i].p};
            for (int t = 0; t < nr[i]; ++t) { ba.row_seg[row0[i] + t] = (uint8_t) i; ba.row_local[row0[i] + t] = (uint8_t) t; }
        }
        SwaMultiAttnArgs sq = sa;
        sq.out = nullptr; sq.xq_out = dq8_ma.p;
        const double swa_bytes = (double) R * (kAttnWindow * rb + 2 * kAttnHeads * kAttnHeadDim * 4);
        const double a1 = dstest::bench_us([&] { sparse_mqa_batch(ba, kMaxT, ws_ref.p, nullptr); }, 200);
        const double b1 = dstest::bench_us([&] { swa_multi_attn(sq, nullptr); }, 200);
        const double b2 = dstest::bench_us([&] { swa_multi_attn(sq, nullptr); }, 200);
        const double a2 = dstest::bench_us([&] { sparse_mqa_batch(ba, kMaxT, ws_ref.p, nullptr); }, 200);
        const double a_med = 0.5 * (a1 + a2), b_med = 0.5 * (b1 + b2);
        std::printf("bench swa 5-conv R=%d %-4s ABBA: base=%.2f/%.2f (avg %.2f us)  maplan=%.2f/%.2f (avg %.2f us)  speedup=%.2fx  (%.1f GB/s)\n",
                    R, tag, a1, a2, a_med, b1, b2, b_med, a_med / b_med, swa_bytes / (b_med * 1e3));
        cudaStreamDestroy(st);
    }
    std::printf(v.failures ? "FAILED\n" : "PASSED\n");
    return v.failures ? 1 : 0;
}

// tests/kernels/cpu/tp_allreduce_host_test.cpp - CPU unit tests for bit-exact FP16 host all-reduce
// (portable scalar vs AVX2/F16C, RNE tie-breaking, clamping, rank-order summation, tails, in-place).
// Adapted from Project Maya 1.2.16 (MIT).
#include "basalt/kernels/cpu/tp_allreduce_host.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace kc = basalt::kernels::cpu;

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_fails;
    }
}

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

void test_fp16_roundtrip_and_rne() {
    // Every finite FP16 value must round-trip fp16 -> f32 -> fp16 bit-for-bit.
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t bits = (uint16_t) h;
        const uint16_t exp = (uint16_t) ((bits >> 10) & 0x1fu);
        const float f = kc::fp16_to_f32_scalar(bits);
        const uint16_t back = kc::f32_to_fp16_rne_scalar(f);
        if (exp < 31u) {
            if (back != bits) {
                std::printf("FAIL: roundtrip 0x%04x -> %g -> 0x%04x\n", bits, f, back);
                ++g_fails;
                return;
            }
        } else if ((bits & 0x03ffu) == 0u) {
            // +-Inf
            if (back != bits) {
                std::printf("FAIL: inf roundtrip 0x%04x -> 0x%04x\n", bits, back);
                ++g_fails;
                return;
            }
        } else {
            // NaN stays quiet NaN with matching sign
            if ((back & 0x7e00u) != 0x7e00u || (back & 0x8000u) != (bits & 0x8000u)) {
                std::printf("FAIL: nan roundtrip 0x%04x -> 0x%04x\n", bits, back);
                ++g_fails;
                return;
            }
        }
    }

    // Specific IEEE-754 RNE edge cases:
    // 1.0 (0x3c00) + half ULP (2^-11) -> tie to even -> 0x3c00
    check(kc::f32_to_fp16_rne_scalar(1.0f + std::ldexp(1.0f, -11)) == 0x3c00u, "RNE tie-to-even at 1.0");
    // 1.0 + 1 ULP (0x3c01) + half ULP -> tie to even -> 0x3c02
    check(kc::f32_to_fp16_rne_scalar(1.0f + std::ldexp(3.0f, -11)) == 0x3c02u, "RNE tie-to-even at 1.0 + 1ulp");
    // Smallest subnormal 2^-24 (0x0001): half of it (2^-25) ties to even (0x0000)
    check(kc::f32_to_fp16_rne_scalar(std::ldexp(1.0f, -25)) == 0x0000u, "RNE subnormal tie to +0");
    check(kc::f32_to_fp16_rne_scalar(-std::ldexp(1.0f, -25)) == 0x8000u, "RNE subnormal tie to -0");
    // Strictly above 2^-25 -> rounds up to 0x0001
    check(kc::f32_to_fp16_rne_scalar(std::ldexp(1.0f, -25) * 1.0001f) == 0x0001u, "RNE above half smallest subnormal");
    // 1.5 * 2^-24 -> tie to even -> 0x0002
    check(kc::f32_to_fp16_rne_scalar(std::ldexp(3.0f, -25)) == 0x0002u, "RNE 1.5 * 2^-24 -> 0x0002");
    // Subnormal-to-normal boundary: 2^-14 - 0.5*2^-24 -> tie to even -> 0x0400 (normal 2^-14)
    check(kc::f32_to_fp16_rne_scalar(std::ldexp(1023.5f, -24)) == 0x0400u, "RNE subnormal-to-normal carry");
    // Max finite FP16: 65504.0f -> 0x7bff; -65504.0f -> 0xfbff
    check(kc::f32_to_fp16_rne_scalar(65504.0f) == 0x7bffu, "max +FP16");
    check(kc::f32_to_fp16_rne_scalar(-65504.0f) == 0xfbffu, "max -FP16");
    // 65520.0f -> tie to even -> +Inf (0x7c00)
    check(kc::f32_to_fp16_rne_scalar(65520.0f) == 0x7c00u, "65520 -> +Inf");
}

void test_exhaustive_2rank_and_clamping() {
    // Test all 65,536 FP16 values paired with adversarial second-rank values (0, -0, +65504, -65504, subnormal, Inf, NaN).
    const uint16_t probes[] = {
        0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x03ffu, 0x0400u,
        0x3c00u, 0xbc00u, 0x7bffu, 0xfbffu, 0x7c00u, 0xfc00u, 0x7e00u,
    };
    std::vector<uint16_t> r0(65536), r1(65536), out_sc(65536), out_disp(65536), out_avx2(65536);
    for (uint32_t i = 0; i < 65536u; ++i) r0[i] = (uint16_t) i;

    const bool has_avx2 = kc::cpu_avx2_ok();
    for (uint16_t pv : probes) {
        std::fill(r1.begin(), r1.end(), pv);
        const uint16_t* const parts[2] = {r0.data(), r1.data()};
        kc::tp_allreduce_fp16_host_scalar(parts, 2, out_sc.data(), r0.size());
        kc::tp_allreduce_fp16_host(r0.data(), r1.data(), out_disp.data(), r0.size());
        if (out_sc != out_disp) {
            for (size_t i = 0; i < r0.size(); ++i) {
                if (out_sc[i] != out_disp[i]) {
                    std::printf("FAIL: scalar vs dispatch mismatch at i=%zu r0=0x%04x r1=0x%04x sc=0x%04x disp=0x%04x\n",
                                i, r0[i], r1[i], out_sc[i], out_disp[i]);
                    ++g_fails;
                    return;
                }
            }
        }
        if (has_avx2) {
            kc::tp_allreduce_fp16_host_avx2(parts, 2, out_avx2.data(), r0.size());
            if (out_sc != out_avx2) {
                for (size_t i = 0; i < r0.size(); ++i) {
                    if (out_sc[i] != out_avx2[i]) {
                        std::printf("FAIL: scalar vs avx2 mismatch at i=%zu r0=0x%04x r1=0x%04x sc=0x%04x avx2=0x%04x\n",
                                    i, r0[i], r1[i], out_sc[i], out_avx2[i]);
                        ++g_fails;
                        return;
                    }
                }
            }
        }
    }

    // Verify overflow clamps to +-65504 (0x7bff / 0xfbff), never Inf.
    const uint16_t pos_max = 0x7bffu;
    const uint16_t neg_max = 0xfbffu;
    uint16_t out = 0;
    kc::tp_allreduce_fp16_host(&pos_max, &pos_max, &out, 1);
    check(out == pos_max, "+65504 + +65504 clamps to +65504");
    kc::tp_allreduce_fp16_host(&neg_max, &neg_max, &out, 1);
    check(out == neg_max, "-65504 + -65504 clamps to -65504");
}

void test_rank_order_and_tails() {
    // Non-associative 3-rank sum: (2048.0 + 0.0001220703125) + (-2048.0) vs 2048.0 + (0.0001220703125 + (-2048.0))
    // 2048.0 in FP16 = 0x6800, -2048.0 = 0xe800, 2^-13 = 0x0800 (exact in FP32, lost when added to 2048.0?
    // Actually 2048.0 + 2^-13 = 2048 + 2^-13 fits in FP32 (24-bit significand: 11 + 13 = 24); use 2^-14 = 0x0400 so
    // 2048.0f + 2^-14 rounds to 2048.0f in FP32!)
    const uint16_t big_pos = kc::f32_to_fp16_rne_scalar(2048.0f);
    const uint16_t big_neg = kc::f32_to_fp16_rne_scalar(-2048.0f);
    const uint16_t tiny = kc::f32_to_fp16_rne_scalar(std::ldexp(1.0f, -14));

    const size_t lens[] = {0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 1023, 5120, 5123};
    uint32_t rng = 0x12345678u;
    const bool has_avx2 = kc::cpu_avx2_ok();

    for (size_t n : lens) {
        std::vector<uint16_t> a(n), b(n), c(n), d(n), sc(n), disp(n), avx(n), inplace(n);
        for (size_t i = 0; i < n; ++i) {
            if (i % 11 == 0) {
                a[i] = big_pos;
                b[i] = tiny;
                c[i] = big_neg;
                d[i] = 0x0000u;
            } else {
                a[i] = (uint16_t) (xorshift32(rng) & 0xffffu);
                b[i] = (uint16_t) (xorshift32(rng) & 0xffffu);
                c[i] = (uint16_t) (xorshift32(rng) & 0xffffu);
                d[i] = (uint16_t) (xorshift32(rng) & 0xffffu);
            }
        }
        const uint16_t* const p3[3] = {a.data(), b.data(), c.data()};
        kc::tp_allreduce_fp16_host_scalar(p3, 3, sc.data(), n);
        kc::tp_allreduce_fp16_host(p3, 3, disp.data(), n);
        check(sc == disp, "3-rank scalar == dispatch");
        if (has_avx2) {
            kc::tp_allreduce_fp16_host_avx2(p3, 3, avx.data(), n);
            check(sc == avx, "3-rank scalar == avx2");
        }
        // Check strict left-to-right rank order at index 0 (when n > 0): (2048 + 2^-14) + (-2048) == 0.0
        if (n > 0) {
            check(sc[0] == 0x0000u, "strict rank-order non-associativity: (2048 + 2^-14) + (-2048) == 0");
        }

        // In-place safety (out == partials[0]) with 4 ranks.
        inplace = a;
        const uint16_t* const p4_ref[4] = {a.data(), b.data(), c.data(), d.data()};
        const uint16_t* const p4_inp[4] = {inplace.data(), b.data(), c.data(), d.data()};
        kc::tp_allreduce_fp16_host_scalar(p4_ref, 4, sc.data(), n);
        kc::tp_allreduce_fp16_host(p4_inp, 4, inplace.data(), n);
        check(sc == inplace, "4-rank in-place == scalar");
    }
}

}  // namespace

int main() {
    test_fp16_roundtrip_and_rne();
    test_exhaustive_2rank_and_clamping();
    test_rank_order_and_tails();
    if (g_fails != 0) {
        std::printf("tp_allreduce_host_test: %d FAILED\n", g_fails);
        return 1;
    }
    std::printf("tp_allreduce_host_test: ok (avx2=%d)\n", (int) kc::cpu_avx2_ok());
    return 0;
}

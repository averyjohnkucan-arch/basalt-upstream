// tests/models/glm5next/vision_parity_test.cpp - GPU parity and 2-layer streaming test for GLM-5.3-Flash (`glm5v`).
//
// 1. Builds synthetic 4-layer and 5-layer glm5v projector GGUFs at real ViT head/embed geometry (E=1024, H=16, D=64)
//    and compares the GPU VisionEncoder against an independent double-precision CPU oracle implementing
//    HuggingFace Glm5NextVisionModel op-for-op (w0+w1 Conv3d, RMSNorm, Q/K RMSNorm, 2D axial rotate_half RoPE,
//    full bidirectional attention, clamped SwiGLU, post_ln, Conv2d 2x2 downsample, fc, LayerNorm(1e-5), GELU_erf,
//    merger clamped SwiGLU).
// 2. Verifies 2-layer streamed vs forced-pageable resident output is bit-for-bit identical (both even and odd layer
//    counts) and that 2-layer streaming uses strictly fewer device weight bytes.
// 3. Verifies release() drops the temporary device arena and subsequent re-encodes match bit-for-bit.
// 4. Verifies GlmSession::prefill_embeddings() on the tiny glm5next pack matches prefill_chunk() with the same
//    embedding vectors, including MTP drafter cache isolation and follow-up text decode.
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/vision/mmproj.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/session.hpp"
#include "models/glm5next/vision.hpp"
#include "models/glm5next/vision_encoder.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::glm5next;

namespace {

constexpr int E = 1024, F = 2048, H = 16, D = 64, P = 14, MERGE = 2, PVALS = 3 * P * P;
constexpr int PROJ = 256, F_PROJ = 512;
constexpr float EPS = 1e-5f, CLAMP = 1.0f;   // low clamp so gate > CLAMP and |up| > CLAMP actively trigger in both ViT and merger

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("%-64s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    g_fail += !ok;
}

uint16_t bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float unbf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

struct Gguf {
    std::string kv, infos;
    std::vector<uint8_t> data;
    int n_kv = 0, n_t = 0;
    template <class T> static void put(std::string& s, T v) { s.append(reinterpret_cast<const char*>(&v), sizeof v); }
    static void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()); s += v; }
    void kv_str(const char* k, const char* v) { str(kv, k); put<uint32_t>(kv, 8); str(kv, v); ++n_kv; }
    void kv_u32(const char* k, uint32_t v) { str(kv, k); put<uint32_t>(kv, 4); put(kv, v); ++n_kv; }
    void kv_f32(const char* k, float v) { str(kv, k); put<uint32_t>(kv, 6); put(kv, v); ++n_kv; }
    void kv_f32s(const char* k, const std::vector<float>& v) {
        str(kv, k); put<uint32_t>(kv, 9); put<uint32_t>(kv, 6); put<uint64_t>(kv, v.size());
        for (float x : v) put(kv, x);
        ++n_kv;
    }
    void tensor(const std::string& name, const std::vector<uint64_t>& ne, uint32_t type, const void* p, size_t bytes) {
        str(infos, name); put<uint32_t>(infos, (uint32_t) ne.size());
        for (uint64_t d : ne) put(infos, d);
        put(infos, type); put<uint64_t>(infos, data.size());
        data.insert(data.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + bytes);
        data.resize((data.size() + 31) / 32 * 32);
        ++n_t;
    }
    std::string bytes() const {
        std::string h = "GGUF";
        put<uint32_t>(h, 3); put<uint64_t>(h, (uint64_t) n_t); put<uint64_t>(h, (uint64_t) n_kv);
        h += kv; h += infos;
        h.resize((h.size() + 31) / 32 * 32);
        return h + std::string(reinterpret_cast<const char*>(data.data()), data.size());
    }
};

struct TempDir {
    std::filesystem::path dir;
    TempDir() {
        std::random_device rd;
        do {
            dir = std::filesystem::temp_directory_path() /
                  ("basalt-glm5v-gpu-" + std::to_string(rd()) + "-" + std::to_string(rd()));
        } while (!std::filesystem::create_directory(dir));
    }
    ~TempDir() { std::error_code ignored; std::filesystem::remove_all(dir, ignored); }
};

using Weights = std::map<std::string, std::vector<float>>;

void write_glm5v(const std::string& path, int layers, uint32_t seed, Weights& W) {
    W.clear();
    std::mt19937 rng(seed);
    auto randn = [&](size_t n, float sd, float mean = 0.f) {
        std::normal_distribution<float> nd(mean, sd);
        std::vector<float> v(n);
        for (float& x : v) x = nd(rng);
        return v;
    };
    Gguf g;
    g.kv_str("general.architecture", "clip");
    g.kv_str("clip.projector_type", kVisionProjector);
    g.kv_u32("clip.vision.image_size", 448);
    g.kv_u32("clip.vision.patch_size", P);
    g.kv_u32("clip.vision.embedding_length", E);
    g.kv_u32("clip.vision.feed_forward_length", F);
    g.kv_u32("clip.vision.block_count", (uint32_t) layers);
    g.kv_u32("clip.vision.attention.head_count", H);
    g.kv_u32("clip.vision.projection_dim", PROJ);
    g.kv_u32("clip.vision.spatial_merge_size", MERGE);
    g.kv_u32("clip.vision.image_min_pixels", 4 * 28 * 28);
    g.kv_u32("clip.vision.image_max_pixels", 2048 * 28 * 28);
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", EPS);
    g.kv_f32("clip.vision.swiglu_clamp", CLAMP);
    g.kv_f32s("clip.vision.image_mean", {0.48145466f, 0.4578275f, 0.40821073f});
    g.kv_f32s("clip.vision.image_std", {0.26862954f, 0.26130258f, 0.27577711f});

    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> ne, std::vector<float> v) {
        g.tensor(name, ne, 0, v.data(), v.size() * 4);
        W[name] = std::move(v);
    };
    auto add_bf16 = [&](const std::string& name, std::vector<uint64_t> ne, std::vector<float> v) {
        std::vector<uint16_t> b(v.size());
        for (size_t i = 0; i < v.size(); ++i) { b[i] = bf16(v[i]); v[i] = unbf16(b[i]); }
        g.tensor(name, ne, 30, b.data(), b.size() * 2);
        W[name] = std::move(v);
    };

    add_f32("v.patch_embd.weight", {P, P, 3, E}, randn((size_t) E * PVALS, 0.03f));
    add_f32("v.patch_embd.weight.1", {P, P, 3, E}, randn((size_t) E * PVALS, 0.03f));
    add_f32("v.patch_embd.bias", {E}, randn(E, 0.02f));
    add_f32("v.post_ln.weight", {E}, randn(E, 0.05f, 1.f));
    add_f32("mm.patch_merger.weight", {2, 2, E, PROJ}, randn((size_t) PROJ * 4 * E, 0.02f));
    add_f32("mm.patch_merger.bias", {PROJ}, randn(PROJ, 0.02f));
    add_bf16("mm.model.fc.weight", {PROJ, PROJ}, randn((size_t) PROJ * PROJ, 0.04f));
    add_f32("mm.post_norm.weight", {PROJ}, randn(PROJ, 0.05f, 1.f));
    add_f32("mm.post_norm.bias", {PROJ}, randn(PROJ, 0.02f));
    add_bf16("mm.gate.weight", {PROJ, F_PROJ}, randn((size_t) F_PROJ * PROJ, 0.04f));
    add_bf16("mm.up.weight", {PROJ, F_PROJ}, randn((size_t) F_PROJ * PROJ, 0.04f));
    add_bf16("mm.down.weight", {F_PROJ, PROJ}, randn((size_t) PROJ * F_PROJ, 0.04f));

    for (int l = 0; l < layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        add_f32(p + "ln1.weight", {E}, randn(E, 0.05f, 1.f));
        add_f32(p + "ln2.weight", {E}, randn(E, 0.05f, 1.f));
        add_f32(p + "attn_q_norm.weight", {D}, randn(D, 0.05f, 1.f));
        add_f32(p + "attn_k_norm.weight", {D}, randn(D, 0.05f, 1.f));
        add_f32(p + "attn_qkv.bias", {3 * E}, randn(3 * E, 0.02f));
        add_f32(p + "attn_out.bias", {E}, randn(E, 0.02f));
        add_f32(p + "ffn_gate.bias", {F}, randn(F, 0.5f));
        add_f32(p + "ffn_up.bias", {F}, randn(F, 0.5f));
        add_f32(p + "ffn_down.bias", {E}, randn(E, 0.02f));
        add_bf16(p + "attn_qkv.weight", {E, 3 * E}, randn((size_t) 3 * E * E, 0.02f));
        add_bf16(p + "attn_out.weight", {E, E}, randn((size_t) E * E, 0.02f));
        add_bf16(p + "ffn_gate.weight", {E, F}, randn((size_t) F * E, 0.03f));
        add_bf16(p + "ffn_up.weight", {E, F}, randn((size_t) F * E, 0.03f));
        add_bf16(p + "ffn_down.weight", {F, E}, randn((size_t) E * F, 0.02f));
    }

    const std::string b = g.bytes();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(b.data(), 1, b.size(), f) != b.size()) std::exit(2);
    std::fclose(f);
}

// Independent double-precision CPU oracle mirroring HuggingFace Glm5NextVisionModel line-for-line.
std::vector<double> oracle_forward(const Weights& W, int layers, const std::vector<float>& patches, const ImagePlan& pl) {
    const int n = pl.n_patches(), m = pl.n_tokens();
    auto matmul = [](const std::vector<double>& X, const std::vector<float>& Wm, int M, int N, int K,
                     const std::vector<float>* bias = nullptr) {
        std::vector<double> Y((size_t) M * N, 0.0);
        for (int r = 0; r < M; ++r)
            for (int o = 0; o < N; ++o) {
                double s = bias ? (double) (*bias)[(size_t) o] : 0.0;
                for (int k = 0; k < K; ++k) s += X[(size_t) r * K + k] * (double) Wm[(size_t) o * K + k];
                Y[(size_t) r * N + o] = s;
            }
        return Y;
    };
    auto rmsnorm = [](const std::vector<double>& X, const std::vector<float>& w, int M, int K, double eps) {
        std::vector<double> Y((size_t) M * K);
        for (int r = 0; r < M; ++r) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += X[(size_t) r * K + k] * X[(size_t) r * K + k];
            const double inv = 1.0 / std::sqrt(s / (double) K + eps);
            for (int k = 0; k < K; ++k) Y[(size_t) r * K + k] = X[(size_t) r * K + k] * inv * (double) w[(size_t) k];
        }
        return Y;
    };
    auto layernorm_gelu = [](const std::vector<double>& X, const std::vector<float>& w, const std::vector<float>& b,
                             int M, int K, double eps) {
        std::vector<double> Y((size_t) M * K);
        for (int r = 0; r < M; ++r) {
            double sum = 0.0;
            for (int k = 0; k < K; ++k) sum += X[(size_t) r * K + k];
            const double mean = sum / (double) K;
            double var = 0.0;
            for (int k = 0; k < K; ++k) { const double d = X[(size_t) r * K + k] - mean; var += d * d; }
            const double inv = 1.0 / std::sqrt(var / (double) K + eps);
            for (int k = 0; k < K; ++k) {
                const double v = (X[(size_t) r * K + k] - mean) * inv * (double) w[(size_t) k] + (double) b[(size_t) k];
                Y[(size_t) r * K + k] = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
            }
        }
        return Y;
    };

    // 1. Patch embed (w0 + w1) + bias
    std::vector<float> wp((size_t) E * PVALS);
    const auto& w0 = W.at("v.patch_embd.weight");
    const auto& w1 = W.at("v.patch_embd.weight.1");
    for (size_t i = 0; i < wp.size(); ++i) wp[i] = w0[i] + w1[i];
    std::vector<double> pd(patches.begin(), patches.end());
    std::vector<double> x = matmul(pd, wp, n, E, PVALS, &W.at("v.patch_embd.bias"));

    // 2. 2D axial RoPE
    std::vector<float> ch, sh;
    vision_rope_table(pl.gx, pl.gy, pl.merge, D, kVisionRopeTheta, ch, sh);

    // 3. ViT blocks
    for (int l = 0; l < layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const auto h1 = rmsnorm(x, W.at(p + "ln1.weight"), n, E, EPS);
        const auto qkv = matmul(h1, W.at(p + "attn_qkv.weight"), n, 3 * E, E, &W.at(p + "attn_qkv.bias"));
        const auto& qnw = W.at(p + "attn_q_norm.weight");
        const auto& knw = W.at(p + "attn_k_norm.weight");

        std::vector<double> q((size_t) n * E), k((size_t) n * E), v((size_t) n * E);
        for (int t = 0; t < n; ++t) {
            for (int h = 0; h < H; ++h) {
                double qs = 0.0, ks = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double qv = qkv[(size_t) t * 3 * E + h * D + d];
                    const double kv = qkv[(size_t) t * 3 * E + E + h * D + d];
                    qs += qv * qv;
                    ks += kv * kv;
                    v[(size_t) t * E + h * D + d] = qkv[(size_t) t * 3 * E + 2 * E + h * D + d];
                }
                const double qi = 1.0 / std::sqrt(qs / D + EPS);
                const double ki = 1.0 / std::sqrt(ks / D + EPS);
                double qn[D], kn[D];
                for (int d = 0; d < D; ++d) {
                    qn[d] = qkv[(size_t) t * 3 * E + h * D + d] * qi * (double) qnw[d];
                    kn[d] = qkv[(size_t) t * 3 * E + E + h * D + d] * ki * (double) knw[d];
                }
                for (int d = 0; d < D / 2; ++d) {
                    const double cs = ch[(size_t) t * 32 + d], sn = sh[(size_t) t * 32 + d];
                    q[(size_t) t * E + h * D + d] = qn[d] * cs - qn[d + 32] * sn;
                    q[(size_t) t * E + h * D + d + 32] = qn[d + 32] * cs + qn[d] * sn;
                    k[(size_t) t * E + h * D + d] = kn[d] * cs - kn[d + 32] * sn;
                    k[(size_t) t * E + h * D + d + 32] = kn[d + 32] * cs + kn[d] * sn;
                }
            }
        }

        std::vector<double> ao((size_t) n * E, 0.0);
        const double scale = 1.0 / std::sqrt((double) D);
        for (int h = 0; h < H; ++h) {
            for (int i = 0; i < n; ++i) {
                std::vector<double> sc((size_t) n);
                double mx = -1e300;
                for (int j = 0; j < n; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += q[(size_t) i * E + h * D + d] * k[(size_t) j * E + h * D + d];
                    sc[(size_t) j] = dot * scale;
                    mx = std::max(mx, sc[(size_t) j]);
                }
                double sum = 0.0;
                for (int j = 0; j < n; ++j) { sc[(size_t) j] = std::exp(sc[(size_t) j] - mx); sum += sc[(size_t) j]; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < n; ++j) acc += (sc[(size_t) j] / sum) * v[(size_t) j * E + h * D + d];
                    ao[(size_t) i * E + h * D + d] = acc;
                }
            }
        }
        const auto o = matmul(ao, W.at(p + "attn_out.weight"), n, E, E, &W.at(p + "attn_out.bias"));
        for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];

        const auto h2 = rmsnorm(x, W.at(p + "ln2.weight"), n, E, EPS);
        const auto g = matmul(h2, W.at(p + "ffn_gate.weight"), n, F, E, &W.at(p + "ffn_gate.bias"));
        const auto u = matmul(h2, W.at(p + "ffn_up.weight"), n, F, E, &W.at(p + "ffn_up.bias"));
        std::vector<double> mid((size_t) n * F);
        for (size_t i = 0; i < mid.size(); ++i) {
            const double gv = std::min(g[i], (double) CLAMP);
            const double uv = std::clamp(u[i], -(double) CLAMP, (double) CLAMP);
            mid[i] = (gv / (1.0 + std::exp(-gv))) * uv;
        }
        const auto dn = matmul(mid, W.at(p + "ffn_down.weight"), n, E, F, &W.at(p + "ffn_down.bias"));
        for (size_t i = 0; i < x.size(); ++i) x[i] += dn[i];
    }

    // 4. Post RMSNorm + 2x2 permute + Conv2d downsample + merger
    x = rmsnorm(x, W.at("v.post_ln.weight"), n, E, EPS);
    std::vector<double> perm((size_t) m * 4 * E);
    for (int row = 0; row < m; ++row)
        for (int c = 0; c < E; ++c)
            for (int q = 0; q < 4; ++q)
                perm[(size_t) row * 4 * E + c * 4 + q] = x[((size_t) row * 4 + q) * E + c];

    auto h = matmul(perm, W.at("mm.patch_merger.weight"), m, PROJ, 4 * E, &W.at("mm.patch_merger.bias"));
    h = matmul(h, W.at("mm.model.fc.weight"), m, PROJ, PROJ);
    h = layernorm_gelu(h, W.at("mm.post_norm.weight"), W.at("mm.post_norm.bias"), m, PROJ, 1e-5);
    const auto mg = matmul(h, W.at("mm.gate.weight"), m, F_PROJ, PROJ);
    const auto mu = matmul(h, W.at("mm.up.weight"), m, F_PROJ, PROJ);
    std::vector<double> mmid((size_t) m * F_PROJ);
    for (size_t i = 0; i < mmid.size(); ++i) {
        const double gv = std::min(mg[i], (double) CLAMP);
        const double uv = std::clamp(mu[i], -(double) CLAMP, (double) CLAMP);
        mmid[i] = (gv / (1.0 + std::exp(-gv))) * uv;
    }
    return matmul(mmid, W.at("mm.down.weight"), m, PROJ, F_PROJ);
}

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    if (got.size() != ref.size() || got.empty()) return 1e9;
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = (double) got[i] - ref[i];
        d2 += d * d;
        r2 += ref[i] * ref[i];
    }
    return std::sqrt(d2 / std::max(r2, 1e-300));
}

bool bitwise(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void run_encoder_case(const TempDir& tmp, int layers, uint32_t seed) {
    const std::string path = (tmp.dir / ("glm5v_" + std::to_string(layers) + ".gguf")).string();
    Weights W;
    write_glm5v(path, layers, seed, W);
    basalt::vision::Mmproj mp;
    std::string err;
    check(mp.open(basalt::core::FileRange(path), err, kVisionProjector), "open synthetic " + std::to_string(layers) + "L glm5v");

    VisionEncoder streamed, pageable;
    pageable.set_fail_pinned_weights(true);
    std::string serr, rerr;
    check(streamed.stage_mmproj(mp, PROJ, serr, false) && pageable.stage_mmproj(mp, PROJ, rerr, false),
          std::to_string(layers) + "L stage pinned & pageable");
    check(!pageable.weights_pinned() && pageable.streamable() == (layers > 2),
          std::to_string(layers) + "L pin-refusal keeps 2-layer streaming mode");

    ImagePlan pl;
    check(streamed.plan_for(84, 56, pl, serr), std::to_string(layers) + "L plan 84x56");
    std::mt19937 rng(seed + 100);
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<float> patches((size_t) pl.n_patches() * PVALS);
    for (float& x : patches) x = nd(rng);

    std::vector<float> s_out, r_out, s_out2;
    check(streamed.encode_patches(patches, pl, s_out, serr) && pageable.encode_patches(patches, pl, r_out, rerr),
          std::to_string(layers) + "L encode 84x56 (24 patches, 6 tokens)");
    check(streamed.layers_streamed() == (layers > 2) && pageable.layers_streamed() == (layers > 2),
          std::to_string(layers) + "L pinned and pageable use 2-layer slots");
    check(pageable.device_weight_bytes() == streamed.device_weight_bytes(),
          std::to_string(layers) + "L pin-refusal keeps exact two-slot VRAM budget");
    if (layers > 2) {
        check(streamed.device_weight_bytes() < streamed.weights_bytes(),
              std::to_string(layers) + "L 2-layer weights smaller than full tower (" +
                  std::to_string(streamed.device_weight_bytes() >> 20) + " vs " +
                  std::to_string(streamed.weights_bytes() >> 20) + " MiB)");
    }
    check(bitwise(s_out, r_out), std::to_string(layers) + "L pinned vs pageable streamed bitwise match");

    const auto ref = oracle_forward(W, layers, patches, pl);
    const double err_l2 = rel_l2(s_out, ref);
    std::printf("  %dL GPU vs double oracle rel_l2 = %.4e\n", layers, err_l2);
    check(std::isfinite(err_l2) && err_l2 < 1.5e-2, std::to_string(layers) + "L GPU vs double oracle < 1.5e-2");

    // Release drops arena (0 VRAM at rest) and re-encode stays bit-exact.
    streamed.release();
    check(streamed.needs_region(pl), std::to_string(layers) + "L release drops device arena");
    check(streamed.encode_patches(patches, pl, s_out2, serr) && bitwise(s_out, s_out2),
          std::to_string(layers) + "L re-encode after release bitwise match");

    // Multi-chunk parity (n = 4,356 > kChunkRows = 4096 and m = 1,089 > kMergeChunk = 1024) on 4L fixture.
    if (layers == 4) {
        ImagePlan cpl;
        check(streamed.plan_for(924, 924, cpl, serr) && cpl.n_patches() == 4356 && cpl.n_tokens() == 1089,
              "4L plan 924x924 multi-chunk (4356 patches, 1089 tokens)");
        std::vector<float> big_patches((size_t) cpl.n_patches() * PVALS);
        for (float& x : big_patches) x = nd(rng);
        std::vector<float> s_big, r_big;
        check(streamed.encode_patches(big_patches, cpl, s_big, serr) &&
                  pageable.encode_patches(big_patches, cpl, r_big, rerr) && bitwise(s_big, r_big),
              "4L multi-chunk (n>4096, m>1024) pinned vs pageable streamed bitwise match");
    }
    // Also verify end-to-end decoded RGB Image path + warm_up = true on a non-square image requiring bicubic/padding.
    {
        VisionEncoder warm_enc;
        std::string werr;
        check(warm_enc.stage_mmproj(mp, PROJ, werr, /*warm_up=*/true),
              std::to_string(layers) + "L stage with warm_up=true");
        basalt::vision::Image rgb;
        rgb.w = 91; rgb.h = 63;
        rgb.rgb.resize((size_t) rgb.w * rgb.h * 3);
        for (size_t i = 0; i < rgb.rgb.size(); ++i) rgb.rgb[i] = (uint8_t) ((i * 37 + 13) & 255);
        ImagePlan rpl;
        std::vector<float> rows_rgb, rows_direct;
        int n_rows = 0;
        basalt::model::ImageGrid grid{};
        check(warm_enc.plan_for(rgb.w, rgb.h, rpl, werr) &&
                  warm_enc.encode(rgb, rpl, rows_rgb, n_rows, grid, werr) &&
                  n_rows == rpl.n_tokens() && grid.nx == rpl.ow && grid.ny == rpl.oh &&
                  grid.w == rpl.target_w && grid.h == rpl.target_h,
              std::to_string(layers) + "L VisionEncoder::encode(Image) shape & grid");
        std::vector<float> rgb_patches;
        image_patches(rgb, rpl, mp.hp().mean, mp.hp().std, rgb_patches);
        check(warm_enc.encode_patches(rgb_patches, rpl, rows_direct, werr) && bitwise(rows_rgb, rows_direct),
              std::to_string(layers) + "L encode(Image) bitwise matches encode_patches");
        warm_enc.release();
    }

    streamed.release();
    pageable.release();
}

void test_session_prefill_embeddings(const TempDir& tmp) {
    const std::string pack_path = (tmp.dir / "tiny_glm5next.basalt").string();
    const std::string cmd = "python3 \"" + std::string(GLM_SRC_DIR) + "/tools/convert/glm5next_tiny_pack.py\" \"" + pack_path + "\"";
    if (std::system(cmd.c_str()) != 0) {
        check(false, "generate tiny glm5next pack");
        return;
    }

    auto load_model = [&](std::unique_ptr<GlmModel>& m, std::unique_ptr<basalt::model::ModelSession>& s) -> bool {
        m = std::make_unique<GlmModel>();
        basalt::model::LoadRequest req;
        req.paths = {pack_path};
        req.max_context = 64;
        req.spec = 2;
        req.draft = true;
        basalt::core::LoadPlan reads;
        std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions;
        if (!m->plan(req, reads, sessions).ok()) return false;
        std::string err;
        basalt::core::Loader loader;
        if (!loader.run(reads, err) || !m->attach(req, sessions).ok() || sessions.empty()) return false;
        s = std::move(sessions.front());
        return true;
    };

    std::unique_ptr<GlmModel> m1, m2;
    std::unique_ptr<basalt::model::ModelSession> s1, s2;
    if (!load_model(m1, s1) || !load_model(m2, s2)) {
        check(false, "load tiny glm5next models for prefill_embeddings");
        return;
    }

    // Read real token embeddings for tokens [1, 2, 1] from the pack's token_embd.weight (F32 in tiny pack, vocab=3),
    // feed [0] as text, [1, 2, 1] via prefill_embeddings, and [0] as text; compare against plain [0, 1, 2, 1, 0] text!
    const TensorRef* emb = m1->pack().find("token_embd.weight");
    const int E_tiny = m1->geo().n_embd;
    const int V_tiny = m1->geo().n_vocab;
    check(emb != nullptr && emb->type == 0 && V_tiny >= 3, "tiny pack has f32 token_embd.weight (vocab >= 3)");
    if (!emb || emb->type != 0 || V_tiny < 3) return;

    const int32_t full_toks[5] = {0, 1, 2, 1, 0};
    std::vector<float> rows((size_t) 3 * (size_t) E_tiny);
    std::FILE* fp = std::fopen(pack_path.c_str(), "rb");
    if (!fp) { check(false, "open tiny pack for embedding read"); return; }
    for (int i = 0; i < 3; ++i) {
        const int tok = full_toks[1 + i];
        std::fseek(fp, (long) (emb->offset + (uint64_t) tok * (uint64_t) E_tiny * sizeof(float)), SEEK_SET);
        if (std::fread(rows.data() + (size_t) i * E_tiny, sizeof(float), (size_t) E_tiny, fp) != (size_t) E_tiny) {
            std::fclose(fp);
            check(false, "read tiny pack embeddings");
            return;
        }
    }
    std::fclose(fp);

    basalt::model::PrefillRequest pr_full;
    pr_full.tokens = full_toks;
    pr_full.n_tokens = 5;
    pr_full.pos = 0;
    pr_full.total_tokens = 5;
    const auto r_full = s1->prefill_chunk(pr_full);
    if (!r_full.ok()) std::printf("  reference prefill error: %s\n", r_full.message.c_str());
    check(r_full.ok(), "reference text-only prefill [0,1,2,1,0]");

    const int32_t t0 = full_toks[0], t4 = full_toks[4];
    basalt::model::PrefillRequest p0;
    p0.tokens = &t0; p0.n_tokens = 1; p0.pos = 0; p0.total_tokens = 5;
    basalt::model::PrefillRequest p2;
    p2.tokens = &t4; p2.n_tokens = 1; p2.pos = 4; p2.total_tokens = 5;
    basalt::model::PrefillCallbacks cb;
    int prog = 0;
    cb.progress = [&](int n) { prog = n; };
    const auto rp0 = s2->prefill_chunk(p0);
    const auto rpe = rp0.ok() ? s2->prefill_embeddings(rows.data(), 3, 1, {3, 1, 84, 28}, cb) : rp0;
    const auto rp2 = rpe.ok() ? s2->prefill_chunk(p2) : rpe;
    if (!rp0.ok()) std::printf("  split p0 error: %s\n", rp0.message.c_str());
    else if (!rpe.ok()) std::printf("  split prefill_embeddings error: %s\n", rpe.message.c_str());
    else if (!rp2.ok()) std::printf("  split p2 error: %s\n", rp2.message.c_str());
    check(rp0.ok() && rpe.ok() && prog == 3 && rp2.ok(),
          "split text + prefill_embeddings + text");

    std::vector<float> lg1((size_t) V_tiny), lg2((size_t) V_tiny);
    const int32_t next_tok = 2;
    int32_t pick1 = -1, pick2 = -1;
    basalt::model::DecodeRequest dr1, dr2;
    dr1.tokens = &next_tok; dr1.n_tokens = 1; dr1.pos = 5; dr1.logits = lg1.data(); dr1.next_token = &pick1;
    dr2.tokens = &next_tok; dr2.n_tokens = 1; dr2.pos = 5; dr2.logits = lg2.data(); dr2.next_token = &pick2;
    const auto rd1 = s1->decode_window(dr1);
    const auto rd2 = s2->decode_window(dr2);
    if (!rd1.ok()) std::printf("  decode s1 error: %s\n", rd1.message.c_str());
    if (!rd2.ok()) std::printf("  decode s2 error: %s\n", rd2.message.c_str());
    check(rd1.ok() && rd2.ok(), "decode after prefill_embeddings");

    bool finite = true;
    double max_diff = 0.0;
    for (int v = 0; v < V_tiny; ++v) {
        if (!std::isfinite(lg1[(size_t) v]) || !std::isfinite(lg2[(size_t) v])) finite = false;
        else max_diff = std::max(max_diff, (double) std::fabs(lg1[(size_t) v] - lg2[(size_t) v]));
    }
    std::printf("  prefill_embeddings vs text logits max_diff=%.4e finite=%d picks=%d/%d\n", max_diff, (int) finite,
                pick1, pick2);
    check(finite && std::isfinite(max_diff) && max_diff < 5e-2 && pick1 == pick2,
          "prefill_embeddings matches text embeddings through full GlmSession");

    // Verify encode_image refuses cleanly when started without --vision.
    {
        std::vector<float> dummy_rows;
        int dummy_n = 0;
        basalt::model::ImageGrid dummy_grid{};
        const uint8_t dummy_bytes[4] = {0, 0, 0, 0};
        const auto res = s1->encode_image(dummy_bytes, sizeof dummy_bytes, dummy_rows, dummy_n, dummy_grid);
        check(res.status == basalt::model::Status::NotImplemented, "encode_image returns NotImplemented without --vision");
    }

    // Verify MTP drafter runs cleanly across prefill_embeddings boundary (exercises mtp_rows(..., embd_rows)).
    check(s1->max_window() >= 2 && s2->max_window() >= 2, "tiny pack enables MTP drafter (max_window >= 2)");
    if (s1->max_window() >= 2 && s2->max_window() >= 2) {
        int32_t d1 = -1, d2 = -1;
        float c1 = 0.f, c2 = 0.f;
        int n1 = 0, n2 = 0;
        basalt::model::ModelSession::DraftNeed need{};
        const auto db1 = s1->draft_begin(pick1, 6, 1);
        const auto de1 = db1.ok() ? s1->draft_end(&d1, &c1, 1, n1, need) : db1;
        const auto db2 = s2->draft_begin(pick2, 6, 1);
        const auto de2 = db2.ok() ? s2->draft_end(&d2, &c2, 1, n2, need) : db2;
        if (!db1.ok()) std::printf("  draft s1 begin error: %s\n", db1.message.c_str());
        else if (!de1.ok()) std::printf("  draft s1 end error: %s\n", de1.message.c_str());
        if (!db2.ok()) std::printf("  draft s2 begin error: %s\n", db2.message.c_str());
        else if (!de2.ok()) std::printf("  draft s2 end error: %s\n", de2.message.c_str());
        const bool ok_d = db1.ok() && de1.ok() && n1 == 1 && db2.ok() && de2.ok() && n2 == 1;
        check(ok_d && d1 == d2 && std::fabs(c1 - c2) < 5e-2f,
              "MTP drafter after prefill_embeddings matches text-only prefill");
    }
}

}  // namespace

int main() {
    if (cudaFree(nullptr) != cudaSuccess) { std::printf("no CUDA device\n"); return 77; }
    TempDir tmp;
    run_encoder_case(tmp, 4, 17);
    run_encoder_case(tmp, 5, 29);
    test_session_prefill_embeddings(tmp);
    check(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess, "no CUDA error left behind");
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}

// tests/models/glm5next/vision_test.cpp - CPU unit tests for GLM-5.3-Flash (glm5v) vision preprocessing,
// smart_resize against HuggingFace Glm5NextImageProcessor, merge-block patchify, 2D axial RoPE, and Mmproj parsing.
#include "basalt/core/model_file.hpp"
#include "basalt/vision/mmproj.hpp"
#include "models/glm5next/vision.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::glm5next;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_fail;
    }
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
                  ("basalt-glm5v-cpu-" + std::to_string(rd()) + "-" + std::to_string(rd()));
        } while (!std::filesystem::create_directory(dir));
    }
    ~TempDir() { std::error_code ignored; std::filesystem::remove_all(dir, ignored); }
};

void test_smart_resize() {
    // Exact ground truth from HF transformers Glm5NextImageProcessor.resize / smart_resize
    // (num_frames=2, temporal_factor=2, factor=28, min_image_tokens=16, max_image_tokens=8000).
    struct Case { int w, h, tw, th, cw, ch; };
    const Case cases[] = {
        {10, 10, 112, 112, 112, 112},
        {28, 28, 112, 112, 112, 112},
        {50, 30, 168, 112, 168, 100},
        {100, 80, 140, 112, 140, 112},
        {112, 112, 112, 112, 112, 112},
        {224, 224, 224, 224, 224, 224},
        {300, 300, 308, 308, 300, 300},
        {448, 448, 448, 448, 448, 448},
        {1920, 1080, 1932, 1092, 1920, 1080},
        {4000, 3000, 2884, 2156, 2874, 2156},
        {6000, 4000, 3052, 2044, 3052, 2034},
        {10000, 200, 10024, 224, 10000, 200},
        {200, 10000, 224, 10024, 200, 10000},
        {1, 100, 28, 1120, 11, 1120},
    };
    for (const Case& c : cases) {
        ImagePlan pl;
        std::string err;
        const bool ok = plan_image(c.w, c.h, pl, err);
        const std::string tag = std::to_string(c.w) + "x" + std::to_string(c.h);
        check(ok && pl.target_w == c.tw && pl.target_h == c.th && pl.content_w == c.cw && pl.content_h == c.ch &&
                  pl.gx == c.tw / 14 && pl.gy == c.th / 14 && pl.ow == c.tw / 28 && pl.oh == c.th / 28 &&
                  pl.n_tokens() >= kVisionMinTokens && pl.n_tokens() <= kVisionMaxTokens,
              "smart_resize " + tag + " got " + std::to_string(pl.target_w) + "x" + std::to_string(pl.target_h) +
                  " content " + std::to_string(pl.content_w) + "x" + std::to_string(pl.content_h));
    }

    // Invalid inputs are refused cleanly.
    ImagePlan bad;
    std::string err;
    check(!plan_image(0, 100, bad, err) && !err.empty(), "refuse w == 0");
    check(!plan_image(100, -5, bad, err) && !err.empty(), "refuse h < 0");
    check(!plan_image(100, 100, bad, err, 0, 2, 16, 8000), "refuse patch == 0");
    check(!plan_image(100, 100, bad, err, 14, 2, 100, 16), "refuse min_tokens > max_tokens");
}

void test_patchify_and_padding() {
    // 140x112 canvas with 120x95 content (no resize, only right/bottom zero-padding).
    ImagePlan pl;
    pl.target_w = 140; pl.target_h = 112;
    pl.content_w = 120; pl.content_h = 95;
    pl.patch = 14; pl.merge = 2;
    pl.gx = 10; pl.gy = 8; pl.ow = 5; pl.oh = 4;

    basalt::vision::Image img;
    img.w = 120; img.h = 95;
    img.rgb.resize((size_t) img.w * (size_t) img.h * 3);
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x) {
            img.rgb[((size_t) y * img.w + x) * 3 + 0] = (uint8_t) ((x * 7 + y * 3) & 255);
            img.rgb[((size_t) y * img.w + x) * 3 + 1] = (uint8_t) ((x * 5 + y * 11 + 17) & 255);
            img.rgb[((size_t) y * img.w + x) * 3 + 2] = (uint8_t) ((x * 13 + y * 2 + 41) & 255);
        }

    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    std::vector<float> patches;
    image_patches(img, pl, mean, stdv, patches);
    check(patches.size() == (size_t) pl.n_patches() * kVisionPatchValues, "patchify output element count");

    // Verify every single patch value in merge-block order (by, bx, dy, dx, c, y, x).
    double max_err = 0.0;
    size_t idx = 0;
    for (int by = 0; by < pl.oh; ++by)
        for (int bx = 0; bx < pl.ow; ++bx)
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx, ++idx) {
                    const int py = by * 2 + dy, px = bx * 2 + dx;
                    for (int c = 0; c < 3; ++c)
                        for (int y = 0; y < 14; ++y)
                            for (int x = 0; x < 14; ++x) {
                                const int iy = py * 14 + y, ix = px * 14 + x;
                                const uint8_t u = (iy < img.h && ix < img.w)
                                                      ? img.rgb[((size_t) iy * img.w + ix) * 3 + c]
                                                      : 0;
                                const float want = ((float) u / 255.0f - mean[c]) / stdv[c];
                                const float got = patches[idx * kVisionPatchValues + c * 196 + y * 14 + x];
                                max_err = std::max(max_err, (double) std::fabs(got - want));
                            }
                }
    check(max_err < 1e-6, "patchify exact pixel and zero-pad normalization");

    // Bicubic resize + right/bottom zero-padding (downscaling a 200x150 uniform-channel image into max_tokens=20).
    {
        ImagePlan rpl;
        std::string rerr;
        check(plan_image(200, 150, rpl, rerr, 14, 2, 4, 20), "plan 200x150 with max_tokens=20");
        check(rpl.content_w < 200 && rpl.content_h < 150 && rpl.content_w <= rpl.target_w && rpl.content_h <= rpl.target_h,
              "bicubic resize shrinks content below source");
        basalt::vision::Image solid;
        solid.w = 200; solid.h = 150;
        solid.rgb.resize((size_t) solid.w * solid.h * 3);
        for (size_t i = 0; i < (size_t) solid.w * solid.h; ++i) {
            solid.rgb[i * 3 + 0] = 200;
            solid.rgb[i * 3 + 1] = 100;
            solid.rgb[i * 3 + 2] = 50;
        }
        std::vector<float> rpatches;
        image_patches(solid, rpl, mean, stdv, rpatches);
        check(rpatches.size() == (size_t) rpl.n_patches() * kVisionPatchValues, "bicubic resized patchify count");
        // Pixel (0, 0) is inside content (200, 100, 50); pixel (target_w-1, target_h-1) is zero-padded if content < target.
        const float want_r0 = (200.0f / 255.0f - mean[0]) / stdv[0];
        check(std::fabs(rpatches[0] - want_r0) < 1e-2f, "bicubic resized top-left preserves solid color");
        if (rpl.content_w < rpl.target_w) {
            // Rightmost patch in top row: bx = ow - 1, by = 0, dx = 1, dy = 0 -> patch idx = (ow - 1) * 4 + 1, x = 13, y = 0.
            const size_t ridx = (size_t) (rpl.ow - 1) * 4 + 1;
            const float want_pad0 = (0.0f - mean[0]) / stdv[0];
            check(std::fabs(rpatches[ridx * kVisionPatchValues + 13] - want_pad0) < 1e-5f,
                  "bicubic resized right padding is exact zero-pad");
        }
    }

    // Degenerate image clears patches safely.
    basalt::vision::Image empty;
    image_patches(empty, pl, mean, stdv, patches);
    check(patches.empty(), "empty image clears patches");
}

void test_axial_rope() {
    std::vector<float> ch, sh;
    const int gx = 6, gy = 4, merge = 2, D = 64;
    vision_rope_table(gx, gy, merge, D, 10000.0f, ch, sh);
    check(ch.size() == (size_t) gx * gy * 32 && sh.size() == (size_t) gx * gy * 32, "rope table shape");

    double max_err = 0.0;
    for (int t = 0; t < gx * gy; ++t) {
        const int grp = t / 4, rem = t % 4;
        const int h = (grp / (gx / 2)) * 2 + rem / 2;
        const int w = (grp % (gx / 2)) * 2 + rem % 2;
        for (int k = 0; k < 16; ++k) {
            const double inv = std::pow(10000.0, -2.0 * (double) k / 32.0);
            max_err = std::max(max_err, std::fabs((double) ch[(size_t) t * 32 + k] - std::cos(h * inv)));
            max_err = std::max(max_err, std::fabs((double) sh[(size_t) t * 32 + k] - std::sin(h * inv)));
            max_err = std::max(max_err, std::fabs((double) ch[(size_t) t * 32 + 16 + k] - std::cos(w * inv)));
            max_err = std::max(max_err, std::fabs((double) sh[(size_t) t * 32 + 16 + k] - std::sin(w * inv)));
        }
    }
    check(max_err < 1e-6, "2D axial RoPE exact frequencies");
}

void test_mmproj_glm5v_header() {
    TempDir tmp;
    const std::string path = (tmp.dir / "glm5v_hdr.gguf").string();
    Gguf g;
    g.kv_str("general.architecture", "clip");
    g.kv_str("clip.projector_type", "glm5v");
    g.kv_u32("clip.vision.image_size", 448);
    g.kv_u32("clip.vision.patch_size", 14);
    g.kv_u32("clip.vision.embedding_length", 1024);
    g.kv_u32("clip.vision.feed_forward_length", 4096);
    g.kv_u32("clip.vision.block_count", 24);
    g.kv_u32("clip.vision.attention.head_count", 16);
    g.kv_u32("clip.vision.projection_dim", 4096);
    g.kv_u32("clip.vision.spatial_merge_size", 2);
    g.kv_u32("clip.vision.image_min_pixels", 12544);
    g.kv_u32("clip.vision.image_max_pixels", 6272000);
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    g.kv_f32("clip.vision.swiglu_clamp", 10.0f);
    g.kv_f32s("clip.vision.image_mean", {0.48145466f, 0.4578275f, 0.40821073f});
    g.kv_f32s("clip.vision.image_std", {0.26862954f, 0.26130258f, 0.27577711f});
    const float dummy[4] = {1.f, 2.f, 3.f, 4.f};
    g.tensor("v.dummy", {4}, 0, dummy, sizeof dummy);

    const std::string b = g.bytes();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(b.data(), 1, b.size(), f) != b.size()) std::exit(2);
    std::fclose(f);

    basalt::vision::Mmproj mp;
    std::string err;
    check(mp.open(basalt::core::FileRange(path), err, kVisionProjector), "Mmproj opens glm5v header: " + err);
    check(mp.hp().min_pixels == 12544 && mp.hp().max_pixels == 6272000 && std::fabs(mp.hp().swiglu_clamp - 10.0f) < 1e-6f,
          "Mmproj reads min_pixels, max_pixels, and swiglu_clamp");
    check(!mp.open(basalt::core::FileRange(path), err, "qwen3vl_merger"), "Mmproj refuses wrong projector type");
}

}  // namespace

int main() {
    test_smart_resize();
    test_patchify_and_padding();
    test_axial_rope();
    test_mmproj_glm5v_header();
    if (g_fail == 0) std::printf("glm5next_vision_test: ok\n");
    return g_fail ? 1 : 0;
}

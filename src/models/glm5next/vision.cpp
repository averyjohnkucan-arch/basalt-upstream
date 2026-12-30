// src/models/glm5next/vision.cpp - see vision.hpp.
#include "models/glm5next/vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::models::glm5next {
namespace {

int64_t align_up(int64_t v, int64_t factor) {
    return ((v + factor - 1) / factor) * factor;
}

}  // namespace

bool plan_image(int w, int h, ImagePlan& plan, std::string& err, int patch, int merge, int min_tokens, int max_tokens) {
    plan = {};
    if (w <= 0 || h <= 0) {
        err = "image has non-positive dimensions";
        return false;
    }
    if (patch <= 0 || merge <= 0 || min_tokens < 1 || max_tokens < 1 || min_tokens > max_tokens) {
        err = "invalid vision preprocessing parameters";
        return false;
    }
    const int64_t factor = (int64_t) patch * (int64_t) merge;
    const int64_t temporal = kVisionTemporalPatch;
    const int64_t pixels_per_token = temporal * factor * factor;
    const int64_t min_pixels = (int64_t) min_tokens * pixels_per_token;
    const int64_t max_pixels = (int64_t) max_tokens * pixels_per_token;
    const int64_t aligned_frames = temporal;   // still image: num_frames = temporal_factor

    int64_t aligned_h = align_up(h, factor);
    int64_t aligned_w = align_up(w, factor);
    int64_t budget = aligned_frames * aligned_h * aligned_w;

    if (budget < min_pixels) {
        const double scale = std::sqrt((double) min_pixels / ((double) temporal * (double) h * (double) w));
        aligned_h = align_up(std::max<int64_t>(1, (int64_t) std::ceil((double) h * scale)), factor);
        aligned_w = align_up(std::max<int64_t>(1, (int64_t) std::ceil((double) w * scale)), factor);
        budget = aligned_frames * aligned_h * aligned_w;
    }

    if (budget > max_pixels) {
        const int64_t min_req = aligned_frames * factor * factor;
        if (max_pixels < min_req) {
            err = "max_tokens is too small for one aligned vision patch";
            return false;
        }
        int64_t lo = 1, hi = h;
        int64_t best_h = factor, best_w = factor;
        while (lo <= hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            const int64_t cw = std::max<int64_t>(1, (int64_t) std::floor((double) w * (double) mid / (double) h));
            const int64_t cand_h = align_up(mid, factor);
            const int64_t cand_w = align_up(cw, factor);
            if (aligned_frames * cand_h * cand_w <= max_pixels) {
                best_h = cand_h;
                best_w = cand_w;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        aligned_h = best_h;
        aligned_w = best_w;
    }

    // Glm5NextImageProcessor.resize: keep aspect ratio without upscaling medium/large images past 1.0,
    // then zero-pad right and bottom to (target_w, target_h).
    double scale = std::min((double) aligned_h / (double) h, (double) aligned_w / (double) w);
    if (temporal * (int64_t) h * (int64_t) w >= min_pixels) scale = std::min(1.0, scale);
    const int64_t content_h = std::clamp<int64_t>((int64_t) std::floor((double) h * scale), 1, aligned_h);
    const int64_t content_w = std::clamp<int64_t>((int64_t) std::floor((double) w * scale), 1, aligned_w);

    plan.target_w = (int) aligned_w;
    plan.target_h = (int) aligned_h;
    plan.content_w = (int) content_w;
    plan.content_h = (int) content_h;
    plan.patch = patch;
    plan.merge = merge;
    plan.gx = plan.target_w / patch;
    plan.gy = plan.target_h / patch;
    plan.ow = plan.gx / merge;
    plan.oh = plan.gy / merge;
    return plan.ow > 0 && plan.oh > 0;
}

void image_patches(const basalt::vision::Image& img, const ImagePlan& plan, const float mean[3], const float stdv[3],
                   std::vector<float>& patches) {
    patches.clear();
    if (img.w <= 0 || img.h <= 0 || plan.target_w <= 0 || plan.target_h <= 0 || plan.content_w <= 0 ||
        plan.content_h <= 0 || plan.content_w > plan.target_w || plan.content_h > plan.target_h ||
        plan.patch <= 0 || plan.merge <= 0 || plan.gx <= 0 || plan.gy <= 0 ||
        plan.gx % plan.merge != 0 || plan.gy % plan.merge != 0 ||
        plan.ow * plan.merge != plan.gx || plan.oh * plan.merge != plan.gy ||
        plan.gx * plan.patch != plan.target_w || plan.gy * plan.patch != plan.target_h ||
        img.rgb.size() < (size_t) img.w * (size_t) img.h * 3) {
        return;
    }

    basalt::vision::Image resized;
    const basalt::vision::Image* src = &img;
    if (plan.content_w != img.w || plan.content_h != img.h) {
        resized = basalt::vision::resize_bicubic_to(img, plan.content_w, plan.content_h);
        src = &resized;
    }

    // Zero-pad right and bottom to (target_w, target_h) BEFORE rescaling and normalizing.
    const int tw = plan.target_w, th = plan.target_h;
    std::vector<uint8_t> canvas((size_t) tw * (size_t) th * 3, 0);
    for (int y = 0; y < plan.content_h; ++y) {
        std::memcpy(canvas.data() + (size_t) y * (size_t) tw * 3,
                    src->rgb.data() + (size_t) y * (size_t) plan.content_w * 3, (size_t) plan.content_w * 3);
    }

    // Precompute per-channel LUTs for (u8 / 255.0f - mean[c]) / stdv[c].
    float lut[3][256];
    for (int c = 0; c < 3; ++c) {
        const float inv = 1.0f / stdv[c];
        for (int v = 0; v < 256; ++v) lut[c][v] = ((float) v * (1.0f / 255.0f) - mean[c]) * inv;
    }

    const int P = plan.patch, M = plan.merge;
    const int ow = plan.ow, oh = plan.oh;
    const size_t pvals = (size_t) 3 * (size_t) P * (size_t) P;
    patches.resize((size_t) plan.n_patches() * pvals);

    // Merge-block order: (by, bx, dy, dx), each patch storing [c][y][x].
    size_t idx = 0;
    for (int by = 0; by < oh; ++by) {
        for (int bx = 0; bx < ow; ++bx) {
            for (int dy = 0; dy < M; ++dy) {
                for (int dx = 0; dx < M; ++dx) {
                    const int py = by * M + dy;
                    const int px = bx * M + dx;
                    float* dst = patches.data() + idx * pvals;
                    for (int c = 0; c < 3; ++c) {
                        for (int y = 0; y < P; ++y) {
                            const uint8_t* row = canvas.data() + ((size_t) (py * P + y) * (size_t) tw + (size_t) (px * P)) * 3;
                            float* out = dst + ((size_t) c * (size_t) P + (size_t) y) * (size_t) P;
                            for (int x = 0; x < P; ++x) out[x] = lut[c][row[x * 3 + c]];
                        }
                    }
                    ++idx;
                }
            }
        }
    }
}

void vision_rope_table(int gx, int gy, int merge, int head_dim, float theta, std::vector<float>& cos_half,
                       std::vector<float>& sin_half) {
    cos_half.clear();
    sin_half.clear();
    if (gx <= 0 || gy <= 0 || merge <= 0 || gx % merge != 0 || gy % merge != 0 || head_dim <= 0 || head_dim % 4 != 0)
        return;
    const int half = head_dim / 2;
    const int quarter = half / 2;
    const int n = gx * gy;
    const int ow = gx / merge;
    const int m2 = merge * merge;
    std::vector<double> inv((size_t) quarter);
    for (int k = 0; k < quarter; ++k) inv[(size_t) k] = std::pow((double) theta, -2.0 * (double) k / (double) half);

    cos_half.resize((size_t) n * (size_t) half);
    sin_half.resize((size_t) n * (size_t) half);
    for (int t = 0; t < n; ++t) {
        const int grp = t / m2, rem = t % m2;
        const int by = grp / ow, bx = grp % ow;
        const int dy = rem / merge, dx = rem % merge;
        const double h = (double) (by * merge + dy);
        const double w = (double) (bx * merge + dx);
        float* c = cos_half.data() + (size_t) t * (size_t) half;
        float* s = sin_half.data() + (size_t) t * (size_t) half;
        for (int k = 0; k < quarter; ++k) {
            const double ah = h * inv[(size_t) k];
            const double aw = w * inv[(size_t) k];
            c[k] = (float) std::cos(ah);
            s[k] = (float) std::sin(ah);
            c[quarter + k] = (float) std::cos(aw);
            s[quarter + k] = (float) std::sin(aw);
        }
    }
}

}  // namespace basalt::models::glm5next

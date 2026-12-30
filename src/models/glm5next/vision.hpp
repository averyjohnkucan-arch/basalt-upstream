// src/models/glm5next/vision.hpp - GLM-5.3-Flash image preprocessing: smart_resize canvas sizing, bicubic resize with
// bottom/right zero-padding, OpenAI CLIP normalization, merge-block patchification, and 2D axial RoPE frequencies.
// Pure CPU (no CUDA dependency), matching transformers' Glm5NextImageProcessor.
#pragma once

#include "basalt/vision/preprocess.hpp"

#include <string>
#include <vector>

namespace basalt::models::glm5next {

inline constexpr const char* kVisionProjector = "glm5v";
inline constexpr int kVisionPatch = 14;
inline constexpr int kVisionMerge = 2;
inline constexpr int kVisionTemporalPatch = 2;
inline constexpr int kVisionPatchValues = 3 * kVisionPatch * kVisionPatch;   ///< 588: [C=3][P=14][P=14]
inline constexpr int kVisionMinTokens = 16;
inline constexpr int kVisionMaxTokens = 8000;
inline constexpr float kVisionRopeTheta = 10000.0f;

struct ImagePlan {
    int target_w = 0, target_h = 0;     ///< aligned canvas in pixels (multiples of patch * merge)
    int content_w = 0, content_h = 0;   ///< bicubic-resized image area before bottom/right zero-padding
    int gx = 0, gy = 0;                 ///< patch grid (target_w / patch, target_h / patch; multiples of merge)
    int ow = 0, oh = 0;                 ///< merged token grid (gx / merge, gy / merge)
    int patch = kVisionPatch;
    int merge = kVisionMerge;

    int n_patches() const { return gx * gy; }
    int n_tokens() const { return ow * oh; }
};

/// Computes the aligned canvas and content resize dimensions for a `w x h` still image following
/// `Glm5NextImageProcessor.resize` (`smart_resize` with `temporal_factor = 2`, `factor = patch * merge`).
/// False with `err` on non-positive dimensions or invalid budget.
bool plan_image(int w, int h, ImagePlan& plan, std::string& err, int patch = kVisionPatch, int merge = kVisionMerge,
                int min_tokens = kVisionMinTokens, int max_tokens = kVisionMaxTokens);

/// Resizes `img` to `(plan.content_w, plan.content_h)` with bicubic filtering when needed, zero-pads right/bottom to
/// `(plan.target_w, plan.target_h)`, rescales `/255`, normalizes with `(v - mean[c]) / stdv[c]`, and packs patch rows
/// in merge-block order `(by, bx, dy, dx)` with `[c][y][x]` contiguous per patch (`n_patches * 3 * patch * patch`).
void image_patches(const basalt::vision::Image& img, const ImagePlan& plan, const float mean[3], const float stdv[3],
                   std::vector<float>& patches);

/// Computes 2D axial RoPE cos/sin half-tables `[n_patches][head_dim / 2]` for merge-block patch order:
/// frequencies `0 .. head_dim/4 - 1` use patch row `h`, `head_dim/4 .. head_dim/2 - 1` use patch col `w`, with
/// `inv_freq[k] = theta^(-2*k / (head_dim / 2))`. Full 64-wide cos/sin repeats each half: `[f, f]`.
void vision_rope_table(int gx, int gy, int merge, int head_dim, float theta, std::vector<float>& cos_half,
                       std::vector<float>& sin_half);

}  // namespace basalt::models::glm5next

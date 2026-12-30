// src/models/glm5next/vision_encoder.hpp - GLM-5.3-Flash (`glm5v`) GPU vision encoder with 2-layer weight streaming.
//
// Staged once in page-locked RAM (falling back to pageable RAM if pinning is refused); holds zero VRAM at rest.
// On demand during an image request, `reserve()` opens one contiguous device arena holding the global weights,
// two ViT layer slots (copying layer l+2 over a dedicated copy stream while layer l computes), and chunked work
// buffers + tiled FlashAttention (zero O(N^2) attention score buffer). `release()` returns the arena to the driver.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/glm5next/vision.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::glm5next {

class VisionEncoder {
public:
    VisionEncoder();
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    /// Stages the `glm5v` projector from the pack's `vision/mmproj` section into host memory and runs a small warm-up
    /// encode (freed immediately) so cuBLAS loads its kernels before the expert tier sizes VRAM.
    bool stage(const core::FileRange& section, int n_embd, std::string& err);
    /// Stages from an already-opened `glm5v` Mmproj (for unit/parity tests); does not allocate a persistent arena.
    bool stage_mmproj(const basalt::vision::Mmproj& mp, int n_embd, std::string& err, bool warm_up = false);

    bool staged() const;
    size_t weights_bytes() const;
    bool weights_pinned() const;
    bool streamable() const;
    bool layers_streamed() const;
    size_t device_weight_bytes() const;
    int width() const;

    /// Test hook: makes the next `stage*` see the driver refuse page-locked memory and stream from pageable host
    /// memory within the same two device layer slots.
    void set_fail_pinned_weights(bool fail);

    /// Computes the ImagePlan using this projector's patch, merge, min_pixels, and max_pixels metadata.
    bool plan_for(int w, int h, ImagePlan& plan, std::string& err) const;

    /// Whether `plan` requires opening or growing the temporary device arena.
    bool needs_region(const ImagePlan& plan) const;
    /// Exact device bytes `reserve(plan)` allocates (globals + 2 layer slots when streamable + chunked work buffers).
    size_t region_bytes(const ImagePlan& plan) const;
    /// Opens/grows the temporary device arena for `plan`; leaves no CUDA error behind on OOM refusal.
    bool reserve(const ImagePlan& plan, std::string& err);

    /// Encodes a decoded RGB image into `[n_rows][width]` FP32 embeddings and its merged grid.
    bool encode(const basalt::vision::Image& img, const ImagePlan& plan, std::vector<float>& rows, int& n_rows,
                model::ImageGrid& grid, std::string& err);
    /// Encodes pre-patchified rows `[n_patches][588]` into `[n_tokens][width]` FP32 embeddings.
    bool encode_patches(const std::vector<float>& patches, const ImagePlan& plan, std::vector<float>& rows,
                        std::string& err);

    /// Synchronizes streams and frees the temporary device arena (0 bytes VRAM at rest).
    void release();

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::glm5next

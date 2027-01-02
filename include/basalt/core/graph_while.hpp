// include/basalt/core/graph_while.hpp - CUDA 12.4+ cudaGraphCondTypeWhile conditional loop graph ("GhostLoop").
//
// Captures an optional prelude and a loop body ONCE into a single executable CUDA graph:
//
//   [optional prelude -> while_init] -> WHILE (handle != 0) { body -> while_step }
//
// Replaying for any runtime iteration count `max_iters` takes one 16-byte H2D `cudaMemcpyAsync` and
// one `cudaGraphLaunch()` with zero host-GPU round-trips between iterations and no recapture when
// `max_iters` changes. Device kernels inside `body` (or `prelude`) can break early by writing
// `ctrl->early_exit = 1`.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

#include <cuda_runtime.h>

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
#define BASALT_HAS_CUDA_GRAPH_WHILE 1
#else
#define BASALT_HAS_CUDA_GRAPH_WHILE 0
#endif

namespace basalt::core {

/// Device-resident loop control block shared by the prelude, loop body, and built-in step kernels.
///
/// Fixed address for the lifetime of a captured `WhileGraph` (`ctrl_dev()`). Before each launch, the
/// host writes `{max_iters, 0, 0, 0}`; inside `body`, `iter` holds the 0-based iteration index
/// (`0 .. max_iters - 1`), and setting `early_exit = 1` exits the while-loop on the GPU immediately
/// after the current iteration. Setting `early_exit = 1` inside `prelude` skips iteration 0 as well.
struct WhileControl {
    int32_t max_iters = 0;   ///< Maximum iterations for this launch (>= 0; 0 skips body).
    int32_t iter = 0;        ///< 0-based iteration index inside body; total completed iterations after exit.
    int32_t early_exit = 0;  ///< Device-writable break flag: non-zero terminates the loop.
    int32_t reserved = 0;    ///< Padding to 16-byte alignment.
};

/// Move-only wrapper for a CUDA 12.4+ `cudaGraphCondTypeWhile` conditional loop graph.
class WhileGraph {
public:
    WhileGraph() = default;
    ~WhileGraph() { reset(); }
    WhileGraph(const WhileGraph&) = delete;
    WhileGraph& operator=(const WhileGraph&) = delete;
    WhileGraph(WhileGraph&& o) noexcept { *this = std::move(o); }
    WhileGraph& operator=(WhileGraph&& o) noexcept;

    /// True when compiled with CUDA >= 12.4 and not disabled at runtime via `BASALT_NO_WHILE_GRAPH=1`.
    static bool supported();

    /// Capture callback invoked once during `capture()`.
    /// - `stream`: the capturing `cudaStream_t`
    /// - `ctrl_dev`: fixed device pointer to `WhileControl`
    /// Returns false and fills `err` on failure.
    using CaptureFn = std::function<bool(void* stream, WhileControl* ctrl_dev, std::string& err)>;

    /// Capture an optional `prelude` (may be empty) and the loop `body` into a single `cudaGraphCondTypeWhile`
    /// executable graph on `stream`. Does not execute the graph. Returns false and fills `err` on failure.
    bool capture(void* stream, const CaptureFn& prelude, const CaptureFn& body, std::string& err);

    /// Convenience overload with no user prelude.
    bool capture(void* stream, const CaptureFn& body, std::string& err) {
        return capture(stream, CaptureFn{}, body, err);
    }

    /// Stage `WhileControl{max_iters, 0, 0, 0}` into `ctrl_dev()` on `stream` and launch the loop graph
    /// with a single `cudaGraphLaunch()`. Does not synchronize.
    bool launch(void* stream, int32_t max_iters, std::string& err) const;

    /// Launch using the `WhileControl` already populated on the device at `ctrl_dev()`. Does not synchronize.
    bool launch_device_ctrl(void* stream, std::string& err) const;

    /// Destroy the executable graph and free `ctrl_dev_`.
    void reset();

    bool valid() const { return exec_ != nullptr; }
    WhileControl* ctrl_dev() const { return ctrl_dev_; }
    cudaError_t status() const { return status_; }

private:
    cudaGraphExec_t exec_ = nullptr;
    WhileControl* ctrl_dev_ = nullptr;
    cudaError_t status_ = cudaSuccess;
};

namespace detail {
/// Built-in 1-thread prelude kernel: resets `ctrl->iter = 0` and initializes the conditional handle.
void launch_while_init(unsigned long long handle_bits, WhileControl* ctrl, void* stream);
/// Built-in 1-thread epilogue kernel: increments `ctrl->iter` and updates the conditional handle.
void launch_while_step(unsigned long long handle_bits, WhileControl* ctrl, void* stream);
}  // namespace detail

}  // namespace basalt::core

// src/core/graph_while.cpp - WhileGraph (CUDA 12.4+ cudaGraphCondTypeWhile) host implementation.
#include "basalt/core/graph_while.hpp"

#include <cstdlib>
#include <cstring>

namespace basalt::core {
namespace {

bool fail(std::string& err, const char* what, cudaError_t e) {
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

bool WhileGraph::supported() {
#if BASALT_HAS_CUDA_GRAPH_WHILE
    const char* off = std::getenv("BASALT_NO_WHILE_GRAPH");
    if (off != nullptr && std::strcmp(off, "1") == 0) return false;
    return true;
#else
    return false;
#endif
}

WhileGraph& WhileGraph::operator=(WhileGraph&& o) noexcept {
    if (this != &o) {
        reset();
        exec_ = o.exec_;
        ctrl_dev_ = o.ctrl_dev_;
        status_ = o.status_;
        o.exec_ = nullptr;
        o.ctrl_dev_ = nullptr;
        o.status_ = cudaSuccess;
    }
    return *this;
}

void WhileGraph::reset() {
    if (exec_) {
        cudaGraphExecDestroy(exec_);
        exec_ = nullptr;
    }
    if (ctrl_dev_) {
        cudaFree(ctrl_dev_);
        ctrl_dev_ = nullptr;
    }
    status_ = cudaSuccess;
}

bool WhileGraph::capture(void* stream, const CaptureFn& prelude, const CaptureFn& body, std::string& err) {
#if !BASALT_HAS_CUDA_GRAPH_WHILE
    (void) stream;
    (void) prelude;
    (void) body;
    err = "WhileGraph::capture: CUDA 12.4+ is required for cudaGraphCondTypeWhile";
    return false;
#else
    if (!supported()) {
        err = "WhileGraph::capture: disabled by BASALT_NO_WHILE_GRAPH=1";
        return false;
    }
    if (!body) {
        err = "WhileGraph::capture: body callback is empty";
        return false;
    }
    reset();

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    cudaError_t e = cudaMalloc(&ctrl_dev_, sizeof(WhileControl));
    if (e != cudaSuccess) {
        reset();
        status_ = e;
        return fail(err, "WhileGraph cudaMalloc(ctrl)", e);
    }

    cudaGraph_t top = nullptr;
    e = cudaGraphCreate(&top, 0);
    if (e != cudaSuccess) {
        reset();
        status_ = e;
        return fail(err, "cudaGraphCreate", e);
    }

    // Fail-closed defaultLaunchValue=0: while_init_kernel enables the loop when max_iters > 0 && early_exit == 0.
    cudaGraphConditionalHandle handle{};
    e = cudaGraphConditionalHandleCreate(&handle, top, 0, cudaGraphCondAssignDefault);
    if (e != cudaSuccess) {
        cudaGraphDestroy(top);
        reset();
        status_ = e;
        return fail(err, "cudaGraphConditionalHandleCreate", e);
    }
    const unsigned long long handle_bits = static_cast<unsigned long long>(handle);

    // 1. Capture prelude child graph: optional user prelude followed by while_init_kernel.
    cudaGraphNode_t prelude_node = nullptr;
    {
        e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) {
            cudaGraphDestroy(top);
            reset();
            status_ = e;
            return fail(err, "cudaStreamBeginCapture(prelude)", e);
        }
        bool ok = true;
        if (prelude) ok = prelude(stream, ctrl_dev_, err);
        if (ok) detail::launch_while_init(handle_bits, ctrl_dev_, stream);
        const cudaError_t launch_err = cudaGetLastError();

        cudaGraph_t prelude_graph = nullptr;
        const cudaError_t end_err = cudaStreamEndCapture(s, &prelude_graph);
        if (!ok || launch_err != cudaSuccess || end_err != cudaSuccess || !prelude_graph) {
            if (prelude_graph) cudaGraphDestroy(prelude_graph);
            cudaGraphDestroy(top);
            reset();
            if (!ok) return false;
            status_ = launch_err != cudaSuccess ? launch_err : end_err;
            return fail(err, launch_err != cudaSuccess ? "WhileGraph prelude launch" : "cudaStreamEndCapture(prelude)",
                        status_);
        }
        e = cudaGraphAddChildGraphNode(&prelude_node, top, nullptr, 0, prelude_graph);
        cudaGraphDestroy(prelude_graph);
        if (e != cudaSuccess) {
            cudaGraphDestroy(top);
            reset();
            status_ = e;
            return fail(err, "cudaGraphAddChildGraphNode(prelude)", e);
        }
    }

    // 2. Add the cudaGraphCondTypeWhile conditional node depending on prelude_node.
    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = handle;
    np.conditional.type = cudaGraphCondTypeWhile;
    np.conditional.size = 1;
    cudaGraphNode_t while_node = nullptr;
#if CUDART_VERSION >= 13000
    e = cudaGraphAddNode(&while_node, top, &prelude_node, nullptr, 1, &np);
#else
    e = cudaGraphAddNode(&while_node, top, &prelude_node, 1, &np);
#endif
    if (e != cudaSuccess) {
        cudaGraphDestroy(top);
        reset();
        status_ = e;
        return fail(err, "cudaGraphAddNode(While)", e);
    }
    cudaGraph_t body_graph = np.conditional.phGraph_out[0];

    // 3. Capture loop body + while_step_kernel directly into the conditional node's body graph.
    {
        e = cudaStreamBeginCaptureToGraph(s, body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) {
            cudaGraphDestroy(top);
            reset();
            status_ = e;
            return fail(err, "cudaStreamBeginCaptureToGraph(body)", e);
        }
        bool ok = body(stream, ctrl_dev_, err);
        if (ok) detail::launch_while_step(handle_bits, ctrl_dev_, stream);
        const cudaError_t launch_err = cudaGetLastError();

        cudaGraph_t captured = nullptr;  // owned by while_node; do not destroy
        const cudaError_t end_err = cudaStreamEndCapture(s, &captured);
        if (!ok || launch_err != cudaSuccess || end_err != cudaSuccess) {
            cudaGraphDestroy(top);
            reset();
            if (!ok) return false;
            status_ = launch_err != cudaSuccess ? launch_err : end_err;
            return fail(err, launch_err != cudaSuccess ? "WhileGraph body launch" : "cudaStreamEndCapture(body)",
                        status_);
        }
    }

    // 4. Instantiate and upload.
    e = cudaGraphInstantiate(&exec_, top, 0);
    cudaGraphDestroy(top);
    if (e != cudaSuccess) {
        reset();
        status_ = e;
        return fail(err, "cudaGraphInstantiate(While)", e);
    }
    e = cudaGraphUpload(exec_, s);
    if (e != cudaSuccess) {
        reset();
        status_ = e;
        return fail(err, "cudaGraphUpload(While)", e);
    }
    status_ = cudaSuccess;
    return true;
#endif
}

bool WhileGraph::launch(void* stream, int32_t max_iters, std::string& err) const {
    if (!exec_ || !ctrl_dev_) {
        err = "WhileGraph::launch: graph is not captured";
        return false;
    }
    const WhileControl h{max_iters > 0 ? max_iters : 0, 0, 0, 0};
    const cudaError_t ce =
        cudaMemcpyAsync(ctrl_dev_, &h, sizeof(WhileControl), cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream));
    if (ce != cudaSuccess) return fail(err, "WhileGraph cudaMemcpyAsync(ctrl)", ce);
    return launch_device_ctrl(stream, err);
}

bool WhileGraph::launch_device_ctrl(void* stream, std::string& err) const {
    if (!exec_ || !ctrl_dev_) {
        err = "WhileGraph::launch_device_ctrl: graph is not captured";
        return false;
    }
    const cudaError_t le = cudaGraphLaunch(exec_, static_cast<cudaStream_t>(stream));
    if (le != cudaSuccess) return fail(err, "WhileGraph cudaGraphLaunch", le);
    return true;
}

}  // namespace basalt::core

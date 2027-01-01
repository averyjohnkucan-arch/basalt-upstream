// src/models/deepseek41/tp_worker.hpp - dedicated CUDA Rank 1 worker thread for DeepSeek-V4.1 TP=2.
//
// All CUDA operations on rank 1's device execute on TpWorker's persistent thread so rank 1's CUDA context stays
// pinned to one thread and Rank 0 / Rank 1 launch in parallel. Follows mistral5/tp_worker.hpp.
#pragma once

#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace basalt::models::deepseek41 {

class TpWorker {
public:
    TpWorker() = default;
    ~TpWorker() { stop(); }
    TpWorker(const TpWorker&) = delete;
    TpWorker& operator=(const TpWorker&) = delete;

    bool start_thread(int dev, std::string& err) {
        stop();
        dev_ = dev;
        stop_a_.store(false, std::memory_order_relaxed);
        has_job_a_.store(false, std::memory_order_relaxed);
        busy_a_.store(false, std::memory_order_relaxed);
        sleeping_.store(false, std::memory_order_relaxed);
        join_sleeping_.store(false, std::memory_order_relaxed);
        std::mutex init_mu;
        std::condition_variable init_cv;
        bool init_done = false;
        cudaError_t init_err = cudaSuccess;
        th_ = std::thread([this, &init_mu, &init_cv, &init_done, &init_err] {
            const cudaError_t ce = cudaSetDevice(dev_);
            {
                std::lock_guard<std::mutex> lk(init_mu);
                init_err = ce;
                init_done = true;
            }
            init_cv.notify_one();
            if (ce != cudaSuccess) return;
            constexpr auto kSpin = std::chrono::microseconds(200);
            auto last_busy = std::chrono::steady_clock::now();
            uint32_t spins = 0;
            for (;;) {
                if (!has_job_a_.load(std::memory_order_acquire)) {
                    if (stop_a_.load(std::memory_order_acquire)) return;
                    basalt::platform::cpu_relax();
                    if ((++spins & 63u) != 0) continue;
                    if (std::chrono::steady_clock::now() - last_busy < kSpin) continue;
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.store(true, std::memory_order_seq_cst);
                    cv_.wait(lk, [this] {
                        return has_job_a_.load(std::memory_order_seq_cst) || stop_a_.load(std::memory_order_seq_cst);
                    });
                    sleeping_.store(false, std::memory_order_seq_cst);
                    if (!has_job_a_.load(std::memory_order_acquire)) {
                        if (stop_a_.load(std::memory_order_acquire)) return;
                        continue;
                    }
                }
                std::function<void()> fn = std::move(job_);
                has_job_a_.store(false, std::memory_order_release);
                std::exception_ptr exc;
                if (fn) {
                    try {
                        fn();
                    } catch (...) {
                        exc = std::current_exception();
                    }
                }
                job_exc_ = exc;
                busy_a_.store(false, std::memory_order_seq_cst);
                if (join_sleeping_.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(mu_);
                    done_cv_.notify_all();
                }
                last_busy = std::chrono::steady_clock::now();
                spins = 0;
            }
        });
        std::unique_lock<std::mutex> lk(init_mu);
        init_cv.wait(lk, [&] { return init_done; });
        if (init_err != cudaSuccess) {
            if (th_.joinable()) th_.join();
            err = std::string("tensor-mode worker cudaSetDevice(") + std::to_string(dev) +
                  ") failed: " + cudaGetErrorString(init_err);
            return false;
        }
        return true;
    }

    void stop() {
        if (!th_.joinable()) return;
        stop_a_.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        th_.join();
        dev_ = -1;
    }

    void dispatch(std::function<void()> fn) {
        job_ = std::move(fn);
        job_exc_ = nullptr;
        busy_a_.store(true, std::memory_order_relaxed);
        has_job_a_.store(true, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_one();
        }
    }

    void join() {
        uint32_t spins = 0;
        while (busy_a_.load(std::memory_order_acquire)) {
            basalt::platform::cpu_relax();
            if (++spins >= 4096) {
                std::unique_lock<std::mutex> lk(mu_);
                join_sleeping_.store(true, std::memory_order_seq_cst);
                done_cv_.wait(lk, [this] { return !busy_a_.load(std::memory_order_seq_cst); });
                join_sleeping_.store(false, std::memory_order_seq_cst);
                break;
            }
        }
        if (job_exc_) {
            std::exception_ptr e = job_exc_;
            job_exc_ = nullptr;
            std::rethrow_exception(e);
        }
    }

    void run(std::function<void()> fn) {
        dispatch(std::move(fn));
        join();
    }

    template <typename F0, typename F1>
    void run_pair(F0&& f0, F1&& f1) {
        dispatch(std::forward<F1>(f1));
        std::exception_ptr e0;
        try {
            f0();
        } catch (...) {
            e0 = std::current_exception();
        }
        join();
        if (e0) std::rethrow_exception(e0);
    }

    int device() const { return dev_; }

private:
    int dev_ = -1;
    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::function<void()> job_;
    std::exception_ptr job_exc_;
    std::atomic<bool> stop_a_{false};
    std::atomic<bool> has_job_a_{false};
    std::atomic<bool> busy_a_{false};
    std::atomic<bool> sleeping_{false};
    std::atomic<bool> join_sleeping_{false};
};

}  // namespace basalt::models::deepseek41

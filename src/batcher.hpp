#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace lab {
using Clock = std::chrono::steady_clock;
using Us = std::chrono::microseconds;

enum class Status { ok, full, timeout, closed, backend_error };

struct Config {
    size_t batch = 8;
    size_t capacity = 256; // 仅统计尚未派发的请求
    Us wait{200};          // 从队首入队时刻开始计算
};

template<class Y>
struct Reply {
    Status status;
    std::optional<Y> output;
    int64_t latency_us;
    int64_t queue_us;
    uint64_t batch_id;     // 0 表示没有执行推理
    size_t batch_size;
};

// 多生产者、单推理线程。模型调用期间不持有队列锁。
template<class X, class Y>
class Batcher {
    using Backend = std::function<std::vector<Y>(const std::vector<X>&)>;
    using Time = Clock::time_point;
    struct Job {
        X input;
        Time start, deadline;
        std::promise<Reply<Y>> promise;
    };
    Config cfg;
    Backend infer;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> q;
    bool closing = false;
    std::thread worker;
    uint64_t last_id = 0;

    static int64_t us(Time end, Time start) {
        return std::chrono::duration_cast<Us>(end-start).count();
    }
    static void skip(Job& j, Status reason, Time now) {
        j.promise.set_value({reason, std::nullopt, us(now, j.start), us(now, j.start), 0, 0});
    }
    // 后续请求不得重置队首的组批窗口。短期限请求会触发提前派发。
    void run() {
        for (;;) {
            std::vector<Job> jobs;
            Time dispatch;
            {
                std::unique_lock<std::mutex> lock(mu);
                for (;;) {
                    cv.wait(lock, [this] { return closing || !q.empty(); });
                    auto now = Clock::now();
                    // 每次最多检查一个批次，避免队列积压时反复扫描整条队列。
                    while (!q.empty() && q.front().deadline <= now) {
                        skip(q.front(), Status::timeout, now);
                        q.pop_front();
                    }
                    if (q.empty()) {
                        if (closing) return;
                        continue;
                    }
                    auto flush = q.front().start + cfg.wait;
                    if (!closing && q.size() < cfg.batch && now < flush) {
                        const bool urgent = std::any_of(q.begin(), q.end(),
                            [flush](const Job& j){ return j.deadline <= flush; });
                        if (!urgent) {
                            cv.wait_until(lock, flush);
                            continue;
                        }
                    }
                    dispatch = Clock::now();
                    while (!q.empty() && jobs.size() < cfg.batch) {
                        if (q.front().deadline <= dispatch)
                            skip(q.front(), Status::timeout, dispatch);
                        else
                            jobs.push_back(std::move(q.front()));
                        q.pop_front();
                    }
                    if (!jobs.empty()) break;
                }
            }
            std::vector<X> input;
            input.reserve(jobs.size());
            for (auto& j : jobs) input.push_back(std::move(j.input));
            const auto id = ++last_id;
            std::vector<Y> result;
            try {
                result = infer(input);
            } catch (...) {
                result.clear();
            }
            const auto finish = Clock::now();
            for (size_t i = 0; i < jobs.size(); ++i) {
                auto& j = jobs[i];
                Reply<Y> r{Status::ok, std::nullopt, us(finish,j.start), us(dispatch,j.start),
                           id, jobs.size()};
                if (finish >= j.deadline) r.status = Status::timeout;
                else if (result.size() != jobs.size()) r.status = Status::backend_error;
                else r.output.emplace(std::move(result[i]));
                j.promise.set_value(std::move(r));
            }
        }
    }
public:
    Batcher(Config c, Backend backend) : cfg(c), infer(std::move(backend)) {
        if (!cfg.batch || !cfg.capacity || cfg.wait.count() < 0 || !infer)
            throw std::invalid_argument("invalid batcher config");
        worker = std::thread([this] { run(); });
    }
    Batcher(const Batcher&) = delete;
    Batcher& operator=(const Batcher&) = delete;

    std::future<Reply<Y>> submit(X input, Us budget) {
        const auto start = Clock::now();
        Job j{std::move(input), start, start + budget, {}};
        auto answer = j.promise.get_future();
        {
            std::lock_guard<std::mutex> lock(mu);
            auto now = Clock::now();
            if (closing) skip(j, Status::closed, now);
            else if (now >= j.deadline) skip(j, Status::timeout, now);
            else if (q.size() >= cfg.capacity) skip(j, Status::full, now);
            else {
                q.push_back(std::move(j));
                cv.notify_one();
            }
        }
        return answer;
    }
    // 停止接收。工作线程跳过剩余组批等待，处理已接收的请求。
    void close() {
        {
            std::lock_guard<std::mutex> lock(mu);
            closing = true;
        }
        cv.notify_one();
    }
    ~Batcher() { close(); if (worker.joinable()) worker.join(); }
};
} // namespace lab

// Run independent betting subtrees on a persistent pool and join them before updating shared decisions.

#pragma once

#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace river {

// The caller is worker zero. Each job owns one independent subtree.
// Finish the entire batch before the other player's CFR pass can start.
class RootWorkers {
public:
    explicit RootWorkers(size_t count) {
        for (size_t id = 1; id < count; id++) {
            threads.emplace_back([this, id](std::stop_token stop) {
                size_t seen = 0;
                std::unique_lock lock(mutex);

                while (ready.wait(lock, stop, [&] { return seen != generation; })) {
                    seen = generation;
                    consume(id, lock);
                    if (--pending == 0) finished.notify_one();
                }
            });
        }
    }

    size_t size() const { return threads.size() + 1; }

    void run(size_t jobs, std::function<void(size_t, size_t)> task) {
        std::unique_lock lock(mutex);
        job = std::move(task);
        error = nullptr;
        next.store(0, std::memory_order_relaxed);
        end = jobs;
        pending = threads.size();
        generation++;
        ready.notify_all();

        consume(0, lock);
        finished.wait(lock, [&] { return pending == 0; });
        job = {};

        if (error) std::rethrow_exception(error);
    }

private:
    void consume(size_t id, std::unique_lock<std::mutex>& lock) {
        // The mutex publishes the batch and joins all writes at completion.
        // The counter only needs to hand out a unique ticket to each worker.
        lock.unlock();
        try {
            while (true) {
                const size_t ticket = next.fetch_add(1, std::memory_order_relaxed);
                if (ticket >= end) break;
                job(id, ticket);
            }
        } catch (...) {
            next.store(end, std::memory_order_relaxed);
            lock.lock();
            error = std::current_exception();
            return;
        }
        lock.lock();
    }

    std::mutex mutex;
    std::condition_variable_any ready;
    std::condition_variable finished;
    size_t generation = 0;
    std::atomic<size_t> next{0};
    size_t end = 0;
    size_t pending = 0;
    std::function<void(size_t, size_t)> job;
    std::exception_ptr error;

    // Destroy first so stop-aware waits wake and join before their state goes away.
    std::vector<std::jthread> threads;
};

}  // namespace river

#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace river {

// The caller is worker zero. Each job owns one root action's subtree.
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

    void run(size_t actions, std::function<void(size_t, size_t)> task) {
        std::unique_lock lock(mutex);
        job = std::move(task);
        error = nullptr;
        next = 0;
        end = actions;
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
        while (next < end) {
            const size_t action = next++;
            lock.unlock();

            try {
                job(id, action);
            } catch (...) {
                lock.lock();
                error = std::current_exception();
                next = end;
                return;
            }

            lock.lock();
        }
    }

    std::mutex mutex;
    std::condition_variable_any ready;
    std::condition_variable finished;
    size_t generation = 0;
    size_t next = 0;
    size_t end = 0;
    size_t pending = 0;
    std::function<void(size_t, size_t)> job;
    std::exception_ptr error;

    // Destroy first so stop-aware waits wake and join before their state goes away.
    std::vector<std::jthread> threads;
};

}  // namespace river

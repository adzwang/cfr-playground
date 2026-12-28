// Time Omaha blocker sweeps and collect hardware counters when Linux permits access.

#include "poker/omaha.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>

#ifdef __linux__
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

using namespace river;
using Clock = std::chrono::steady_clock;

// Count this thread in user space only. The benchmark also works on machines
// without perf permissions, or where the VM exposes only some events.
class Counters {
#ifdef __linux__
    struct Reading {
        std::uint64_t count, enabled, running;
    };

    struct Event {
        const char* name;
        unsigned type;
        int fd = -1;
        Reading start{};
    };

    std::array<Event, 6> events = {
        Event{"cycles", PERF_COUNT_HW_CPU_CYCLES},
        Event{"instructions", PERF_COUNT_HW_INSTRUCTIONS},
        Event{"branches", PERF_COUNT_HW_BRANCH_INSTRUCTIONS},
        Event{"branch-misses", PERF_COUNT_HW_BRANCH_MISSES},
        Event{"cache-references", PERF_COUNT_HW_CACHE_REFERENCES},
        Event{"cache-misses", PERF_COUNT_HW_CACHE_MISSES},
    };
#endif

public:
    Counters() {
#ifdef __linux__
        for (auto& event : events) {
            perf_event_attr attr{};
            attr.size = sizeof(attr);
            attr.type = PERF_TYPE_HARDWARE;
            attr.config = event.type;
            attr.exclude_kernel = true;
            attr.exclude_hv = true;
            attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
            event.fd = syscall(SYS_perf_event_open, &attr, 0, -1, -1, PERF_FLAG_FD_CLOEXEC);
        }
#endif
    }

    Counters(const Counters&) = delete;
    Counters& operator=(const Counters&) = delete;

    ~Counters() {
#ifdef __linux__
        for (auto& event : events)
            if (event.fd >= 0) close(event.fd);
#endif
    }

    void start() {
#ifdef __linux__
        for (auto& event : events) {
            if (event.fd < 0) continue;
            if (read(event.fd, &event.start, sizeof(Reading)) != sizeof(Reading)) {
                close(event.fd);
                event.fd = -1;
            }
        }
#endif
    }

    void report(int calls) {
#ifdef __linux__
        std::array<Reading, 6> end{};
        for (size_t i = 0; i < events.size(); i++) {
            if (events[i].fd >= 0 &&
                read(events[i].fd, &end[i], sizeof(Reading)) != sizeof(Reading))
                end[i] = {};
        }

        for (size_t i = 0; i < events.size(); i++) {
            const auto& event = events[i];
            std::cout << " " << event.name << "=";
            if (end[i].running <= event.start.running) {
                std::cout << "n/a";
                continue;
            }
            const double scale = double(end[i].enabled - event.start.enabled) /
                                 (end[i].running - event.start.running);
            std::cout << (end[i].count - event.start.count) * scale / calls;
        }
#endif
    }
};

void measure(const plo::Deals& deals, bool showdown, size_t stride, Counters& counters) {
    plo::Deals::Scratch scratch;
    auto reach = deals.initial;
    auto values = deals.initial;

    for (auto& weights : reach) {
        for (size_t i = 0; i < weights.size(); i++)
            weights[i] = i % stride == 0 ? (1 + i % 31) / 32.0 : 0;
    }

    auto run = [&] {
        for (int p : {0, 1}) {
            const auto player = static_cast<Player>(p);
            if (showdown)
                deals.showdown(player, reach[1 - p], 100, values[p], scratch);
            else
                deals.fold(player, reach[1 - p], 100, values[p], scratch);
        }
    };

    // Size each sample to a similar amount of work, excluding allocation.
    run();
    const int repeats = std::max(1, 500000 / int(reach[0].size() + reach[1].size()));
    std::array<double, 5> times;
    counters.start();
    for (double& time : times) {
        const auto start = Clock::now();
        for (int i = 0; i < repeats; i++)
            run();
        time = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repeats;
    }

    counters.report(repeats * times.size());
    std::ranges::sort(times);
    std::cout << " median_us=" << times[times.size() / 2] << " checksum="
              << std::accumulate(values[0].begin(), values[0].end(), 0.0) +
                     std::accumulate(values[1].begin(), values[1].end(), 0.0)
              << '\n';
}

}  // namespace

int main() {
    Counters counters;
    std::cout << std::fixed << std::setprecision(2);
    for (auto game : {Game::PLO4, Game::PLO5, Game::PLO6}) {
        Spot spot{"AcKd8c7h2c", {"rundown&ss", "rundown&ts"}, 100, 400, {100}};
        if (game == Game::PLO4) spot.ranges[1] = "AA&ds";
        if (game == Game::PLO5) spot.ranges = {"rundown&ds", "rundown&ss"};
        spot.game = game;
        const plo::Deals deals(spot);
        std::cout << "PLO" << plo::hole_count(game) << " hands=" << deals.hands[0].size() << ","
                  << deals.hands[1].size() << " slots=" << deals.slot_count() << '\n';
        for (int stride : {1, 4}) {
            for (bool showdown : {false, true}) {
                std::cout << (showdown ? "showdown" : "fold") << " active=1/" << stride;
                measure(deals, showdown, stride, counters);
            }
        }
    }
}

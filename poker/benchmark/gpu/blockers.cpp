// Compare CPU and CUDA fold and showdown values and time batches on one Omaha board.

#include "device.hpp"
#include "poker/omaha.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>

namespace {

using namespace river;
using Clock = std::chrono::steady_clock;

// Synchronize once per sample, including launch overhead but excluding
// transfers. Warm up each implementation before measuring.
double median_us(int samples, int loops, bool device, auto run) {
    run();
    if (device) gpu::check(cuCtxSynchronize());

    std::vector<double> times(samples);
    for (auto& time : times) {
        const auto start = Clock::now();
        for (int i = 0; i < loops; i++)
            run();
        if (device) gpu::check(cuCtxSynchronize());
        time = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / loops;
    }
    std::ranges::sort(times);
    return (times[(samples - 1) / 2] + times[samples / 2]) / 2;
}

template <typename Real>
double sweep(const plo::Deals& deals, bool showdown, int batch, const std::vector<float>& reach,
             std::vector<Real>& output, int samples, int loops) {
    const int oop = deals.hands[0].size();
    const int ip = deals.hands[1].size();
    const std::vector<Real> input(reach.begin(), reach.end());
    plo::Deals::ScratchFor<Real> scratch;
    auto run = [&] {
        for (int b = 0; b < batch; b++) {
            const int offset = b * (oop + ip);
            for (Player hero : {Player::OOP, Player::IP}) {
                const bool first = hero == Player::OOP;
                auto weights =
                    std::span(input).subspan(offset + (first ? oop : 0), first ? ip : oop);
                auto values =
                    std::span(output).subspan(offset + (first ? 0 : oop), first ? oop : ip);
                if (showdown)
                    deals.showdown(hero, weights, 1, values, scratch);
                else
                    deals.fold(hero, weights, 1, values, scratch);
            }
        }
    };
    if (!samples) {
        run();
        return 0;
    }
    return median_us(samples, loops, false, run);
}

void verify(const char* name, const std::vector<double>& expected,
            const std::vector<float>& actual) {
    for (size_t i = 0; i < expected.size(); i++) {
        if (expected[i] != actual[i]) {
            throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(i) +
                                     " expected " + std::to_string(expected[i]) + " got " +
                                     std::to_string(actual[i]));
        }
    }
}

void measure(const plo::Deals& deals, const gpu::Module& module, int batch, int samples) {
    const int oop = deals.hands[0].size();
    const int ip = deals.hands[1].size();
    const int count = batch * (oop + ip);
    const auto pairs = 2LL * batch * oop * ip;
    const int cpu_loops = std::max(1, 32768 / count);
    const int gpu_loops = std::clamp(20000000LL / pairs, 2LL, 128LL);

    std::vector<std::uint64_t> masks;
    std::vector<int> ranks;
    for (const auto& hands : deals.hands) {
        for (const auto& h : hands) {
            masks.push_back(h.mask());
            ranks.push_back(h.rank);
        }
    }

    gpu::Buffer device_masks(masks);
    gpu::Buffer device_ranks(ranks);
    gpu::Buffer<float> device_values(count);
    const auto thread = module.kernel("per_thread");
    const auto warp = module.kernel("per_warp");

    for (int stride : {1, 4}) {
        // Binary fractions keep every sum exactly representable in FP32
        // at these range sizes, even with different reduction orders.
        std::mt19937 rng(42);
        std::vector<float> reach(count);
        for (int i = 0; i < count; i++)
            if (i % stride == 0) reach[i] = (1 + rng() % 31) / 32.f;
        gpu::Buffer device_reach(reach);

        for (bool showdown : {false, true}) {
            std::vector<double> expected(count);
            std::vector<float> cpu(count);
            sweep(deals, showdown, batch, reach, expected, 0, 0);
            const double cpu_us = sweep(deals, showdown, batch, reach, cpu, samples, cpu_loops);
            verify("CPU FP32", expected, cpu);

            auto time_kernel = [&](CUfunction kernel, int lanes, const char* name) {
                // Leave NaNs at any indices missed by the kernel.
                gpu::check(cuMemsetD8(device_values.address, 0xff, device_values.bytes));
                const auto us = median_us(samples, gpu_loops, true, [&] {
                    gpu::launch(kernel, count * lanes, count, oop, ip, int(showdown),
                                device_masks.address, device_ranks.address, device_reach.address,
                                device_values.address);
                });
                verify(name, expected, device_values.download());
                return us;
            };

            const auto thread_us = time_kernel(thread, 1, "per_thread");
            const auto warp_us = time_kernel(warp, 32, "per_warp");
            std::cout << (showdown ? "showdown" : "fold    ") << " batch=" << batch << " active=1/"
                      << stride << " cpu_us=" << cpu_us << " thread_us=" << thread_us
                      << " warp_us=" << warp_us << " verified=" << count << '\n';
        }
    }
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 8) throw std::invalid_argument("Run via blockers.py");
    const int cards = std::stoi(argv[2]);
    Spot spot{argv[3], {argv[4], argv[5]}, 100, 400, {100}};
    spot.game = cards == 4 ? Game::PLO4 : cards == 5 ? Game::PLO5 : Game::PLO6;
    const plo::Deals deals(spot);
    const int samples = std::stoi(argv[6]);
    gpu::Context context;
    gpu::Module module(argv[1], "");

    std::cout << std::fixed << std::setprecision(2) << "PLO" << cards << " " << spot.board
              << " hands=" << deals.hands[0].size() << "," << deals.hands[1].size() << " median of "
              << samples << " samples (us per batch, both seats)\n";
    for (int i = 7; i < argc; i++)
        measure(deals, module, std::stoi(argv[i]), samples);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

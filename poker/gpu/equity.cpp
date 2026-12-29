// Keep CUDA rank tables and scratch buffers resident across batches of Omaha flop equities.

#include "../equity/prepare.hpp"
#include "../omaha_equity.hpp"
#include "../root_workers.hpp"
#include "device.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <optional>
#include <thread>

namespace river::plo {
namespace {

using namespace equity;

// Cap the device workspace independently of the number of games in a request.
// Larger match lists reuse the uploaded hands and ranks across kernel launches.
constexpr size_t max_games = 128;
constexpr size_t max_hands = 4096;
constexpr size_t max_matches = 131072;

template <typename T>
void upload(const gpu::Buffer<T>& buffer, const std::vector<T>& data) {
    const size_t bytes = data.size() * sizeof(T);
    if (bytes > buffer.bytes) throw std::logic_error("GPU equity buffer exceeded");
    gpu::check(cuMemcpyHtoD(buffer.address, data.data(), bytes));
}

template <typename... Args>
void launch_blocks(CUfunction kernel, unsigned blocks, unsigned threads, Args... args) {
    void* params[] = {&args...};
    gpu::check(cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, nullptr, params, nullptr));
}

size_t batch_size(std::span<const EquitySpot> spots) {
    size_t count = 0, hands = 0, pairs = 0;
    for (const auto& spot : spots) {
        const auto left = spot.ranges[0].size();
        const auto right = spot.ranges[1].size();
        if (left > max_hands || right > max_hands || left + right > max_hands)
            throw std::invalid_argument("GPU equity supports up to 4096 total hands per flop");

        // A large single game is split by matchup below.
        if (count && (count == max_games || hands + left + right > max_hands ||
                      pairs + left * right > max_matches))
            break;

        hands += left + right;
        pairs += left * right;
        ++count;
    }
    return count;
}

}  // namespace

struct GpuEquity::Impl {
    const std::thread::id owner = std::this_thread::get_id();
    CUcontext context{};
    RootWorkers workers;
    CUfunction rank_kernel;
    CUfunction match_kernel;
    gpu::Buffer<PairScores> table{equity::pairs};
    gpu::Buffer<HoleCards> hands{max_hands};
    gpu::Buffer<BoardTriples> boards{max_games * runout_count};
    gpu::Buffer<HandRank> ranks{max_hands * runout_count};
    gpu::Buffer<Match> jobs{max_matches};
    gpu::Buffer<Counts> output{max_matches};

    std::vector<BoardTriples> host_boards;
    std::vector<HoleCards> host_hands;
    std::vector<Match> matches;
    std::vector<Counts> scores;

    Impl(size_t threads, const SolverKernels& kernels)
        : workers(threads),
          rank_kernel(kernels.kernel("equity_ranks")),
          match_kernel(kernels.kernel("equity_matches")) {
        gpu::check(cuCtxGetCurrent(&context));
        gpu::check(cuMemcpyHtoD(table.address, pair_scores().data(), table.bytes));
    }

    void evaluate_matches() {
        upload(boards, host_boards);
        upload(hands, host_hands);
        launch_blocks(rank_kernel, host_hands.size(), 512, hands.address, boards.address,
                      table.address, ranks.address);

        scores.resize(matches.size());
        for (size_t first = 0; first < matches.size(); first += max_matches) {
            const auto count = std::min(max_matches, matches.size() - first);
            gpu::check(cuMemcpyHtoD(jobs.address, matches.data() + first, count * sizeof(Match)));
            launch_blocks(match_kernel, count, 128, jobs.address, hands.address, boards.address,
                          ranks.address, output.address);
            gpu::check(cuMemcpyDtoH(scores.data() + first, output.address, count * sizeof(Counts)));
        }
    }

    void download_ranks(std::span<const EquitySpot> spots, std::span<FlopRanks::Table> tables) {
        // One transfer for the whole device batch. Its rows are in game,
        // seat and physical hand order, including hands with zero deal mass.
        static_assert(sizeof(FlopRanks::Row) == runout_count * sizeof(HandRank));
        std::vector<FlopRanks::Row> rows(host_hands.size());
        gpu::check(cuMemcpyDtoH(rows.data(), ranks.address, rows.size() * sizeof(FlopRanks::Row)));
        auto first = rows.begin();
        for (size_t i = 0; i < spots.size(); ++i) {
            for (int p : {0, 1}) {
                auto end = first + spots[i].ranges[p].size();
                tables[i][p].assign(first, end);
                first = end;
            }
        }
    }

    void batch(std::span<const EquitySpot> spots, std::span<EquityResult> results,
               std::span<FlopRanks::Table> tables) {
        std::vector<std::optional<Prepared>> prepared(spots.size());
        workers.run(spots.size(),
                    [&](size_t, size_t i) { prepared[i].emplace(spots[i].flop, spots[i].ranges); });

        host_boards.clear();
        host_hands.clear();
        matches.clear();
        std::vector<size_t> offsets{0};
        for (size_t i = 0; i < spots.size(); ++i) {
            const auto& game = *prepared[i];
            const int first = host_hands.size();
            for (auto hand : game.hands) {
                hand.first_board = host_boards.size();
                host_hands.push_back(hand);
            }
            host_boards.insert(host_boards.end(), game.boards.begin(), game.boards.end());

            // Keep exactly the order expected by the CPU weighted reduction.
            const int ip = first + spots[i].ranges[0].size();
            for (int a = first; a < ip; ++a) {
                for (int b = ip; b < int(host_hands.size()); ++b) {
                    if (!(host_hands[a].mask & host_hands[b].mask)) matches.push_back({a, b});
                }
            }
            offsets.push_back(matches.size());
        }

        evaluate_matches();
        if (!tables.empty()) download_ranks(spots, tables);
        workers.run(spots.size(), [&](size_t, size_t i) {
            const auto slice = std::span(scores).subspan(offsets[i], offsets[i + 1] - offsets[i]);
            results[i] = aggregate(spots[i].ranges, slice);
        });
    }
};

GpuEquity::GpuEquity(size_t threads) {
    if (!threads || threads > 256) throw std::invalid_argument("Expected 1 to 256 threads");
    SolverKernels kernels;
    impl = std::make_unique<Impl>(threads, kernels);
}

GpuEquity::~GpuEquity() {
    // Destruction must not throw if CUDA is already shutting down.
    const bool active = cuCtxPushCurrent(impl->context) == CUDA_SUCCESS;
    impl.reset();
    if (active) {
        CUcontext current;
        cuCtxPopCurrent(&current);
    }
}

std::vector<EquityResult> GpuEquity::evaluate(std::span<const EquitySpot> spots,
                                              std::span<FlopRanks::Table> tables) {
    if (impl->owner != std::this_thread::get_id())
        throw std::logic_error("Use GPU equity on its creating thread");

    if (!tables.empty() && tables.size() != spots.size())
        throw std::invalid_argument("Expected one rank table per equity spot");

    SolverKernels kernels;
    std::vector<EquityResult> result(spots.size());
    size_t first = 0;
    while (!spots.empty()) {
        const auto count = batch_size(spots);
        impl->batch(spots.first(count), std::span(result).subspan(first, count),
                    tables.empty() ? tables : tables.subspan(first, count));
        spots = spots.subspan(count);
        first += count;
    }
    return result;
}

}  // namespace river::plo

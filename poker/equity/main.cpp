// Generate CSV equity features for batches of Omaha flops with a reusable CPU or GPU evaluator.

#include "poker/omaha_equity.hpp"
#include "poker/root_workers.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace {

using namespace river;

enum class RankOutput { None, Features, Tables };

void print_header(RankOutput ranks) {
    std::cout << "game,seat,hand,mass,eq,match_std,match_low,match_high,turn_std,turn_low,"
                 "turn_high,villain,villain_std";
    if (ranks == RankOutput::Tables) {
        for (size_t k = 0; k < plo::FlopRanks::runout_count; ++k)
            std::cout << ",rank_" << k;
    } else if (ranks == RankOutput::Features) {
        for (auto prefix : {",freq_", ",high_"})
            for (auto name : {"high_card", "pair", "two_pair", "trips", "straight", "flush",
                              "full_house", "quads", "straight_flush"})
                std::cout << prefix << name;
    }
    std::cout << '\n';
}

plo::EquitySpot parse(Game game, const std::string& line, std::string& id) {
    std::istringstream input(line);
    std::string flop, left, right, extra;
    int pot, stack, iterations;

    // Accept the training lab's spot format. Equity is independent of the betting tree.
    if (!(input >> id >> flop >> pot >> stack >> iterations >> left >> right) || input >> extra)
        throw std::invalid_argument("Expected id flop pot stack iterations oop_range ip_range");

    constexpr size_t max_hands = 1024;
    return {flop,
            {plo::parse_range(game, flop, left, max_hands),
             plo::parse_range(game, flop, right, max_hands)}};
}

std::string format_rows(const std::string& id, const plo::EquitySpot& spot,
                        const plo::EquityResult& features, RankOutput ranks,
                        const plo::FlopRanks::Table* table) {
    const auto& ranges = spot.ranges;
    std::ostringstream out;
    out << std::setprecision(15);
    for (int p : {0, 1}) {
        for (size_t i = 0; i < ranges[p].size(); ++i) {
            const auto& [mass, match, turn, opponent] = features[p][i];
            if (!mass) continue;

            out << id << ',' << p << ',' << ranges[p][i].name() << ',' << mass << ',' << match.mean
                << ',' << match.deviation << ',' << match.below_quarter << ','
                << match.above_three_quarters << ',' << turn.deviation << ',' << turn.below_quarter
                << ',' << turn.above_three_quarters << ',' << opponent.mean << ','
                << opponent.deviation;
            if (ranks == RankOutput::Tables) {
                for (auto rank : (*table)[p][i])
                    out << ',' << rank;
            } else if (ranks == RankOutput::Features) {
                for (auto feature : plo::rank_features((*table)[p][i]))
                    out << ',' << feature;
            }
            out << '\n';
        }
    }
    return out.str();
}

}  // namespace

int main(int argc, char** argv) try {
    Game game = Game::PLO6;
    unsigned threads = 1;
    bool gpu = false, stream = false;
    RankOutput ranks = RankOutput::None;
    for (int i = 1; i < argc; ++i) {
        std::string_view option = argv[i];
        if (option == "--game=plo4")
            game = Game::PLO4;
        else if (option == "--game=plo5")
            game = Game::PLO5;
        else if (option == "--game=plo6")
            game = Game::PLO6;
        else if (option == "--gpu")
            gpu = true;
        else if (option == "--stream")
            stream = true;
        else if (option == "--rank-features" || option == "--rank-tables") {
            if (ranks != RankOutput::None)
                throw std::invalid_argument("Choose one rank output format");
            ranks = option == "--rank-features" ? RankOutput::Features : RankOutput::Tables;
        } else if (option.starts_with("--threads=")) {
            option.remove_prefix(10);
            const auto end = option.data() + option.size();
            const auto [pos, err] = std::from_chars(option.data(), end, threads);
            if (err != std::errc{} || pos != end || !threads || threads > 256)
                throw std::invalid_argument("Expected 1 to 256 threads");
        } else {
            throw std::invalid_argument(
                "Usage: equity [--game=plo4|plo5|plo6] [--threads=N] [--gpu] [--stream] "
                "[--rank-features|--rank-tables]");
        }
    }

    RootWorkers pool(threads);
    std::optional<plo::GpuEquity> evaluator;
    if (gpu) evaluator.emplace(threads);

    print_header(ranks);

    if (stream) std::cout.flush();

    while (std::cin) {
        std::vector<std::string> lines;
        std::string line;
        // With --stream a blank line ends each request and response. Read the
        // whole request before writing so two pipes cannot block one another.
        while ((stream || lines.size() < 256) && std::getline(std::cin, line)) {
            if (line.empty() && stream) break;
            if (!line.empty()) lines.push_back(line);
        }
        if (lines.empty() && !std::cin) break;

        std::vector<std::string> ids(lines.size());
        std::vector<plo::EquitySpot> spots(lines.size());
        pool.run(lines.size(), [&](size_t, size_t i) { spots[i] = parse(game, lines[i], ids[i]); });

        // Bound rank storage and formatted output even for a large stream request.
        for (size_t first = 0; first < spots.size();) {
            size_t end = first;
            size_t hands = 0;
            while (end < spots.size()) {
                const auto& ranges = spots[end].ranges;
                hands += ranges[0].size() + ranges[1].size();
                if (end > first && ranks != RankOutput::None && hands > 4096) break;
                ++end;
            }
            const auto batch = std::span(spots).subspan(first, end - first);
            std::vector<std::string> output(batch.size());
            std::vector<plo::FlopRanks::Table> tables(ranks == RankOutput::None ? 0 : batch.size());
            std::vector<plo::EquityResult> results;
            if (evaluator) results = evaluator->evaluate(batch, tables);
            pool.run(batch.size(), [&](size_t, size_t i) {
                auto* table = tables.empty() ? nullptr : &tables[i];
                const auto& spot = batch[i];
                if (evaluator) {
                    output[i] = format_rows(ids[first + i], spot, results[i], ranks, table);
                } else {
                    const auto rows = plo::flop_equity(spot.flop, spot.ranges, table);
                    output[i] = format_rows(ids[first + i], spot, rows, ranks, table);
                }
            });
            for (const auto& text : output)
                std::cout << text;
            first = end;
        }
        if (stream) std::cout << std::endl;
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

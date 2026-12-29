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
                        const plo::EquityResult& features) {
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
                << opponent.deviation << '\n';
        }
    }
    return out.str();
}

}  // namespace

int main(int argc, char** argv) try {
    Game game = Game::PLO6;
    unsigned threads = 1;
    bool gpu = false, stream = false;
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
        else if (option.starts_with("--threads=")) {
            option.remove_prefix(10);
            const auto end = option.data() + option.size();
            const auto [pos, err] = std::from_chars(option.data(), end, threads);
            if (err != std::errc{} || pos != end || !threads || threads > 256)
                throw std::invalid_argument("Expected 1 to 256 threads");
        } else {
            throw std::invalid_argument(
                "Usage: equity [--game=plo4|plo5|plo6] [--threads=N] [--gpu] [--stream]");
        }
    }

    RootWorkers pool(threads);
    std::optional<plo::GpuEquity> evaluator;
    if (gpu) evaluator.emplace(threads);

    std::cout << "game,seat,hand,mass,eq,match_std,match_low,match_high,turn_std,turn_low,"
                 "turn_high,villain,villain_std\n";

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

        std::vector<std::string> output(lines.size());
        if (evaluator) {
            std::vector<std::string> ids(lines.size());
            std::vector<plo::EquitySpot> spots(lines.size());
            pool.run(lines.size(),
                     [&](size_t, size_t i) { spots[i] = parse(game, lines[i], ids[i]); });
            const auto results = evaluator->evaluate(spots);
            pool.run(lines.size(), [&](size_t, size_t i) {
                output[i] = format_rows(ids[i], spots[i], results[i]);
            });
        } else {
            pool.run(lines.size(), [&](size_t, size_t i) {
                std::string id;
                const auto spot = parse(game, lines[i], id);
                output[i] = format_rows(id, spot, plo::flop_equity(spot.flop, spot.ranges));
            });
        }
        for (const auto& text : output)
            std::cout << text;
        if (stream) std::cout << std::endl;
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

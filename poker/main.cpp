// Parse a command-line spot and solver options, then print estimates, progress, EVs and strategies.

#include "omaha.hpp"
#include "solver.hpp"

#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>

using river::Game;
namespace plo = river::plo;

namespace {

template <typename T = int>
T number(std::string_view s) {
    T value;
    auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), value);

    if (ec != std::errc{} || ptr != s.data() + s.size()) {
        throw std::invalid_argument("Invalid number: " + std::string(s));
    }

    return value;
}

std::string read_range(std::string_view input) {
    if (!input.starts_with('@')) return std::string(input);

    std::filesystem::path path(input.substr(1));

    if (const char* directory = std::getenv("BUILD_WORKING_DIRECTORY")) {
        path = directory / path;
    }

    std::ifstream file(path);
    if (!file) throw std::invalid_argument("Cannot open range: " + path.string());

    std::string range;
    std::string line;

    while (std::getline(file, line)) {
        auto first = line.find_first_not_of(" \t\r");
        if (first == line.npos) continue;

        if (!range.empty()) range += ',';

        auto last = line.find_last_not_of(" \t\r");
        range += line.substr(first, last - first + 1);
    }

    return range;
}

std::vector<std::string_view> split_list(std::string_view list) {
    std::vector<std::string_view> result;

    while (true) {
        auto pos = list.find(',');
        result.push_back(list.substr(0, pos));

        if (pos == list.npos) {
            return result;
        }

        list.remove_prefix(pos + 1);
    }
}

std::vector<double> raise_sizes(std::string_view list) {
    std::vector<double> multiples;

    for (auto size : split_list(list)) {
        if (size == "jam" || size == "max") continue;

        if (size == "click") {
            multiples.push_back(2.0);
            continue;
        }

        if (!size.ends_with('x')) {
            throw std::invalid_argument("Expected a raise like click, +1.5x, 3x or jam");
        }

        size.remove_suffix(1);
        const bool raise_by = size.starts_with('+');

        if (raise_by) size.remove_prefix(1);

        double multiple;
        auto end = size.data() + size.size();
        auto [ptr, ec] = std::from_chars(size.data(), end, multiple);

        if (ec != std::errc{} || ptr != end) {
            throw std::invalid_argument("Invalid raise multiplier");
        }

        multiples.push_back(raise_by ? 1.0 + multiple : multiple);
    }

    return multiples;
}

void print_result(const river::Spot& spot, const river::SolveConfig& config,
                  const river::Result& result, bool stats, bool full_precision) {
    if (stats) {
        const auto& info = result.stats;
        std::cerr << "execution_bytes=" << info.execution_bytes
                  << " estimated_bytes=" << info.estimated_bytes << " ";
        std::cerr << "threads=" << info.threads << " hands=" << info.hands[0] << ","
                  << info.hands[1] << " representatives=" << info.policy_rows[0] << ","
                  << info.policy_rows[1] << " slots=" << info.blocker_slots
                  << " iteration_seconds=" << info.iteration_seconds;
        if (config.algorithm == river::Algorithm::DCFR)
            std::cerr << " gamma=" << config.averaging_exponent;
        std::cerr << " cpu_checks=" << info.cpu_checks << " all_in_bytes=" << info.all_in_bytes;
        if (config.gpu_traversal)
            std::cerr << " gpu_bytes=" << info.gpu_bytes << " gpu_checks=" << info.gpu_checks
                      << " gpu_all_ins=" << info.gpu_all_ins
                      << " gpu_plan_reused=" << info.gpu_plan_reused
                      << " gpu_direct_masks=" << info.gpu_direct_masks
                      << " gpu_rank_groups=" << info.gpu_rank_groups;
        if (config.gpu_terminals || config.gpu_traversal) {
            std::cerr << " gpu_batches=" << info.gpu_batches << " gpu_folds=" << info.gpu_folds
                      << " gpu_showdowns=" << info.gpu_showdowns << " gpu_scans=" << info.gpu_scans
                      << " gpu_pairs=" << info.gpu_pairs << " gpu_bitsets=" << info.gpu_bitsets;
        }
        if (config.fp32) std::cerr << " training=fp32";
        std::cerr << " training_bytes=" << info.training_bytes;
        if (info.legal_turns) {
            std::cerr << " turns=" << info.legal_turns
                      << " turn_representatives=" << info.turn_representatives;
        }
        if (info.legal_rivers) {
            std::cerr << " rivers=" << info.legal_rivers
                      << " river_representatives=" << info.river_representatives
                      << " chance=" << (config.sample_rivers ? "sampled" : "exact");
        }
        if (!info.canonical_board.empty()) std::cerr << " canonical_board=" << info.canonical_board;
        std::cerr << '\n';
    }

    if (spot.game == Game::PLO4) std::cout << "PLO4 | ";
    if (spot.game == Game::PLO5) std::cout << "PLO5 | ";
    if (spot.game == Game::PLO6) std::cout << "PLO6 | ";

    if (full_precision) {
        std::cout << std::setprecision(17);
    } else {
        std::cout << std::fixed << std::setprecision(6);
    }

    std::cout << "Board " << spot.board << " | pot " << spot.pot << " | stack " << spot.stack
              << " | iterations " << result.iterations << "\nOOP EV " << result.oop_ev
              << " | IP EV " << spot.pot - result.oop_ev << " | exploitability "
              << result.exploitability << " chips\n";

    if (config.target_exploitability) {
        std::cout << (result.target_reached ? "Target reached" : "Iteration limit reached") << " | "
                  << 100 * result.exploitability / spot.pot << "% pot\n";
    }

    for (auto& strategy : result.strategies) {
        std::cout << '\n'
                  << strategy.history << (strategy.player == river::Player::OOP ? " OOP" : " IP")
                  << '\n';

        for (size_t hand = 0; hand < strategy.hands.size(); hand++) {
            std::cout << strategy.hands[hand];

            for (size_t action = 0; action < strategy.actions.size(); action++) {
                std::cout << "  " << strategy.actions[action] << ' '
                          << strategy.probabilities[action][hand];
            }

            std::cout << '\n';
        }
    }
}

}  // namespace

int main(int argc, char** argv) try {
    river::Spot spot{
        .board = "2c4d6h8sTc",
        .ranges = {"QsQh", "AsAh,JsJh"},
        .pot = 100,
        .stack = 400,
        .bets = {},
    };

    std::string_view bet_sizes = "standard";
    river::SolveConfig config;
    std::optional<river::Algorithm> algorithm;
    std::vector<double> gammas;
    bool progress = false;
    bool count_only = false;
    bool full_precision = false;
    bool stats = false;
    std::vector<std::string_view> args;

    for (int i = 1; i < argc; i++) {
        std::string_view arg = argv[i];

        if (arg == "--help") {
            std::cout
                << "Usage: bazel run //poker:river -- [BOARD OOP IP POT STACK BETS ITERATIONS "
                   "[RAISES]] [options]\n"
                   "--game=nlh|plo4|plo5|plo6  --memory-mib=2048 (Omaha estimate) --estimate\n"
                   "Ranges: all, @path or exact combos like AsAhKcKd:0.5,JsJh9s9h.\n"
                   "NLH accepts QQ+,AKs. Omaha accepts AA,QQ+&side<=8,rundown&ds.\n"
                   "Omaha suits: ss, ds, ts, rainbow, monotone, max-suit=3, suits=22,\n"
                   "top2=same, top2=different or pattern=abab (highest rank first).\n"
                   "Use --count BOARD RANGE to count Omaha combos. Bets: standard or 25,50,100.\n"
                   "Raises: click,2.5x,3x,4x,max (legal maximum always included).\n"
                   "Both seats at every flop or turn raise, IP facing a lead on the river.\n"
                   "click or 2x repeats the last increment. Larger sizes multiply the total.\n"
                   "--threads=1 --stats --full-precision  Omaha: --isomorphism --sparse --fp32\n"
                   "--target=0.001 (fraction of pot) --progress --summary\n"
                   "--interval=N (default 10 with GPU screening, 100 otherwise)\n"
                   "--gpu-terminals (CUDA build, Omaha FP32, one CPU worker)\n"
                   "--gpu-traversal (CUDA build, exact Omaha FP32, CPU threads for evaluation)\n"
                   "--no-direct-masks (retain the previous blocker method for small ranges)\n"
                   "--no-all-in-cache (deal every remaining card after a called jam)\n"
                   "--no-gpu-screening (check every checkpoint on CPU, as with --progress)\n"
                   "--algorithm=dcfr|cfr+|cfr (default dcfr) --delay=0\n"
                   "--gamma=6 (DCFR averaging exponent, use 2 for quadratic weights)\n"
                   "--gamma=2,4,6 (independent runs on one --gpu-traversal plan)\n"
                   "--linear (CFR or CFR+ only, selects CFR+ if --algorithm is omitted)\n"
                   "Omaha accepts 3 to 5 board cards. --turn-bets and --river-bets take "
                   "pot|standard|25,50,100\n"
                   "Later bets are percentages of the new pot. --sample-rivers --seed=1\n";
            return 0;
        }

        if (arg == "--game=plo4") {
            spot.game = Game::PLO4;
        } else if (arg == "--game=plo5") {
            spot.game = Game::PLO5;
        } else if (arg == "--game=plo6") {
            spot.game = Game::PLO6;
        } else if (arg == "--game=nlh") {
            spot.game = Game::NLH;
        } else if (arg == "--gpu-traversal") {
            config.gpu_traversal = true;
            config.fp32 = true;
        } else if (arg == "--no-all-in-cache") {
            config.all_in_cache = false;
        } else if (arg == "--no-direct-masks") {
            config.gpu_direct_masks = false;
        } else if (arg == "--no-gpu-screening") {
            config.gpu_screening = false;
        } else if (arg == "--gpu-terminals") {
            config.gpu_terminals = true;
            config.fp32 = true;
        } else if (arg == "--fp32") {
            config.fp32 = true;
        } else if (arg == "--sample-rivers") {
            config.sample_rivers = true;
        } else if (arg.starts_with("--seed=")) {
            config.seed = number<std::uint32_t>(arg.substr(7));
        } else if (arg.starts_with("--river-bets=") || arg.starts_with("--turn-bets=")) {
            const auto menu = arg.substr(arg.find('=') + 1);
            auto& sizes =
                arg.starts_with("--turn-bets=") ? spot.turn_bet_percent : spot.river_bet_percent;
            sizes.clear();
            if (menu == "pot")
                sizes = {100};
            else if (menu != "standard") {
                for (auto percent : split_list(menu))
                    sizes.push_back(number(percent));
            }
        } else if (arg.starts_with("--memory-mib=")) {
            config.omaha_memory_mib = number<size_t>(arg.substr(13));
        } else if (arg.starts_with("--threads=")) {
            config.threads = number<size_t>(arg.substr(10));
        } else if (arg == "--estimate") {
            config.estimate_only = true;
        } else if (arg == "--stats") {
            stats = true;
        } else if (arg == "--isomorphism") {
            config.suit_isomorphism = true;
        } else if (arg == "--sparse") {
            config.sparse_reach = true;
        } else if (arg == "--no-sparse") {
            config.sparse_reach = false;
        } else if (arg == "--full-precision") {
            full_precision = true;
        } else if (arg == "--count") {
            count_only = true;
        } else if (arg == "--progress") {
            progress = true;
        } else if (arg == "--summary") {
            config.collect_strategies = false;
        } else if (arg == "--linear") {
            config.linear_averaging = true;
        } else if (arg.starts_with("--target=")) {
            config.target_exploitability = number<double>(arg.substr(9));
        } else if (arg.starts_with("--interval=")) {
            config.evaluation_interval = number(arg.substr(11));
        } else if (arg.starts_with("--gamma=")) {
            gammas.clear();
            for (auto value : split_list(arg.substr(8)))
                gammas.push_back(number<double>(value));
        } else if (arg.starts_with("--delay=")) {
            config.averaging_delay = number(arg.substr(8));
        } else if (arg == "--algorithm=cfr") {
            algorithm = river::Algorithm::CFR;
        } else if (arg == "--algorithm=dcfr") {
            algorithm = river::Algorithm::DCFR;
        } else if (arg == "--algorithm=cfr+") {
            algorithm = river::Algorithm::CFRPlus;
        } else if (arg.starts_with("--")) {
            throw std::invalid_argument("Unknown option: " + std::string(arg));
        } else {
            args.push_back(arg);
        }
    }

    // Preserve the original --linear shorthand and honour explicit algorithms
    // regardless of where --linear appears on the command line.
    if (algorithm)
        config.algorithm = *algorithm;
    else if (config.linear_averaging)
        config.algorithm = river::Algorithm::CFRPlus;

    if (!gammas.empty()) {
        if (config.algorithm != river::Algorithm::DCFR)
            throw std::invalid_argument("--gamma requires DCFR");
        config.averaging_exponent = gammas.front();
        if (gammas.size() > 1 && (!config.gpu_traversal || config.estimate_only || count_only))
            throw std::invalid_argument("Multiple gamma values require --gpu-traversal training");
    }

    if (count_only) {
        if (spot.game == Game::NLH || args.size() != 2) {
            throw std::invalid_argument("Expected --count BOARD RANGE for an Omaha game");
        }

        const auto count = plo::range_size(spot.game, args[0], read_range(args[1]));
        const auto total = plo::range_size(spot.game, args[0], "all");

        std::cout << count << " of " << total << " combos (" << 100.0 * count / total << "%)\n";
        return 0;
    }

    if (args.empty() && spot.game != Game::NLH) {
        // Keep the same bluff catcher against aces and jacks in all three games.
        spot.board = "2c2d6h8sTc";

        switch (spot.game) {
            case Game::PLO4:
                spot.ranges = {"QsQh3c4c", "AsAh3h4h,JsJh3h4h"};
                break;
            case Game::PLO5:
                spot.ranges = {"QsQh3c4c5s", "AsAh3h4h5d,JsJh3h4h5d"};
                break;
            case Game::PLO6:
                spot.ranges = {"QsQh3c4c5s3d", "AsAh3h4h5d3s,JsJh3h4h5d3s"};
                break;
            case Game::NLH:
                break;
        }
    } else if (args.size() == 7 || args.size() == 8) {
        spot.board = args[0];
        spot.ranges = {read_range(args[1]), read_range(args[2])};
        spot.pot = number(args[3]);
        spot.stack = number(args[4]);
        bet_sizes = args[5];
        config.max_iterations = number(args[6]);

        if (args.size() == 8) {
            spot.ip_raise_to = raise_sizes(args[7]);
        }
    } else if (!args.empty()) {
        throw std::invalid_argument("Expected seven or eight spot arguments. See --help");
    }

    if (progress) {
        config.on_progress = [&](const river::Progress& sample) {
            std::cerr << sample.iterations << " iterations | "
                      << 100 * sample.exploitability / spot.pot << "% pot | "
                      << sample.elapsed_seconds << " s\n";
        };
    }

    if (bet_sizes == "standard") {
        spot.bets = river::standard_bets(spot.pot, spot.stack, spot.game);
    } else {
        for (auto size : split_list(bet_sizes)) {
            spot.bets.push_back(number(size));
        }
    }

    if (config.estimate_only) {
        const auto result = river::solve(spot, config);
        const auto& info = result.stats;
        constexpr double mib = 1024 * 1024;
        std::cout << "Training tables (MiB)  flop " << info.street_bytes[0] / mib << "  turn "
                  << info.street_bytes[1] / mib << "  river " << info.street_bytes[2] / mib
                  << "  total " << info.training_bytes / mib << "\nExecution tree (MiB) "
                  << info.execution_bytes / mib << '\n';
        if (info.estimated_bytes)
            std::cout << "Estimated solve (MiB) " << info.estimated_bytes / mib << '\n';
        return 0;
    }

    if (gammas.size() <= 1) {
        print_result(spot, config, river::solve(spot, config), stats, full_precision);
    } else {
        std::vector<river::SolveConfig> runs(gammas.size(), config);
        for (size_t i = 0; i < runs.size(); i++) {
            runs[i].averaging_exponent = gammas[i];
            if (progress) {
                runs[i].on_progress = [&, i](const river::Progress& sample) {
                    std::cerr << "Gamma " << gammas[i] << " | ";
                    config.on_progress(sample);
                };
            }
        }
        const auto results = river::solve_gpu_sweep(spot, runs);
        for (size_t i = 0; i < results.size(); i++) {
            std::cout << "Gamma " << gammas[i] << '\n';
            print_result(spot, runs[i], results[i], stats, full_precision);
        }
    }

    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';

    return 1;
}

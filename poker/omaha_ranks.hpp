// Cache each Omaha hand's final rank for every unordered turn and river on a fixed flop.

#pragma once

#include "omaha.hpp"

namespace river::plo {

class FlopRanks {
public:
    static constexpr size_t runout_count = (deck_size - 3) * (deck_size - 4) / 2;
    using Row = std::array<HandRank, runout_count>;
    using Table = std::array<std::vector<Row>, 2>;
    using Columns = std::array<unsigned, deck_size>;

    struct Runout {
        CardId first;
        CardId second;
    };

    // Rows follow the input ranges. Zero marks a runout blocked by the hand.
    // For distinct cards off the flop, columns[t][r] == columns[r][t].
    Table rows;
    std::array<Runout, runout_count> runouts;
    std::array<Columns, deck_size> columns{};

    FlopRanks(std::string_view flop, const std::array<Range, 2>& hands);
};

}  // namespace river::plo

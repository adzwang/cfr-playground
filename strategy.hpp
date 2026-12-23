#pragma once

#include <vector>

class Strategy {
public:
    virtual ~Strategy() = default;

    virtual std::vector<double>& get_strategy() = 0;
};
#pragma once

#include <vector>
#include <tuple>

std::vector<double> apply_dividend_shift(
    const std::vector<double>& V_post,
    const std::vector<double>& S,
    double D
);
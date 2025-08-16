#pragma once
#include <vector>
#include <tuple>

struct OptionParams {
    double K, T, r, sigma, S_max, S_min;
    int M, N, max_iter;
    double lam, tol, threshold;
    std::vector<std::pair<double, double>> dividends;
};

std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>>
penalty_american_put(const OptionParams& params);
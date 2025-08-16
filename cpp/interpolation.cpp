#include "interpolation.hpp"
#include <stdexcept>  // for std::runtime_error
#include <algorithm>  // for std::lower_bound

std::vector<double> interp(
    const std::vector<double>& x,
    const std::vector<double>& xp,
    const std::vector<double>& fp
) {
    if (xp.size() != fp.size()) {
        throw std::runtime_error("xp and fp must have the same size");
    }

    std::vector<double> result;
    result.reserve(x.size());

    for (double xi : x) {
        // If xi is out of bounds, clamp to endpoints
        if (xi <= xp.front()) {
            result.push_back(fp.front());
            continue;
        }
        if (xi >= xp.back()) {
            result.push_back(fp.back());
            continue;
        }

        // Find the interval [xp[i], xp[i+1]] such that xp[i] <= xi < xp[i+1]
        auto it = std::upper_bound(xp.begin(), xp.end(), xi);
        size_t i = std::distance(xp.begin(), it) - 1;

        double x0 = xp[i], x1 = xp[i+1];
        double y0 = fp[i], y1 = fp[i+1];

        double slope = (y1 - y0) / (x1 - x0);
        double yi = y0 + slope * (xi - x0);
        result.push_back(yi);
    }

    return result;
}

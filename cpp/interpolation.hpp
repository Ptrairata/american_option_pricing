#pragma once

#include <vector>

// Linear interpolation function similar to numpy.interp
std::vector<double> interp(
    const std::vector<double>& x,     // Target points
    const std::vector<double>& xp,    // Grid values (monotonic increasing)
    const std::vector<double>& fp     // Function values at grid points
);
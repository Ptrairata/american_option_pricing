#include "dividend_utils.hpp"
#include "interpolation.hpp"

std::vector<double> apply_dividend_shift(
    const std::vector<double>& V_post,  // values AFTER dividend on grid S
    const std::vector<double>& S,       // fixed, increasing stock grid
    double D                            // cash dividend (>0)
) {
    // Query points are S - D (pre-div value at S equals post-div value at S-D)
    std::vector<double> Xq(S.size());
    for (size_t i = 0; i < S.size(); ++i) Xq[i] = S[i] - D;

    // Your interp() already clamps to [S.front(), S.back()], so no extra clamping needed
    return interp(Xq, S, V_post);
}
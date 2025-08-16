#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <numeric>
#include <algorithm>
#include <stdexcept>

#include <chrono>

#include "penalty_solver.hpp"
#include "dividend_utils.hpp"
#include "interpolation.hpp"

struct OptionRow {
    std::string expiry;
    double strike;
    double mid_price;
    double T;
    std::string dividend_str;
    double sigma;
    double r;
    double ds;
};

std::vector<std::pair<double, double>> parse_dividends(const std::string& raw) {
    std::vector<std::pair<double, double>> result;

    std::string cleaned = raw;
    cleaned.erase(std::remove(cleaned.begin(), cleaned.end(), '['), cleaned.end());
    cleaned.erase(std::remove(cleaned.begin(), cleaned.end(), ']'), cleaned.end());

    std::stringstream ss(cleaned);
    std::string pair;

    while (std::getline(ss, pair, ')')) {
        if (pair.empty()) continue;

        size_t open = pair.find('(');
        if (open != std::string::npos)
            pair = pair.substr(open + 1); // keep content inside ()

        pair.erase(std::remove(pair.begin(), pair.end(), ' '), pair.end());

        std::stringstream pair_ss(pair);
        std::string t1, t2;
        if (std::getline(pair_ss, t1, ',') && std::getline(pair_ss, t2)) {
            try {
                result.emplace_back(std::stod(t1), std::stod(t2));
            } catch (const std::exception& e) {
                std::cerr << "Error parsing dividend pair: (" << t1 << ", " << t2 << "): " << e.what() << std::endl;
            }
        }
    }

    return result;
}


std::vector<OptionRow> read_option_data(const std::string& filename) {
    std::vector<OptionRow> data;
    std::ifstream file(filename);
    std::string line;

    std::getline(file, line); // skip header
    int line_num = 1;

    while (std::getline(file, line)) {
        line_num++;
        OptionRow row;
        std::stringstream ss(line);
        std::string token;

        try {
            // Read expiry
            std::getline(ss, row.expiry, ',');

            // Read strike
            std::getline(ss, token, ',');
            row.strike = std::stod(token);

            // Skip Bid and Ask
            std::getline(ss, token, ',');
            std::getline(ss, token, ',');

            // MidPrice
            std::getline(ss, token, ',');
            row.mid_price = std::stod(token);

            // Time to maturity
            std::getline(ss, token, ',');
            row.T = std::stod(token);

            // Dividend
            std::string raw_dividend;
            std::getline(ss, token, '['); // up to start of '['
            std::getline(ss, raw_dividend, ']');
            row.dividend_str = "[" + raw_dividend + "]";

            // Skip after ']'
            std::getline(ss, token, ','); 

            // Sigma
            std::getline(ss, token, ',');
            row.sigma = std::stod(token);

            // Risk-free rate
            std::getline(ss, token, ',');
            row.r = std::stod(token);

            // dS
            std::getline(ss, token);
            row.ds = std::stod(token);

            // Append row
            data.push_back(row);
        } catch (const std::exception& e) {
            std::cerr << "Error parsing line " << line_num << ": " << line << "\n"
                      << "  → " << e.what() << "\n";
            continue;
        }
    }

    return data;
}


static inline double safe_ds(double ds) {
    if (!(ds > 0.0) || !std::isfinite(ds)) throw std::runtime_error("Invalid dS");
    return ds;
}

int main() {
    const auto __t0 = std::chrono::steady_clock::now();
    const std::string input_path  = "american_put_pricing_clean.csv";
    const std::string output_path = "../data/american_option_penalty_dividendoff.csv";
    const double spy_spot = 628.86;

    auto dataset = read_option_data(input_path);

    std::ofstream outfile(output_path);
    if (!outfile.is_open()) {
        std::cerr << "Failed to open output file.\n";
        return 1;
    }
    outfile << "Expiry,Strike,T,Dividend,MarketPrice,ModelPrice\n";

    for (const auto& row : dataset) {
        // --- base params from data ---
        OptionParams params;
        params.K      = row.strike;
        params.T      = row.T;
        params.r      = row.r;
        params.sigma  = row.sigma;

        // --- stock grid for a PUT: include S=0 and push S_max far enough ---
        const double Sstar = std::max(spy_spot, row.strike);
        params.S_min = 0.0;
        params.S_max = 3.0 * Sstar;                  // 2.5–4x works well

        // --- choose M from your per-row ds, but ensure it's sane ---
        const double ds_raw = safe_ds(row.ds);
        const double span   = params.S_max - params.S_min;
        int M = static_cast<int>(std::round(span / ds_raw));
        M = std::max(300, std::min(M, 8000));        // keep it sane
        if (M < 3) M = 3;
        params.M = M;

        const double dS = span / params.M;

        // --- time steps: keep mesh ratio ~ constant ---
        // nu = sigma^2 * Sstar^2 * dt / dS^2  ⇒  dt = nu * dS^2 / (sigma^2 Sstar^2)
        const double nu_target = 0.5;                // 0.3–1 usually good
        const double denom = std::max(1e-14, params.sigma * params.sigma * Sstar * Sstar);
        const double dt    = std::max(1e-8, nu_target * dS * dS / denom);
        params.N = std::max(200, (int)std::ceil(params.T / dt));

        // --- penalty stiffness: keep effective stiffness invariant ---
        const double k_pen = 600.0;                  // try 300 / 600 / 1200 for sensitivity
        params.lam = k_pen * (params.N / std::max(1e-12, params.T)); // = k_pen / dt

        // --- solver tolerances (short T → tighter helps) ---
        params.tol       = 1e-8;
        params.max_iter  = 200;
        params.threshold = 1e-6;

        // --- dividends: parse, sort, and keep only t<=T ---
        params.dividends = {}; //parse_dividends(row.dividend_str);
      //  std::sort(params.dividends.begin(), params.dividends.end(),
       //           [](auto& a, auto& b){ return a.first < b.first; });
     //   params.dividends.erase(
     //       std::remove_if(params.dividends.begin(), params.dividends.end(),
    //                       [&](auto& x){ return x.first > params.T; }),
    //        params.dividends.end()
    //    );

        // Debug
        const double nu_eff = params.sigma*params.sigma*Sstar*Sstar*(params.T/params.N)/(dS*dS);
        std::cout << "Divs " << row.expiry << " K=" << row.strike << ": ";
        for (auto& [t,d] : params.dividends) std::cout << "(" << t << "," << d << ") ";
        std::cout << "\nM=" << params.M
                  << " N=" << params.N
                  << " dS=" << dS
                  << " dt=" << (params.T/params.N)
                  << " nu=" << nu_eff
                  << " lam=" << params.lam
                  << " Smin=" << params.S_min
                  << " Smax=" << params.S_max << "\n";

        // --- solve (θ-scheme with Rannacher is inside penalty_american_put) ---
        auto [S, V, t_grid, boundary] = penalty_american_put(params);

        // Ensure spot inside grid for interpolation
        if (spy_spot <= S.front() || spy_spot >= S.back()) {
            std::cerr << "Spot outside grid for K=" << row.strike << "\n";
        }
        // V here is already the t=0 slice (vector of size M+1)
        double model_price = interp({spy_spot}, S, V)[0];

        std::cout << "Strike: " << row.strike
                  << ", T: " << row.T
                  << ", Market: " << row.mid_price
                  << ", Model: " << model_price << "\n";

        outfile << row.expiry << ","
                << row.strike << ","
                << row.T << ","
                << "\"" << row.dividend_str << "\"" << ","
                << row.mid_price << ","
                << model_price << "\n";
    }

    outfile.close();
    std::cout << "✅ Results written to: " << output_path << "\n";
    const auto __t1 = std::chrono::steady_clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(__t1 - __t0).count();
    std::cerr << "[TIMER] Total program wall time: " << total_ms << " ms\n";
    return 0;
}



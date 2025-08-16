
// penalty_solver.cpp
#include "penalty_solver.hpp"
#include "dividend_utils.hpp"
#include "interpolation.hpp"

#include <iostream>
#include <vector>
#include <tuple>
#include <cmath>
#include <algorithm>
#include <unordered_map>
#include <numeric>

static inline double discounted_put_boundary(double K, double r, double T, double t_new) {
    // Exact lower boundary for a put at S=0: V(0, t_new) = K * exp(-r * (T - t_new))
    return K * std::exp(-r * (T - t_new));
}

std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>>
penalty_american_put(const OptionParams& p) {
    // --- grids ---
    const double dS = (p.S_max - p.S_min) / static_cast<double>(p.M);
    const double dt = p.T / static_cast<double>(p.N);

    std::vector<double> S(p.M + 1);
    for (int i = 0; i <= p.M; ++i) S[i] = p.S_min + i * dS;

    // terminal payoff at t = T
    std::vector<double> V(p.M + 1);
    for (int i = 0; i <= p.M; ++i) V[i] = std::max(p.K - S[i], 0.0);

    // Precompute CN coefficients (space-dependent but time-constant here)
    std::vector<double> aCN(p.M - 1), bCN(p.M - 1), cCN(p.M - 1);
    std::vector<double> aCN_rhs(p.M - 1), bCN_rhs(p.M - 1), cCN_rhs(p.M - 1);
    for (int j = 1; j < p.M; ++j) {
        const double Sj    = S[j];
        const double alpha = 0.5 * dt * (p.sigma * p.sigma) * (Sj * Sj) / (dS * dS);
        const double beta  = 0.5 * dt * p.r * Sj / dS;

        // LHS (n+1)
        aCN[j - 1] = -alpha + beta;
        bCN[j - 1] =  1.0 + 2.0 * alpha + 0.5 * dt * p.r;
        cCN[j - 1] = -alpha - beta;

        // RHS (n)
        aCN_rhs[j - 1] =  alpha - beta;
        bCN_rhs[j - 1] =  1.0 - 2.0 * alpha - 0.5 * dt * p.r;
        cCN_rhs[j - 1] =  alpha + beta;
    }

    // Precompute Implicit Euler coefficients for Rannacher (first 2 steps θ=1)
    std::vector<double> aIE(p.M - 1), bIE(p.M - 1), cIE(p.M - 1);
    for (int j = 1; j < p.M; ++j) {
        const double Sj    = S[j];
        const double alpha = 0.5 * dt * (p.sigma * p.sigma) * (Sj * Sj) / (dS * dS);
        const double beta  = 0.5 * dt * p.r * Sj / dS;

        aIE[j - 1] = -alpha + beta;
        bIE[j - 1] =  1.0 + 2.0 * alpha + dt * p.r; // full dt*r on diagonal for IE
        cIE[j - 1] = -alpha - beta;
    }

    // Map discrete dividends to the correct backward step: apply when t_n < td <= t_{n+1}
    std::unordered_map<int, double> dividend_steps;
    for (const auto& div : p.dividends) {
        const double td = div.first;
        if (td <= 0.0 || td > p.T) continue;
        int n_div = static_cast<int>(std::floor((p.T - td) / dt));  // t_n < td <= t_{n+1}
        if (n_div < 0) n_div = 0;
        if (n_div > p.N - 1) n_div = p.N - 1;
        dividend_steps[n_div] = div.second; // if multiple on same step, last wins
    }

    std::vector<double> boundary_path;
    boundary_path.reserve(p.N);

    // Damping for penalty iteration (prevents overshoot)
    const double omega = 0.5;   // 0<omega<=1 (0.5 is usually very safe)

    // --- backward time stepping ---
    for (int n = 0; n < p.N; ++n) {
        const bool useEuler = (n < 2);   // Rannacher start-up: first 2 steps IE
        const double t_np1 = p.T - n * dt;      // time we step FROM
        const double t_n   = t_np1 - dt;        // time we step TO

        std::vector<double> V_prev = V;

        // Apply cash dividend BEFORE building RHS (from t_{n+1} to t_n)
        if (dividend_steps.count(n)) {
            const double D = dividend_steps[n];
            V_prev = apply_dividend_shift(V_prev, S, D); // correct S - D
            // Re-impose obstacle after the jump (prevents drift below intrinsic)
            for (int j = 0; j <= p.M; ++j)
                V_prev[j] = std::max(V_prev[j], p.K - S[j]);
        }

        // Lower/upper boundaries at new time level t_n
        if (p.S_min <= 1e-14) V[0] = discounted_put_boundary(p.K, p.r, p.T, t_n);
        else                  V[0] = std::max(p.K - p.S_min, 0.0);
        V[p.M] = 0.0;

        // Initial inner guess = intrinsic (obstacle)
        std::vector<double> V_inner(p.M - 1);
        for (int j = 0; j < p.M - 1; ++j) V_inner[j] = std::max(p.K - S[j + 1], 0.0);

        // Nonlinear penalty iterations
        for (int iter = 0; iter < p.max_iter; ++iter) {
            // penalty at inner guess
            std::vector<double> penalty(p.M - 1), rhs(p.M - 1);
            for (int j = 0; j < p.M - 1; ++j) {
                const double payoff = p.K - S[j + 1];
                penalty[j] = p.lam * std::max(payoff - V_inner[j], 0.0);
            }

            // Build RHS
            if (useEuler) {
                // Implicit Euler: RHS = V_prev + dt * penalty
                for (int j = 0; j < p.M - 1; ++j) {
                    rhs[j] = V_prev[j + 1] + dt * penalty[j];
                }
                // Move known boundaries from LHS to RHS
                rhs[0]       -= aIE[0] * V[0];
                // right boundary is zero; no need to subtract cIE[last]*V[p.M]
            } else {
                // Crank–Nicolson: RHS = B*V_prev + dt * penalty
                for (int j = 0; j < p.M - 1; ++j) {
                    rhs[j]  = bCN_rhs[j] * V_prev[j + 1];
                    if (j > 0)        rhs[j] += aCN_rhs[j] * V_prev[j];
                    if (j < p.M - 2)  rhs[j] += cCN_rhs[j] * V_prev[j + 2];
                    rhs[j] += dt * penalty[j];
                }
                rhs[0] -= aCN[0] * V[0];
            }

            // Solve tridiagonal (Thomas) with tiny pivot guard
            const std::vector<double>& aL = useEuler ? aIE : aCN;
            const std::vector<double>& bL = useEuler ? bIE : bCN;
            const std::vector<double>& cL = useEuler ? cIE : cCN;

            std::vector<double> diag = bL; // copy main diagonal
            const double eps_diag = 1e-14;

            // forward sweep
            for (int j = 1; j < p.M - 1; ++j) {
                if (std::abs(diag[j - 1]) < eps_diag)
                    diag[j - 1] = (diag[j - 1] >= 0 ? eps_diag : -eps_diag);
                const double m = aL[j - 1] / diag[j - 1];
                diag[j] -= m * cL[j - 1];
                rhs[j]  -= m * rhs[j - 1];
            }
            if (std::abs(diag[p.M - 2]) < eps_diag)
                diag[p.M - 2] = (diag[p.M - 2] >= 0 ? eps_diag : -eps_diag);

            // back substitution
            std::vector<double> V_new(p.M - 1);
            V_new[p.M - 2] = rhs[p.M - 2] / diag[p.M - 2];
            for (int j = p.M - 3; j >= 0; --j) {
                V_new[j] = (rhs[j] - cL[j] * V_new[j + 1]) / diag[j];
            }

            // Damping + enforce obstacle and global bounds (0 <= V <= K for puts)
            double max_diff = 0.0;
            for (int j = 0; j < p.M - 1; ++j) {
                const double payoff = p.K - S[j + 1];
                double v_damped = omega * V_new[j] + (1.0 - omega) * V_inner[j];
                v_damped = std::max(payoff, std::min(v_damped, p.K));
                max_diff = std::max(max_diff, std::abs(v_damped - V_inner[j]));
                V_inner[j] = v_damped;
            }

            if (max_diff < p.tol) break;
        }

        // write back + enforce early exercise at interior nodes
        for (int j = 1; j < p.M; ++j) {
            const double payoff = p.K - S[j];
            V[j] = std::max(payoff, V_inner[j - 1]);
        }
        // re-apply boundaries
        if (p.S_min <= 1e-14) V[0] = discounted_put_boundary(p.K, p.r, p.T, t_n);
        else                  V[0] = std::max(p.K - p.S_min, 0.0);
        V[p.M] = 0.0;

        // approximate exercise boundary at this time level
        int S_star_index = 0;
        for (int j = 0; j <= p.M; ++j) {
            const double payoff = std::max(p.K - S[j], 0.0);
            if (V[j] - payoff > p.threshold) { S_star_index = j; break; }
        }
        boundary_path.push_back(S[S_star_index]);
    }

    // time grid (0, dt, 2dt, ..., (N-1)dt)
    std::vector<double> t_grid(p.N);
    for (int n = 0; n < p.N; ++n) t_grid[n] = n * dt;

    return {S, V, t_grid, boundary_path};
}
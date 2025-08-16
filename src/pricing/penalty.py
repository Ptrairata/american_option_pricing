import numpy as np
import matplotlib.pyplot as plt


def apply_dividend_shift(V_post, S, D):
    S_shifted = S + D
    return np.interp(S, S_shifted, V_post, left=V_post[0], right=V_post[-1])

def penalty_american_put(
    S_max=150, K=50, T=1.0, r=0.05, sigma=0.4,
    M=100, N=1000, lam=1000, tol=1e-6, max_iter=100,
    dividends=[(0.5, 2.0)], threshold=1e-6
):
    dS = S_max / M
    dt = T / N
    S = np.linspace(0, S_max, M+1)
    V = np.maximum(K - S, 0)

    # Prepare tridiagonal coefficients
    a = 0.5 * dt * (sigma ** 2 * S[1:-1] ** 2 / dS ** 2 - r * S[1:-1] / dS)
    b = 1 + dt * (sigma ** 2 * S[1:-1] ** 2 / dS ** 2 + r)
    c = 0.5 * dt * (sigma ** 2 * S[1:-1] ** 2 / dS ** 2 + r * S[1:-1] / dS)

    # Map dividend times to step index
    dividend_steps = {int(round(t / dt)): D for t, D in dividends}

    boundary_path = []

    for n in range(N):
        V_prev = V.copy()
        V_inner = V[1:-1].copy()

        # Penalty iteration
        for _ in range(max_iter):
            penalty = lam * np.maximum(K - S[1:-1] - V_inner, 0)
            rhs = V_prev[1:-1] + dt * penalty
            A = np.diag(b) - np.diag(a[1:], -1) - np.diag(c[:-1], 1)
            V_new = np.linalg.solve(A, rhs)

            if np.linalg.norm(V_new - V_inner, ord=np.inf) < tol:
                break
            V_inner = V_new

        V[1:-1] = V_inner
        tau = (n + 1) * dt
        V[0] = K * np.exp(-r * (T - tau))
        V[-1] = 0

        # Apply dividend shift at this time step
        if n in dividend_steps:
            D = dividend_steps[n]
            V = apply_dividend_shift(V, S, D)

        # Track free boundary
        payoff = np.maximum(K - S, 0)
        diff = V - payoff
        above_payoff = np.where(diff > threshold)[0]
        if len(above_payoff) > 0:
            S_star = S[above_payoff[0]]
        else:
            S_star = 0
        boundary_path.append(S_star)

    t_grid = np.linspace(0, T, N)
    return S, V, t_grid, np.array(boundary_path)
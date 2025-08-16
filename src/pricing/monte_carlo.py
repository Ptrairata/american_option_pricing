import numpy as np
import matplotlib.pyplot as plt

# === Basic LSMC, allowing for discrete dividends ===
def longstaff_schwartz(K, T, r, sigma, S_0, N, M, dividends=[(0.5, 2.0)]):
    dt = T / N
    S = np.zeros((M, N + 1))
    S[:, 0] = S_0

    # Map dividend dates to time steps
    dividend_steps = {int(round(t / dt)): D for t, D in dividends}

    # Simulate GBM with discrete dividends
    for t in range(1, N + 1):
        Z = np.random.randn(M)
        S[:, t] = S[:, t - 1] * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z)
        if t in dividend_steps:
            S[:, t] -= dividend_steps[t]
            S[:, t] = np.maximum(S[:, t], 0.01)

    # Terminal payoff
    V = np.zeros((M, N + 1))
    V[:, -1] = np.maximum(K - S[:, -1], 0)
    free_boundary = np.full(N + 1, np.nan)

    for t in range(N - 1, 0, -1):
        exercise = np.maximum(K - S[:, t], 0)
        itm = exercise > 0
        X = S[itm, t]
        Y = np.exp(-r * dt) * V[itm, t + 1]

        V_intrinsic = exercise

        if len(X) > 0:
            A = np.vstack([np.ones_like(X), X, X ** 2]).T
            beta, *_ = np.linalg.lstsq(A, Y, rcond=None)
            continuation = A @ beta

            V_cont = np.zeros(M)
            V_cont[itm] = continuation
            V_cont[~itm] = np.exp(-r * dt) * V[~itm, t + 1]

            V[:, t] = np.maximum(V_intrinsic, V_cont)

            if np.any(exercise[itm] >= continuation):
                free_boundary[t] = np.max(X[exercise[itm] >= continuation])
        else:
            cont = np.exp(-r * dt) * V[:, t + 1]
            V[:, t] = np.maximum(cont, V_intrinsic)

    # Compute V0 and compare with intrinsic
    V0 = np.mean(np.maximum(K - S_0, np.exp(-r * dt) * V[:, 1]))
    intrinsic_t0 = max(K - S_0, 0)
    diff_t0 = V0 - intrinsic_t0

    return V0, free_boundary, diff_t0

# === Compute option value across range of initial prices S0 ===
def value_all_S(K, T, r, sigma, N, M, S_max, dividends=[(0.5, 2.0)]):
    """
    Compute American option values, early exercise boundaries, and continuation-intrinsic diffs
    for a range of initial stock prices S0.

    Returns:
        grid: array of S0 values
        values: array of option prices V(S0, 0)
        boundaries: list of free_boundary arrays (length = len(grid))
        diffs: array of shape (len(grid),) with scalar V0 - intrinsic(S0)
    """
    grid = np.linspace(0.5, S_max, M + 1)
    values = []
    boundaries = []
    diffs = []

    for S0 in grid:
        V0, fb, diff_t0 = longstaff_schwartz(K, T, r, sigma, S0, N, M, dividends=dividends)
        values.append(V0)
        boundaries.append(fb)
        diffs.append(diff_t0)  

    return grid, np.array(values), boundaries, np.array(diffs)

def plot_american_put_value(K, T, r, sigma, N, M, S_max, dividends=[(0.5, 2.0)]):
    # Get option values from LSMC
    grid, values = value_all_S(K, T, r, sigma, N, M, S_max, dividends=dividends)

    # Intrinsic value: max(K - S, 0)
    intrinsic = np.maximum(K - grid, 0)

    # Find approximate early exercise boundary (where option value == intrinsic)
    diff = values - intrinsic
    exercise_idx = np.where(diff <= 1e-3)[0]
    if len(exercise_idx) > 0:
        S_star = grid[exercise_idx[0]]
    else:
        S_star = None

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(grid, values, label=r"Option Value $V(S, 0)$", color='firebrick', lw=2)
    plt.plot(grid, intrinsic, label=r"Intrinsic Value $\max(K - S, 0)$", linestyle='--', color='steelblue', lw=2)

    if S_star is not None:
        plt.axvline(S_star, linestyle=':', color='red', lw=2,
                    label=fr"Exercise Boundary $S^*(0) \approx {S_star:.2f}$")

    plt.title(r"American Put Value at $t = 0$ vs Intrinsic Payoff (With Dividend)", fontsize=14)
    plt.xlabel("Stock Price $S$", fontsize=12)
    plt.ylabel("Value", fontsize=12)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()



def plot_lsmc_paths(K, T, r, sigma, S_0, N=50, M=50, dividends=[(0.5, 2.0)]):
    dt = T / N
    t_grid = np.linspace(0, T, N + 1)
    
    # Map dividend times to steps
    dividend_steps = {int(round(t / dt)): D for t, D in dividends}

    S = np.zeros((M, N + 1))
    V = np.zeros((M, N + 1))
    exercised = np.full(M, N)  # default: exercised at maturity

    # Simulate GBM with discrete dividends
    S[:, 0] = S_0
    for t in range(1, N + 1):
        Z = np.random.randn(M)
        S[:, t] = S[:, t - 1] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
        if t in dividend_steps:
            S[:, t] -= dividend_steps[t]
            S[:, t] = np.maximum(S[:, t], 0.01)  # avoid nonpositive prices

    # Terminal payoff
    V[:, -1] = np.maximum(K - S[:, -1], 0)

    # LSMC backward induction
    for t in range(N - 1, 0, -1):
        exercise = np.maximum(K - S[:, t], 0)
        itm = exercise > 0
        X = S[itm, t]
        Y = np.exp(-r * dt) * V[itm, t + 1]

        disc = np.exp(-r * dt) * V[:, t + 1]

        if len(X) > 0:
            A = np.vstack([np.ones_like(X), X, X**2]).T
            beta, *_ = np.linalg.lstsq(A, Y, rcond=None)
            continuation = A @ beta

            cont_val = disc.copy()
            cont_val[itm] = continuation
        else:
            cont_val = disc

        # Decision: early exercise or continuation
        decision = (exercise > cont_val)
        V[decision, t] = exercise[decision]
        V[~decision, t] = disc[~decision]

        # Track earliest exercise
        newly_exercised = decision & (exercised == N)
        exercised[newly_exercised] = t

    # === Plotting ===
    plt.figure(figsize=(8, 5))
    num_paths_to_plot = min(10, M)

    for i in range(num_paths_to_plot):
        plt.plot(t_grid, S[i], lw=1.5)
        if exercised[i] < N:
            t_ex = t_grid[exercised[i]]
            S_ex = S[i, exercised[i]]
            plt.plot(t_ex, S_ex, 'ro')  # mark early exercise point

    plt.xlabel("Time $t$")
    plt.ylabel("Asset Price $S_t$")
    plt.title(fr"LSMC Paths with Early Exercise (S₀ = {S_0})")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
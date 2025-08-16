import numpy as np

# === PSOR Solver ===
def psor_solver(a, b, c, d, S, K, omega=1.2, tol=1e-8, max_iter=10000):
    n = len(d)
    x = np.maximum(K - S[1:-1], 0)
    for _ in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            sigma = 0
            if i > 0:
                sigma += a[i] * x[i - 1]
            if i < n - 1:
                sigma += c[i] * x[i + 1]
            x_new = (1 - omega) * x[i] + omega / b[i] * (d[i] - sigma)
            x[i] = max(K - S[i + 1], x_new)
        if np.linalg.norm(x - x_old, ord=np.inf) < tol:
            break
    return x

# === Apply Dividend Shift ===
def apply_dividend_shift(V_post, S, D):
    S_shifted = S + D
    return np.interp(S, S_shifted, V_post, left=V_post[0], right=V_post[-1])

# === American Put with Discrete Dividends ===
def price_american_put_with_dividends(K=50, T=1.0, r=0.05, sigma=0.25,
                                       S_max=150, M=100, N=1000,
                                       dividends=[(0.5, 2.0)]):
    dS = S_max / M
    dt = T / N
    S = np.linspace(0, S_max, M + 1)
    V = np.zeros((M + 1, N + 1))
    V[:, -1] = np.maximum(K - S, 0)

    # Map dividend times to grid indices
    dividend_steps = {int(round(t / dt)): D for t, D in dividends}

    j = np.arange(1, M)

    for n in range(N - 1, -1, -1):
        # Tridiagonal coefficients
        alpha = 0.25 * dt * (sigma ** 2 * j ** 2 - r * j)
        beta  = -0.5 * dt * (sigma ** 2 * j ** 2 + r)
        gamma = 0.25 * dt * (sigma ** 2 * j ** 2 + r * j)

        a_A = -alpha
        b_A = 1 - beta
        c_A = -gamma

        a_B = alpha
        b_B = 1 + beta
        c_B = gamma

        # RHS vector d = B * V^{n+1}
        d = a_B * V[j - 1, n + 1] + b_B * V[j, n + 1] + c_B * V[j + 1, n + 1]
        d[0] -= a_A[0] * V[0, n]
        d[-1] -= c_A[-1] * V[M, n]

        # Solve LCP via PSOR
        V_inner = psor_solver(a_A, b_A, c_A, d, S, K)
        V[0, n] = K
        V[M, n] = 0
        V[1:M, n] = V_inner

        # Apply dividend shift after solving V^n
        if n in dividend_steps:
            D = dividend_steps[n]
            V[:, n] = apply_dividend_shift(V[:, n], S, D)

    return S, V

def get_exercise_boundary_path(S, V, K, threshold=1e-6):
    N = V.shape[1]
    boundary = np.zeros(N)

    for n in range(N):
        intrinsic = np.maximum(K - S, 0)
        diff = V[:, n] - intrinsic
        above_payoff = np.where(diff > threshold)[0]
        boundary[n] = S[above_payoff[0]] if len(above_payoff) > 0 else 0

    return boundary




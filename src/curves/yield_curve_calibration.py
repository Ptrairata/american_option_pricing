import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# === Step 1: Bootstrap discount factors ===
def bootstrap_discounts(par_curve, freq=2):
    maturities = sorted(par_curve.keys())
    discounts = {}
    for T in maturities:
        c = par_curve[T]

        # Use consistent bond-pricing logic for all maturities with semiannual compounding
        n = int(np.floor(T * freq))
        times = np.array([(i + 1) / freq for i in range(n)])
        if not np.isclose(T, n / freq):
            times = np.append(times, T)

        if T < 1:
            # For T < 1 year, treat as zero-coupon bond with semiannual convention
            discounts[T] = 1 / (1 + c / 2) ** (2 * T)
            continue

        cashflows = np.full_like(times, c / freq)
        cashflows[-1] += 1  # Add principal to final cash flow

        def price_objective(z):
            return np.sum(cashflows / (1 + z / freq) ** (freq * times)) - 1

        z_star = brentq(price_objective, 0.0, 1.0)
        discounts[T] = 1 / (1 + z_star / freq) ** (freq * T)

    return discounts

# === Step 2: Compute forward rates ===
def compute_forward_rates(discounts):
    T = np.array(sorted(discounts.keys()))
    P = np.array([discounts[t] for t in T])
    f = -np.diff(np.log(P)) / np.diff(T)
    return T, f

# === Step 3: Safe Monotone Convex forward interpolator ===
def monotone_convex_forward_curve_safe(T, f):
    def f_interp(t):
        t = np.asarray(t)
        result = np.zeros_like(t, dtype=float)
        if len(f) == 1:
            result[:] = f[0]
            return result
        for i in range(len(f) - 1):
            h = T[i + 1] - T[i]
            delta = (f[i + 1] - f[i]) / h
            def slope_limiter(f0, f1, delta):
                if f0 * f1 <= 0:
                    return 0
                else:
                    return np.sign(delta) * min(abs(3 * delta), 2 * abs(f0), 2 * abs(f1))
            m = slope_limiter(f[i], f[i + 1], delta)
            mask = (t >= T[i]) & (t < T[i + 1])
            result[mask] = f[i] + m * (t[mask] - T[i])
        result[t >= T[-1]] = f[-1]
        result[t < T[0]] = f[0]
        return result
    return f_interp

def build_zero_curve_from_forward(f_fn):
    import numpy as np

    def P(t):
        tt = np.atleast_1d(t).astype(float)
        integral = np.empty_like(tt)
        for i, ti in enumerate(tt):
            if ti <= 0:
                integral[i] = 0.0
            else:
                grid = np.linspace(0.0, ti, 256)
                integral[i] = np.trapz(f_fn(grid), grid)
        D = np.exp(-integral)
        return D if np.ndim(t) else D.item()

    def z(t):
        tt = np.atleast_1d(t).astype(float)
        D = P(tt)
        z_out = np.empty_like(tt)
        pos = tt > 0
        z_out[pos] = -np.log(D[pos]) / tt[pos]
        z_out[~pos] = f_fn(0.0)
        return z_out if np.ndim(t) else z_out.item()

    return z


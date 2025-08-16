import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize

# === Black-Scholes Call Price ===
def bs_call_price(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

# === Implied Volatility Solver ===
def implied_vol(price, S, K, T, r):
    obj = lambda sigma: (bs_call_price(S, K, T, r, sigma) - price) ** 2
    res = minimize(obj, x0=0.2, bounds=[(1e-4, 5.0)])
    return res.x[0] if res.success else np.nan

# === SVI Model ===
def svi_w(k, a, b, rho, m, sigma):
    return a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sigma**2))

def svi_loss(params, k, w):
    a, b, rho, m, sigma = params
    if b <= 0 or sigma <= 0 or abs(rho) >= 1:
        return 1e10
    return np.sum((w - svi_w(k, a, b, rho, m, sigma))**2)

# === Fit SVI for One Maturity Slice ===
def fit_svi_slice(df_slice, S0, r):
    T = df_slice["T"].iloc[0]
    F = S0 * np.exp(r * T)

    df_slice["impvol"] = df_slice.apply(lambda row: implied_vol(row["mid"], S0, row["strike"], T, r), axis=1)
    df_slice["k"] = np.log(df_slice["strike"] / F)
    df_slice["w"] = df_slice["impvol"]**2 * T
    df_slice = df_slice.dropna(subset=["k", "w"])

    k_data = df_slice["k"].values
    w_data = df_slice["w"].values

    x0 = [0.1, 0.1, 0.0, 0.0, 0.1]
    bounds = [(-1, 2), (1e-6, 10), (-0.999, 0.999), (-1, 1), (1e-6, 2)]

    res = minimize(svi_loss, x0, args=(k_data, w_data), bounds=bounds)
    if res.success:
        return res.x, df_slice, k_data, w_data
    else:
        return None, df_slice, k_data, w_data

import numpy as np
from scipy.interpolate import interp1d
from .svi_fit import svi_w

# Interpolate total variance across SVI slices
def interpolate_total_variance(k, T, svi_param_dict):
    known_Ts = sorted(svi_param_dict.keys())
    
    if T <= known_Ts[0]:
        T1, T2 = known_Ts[0], known_Ts[1]
    elif T >= known_Ts[-1]:
        T1, T2 = known_Ts[-2], known_Ts[-1]
    else:
        for i in range(len(known_Ts) - 1):
            if known_Ts[i] <= T <= known_Ts[i+1]:
                T1, T2 = known_Ts[i], known_Ts[i+1]
                break

    a1, b1, rho1, m1, sigma1 = svi_param_dict[T1]
    a2, b2, rho2, m2, sigma2 = svi_param_dict[T2]

    w1 = svi_w(k, a1, b1, rho1, m1, sigma1)
    w2 = svi_w(k, a2, b2, rho2, m2, sigma2)

    # Linear interpolation in total variance
    w = (T2 - T) / (T2 - T1) * w1 + (T - T1) / (T2 - T1) * w2
    return w

# Get interpolated implied vol for any (K, T)
def svi_implied_vol(K, T, S0, r, svi_param_dict):
    F = S0 * np.exp(r * T)
    k = np.log(K / F)
    w = interpolate_total_variance(k, T, svi_param_dict)
    return np.sqrt(w / T)




def get_scaled_vol(
    K_spy: float,
    T: float,
    S0_spy: float,
    spx_spot: float,
    svi_param_dict: dict,
    r: float
) -> float:
    """
    Scale SPY strike and spot to SPX level and compute implied volatility using SVI.

    Parameters:
        K_spy (float): Strike price of the SPY option
        T (float): Time to maturity in years
        S0_spy (float): Current SPY spot price
        spx_spot (float): SPX index level on the same day
        svi_param_dict (dict): Calibrated SVI parameters
        r (float): Risk-free interest rate

    Returns:
        float: Implied volatility consistent with SPX-calibrated SVI
    """

    scaling_factor = spx_spot / S0_spy
    K_scaled = K_spy * scaling_factor
    S0_scaled = S0_spy * scaling_factor

    sigma = svi_implied_vol(
        K=K_scaled,
        T=T,
        S0=S0_scaled,
        r=r,
        svi_param_dict=svi_param_dict
    )

    return sigma

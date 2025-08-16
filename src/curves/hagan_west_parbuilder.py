import numpy as np

def reconstruct_par_curve_from_P(P_fn, tenors, freq=2, bill_conv="simple_act_365"):
    """
    For T<1 use bill convention (no coupons). For T>=1 use semiannual BEY par.
    Returns {T: y}.
    """
    m = int(freq)
    out = {}
    for T in sorted(tenors):
        PT = float(P_fn(T))
        if T < 1.0:
            if bill_conv == "simple_act_365":
                out[T] = (1.0 / PT - 1.0) / T
            elif bill_conv == "simple_act_360":
                out[T] = (1.0 / PT - 1.0) / (T * 365.0/360.0)
            elif bill_conv == "cc":
                out[T] = -np.log(PT) / T
            else:
                raise ValueError("bill_conv must be 'simple_act_365', 'simple_act_360', or 'cc'")
        else:
            n = max(1, int(np.floor(T * m)))
            coupon_times = [j/m for j in range(1, n + 1) if (j/m) < T]
            A = 0.0 if not coupon_times else float(np.sum(P_fn(np.array(coupon_times, dtype=float))))
            denom = A + PT
            out[T] = m * (1.0 - PT) / denom if denom > 0 else np.nan
    return out

def par_bond_price_from_P(P_fn, T, y_par, freq=2):
    """
    Price using P(t): for T<1 it's a bill => price = P(T).
    For T>=1 use semiannual BEY cashflows.
    """
    if T < 1.0:
        return float(P_fn(T))

    m = int(freq)
    c = y_par / m
    n = max(1, int(np.floor(T * m)))
    times = [j/m for j in range(1, n + 1) if (j/m) < T]

    price = 0.0 if not times else c * float(np.sum(P_fn(np.array(times, dtype=float))))
    price += (1.0 + c) * float(P_fn(T))
    return price


def reconstruct_with_input_bills(P_fn, par_rates, freq=2):
    """
    Copy input yields for T<1 (bills). For T>=1, compute semiannual BEY from P(t).
    Returns {T: y}.
    """
    out = {}
    m = int(freq)
    for T, y_in in par_rates.items():
        if T < 1.0:
            out[T] = float(y_in)  # copy bill yield exactly
        else:
            PT = float(P_fn(T))
            n = max(1, int(np.floor(T * m)))
            times = [j/m for j in range(1, n + 1) if (j/m) < T]
            A = 0.0 if not times else float(np.sum(P_fn(np.array(times, dtype=float))))
            denom = A + PT
            out[T] = m * (1.0 - PT) / denom if denom > 0 else np.nan
    return out


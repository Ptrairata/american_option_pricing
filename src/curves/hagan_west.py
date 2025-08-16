import numpy as np
from scipy.interpolate import interp1d

def _interp_par_yield(T_raw, y_raw, T_new, kind="linear"):
    f = interp1d(T_raw, y_raw, kind=kind, fill_value="extrapolate", assume_sorted=True)
    return f(np.asarray(T_new, float))

def bootstrap_discounts_hg(
    par_curve: dict, 
    freq: int = 2, 
    auto_densify: bool = True, 
    interp_kind: str = "linear",
    bill_conv: str = "simple_act_365"
):
    """
    Bootstrap discount factors P(T) from a Treasury par curve.
    - T < 1y  : treat as money-market 'bill' yields (simple discount).
    - T >= 1y : treat as par coupon BEY (semiannual), solve via par identity.

    Parameters
    ----------
    par_curve : {T_years: y_decimal}
    freq      : coupon frequency for BEY leg (2 = semiannual)
    auto_densify : add 0.5,1.0,1.5,... up to max T (for coupon dates)
    interp_kind  : interpolation for par yields when densifying
    bill_conv    : "simple_act_365" | "simple_act_360" | "cc"

    Returns
    -------
    discounts : {T: P(T)}
    """
    m = int(freq)

    def bill_P(y, T):
        if bill_conv == "simple_act_365":
            return 1.0 / (1.0 + y * T)
        elif bill_conv == "simple_act_360":
            return 1.0 / (1.0 + y * T * 365.0/360.0)
        elif bill_conv == "cc":  # continuous
            return np.exp(-y * T)
        else:
            raise ValueError(f"Unknown bill_conv: {bill_conv}")

    # 1) sort inputs
    T_raw = np.array(sorted(par_curve.keys()), dtype=float)
    y_raw = np.array([par_curve[t] for t in T_raw], dtype=float)
    T_max = float(T_raw.max())

    # 2) targets = originals ∪ semiannual grid (for coupon dates)
    targets = set(T_raw.tolist())
    if auto_densify:
        semi = np.arange(1.0/m, T_max + 1e-12, 1.0/m)  # 0.5,1.0,1.5,...
        targets |= set(semi.tolist())
    T_all = np.array(sorted(targets), dtype=float)

    # 3) yields on targets (interpolate where needed)
    y_all = np.empty_like(T_all)
    raw_map = dict(zip(T_raw, y_raw))
    for i, T in enumerate(T_all):
        y_all[i] = raw_map[T] if T in raw_map else _interp_par_yield(T_raw, y_raw, [T], kind=interp_kind)[0]

    # 4) bootstrap
    discounts = {}
    for T, y in zip(T_all, y_all):
        if T < 1.0:
            # money-market bill style
            discounts[float(T)] = float(bill_P(float(y), float(T)))
            continue

        # semiannual par identity for T >= 1
        c = float(y) / m                          # coupon per period
        n = int(np.floor(T * m))
        coupon_times = [j/m for j in range(1, n + 1) if (j/m) < T]  # semiannual dates strictly before T

        known_sum = 0.0
        for tj in coupon_times:
            if tj in discounts:
                Pj = discounts[tj]
            else:
                # interpolate log P if somehow missing (should be rare with auto_densify)
                Ts = np.array(sorted(discounts.keys()), float)
                Ps = np.array([discounts[x] for x in Ts], float)
                idx = np.searchsorted(Ts, tj)
                if idx == 0:      Pj = Ps[0]
                elif idx == len(Ts): Pj = Ps[-1]
                else:
                    T1,T2 = Ts[idx-1], Ts[idx]
                    P1,P2 = Ps[idx-1], Ps[idx]
                    w = (tj - T1) / (T2 - T1)
                    Pj = float(np.exp((1-w)*np.log(P1) + w*np.log(P2)))
            known_sum += Pj

        # 1 = c * sum_{t<T} P(t) + (1 + c) * P(T)
        PT = (1.0 - c * known_sum) / (1.0 + c)
        discounts[float(T)] = float(PT)

    return discounts

# -------------------------------------------------
# 2) Average forwards from bootstrapped discounts
# -------------------------------------------------
def average_forwards(discounts):
    """
    From P(T_i), compute average forward on [T_i, T_{i+1}]:
      fbar_i = - (ln P_{i+1} - ln P_i) / (T_{i+1}-T_i)
    Returns: T (knots), P, fbar (len N-1)
    """
    T = np.array(sorted(discounts.keys()), float)
    P = np.array([discounts[t] for t in T], float)
    h = np.diff(T)
    fbar = -np.diff(np.log(P)) / h
    return T, P, fbar


# --------------------------------------------------------------
# 3) Hagan–West style monotone-convex cubic Hermite forward f(t)
#    - build node forwards
#    - Hyman monotonicity filter for endpoint slopes
#    - per-interval normalization to match average forward
# --------------------------------------------------------------
def hagan_west_forward(T, fbar):
    T = np.asarray(T, float)
    fbar = np.asarray(fbar, float)
    N = len(T)
    if len(fbar) != N - 1:
        raise ValueError("len(fbar) must be len(T)-1")

    h = np.diff(T)

    # Node forwards
    fnode = np.empty(N, float)
    fnode[0] = fbar[0]
    fnode[-1] = fbar[-1]
    for i in range(1, N - 1):
        fnode[i] = (h[i-1]*fbar[i-1] + h[i]*fbar[i]) / (h[i-1] + h[i])

    # Secant slopes + Hyman limiter
    d = np.diff(fnode) / h
    m = np.zeros_like(fnode)
    m[0] = d[0]; m[-1] = d[-1]
    for i in range(1, N-1):
        d_im1, d_i = d[i-1], d[i]
        if d_im1 * d_i <= 0:
            m[i] = 0.0
        else:
            w1 = 2*h[i] + h[i-1]
            w2 = h[i] + 2*h[i-1]
            m[i] = (w1 + w2) / (w1/d_im1 + w2/d_i)

    # Build interval cubics and normalize integrals
    coefs, Aints = [], []
    for i in range(N-1):
        fi, fj = fnode[i], fnode[i+1]
        mi, mj = m[i], m[i+1]
        hi = h[i]
        invh = 1.0/hi

        a0 = fi
        a1 = (-3*fi + 3*fj - 2*mi*hi - mj*hi) * invh
        a2 = ( 3*fi - 3*fj + 2*mi*hi + mj*hi) * (invh**2)
        a3 = (-2*fi + 2*fj - mi*hi - mj*hi)    * (invh**3)

        I = a0*hi + a1*hi**2/2 + a2*hi**3/3 + a3*hi**4/4
        target_I = fbar[i]*hi
        alpha = 1.0 if I == 0 else target_I / I

        a0 *= alpha; a1 *= alpha; a2 *= alpha; a3 *= alpha
        coefs.append((a0, a1, a2, a3))
        Aints.append((0.0, a0, a1/2.0, a2/3.0, a3/4.0))

    # Convert to arrays for vectorized indexing
    coefs_arr = np.asarray(coefs)   # shape (N-1, 4)
    Aints_arr = np.asarray(Aints)   # shape (N-1, 5)

    # Cumulative integrals to knot points
    cum_int = np.zeros(N, float)
    for i in range(1, N):
        hi = h[i-1]
        _, A1, A2, A3, A4 = Aints_arr[i-1]
        cum_int[i] = cum_int[i-1] + (A1*hi + A2*hi**2 + A3*hi**3 + A4*hi**4)

    def f_fn(t):
        tt = np.atleast_1d(t).astype(float)
        out = np.empty_like(tt)

        # Clamp ends to node values
        out[tt <= T[0]] = fnode[0]
        out[tt >= T[-1]] = fnode[-1]

        mask = (tt > T[0]) & (tt < T[-1])
        if np.any(mask):
            idx = np.searchsorted(T, tt[mask], side="right") - 1
            idx = np.clip(idx, 0, N-2)
            τ = tt[mask] - T[idx]

            a0 = coefs_arr[idx, 0]
            a1 = coefs_arr[idx, 1]
            a2 = coefs_arr[idx, 2]
            a3 = coefs_arr[idx, 3]

            out[mask] = a0 + a1*τ + a2*τ**2 + a3*τ**3

        return out if np.ndim(t) else out.item()

    

    def F_int(t):
        tt = np.atleast_1d(t).astype(float)
        out = np.empty_like(tt)

        left  = tt <= T[0]
        right = tt >= T[-1]
        mid   = (~left) & (~right)

        # Left tail: linear extrapolation with fnode[0]
        if np.any(left):
            out[left] = (tt[left] - T[0]) * fnode[0]

        # Right tail: linear extrapolation with fnode[-1]
        if np.any(right):
            out[right] = cum_int[-1] + (tt[right] - T[-1]) * fnode[-1]

        # Middle: piecewise cubic with precomputed integrals
        if np.any(mid):
            x = tt[mid]
            idx = np.searchsorted(T, x, side="right") - 1
            idx = np.clip(idx, 0, N-2)
            τ = x - T[idx]

            Ai = Aints_arr[idx]         # (k,5): [0, A1, A2, A3, A4]
            base = cum_int[idx]
            out[mid] = base + (Ai[:,1]*τ + Ai[:,2]*τ**2 + Ai[:,3]*τ**3 + Ai[:,4]*τ**4)

        return out if np.ndim(t) else out.item()

    return f_fn, F_int


# -------------------------------------------------------------
# 4) Build P(t) and z(t) using the forward and its antiderivative
# -------------------------------------------------------------
def build_discount_and_zero_from_forward_hg(f_fn, F_int, T0=0.0):
    def P(t):
        tt = np.atleast_1d(t).astype(float)
        I = F_int(tt) - F_int(T0)
        D = np.exp(-I)
        return D if np.ndim(t) else D.item()

    def z(t):
        tt = np.atleast_1d(t).astype(float)
        D = P(tt)
        zz = np.empty_like(tt)
        pos = tt > 0
        zz[pos] = -np.log(D[pos]) / tt[pos]
        zz[~pos] = f_fn(0.0)
        return zz if np.ndim(t) else zz.item()

    return P, z

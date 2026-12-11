"""
Implied volatility surface.

1. For each expiry, fit Gatheral's raw SVI smile to the market's implied volatilities:
       w(k) = a + b * ( rho*(k - m) + sqrt((k - m)^2 + sigma^2) )
   where w = implied variance x time (total variance) and k = ln(K / F).
   The fit weights each quote by how tight its bid/ask spread is.
2. Between expiries, interpolate total variance linearly in time at fixed k.
3. Check the result for static arbitrage:
     - butterfly: Gatheral's g(k) >= 0 for every smile (else a negative implied density)
     - calendar: total variance must not fall as expiry lengthens.
4. From a smile, recover the market-implied probability distribution of the share price
   (Breeden-Litzenberger: density = e^{rT} * d2C/dK2) and tail probabilities.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from optionkit import models as m


# ---------------------------------------------------------------- SVI smile
def svi_w(k, a, b, rho, mu, sig):
    d = k - mu
    return a + b * (rho * d + np.sqrt(d * d + sig * sig))


def svi_g(k, a, b, rho, mu, sig):
    """Gatheral's butterfly-arbitrage function; must be >= 0 everywhere."""
    d = k - mu
    root = np.sqrt(d * d + sig * sig)
    w = a + b * (rho * d + root)
    w1 = b * (rho + d / root)
    w2 = b * sig * sig / root ** 3
    return (1 - k * w1 / (2 * w)) ** 2 - (w1 ** 2 / 4) * (1 / w + 0.25) + w2 / 2


@dataclass
class Slice:
    expiry: str
    T: float
    days: int
    F: float
    params: tuple          # (a, b, rho, m, sigma)
    rmse_vol: float        # fit error in volatility points (e.g. 0.004 = 0.4 vol pts)
    n_quotes: int
    k_min: float
    k_max: float

    def w(self, k):
        return svi_w(np.asarray(k, float), *self.params)

    def iv(self, k):
        return np.sqrt(np.maximum(self.w(k), 1e-12) / self.T)


def fit_svi(k, iv, T, weights=None):
    """Least-squares fit in volatility space with several starting points.
    Returns (params, rmse_in_vol) or (None, nan) if the fit is not usable."""
    k, iv = np.asarray(k, float), np.asarray(iv, float)
    w_mkt = iv ** 2 * T
    wts = np.ones_like(k) if weights is None else np.asarray(weights, float)
    wts = wts / wts.mean()

    def resid(p):
        a, b, rho, mu, sig = p
        w = svi_w(k, *p)
        r = (np.sqrt(np.maximum(w, 1e-12) / T) - iv) * np.sqrt(wts)
        min_w = a + b * sig * np.sqrt(1 - rho * rho)        # lowest point of the smile
        return np.append(r, 10 * max(0.0, -min_w) / T)     # penalty: variance below zero

    slope = max((w_mkt.max() - w_mkt.min()) / max(np.ptp(k), 0.05), 1e-3)
    # m (the smile's turning point) is kept near the quoted strikes so the wings
    # beyond the data stay well behaved
    lo = [-w_mkt.max(), 1e-5, -0.999, k.min() - 0.1, 1e-3]
    hi = [w_mkt.max() * 2, 10.0, 0.999, k.max() + 0.1, 1.5]
    best = None
    for rho0 in (-0.7, -0.3, 0.1):
        for sig0 in (0.05, 0.2, 0.5):
            for mu0 in (0.0, float(k[np.argmin(iv)])):
                x0 = np.clip([w_mkt.min() * 0.8, slope, rho0, mu0, sig0], lo, hi)
                try:
                    res = least_squares(resid, x0, bounds=(lo, hi), method="trf", max_nfev=2000)
                except ValueError:
                    continue
                if best is None or res.cost < best.cost:
                    best = res
    if best is None:
        return None, np.nan
    fitted = np.sqrt(np.maximum(svi_w(k, *best.x), 1e-12) / T)
    return tuple(best.x), float(np.sqrt(np.mean((fitted - iv) ** 2)))


# ---------------------------------------------------------------- surface
class Surface:
    def __init__(self, slices):
        self.slices = sorted(slices, key=lambda s: s.T)
        self.Ts = np.array([s.T for s in self.slices])

    def w(self, k, T):
        """Total variance at log-moneyness k and maturity T (linear in T between slices)."""
        s = self.slices
        if T <= self.Ts[0]:
            return s[0].w(k) * T / self.Ts[0]
        if T >= self.Ts[-1]:
            return s[-1].w(k) * T / self.Ts[-1]
        j = np.searchsorted(self.Ts, T)
        t0, t1 = self.Ts[j - 1], self.Ts[j]
        x = (T - t0) / (t1 - t0)
        return (1 - x) * s[j - 1].w(k) + x * s[j].w(k)

    def iv(self, k, T):
        return np.sqrt(np.maximum(self.w(k, T), 1e-12) / T)

    def arbitrage_report(self, k_grid=None):
        k_grid = np.linspace(-0.6, 0.4, 201) if k_grid is None else k_grid
        butterfly = {s.expiry: float(np.min(svi_g(k_grid, *s.params))) for s in self.slices}
        calendar = []
        for s0, s1 in zip(self.slices, self.slices[1:]):
            gap = s1.w(k_grid) - s0.w(k_grid)
            calendar.append((s0.expiry, s1.expiry, float(gap.min())))
        return butterfly, calendar


def build_surface(chain, min_quotes=6):
    """Fit one SVI smile per expiry from out-of-the-money quotes."""
    slices, fits = [], []
    for exp, c in chain[chain.otm].groupby("expiry"):
        c = c.sort_values("k")
        if len(c) < min_quotes:
            print(f"  ! {exp}: only {len(c)} usable quotes, left out of the surface")
            continue
        T = float(c["T"].iloc[0])
        spread_vol = (c.iv_ask - c.iv_bid).clip(lower=0.005).fillna(0.02)
        params, rmse = fit_svi(c.k, c.iv, T, weights=1 / spread_vol ** 2)
        if params is None or not np.isfinite(rmse) or rmse > 0.05:
            print(f"  ! {exp}: SVI fit failed (rmse {rmse:.3f}), left out of the surface")
            continue
        s = Slice(exp, T, int(c.days.iloc[0]), float(c.F.iloc[0]), params, rmse, len(c),
                  float(c.k.min()), float(c.k.max()))
        slices.append(s)
        fits.append({"expiry": exp, "days": s.days, "quotes": len(c), "rmse_vol_pts": rmse * 100,
                     "a": params[0], "b": params[1], "rho": params[2], "m": params[3], "sigma": params[4],
                     "atm_iv": float(s.iv(0.0)),
                     "skew_90_110_vol_pts": float(s.iv(np.log(0.9)) - s.iv(np.log(1.1))) * 100})
    return (Surface(slices) if slices else None), fits


# ---------------------------------------------------------------- implied distribution
def implied_density(sl, S, r, q, n=3000, k_lo=-1.6, k_hi=1.0):
    """Market-implied density of the share price at expiry (Breeden-Litzenberger)."""
    K = sl.F * np.exp(np.linspace(k_lo, k_hi, n))
    vol = sl.iv(np.log(K / sl.F))
    C = m.bs_price(S, K, sl.T, r, q, vol, "call")
    dens = np.exp(r * sl.T) * np.gradient(np.gradient(C, K), K)
    return K, np.clip(dens, 0, None)


def prob_below(sl, S, r, q, K, h=1e-3):
    """P(S_T < K) implied by the smile: e^{rT} * dPut/dK (includes the skew effect)."""
    Ks = np.array([K * (1 - h), K * (1 + h)])
    P = m.bs_price(S, Ks, sl.T, r, q, sl.iv(np.log(Ks / sl.F)), "put")
    return float(np.exp(r * sl.T) * (P[1] - P[0]) / (Ks[1] - Ks[0]))


def lognormal_prob_below(F, T, sigma, K):
    return float(norm.cdf((np.log(K / F) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))))

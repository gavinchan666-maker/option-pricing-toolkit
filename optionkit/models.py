"""
Pricing models: Black-Scholes (with dividend yield), implied volatility,
Monte Carlo (European, with antithetic variates and a standard error),
Longstaff-Schwartz Monte Carlo for American puts, and the Greeks.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

SECONDS_PER_YEAR = 365.0 * 24 * 3600


# ======================================================================
# Black-Scholes (Merton) with continuous dividend yield q
# ======================================================================
def _d1_d2(S, K, T, r, q, sigma):
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
    return d1, d1 - sigma * sqrtT


def bs_price(S, K, T, r, q, sigma, kind="call"):
    """European option price. Works on scalars or numpy arrays."""
    S, K, T, sigma = map(np.asarray, (S, K, T, sigma))
    d1, d2 = _d1_d2(S, K, T, r, q, sigma)
    if kind == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_greeks(S, K, T, r, q, sigma, kind="call"):
    """Analytic Greeks. Theta is per calendar day, vega per 1 volatility point."""
    d1, d2 = _d1_d2(S, K, T, r, q, sigma)
    pdf = norm.pdf(d1)
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    gamma = disc_q * pdf / (S * sigma * np.sqrt(T))
    vega = S * disc_q * pdf * np.sqrt(T) / 100
    common = -S * disc_q * pdf * sigma / (2 * np.sqrt(T))
    if kind == "call":
        delta = disc_q * norm.cdf(d1)
        theta = common - r * K * disc_r * norm.cdf(d2) + q * S * disc_q * norm.cdf(d1)
    else:
        delta = -disc_q * norm.cdf(-d1)
        theta = common + r * K * disc_r * norm.cdf(-d2) - q * S * disc_q * norm.cdf(-d1)
    return {"delta": delta, "gamma": gamma, "theta": theta / 365, "vega": vega}


# ======================================================================
# Implied volatility
# ======================================================================
def implied_vol(price, S, K, T, r, q, kind="call", lo=1e-4, hi=5.0):
    """
    Volatility that makes Black-Scholes match `price`.
    Newton-Raphson first (fast, uses analytic vega), Brent's method as a
    fallback (always converges if a solution exists). Returns NaN when the
    price is outside the no-arbitrage range, so bad quotes can't crash a run.
    """
    if not np.isfinite(price) or price <= 0 or T <= 0:
        return np.nan
    disc_S, disc_K = S * np.exp(-q * T), K * np.exp(-r * T)
    lower = max(disc_S - disc_K, 0) if kind == "call" else max(disc_K - disc_S, 0)
    upper = disc_S if kind == "call" else disc_K
    if not (lower < price < upper):
        return np.nan

    sigma = 0.3
    for _ in range(50):
        diff = bs_price(S, K, T, r, q, sigma, kind) - price
        if abs(diff) < 1e-8:
            return float(sigma)
        vega = bs_greeks(S, K, T, r, q, sigma, kind)["vega"] * 100
        if vega < 1e-8:
            break                      # flat region: Newton would jump wildly
        sigma -= diff / vega
        if not (lo < sigma < hi):
            break                      # left the sensible range: use Brent
    try:
        f = lambda s: bs_price(S, K, T, r, q, s, kind) - price
        return float(brentq(f, lo, hi, xtol=1e-10))
    except ValueError:
        return np.nan


# ======================================================================
# Monte Carlo
# ======================================================================
def terminal_prices(S, T, r, q, sigma, n, rng):
    """Risk-neutral GBM terminal prices with antithetic pairs.
    Returns an array of shape (n_pairs, 2): column 0 uses Z, column 1 uses -Z."""
    z = rng.standard_normal(n // 2)
    z = np.stack([z, -z], axis=1)
    return S * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)

def mc_price(ST_pairs, K, T, r, kind="call"):
    """Price and standard error from antithetic terminal prices.
    Averaging each +Z/-Z pair first gives an honest standard error."""
    payoff = np.maximum(ST_pairs - K, 0) if kind == "call" else np.maximum(K - ST_pairs, 0)
    pair_means = np.exp(-r * T) * payoff.mean(axis=1)
    return pair_means.mean(), pair_means.std(ddof=1) / np.sqrt(len(pair_means))


def mc_european(S, K, T, r, q, sigma, kind="call", n=200_000, rng=None):
    rng = rng or np.random.default_rng()
    return mc_price(terminal_prices(S, T, r, q, sigma, n, rng), K, T, r, kind)


def simulate_paths(S, T, r, q, sigma, n_paths, n_steps, rng):
    """Full GBM paths, shape (n_paths, n_steps + 1)."""
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    log_steps = (r - q - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_steps, axis=1)], axis=1)
    return S * np.exp(log_paths)


def mc_greeks(S, K, T, r, q, sigma, kind="call", n=400_000, seed=0):
    """Greeks by 'bump and revalue' Monte Carlo. Each bumped price reuses the
    same random numbers (common random numbers), which cancels most noise."""
    def price(S_=S, T_=T, sig=sigma):
        rng = np.random.default_rng(seed)           # same Z every call
        return mc_european(S_, K, T_, r, q, sig, kind, n, rng)[0]
    hS, hV, hT = 0.01 * S, 0.01, 1 / 365
    up, mid, down = price(S_=S + hS), price(), price(S_=S - hS)
    return {
        "delta": (up - down) / (2 * hS),
        "gamma": (up - 2 * mid + down) / hS ** 2,
        "theta": price(T_=T - hT) - mid,                         # per day
        "vega": (price(sig=sigma + hV) - price(sig=sigma - hV)) / 2,  # per vol pt
    }


def lsm_american_put(S, K, T, r, q, sigma, n_paths=100_000, n_steps=50, rng=None):
    """
    Longstaff-Schwartz (2001) least-squares Monte Carlo for an American put.
    At each exercise date, regress the discounted value of continuing on
    (1, x, x^2, x^3) with x = S/K, for in-the-money paths only, and exercise
    where the payoff beats that estimate. Returns (price, standard error).
    """
    rng = rng or np.random.default_rng()
    half = n_paths // 2
    dt = T / n_steps
    z = rng.standard_normal((half, n_steps))
    z = np.concatenate([z, -z])                                 # antithetic
    log_steps = (r - q - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    paths = S * np.exp(np.cumsum(log_steps, axis=1))            # t = dt ... T

    cash = np.maximum(K - paths[:, -1], 0)                      # value at expiry
    disc = np.exp(-r * dt)
    for t in range(n_steps - 2, -1, -1):
        cash *= disc
        St = paths[:, t]
        exercise = np.maximum(K - St, 0)
        itm = exercise > 0
        if itm.sum() > 3:
            x = St[itm] / K
            X = np.column_stack([np.ones_like(x), x, x * x, x ** 3])
            coef, *_ = np.linalg.lstsq(X, cash[itm], rcond=None)
            continuation = X @ coef
            ex_now = exercise[itm] > continuation
            idx = np.where(itm)[0][ex_now]
            cash[idx] = exercise[idx]
    cash *= disc                                                # back to t = 0
    value = max(cash.mean(), max(K - S, 0))                     # or exercise today
    pair_means = 0.5 * (cash[:half] + cash[half:])
    return value, pair_means.std(ddof=1) / np.sqrt(half)


# ======================================================================
# Helpers
# ======================================================================
def historical_vol(close, window):
    """Annualised volatility of daily log returns over the last `window` days."""
    log_ret = np.log(close / close.shift(1)).dropna()
    return float(log_ret.tail(window).std(ddof=1) * np.sqrt(252))


def forward(S, T, r, q):
    return S * np.exp((r - q) * T)

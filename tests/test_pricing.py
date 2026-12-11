"""
Tests for the pricing models: Black-Scholes, implied volatility, Monte Carlo,
Longstaff-Schwartz and the Greeks. No internet needed.

    python -m pytest            (from the repository root)
"""
import numpy as np

from optionkit import models as m

S, K, T, r, q, sig = 100.0, 105.0, 1.0, 0.05, 0.0, 0.20


def test_black_scholes_reference_value():
    # Call with S=100, K=105, T=1, r=5%, vol=20% is worth $8.0214
    assert abs(m.bs_price(S, K, T, r, q, sig, "call") - 8.0214) < 1e-4


def test_put_call_parity_with_dividends():
    qq = 0.03
    c = m.bs_price(S, K, T, r, qq, sig, "call")
    p = m.bs_price(S, K, T, r, qq, sig, "put")
    assert abs((c - p) - (S * np.exp(-qq * T) - K * np.exp(-r * T))) < 1e-10


def test_implied_vol_round_trip():
    for kind in ("call", "put"):
        for vol in (0.08, 0.25, 0.9):
            price = m.bs_price(S, K, T, r, 0.01, vol, kind)
            assert abs(m.implied_vol(price, S, K, T, r, 0.01, kind) - vol) < 1e-6
    # A $9.50 call on the same inputs implies 23.73% volatility
    assert abs(m.implied_vol(9.50, S, K, T, r, q, "call") - 0.2373) < 1e-4
    # Prices outside the no-arbitrage range give NaN instead of crashing
    assert np.isnan(m.implied_vol(0.0, S, K, T, r, q))
    assert np.isnan(m.implied_vol(150.0, S, K, T, r, q))


def test_monte_carlo_within_three_standard_errors():
    rng = np.random.default_rng(1)
    for kind in ("call", "put"):
        price, se = m.mc_european(S, K, T, r, q, sig, kind, 400_000, rng)
        assert abs(price - m.bs_price(S, K, T, r, q, sig, kind)) < 3 * se


def test_lsm_matches_longstaff_schwartz_paper():
    # Longstaff & Schwartz (2001), Table 1: S=36, K=40, r=6%, sigma=20%, T=1
    # finite-difference American put = 4.478
    price, se = m.lsm_american_put(36, 40, 1, 0.06, 0, 0.2, 200_000, 50,
                                   np.random.default_rng(7))
    assert abs(price - 4.478) < 0.02, price
    euro = m.bs_price(36, 40, 1, 0.06, 0, 0.2, "put")
    assert price > euro            # early-exercise right is worth something


def test_mc_greeks_close_to_analytic():
    a = m.bs_greeks(S, K, 0.5, r, q, sig, "call")
    g = m.mc_greeks(S, K, 0.5, r, q, sig, "call")
    assert abs(g["delta"] - a["delta"]) < 0.01
    assert abs(g["gamma"] - a["gamma"]) < 0.003
    assert abs(g["vega"] - a["vega"]) < 0.01
    assert abs(g["theta"] - a["theta"]) < 0.005

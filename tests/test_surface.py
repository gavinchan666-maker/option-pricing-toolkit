"""
Tests for the volatility surface: SVI fitting, implied densities and tail
probabilities. No internet needed.

    python -m pytest            (from the repository root)
"""
import numpy as np

from optionkit import surface as sf

def test_svi_fit_recovers_a_known_smile():
    T, true = 0.4, (0.02, 0.12, -0.6, 0.02, 0.15)
    k = np.linspace(-0.5, 0.35, 25)
    iv = np.sqrt(sf.svi_w(k, *true) / T)
    params, rmse = sf.fit_svi(k, iv, T)
    assert rmse < 1e-4
    assert np.max(np.abs(np.sqrt(sf.svi_w(k, *params) / T) - iv)) < 5e-4


def test_implied_density_flat_smile_is_lognormal():
    # A flat smile (b ~ 0) must give back the lognormal distribution
    T, vol, S_, r_ = 0.5, 0.3, 100.0, 0.04
    F = S_ * np.exp(r_ * T)
    sl = sf.Slice("x", T, 182, F, (vol ** 2 * T, 1e-9, 0.0, 0.0, 0.1), 0.0, 10, -1, 1)
    K, dens = sf.implied_density(sl, S_, r_, 0.0)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    assert abs(trapz(dens, K) - 1) < 0.01
    for level in (0.8, 1.0, 1.2):
        p_mkt = sf.prob_below(sl, S_, r_, 0.0, level * F)
        assert abs(p_mkt - sf.lognormal_prob_below(F, T, vol, level * F)) < 1e-3


def test_skewed_smile_has_fatter_left_tail():
    T, S_, r_ = 0.5, 100.0, 0.04
    F = S_ * np.exp(r_ * T)
    sl = sf.Slice("x", T, 182, F, (0.03, 0.15, -0.7, 0.0, 0.2), 0.0, 10, -1, 1)
    atm = float(sl.iv(0.0))
    assert sf.prob_below(sl, S_, r_, 0.0, 0.6 * F) > 2 * sf.lognormal_prob_below(F, T, atm, 0.6 * F)
    assert min(sf.svi_g(np.linspace(-0.6, 0.4, 101), *sl.params)) >= 0   # no butterfly arbitrage

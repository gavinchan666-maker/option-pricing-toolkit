"""
Make a SYNTHETIC snapshot so the whole pipeline can run without internet.

    python run_all.py --demo

Prices come from a made-up volatility surface plus noise, not from any market.
Charts drawn from this snapshot go to examples/ and are labelled as synthetic.
"""
import json
import os

import numpy as np
import pandas as pd

from optionkit import config as cfg
from optionkit import data
from optionkit import models as m
from optionkit import surface as sf


def main(seed=11):
    rng = np.random.default_rng(seed)
    now = pd.Timestamp.now(tz="UTC").floor("min")
    S, r, q = 286.40, 0.038, 0.011
    out = os.path.join(cfg.DATA_DIR, "demo_" + now.tz_convert(cfg.DISPLAY_TZ).strftime("%Y-%m-%d_%H%M"))
    os.makedirs(out, exist_ok=True)

    # Expiries: weeklies for three months, then monthly third Fridays
    fridays = pd.date_range(now.normalize().tz_localize(None), periods=110, freq="W-FRI")
    avail = [d.strftime("%Y-%m-%d") for d in fridays
             if d < now.tz_localize(None) + pd.Timedelta(days=90) or 15 <= d.day <= 21]
    rows = []
    for e in data.pick_expiries(avail, now):
        T = ((pd.Timestamp(e).tz_localize("America/New_York") + pd.Timedelta(hours=16)) - now
             ).total_seconds() / m.SECONDS_PER_YEAR
        F = S * np.exp((r - q) * T)
        atm = 0.36 + 0.07 * np.exp(-T / 0.25)                 # falling term structure
        b, rho, mu, sig = 0.09 * np.sqrt(T) + 0.02, -0.55, 0.03, 0.12 + 0.1 * T
        a = atm ** 2 * T - b * (rho * (0 - mu) + np.hypot(mu, sig))
        step = 5.0 if T < 0.6 else 10.0
        for K in np.arange(round(0.5 * S / step) * step, 1.6 * S, step):
            k = np.log(K / F)
            vol = float(np.sqrt(sf.svi_w(k, a, b, rho, mu, sig) / T)) + rng.normal(0, 0.003)
            for kind in ("call", "put"):
                p = float(m.bs_price(S, K, T, r, q, vol, kind))
                vega = float(m.bs_greeks(S, K, T, r, q, vol, kind)["vega"]) * 100
                half = max(0.025, 0.004 * vega * (1 + 2 * abs(k)), 0.01 * p)
                rows.append(dict(expiry=e, type=kind, strike=K,
                                 bid=0.0 if p < 0.05 else round(max(p - half, 0), 2),
                                 ask=round(p + half, 2),
                                 lastPrice=round(p * (1 + rng.normal(0, 0.02)), 2),
                                 lastTradeDate=(now - pd.Timedelta(hours=rng.uniform(1, 30))).isoformat(),
                                 volume=100, openInterest=1000, impliedVolatility=vol,
                                 contractSymbol=f"DEMO{e}{kind[0]}{K:g}"))
    pd.DataFrame(rows).to_csv(os.path.join(out, "options.csv"), index=False)

    days = pd.bdate_range(end=now.tz_localize(None).normalize(), periods=252 * cfg.HISTORY_YEARS)
    vol_path = 0.38 + 0.12 * np.sin(np.linspace(0, 9, len(days))) ** 2
    px = np.exp(np.cumsum(rng.normal(0.0008, vol_path / np.sqrt(252))))
    pd.DataFrame({"close": px / px[-1] * S}, index=pd.Index(days, name="Date")).to_csv(
        os.path.join(out, "stock_history.csv"))
    n = len(days)
    fx = np.interp(np.arange(n), [0, n * 0.4, n * 0.6, n * 0.8, n - 1], [4.18, 4.72, 4.47, 4.06, 4.12])
    pd.DataFrame({"close": fx * np.exp(rng.normal(0, 0.002, n))}, index=pd.Index(days, name="Date")).to_csv(
        os.path.join(out, "fx_history.csv"))

    months = pd.date_range(end=now.tz_localize(None) - pd.DateOffset(months=3), periods=12 * 8, freq="MS")
    trade = []
    for i, d in enumerate(months):
        boom = 1 + 0.35 * np.clip((i - (len(months) - 24)) / 12, 0, 1)   # export boom in the last 2 years
        total = 1.0e11 * (1.005 ** i) * (1 + rng.normal(0, 0.04)) * (1 + 0.6 * (boom - 1))
        for sec in [str(x) for x in range(10)] + ["overall"]:
            share = {"7": 0.55 * boom / (1 + 0.6 * (boom - 1)), "overall": 1.0}.get(sec, 0.05)
            trade.append(dict(date=d.date(), section=sec, exports=total * share, imports=total * share * 0.85))
    pd.DataFrame(trade).to_csv(os.path.join(out, "trade_sitc.csv"), index=False)

    meta = {"ticker": cfg.TICKER, "company": cfg.COMPANY, "snapshot_utc": now.isoformat(), "spot": S,
            "rate": r, "rate_source": "synthetic", "dividend_yield": q, "synthetic": True,
            "created_with": "optionkit/demo.py"}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Synthetic demo snapshot saved to {out}/")
    return out


if __name__ == "__main__":
    main()

"""
Step 1: download everything and save it as a dated snapshot.

    python -m optionkit.data

Creates data/<date_time>/ with:
    meta.json          spot price, risk-free rate, dividend yield, timestamps
    options.csv        calls and puts for the selected expiries
    stock_history.csv  daily closing prices
    fx_history.csv     USD/MYR daily closes
    trade_sitc.csv     Malaysia's monthly exports by SITC section (OpenDOSM)

Every analysis reads from a snapshot, so results are reproducible: rerunning
the charts next week gives the same numbers, with time-to-expiry measured from
the moment the data was downloaded (not from "today").
"""
import json
import os

import numpy as np
import pandas as pd
import yfinance as yf

from optionkit import config as cfg


def pick_expiries(available, now_utc):
    """For each target in SURFACE_TARGET_DAYS, take the nearest monthly (third-Friday)
    expiry inside the MIN_DAYS..MAX_DAYS window; monthlies trade the most. Weeklies are
    used only if there are no monthlies at all."""
    rows = []
    for s in available:
        d = pd.Timestamp(s)
        days = (d.tz_localize("America/New_York") + pd.Timedelta(hours=16) - now_utc).days
        if cfg.MIN_DAYS <= days <= cfg.MAX_DAYS:
            monthly = d.weekday() == 4 and 15 <= d.day <= 21
            rows.append((s, days, monthly))
    if not rows:
        raise RuntimeError(
            f"No expiries between {cfg.MIN_DAYS} and {cfg.MAX_DAYS} days. "
            f"Available: {list(available)[:10]}... Widen MIN_DAYS/MAX_DAYS in config.py.")
    df = pd.DataFrame(rows, columns=["expiry", "days", "monthly"])
    pool = df[df.monthly] if df.monthly.any() else df
    picked = {pool.iloc[(pool.days - t).abs().argmin()].expiry for t in cfg.SURFACE_TARGET_DAYS}
    return sorted(picked)


def get_options(tk, spot, now_utc):
    expiries = pick_expiries(tk.options, now_utc)
    frames = []
    lo, hi = cfg.MONEYNESS_RANGE
    for exp in expiries:
        chain = tk.option_chain(exp)
        n = 0
        for kind, df in (("call", chain.calls), ("put", chain.puts)):
            if df is None or df.empty:
                continue
            df = df[(df.strike >= lo * spot) & (df.strike <= hi * spot)].copy()
            df["expiry"], df["type"] = exp, kind
            frames.append(df)
            n += len(df)
        print(f"  options {exp}: {n} contracts")
    if not frames:
        raise RuntimeError(f"Yahoo returned no option prices for {cfg.TICKER}.")
    cols = ["expiry", "type", "strike", "bid", "ask", "lastPrice", "lastTradeDate",
            "volume", "openInterest", "impliedVolatility", "contractSymbol"]
    return pd.concat(frames)[cols]


def get_rate():
    """3-month T-bill yield from ^IRX, converted to a continuously compounded rate."""
    try:
        y = yf.Ticker(cfg.RATE_TICKER).history(period="10d")["Close"].dropna().iloc[-1] / 100
        if 0 <= y < 0.20:
            return float(np.log1p(y)), f"{cfg.RATE_TICKER} ({y:.2%})"
    except Exception as e:                         # noqa: BLE001 - report and fall back
        print(f"  ! risk-free rate download failed ({e})")
    print(f"  ! using FALLBACK_RATE = {cfg.FALLBACK_RATE:.2%} from config.py")
    return cfg.FALLBACK_RATE, "FALLBACK_RATE in config.py"


def get_dividend_yield(tk, spot):
    """Trailing 12-month dividends / price. Computed from the dividend history
    rather than Yahoo's 'dividendYield' field, whose units have changed over time."""
    try:
        div = tk.dividends
        if div is None or div.empty:
            return 0.0
        cutoff = div.index.max() - pd.Timedelta(days=365)
        recent = div[div.index > cutoff]
        if div.index.max() < pd.Timestamp.now(tz=div.index.tz) - pd.Timedelta(days=200):
            return 0.0                             # no dividend paid recently
        return float(recent.sum() / spot)
    except Exception as e:                         # noqa: BLE001
        print(f"  ! dividend download failed ({e}); assuming 0")
        return 0.0


def get_dosm_trade():
    for url in cfg.DOSM_TRADE_URLS:
        try:
            df = pd.read_parquet(url) if url.endswith(".parquet") else pd.read_csv(url)
            df["date"] = pd.to_datetime(df["date"])
            df["section"] = df["section"].astype(str)
            return df[["date", "section", "exports", "imports"]]
        except Exception as e:                     # noqa: BLE001 - try the next format
            print(f"  ! {url} failed ({type(e).__name__}: {e})")
    return None


def close_history(symbol, years):
    h = yf.Ticker(symbol).history(period=f"{years}y", auto_adjust=True)["Close"].dropna()
    h.index = h.index.tz_localize(None).normalize()
    return h.rename("close").to_frame()


def main():
    now_utc = pd.Timestamp.now(tz="UTC")
    stamp = now_utc.tz_convert(cfg.DISPLAY_TZ).strftime("%Y-%m-%d_%H%M")
    out = os.path.join(cfg.DATA_DIR, stamp)
    os.makedirs(out, exist_ok=True)
    print(f"Saving snapshot to {out}/")

    tk = yf.Ticker(cfg.TICKER)
    hist = close_history(cfg.TICKER, cfg.HISTORY_YEARS)
    spot = float(tk.history(period="5d")["Close"].dropna().iloc[-1])
    print(f"  {cfg.TICKER} spot: {spot:.2f}")
    hist.to_csv(os.path.join(out, "stock_history.csv"))

    options = get_options(tk, spot, now_utc)
    options.to_csv(os.path.join(out, "options.csv"), index=False)

    rate, rate_src = get_rate()
    q = get_dividend_yield(tk, spot)
    print(f"  risk-free rate: {rate:.2%} ({rate_src}); dividend yield: {q:.2%}")

    try:
        close_history(cfg.FX_TICKER, cfg.HISTORY_YEARS).to_csv(os.path.join(out, "fx_history.csv"))
        print("  USD/MYR history saved")
    except Exception as e:                         # noqa: BLE001
        print(f"  ! USD/MYR download failed ({e})")

    trade = get_dosm_trade()
    if trade is not None:
        trade.to_csv(os.path.join(out, "trade_sitc.csv"), index=False)
        print(f"  DOSM trade data saved (latest month: {trade.date.max():%b %Y})")

    meta = {
        "ticker": cfg.TICKER, "company": cfg.COMPANY,
        "snapshot_utc": now_utc.isoformat(), "spot": spot,
        "rate": rate, "rate_source": rate_src, "dividend_yield": q,
        "created_with": "optionkit/data.py",
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("Done.")
    return out


if __name__ == "__main__":
    main()

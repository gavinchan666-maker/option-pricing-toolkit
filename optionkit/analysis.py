"""
Step 2: Monte Carlo and volatility-surface analysis of the company's real option prices.

    python -m optionkit.analysis                     # newest snapshot in data/
    python -m optionkit.analysis data/2026-12-10_2215

Charts (output/):
    01_volatility_surface_3d.png   SVI-fitted implied volatility surface with market quotes
    02_smile_fits.png              the fitted smile for every expiry, with bid/ask ranges
    03_implied_vs_lognormal.png    market-implied price distribution vs flat-vol Monte Carlo
    04_market_vs_monte_carlo.png   every option priced by Monte Carlo vs the market, with error bands
    05_monte_carlo_simulation.png  simulated paths and price convergence with confidence band
    06_volatility_cone.png         implied volatility vs the historical range of realised volatility
Tables (output/tables/) and a plain-language output/summary.md.
"""
import glob
import json
import math
import os
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from optionkit import config as cfg
from optionkit import models as m
from optionkit import style as st
from optionkit import surface as sf

DISCLAIMER = "Educational analysis, not investment advice."


# ---------------------------------------------------------------- loading
def is_synthetic(path):
    with open(os.path.join(path, "meta.json")) as f:
        return bool(json.load(f).get("synthetic"))


def latest_snapshot():
    """Newest real snapshot in data/ (demo snapshots are skipped)."""
    snaps = sorted(d for d in glob.glob(os.path.join(cfg.DATA_DIR, "*"))
                   if os.path.exists(os.path.join(d, "meta.json")) and not is_synthetic(d))
    if not snaps:
        sys.exit("No snapshot found. Run `python run_all.py` first.")
    return snaps[-1]


def output_dir(path):
    """Real runs write to output/, demo runs to examples/."""
    if is_synthetic(path):
        st.set_demo(True)
        return cfg.DEMO_OUTPUT_DIR
    st.set_demo(False)
    return cfg.OUTPUT_DIR


def load_snapshot(path):
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    meta["snapshot"] = pd.Timestamp(meta["snapshot_utc"])
    opts = pd.read_csv(os.path.join(path, "options.csv"))
    hist = pd.read_csv(os.path.join(path, "stock_history.csv"), index_col=0, parse_dates=True)["close"]
    return meta, opts, hist


def ordinal(p):
    """0.36 -> '36th'."""
    n = int(round(p * 100))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def nice(date):
    """'2027-02-19' -> '19 Feb 2027'."""
    d = pd.Timestamp(date)
    return f"{d.day} {d:%b %Y}"


# ---------------------------------------------------------------- cleaning
def choose_prices(opts, snapshot):
    """Mid-price when bid/ask quotes exist (US market open), otherwise recent last trades."""
    two_sided = (opts.bid > 0) & (opts.ask > 0) & (opts.ask >= opts.bid)
    source = cfg.PRICE_SOURCE
    if source == "auto":
        source = "mid" if two_sided.mean() >= 0.5 else "last"
    if source == "mid":
        opts = opts[two_sided].copy()
        opts["price"] = (opts.bid + opts.ask) / 2
        note = "bid/ask mid-prices"
    else:
        last_trade = pd.to_datetime(opts.lastTradeDate, utc=True, errors="coerce")
        opts = opts[last_trade > snapshot - pd.Timedelta(days=5)].copy()
        opts["price"] = opts.lastPrice
        opts["bid"] = opts["ask"] = np.nan
        note = "last-trade prices, US market closed"
        print("  ! Few live bid/ask quotes: using last-trade prices. For cleaner results, "
              "run the download while the US market is open (22:30-05:00 MYT in winter).")
    return opts[opts.price >= cfg.MIN_OPTION_PRICE], note


def prepare(meta, opts):
    S, r, q, snap = meta["spot"], meta["rate"], meta["dividend_yield"], meta["snapshot"]
    opts, note = choose_prices(opts, snap)
    exp_ts = (pd.to_datetime(opts.expiry).dt.tz_localize("America/New_York")
              + pd.Timedelta(hours=16)).dt.tz_convert("UTC")
    opts["T"] = (exp_ts - snap).dt.total_seconds() / m.SECONDS_PER_YEAR
    opts["days"] = (exp_ts - snap).dt.days
    opts["F"] = m.forward(S, opts["T"], r, q)
    opts["k"] = np.log(opts.strike / opts.F)                     # log-moneyness

    def ivs(prices):
        return [m.implied_vol(p, S, K, T, r, q, t) if np.isfinite(p) and p > 0 else np.nan
                for p, K, T, t in zip(prices, opts.strike, opts["T"], opts.type)]
    opts["iv"] = ivs(opts.price)
    opts["iv_bid"] = ivs(opts.bid)
    opts["iv_ask"] = ivs(opts.ask)
    opts = opts.dropna(subset=["iv"]).copy()
    spread = opts.ask - opts.bid
    opts["quality"] = (spread.isna() | (spread <= cfg.MAX_REL_SPREAD * opts.price)
                       | (spread <= cfg.MAX_ABS_SPREAD))
    # Out-of-the-money options carry the cleanest volatility information:
    # puts below the forward price, calls above it.
    opts["otm"] = ((opts.type == "put") & (opts.k < 0)) | ((opts.type == "call") & (opts.k >= 0))
    return opts, note


# ---------------------------------------------------------------- chart 01: 3D surface
def chart_surface(surf, chain, out, footer, fits):
    sl = surf.slices
    Ts = np.array([s.T for s in sl])
    kmins, kmaxs = np.array([s.k_min for s in sl]), np.array([s.k_max for s in sl])
    m_lo, m_hi = np.log(cfg.SURFACE_MONEYNESS[0]), np.log(cfg.SURFACE_MONEYNESS[1])
    kg = np.linspace(max(kmins.min(), m_lo), min(kmaxs.max(), m_hi), 110)
    Tg = np.linspace(Ts[0], Ts[-1], 110)
    Z = np.vstack([surf.iv(kg, T) for T in Tg]) * 100
    # Only draw the surface where there are quotes: the strike range covered by the
    # expiries either side of each point (no extrapolation into empty regions)
    lo_T, hi_T = np.interp(Tg, Ts, kmins) - 0.02, np.interp(Tg, Ts, kmaxs) + 0.02
    Z[(kg[None, :] < lo_T[:, None]) | (kg[None, :] > hi_T[:, None])] = np.nan
    X, Y = np.meshgrid(np.exp(kg) * 100, Tg * 365)

    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_subplot(111, projection="3d")
    s3 = ax.plot_surface(X, Y, Z, cmap=st.BLUES, rcount=110, ccount=110, linewidth=0,
                         antialiased=True, alpha=0.9, vmin=np.nanmin(Z), vmax=np.nanmax(Z))
    pts = chain[chain.otm & chain.quality & chain.expiry.isin([s.expiry for s in sl])
                & chain.k.between(kg[0], kg[-1])]
    ax.scatter(pts.strike / pts.F * 100, pts.days, pts.iv * 100, s=7, color=st.INK, depthshade=False)
    for s in sl:                                             # fitted smile at each expiry
        kk = np.linspace(max(s.k_min, kg[0]), min(s.k_max, kg[-1]), 80)
        ax.plot(np.exp(kk) * 100, np.full_like(kk, s.days), s.iv(kk) * 100, color=st.ORANGE, lw=1.5)
    ax.view_init(elev=26, azim=-55)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 1))
        axis._axinfo["grid"]["color"] = st.GRID              # noqa: SLF001 - no public setter
    ax.set_xlabel("Strike / forward price (%)", labelpad=10)
    ax.set_ylabel("Days to expiry", labelpad=10)
    ax.set_zlabel("Implied volatility (%)", labelpad=8)
    ax.set_box_aspect((1.25, 1.25, 0.75))
    cb = fig.colorbar(s3, ax=ax, shrink=0.45, pad=0.1, aspect=16)
    cb.outline.set_visible(False)
    handles = [Line2D([], [], color=st.INK, marker="o", ls="", ms=4, label="Market quotes (mid)"),
               Line2D([], [], color=st.ORANGE, lw=1.6, label="SVI fit at each expiry")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05, 0.86), ncol=2)

    n_q = sum(f["quotes"] for f in fits)
    med_err = np.median([f["rmse_vol_pts"] for f in fits])
    st.titles(fig, f"{cfg.COMPANY} implied volatility surface",
              f"SVI smile fitted to each of {len(sl)} expiries ({nice(sl[0].expiry)} to {nice(sl[-1].expiry)}; "
              f"{n_q} out-of-the-money quotes; median fit error {med_err:.2f} vol points). Total variance is "
              "interpolated linearly in time between expiries, and the surface is drawn only where quotes exist.")
    fig.subplots_adjust(left=0.0, right=0.97, top=0.95, bottom=0.06)
    st.finish(fig, os.path.join(out, "01_volatility_surface_3d.png"), footer, layout=False)


# ---------------------------------------------------------------- chart 02: smile fits
def chart_smiles(surf, chain, fits, out, footer):
    sl = surf.slices
    ncols = 4 if len(sl) > 6 else 3
    nrows = math.ceil(len(sl) / ncols)
    fig, axes = st.figure(f"{cfg.COMPANY} volatility smile by expiry: market quotes vs SVI fit",
                          "Each panel is one expiry. Bars show the implied volatility at the bid and at the ask; "
                          "the line is the fitted SVI smile used to build the surface.",
                          ncols=ncols, nrows=nrows, size=(13, 2.9 * nrows + 1.8), sharey=True, squeeze=False)
    fit_by_exp = {f["expiry"]: f for f in fits}
    for ax, s in zip(axes.flat, sl):
        c = chain[(chain.expiry == s.expiry) & chain.otm & chain.quality].sort_values("k")
        x = c.strike / c.F * 100
        ok = c.iv_bid.notna() & c.iv_ask.notna()
        ax.vlines(x[ok], c.iv_bid[ok] * 100, c.iv_ask[ok] * 100, color=st.BAND_DARK, lw=2.2, zorder=2)
        ax.scatter(x, c.iv * 100, s=16, color=st.BLUE, edgecolor="white", lw=0.8, zorder=4)
        kk = np.linspace(s.k_min - 0.03, s.k_max + 0.03, 200)
        ax.plot(np.exp(kk) * 100, s.iv(kk) * 100, color=st.ORANGE, lw=1.8, zorder=3)
        ax.axvline(100, color=st.AXIS, lw=0.8, zorder=1)
        f = fit_by_exp[s.expiry]
        st.panel_title(ax, f"{nice(s.expiry)}  ·  {s.days} days")
        ax.text(0.97, 0.95, f"ATM {f['atm_iv']:.0%}\n90/110 skew {f['skew_90_110_vol_pts']:+.1f} pts\n"
                f"fit error {f['rmse_vol_pts']:.2f} pts", transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color=st.INK_2, linespacing=1.4)
    for ax in axes.flat[len(sl):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Implied vol (%)")
    for ax in axes.flat[max(0, len(sl) - ncols):len(sl)]:
        ax.set_xlabel("Strike / forward (%)")
    handles = [Line2D([], [], color=st.BLUE, marker="o", ls="", ms=5, label="Market mid"),
               Line2D([], [], color=st.BAND_DARK, lw=3, label="Bid-ask range"),
               Line2D([], [], color=st.ORANGE, lw=2, label="SVI fit")]
    fig.legend(handles=handles, loc="upper right", ncol=3, bbox_to_anchor=(0.97, 0.985))
    top = 1 - 1.3 / (2.9 * nrows + 1.8)
    st.finish(fig, os.path.join(out, "02_smile_fits.png"), footer, top=top,
              bottom=1.1 / (2.9 * nrows + 1.8), hspace=0.5, wspace=0.08, left=0.06, right=0.98)


# ---------------------------------------------------------------- chart 03: implied distribution
def chart_distribution(sl, meta, sig_atm, ST, out, footer):
    S, r, q = meta["spot"], meta["rate"], meta["dividend_yield"]
    K, dens = sf.implied_density(sl, S, r, q)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    mass = float(trapz(dens, K))
    cdf = np.cumsum(dens * np.gradient(K))
    flat = ST.ravel()
    lo = min(np.quantile(flat, 0.003), K[np.searchsorted(cdf, 0.003)])
    hi = max(np.quantile(flat, 0.997), K[min(np.searchsorted(cdf, 0.997), len(K) - 1)])

    rows = []
    for lvl, label in ((0.7, "Falls more than 30%"), (0.8, "Falls more than 20%"),
                       (1.2, "Rises more than 20%"), (1.3, "Rises more than 30%")):
        p_mkt = sf.prob_below(sl, S, r, q, lvl * S)
        p_mc = float((flat < lvl * S).mean())
        if lvl > 1:
            p_mkt, p_mc = 1 - p_mkt, 1 - p_mc
        rows.append({"event": label, "level": lvl * S, "market_implied": p_mkt, "flat_vol_mc": p_mc})

    fig, ax = st.figure(f"{cfg.COMPANY} share price on {nice(sl.expiry)}: what option prices imply",
                        "Blue: risk-neutral distribution implied by the fitted smile (Breeden-Litzenberger, "
                        f"e^rT x second derivative of call prices). Orange: {len(flat):,} Monte Carlo paths with "
                        f"one volatility ({sig_atm:.1%}), the lognormal distribution that Black-Scholes assumes. These are "
                        "risk-neutral probabilities (they include the price investors pay for protection), not forecasts.",
                        size=(11, 6.5))
    ax.hist(flat, bins=90, range=(lo, hi), density=True, histtype="step", color=st.ORANGE, lw=1.6,
            label="Monte Carlo, flat volatility")
    sel = (K >= lo) & (K <= hi)
    ax.fill_between(K[sel], dens[sel], color=st.BAND_LIGHT, lw=0)
    ax.plot(K[sel], dens[sel], color=st.BLUE, lw=2.2, label="Implied by option prices")
    st.ref_line(ax, S, f"today ${S:,.2f}", where=0.99)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, None)
    ax.set_xlabel("Share price at expiry (US$)")
    ax.set_ylabel("Probability density")
    ax.legend(loc="upper left")
    table = "Probability by expiry      market   flat-vol MC\n" + "\n".join(
        f"{rw['event']:<24}{rw['market_implied']:>8.1%}{rw['flat_vol_mc']:>12.1%}" for rw in rows)
    ax.text(0.985, 0.96, table, transform=ax.transAxes, ha="right", va="top", fontsize=9,
            family="monospace", color=st.INK, linespacing=1.6,
            bbox=dict(boxstyle="round,pad=0.6", fc="white", ec=st.GRID, lw=0.8))
    st.finish(fig, os.path.join(out, "03_implied_vs_lognormal.png"),
              footer + f" Implied density integrates to {mass:.3f} over the plotted strikes; tails beyond "
              "quoted strikes follow the SVI wings.", top=0.80, bottom=0.15)
    return pd.DataFrame(rows), mass


# ---------------------------------------------------------------- chart 04: market vs Monte Carlo
def chart_market_vs_mc(focus, out, footer, sig_atm):
    exp, F = focus.expiry.iloc[0], focus.F.iloc[0]
    fig, (a1, a2) = st.figure(f"{cfg.COMPANY} options expiring {nice(exp)}: market vs Monte Carlo",
                              f"Each out-of-the-money option priced by Monte Carlo ({cfg.N_SIMS:,} paths) using a single "
                              f"volatility, the at-the-money implied {sig_atm:.1%}. Where the gap is wider than the "
                              "bid-ask spread plus the simulation error, the market prices the option differently from "
                              "a one-volatility model.",
                              nrows=2, sharex=True, size=(11, 7.5), gridspec_kw={"height_ratios": [1.5, 1]})
    has_q = focus.bid.notna() & focus.ask.notna()
    a1.vlines(focus.strike[has_q], focus.bid[has_q], focus.ask[has_q], color=st.BAND_DARK, lw=3, zorder=2)
    a1.scatter(focus.strike, focus.price, s=26, color=st.BLUE, edgecolor="white", lw=1, zorder=4,
               label="Market mid (bar = bid to ask)")
    a1.plot(focus.strike, focus.mc_atm, color=st.ORANGE, zorder=3, label="Monte Carlo, flat volatility")
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:g}"))
    a1.set_ylabel("Option price (US$, log scale)")
    a1.legend(loc="upper right")
    st.panel_title(a1, "Prices: puts left of the forward price, calls right")

    err = focus.price - focus.mc_atm
    half = ((focus.ask - focus.bid) / 2).where(has_q)
    a2.fill_between(focus.strike, -1.96 * focus.mc_atm_se, 1.96 * focus.mc_atm_se,
                    color=st.ORANGE, alpha=0.18, lw=0, label="Monte Carlo 95% error")
    a2.vlines(focus.strike[has_q], (err - half)[has_q], (err + half)[has_q], color=st.BAND_DARK, lw=3)
    a2.scatter(focus.strike, err, s=26, color=st.BLUE, edgecolor="white", lw=1, zorder=4,
               label="Market minus model (bar = ± half spread)")
    a2.axhline(0, color=st.AXIS, lw=1)
    a2.set_ylabel("Market − model (US$)")
    a2.set_xlabel("Strike (US$)")
    a2.legend(loc="upper right")
    st.panel_title(a2, "Pricing gap")
    for ax in (a1, a2):
        ax.axvline(F, color=st.AXIS, lw=1, zorder=1)
    a1.annotate(f"forward ${F:,.2f}", (F, 0.02), xycoords=("data", "axes fraction"), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color=st.INK_2)
    st.finish(fig, os.path.join(out, "04_market_vs_monte_carlo.png"), footer,
              top=0.80, bottom=0.13, hspace=0.25)


# ---------------------------------------------------------------- chart 05: Monte Carlo simulation
def chart_mc_simulation(meta, T, days, sig, expiry, row, out, footer):
    S, r, q = meta["spot"], meta["rate"], meta["dividend_yield"]
    rng = np.random.default_rng(cfg.SEED)
    n_steps = max(int(days * 252 / 365), 10)
    paths = m.simulate_paths(S, T, r, q, sig, cfg.N_PATHS_PLOT, n_steps, rng)
    dates = pd.date_range(meta["snapshot"].tz_convert(None).normalize(), pd.Timestamp(expiry),
                          periods=n_steps + 1)
    pct = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)

    sizes = np.unique(np.logspace(2, 6.3, 28).astype(int) // 2 * 2)
    est, se = np.array([m.mc_european(S, row.strike, row["T"], r, q, row.iv, row.type, n,
                                      np.random.default_rng(cfg.SEED + i)) for i, n in enumerate(sizes)]).T
    bs = float(m.bs_price(S, row.strike, row["T"], r, q, row.iv, row.type))

    fig, (a1, a2) = st.figure(f"Monte Carlo simulation: {cfg.N_PATHS_PLOT:,} {cfg.COMPANY} price paths "
                              "and convergence of the option price",
                              f"Risk-neutral geometric Brownian motion to {nice(expiry)} with the at-the-money implied "
                              f"volatility ({sig:.1%}). Right: the ${row.strike:g} {row.type} priced with 100 to 2 "
                              "million paths (antithetic variates) against the Black-Scholes value.",
                              ncols=2, size=(13, 6), gridspec_kw={"width_ratios": [1.25, 1]})
    for p in paths[:60]:
        a1.plot(dates, p, color=st.AXIS, lw=0.5, alpha=0.55, zorder=1)
    a1.fill_between(dates, pct[0], pct[4], color=st.BAND_LIGHT, lw=0, zorder=2)
    a1.fill_between(dates, pct[1], pct[3], color=st.BAND_DARK, lw=0, zorder=3)
    a1.plot(dates, pct[2], color=st.BLUE, zorder=4)
    a1.set_xlim(dates[0], dates[-1])
    st.end_labels(a1, dates[-1], [(pct[4, -1], f"95th pct ${pct[4, -1]:,.0f}"),
                                  (pct[3, -1], f"75th ${pct[3, -1]:,.0f}"),
                                  (pct[2, -1], f"median ${pct[2, -1]:,.0f}"),
                                  (pct[1, -1], f"25th ${pct[1, -1]:,.0f}"),
                                  (pct[0, -1], f"5th ${pct[0, -1]:,.0f}")], min_gap=0.06)
    a1.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
    a1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    a1.set_ylabel("Share price (US$)")
    st.panel_title(a1, "Simulated paths: middle 50% and 90% bands")

    a2.fill_between(sizes, est - 1.96 * se, est + 1.96 * se, color=st.BAND_DARK, lw=0,
                    label="95% confidence band")
    a2.plot(sizes, est, color=st.BLUE, marker="o", ms=3.5, mec="white", mew=0.8, label="Monte Carlo estimate")
    a2.axhline(bs, color=st.ORANGE, lw=1.5, label=f"Black-Scholes ${bs:.3f}")
    a2.set_xscale("log")
    a2.set_xlabel("Number of simulated paths (log scale)")
    a2.set_ylabel("Option price (US$)")
    a2.legend(loc="upper right")
    pad = max(abs(est[3:] - bs).max(), 1.96 * se[3]) * 1.3
    a2.set_ylim(bs - pad, bs + pad)
    st.note(a2, f"2M paths: ${est[-1]:.3f} ± {1.96 * se[-1]:.3f}\nerror shrinks as 1/√N", x=0.03, y=0.05,
            va="bottom")
    st.panel_title(a2, "Convergence (first points off-scale)")
    st.finish(fig, os.path.join(out, "05_monte_carlo_simulation.png"), footer,
              top=0.80, bottom=0.17, wspace=0.32, right=0.97, left=0.06)
    return pd.DataFrame({"n_paths": sizes, "mc_price": est, "std_error": se, "black_scholes": bs})


# ---------------------------------------------------------------- chart 06: volatility cone
def chart_vol_cone(hist, fits, out, footer):
    log_ret = np.log(hist / hist.shift(1)).dropna()
    rows = []
    for w in cfg.VOL_CONE_WINDOWS:
        rv = log_ret.rolling(w).std(ddof=1).dropna() * np.sqrt(252)
        rows.append({"window": w, "days": w * 365 / 252, "p5": rv.quantile(0.05), "p25": rv.quantile(0.25),
                     "p50": rv.median(), "p75": rv.quantile(0.75), "p95": rv.quantile(0.95),
                     "current": rv.iloc[-1], "series": rv})
    cone = pd.DataFrame(rows)
    term = pd.DataFrame(fits).sort_values("days")
    near = term.iloc[(term.days - 30).abs().argmin()]
    rv21 = cone.loc[cone.window == 21, "series"].iloc[0]
    pctile = float((rv21 < near.atm_iv).mean())
    years = (hist.index[-1] - hist.index[0]).days / 365.25

    fig, ax = st.figure(f"{cfg.COMPANY} volatility cone: option-implied vs {years:.0f} years of realised volatility",
                        "Bands: range of realised volatility measured over each horizon since "
                        f"{hist.index[0]:%b %Y} (5th-95th and 25th-75th percentiles). Orange: at-the-money implied "
                        "volatility from today's option prices, by days to expiry.", size=(11, 6.5))
    ax.fill_between(cone.days, cone.p5 * 100, cone.p95 * 100, color=st.BAND_LIGHT, lw=0,
                    label="Realised, 5th-95th percentile")
    ax.fill_between(cone.days, cone.p25 * 100, cone.p75 * 100, color=st.BAND_DARK, lw=0,
                    label="Realised, 25th-75th percentile")
    ax.plot(cone.days, cone.p50 * 100, color=st.BLUE, marker="o", ms=5, mec="white", mew=1,
            label="Realised, median")
    ax.plot(cone.days, cone.current * 100, color=st.AQUA, marker="o", ms=5, mec="white", mew=1,
            label="Realised, latest")
    ax.plot(term.days, term.atm_iv * 100, color=st.ORANGE, marker="o", ms=6, mec="white", mew=1,
            label="Implied (at the money)")
    ax.set_xscale("log")
    ticks = [10, 20, 30, 60, 90, 180, 365, 540]
    ax.set_xticks([t for t in ticks if cone.days.min() * 0.8 <= t <= max(cone.days.max(), term.days.max()) * 1.1])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Horizon / days to expiry (calendar days, log scale)")
    ax.set_ylabel("Annualised volatility (%)")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", ncol=2)
    st.note(ax, f"{near.days:.0f}-day implied vol {near.atm_iv:.1%} sits at the\n{ordinal(pctile)} percentile of realised "
                f"1-month vol", x=0.02, y=0.05, va="bottom")
    st.finish(fig, os.path.join(out, "06_volatility_cone.png"), footer, top=0.82, bottom=0.14)
    return cone.drop(columns="series"), pctile, near


# ---------------------------------------------------------------- main
def main(snapshot=None):
    snapshot = snapshot or latest_snapshot()
    meta, raw, hist = load_snapshot(snapshot)
    S, r, q = meta["spot"], meta["rate"], meta["dividend_yield"]
    out = output_dir(snapshot)
    tables = os.path.join(out, "tables")
    os.makedirs(tables, exist_ok=True)
    print(f"Analysing {cfg.TICKER} snapshot {snapshot}")

    chain, price_note = prepare(meta, raw)
    if chain.empty:
        sys.exit("No usable option prices in this snapshot (see warnings above).")
    chain.to_csv(os.path.join(tables, "option_chain_with_iv.csv"), index=False)
    local = meta["snapshot"].tz_convert(cfg.DISPLAY_TZ)
    footer = (f"Data: Yahoo Finance option chain for {cfg.TICKER}, {local:%d %b %Y %H:%M} Malaysia time "
              f"({price_note}). Risk-free rate {r:.2%} (3-month US T-bill), dividend yield {q:.2%}. "
              f"{DISCLAIMER}")

    # ---- volatility surface
    print("Fitting the volatility surface...")
    surf, fits = sf.build_surface(chain, cfg.MIN_QUOTES_PER_SMILE)
    if surf is None or len(surf.slices) < 2:
        sys.exit("Fewer than two expiries had enough clean quotes to fit. Run during US market hours.")
    pd.DataFrame(fits).to_csv(os.path.join(tables, "svi_fits.csv"), index=False)
    butterfly, calendar = surf.arbitrage_report()
    arb = pd.DataFrame([{"check": "butterfly", "between": e, "min_value": v} for e, v in butterfly.items()]
                       + [{"check": "calendar", "between": f"{a} -> {b}", "min_value": v}
                          for a, b, v in calendar])
    arb.to_csv(os.path.join(tables, "arbitrage_checks.csv"), index=False)

    # ---- focus expiry
    fit_df = pd.DataFrame(fits)
    f_row = fit_df.iloc[(fit_df.days - cfg.FOCUS_DAYS).abs().argmin()]
    focus_sl = next(s for s in surf.slices if s.expiry == f_row.expiry)
    expiry, T, days, sig_atm = focus_sl.expiry, focus_sl.T, focus_sl.days, float(focus_sl.iv(0.0))
    focus = chain[(chain.expiry == expiry) & chain.otm & chain.quality].sort_values("strike").copy()

    rng = np.random.default_rng(cfg.SEED)
    ST = m.terminal_prices(S, T, r, q, sig_atm, cfg.N_SIMS, rng)
    res = [m.mc_price(ST, K, T, r, t) for K, t in zip(focus.strike, focus.type)]
    focus["mc_atm"], focus["mc_atm_se"] = np.array(res).T
    focus["market_minus_mc"] = focus.price - focus.mc_atm
    focus["half_spread"] = (focus.ask - focus.bid) / 2
    focus[["type", "strike", "bid", "ask", "price", "iv", "mc_atm", "mc_atm_se", "market_minus_mc",
           "half_spread"]].to_csv(os.path.join(tables, "mc_vs_market.csv"), index=False)

    print("Drawing charts...")
    chart_surface(surf, chain, out, footer, fits)
    chart_smiles(surf, chain, fits, out, footer)
    tails, mass = chart_distribution(focus_sl, meta, sig_atm, ST, out, footer)
    tails.to_csv(os.path.join(tables, "tail_probabilities.csv"), index=False)
    chart_market_vs_mc(focus, out, footer, sig_atm)
    atm_row = focus.iloc[focus.k.abs().argmin()]
    conv = chart_mc_simulation(meta, T, days, sig_atm, expiry, atm_row, out, footer)
    conv.to_csv(os.path.join(tables, "convergence.csv"), index=False)
    cone, pctile, near = chart_vol_cone(hist, fits, out, footer)
    cone.to_csv(os.path.join(tables, "volatility_cone.csv"), index=False)

    # ---- tables only: Greeks, American puts, put-call parity
    calls = chain[(chain.expiry == expiry) & (chain.type == "call")]
    K_atm = float(calls.strike.iloc[(calls.strike - S).abs().argmin()])
    mc_g = m.mc_greeks(S, K_atm, T, r, q, sig_atm, "call", seed=cfg.SEED)
    an_g = m.bs_greeks(S, K_atm, T, r, q, sig_atm, "call")
    pd.DataFrame({"analytic": {k: float(v) for k, v in an_g.items()}, "monte_carlo": mc_g}).to_csv(
        os.path.join(tables, "greeks.csv"))

    puts = chain[(chain.expiry == expiry) & (chain.type == "put")]
    puts = puts.iloc[(puts.strike - S).abs().argsort()[:5]].sort_values("strike")
    am = []
    for i, (_, p) in enumerate(puts.iterrows()):
        val, se = m.lsm_american_put(S, p.strike, T, r, q, p.iv, 100_000,
                                     max(int(T * cfg.LSM_STEPS_PER_YEAR), 10),
                                     np.random.default_rng(cfg.SEED + i))
        euro = float(m.bs_price(S, p.strike, T, r, q, p.iv, "put"))
        am.append({"strike": p.strike, "market": p.price, "european_bs": euro, "american_lsm": val,
                   "lsm_std_error": se, "early_exercise_premium": val - euro})
    am = pd.DataFrame(am)
    am.to_csv(os.path.join(tables, "american_puts.csv"), index=False)

    # Options on US-listed shares are American, so parity is a range:
    #   S*e^(-qT) - K  <=  C - P  <=  S - K*e^(-rT)
    both = chain.pivot_table(index=["expiry", "strike"], columns="type",
                             values=["price", "T"], aggfunc="first").dropna()
    both.columns = [f"{a}_{b}" for a, b in both.columns]
    both = both.reset_index()
    both["c_minus_p"] = both.price_call - both.price_put
    both["lower"] = S * np.exp(-q * both.T_call) - both.strike
    both["upper"] = S - both.strike * np.exp(-r * both.T_call)
    both["inside_range"] = (both.c_minus_p >= both.lower - 0.05) & (both.c_minus_p <= both.upper + 0.05)
    both.to_csv(os.path.join(tables, "put_call_parity.csv"), index=False)

    # ---- plain-language summary
    head, head_se = m.mc_european(S, atm_row.strike, atm_row["T"], r, q, atm_row.iv, atm_row.type,
                                  cfg.N_SIMS, np.random.default_rng(cfg.SEED))
    bs_head = float(m.bs_price(S, atm_row.strike, atm_row["T"], r, q, atm_row.iv, atm_row.type))
    focus["gap_vs_noise"] = focus.market_minus_mc.abs() / (focus.half_spread.fillna(0) + 1.96 * focus.mc_atm_se)
    big = focus.loc[focus.market_minus_mc.abs().idxmax()]
    noise_name = ("combined bid-ask and simulation error" if focus.half_spread.notna().any()
                  else "simulation error (no live bid-ask quotes in this snapshot)")
    hv = {name: m.historical_vol(hist, w) for name, w in cfg.HIST_VOL_WINDOWS.items()}
    n_bfly = sum(v < -1e-6 for v in butterfly.values())
    n_cal = sum(v < -1e-6 for _, _, v in calendar)
    t20 = tails.set_index("event").loc["Falls more than 20%"]
    lines = [
        f"# {cfg.COMPANY} ({cfg.TICKER}) options: volatility surface and Monte Carlo summary",
        *(["", f"**{st.DEMO_FOOTER}**"] if st.DEMO else []),
        f"Snapshot: {local:%d %b %Y %H:%M} Malaysia time. Prices: {price_note}.",
        "",
        "## Inputs",
        f"- Share price ${S:,.2f}; risk-free rate {r:.2%} ({meta['rate_source']}); dividend yield {q:.2%}",
        "- Realised volatility: " + ", ".join(f"{k} {v:.1%}" for k, v in hv.items()),
        "",
        "## Volatility surface",
        f"- SVI fitted to {len(fits)} expiries ({nice(fits[0]['expiry'])} to {nice(fits[-1]['expiry'])}), "
        f"{sum(f['quotes'] for f in fits)} quotes; median fit error {fit_df.rmse_vol_pts.median():.2f} vol points.",
        f"- At-the-money implied volatility runs from {fit_df.atm_iv.iloc[0]:.1%} ({fit_df.days.iloc[0]} days) "
        f"to {fit_df.atm_iv.iloc[-1]:.1%} ({fit_df.days.iloc[-1]} days).",
        f"- Skew (90% minus 110% strike implied vol): {fit_df.skew_90_110_vol_pts.iloc[0]:+.1f} vol points at "
        f"{fit_df.days.iloc[0]} days, {fit_df.skew_90_110_vol_pts.iloc[-1]:+.1f} at {fit_df.days.iloc[-1]} days.",
        f"- Static-arbitrage checks: {n_bfly} of {len(butterfly)} smiles fail the butterfly test, "
        f"{n_cal} of {len(calendar)} expiry pairs fail the calendar test.",
        f"- {near.days:.0f}-day implied volatility ({near.atm_iv:.1%}) is at the {ordinal(pctile)} percentile of "
        "realised 1-month volatility over the history.",
        "",
        f"## Monte Carlo, {nice(expiry)} expiry ({days} days)",
        f"- ${atm_row.strike:g} {atm_row.type}: Monte Carlo ({cfg.N_SIMS:,} paths) ${head:.3f} ± {1.96 * head_se:.3f} "
        f"(95%), Black-Scholes ${bs_head:.3f}, market ${atm_row.price:.3f}.",
        f"- With one flat volatility ({sig_atm:.1%}), the largest gap is the ${big.strike:g} {big.type}: market "
        f"${big.price:.2f} vs model ${big.mc_atm:.2f}, {big.gap_vs_noise:.1f}x the {noise_name}.",
        f"- {int((focus.gap_vs_noise > 1).sum())} of {len(focus)} options differ from the flat-volatility model by more "
        f"than the {noise_name}.",
        f"- Probability of a fall of more than 20% by expiry: {t20.market_implied:.1%} implied by option prices vs "
        f"{t20.flat_vol_mc:.1%} under flat-volatility Monte Carlo.",
        f"- Monte Carlo Greeks for the ${K_atm:g} call match the formulas: delta {mc_g['delta']:.3f} vs "
        f"{float(an_g['delta']):.3f}, gamma {mc_g['gamma']:.4f} vs {float(an_g['gamma']):.4f}, "
        f"vega {mc_g['vega']:.3f} vs {float(an_g['vega']):.3f}.",
    ]
    if not am.empty:
        lines.append(f"- American puts (Longstaff-Schwartz): early-exercise premium ${am.early_exercise_premium.min():.3f}"
                     f" to ${am.early_exercise_premium.max():.3f} across {len(am)} strikes near the money.")
    if len(both):
        lines.append(f"- Put-call parity: {both.inside_range.mean():.0%} of {len(both)} strike pairs sit inside the "
                     "no-arbitrage range for American options.")
    lines += ["", "Model notes: risk-neutral geometric Brownian motion for Monte Carlo; SVI smiles with total "
              f"variance interpolated linearly in time for the surface. {DISCLAIMER}"]
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

"""
Step 3: Malaysia context charts.

    python -m optionkit.malaysia                     # newest snapshot in data/
    python -m optionkit.malaysia data/2026-12-10_2215

Charts (output/):
    07_malaysia_electronics_exports.png  SITC 7 exports: level and year-on-year growth
    08_company_vs_malaysia_exports.png   share price vs Malaysia's SITC 7 exports: rebased, and 12-month growth
    09_company_in_ringgit.png            the share in US$ vs in RM since RINGGIT_CHART_START, plus USD/MYR
"""
import os
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator
import pandas as pd

from optionkit import config as cfg
from optionkit import style as st
from optionkit.analysis import DISCLAIMER, latest_snapshot, output_dir

DOSM_SOURCE = ("Source: Department of Statistics Malaysia (OpenDOSM, CC BY 4.0), SITC section 7 "
               "(machinery & transport equipment, which includes electrical & electronic products). "
               "Latest two months provisional.")


def load_csv(snapshot, name, **kw):
    path = os.path.join(snapshot, name)
    if not os.path.exists(path):
        print(f"  ! {name} missing from snapshot, skipping its chart")
        return None
    return pd.read_csv(path, **kw)


def load_trade(snapshot):
    trade = load_csv(snapshot, "trade_sitc.csv", parse_dates=["date"], dtype={"section": str})
    if trade is None:
        return None
    wide = trade.pivot_table(index="date", columns="section", values="exports").sort_index()
    # OpenDOSM values have been published both in RM and in RM million: detect which
    scale = 1e9 if wide["overall"].median() > 1e7 else 1e3
    return wide / scale                                            # -> RM billion


def recent(df, years):
    return df[df.index > df.index.max() - pd.DateOffset(years=years)]


def date_axis(ax, fmt="%Y"):
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


# ---------------------------------------------------------------- chart 07
def chart_exports(wide, out):
    sec = cfg.DOSM_SECTION
    yoy = (wide[sec].rolling(3).mean().pct_change(12) * 100)
    w = recent(wide, cfg.HISTORY_YEARS)
    y = yoy.reindex(w.index)
    share_now, share_then = w[sec].iloc[-1] / w["overall"].iloc[-1], w[sec].iloc[0] / w["overall"].iloc[0]
    fig, (a1, a2) = st.figure(
        "Malaysia's machinery & electronics exports",
        f"SITC 7 made up {share_now:.0%} of all exports in {w.index[-1]:%b %Y} (vs {share_then:.0%} in "
        f"{w.index[0]:%b %Y}). Latest year-on-year growth (3-month average): {y.iloc[-1]:+.1f}%.",
        nrows=2, sharex=True, size=(11, 7.5), gridspec_kw={"height_ratios": [1.6, 1]})
    a1.plot(w.index, w["overall"], color=st.BLUE)
    a1.plot(w.index, w[sec], color=st.ORANGE)
    a1.set_ylim(0, None)
    st.end_labels(a1, w.index[-1], [(w["overall"].iloc[-1], f"All exports\nRM{w['overall'].iloc[-1]:,.0f}bn"),
                                    (w[sec].iloc[-1], f"SITC 7\nRM{w[sec].iloc[-1]:,.0f}bn")], min_gap=0.14)
    a1.set_ylabel("RM billion per month")
    st.panel_title(a1, "Monthly exports")
    a2.bar(y.index, y.values, width=22, color=st.BLUE)
    a2.axhline(0, color=st.AXIS, lw=1)
    a2.set_ylabel("% vs a year earlier")
    st.panel_title(a2, "SITC 7 growth, year on year (3-month average)")
    date_axis(a2)
    st.finish(fig, os.path.join(out, "07_malaysia_electronics_exports.png"), DOSM_SOURCE,
              top=0.82, bottom=0.10, hspace=0.3, right=0.86)


# ---------------------------------------------------------------- chart 08
def chart_company_vs_exports(stock, wide, out):
    px = stock["close"].resample("MS").last()
    exp3 = wide[cfg.DOSM_SECTION].rolling(3).mean()
    both = pd.concat([px.rename("px"), exp3.rename("exp")], axis=1).dropna()
    both = recent(both, cfg.HISTORY_YEARS)
    if len(both) < 18:
        print("  ! not enough overlapping months for chart 08, skipping")
        return
    idx = both / both.iloc[0] * 100
    g = (pd.concat([px.rename("px"), exp3.rename("exp")], axis=1).pct_change(12) * 100).reindex(both.index).dropna()
    r = float(np.corrcoef(g.px, g.exp)[0, 1])
    fig, (a1, a2) = st.figure(
        f"{cfg.COMPANY} share price vs Malaysia's machinery & electronics exports",
        f"Top: both rebased to 100 in {idx.index[0]:%b %Y}. Bottom: 12-month change. Correlation of the 12-month "
        f"changes: {r:+.2f} over {len(g)} months (overlapping windows, so fewer independent observations).",
        nrows=2, sharex=True, size=(11, 7.5), gridspec_kw={"height_ratios": [1.3, 1]})
    a1.axhline(100, color=st.AXIS, lw=1)
    a1.plot(idx.index, idx.px, color=st.BLUE)
    a1.plot(idx.index, idx.exp, color=st.ORANGE)
    st.end_labels(a1, idx.index[-1], [(idx.px.iloc[-1], f"{cfg.COMPANY} share price {idx.px.iloc[-1]:.0f}"),
                                      (idx.exp.iloc[-1], f"SITC 7 exports {idx.exp.iloc[-1]:.0f}")], min_gap=0.1)
    a1.set_yscale("log")
    a1.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    a1.yaxis.set_minor_formatter(plt.NullFormatter())
    a1.set_ylabel("Index (start = 100, log scale)")
    st.panel_title(a1, "Level, rebased (log scale: equal distances = equal % moves)")
    a2.axhline(0, color=st.AXIS, lw=1)
    a2.plot(g.index, g.px, color=st.BLUE)
    a2.plot(g.index, g.exp, color=st.ORANGE)
    st.end_labels(a2, g.index[-1], [(g.px.iloc[-1], f"{cfg.COMPANY} {g.px.iloc[-1]:+.0f}%"),
                                    (g.exp.iloc[-1], f"SITC 7 {g.exp.iloc[-1]:+.0f}%")], min_gap=0.12)
    a2.set_ylabel("12-month change (%)")
    st.panel_title(a2, "Growth over the previous 12 months")
    date_axis(a2)
    st.finish(fig, os.path.join(out, "08_company_vs_malaysia_exports.png"),
              f"Sources: Yahoo Finance ({cfg.TICKER} month-end closes), DOSM/OpenDOSM (3-month average exports). "
              f"Co-movement does not show that one causes the other. {DISCLAIMER}",
              top=0.82, bottom=0.10, hspace=0.3, right=0.82)


# ---------------------------------------------------------------- chart 09
def chart_in_ringgit(stock, fx, out):
    both = pd.concat([stock["close"].rename("usd"), fx["close"].rename("fx")], axis=1).dropna()
    both = both[both.index >= pd.Timestamp(cfg.RINGGIT_CHART_START)].resample("W-FRI").last().dropna()
    if len(both) < 8:
        print("  ! not enough data after RINGGIT_CHART_START for chart 09, skipping")
        return
    both["myr"] = both.usd * both.fx
    idx = both[["usd", "myr"]] / both[["usd", "myr"]].iloc[0] * 100
    ret_usd, ret_myr = idx.usd.iloc[-1] - 100, idx.myr.iloc[-1] - 100
    myr_move = both.fx.iloc[0] / both.fx.iloc[-1] - 1          # ringgit's change vs the US$
    start = idx.index[0]
    fig, (a1, a2) = st.figure(
        f"{cfg.COMPANY} share price in US dollars and in ringgit",
        f"Price return since {start.day} {start:%b %Y}: {ret_usd:+.1f}% in US$, {ret_myr:+.1f}% in ringgit, because the "
        f"ringgit {'strengthened' if myr_move > 0 else 'weakened'} {abs(myr_move):.1%} against the US dollar "
        "over the same period (weekly closes).",
        nrows=2, sharex=True, size=(11, 7.5), gridspec_kw={"height_ratios": [1.6, 1]})
    a1.axhline(100, color=st.AXIS, lw=1)
    a1.plot(idx.index, idx.usd, color=st.BLUE)
    a1.plot(idx.index, idx.myr, color=st.ORANGE)
    st.end_labels(a1, idx.index[-1], [(idx.usd.iloc[-1], f"In US$ {idx.usd.iloc[-1]:.0f}"),
                                      (idx.myr.iloc[-1], f"In RM {idx.myr.iloc[-1]:.0f}")])
    a1.set_ylabel("Index (start = 100)")
    st.panel_title(a1, f"{cfg.COMPANY} share price, rebased to 100")
    a2.plot(both.index, both.fx, color=st.BLUE)
    st.end_labels(a2, both.index[-1], [(both.fx.iloc[-1], f"{both.fx.iloc[-1]:.3f}")])
    a2.set_ylabel("RM per US$")
    st.panel_title(a2, "Ringgit per US dollar (higher = weaker ringgit)")
    date_axis(a2, "%b %Y")
    st.finish(fig, os.path.join(out, "09_company_in_ringgit.png"),
              f"Source: Yahoo Finance ({cfg.TICKER}, {cfg.FX_TICKER}). Price return only, before dividends and "
              f"costs. {DISCLAIMER}", top=0.82, bottom=0.10, hspace=0.3, right=0.88)


def main(snapshot=None):
    snapshot = snapshot or latest_snapshot()
    out = output_dir(snapshot)
    print(f"Malaysia context charts from {snapshot}")
    stock = load_csv(snapshot, "stock_history.csv", index_col=0, parse_dates=True)
    fx = load_csv(snapshot, "fx_history.csv", index_col=0, parse_dates=True)
    wide = load_trade(snapshot)
    if wide is not None:
        chart_exports(wide, out)
    if stock is not None and wide is not None:
        chart_company_vs_exports(stock, wide, out)
    if stock is not None and fx is not None:
        chart_in_ringgit(stock, fx, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

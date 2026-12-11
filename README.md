# Option pricing toolkit: TSMC volatility surface and Monte Carlo

A Python project that fits an implied volatility surface to the options on TSMC's US-listed
shares (TSM), checks it for arbitrage, prices the options by Monte Carlo simulation and measures
where market prices differ from the Black-Scholes model. It also compares TSMC with Malaysia's
electronics exports and the ringgit.

TSMC is the link to Malaysia's chip industry. Malaysia does about 13% of the world's chip assembly,
testing and packaging [1], and electrical and electronic products were about 48% of Malaysia's
exports in the first seven months of 2026 [2].

![Example implied volatility surface, synthetic demo data](examples/01_volatility_surface_3d.png)

The charts in `examples/` were made from synthetic demo data to show the layout. They are not real
TSMC prices. Charts from live data are written to `output/`.

## Contents

- [What it does](#what-it-does)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Outputs](#outputs)
- [Configuration](#configuration)
- [Tests](#tests)
- [Method](#method)
- [Limitations](#limitations)
- [Data sources](#data-sources)
- [References](#references)

## What it does

1. Downloads the TSM option chain, share prices, the US Treasury bill yield and USD/MYR from Yahoo
   Finance, and Malaysia's monthly exports from OpenDOSM, and saves them as a dated snapshot.
2. Picks up to 10 expiries from about 3 weeks to 18 months, from the expiries listed on the day.
3. Calculates the implied volatility of every option and fits an SVI curve to each expiry,
   weighting each quote by its bid-ask spread.
4. Joins the curves into a surface and checks it for butterfly and calendar arbitrage.
5. Prices every option by Monte Carlo with a single volatility and compares the result with the
   market, allowing for the bid-ask spread and the simulation error.
6. Recovers the share-price distribution implied by option prices (Breeden-Litzenberger) and
   compares its tails with the lognormal distribution.
7. Prices American puts by Longstaff-Schwartz and calculates the Greeks by formula and by
   Monte Carlo.
8. Compares implied volatility with five years of realised volatility.
9. Charts TSMC against Malaysia's machinery and electronics exports and the ringgit.

## Repository layout

```
option-pricing-toolkit/
├── run_all.py               runs the whole pipeline
├── optionkit/
│   ├── config.py            all settings
│   ├── data.py              downloads data and saves snapshots
│   ├── demo.py              builds a synthetic snapshot for the demo charts
│   ├── models.py            Black-Scholes, implied volatility, Monte Carlo, Longstaff-Schwartz, Greeks
│   ├── surface.py           SVI fitting, surface, arbitrage checks, implied distribution
│   ├── analysis.py          option charts 01-06, tables and summary
│   ├── malaysia.py          Malaysia charts 07-09
│   └── style.py             chart formatting
├── tests/
│   ├── test_pricing.py
│   └── test_surface.py
├── docs/
│   └── methodology.md       formulas and calculation details
├── examples/                charts from synthetic demo data
├── output/                  charts from live data (created by a run)
├── .github/workflows/
│   ├── tests.yml            runs the tests on every push
│   └── update-charts.yml    downloads live data and commits new charts
├── requirements.txt
└── LICENSE
```

## Getting started

### On GitHub

Open the Actions tab, select "update charts" and click "Run workflow". GitHub downloads the live
data, draws the charts and commits them to `output/`.

Run it while the US market is open: 22:30 to 05:00 Malaysia time from November to March, and
21:30 to 04:00 from March to November. Outside these hours there are no live bid and ask prices, so
the code uses last-trade prices and notes this on every chart.

### On your own computer

Python 3.10 or newer.

```bash
git clone https://github.com/gavinchan666-maker/option-pricing-toolkit.git
cd option-pricing-toolkit
pip install -r requirements.txt
python run_all.py
```

| Command | What it does |
|---|---|
| `python run_all.py` | Downloads a new snapshot and draws all charts to `output/` |
| `python run_all.py --offline` | Redraws from the newest saved snapshot, no download |
| `python run_all.py --demo` | Runs on synthetic data and writes to `examples/` |

## Outputs

| Chart | Contents |
|---|---|
| `01_volatility_surface_3d.png` | Implied volatility by strike and expiry, with market quotes and the fitted curve for each expiry |
| `02_smile_fits.png` | One panel per expiry: market implied volatility with its bid-ask range, and the SVI fit |
| `03_implied_vs_lognormal.png` | Distribution of the share price at expiry implied by option prices, against single-volatility Monte Carlo, with tail probabilities |
| `04_market_vs_monte_carlo.png` | Market and Monte Carlo prices for every strike, and the gap against bid-ask and simulation error |
| `05_monte_carlo_simulation.png` | 10,000 simulated price paths, and the Monte Carlo price as the number of paths grows |
| `06_volatility_cone.png` | Implied volatility by expiry against the range of realised volatility |
| `07_malaysia_electronics_exports.png` | Malaysia's SITC 7 exports and their annual growth |
| `08_company_vs_malaysia_exports.png` | TSMC's share price against Malaysia's SITC 7 exports |
| `09_company_in_ringgit.png` | TSMC's return in US dollars and in ringgit since January 2025, and USD/MYR |

Each run also writes `summary.md` with the main numbers, and CSV files in `tables/` with the data
behind each chart: the option chain with implied volatilities, SVI parameters, arbitrage checks,
tail probabilities, Monte Carlo against market prices, convergence, Greeks, American put prices,
put-call parity checks and the volatility cone.

![Example implied distribution, synthetic demo data](examples/03_implied_vs_lognormal.png)

## Configuration

All settings are in `optionkit/config.py`. The main ones:

| Setting | Default | Meaning |
|---|---|---|
| `TICKER`, `COMPANY` | `"TSM"`, `"TSMC"` | Underlying share. Any US-listed share with options works, for example `"NVDA"`, `"Nvidia"` |
| `SURFACE_TARGET_DAYS` | 21 to 550 | Target days to expiry for the surface |
| `FOCUS_DAYS` | 60 | Expiry used for the Monte Carlo and distribution charts |
| `N_SIMS` | 200,000 | Monte Carlo paths for pricing |
| `SEED` | 42 | Random seed, so results repeat exactly |
| `MAX_REL_SPREAD`, `MAX_ABS_SPREAD` | 50%, $0.15 | Quotes with wider spreads are left out of the surface |
| `RINGGIT_CHART_START` | 2025-01-01 | Start date for chart 09 |

## Tests

```bash
pip install pytest
python -m pytest
```

The tests need no internet. They check Black-Scholes against a known value, put-call parity with
dividends, implied volatility round trips, Monte Carlo against Black-Scholes within three standard
errors, Longstaff-Schwartz against the published value, Monte Carlo Greeks against the formulas,
SVI fitting, and the implied density and tail probabilities. They run on GitHub after every push.

## Method

In short:

- Monte Carlo: risk-neutral geometric Brownian motion with antithetic variates and standard errors.
- Implied volatility: Newton-Raphson with Brent's method as a fallback.
- Surface: raw SVI curve per expiry, total variance interpolated linearly in time.
- Arbitrage: Gatheral and Jacquier's butterfly condition and a calendar check on total variance.
- Implied distribution: Breeden-Litzenberger from the fitted curve.
- American puts: Longstaff-Schwartz regression on a cubic in `S/K`.

The formulas and every calculation choice are in [docs/methodology.md](docs/methodology.md).

## Limitations

- The Monte Carlo model uses one constant volatility and one constant interest rate. Charts 03 and
  04 show where that assumption fails.
- The implied distribution is risk-neutral. It includes what investors pay for protection, so it is
  not a forecast.
- Beyond the last quoted strike, the surface follows the shape of the SVI curve. The 3D chart only
  draws the surface where quotes exist.
- TSM options are American and TSMC pays a dividend. Calls are priced as European, which ignores
  early exercise before ex-dividend dates. Puts are priced both ways.
- Yahoo option prices are delayed by about 15 minutes, and quotes far from the share price can be
  wide or out of date.
- OpenDOSM publishes exports by SITC section only. Section 7 contains Malaysia's electrical and
  electronic exports, but also other machinery and vehicles.
- Charts 08 and 09 show the series moving together. They do not show that one causes the other.
- This is an educational project, not investment advice.

## Data sources

- Yahoo Finance, through the `yfinance` package: share prices, option prices, US Treasury bill
  yield and USD/MYR. For personal and educational use. Raw downloads in `data/` are kept out of the
  repository by `.gitignore`.
- Department of Statistics Malaysia, OpenDOSM: monthly trade by SITC section, licensed under
  CC BY 4.0.

## References

1. Bank Negara Malaysia, "Malaysia's Position in the Global E&E Value Chain and Prospects",
   Economic and Monetary Review 2024. https://www.bnm.gov.my/insights/investment/emr2024b1
2. The Edge Malaysia, 28 August 2026, figures from the Malaysia Semiconductor Industry Association.
   https://theedgemalaysia.com/node/816110

Academic references for the methods are listed in [docs/methodology.md](docs/methodology.md).

## Licence

MIT. See [LICENSE](LICENSE).

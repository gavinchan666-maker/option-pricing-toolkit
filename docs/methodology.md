# Methodology

This document describes how each number and chart in the project is calculated. The code for
each section is named in brackets.

## 1. Data and the snapshot (`optionkit/data.py`)

Each run downloads:

- the TSM option chain for the selected expiries (bid, ask, last price, last trade time)
- five years of daily TSM closing prices
- the 13-week US Treasury bill yield (`^IRX`)
- five years of daily USD/MYR closes (`MYR=X`)
- Malaysia's monthly exports by SITC section from OpenDOSM

Everything is saved to `data/<date_time>/` with the download time in `meta.json`. All later steps
read from this snapshot, so the same snapshot always gives the same charts.

Expiries. For each target in `SURFACE_TARGET_DAYS` (21 to 550 days) the code takes the nearest
monthly expiry (third Friday) between `MIN_DAYS` and `MAX_DAYS`. Weekly expiries are used only if no
monthly expiries are listed.

Time to expiry. `T` is measured from the snapshot time to 16:00 New York time on the expiry date,
in years of 365 days.

Interest rate. The T-bill yield `y` is converted to a continuously compounded rate,
`r = ln(1 + y)`. If the download fails, `FALLBACK_RATE` from `config.py` is used and the charts say so.

Dividend yield. `q` is the sum of dividends paid in the 12 months up to the latest payment,
divided by the share price. It is set to zero if nothing has been paid in the last 200 days.

Forward price. `F = S * exp((r - q) * T)`.

## 2. Cleaning the option chain (`optionkit/analysis.py`)

- Price. The mid price `(bid + ask) / 2` is used when at least half of the contracts have both a
  bid and an ask. Otherwise the last trade price is used, for contracts that traded in the past
  5 days, and every chart says so.
- Strikes outside 50% to 160% of the share price and prices below $0.05 are dropped.
- A quote is kept for the surface if its spread is at most 50% of the mid price or at most $0.15.
- Only out-of-the-money options are used for the surface: puts with `K < F` and calls with
  `K >= F`. In-the-money options carry the same volatility information but trade less and have
  wider spreads.

## 3. Black-Scholes with a dividend yield (`optionkit/models.py`)

```
d1 = (ln(S/K) + (r - q + sigma^2 / 2) T) / (sigma sqrt(T))
d2 = d1 - sigma sqrt(T)
call = S e^(-qT) N(d1) - K e^(-rT) N(d2)
put  = K e^(-rT) N(-d2) - S e^(-qT) N(-d1)
```

Greeks (call):

```
delta = e^(-qT) N(d1)
gamma = e^(-qT) n(d1) / (S sigma sqrt(T))
vega  = S e^(-qT) n(d1) sqrt(T) / 100                       per volatility point
theta = [-S e^(-qT) n(d1) sigma / (2 sqrt(T)) - r K e^(-rT) N(d2) + q S e^(-qT) N(d1)] / 365   per day
```

## 4. Implied volatility (`optionkit/models.py`)

Newton-Raphson: `sigma_new = sigma - (BS(sigma) - price) / vega`, starting at 30%, until the
pricing error is below 1e-8. If vega is close to zero or sigma leaves the range 0.01% to 500%, the
code switches to Brent's method on that range.

A price outside the no-arbitrage range gives no implied volatility (NaN) instead of an error.
For a call the range is `max(S e^(-qT) - K e^(-rT), 0) < C < S e^(-qT)`.

## 5. Volatility surface (`optionkit/surface.py`)

Each expiry is fitted with the raw SVI curve (Gatheral, 2004):

```
w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))
```

where `w = implied variance x T` is the total variance and `k = ln(K/F)`. In this formula `a` sets
the overall level, `b` the steepness of the wings, `rho` the tilt (skew), `m` the horizontal
position and `sigma` the curvature near the money.

Fitting. Least squares on the difference between fitted and market implied volatility. Each quote
is weighted by `1 / (IV_ask - IV_bid)^2`, with the bid-ask width floored at 0.5 volatility points,
so tight quotes count more. The fit starts from 18 different starting points and keeps the best.
A penalty keeps the lowest point of the curve, `a + b sigma sqrt(1 - rho^2)`, above zero, and `m` is
kept within 0.1 of the quoted strike range.

An expiry is left out if it has fewer than 6 clean quotes or a fit error above 5 volatility points.

Between expiries. At a fixed `k`, total variance is interpolated linearly in `T` between the two
neighbouring expiries. Before the first expiry and after the last, total variance is scaled in
proportion to `T`.

Arbitrage checks.

- Butterfly: for each expiry, Gatheral and Jacquier's (2014) function must be non-negative:

  ```
  g(k) = (1 - k w' / (2w))^2 - (w'^2 / 4) (1/w + 1/4) + w'' / 2
  ```

  A negative `g` means a negative implied probability density somewhere. It is checked on
  `k` from -0.6 to 0.4.
- Calendar: total variance must not fall as expiry gets longer, `w_next(k) >= w(k)` at every `k`.

Results are in `tables/arbitrage_checks.csv`.

Summary measures per expiry: at-the-money volatility `sqrt(w(0) / T)`, and skew as implied
volatility at 90% of the forward minus implied volatility at 110%.

The 3D chart draws the surface only between the lowest and highest quoted strike of the expiries
on either side of each point.

## 6. Monte Carlo pricing (`optionkit/models.py`)

The share price follows risk-neutral geometric Brownian motion:

```
S_T = S exp((r - q - sigma^2 / 2) T + sigma sqrt(T) Z),   Z ~ N(0, 1)
```

Prices are the discounted average payoff. Each normal draw `Z` is paired with `-Z` (antithetic
variates). The standard error is the standard deviation of the pair averages divided by the square
root of the number of pairs, and the 95% interval is plus or minus 1.96 standard errors.

All strikes of one expiry are priced from the same 200,000 simulated terminal prices, using the
at-the-money implied volatility for every strike. The gap between market and model therefore
shows how far the market's prices depart from a single-volatility model. Chart 04 compares each
gap with the half bid-ask spread plus the 95% simulation error.

The convergence chart prices the option nearest the forward with 100 to 2,000,000 paths, using that
option's own implied volatility, so the Black-Scholes value equals the market price.

The fan chart simulates 10,000 full paths with one step per trading day.

The random seed is fixed (`SEED` in `config.py`), so results repeat exactly.

## 7. Greeks by Monte Carlo (`optionkit/models.py`)

Bump and revalue with the same random numbers for every bump (common random numbers):

- delta and gamma: central differences with a bump of 1% of the share price
- vega: central difference with a bump of 1 volatility point
- theta: price change when time to expiry falls by one day

The results are compared with the formulas in `tables/greeks.csv`.

## 8. American puts (`optionkit/models.py`)

Longstaff and Schwartz (2001) least-squares Monte Carlo:

1. Simulate paths with 252 exercise dates per year (antithetic pairs).
2. At expiry, the cash flow is the put payoff.
3. Going back one date at a time, discount the cash flows by one step. For paths where the put is
   in the money, regress the discounted cash flow on `1, x, x^2, x^3` with `x = S/K`. Where the
   payoff from exercising now is larger than the fitted value, exercise and replace the cash flow.
4. The price is the average discounted cash flow, or the payoff from exercising today if that is
   larger.

On the test case in Longstaff and Schwartz's Table 1 (S = 36, K = 40, r = 6%, sigma = 20%, T = 1)
the code gives about 4.47 against the published finite-difference value of 4.478.

## 9. Implied distribution (`optionkit/surface.py`)

Breeden and Litzenberger (1978): the risk-neutral density of `S_T` is

```
f(K) = e^(rT) d2C/dK2
```

Call prices come from Black-Scholes at the fitted SVI volatility on a grid of 3,000 strikes, and the
second derivative is taken numerically. Tail probabilities use the slope of put prices,

```
P(S_T < K) = e^(rT) dP/dK
```

by central difference with a step of 0.1% of `K`. Because the volatility changes with the strike,
this includes the effect of the skew. Chart 03 compares these with the share of the 200,000
single-volatility Monte Carlo paths that end below or above each level.

These are risk-neutral probabilities. They include the price investors pay for protection, so
they are not forecasts.

## 10. Put-call parity (`optionkit/analysis.py`)

TSM options are American, so parity is a range instead of an equation:

```
S e^(-qT) - K  <=  C - P  <=  S - K e^(-rT)
```

Each strike with both a call and a put is checked with a tolerance of $0.05.

## 11. Volatility cone (`optionkit/analysis.py`)

Realised volatility is the standard deviation of daily log returns over a rolling window,
multiplied by `sqrt(252)`. Windows of 10, 21, 42, 63, 126 and 252 trading days are rolled across
the full five-year history, and the 5th, 25th, 50th, 75th and 95th percentiles are plotted. A window
of `n` trading days is drawn at `n x 365 / 252` calendar days so it lines up with days to expiry.

## 12. Malaysia data (`optionkit/malaysia.py`)

- Exports: SITC section 7 (machinery and transport equipment) and total exports, converted to
  RM billion. OpenDOSM has published the values both in RM and in RM million, so the unit is
  detected from the size of the numbers.
- Growth: the 3-month average compared with the same 3 months a year earlier.
- Chart 08 rebases the TSM month-end price and the 3-month average of SITC 7 exports to 100 in the
  first common month, and reports the correlation of their 12-month changes. The windows overlap,
  so there are fewer independent observations than months.
- Chart 09 values TSM in ringgit as the US dollar price times USD/MYR, using Friday closes.

## References

- Black, F. and Scholes, M. (1973). The pricing of options and corporate liabilities. Journal of
  Political Economy, 81(3).
- Breeden, D. and Litzenberger, R. (1978). Prices of state-contingent claims implicit in option
  prices. Journal of Business, 51(4).
- Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization with
  application to the valuation of volatility derivatives. Global Derivatives & Risk Management,
  Madrid.
- Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. Quantitative
  Finance, 14(1).
- Glasserman, P. (2003). Monte Carlo Methods in Financial Engineering. Springer.
- Longstaff, F. and Schwartz, E. (2001). Valuing American options by simulation: a simple
  least-squares approach. Review of Financial Studies, 14(1).

# TSMC (TSM) options: volatility surface and Monte Carlo summary

**SYNTHETIC DEMO DATA made by optionkit/demo.py to show what the charts look like. These are not real TSMC, market or Malaysian trade figures.**
Snapshot: 11 Dec 2026 15:54 Malaysia time. Prices: bid/ask mid-prices.

## Inputs
- Share price $286.40; risk-free rate 3.80% (synthetic); dividend yield 1.10%
- Realised volatility: 1 month 49.0%, 3 months 47.3%, 1 year 46.0%

## Volatility surface
- SVI fitted to 8 expiries (15 Jan 2027 to 16 Jun 2028), 400 quotes; median fit error 0.27 vol points.
- At-the-money implied volatility runs from 40.7% (35 days) to 36.2% (553 days).
- Skew (90% minus 110% strike implied vol): +8.9 vol points at 35 days, +1.7 at 553 days.
- Static-arbitrage checks: 0 of 8 smiles fail the butterfly test, 0 of 7 expiry pairs fail the calendar test.
- 35-day implied volatility (40.7%) is at the 36th percentile of realised 1-month volatility over the history.

## Monte Carlo, 19 Feb 2027 expiry (70 days)
- $290 call: Monte Carlo (200,000 paths) $18.609 ± 0.109 (95%), Black-Scholes $18.550, market $18.550.
- With one flat volatility (39.4%), the largest gap is the $230 put: market $4.17 vs model $2.06, 11.6x the combined bid-ask and simulation error.
- 49 of 63 options differ from the flat-volatility model by more than the combined bid-ask and simulation error.
- Probability of a fall of more than 20% by expiry: 12.0% implied by option prices vs 11.0% under flat-volatility Monte Carlo.
- Monte Carlo Greeks for the $285 call match the formulas: delta 0.556 vs 0.556, gamma 0.0080 vs 0.0079, vega 0.498 vs 0.496.
- American puts (Longstaff-Schwartz): early-exercise premium $0.050 to $0.134 across 5 strikes near the money.
- Put-call parity: 100% of 400 strike pairs sit inside the no-arbitrage range for American options.

Model notes: risk-neutral geometric Brownian motion for Monte Carlo; SVI smiles with total variance interpolated linearly in time for the surface. Educational analysis, not investment advice.

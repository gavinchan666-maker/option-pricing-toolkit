"""
Settings for the whole project. Change things here, not inside the other files.

To switch company, change TICKER and COMPANY (e.g. "NVDA"/"Nvidia",
"INTC"/"Intel", "MU"/"Micron"). Everything else adapts automatically.
"""

# ---------------------------------------------------------------- company
TICKER = "TSM"           # TSMC's US-listed ADR; its options trade in the US
COMPANY = "TSMC"         # name used in chart titles

# ---------------------------------------------------------------- option expiries
# Expiries are picked automatically from what Yahoo lists on the day you run it,
# so the code never breaks because a hard-coded date has passed. For each target
# below, the nearest monthly (third-Friday) expiry is used, giving the volatility
# surface coverage from a few weeks out to well over a year.
SURFACE_TARGET_DAYS = [21, 35, 50, 70, 100, 140, 190, 260, 370, 550]
MIN_DAYS = 10            # ignore expiries closer than this (too noisy)
MAX_DAYS = 600           # ignore expiries further than this
FOCUS_DAYS = 60          # Monte Carlo / distribution charts use the expiry closest to this
MONEYNESS_RANGE = (0.50, 1.60)   # keep strikes between 50% and 160% of the share price
SURFACE_MONEYNESS = (0.60, 1.50) # strike/forward range drawn on the 3D surface

# Option prices: "auto" uses bid/ask mid-prices when the US market is open and
# falls back to last-trade prices otherwise. "mid" or "last" forces one.
# US market hours in Malaysia time: 22:30-05:00 (Nov-Mar), 21:30-04:00 (Mar-Nov).
PRICE_SOURCE = "auto"
MIN_OPTION_PRICE = 0.05  # drop options cheaper than this (prices are mostly noise)
MAX_REL_SPREAD = 0.50    # drop quotes whose bid/ask spread is over 50% of the mid...
MAX_ABS_SPREAD = 0.15    # ...unless the spread is under $0.15 (cheap options)
MIN_QUOTES_PER_SMILE = 6 # an expiry needs at least this many clean quotes to be fitted

# ---------------------------------------------------------------- Monte Carlo
N_SIMS = 200_000         # simulations for the main pricing run
N_PATHS_PLOT = 10_000    # paths for the fan chart
SEED = 42                # fixed seed -> same results every run
LSM_STEPS_PER_YEAR = 252 # exercise dates per year for the American put (LSM)

# ---------------------------------------------------------------- market inputs
RATE_TICKER = "^IRX"     # 13-week US Treasury bill yield (risk-free rate)
FALLBACK_RATE = 0.04     # used ONLY if ^IRX can't be downloaded - check the
                         # current 3-month T-bill yield and update if needed
HIST_VOL_WINDOWS = {"1 month": 21, "3 months": 63, "1 year": 252}
VOL_CONE_WINDOWS = [10, 21, 42, 63, 126, 252]   # trading days, for the volatility cone

# ---------------------------------------------------------------- Malaysia context
FX_TICKER = "MYR=X"      # USD/MYR exchange rate on Yahoo
HISTORY_YEARS = 5        # years of price / FX / trade history to download
RINGGIT_CHART_START = "2025-01-01"  # chart 09 start: 2025 was the ringgit's ~10% rally
DOSM_TRADE_URLS = [      # OpenDOSM monthly trade by SITC section (CC BY 4.0)
    "https://storage.dosm.gov.my/trade/trade_sitc_1d.parquet",
    "https://storage.dosm.gov.my/trade/trade_sitc_1d.csv",
]
DOSM_SECTION = "7"       # SITC 7 = machinery & transport equipment, which is
                         # where Malaysia's electrical & electronic (E&E) exports sit

# ---------------------------------------------------------------- folders / display
DATA_DIR = "data"        # snapshots are saved here, one folder per run
OUTPUT_DIR = "output"    # charts and summary go here
DEMO_OUTPUT_DIR = "examples"  # charts made from synthetic demo data go here
DISPLAY_TZ = "Asia/Kuala_Lumpur"
SHOW_SUBTITLES = False   # True adds a grey line of detail under each chart title

"""Central configuration. Everything tunable lives here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

for _d in (RAW, PROCESSED, OUTPUTS):
    _d.mkdir(parents=True, exist_ok=True)

# --- data ---
INDEX_TICKER = "^NSEI"        # Nifty 50
VIX_TICKER = "^INDIAVIX"      # India VIX (optional; pipeline runs without it)
START = "2010-01-01"
END = None                     # None = today

# --- features ---
FEATURES = [
    "ret_1d",
    "rvol_5",
    "rvol_21",
    "vol_of_vol",
    "skew_21",
    "kurt_21",
    "drawdown_252",
]
VIX_FEATURES = ["vix_level", "vix_chg_5"]

# --- model ---
N_STATES = 3
COVARIANCE_TYPE = "full"
HMM_SEED = 42
HMM_N_ITER = 200

# Walk-forward protocol
BURN_IN_DAYS = 750            # ~3 years before the first fit
REFIT_EVERY = 21              # refit once a month, apply filtered states forward

# --- backtest ---
# Exposure by regime, indexed by volatility rank (0 = calmest state).
EXPOSURE_BY_VOL_RANK = {0: 1.00, 1: 0.60, 2: 0.20}
COST_PER_TURN = 0.0005        # 5 bps per unit of exposure traded
TRADING_DAYS = 252

# cloud_update.py
# Daily job for GitHub Actions: download prices, recompute signals and extend the paper portfolio.
# Same trading logic as daily_update.py, but it keeps everything in CSV files in ./data instead of
# a local TimescaleDB, so it can run in the cloud without a laptop or a database.
#
# The paper record is append-only: rows already in data/paper_portfolio.csv are never changed.
# Missed days (for example a failed run) are filled in on the next run.

import json
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf
from pykalman import KalmanFilter

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

SELECTED_PAIRS = [("RIO.L", "ANTO.L"), ("PRU.L", "ABDN.L"), ("NG.L", "SVT.L"), ("SVT.L", "UU.L")]
TICKERS = sorted({t for pair in SELECTED_PAIRS for t in pair})
PRICE_START = "2018-01-01"         # same start as the original database, so the Kalman filter matches
IN_SAMPLE_END = "2023-12-31"       # noise level set from pre-2024 data only

GO_LIVE = pd.Timestamp("2026-10-12")   # first day of the forward paper record; starts flat
COST_BPS = 10                          # per leg, charged on every position change
ENTRY_Z, EXIT_Z, Z_WINDOW = 2.0, 0.5, 60


def log(msg):
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC  {msg}", flush=True)


def download_prices():
    """Adjusted closes for the seven shares in the four pairs, one column per ticker."""
    raw = yf.download(TICKERS, start=PRICE_START, auto_adjust=False, progress=False, threads=False)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data")
    prices = raw["Adj Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Adj Close"]]
    missing = [t for t in TICKERS if t not in prices.columns or prices[t].dropna().empty]
    if missing:
        raise RuntimeError(f"No prices for: {missing}")
    prices = prices[TICKERS].dropna(how="any")
    prices.index = pd.to_datetime(prices.index).tz_localize(None).normalize()
    prices.index.name = "date"
    # Use completed trading days only: before 17:00 London time, today's price is still intraday.
    now_uk = datetime.now(ZoneInfo("Europe/London"))
    today = pd.Timestamp(now_uk.date())
    if now_uk.hour < 17:
        prices = prices[prices.index < today]
    return prices


def kalman_hedge_ratio(y, x, obs_cov):
    delta = 1e-5
    trans_cov = delta / (1 - delta) * np.eye(2)
    obs_mat = np.vstack([x, np.ones(len(x))]).T[:, np.newaxis]
    kf = KalmanFilter(
        n_dim_obs=1, n_dim_state=2, initial_state_mean=[0, 0],
        initial_state_covariance=np.ones((2, 2)) * 10, transition_matrices=np.eye(2),
        observation_matrices=obs_mat, observation_covariance=obs_cov, transition_covariance=trans_cov,
    )
    state_means, _ = kf.filter(y.values)
    return state_means[:, 0]


def compute_paper_pair(p1, p2, obs_cov):
    """Identical to daily_update.compute_paper_pair.
    A signal read at the close of day D earns returns from D+1, and sizing uses the
    hedge ratio known at the previous close, so there is no look-ahead."""
    hedge = pd.Series(kalman_hedge_ratio(p1, p2, obs_cov), index=p1.index)
    spread = p1 - hedge * p2
    z = (spread - spread.rolling(Z_WINDOW).mean()) / spread.rolling(Z_WINDOW).std()

    pos = pd.Series(0, index=p1.index, dtype=int)
    position = 0
    for i, d in enumerate(p1.index):
        zi = z.iloc[i]
        if d < GO_LIVE or np.isnan(zi):
            continue
        if position == 0:
            if zi > ENTRY_Z:
                position = -1
            elif zi < -ENTRY_Z:
                position = 1
        elif abs(zi) < EXIT_Z:
            position = 0
        pos.iloc[i] = position

    r1, r2 = p1.pct_change(), p2.pct_change()
    h_prev = hedge.shift(1)
    notional = 1 + h_prev.abs()
    gross = pos.shift(1).fillna(0) * (r1 / notional - (h_prev / notional) * r2)
    cost = pos.diff().abs().fillna(0) * (COST_BPS / 10000) * 2
    net = gross.fillna(0) - cost
    return pd.DataFrame({"position": pos, "hedge_ratio": hedge, "net_return": net,
                         "spread": spread, "zscore": z})


def append_only(path, new_rows, keys=("pair", "date")):
    """Add rows whose (pair, date) is not already in the file. Existing rows are never changed."""
    if path.exists():
        old = pd.read_csv(path, parse_dates=["date"])
        seen = set(zip(old["pair"], old["date"]))
        fresh = new_rows[[k not in seen for k in zip(new_rows["pair"], new_rows["date"])]]
        out = pd.concat([old, fresh], ignore_index=True)
    else:
        fresh, out = new_rows, new_rows
    out = out.sort_values(list(keys)).reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False)
    return len(fresh)


def main():
    DATA_DIR.mkdir(exist_ok=True)
    prices = download_prices()
    log(f"Prices: {len(prices)} days, {prices.index[0].date()} to {prices.index[-1].date()}")
    prices.round(6).to_csv(DATA_DIR / "prices.csv")

    calib = prices.loc[prices.index <= IN_SAMPLE_END]
    paper_rows, signal_rows, history = [], [], []
    for t1, t2 in SELECTED_PAIRS:
        name = f"{t1}/{t2}"
        obs_cov = sm.OLS(calib[t1], sm.add_constant(calib[t2])).fit().resid.var()
        res = compute_paper_pair(prices[t1], prices[t2], obs_cov)

        history.append(pd.DataFrame({"pair": name, "date": res.index, "hedge_ratio": res["hedge_ratio"].values,
                                     "spread": res["spread"].values, "zscore": res["zscore"].values}))

        live = res[res.index >= GO_LIVE]
        paper_rows.append(pd.DataFrame({"pair": name, "date": live.index, "position": live["position"].values,
                                        "hedge_ratio": live["hedge_ratio"].values,
                                        "net_return": live["net_return"].values}))

        last = res.iloc[-1]
        z = float(last["zscore"])
        signal_rows.append({"pair": name, "date": res.index[-1], "spread": float(last["spread"]),
                            "zscore": z, "signal": 1 if z < -ENTRY_Z else (-1 if z > ENTRY_Z else 0)})

    pd.concat(history).assign(date=lambda d: pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")) \
        .to_csv(DATA_DIR / "pair_history.csv", index=False)
    added = append_only(DATA_DIR / "paper_portfolio.csv", pd.concat(paper_rows, ignore_index=True))
    append_only(DATA_DIR / "daily_signals.csv", pd.DataFrame(signal_rows))
    log(f"Paper portfolio: {added} new rows")

    meta = {"last_price_date": str(prices.index[-1].date()), "go_live": str(GO_LIVE.date()),
            "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "cost_bps": COST_BPS,
            "entry_z": ENTRY_Z, "exit_z": EXIT_Z, "z_window": Z_WINDOW,
            "pairs": [f"{a}/{b}" for a, b in SELECTED_PAIRS]}
    (DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    log("Done")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FAILED: {e}")
        sys.exit(1)        # a failed run writes nothing and shows as a red X in the Actions tab

"""
mock_data.py
------------
Generates realistic synthetic price data for testing when Yahoo Finance
is unavailable (e.g., offline, restricted environments).

Uses a correlated Geometric Brownian Motion (GBM) model calibrated to
approximate realistic asset return characteristics for the 6-asset portfolio.

Usage
-----
    from mock_data import generate_mock_prices
    prices = generate_mock_prices()
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── Realistic calibration parameters ─────────────────────────────────────────
# Approximate annualised values (2018-2024 ballpark)

PARAMS = {
    #           mu (ann.)   sigma (ann.)
    "SPY":  (  0.12,        0.18 ),
    "QQQ":  (  0.17,        0.22 ),
    "TLT":  ( -0.01,        0.15 ),
    "LQD":  (  0.02,        0.08 ),
    "HYG":  (  0.04,        0.09 ),
    "GLD":  (  0.07,        0.14 ),
}

# Approximate correlation matrix (2018-2024)
CORR = np.array([
    #SPY   QQQ    TLT    LQD    HYG    GLD
    [1.00,  0.92, -0.18,  0.10,  0.55, -0.02],  # SPY
    [0.92,  1.00, -0.22,  0.05,  0.48, -0.05],  # QQQ
    [-0.18, -0.22, 1.00,  0.82, -0.05,  0.18],  # TLT
    [0.10,  0.05,  0.82,  1.00,  0.42,  0.15],  # LQD
    [0.55,  0.48, -0.05,  0.42,  1.00,  0.02],  # HYG
    [-0.02, -0.05, 0.18,  0.15,  0.02,  1.00],  # GLD
])

TICKERS = list(PARAMS.keys())


def generate_mock_prices(
    start: str = "2018-01-01",
    end: str = "2024-12-31",
    seed: int = 42,
    save_to_data: bool = True,
) -> pd.DataFrame:
    """
    Simulate daily adjusted closing prices using correlated GBM.

    Parameters
    ----------
    start, end : str  – date range
    seed       : int  – random seed
    save_to_data : bool – save to data/prices.csv (replaces real data file)

    Returns
    -------
    pd.DataFrame  shape (T, 6)  – simulated prices indexed by business days
    """
    rng = np.random.default_rng(seed)

    # Business day trading dates
    dates = pd.bdate_range(start=start, end=end)
    T = len(dates)
    dt = 1 / 252  # daily

    # Build covariance matrix from correlations and annualised vols
    sigmas = np.array([PARAMS[t][1] for t in TICKERS])
    mus    = np.array([PARAMS[t][0] for t in TICKERS])

    # Daily cov = daily_vol @ CORR @ daily_vol (daily vols)
    daily_vols = sigmas * np.sqrt(dt)
    cov_daily  = np.diag(daily_vols) @ CORR @ np.diag(daily_vols)

    # Cholesky for correlated shocks
    L = np.linalg.cholesky(cov_daily)

    # Simulate log returns: dX = (mu - 0.5 sigma^2) dt + sigma dW
    drift  = (mus - 0.5 * sigmas ** 2) * dt             # (N,)
    shocks = rng.standard_normal((T, len(TICKERS)))      # (T, N)
    log_returns = drift + shocks @ L.T                   # (T, N)

    # Add a COVID crash (Feb 19 – Mar 23, 2020) manually
    covid_start = pd.Timestamp("2020-02-19")
    covid_end   = pd.Timestamp("2020-03-23")
    covid_mask  = (dates >= covid_start) & (dates <= covid_end)
    n_covid = covid_mask.sum()
    # Equity: extra -1.5% / day  |  Bonds: extra +0.3% / day  |  Gold: flat
    crash_shocks = np.array([-0.015, -0.018, 0.003, 0.001, -0.012, 0.001])
    log_returns[covid_mask] += crash_shocks

    # 2022 rate shock (full year): bond extra -0.05% / day
    rate_mask = (dates.year == 2022)
    log_returns[rate_mask] += np.array([0.0, -0.001, -0.003, -0.002, -0.001, 0.001])

    # Build price paths (starting at round numbers)
    S0 = np.array([300., 250., 140., 120., 80., 130.])
    log_price_paths = np.log(S0) + np.cumsum(log_returns, axis=0)
    price_paths = np.exp(log_price_paths)

    prices = pd.DataFrame(price_paths, index=dates, columns=TICKERS)

    if save_to_data:
        data_dir = Path(__file__).parent.parent / "data"
        data_dir.mkdir(exist_ok=True)
        prices.to_csv(data_dir / "prices.csv")
        print(f"[mock_data] Saved {T} rows of simulated prices to data/prices.csv")

    return prices


if __name__ == "__main__":
    prices = generate_mock_prices()
    print(prices.tail())
    print(f"\nShape: {prices.shape}")
    print(f"Date range: {prices.index[0].date()} to {prices.index[-1].date()}")

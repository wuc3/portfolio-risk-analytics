"""
data_loader.py
--------------
Downloads and preprocesses historical price data for the risk analytics portfolio.
Assets: SPY, QQQ, TLT, LQD, HYG, GLD
"""

import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path

# ── Configuration ────────────────────────────────────────────────────────────

TICKERS = ["SPY", "QQQ", "TLT", "LQD", "HYG", "GLD"]

WEIGHTS = {
    "SPY": 0.25,
    "QQQ": 0.15,
    "TLT": 0.20,
    "LQD": 0.15,
    "HYG": 0.10,
    "GLD": 0.15,
}

START_DATE = "2018-01-01"
END_DATE   = "2024-12-31"

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


# ── Download ──────────────────────────────────────────────────────────────────

def download_prices(
    tickers: list[str] = TICKERS,
    start: str = START_DATE,
    end: str = END_DATE,
    cache: bool = True,
    use_mock_if_unavailable: bool = True,
) -> pd.DataFrame:
    """
    Download adjusted closing prices from Yahoo Finance.
    Falls back to synthetic GBM data if the network is unavailable.

    Parameters
    ----------
    tickers  : list of str
    start, end : str  (YYYY-MM-DD)
    cache    : bool – save to data/ and reload on next call
    use_mock_if_unavailable : bool – fall back to mock_data.py on failure

    Returns
    -------
    pd.DataFrame  shape (T, N), columns = tickers, index = DatetimeIndex
    """
    cache_path = DATA_DIR / "prices.csv"

    if cache and cache_path.exists():
        prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if not prices.empty:
            print(f"[data_loader] Loaded cached prices from {cache_path}")
            return prices

    print(f"[data_loader] Downloading {tickers} from {start} to {end} ...")
    try:
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

        # yfinance returns MultiIndex columns when >1 ticker
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"]
        else:
            prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

        prices = prices[tickers]
        prices = prices.dropna(how="all")

        if prices.empty:
            raise ValueError("Downloaded prices are empty.")

        if cache:
            prices.to_csv(cache_path)
            print(f"[data_loader] Prices saved to {cache_path}")

        return prices

    except Exception as e:
        if use_mock_if_unavailable:
            print(f"[data_loader] Download failed ({e}). Falling back to synthetic mock data.")
            from mock_data import generate_mock_prices
            prices = generate_mock_prices(start=start, end=end, save_to_data=cache)
            return prices
        else:
            raise


# ── Returns ───────────────────────────────────────────────────────────────────

def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log returns.

    Returns
    -------
    pd.DataFrame  shape (T-1, N)
    """
    returns = np.log(prices / prices.shift(1)).dropna()
    return returns


# ── Portfolio returns ─────────────────────────────────────────────────────────

def compute_portfolio_returns(
    returns: pd.DataFrame,
    weights: dict[str, float] = WEIGHTS,
) -> pd.Series:
    """
    Compute weighted portfolio log returns.

    Parameters
    ----------
    returns : pd.DataFrame  – individual asset log returns
    weights : dict          – asset -> weight (must sum to 1)

    Returns
    -------
    pd.Series  – portfolio daily returns
    """
    w = pd.Series(weights).reindex(returns.columns)
    w /= w.sum()  # normalise in case weights don't sum to exactly 1
    port_returns = returns.dot(w)
    port_returns.name = "Portfolio"
    return port_returns


# ── Convenience ───────────────────────────────────────────────────────────────

def load_all(
    tickers: list[str] = TICKERS,
    weights: dict[str, float] = WEIGHTS,
    start: str = START_DATE,
    end: str = END_DATE,
    cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    One-shot loader.

    Returns
    -------
    prices          : pd.DataFrame  (T, N)
    asset_returns   : pd.DataFrame  (T-1, N)
    port_returns    : pd.Series     (T-1,)
    """
    prices        = download_prices(tickers, start, end, cache)
    asset_returns = compute_returns(prices)
    port_returns  = compute_portfolio_returns(asset_returns, weights)
    return prices, asset_returns, port_returns


# ── Quick sanity check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    prices, asset_rets, port_rets = load_all()
    print("\n── Prices (last 5 rows) ──")
    print(prices.tail())
    print("\n── Asset returns stats ──")
    print(asset_rets.describe().round(4))
    print("\n── Portfolio return stats ──")
    print(port_rets.describe().round(4))

"""
risk_metrics.py
---------------
Implements three VaR methods and Expected Shortfall for a portfolio.

Methods
-------
1. Historical VaR
2. Parametric (Delta-Normal) VaR
3. Monte Carlo VaR  (Cholesky decomposition)
4. Expected Shortfall (CVaR) for each method
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ── 1. Historical VaR & ES ────────────────────────────────────────────────────

def historical_var(
    returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """
    Historical VaR at a given confidence level.
    VaR is expressed as a positive number (loss).

    Parameters
    ----------
    returns    : pd.Series of portfolio daily log returns
    confidence : float, e.g. 0.95 for 95% VaR

    Returns
    -------
    float – VaR (positive = loss)
    """
    return float(-np.percentile(returns, (1 - confidence) * 100))


def historical_es(
    returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """
    Historical Expected Shortfall (CVaR).
    Mean of losses beyond the VaR threshold.
    """
    var = historical_var(returns, confidence)
    tail_losses = -returns[returns < -var]
    return float(tail_losses.mean()) if len(tail_losses) > 0 else var


# ── 2. Parametric (Delta-Normal) VaR & ES ────────────────────────────────────

def parametric_var(
    returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """
    Parametric VaR assuming normally distributed returns.
    VaR = -(mu + z * sigma)
    """
    mu    = returns.mean()
    sigma = returns.std(ddof=1)
    z     = stats.norm.ppf(1 - confidence)   # negative value
    return float(-(mu + z * sigma))


def parametric_es(
    returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """
    Parametric ES under normality assumption.
    ES = -(mu - sigma * phi(z) / (1 - c))
    where phi is the standard normal PDF.
    """
    mu    = returns.mean()
    sigma = returns.std(ddof=1)
    z     = stats.norm.ppf(1 - confidence)   # negative value, e.g. -1.645 at 95%
    # Truncated normal expectation: E[R | R < q] = mu - sigma * phi(z) / (1-c)
    # ES = -E[R | R < q] = -mu + sigma * phi(z) / (1-c)
    es    = -mu + sigma * stats.norm.pdf(z) / (1 - confidence)
    return float(es)


# ── 3. Monte Carlo VaR & ES ───────────────────────────────────────────────────

def monte_carlo_var(
    asset_returns: pd.DataFrame,
    weights: np.ndarray | pd.Series,
    confidence: float = 0.95,
    n_sims: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, np.ndarray]:
    """
    Monte Carlo VaR using Cholesky decomposition of the covariance matrix.

    Steps
    -----
    1. Estimate mean vector and covariance matrix from historical returns.
    2. Cholesky-decompose the covariance matrix.
    3. Simulate n_sims correlated return vectors.
    4. Compute simulated portfolio returns.
    5. Take the (1-c) percentile as VaR.

    Parameters
    ----------
    asset_returns : pd.DataFrame  – individual asset daily returns (T, N)
    weights       : array-like    – portfolio weights, length N
    confidence    : float
    n_sims        : int           – number of Monte Carlo simulations
    seed          : int           – random seed for reproducibility

    Returns
    -------
    var            : float       – Monte Carlo VaR (positive = loss)
    es             : float       – Monte Carlo ES
    sim_port_rets  : np.ndarray  – simulated portfolio returns (n_sims,)
    """
    rng = np.random.default_rng(seed)

    mu  = asset_returns.mean().values         # (N,)
    cov = asset_returns.cov().values          # (N, N)
    w   = np.asarray(weights, dtype=float)
    w   = w / w.sum()                         # normalise

    # Cholesky decomposition: cov = L @ L.T
    L = np.linalg.cholesky(cov)

    # Simulate: draw N(0,1) then transform
    Z              = rng.standard_normal((n_sims, len(mu)))   # (S, N)
    sim_asset_rets = mu + Z @ L.T                             # (S, N)
    sim_port_rets  = sim_asset_rets @ w                       # (S,)

    var = float(-np.percentile(sim_port_rets, (1 - confidence) * 100))
    es  = float(-sim_port_rets[sim_port_rets < -var].mean())

    return var, es, sim_port_rets


# ── 4. Summary table ──────────────────────────────────────────────────────────

def var_summary(
    port_returns: pd.Series,
    asset_returns: pd.DataFrame,
    weights: np.ndarray | pd.Series,
    confidences: list[float] = [0.95, 0.99],
    n_sims: int = 10_000,
) -> pd.DataFrame:
    """
    Compute VaR and ES across all three methods and multiple confidence levels.

    Returns
    -------
    pd.DataFrame with columns: Method | Confidence | VaR | ES
    """
    rows = []

    for c in confidences:
        h_var = historical_var(port_returns, c)
        h_es  = historical_es(port_returns, c)
        rows.append({"Method": "Historical",  "Confidence": c, "VaR": h_var, "ES": h_es})

        p_var = parametric_var(port_returns, c)
        p_es  = parametric_es(port_returns, c)
        rows.append({"Method": "Parametric",  "Confidence": c, "VaR": p_var, "ES": p_es})

        mc_var, mc_es, _ = monte_carlo_var(asset_returns, weights, c, n_sims)
        rows.append({"Method": "Monte Carlo", "Confidence": c, "VaR": mc_var, "ES": mc_es})

    df = pd.DataFrame(rows)
    df["VaR (%)"] = (df["VaR"] * 100).round(4)
    df["ES (%)"]  = (df["ES"]  * 100).round(4)
    return df[["Method", "Confidence", "VaR (%)", "ES (%)"]]


if __name__ == "__main__":
    # Quick smoke test with synthetic data
    rng = np.random.default_rng(0)
    fake_asset_rets = pd.DataFrame(
        rng.multivariate_normal(
            mean=np.zeros(6),
            cov=np.diag([0.0001] * 6),
            size=1000,
        ),
        columns=["SPY", "QQQ", "TLT", "LQD", "HYG", "GLD"],
    )
    w = np.array([0.25, 0.15, 0.20, 0.15, 0.10, 0.15])
    port = fake_asset_rets.dot(w)

    summary = var_summary(port, fake_asset_rets, w)
    print(summary.to_string(index=False))

"""
pca_analysis.py
---------------
PCA-based risk factor decomposition for the multi-asset portfolio.

Workflow
--------
1. Standardise asset returns and fit PCA.
2. Interpret principal components (latent risk factors).
3. Decompose portfolio variance into factor contributions.
4. Compute Factor VaR: how much of portfolio VaR comes from each PC.

All functions return both numeric results and plotting-ready DataFrames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ── Core PCA fit ──────────────────────────────────────────────────────────────

def fit_pca(
    asset_returns: pd.DataFrame,
    n_components: int | None = None,
    standardise: bool = True,
) -> tuple[PCA, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Fit PCA on asset returns.

    Parameters
    ----------
    asset_returns : pd.DataFrame  shape (T, N)
    n_components  : int or None   – number of PCs to keep (None = keep all)
    standardise   : bool          – standardise returns before PCA
                                    (recommended: removes vol scale differences)

    Returns
    -------
    pca        : sklearn PCA object
    X_scaled   : np.ndarray  – standardised returns (T, N)
    loadings   : pd.DataFrame – factor loadings (N, K), columns = PC1..PCK
    scores     : pd.DataFrame – factor scores (T, K), daily return on each PC
    """
    X = asset_returns.values
    tickers = asset_returns.columns.tolist()

    if standardise:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X.copy()

    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X_scaled)

    scores_arr = pca.transform(X_scaled)  # (T, K)

    k = pca.n_components_
    pc_names  = [f"PC{i+1}" for i in range(k)]

    loadings = pd.DataFrame(
        pca.components_.T,  # (N, K)
        index=tickers,
        columns=pc_names,
    )

    scores = pd.DataFrame(
        scores_arr,
        index=asset_returns.index,
        columns=pc_names,
    )

    return pca, X_scaled, loadings, scores


# ── Variance explained ────────────────────────────────────────────────────────

def explained_variance_df(pca: PCA) -> pd.DataFrame:
    """
    Returns a DataFrame of variance explained by each PC.

    Columns: PC | Explained Var (%) | Cumulative (%)
    """
    evr = pca.explained_variance_ratio_ * 100
    cum = np.cumsum(evr)
    k   = len(evr)

    df = pd.DataFrame({
        "PC":                [f"PC{i+1}" for i in range(k)],
        "Explained Var (%)": evr.round(2),
        "Cumulative (%)":    cum.round(2),
    })
    return df


# ── Portfolio variance decomposition ─────────────────────────────────────────

def portfolio_variance_decomposition(
    loadings: pd.DataFrame,
    weights: np.ndarray | pd.Series,
    pca: PCA,
) -> pd.DataFrame:
    """
    Decompose portfolio variance into contributions from each PC.

    Method
    ------
    Portfolio return ≈ sum_k  beta_k * PC_k + residual
    where beta_k = w' @ loading_k  (portfolio's exposure to PC k)

    Portfolio variance = sum_k  beta_k^2 * Var(PC_k) + Var(residual)

    Returns
    -------
    pd.DataFrame with columns: PC | Beta | PC_Variance | Contribution | Share (%)
    """
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()

    pc_names  = loadings.columns.tolist()
    pc_vars   = pca.explained_variance_   # variance of each PC (in standardised space)

    rows = []
    for i, pc in enumerate(pc_names):
        beta   = float(w @ loadings[pc].values)   # portfolio loading on this PC
        contrib = beta**2 * pc_vars[i]
        rows.append({"PC": pc, "Beta": beta, "PC_Variance": pc_vars[i], "Contribution": contrib})

    df = pd.DataFrame(rows)
    total = df["Contribution"].sum()
    df["Share (%)"] = (df["Contribution"] / total * 100).round(2)
    return df


# ── Factor VaR ───────────────────────────────────────────────────────────────

def factor_var(
    scores: pd.DataFrame,
    loadings: pd.DataFrame,
    weights: np.ndarray | pd.Series,
    confidence: float = 0.99,
    asset_returns: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Compute Factor VaR: the portfolio VaR attributable to each PC.

    We scale PC scores by the portfolio's beta on each PC to obtain
    the portion of portfolio return explained by that factor, then
    take the Historical VaR of that component.

    Parameters
    ----------
    scores         : pd.DataFrame  (T, K) – PC scores
    loadings       : pd.DataFrame  (N, K) – factor loadings
    weights        : array-like    (N,)   – portfolio weights
    confidence     : float
    asset_returns  : pd.DataFrame (optional) – used to compute residual

    Returns
    -------
    pd.DataFrame with columns: PC | Beta | Factor_VaR (%) | Share of Total VaR (%)
    """
    from risk_metrics import historical_var

    w = np.asarray(weights, dtype=float)
    w = w / w.sum()

    rows = []
    for pc in scores.columns:
        beta        = float(w @ loadings[pc].values)
        factor_ret  = scores[pc] * beta          # this PC's contribution to portfolio return
        f_var       = historical_var(factor_ret, confidence)
        rows.append({"PC": pc, "Beta": round(beta, 4), "Factor_VaR (%)": round(f_var * 100, 4)})

    df = pd.DataFrame(rows)
    total_factor_var = df["Factor_VaR (%)"].sum()
    df["Share of Factor VaR (%)"] = (df["Factor_VaR (%)"] / total_factor_var * 100).round(2)
    return df


# ── Economic interpretation helper ───────────────────────────────────────────

def label_components(
    loadings: pd.DataFrame,
    n_top: int = 3,
) -> pd.DataFrame:
    """
    For each PC, list the top N assets by absolute loading value.
    Helps with economic interpretation.

    Returns
    -------
    pd.DataFrame with PC | Top Assets | Interpretation hint
    """
    rows = []
    for pc in loadings.columns:
        col = loadings[pc].abs().sort_values(ascending=False)
        top = col.head(n_top).index.tolist()
        signs = ['+' if loadings.loc[t, pc] > 0 else '-' for t in top]
        top_str = ", ".join(f"{s}{t}" for s, t in zip(signs, top))
        rows.append({"PC": pc, "Top Drivers": top_str})

    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from data_loader import load_all, WEIGHTS

    _, asset_returns, _ = load_all()
    w = np.array(list(WEIGHTS.values()))

    pca, X_scaled, loadings, scores = fit_pca(asset_returns, n_components=4)

    print("\n── Explained Variance ──")
    print(explained_variance_df(pca).to_string(index=False))

    print("\n── Factor Loadings (Heatmap data) ──")
    print(loadings.round(3).to_string())

    print("\n── Portfolio Variance Decomposition ──")
    print(portfolio_variance_decomposition(loadings, w, pca).to_string(index=False))

    print("\n── Economic Labels ──")
    print(label_components(loadings).to_string(index=False))

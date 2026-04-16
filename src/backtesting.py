"""
backtesting.py
--------------
VaR Model Validation via Rolling Backtesting.

Implements:
  - Rolling window Historical VaR computation
  - Exceedance counting (violations where actual loss > predicted VaR)
  - Kupiec POF (Proportion of Failures) Test
  - Christoffersen Independence Test (bonus)

Reference
---------
Kupiec, P. (1995). "Techniques for Verifying the Accuracy of Risk
Measurement Models." Journal of Derivatives, 3(2), 73-84.
"""

import numpy as np
import pandas as pd
from scipy import stats
from risk_metrics import historical_var


# ── Rolling VaR ───────────────────────────────────────────────────────────────

def rolling_var(
    returns: pd.Series,
    window: int = 252,
    confidence: float = 0.99,
) -> pd.Series:
    """
    Compute rolling Historical VaR over a fixed lookback window.

    Parameters
    ----------
    returns    : pd.Series – portfolio daily returns
    window     : int       – rolling window in trading days
    confidence : float

    Returns
    -------
    pd.Series – rolling VaR (positive = loss magnitude), aligned with returns
    """
    rv = returns.rolling(window).apply(
        lambda x: historical_var(pd.Series(x), confidence), raw=False
    )
    rv.name = f"VaR_{int(confidence*100)}"
    return rv


# ── Exceedances ───────────────────────────────────────────────────────────────

def compute_exceedances(
    returns: pd.Series,
    var_series: pd.Series,
) -> pd.Series:
    """
    Binary series: 1 if daily loss exceeded VaR (violation), else 0.

    Returns
    -------
    pd.Series of {0, 1}
    """
    # Violation: actual return is BELOW the negative-VaR threshold
    violations = (returns < -var_series).astype(int)
    violations.name = "violation"
    return violations.dropna()


# ── Kupiec POF Test ───────────────────────────────────────────────────────────

def kupiec_test(
    violations: pd.Series,
    confidence: float = 0.99,
) -> dict:
    """
    Kupiec Proportion of Failures (POF) Test.

    H0: actual violation rate = expected rate (1 - confidence)
    H1: actual violation rate ≠ expected rate

    Test statistic: LR_pof ~ chi-squared(1) under H0

    Parameters
    ----------
    violations : pd.Series of {0, 1}
    confidence : float – VaR confidence level used to generate the violations

    Returns
    -------
    dict with keys: n_obs, n_violations, actual_rate, expected_rate,
                    lr_stat, p_value, reject_h0
    """
    T  = len(violations)
    x  = violations.sum()          # number of violations
    p  = 1 - confidence            # expected violation rate
    p_hat = x / T                  # actual violation rate

    if x == 0 or x == T:
        # Degenerate: set LR to 0 (perfect or total failure)
        lr_stat = 0.0
    else:
        # Log-likelihood ratio
        lr_stat = -2 * (
            x * np.log(p / p_hat) + (T - x) * np.log((1 - p) / (1 - p_hat))
        )

    p_value  = 1 - stats.chi2.cdf(lr_stat, df=1)
    reject   = p_value < 0.05   # reject H0 at 5% significance

    return {
        "n_observations":    T,
        "n_violations":      int(x),
        "actual_rate (%)":   round(p_hat * 100, 3),
        "expected_rate (%)": round(p * 100, 3),
        "LR_stat":           round(lr_stat, 4),
        "p_value":           round(p_value, 4),
        "reject_H0 (5%)":    reject,
        "verdict":           "❌ Model fails backtesting" if reject else "✅ Model passes backtesting",
    }


# ── Christoffersen Independence Test ─────────────────────────────────────────

def christoffersen_test(violations: pd.Series) -> dict:
    """
    Christoffersen (1998) Independence Test.
    Tests whether violations are serially independent (no clustering).

    H0: violations are independent (no clustering)
    H1: violations are clustered

    Parameters
    ----------
    violations : pd.Series of {0, 1}

    Returns
    -------
    dict with lr_stat, p_value, reject_H0
    """
    v = violations.values
    T = len(v)

    # Transition counts
    n00 = ((v[:-1] == 0) & (v[1:] == 0)).sum()  # 0 -> 0
    n01 = ((v[:-1] == 0) & (v[1:] == 1)).sum()  # 0 -> 1
    n10 = ((v[:-1] == 1) & (v[1:] == 0)).sum()  # 1 -> 0
    n11 = ((v[:-1] == 1) & (v[1:] == 1)).sum()  # 1 -> 1

    # Transition probabilities
    p01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0
    p11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
    p_hat = (n01 + n11) / T

    if p01 in (0, 1) or p11 in (0, 1) or p_hat in (0, 1):
        lr_stat = 0.0
    else:
        lr_stat = -2 * (
            (n00 + n10) * np.log(1 - p_hat)
            + (n01 + n11) * np.log(p_hat)
            - n00 * np.log(1 - p01)
            - n01 * np.log(p01)
            - n10 * np.log(1 - p11)
            - n11 * np.log(p11)
        )

    p_value = 1 - stats.chi2.cdf(lr_stat, df=1)

    return {
        "transition_prob_01": round(p01, 4),   # P(violation | no prior violation)
        "transition_prob_11": round(p11, 4),   # P(violation | prior violation)
        "LR_stat":            round(lr_stat, 4),
        "p_value":            round(p_value, 4),
        "reject_H0 (5%)":     p_value < 0.05,
        "verdict": "❌ Violations are clustered" if p_value < 0.05 else "✅ Violations are independent",
    }


# ── Full backtest report ──────────────────────────────────────────────────────

def run_backtest(
    returns: pd.Series,
    window: int = 252,
    confidence: float = 0.99,
) -> dict:
    """
    End-to-end backtest: rolling VaR → violations → Kupiec + Christoffersen.

    Returns
    -------
    dict with keys: rv (rolling VaR series), violations, kupiec, christoffersen
    """
    rv         = rolling_var(returns, window, confidence)
    violations = compute_exceedances(returns, rv)
    kupiec     = kupiec_test(violations, confidence)
    christo    = christoffersen_test(violations)

    return {
        "rolling_var":       rv,
        "violations":        violations,
        "kupiec":            kupiec,
        "christoffersen":    christo,
    }


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from data_loader import load_all

    _, _, port_returns = load_all()
    result = run_backtest(port_returns, window=252, confidence=0.99)

    print("\n── Kupiec POF Test (99% VaR) ──")
    for k, v in result["kupiec"].items():
        print(f"  {k:<25} {v}")

    print("\n── Christoffersen Independence Test ──")
    for k, v in result["christoffersen"].items():
        print(f"  {k:<30} {v}")

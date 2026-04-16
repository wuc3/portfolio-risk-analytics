"""
stress_test.py
--------------
Historical scenario stress testing for the multi-asset portfolio.

Three scenarios use actual observed returns over defined crisis windows,
showing exactly what the portfolio would have experienced.

Scenarios
---------
1. COVID Crash      – Feb 19 to Mar 23, 2020
2. 2022 Rate Shock  – Jan 03 to Dec 30, 2022
3. GFC              – Sep 01 to Nov 28, 2008  (if data available)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── Scenario definitions ──────────────────────────────────────────────────────

SCENARIOS = {
    "COVID Crash (Feb–Mar 2020)": {
        "start": "2020-02-19",
        "end":   "2020-03-23",
        "description": "Global pandemic shock; equities collapsed, credit spreads spiked.",
    },
    "2022 Rate Shock": {
        "start": "2022-01-03",
        "end":   "2022-12-30",
        "description": "Fed hiking cycle; bonds sold off sharply, growth equities fell.",
    },
    "GFC (Sep–Nov 2008)": {
        "start": "2008-09-01",
        "end":   "2008-11-28",
        "description": "Lehman collapse; systematic deleveraging across all asset classes.",
    },
}


# ── Core stress test ──────────────────────────────────────────────────────────

def run_scenario(
    prices: pd.DataFrame,
    asset_returns: pd.DataFrame,
    weights: dict | pd.Series,
    scenario_name: str,
    scenario: dict,
) -> dict | None:
    """
    Compute portfolio P&L and asset-level attribution for one scenario.

    Returns None if the scenario dates are outside the available data range.
    """
    start = pd.Timestamp(scenario["start"])
    end   = pd.Timestamp(scenario["end"])

    if start < asset_returns.index[0] or end > asset_returns.index[-1]:
        return None   # data doesn't cover this period

    # Filter returns to scenario window
    ret_mask = (asset_returns.index >= start) & (asset_returns.index <= end)
    px_mask  = (prices.index >= start)         & (prices.index <= end)
    w        = pd.Series(weights) if not isinstance(weights, pd.Series) else weights
    w        = w / w.sum()

    period_rets  = asset_returns[ret_mask]
    n_days       = len(period_rets)

    # Cumulative asset returns over scenario
    cum_asset    = (1 + period_rets).prod() - 1     # simple return
    portfolio_pl = float(cum_asset.dot(w))

    # Per-asset P&L contribution (weight × cumulative return)
    asset_contrib = (cum_asset * w).sort_values()

    # Peak-to-trough drawdown during scenario
    prices_window   = prices[px_mask]
    port_idx        = (prices_window / prices_window.iloc[0]).dot(w)
    peak            = port_idx.cummax()
    drawdown        = (port_idx - peak) / peak
    max_dd          = float(drawdown.min())

    return {
        "scenario":          scenario_name,
        "description":       scenario["description"],
        "start":             start.date(),
        "end":               end.date(),
        "n_trading_days":    n_days,
        "portfolio_pl (%)":  round(portfolio_pl * 100, 2),
        "max_drawdown (%)":  round(max_dd * 100, 2),
        "asset_contrib":     asset_contrib,           # pd.Series
        "daily_returns":     period_rets.dot(w.reindex(period_rets.columns)),  # pd.Series of port daily rets
    }


def run_all_scenarios(
    prices: pd.DataFrame,
    asset_returns: pd.DataFrame,
    weights: dict | pd.Series,
    scenarios: dict = SCENARIOS,
) -> list[dict]:
    """
    Run all defined scenarios.

    Returns
    -------
    List of result dicts (None entries are dropped).
    """
    results = []
    for name, cfg in scenarios.items():
        r = run_scenario(prices, asset_returns, weights, name, cfg)
        if r is not None:
            results.append(r)
        else:
            print(f"[stress_test] Skipped '{name}' — outside data range.")
    return results


def results_to_summary_df(results: list[dict]) -> pd.DataFrame:
    """
    Convert scenario results list into a clean summary DataFrame.
    """
    rows = []
    for r in results:
        rows.append({
            "Scenario":             r["scenario"],
            "Period":               f"{r['start']} to {r['end']}",
            "Trading Days":         r["n_trading_days"],
            "Portfolio P&L (%)":    r["portfolio_pl (%)"],
            "Max Drawdown (%)":     r["max_drawdown (%)"],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from data_loader import load_all, WEIGHTS

    prices, asset_returns, port_returns = load_all()
    results = run_all_scenarios(prices, asset_returns, WEIGHTS)

    print("\n── Stress Test Summary ──")
    print(results_to_summary_df(results).to_string(index=False))

    print("\n── Asset Contributions per Scenario ──")
    for r in results:
        print(f"\n{r['scenario']}")
        print(r["asset_contrib"].apply(lambda x: f"{x*100:+.2f}%").to_string())

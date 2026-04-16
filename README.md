# Portfolio Risk Analytics Framework

A Python-based market risk analytics system for a 6-asset multi-class portfolio, covering **VaR measurement**, **model validation**, **PCA factor decomposition**, and **historical stress testing** — replicating the core workflow of a sell-side or buy-side risk team.

**Tools**: Python · NumPy · Pandas · SciPy · scikit-learn · Matplotlib · yfinance

---

## Portfolio

| Asset | Ticker | Class | Weight |
|-------|--------|-------|--------|
| S&P 500 ETF | SPY | Equity | 25% |
| Nasdaq 100 ETF | QQQ | Equity (Growth) | 15% |
| 20+ Yr Treasury ETF | TLT | Rates | 20% |
| Investment Grade Corp | LQD | Credit | 15% |
| High Yield Corp | HYG | Credit (HY) | 10% |
| Gold ETF | GLD | Safe Haven | 15% |

Data: daily adjusted close prices 2018–2024 via `yfinance`.

---

## Module 1 · Portfolio Construction & Exploratory Analysis

Normalised price performance across all 6 assets, with correlation heatmap to assess diversification.

![Normalised Prices](reports/01_normalised_prices.png)

![Correlation Heatmap](reports/01_correlation_heatmap.png)

**Key observations:**
- SPY–QQQ correlation = **0.91** (equity co-movement)
- TLT–LQD correlation = **0.83** (duration factor)
- GLD shows near-zero correlation with equities — effective diversifier
- SPY–TLT correlation = **-0.19** (stock-bond diversification breaks down post-2022)

---

## Module 2 · VaR & Expected Shortfall

Three methods implemented and compared at 95% and 99% confidence:

| Method | Approach |
|--------|----------|
| **Historical** | Empirical return distribution percentile |
| **Parametric** | Delta-Normal (mean + z × σ, assumes normality) |
| **Monte Carlo** | Cholesky-decomposed correlated simulation (10,000 paths) |

![VaR Distributions](reports/02_var_distributions.png)

> **Parametric VaR (1.32%) < Historical VaR (1.36%)** at 99% — confirming that real return distributions have fat tails that the normal assumption underestimates. Historical and Monte Carlo methods better capture tail risk.

![Rolling VaR](reports/02_rolling_var.png)

Rolling 252-day VaR reveals distinct risk regimes: volatility spikes during COVID (2020) and the 2022 rate shock are clearly visible.

---

## Module 3 · VaR Backtesting

Rolling out-of-sample validation using **Kupiec POF Test** and **Christoffersen Independence Test**.

![Backtesting](reports/03_backtesting.png)

| Metric | Value |
|--------|-------|
| Observations | 1,574 |
| Violations (99% VaR) | 20 |
| Actual violation rate | 1.27% |
| Expected rate | 1.00% |
| Kupiec p-value | > 0.05 |
| Model verdict | ✅ Passes backtesting |

The cumulative violation count tracks closely to the expected 1% rate, confirming the model is well-calibrated. The cluster of violations in early 2020 (COVID crash) is expected and consistent with a once-in-a-decade tail event.

---

## Module 4 · PCA Risk Factor Decomposition

PCA applied to standardised asset returns to identify latent market risk factors driving portfolio variance.

![Scree Plot](reports/04_scree_plot.png)

**PC1 + PC2 explain 72% of total portfolio variance.** Four components explain 97.6%.

![Factor Loadings](reports/04_factor_loadings.png)

| Component | Top Drivers | Economic Interpretation |
|-----------|------------|------------------------|
| **PC1** (39.2%) | SPY, QQQ, HYG | Equity / Risk-On Factor |
| **PC2** (33.0%) | TLT, LQD | Duration / Rates Factor |
| **PC3** (15.5%) | GLD | Safe Haven Factor |
| **PC4** (9.9%) | HYG vs TLT | Credit Spread Factor |

![Variance Decomposition](reports/04_variance_decomp.png)

Portfolio variance is roughly equally split between equity risk (PC1: 47%) and rate risk (PC2: 46%), with minimal residual exposure — a direct implication for hedging strategy.

![PC Scores](reports/04_pc_scores.png)

PC1 (Risk-On) and PC2 (Rates) score time series clearly identify key market regimes: the COVID risk-off shock (2020) and the 2022 rate hiking cycle are both prominently visible.

---

## Module 5 · Historical Scenario Stress Testing

Portfolio P&L simulated over two real market crises using actual observed asset returns.

![Scenario NAV](reports/05_scenario_nav.png)

| Scenario | Period | Portfolio P&L | Max Drawdown |
|----------|--------|--------------|--------------|
| COVID Crash | Feb 19 – Mar 23, 2020 | **-16.1%** | -15.6% |
| 2022 Rate Shock | Jan – Dec 2022 | **-10.7%** | -15.2% |

![Asset Attribution](reports/05_asset_attribution.png)

**COVID crash**: losses driven by SPY (-8.6%) and QQQ (-6.1%); TLT provided partial offset (+0.8%) — equity factor (PC1) dominated.

**2022 Rate Shock**: losses driven by TLT (-12.2%) and LQD (-6.1%); SPY partially offset (+6.8%) — rate factor (PC2) dominated. A stark contrast in which risk factor materialised.

![PCA Stress Attribution](reports/05_pca_stress_attribution.png)

PCA factor attribution confirms that different crises are driven by different latent factors, validating the decomposition framework as a practical risk monitoring tool.

---

## Project Structure

```
portfolio-risk-analytics/
├── notebooks/
│   ├── 01_portfolio_setup.ipynb    # Data, exploration, summary stats
│   ├── 02_var_es.ipynb             # VaR & ES (3 methods)
│   ├── 03_backtesting.ipynb        # Kupiec + Christoffersen tests
│   ├── 04_pca_attribution.ipynb    # PCA factor decomposition
│   └── 05_stress_testing.ipynb     # Historical scenario analysis
├── src/
│   ├── data_loader.py              # yfinance download + mock fallback
│   ├── risk_metrics.py             # VaR / ES (Historical, Parametric, MC)
│   ├── backtesting.py              # Rolling backtest + statistical tests
│   ├── pca_analysis.py             # PCA decomposition + Factor VaR
│   └── stress_test.py              # Historical scenario stress testing
├── reports/                        # Generated charts (all notebooks)
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/portfolio-risk-analytics
cd portfolio-risk-analytics
pip install -r requirements.txt
jupyter notebook
```

---

## Resume Bullets

- Built a portfolio risk analytics framework in Python across 6 multi-asset ETFs (2018–2024), computing Historical, Parametric, and Monte Carlo VaR/ES at 95%/99% confidence levels
- Validated VaR model accuracy via Kupiec POF and Christoffersen backtesting on rolling 252-day windows; model passed at 99% confidence with 1.27% actual violation rate
- Applied PCA to decompose portfolio risk into latent market factors; PC1 (equity) and PC2 (rates) jointly explained 72% of portfolio variance, with four components reaching 97.6%
- Stress-tested portfolio against COVID crash (-16.1%) and 2022 rate shock (-10.7%), identifying contrasting dominant risk factors (equity vs. duration) via PCA attribution

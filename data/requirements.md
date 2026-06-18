# Earnings Quality Scoring Algorithm — Requirements

## Overview

Design a **standardized quarterly Earnings Quality Score** for any given ticker (or set of tickers), computed as-of each earnings date over the last 10 years. The score must be **point-in-time**: at each earnings date, only data available up to and including that quarter is used — no future information leaks.

The output is a normalized score (0–100) per ticker per earnings date, suitable for ranking and cross-sectional comparison.

---

## Scoring Components

### A. Absolute Level vs Rolling Average (Beat/Miss)

| # | Metric | Definition |
|---|--------|------------|
| 1 | **EPS vs 8Q Rolling Avg** | Quarterly diluted EPS > trailing 8-quarter rolling average of EPS. Binary flag (1/0), also capture magnitude: `(EPS - rolling_avg) / abs(rolling_avg)`. |
| 2 | **Revenue vs 8Q Rolling Avg** | Quarterly revenue > trailing 8-quarter rolling average of revenue. Binary flag (1/0), also capture magnitude: `(Rev - rolling_avg) / abs(rolling_avg)`. |

### B. Year-over-Year Growth Direction

| # | Metric | Definition |
|---|--------|------------|
| 3 | **EPS YoY Growth % Positive** | `(EPS_Q - EPS_Q-4) / abs(EPS_Q-4) * 100`. Score 1 if positive, 0 if negative. Also store the raw YoY %. Guard against base effects: skip when `abs(EPS_Q-4) < 0.01 * abs(EPS_Q)` (near-zero denominator). |
| 4 | **Revenue YoY Growth % Positive** | `(Rev_Q - Rev_Q-4) / abs(Rev_Q-4) * 100`. Score 1 if positive, 0 if negative. Store raw YoY %. |

### C. Growth Acceleration (2-Quarter Trend)

| # | Metric | Definition |
|---|--------|------------|
| 5 | **EPS YoY % Accelerating (2Q)** | EPS YoY% for current quarter > EPS YoY% one quarter ago > EPS YoY% two quarters ago. Requires monotonically increasing YoY% over the last 3 available readings. Score 1 if accelerating, 0 otherwise. |
| 6 | **Revenue YoY % Accelerating (2Q)** | Revenue YoY% for current quarter > Revenue YoY% one quarter ago > Revenue YoY% two quarters ago. Same monotonic requirement. Score 1 if accelerating, 0 otherwise. |

### D. Margin Trends (2-Quarter Improvement)

| # | Metric | Definition |
|---|--------|------------|
| 7 | **Gross Margin % Positive & Increasing (2Q)** | `GM = Gross_Profit / Revenue * 100`. Conditions: (a) GM > 0, AND (b) GM_Q > GM_Q-1 > GM_Q-2 (increasing for 2 consecutive quarters). Score 1 if both conditions met, 0 otherwise. |
| 8 | **Operating Margin % Increasing (2Q)** | `OM = Operating_Income / Revenue * 100`. Condition: OM_Q > OM_Q-1 > OM_Q-2 (increasing for 2 consecutive quarters). Score 1 if met, 0 otherwise. Note: OM does not need to be positive — the trend direction matters. |

### E. Standardized Growth Metrics

| # | Metric | Definition |
|---|--------|------------|
| 9 | **Standardized EPS Growth** | `z_eps = (EPS_Q - EPS_Q-4) / std(EPS, trailing 8Q)`. Measures how many standard deviations the YoY change represents relative to recent EPS volatility. Clip to [-3, +3] for outlier control. |
| 10 | **Standardized Revenue Growth** | `z_rev = (Rev_Q - Rev_Q-4) / std(Revenue, trailing 8Q)`. Same logic as above. Clip to [-3, +3]. |

### F. Guidance Signals

| # | Metric | Definition |
|---|--------|------------|
| 11 | **EPS Guidance Raised/Lowered** | Compare company's next-quarter EPS guidance (if available) to prior consensus or prior guidance. Score: +1 if raised, 0 if maintained/unavailable, -1 if lowered. Source: analyst estimate revisions from yfinance or equivalent. |
| 12 | **Revenue Guidance Raised/Lowered** | Compare company's next-quarter revenue guidance to prior consensus or prior guidance. Score: +1 if raised, 0 if maintained/unavailable, -1 if lowered. |

---

## Composite Score Construction

### Step 1: Component Normalization

Each component is normalized to a [0, 1] scale:

- **Binary flags** (components 1–8): Already 0 or 1.
- **Standardized z-scores** (components 9–10): Map clipped [-3, +3] to [0, 1] via `(z + 3) / 6`.
- **Guidance signals** (components 11–12): Map {-1, 0, +1} to {0, 0.5, 1}.

### Step 2: Weighted Aggregation

| Component Group | Weight | Components |
|-----------------|--------|------------|
| Rolling Avg Beat | 15% | #1 EPS vs 8Q avg, #2 Rev vs 8Q avg |
| YoY Growth Direction | 15% | #3 EPS YoY+, #4 Rev YoY+ |
| Growth Acceleration | 20% | #5 EPS accel, #6 Rev accel |
| Margin Trends | 20% | #7 GM trend, #8 OM trend |
| Standardized Growth | 15% | #9 z-EPS, #10 z-Rev |
| Guidance | 15% | #11 EPS guidance, #12 Rev guidance |

Within each group, components are equally weighted (e.g., Rolling Avg Beat = 7.5% EPS + 7.5% Rev).

### Step 3: Final Score

```
Earnings_Quality_Score = sum(group_weight * mean(normalized_components_in_group)) * 100
```

Result: a score from 0 to 100, where higher = stronger earnings quality at that point in time.

---

## Point-in-Time Constraint

**Critical requirement**: The scoring system must be strictly causal / look-ahead-bias free.

- At each earnings date `t`, only quarters with `filing_date <= t` are used.
- Rolling averages (8Q) use the 8 most recent quarters available as of `t`.
- YoY comparisons use `Q` vs `Q-4` where both are available as of `t`.
- Guidance signals use estimates available as of earnings date `t`, not future revisions.
- No future earnings dates, prices, or analyst revisions inform the score at `t`.

---

## Data Sources (Inspired by growth-analyzer)

| Data | Source | Method |
|------|--------|--------|
| Quarterly EPS (diluted) | SEC EDGAR | `companyfacts` JSON → `EarningsPerShareDiluted` concept, `_extract_quarterly()` logic |
| Quarterly Revenue | SEC EDGAR | `companyfacts` JSON → `Revenues` / `RevenueFromContractWithCustomerExcludingAssessedTax` |
| Gross Profit | SEC EDGAR | `companyfacts` JSON → `GrossProfit` |
| Operating Income | SEC EDGAR | `companyfacts` JSON → `OperatingIncomeLoss` |
| Analyst Estimates / Guidance | yfinance | `.analyst_price_targets`, `.earnings_estimate`, `.revenue_estimate` |
| Earnings Dates | yfinance | `.earnings_dates` or SEC filing dates |
| CIK Lookup | SEC EDGAR | `company_tickers.json` with caching |

### Data Quality Rules (from growth-analyzer)
- Minimum 5 quarters required to compute any score; 8+ quarters for full scoring.
- Q4 values derived from FY total minus Q1+Q2+Q3 when only annual filing available.
- Deduplication by end date, preferring 10-K/10-Q over amendments.
- NaN handling: if diluted EPS missing, fall back to `NetIncome / SharesOutstanding`.
- Base-effect guard on YoY %: skip when denominator is near-zero.

---

## Output Schema

For each `(ticker, earnings_date)` pair:

```
{
  "ticker": "AAPL",
  "earnings_date": "2024-01-25",
  "fiscal_quarter": "Q1 FY2024",
  "score": 78.5,
  "grade": "A",
  "components": {
    "eps_vs_8q_avg": 1,
    "rev_vs_8q_avg": 1,
    "eps_yoy_positive": 1,
    "rev_yoy_positive": 1,
    "eps_yoy_accelerating": 0,
    "rev_yoy_accelerating": 1,
    "gm_positive_increasing": 1,
    "om_increasing": 0,
    "z_eps_growth": 0.72,
    "z_rev_growth": 0.65,
    "eps_guidance": 0.5,
    "rev_guidance": 1.0
  },
  "raw_values": {
    "eps": 2.18,
    "eps_yoy_pct": 16.2,
    "revenue": 119500000000,
    "rev_yoy_pct": 5.4,
    "gross_margin_pct": 45.9,
    "operating_margin_pct": 33.8,
    "z_eps": 1.32,
    "z_rev": 0.89
  }
}
```

### Grading Scale

| Grade | Score Range |
|-------|-------------|
| A | 75–100 |
| B | 60–74 |
| C | 45–59 |
| D | 30–44 |
| F | 0–29 |

---

## Implementation Notes

### Architecture (following growth-analyzer patterns)

1. **Data Layer**: SEC EDGAR fetcher with CIK caching + yfinance for estimates/dates.
2. **Computation Layer**: Pure functions for each of the 12 components, operating on pandas DataFrames.
3. **Scoring Layer**: Normalization + weighted aggregation → final score.
4. **Output Layer**: JSON/CSV export per ticker with full component breakdown.
5. **Batch Mode**: Process a list of tickers with timeout guards (inspired by `batch_backtest.py`).

### Key Patterns to Reuse from growth-analyzer

- `_extract_quarterly()` logic for SEC EDGAR quarterly data extraction (duration vs instant concepts, Q4 derivation).
- `_lookup_cik()` with caching for ticker-to-CIK resolution.
- Base-effect guards on YoY percentage calculations.
- Z-score normalization with clipping for outlier control.
- Rolling window computations with NaN-aware pandas operations.
- 8-quarter rolling average as the standard smoothing window.

### Tech Stack

- **Python 3.10+**
- **pandas** / **numpy** for data manipulation
- **scipy.stats** for statistical computations
- **requests** for SEC EDGAR API calls
- **yfinance** for market data and estimates
- **matplotlib** for optional visualization

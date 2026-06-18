"""
earnings_scorer.py — Point-in-Time Earnings Quality Scoring Algorithm

Computes a normalized Earnings Quality Score (0-100) for each earnings quarter
over the last 10 years, using 12 scoring components. Strictly causal: at each
earnings date, only data available up to that quarter is used.

Usage:
    python earnings_scorer.py
    python earnings_scorer.py AAPL GOOG AMZN
"""

import os
import sys
import json
import time
import warnings

import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import yfinance as yf

# Force UTF-8 stdout on Windows
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

warnings.filterwarnings("ignore", category=FutureWarning)


# =============================================================================
# Section 0 — Configuration & Constants
# =============================================================================

DEFAULT_TICKERS = ["NVDA", "PLTR", "MSFT", "JBLU"]
QUARTERS_NEEDED = 50  # ~12.5 years — enough for 10yr of scores + 8Q warmup
MIN_QUARTERS = 5
SCORE_START_IDX = 8   # need 8Q trailing history before first score

SEC_HEADERS = {"User-Agent": "EarningsGappers/1.0 research@example.com"}
_CIK_CACHE: dict = {}

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")

# Scoring weights by group
WEIGHTS = {
    "rolling_avg_beat": 0.15,   # components 1, 2
    "yoy_growth_dir":  0.15,    # components 3, 4
    "growth_accel":    0.20,    # components 5, 6
    "margin_trends":   0.20,    # components 7, 8
    "std_growth":      0.15,    # components 9, 10
    "surprise_trend":  0.15,    # components 11, 12 — beat-vs-avg trend
}


def _grade(score: float) -> str:
    if score >= 75: return "A"
    if score >= 60: return "B"
    if score >= 45: return "C"
    if score >= 30: return "D"
    return "F"


def _safe_round(val, decimals=2):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return round(float(val), decimals)


def _infer_fiscal_quarter(end_date: pd.Timestamp) -> str:
    month = end_date.month
    if month <= 3:   q = "Q1"
    elif month <= 6: q = "Q2"
    elif month <= 9: q = "Q3"
    else:            q = "Q4"
    return f"{q} FY{end_date.year}"


# =============================================================================
# Section 1 — SEC EDGAR Data Layer (reused from growth-analyzer)
# =============================================================================

def _lookup_cik(ticker):
    """Resolve ticker -> CIK via SEC company_tickers.json (cached)."""
    if not _CIK_CACHE:
        r = requests.get("https://www.sec.gov/files/company_tickers.json",
                         headers=SEC_HEADERS, timeout=15)
        r.raise_for_status()
        for v in r.json().values():
            _CIK_CACHE[v["ticker"].upper()] = v["cik_str"]
    return _CIK_CACHE.get(ticker.upper())


def _extract_quarterly(facts, concept, unit_key="USD", instant=False):
    """Extract single-quarter values from SEC EDGAR companyfacts.

    For duration concepts (income statement, cash flow):
      10-Q filings report single quarters directly (70-110 day periods).
      10-K filings report the full fiscal year (~360 days). Q4 is derived
      as: FY total - (Q1 + Q2 + Q3) for each fiscal year.

    For instant concepts (balance sheet):
      Each entry is a point-in-time snapshot with only an end date.
      We keep one value per quarter-end, preferring 10-Q/10-K filings.

    Returns list of (end_date, value) sorted by date, deduplicated.
    """
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    if concept not in us_gaap:
        return []

    units = us_gaap[concept].get("units", {})
    entries = units.get(unit_key, [])

    if instant:
        by_end = {}
        for d in entries:
            end = pd.Timestamp(d.get("end", ""))
            if pd.isna(end):
                continue
            form = d.get("form", "")
            priority = 2 if form == "10-K" else (1 if form == "10-Q" else 0)
            existing = by_end.get(end)
            if existing is None or priority >= existing[0]:
                by_end[end] = (priority, d["val"])
        result = {end: val for end, (_, val) in by_end.items()}
        return sorted(result.items(), key=lambda x: x[0])

    quarterly = []
    annual = []

    for d in entries:
        start = pd.Timestamp(d.get("start", ""))
        end = pd.Timestamp(d.get("end", ""))
        if pd.isna(start) or pd.isna(end):
            continue
        days = (end - start).days
        if 70 <= days <= 110:
            quarterly.append((start, end, d["val"]))
        elif 350 <= days <= 380:
            annual.append((start, end, d["val"]))

    # Deduplicate quarterly by end-date, keep last
    q_by_end = {}
    for start, end, val in sorted(quarterly, key=lambda x: x[1]):
        q_by_end[end] = (start, val)

    # Deduplicate annual by end-date, keep last
    a_by_end = {}
    for start, end, val in sorted(annual, key=lambda x: x[1]):
        a_by_end[end] = (start, val)

    # Derive Q4 from annual - sum(Q1,Q2,Q3) for each fiscal year
    for fy_end, (fy_start, fy_val) in a_by_end.items():
        q_in_fy = []
        for q_end, (q_start, q_val) in q_by_end.items():
            if q_start >= fy_start and q_end <= fy_end:
                q_in_fy.append((q_end, q_val))
        if len(q_in_fy) == 3:
            q_sum = sum(v for _, v in q_in_fy)
            q4_val = fy_val - q_sum
            if fy_end not in q_by_end:
                q_by_end[fy_end] = (max(q_in_fy, key=lambda x: x[0])[0], q4_val)

    result = {}
    for end, (start, val) in q_by_end.items():
        result[end] = val
    return sorted(result.items(), key=lambda x: x[0])


# =============================================================================
# Section 2 — yfinance Estimates Layer
# =============================================================================

def _fetch_estimates(ticker):
    """Fetch analyst estimates from yfinance for guidance signals."""
    estimates = {}
    try:
        tk = yf.Ticker(ticker)

        try:
            ee = tk.earnings_estimate
            if ee is not None and not ee.empty and "avg" in ee.columns:
                if "0q" in ee.index:
                    estimates["eps_current_q"] = ee.loc["0q", "avg"]
                if "+1q" in ee.index:
                    estimates["eps_next_q"] = ee.loc["+1q", "avg"]
        except Exception:
            pass

        try:
            re_ = tk.revenue_estimate
            if re_ is not None and not re_.empty and "avg" in re_.columns:
                if "0q" in re_.index:
                    estimates["rev_current_q"] = re_.loc["0q", "avg"]
                if "+1q" in re_.index:
                    estimates["rev_next_q"] = re_.loc["+1q", "avg"]
        except Exception:
            pass

    except Exception:
        pass
    return estimates


# =============================================================================
# Section 3 — Data Assembly
# =============================================================================

def fetch_quarterly_data(ticker, n_quarters=QUARTERS_NEEDED):
    """Fetch quarterly EPS, Revenue, Gross Profit, Operating Income from
    SEC EDGAR, and analyst estimates from yfinance.

    Returns (hist_df, estimates_dict) or (None, {}) on failure.
    """
    try:
        # Step 1: Resolve CIK
        cik = _lookup_cik(ticker)
        if not cik:
            print(f"  [{ticker}] CIK not found in SEC database.")
            return None, {}

        # Step 2: Fetch companyfacts
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"
        r = requests.get(url, headers=SEC_HEADERS, timeout=30)
        r.raise_for_status()
        facts = r.json()

        # Step 3: Extract quarterly series
        # Revenue — pick concept with the most recent data
        rev_candidates = [
            _extract_quarterly(facts, "Revenues"),
            _extract_quarterly(facts, "RevenueFromContractWithCustomerExcludingAssessedTax"),
            _extract_quarterly(facts, "RevenueFromContractWithCustomerIncludingAssessedTax"),
            _extract_quarterly(facts, "SalesRevenueNet"),
            _extract_quarterly(facts, "SalesRevenueGoodsNet"),
        ]
        rev_q = []
        for cand in rev_candidates:
            if cand and (not rev_q or cand[-1][0] > rev_q[-1][0]):
                rev_q = cand
        if not rev_q:
            print(f"  [{ticker}] No quarterly revenue data found in SEC EDGAR.")
            return None, {}

        # EPS (Diluted, fallback to Basic)
        eps_q = (_extract_quarterly(facts, "EarningsPerShareDiluted", "USD/shares") or
                 _extract_quarterly(facts, "EarningsPerShareBasic", "USD/shares"))

        # Net Income (fallback for EPS)
        ni_q = (_extract_quarterly(facts, "NetIncomeLoss") or
                _extract_quarterly(facts, "NetIncomeLossAvailableToCommonStockholdersBasic"))

        # Operating Income
        opinc_q = (_extract_quarterly(facts, "OperatingIncomeLoss") or
                   _extract_quarterly(facts, "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"))

        # Gross Profit
        gp_q = _extract_quarterly(facts, "GrossProfit")

        # Step 4: Build DataFrame
        def _to_series(pairs, name):
            if not pairs:
                return None
            s = pd.Series(dict(pairs), name=name)
            s.index = pd.to_datetime(s.index)
            return s.sort_index()

        revenue = _to_series(rev_q, "revenue")
        eps = _to_series(eps_q, "eps")
        net_income = _to_series(ni_q, "net_income")
        op_income = _to_series(opinc_q, "op_income")
        gross_profit = _to_series(gp_q, "gross_profit")

        # If no EPS, compute from Net Income / shares
        if eps is None and net_income is not None:
            try:
                tk = yf.Ticker(ticker)
                shares = tk.info.get("sharesOutstanding")
                if shares:
                    eps = net_income / shares
                    eps.name = "eps"
            except Exception:
                pass

        if eps is None:
            print(f"  [{ticker}] Cannot find or compute EPS.")
            return None, {}

        # Assemble DataFrame
        data = {"revenue": revenue, "eps": eps}
        if op_income is not None:
            data["op_income"] = op_income
        if gross_profit is not None:
            data["gross_profit"] = gross_profit

        df = pd.DataFrame(data)
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        # Drop rows where both core metrics are NaN
        df = df.dropna(subset=["revenue", "eps"], how="all")
        df = df.tail(n_quarters)

        if len(df) < MIN_QUARTERS:
            print(f"  [{ticker}] Only {len(df)} quarters available (need >= {MIN_QUARTERS}).")
            return None, {}

        # Step 5: Analyst Estimates
        estimates = _fetch_estimates(ticker)

        return df, estimates

    except Exception as e:
        print(f"  [{ticker}] Fetch error: {e}")
        return None, {}


# =============================================================================
# Section 4 — The 12 Component Functions
# =============================================================================

def _yoy_pct(series: pd.Series, idx: int):
    """Compute YoY% for value at position idx vs idx-4, with base-effect guard.
    Returns None if insufficient data or guard triggers."""
    if idx < 4 or idx >= len(series):
        return None
    current = series.iloc[idx]
    prior = series.iloc[idx - 4]
    if pd.isna(current) or pd.isna(prior):
        return None
    if prior == 0:
        return None
    if abs(prior) < 0.01 * abs(current):  # base-effect guard
        return None
    return (current - prior) / abs(prior) * 100


# Component 1: EPS vs 8Q Rolling Average
def comp_eps_vs_8q_avg(df: pd.DataFrame) -> dict:
    eps = df["eps"].dropna()
    if len(eps) < 9:
        return {"score": 0, "magnitude": None}
    trailing_8q = eps.iloc[-9:-1]
    avg = trailing_8q.mean()
    current = eps.iloc[-1]
    beat = 1 if current > avg else 0
    mag = (current - avg) / abs(avg) if avg != 0 else None
    return {"score": beat, "magnitude": mag, "raw_avg": avg}


# Component 2: Revenue vs 8Q Rolling Average
def comp_rev_vs_8q_avg(df: pd.DataFrame) -> dict:
    rev = df["revenue"].dropna()
    if len(rev) < 9:
        return {"score": 0, "magnitude": None}
    trailing_8q = rev.iloc[-9:-1]
    avg = trailing_8q.mean()
    current = rev.iloc[-1]
    beat = 1 if current > avg else 0
    mag = (current - avg) / abs(avg) if avg != 0 else None
    return {"score": beat, "magnitude": mag, "raw_avg": avg}


# Component 3: EPS YoY Growth Positive
def comp_eps_yoy_positive(df: pd.DataFrame) -> dict:
    eps = df["eps"].dropna()
    yoy = _yoy_pct(eps, len(eps) - 1)
    if yoy is None:
        return {"score": 0, "yoy_pct": None}
    return {"score": 1 if yoy > 0 else 0, "yoy_pct": yoy}


# Component 4: Revenue YoY Growth Positive
def comp_rev_yoy_positive(df: pd.DataFrame) -> dict:
    rev = df["revenue"].dropna()
    yoy = _yoy_pct(rev, len(rev) - 1)
    if yoy is None:
        return {"score": 0, "yoy_pct": None}
    return {"score": 1 if yoy > 0 else 0, "yoy_pct": yoy}


# Component 5: EPS YoY% Accelerating (2Q)
def comp_eps_yoy_accelerating(df: pd.DataFrame) -> dict:
    eps = df["eps"].dropna()
    n = len(eps)
    if n < 7:
        return {"score": 0}
    yoy_0 = _yoy_pct(eps, n - 1)
    yoy_1 = _yoy_pct(eps, n - 2)
    yoy_2 = _yoy_pct(eps, n - 3)
    if yoy_0 is None or yoy_1 is None or yoy_2 is None:
        return {"score": 0}
    accelerating = yoy_0 > yoy_1 > yoy_2
    return {"score": 1 if accelerating else 0,
            "yoy_readings": [yoy_2, yoy_1, yoy_0]}


# Component 6: Revenue YoY% Accelerating (2Q)
def comp_rev_yoy_accelerating(df: pd.DataFrame) -> dict:
    rev = df["revenue"].dropna()
    n = len(rev)
    if n < 7:
        return {"score": 0}
    yoy_0 = _yoy_pct(rev, n - 1)
    yoy_1 = _yoy_pct(rev, n - 2)
    yoy_2 = _yoy_pct(rev, n - 3)
    if yoy_0 is None or yoy_1 is None or yoy_2 is None:
        return {"score": 0}
    accelerating = yoy_0 > yoy_1 > yoy_2
    return {"score": 1 if accelerating else 0,
            "yoy_readings": [yoy_2, yoy_1, yoy_0]}


# Component 7: Gross Margin Positive & Increasing (2Q)
def comp_gm_positive_increasing(df: pd.DataFrame) -> dict:
    if "gross_profit" not in df.columns:
        return {"score": 0, "gm_current": None}
    gp = df["gross_profit"]
    rev = df["revenue"]
    # Need 3 recent quarters with both values
    valid = df[["gross_profit", "revenue"]].dropna()
    if len(valid) < 3:
        return {"score": 0, "gm_current": None}
    gm = (valid["gross_profit"] / valid["revenue"] * 100)
    gm_vals = gm.iloc[-3:]
    if len(gm_vals) < 3:
        return {"score": 0, "gm_current": None}
    g0, g1, g2 = gm_vals.iloc[0], gm_vals.iloc[1], gm_vals.iloc[2]
    positive = g2 > 0
    increasing = g2 > g1 > g0
    return {"score": 1 if (positive and increasing) else 0,
            "gm_current": float(g2)}


# Component 8: Operating Margin Increasing (2Q)
def comp_om_increasing(df: pd.DataFrame) -> dict:
    if "op_income" not in df.columns:
        return {"score": 0, "om_current": None}
    valid = df[["op_income", "revenue"]].dropna()
    if len(valid) < 3:
        return {"score": 0, "om_current": None}
    om = (valid["op_income"] / valid["revenue"] * 100)
    om_vals = om.iloc[-3:]
    if len(om_vals) < 3:
        return {"score": 0, "om_current": None}
    o0, o1, o2 = om_vals.iloc[0], om_vals.iloc[1], om_vals.iloc[2]
    increasing = o2 > o1 > o0
    return {"score": 1 if increasing else 0,
            "om_current": float(o2)}


# Component 9: Standardized EPS Growth
def comp_z_eps_growth(df: pd.DataFrame) -> dict:
    eps = df["eps"].dropna()
    n = len(eps)
    if n < 9:  # need 8Q trailing + current with YoY
        return {"score": 0.5, "z_raw": None}
    current = eps.iloc[-1]
    prior_yr = eps.iloc[-5] if n >= 5 else None
    if prior_yr is None or pd.isna(prior_yr) or pd.isna(current):
        return {"score": 0.5, "z_raw": None}
    change = current - prior_yr
    trailing_8q = eps.iloc[-9:-1]
    std = trailing_8q.std()
    if std < 1e-9:
        z = 0.0
    else:
        z = change / std
    z_clipped = np.clip(z, -3, 3)
    normalized = (z_clipped + 3) / 6
    return {"score": float(normalized), "z_raw": float(z_clipped)}


# Component 10: Standardized Revenue Growth
def comp_z_rev_growth(df: pd.DataFrame) -> dict:
    rev = df["revenue"].dropna()
    n = len(rev)
    if n < 9:
        return {"score": 0.5, "z_raw": None}
    current = rev.iloc[-1]
    prior_yr = rev.iloc[-5] if n >= 5 else None
    if prior_yr is None or pd.isna(prior_yr) or pd.isna(current):
        return {"score": 0.5, "z_raw": None}
    change = current - prior_yr
    trailing_8q = rev.iloc[-9:-1]
    std = trailing_8q.std()
    if std < 1e-9:
        z = 0.0
    else:
        z = change / std
    z_clipped = np.clip(z, -3, 3)
    normalized = (z_clipped + 3) / 6
    return {"score": float(normalized), "z_raw": float(z_clipped)}


# Component 11: EPS Surprise Trend
# Measures whether the EPS beat-vs-rolling-avg is widening (improving) or
# narrowing (deteriorating) over the last 3 quarters.  Fully historical —
# no analyst estimates needed.
def comp_eps_surprise_trend(df: pd.DataFrame) -> dict:
    eps = df["eps"].dropna()
    if len(eps) < 11:  # need 8Q avg window + 3 recent readings
        return {"score": 0.5, "trend": None}
    # Compute surprise = (actual - 8Q trailing avg) / |8Q avg| for last 3 qtrs
    surprises = []
    for offset in [1, 2, 3]:  # current, prev, 2-ago
        idx = len(eps) - offset
        if idx < 8:
            return {"score": 0.5, "trend": None}
        trailing = eps.iloc[idx - 8:idx].mean()
        actual = eps.iloc[idx]
        if pd.isna(trailing) or pd.isna(actual) or abs(trailing) < 1e-9:
            return {"score": 0.5, "trend": None}
        surprises.append((actual - trailing) / abs(trailing))
    # surprises = [current, prev, 2-ago] — reverse for chronological order
    s_cur, s_prev, s_2ago = surprises[0], surprises[1], surprises[2]
    # Score: widening beat = good, narrowing = bad
    if s_cur > s_prev > s_2ago:
        score = 1.0   # strongly widening
    elif s_cur > s_prev or s_cur > s_2ago:
        score = 0.75  # improving
    elif s_cur > 0:
        score = 0.5   # still beating but not improving
    elif s_cur > s_prev:
        score = 0.35  # negative but improving
    else:
        score = 0.0   # narrowing / missing
    return {"score": score, "trend": round(s_cur, 4),
            "readings": [round(s_2ago, 4), round(s_prev, 4), round(s_cur, 4)]}


# Component 12: Revenue Surprise Trend
# Same logic as EPS surprise trend but for revenue.
def comp_rev_surprise_trend(df: pd.DataFrame) -> dict:
    rev = df["revenue"].dropna()
    if len(rev) < 11:
        return {"score": 0.5, "trend": None}
    surprises = []
    for offset in [1, 2, 3]:
        idx = len(rev) - offset
        if idx < 8:
            return {"score": 0.5, "trend": None}
        trailing = rev.iloc[idx - 8:idx].mean()
        actual = rev.iloc[idx]
        if pd.isna(trailing) or pd.isna(actual) or abs(trailing) < 1e-9:
            return {"score": 0.5, "trend": None}
        surprises.append((actual - trailing) / abs(trailing))
    s_cur, s_prev, s_2ago = surprises[0], surprises[1], surprises[2]
    if s_cur > s_prev > s_2ago:
        score = 1.0
    elif s_cur > s_prev or s_cur > s_2ago:
        score = 0.75
    elif s_cur > 0:
        score = 0.5
    elif s_cur > s_prev:
        score = 0.35
    else:
        score = 0.0
    return {"score": score, "trend": round(s_cur, 4),
            "readings": [round(s_2ago, 4), round(s_prev, 4), round(s_cur, 4)]}


# =============================================================================
# Section 5 — Normalization & Weighted Scoring
# =============================================================================

def compute_earnings_quality_score(components: dict) -> tuple:
    """Normalize and weight all 12 components into a final 0-100 score.

    Returns (score, grade, group_breakdown).
    """
    # Group scores: mean of the two components in each group
    g1 = np.mean([components["eps_vs_8q_avg"]["score"],
                   components["rev_vs_8q_avg"]["score"]])
    g2 = np.mean([components["eps_yoy_positive"]["score"],
                   components["rev_yoy_positive"]["score"]])
    g3 = np.mean([components["eps_yoy_accelerating"]["score"],
                   components["rev_yoy_accelerating"]["score"]])
    g4 = np.mean([components["gm_positive_increasing"]["score"],
                   components["om_increasing"]["score"]])
    g5 = np.mean([components["z_eps_growth"]["score"],
                   components["z_rev_growth"]["score"]])
    g6 = np.mean([components["eps_surprise_trend"]["score"],
                   components["rev_surprise_trend"]["score"]])

    raw = (WEIGHTS["rolling_avg_beat"] * g1 +
           WEIGHTS["yoy_growth_dir"]   * g2 +
           WEIGHTS["growth_accel"]     * g3 +
           WEIGHTS["margin_trends"]    * g4 +
           WEIGHTS["std_growth"]       * g5 +
           WEIGHTS["surprise_trend"]   * g6)

    score = raw * 100
    score = max(0, min(100, score))

    return (score, _grade(score), {
        "rolling_avg_beat": round(g1, 3),
        "yoy_growth_dir": round(g2, 3),
        "growth_accel": round(g3, 3),
        "margin_trends": round(g4, 3),
        "std_growth": round(g5, 3),
        "surprise_trend": round(g6, 3),
    })


# =============================================================================
# Section 6 — Point-in-Time Scoring Engine
# =============================================================================

def score_ticker(ticker: str) -> list:
    """Score all available quarters for a single ticker.

    Iterates chronologically from index 8 onward. At each quarter i,
    only data up to and including quarter i is visible (point-in-time).
    """
    print(f"  Fetching data for {ticker}...")
    df, estimates = fetch_quarterly_data(ticker)
    if df is None:
        print(f"  [{ticker}] Skipping -- no data available.")
        return []

    print(f"  [{ticker}] {len(df)} quarters loaded ({df.index[0].strftime('%Y-%m')} to {df.index[-1].strftime('%Y-%m')})")

    results = []
    n = len(df)

    for i in range(SCORE_START_IDX, n):
        # Point-in-time: only data up to quarter i
        pit_df = df.iloc[:i + 1].copy()

        # Compute all 12 components
        c1  = comp_eps_vs_8q_avg(pit_df)
        c2  = comp_rev_vs_8q_avg(pit_df)
        c3  = comp_eps_yoy_positive(pit_df)
        c4  = comp_rev_yoy_positive(pit_df)
        c5  = comp_eps_yoy_accelerating(pit_df)
        c6  = comp_rev_yoy_accelerating(pit_df)
        c7  = comp_gm_positive_increasing(pit_df)
        c8  = comp_om_increasing(pit_df)
        c9  = comp_z_eps_growth(pit_df)
        c10 = comp_z_rev_growth(pit_df)
        c11 = comp_eps_surprise_trend(pit_df)
        c12 = comp_rev_surprise_trend(pit_df)

        components = {
            "eps_vs_8q_avg": c1,
            "rev_vs_8q_avg": c2,
            "eps_yoy_positive": c3,
            "rev_yoy_positive": c4,
            "eps_yoy_accelerating": c5,
            "rev_yoy_accelerating": c6,
            "gm_positive_increasing": c7,
            "om_increasing": c8,
            "z_eps_growth": c9,
            "z_rev_growth": c10,
            "eps_surprise_trend": c11,
            "rev_surprise_trend": c12,
        }

        score, grade, group_breakdown = compute_earnings_quality_score(components)

        quarter_date = df.index[i]
        result = {
            "ticker": ticker,
            "earnings_date": quarter_date.strftime("%Y-%m-%d"),
            "fiscal_quarter": _infer_fiscal_quarter(quarter_date),
            "score": round(score, 1),
            "grade": grade,
            "group_scores": group_breakdown,
            "components": {k: round(v["score"], 3) for k, v in components.items()},
            "raw_values": {
                "eps": _safe_round(pit_df["eps"].iloc[-1], 3),
                "eps_yoy_pct": _safe_round(c3.get("yoy_pct"), 1),
                "revenue": _safe_round(pit_df["revenue"].iloc[-1], 0),
                "rev_yoy_pct": _safe_round(c4.get("yoy_pct"), 1),
                "gross_margin_pct": _safe_round(c7.get("gm_current"), 1),
                "operating_margin_pct": _safe_round(c8.get("om_current"), 1),
                "z_eps": _safe_round(c9.get("z_raw"), 2),
                "z_rev": _safe_round(c10.get("z_raw"), 2),
            },
        }
        results.append(result)

    print(f"  [{ticker}] Scored {len(results)} quarters")
    return results


# =============================================================================
# Section 7 — Output
# =============================================================================

def write_results(all_results: dict) -> None:
    """Write JSON per ticker, summary CSV, and print console table."""
    os.makedirs(OUT_DIR, exist_ok=True)

    # JSON per ticker
    for ticker, records in all_results.items():
        path = os.path.join(OUT_DIR, f"{ticker}_earnings_scores.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        print(f"  Wrote {path}")

    # Summary CSV
    rows = []
    for ticker, records in all_results.items():
        for rec in records:
            row = {
                "ticker": rec["ticker"],
                "earnings_date": rec["earnings_date"],
                "fiscal_quarter": rec["fiscal_quarter"],
                "score": rec["score"],
                "grade": rec["grade"],
            }
            row.update({f"comp_{k}": v for k, v in rec["components"].items()})
            row.update({f"raw_{k}": v for k, v in rec["raw_values"].items()})
            rows.append(row)

    csv_path = os.path.join(OUT_DIR, "earnings_scores_summary.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"  Wrote {csv_path}")

    # Console table
    _print_console_table(all_results)


def _print_console_table(all_results: dict) -> None:
    """Print formatted console summary — last 8 scored quarters per ticker."""
    header = (f"{'Ticker':<6} {'Quarter':<12} {'Score':>5} {'Grd':>3} "
              f"{'EPSBt':>5} {'RevBt':>5} {'EPSYoY':>7} {'RevYoY':>7} "
              f"{'Acc':>3} {'GM+':>3} {'OM+':>3} {'zEPS':>5} {'zRev':>5} "
              f"{'SurpE':>5} {'SurpR':>5}")
    sep = "-" * len(header)

    print(f"\n{'='*len(header)}")
    print("EARNINGS QUALITY SCORES — LAST 8 QUARTERS PER TICKER")
    print(f"{'='*len(header)}")
    print(header)
    print(sep)

    for ticker, records in all_results.items():
        recent = records[-8:] if len(records) > 8 else records
        for rec in recent:
            c = rec["components"]
            rv = rec["raw_values"]
            eps_yoy = f"{rv['eps_yoy_pct']:>6.1f}%" if rv.get("eps_yoy_pct") is not None else "    N/A"
            rev_yoy = f"{rv['rev_yoy_pct']:>6.1f}%" if rv.get("rev_yoy_pct") is not None else "    N/A"
            z_eps = f"{rv['z_eps']:>5.2f}" if rv.get("z_eps") is not None else "  N/A"
            z_rev = f"{rv['z_rev']:>5.2f}" if rv.get("z_rev") is not None else "  N/A"
            accel = f"{int(c['eps_yoy_accelerating'])}{int(c['rev_yoy_accelerating'])}"
            surp_e = f"{c['eps_surprise_trend']:.2f}"
            surp_r = f"{c['rev_surprise_trend']:.2f}"

            print(f"{rec['ticker']:<6} {rec['fiscal_quarter']:<12} "
                  f"{rec['score']:>5.1f} {rec['grade']:>3} "
                  f"{int(c['eps_vs_8q_avg']):>5} {int(c['rev_vs_8q_avg']):>5} "
                  f"{eps_yoy} {rev_yoy} "
                  f" {accel:>3} {int(c['gm_positive_increasing']):>3} {int(c['om_increasing']):>3} "
                  f"{z_eps} {z_rev} "
                  f"{surp_e:>5} {surp_r:>5}")
        print(sep)

    print()


# =============================================================================
# Section 7b — Plotting: Score vs Stock Price
# =============================================================================

# Dark theme palette
_BG         = "#0D1117"
_BG_LIGHT   = "#161B22"
_BORDER     = "#30363D"
_GRID       = "#21262D"
_TEXT_DIM   = "#8B949E"
_TEXT_MID   = "#C9D1D9"
_TEXT_BRIGHT = "#F0F6FC"

# Grade color map
_GRADE_COLORS = {"A": "#3FB950", "B": "#58A6FF", "C": "#F0883E",
                 "D": "#F85149", "F": "#8B0000"}

# Per-ticker price line colors (high-contrast against dark bg)
_PRICE_COLORS = {
    "NVDA": "#76B900", "PLTR": "#E040FB", "MSFT": "#00A4EF",
    "JBLU": "#FF7043",
}
_FALLBACK_COLORS = ["#58A6FF", "#3FB950", "#F0883E", "#E040FB",
                    "#BC8CFF", "#FFD700", "#FF6B9D", "#39D2C0"]

# Group display config
_GROUP_NAMES  = ["rolling_avg_beat", "yoy_growth_dir", "growth_accel",
                 "margin_trends", "std_growth", "surprise_trend"]
_GROUP_LABELS = ["Beat 8Q Avg", "YoY Growth+", "Acceleration",
                 "Margin Trend", "Std Growth", "Surprise Trend"]
_GROUP_COLORS = ["#58A6FF", "#3FB950", "#FFD700",
                 "#F0883E", "#BC8CFF", "#39D2C0"]


def _score_color(s):
    if s >= 75: return _GRADE_COLORS["A"]
    if s >= 60: return _GRADE_COLORS["B"]
    if s >= 45: return _GRADE_COLORS["C"]
    if s >= 30: return _GRADE_COLORS["D"]
    return _GRADE_COLORS["F"]


def _fetch_price_history(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch weekly adjusted close prices from yfinance."""
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(start=start_date, end=end_date, interval="1wk")
        if hist is not None and not hist.empty and "Close" in hist.columns:
            return hist[["Close"]]
    except Exception as e:
        print(f"  [{ticker}] Price fetch warning: {e}")
    return pd.DataFrame()


def _style_ax(ax):
    """Apply dark theme to an axis."""
    ax.set_facecolor(_BG_LIGHT)
    for spine in ax.spines.values():
        spine.set_color(_BORDER)
    ax.tick_params(colors=_TEXT_DIM)


def plot_scores_vs_price(all_results: dict) -> None:
    """Master plot function — generates overview + individual charts."""
    tickers = list(all_results.keys())
    if not tickers:
        return

    # Fetch all price data
    price_data = {}
    for ticker in tickers:
        records = all_results[ticker]
        start = records[0]["earnings_date"]
        end_dt = pd.Timestamp(records[-1]["earnings_date"]) + pd.DateOffset(months=3)
        price_data[ticker] = _fetch_price_history(
            ticker, start, end_dt.strftime("%Y-%m-%d"))

    # 1) Overview grid — one row per ticker, clean layout
    _plot_overview_grid(all_results, price_data)

    # 2) Individual deep-dive per ticker
    for ticker in tickers:
        _plot_single_ticker(ticker, all_results[ticker], price_data.get(ticker))


def _plot_overview_grid(all_results: dict, price_data: dict) -> None:
    """One-row-per-ticker overview: score line + price line, no bars."""
    tickers = list(all_results.keys())
    n = len(tickers)

    fig, axes = plt.subplots(n, 1, figsize=(18, 4.5 * n), facecolor=_BG,
                             squeeze=False)

    for idx, ticker in enumerate(tickers):
        ax = axes[idx, 0]
        _style_ax(ax)
        records = all_results[ticker]
        dates = pd.to_datetime([r["earnings_date"] for r in records])
        scores = np.array([r["score"] for r in records])

        # Grade band shading (subtle)
        for lo, hi, grade in [(75, 100, "A"), (60, 75, "B"), (45, 60, "C"),
                               (30, 45, "D"), (0, 30, "F")]:
            ax.axhspan(lo, hi, color=_GRADE_COLORS[grade], alpha=0.06, zorder=0)

        # Grade threshold lines
        for thresh in [30, 45, 60, 75]:
            ax.axhline(thresh, color=_BORDER, linewidth=0.6,
                       linestyle=":", zorder=1, alpha=0.7)

        # Score as filled area + bold line
        ax.fill_between(dates, 0, scores, alpha=0.15, color="#FFD700", zorder=2)
        ax.plot(dates, scores, color="#FFD700", linewidth=2.5, zorder=5,
                marker="o", markersize=4, markerfacecolor="#FFD700",
                markeredgecolor="none", label="EQ Score")

        # Score value labels on every 4th point (avoid clutter)
        step = max(1, len(dates) // 10)
        for i in range(0, len(dates), step):
            ax.annotate(f"{scores[i]:.0f}", (dates[i], scores[i]),
                        textcoords="offset points", xytext=(0, 10),
                        fontsize=8, color=_score_color(scores[i]),
                        ha="center", fontweight="bold", zorder=6)
        # Always label the last point
        if len(dates) > 0:
            ax.annotate(f"{scores[-1]:.0f}", (dates[-1], scores[-1]),
                        textcoords="offset points", xytext=(0, 10),
                        fontsize=9, color=_score_color(scores[-1]),
                        ha="center", fontweight="bold", zorder=6)

        ax.set_ylim(0, 108)
        ax.set_ylabel("EQ Score", color="#FFD700", fontsize=11, fontweight="bold")
        ax.tick_params(axis="y", colors="#FFD700", labelsize=10)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(25))

        # Grade labels along the right margin
        for lo, hi, grade in [(75, 100, "A"), (60, 75, "B"), (45, 60, "C"),
                               (30, 45, "D"), (0, 30, "F")]:
            ax.text(1.005, (lo + hi) / 2 / 108, grade, transform=ax.transAxes,
                    fontsize=9, color=_GRADE_COLORS[grade], va="center",
                    fontweight="bold", alpha=0.8)

        # Price overlay (right axis)
        prices = price_data.get(ticker, pd.DataFrame())
        ax2 = ax.twinx()
        if not prices.empty:
            pc = _PRICE_COLORS.get(ticker, _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)])
            ax2.plot(prices.index, prices["Close"], color=pc,
                     linewidth=2.0, alpha=0.85, zorder=4, label="Price")
            ax2.fill_between(prices.index, prices["Close"],
                             alpha=0.05, color=pc, zorder=1)
            ax2.set_ylabel(f"Price ($)", color=pc, fontsize=11, fontweight="bold")
            ax2.tick_params(axis="y", colors=pc, labelsize=10)
            ax2.yaxis.set_major_formatter(mticker.FuncFormatter(
                lambda x, p: f"${x:,.0f}" if x >= 10 else f"${x:,.2f}"))
            for spine in ax2.spines.values():
                spine.set_color(_BORDER)
        else:
            ax2.set_yticks([])

        # Title
        latest = records[-1]
        avg_score = np.mean(scores)
        ax.set_title(
            f"{ticker}    Score: {latest['score']:.0f} ({latest['grade']})    "
            f"Avg: {avg_score:.0f}    Quarters: {len(records)}",
            color=_TEXT_BRIGHT, fontsize=14, fontweight="bold",
            pad=10, loc="left")

        # X-axis
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("'%y"))
        ax.tick_params(axis="x", labelsize=10, colors=_TEXT_DIM)

        # Legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left",
                  fontsize=9, facecolor=_BG_LIGHT, edgecolor=_BORDER,
                  labelcolor=_TEXT_MID, framealpha=0.9)

    fig.suptitle("Earnings Quality Score vs Stock Price",
                 color=_TEXT_BRIGHT, fontsize=20, fontweight="bold", y=1.01)
    fig.tight_layout()

    plot_path = os.path.join(OUT_DIR, "earnings_scores_vs_price.png")
    fig.savefig(plot_path, dpi=150, facecolor=_BG,
                edgecolor="none", bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {plot_path}")


def _plot_single_ticker(ticker: str, records: list, prices_df) -> None:
    """Per-ticker deep-dive: 3 panels — score+price, component breakdown, raw metrics."""
    dates = pd.to_datetime([r["earnings_date"] for r in records])
    scores = np.array([r["score"] for r in records])
    n = len(dates)
    bar_w = max(15, min(55, 700 / n))  # adaptive bar width

    fig = plt.figure(figsize=(18, 14), facecolor=_BG)
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 2, 2], hspace=0.12)

    # ═══ Panel 1: Score + Price ═══
    ax1 = fig.add_subplot(gs[0])
    _style_ax(ax1)

    # Subtle grade bands
    for lo, hi, grade in [(75, 100, "A"), (60, 75, "B"), (45, 60, "C"),
                           (30, 45, "D"), (0, 30, "F")]:
        ax1.axhspan(lo, hi, color=_GRADE_COLORS[grade], alpha=0.06, zorder=0)
    for thresh in [30, 45, 60, 75]:
        ax1.axhline(thresh, color=_BORDER, linewidth=0.5, linestyle=":", zorder=1)

    # Score bars (thin, semi-transparent) + bold line on top
    bar_colors = [_score_color(s) for s in scores]
    ax1.bar(dates, scores, width=bar_w, color=bar_colors,
            alpha=0.35, zorder=2, edgecolor="none")
    ax1.plot(dates, scores, color="#FFD700", linewidth=2.8, zorder=5,
             marker="o", markersize=5, markerfacecolor="#FFD700",
             markeredgecolor=_BG_LIGHT, markeredgewidth=1)

    # Score labels every 4th point
    step = max(1, n // 12)
    for i in list(range(0, n, step)) + [n - 1]:
        ax1.annotate(f"{scores[i]:.0f}", (dates[i], scores[i]),
                     textcoords="offset points", xytext=(0, 12),
                     fontsize=9, color=_score_color(scores[i]),
                     ha="center", fontweight="bold", zorder=6)

    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Earnings Quality Score", color="#FFD700",
                   fontsize=12, fontweight="bold")
    ax1.tick_params(axis="y", colors="#FFD700", labelsize=10)
    ax1.yaxis.set_major_locator(mticker.MultipleLocator(25))
    ax1.set_xticklabels([])  # shared x with panel below

    # Price on right axis
    ax1r = ax1.twinx()
    if prices_df is not None and not prices_df.empty:
        pc = _PRICE_COLORS.get(ticker, "#58A6FF")
        ax1r.plot(prices_df.index, prices_df["Close"], color=pc,
                  linewidth=2.2, alpha=0.85, zorder=4)
        ax1r.fill_between(prices_df.index, prices_df["Close"],
                          alpha=0.05, color=pc)
        ax1r.set_ylabel(f"{ticker} Price ($)", color=pc,
                        fontsize=12, fontweight="bold")
        ax1r.tick_params(axis="y", colors=pc, labelsize=10)
        ax1r.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, p: f"${x:,.0f}" if x >= 10 else f"${x:,.2f}"))
        for s in ax1r.spines.values():
            s.set_color(_BORDER)
    else:
        ax1r.set_yticks([])

    latest = records[-1]
    ax1.set_title(
        f"{ticker} — Earnings Quality Score vs Price",
        color=_TEXT_BRIGHT, fontsize=16, fontweight="bold", pad=14, loc="left")
    # Subtitle with stats
    avg_s = np.mean(scores)
    ax1.text(1.0, 1.06,
             f"Latest: {latest['score']:.0f} ({latest['grade']})  |  "
             f"Avg: {avg_s:.0f}  |  High: {max(scores):.0f}  |  Low: {min(scores):.0f}",
             transform=ax1.transAxes, fontsize=11, color=_TEXT_DIM,
             ha="right", va="bottom")

    # ═══ Panel 2: Stacked component contribution ═══
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    _style_ax(ax2)

    bottoms = np.zeros(n)
    for gn, label, color in zip(_GROUP_NAMES, _GROUP_LABELS, _GROUP_COLORS):
        vals = np.array([r["group_scores"][gn] * WEIGHTS[gn] * 100
                         for r in records])
        ax2.bar(dates, vals, bottom=bottoms, width=bar_w,
                color=color, alpha=0.85, label=label, edgecolor="none")
        bottoms += vals

    # Total score line on top of stacked bars
    ax2.plot(dates, scores, color="#FFFFFF", linewidth=1.5, alpha=0.5,
             zorder=5, linestyle="--")

    ax2.set_ylim(0, max(scores) * 1.15 if len(scores) > 0 else 105)
    ax2.set_ylabel("Score Breakdown", color=_TEXT_MID,
                   fontsize=12, fontweight="bold")
    ax2.tick_params(axis="y", colors=_TEXT_DIM, labelsize=10)
    ax2.set_xticklabels([])
    ax2.grid(axis="y", color=_GRID, linewidth=0.3, alpha=0.5)

    ax2.legend(loc="upper left", fontsize=9, ncol=3,
               facecolor=_BG_LIGHT, edgecolor=_BORDER,
               labelcolor=_TEXT_MID, framealpha=0.9,
               columnspacing=1.0, handletextpad=0.4)

    # ═══ Panel 3: Key raw metrics — EPS YoY% and Rev YoY% ═══
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    _style_ax(ax3)

    eps_yoys = [r["raw_values"].get("eps_yoy_pct") for r in records]
    rev_yoys = [r["raw_values"].get("rev_yoy_pct") for r in records]

    # Plot EPS YoY as bars, Rev YoY as line
    eps_colors = ["#3FB950" if (v is not None and v > 0) else "#F85149"
                  for v in eps_yoys]
    eps_vals = [v if v is not None else 0 for v in eps_yoys]
    ax3.bar(dates, eps_vals, width=bar_w, color=eps_colors,
            alpha=0.5, zorder=2, label="EPS YoY%")
    ax3.axhline(0, color=_TEXT_DIM, linewidth=0.8, zorder=1)

    # Revenue YoY on same axis
    valid_rev_dates = [d for d, v in zip(dates, rev_yoys) if v is not None]
    valid_rev_vals = [v for v in rev_yoys if v is not None]
    if valid_rev_vals:
        ax3.plot(valid_rev_dates, valid_rev_vals, color="#58A6FF",
                 linewidth=2.2, zorder=4, marker="s", markersize=4,
                 markerfacecolor="#58A6FF", markeredgecolor="none",
                 label="Rev YoY%")

    ax3.set_ylabel("YoY Growth %", color=_TEXT_MID, fontsize=12,
                   fontweight="bold")
    ax3.tick_params(axis="y", colors=_TEXT_DIM, labelsize=10)
    ax3.tick_params(axis="x", colors=_TEXT_DIM, labelsize=10)
    ax3.grid(axis="y", color=_GRID, linewidth=0.3, alpha=0.5)
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("'%y"))

    ax3.legend(loc="upper left", fontsize=9, ncol=2,
               facecolor=_BG_LIGHT, edgecolor=_BORDER,
               labelcolor=_TEXT_MID, framealpha=0.9)

    fig.subplots_adjust(hspace=0.15, left=0.07, right=0.93, top=0.93, bottom=0.05)
    plot_path = os.path.join(OUT_DIR, f"{ticker}_score_vs_price.png")
    fig.savefig(plot_path, dpi=150, facecolor=_BG,
                edgecolor="none", bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {plot_path}")


# =============================================================================
# Section 8 — Main Entry Point
# =============================================================================

def main():
    tickers = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_TICKERS

    print(f"Earnings Quality Scorer")
    print(f"Tickers: {', '.join(tickers)}")
    print(f"{'='*50}")

    all_results = {}
    for i, ticker in enumerate(tickers):
        print(f"\n[{i+1}/{len(tickers)}] Processing {ticker}...")
        results = score_ticker(ticker)
        if results:
            all_results[ticker] = results
        if i < len(tickers) - 1:
            time.sleep(0.15)  # SEC rate limit courtesy

    if all_results:
        print(f"\n{'='*50}")
        print("Writing output...")
        write_results(all_results)

        print("\nGenerating plots...")
        plot_scores_vs_price(all_results)

        # Summary stats
        print("\nSummary:")
        for ticker, records in all_results.items():
            scores = [r["score"] for r in records]
            latest = records[-1]
            print(f"  {ticker}: {len(records)} quarters scored | "
                  f"Latest: {latest['score']:.1f} ({latest['grade']}) | "
                  f"Avg: {np.mean(scores):.1f} | "
                  f"Range: {min(scores):.1f}-{max(scores):.1f}")
    else:
        print("\nNo results generated.")


if __name__ == "__main__":
    main()

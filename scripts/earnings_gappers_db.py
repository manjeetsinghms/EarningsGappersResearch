"""
S&P 100 Earnings Gappers Database Builder

Builds a database combining quarterly earnings quality scores with
post-earnings market reaction data (gap %, volume multiple, U/D volume ratio)
for the S&P 500 top 100 stocks by market cap.

Usage:
    python earnings_gappers_db.py                    # Full SP100 with resume
    python earnings_gappers_db.py AAPL MSFT NVDA     # Specific tickers
    python earnings_gappers_db.py --no-resume         # Force re-run
    python earnings_gappers_db.py --top-n 50          # Top N instead of 100
"""

import os
import sys
import json
import time
import argparse
import warnings
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
import yfinance as yf

# Import scoring engine from existing module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from earnings_scorer import score_ticker, OUT_DIR

warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# Constants
# =============================================================================

WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
WIKI_NDX100_URL = "https://en.wikipedia.org/wiki/Nasdaq-100"
TRADING_DAYS_3MO = 63
CACHE_MAX_AGE_HOURS = 168  # 7 days
TICKER_SLEEP = 1.0  # seconds between tickers (rate limit courtesy)

SP100_CACHE_FILE = os.path.join(OUT_DIR, "sp100_tickers_cache.json")
NDX100_CACHE_FILE = os.path.join(OUT_DIR, "ndx100_tickers_cache.json")
DB_OUTPUT_CSV = os.path.join(OUT_DIR, "sp100_earnings_gappers.csv")

# CSV column order
CSV_COLUMNS = [
    "ticker", "earnings_date", "announcement_date", "fiscal_quarter",
    "eq_score", "eq_grade", "gap_pct", "volume_multiple", "ud_ratio",
    "comp_eps_vs_8q_avg", "comp_rev_vs_8q_avg", "comp_eps_yoy_positive",
    "comp_rev_yoy_positive", "comp_eps_yoy_accelerating", "comp_rev_yoy_accelerating",
    "comp_gm_positive_increasing", "comp_om_increasing", "comp_z_eps_growth",
    "comp_z_rev_growth", "comp_eps_surprise_trend", "comp_rev_surprise_trend",
    "raw_eps", "raw_eps_yoy_pct", "raw_revenue", "raw_rev_yoy_pct",
    "raw_gross_margin_pct", "raw_operating_margin_pct", "raw_z_eps", "raw_z_rev",
    "reaction_day_open", "reaction_day_close", "reaction_day_high",
    "reaction_day_low", "reaction_day_volume", "prev_close",
]


# =============================================================================
# Section 1 — S&P 500 Top N Ticker Retrieval
# =============================================================================

def get_sp100_tickers(top_n: int = 100, use_cache: bool = True) -> list:
    """Get top N S&P 500 tickers by market cap.

    1. Checks cache file; returns cached list if < 7 days old.
    2. Scrapes Wikipedia S&P 500 list.
    3. Fetches market cap via yfinance for each ticker.
    4. Sorts descending, returns top N.
    """
    os.makedirs(OUT_DIR, exist_ok=True)

    # Check cache
    if use_cache and os.path.exists(SP100_CACHE_FILE):
        try:
            with open(SP100_CACHE_FILE, "r") as f:
                cache = json.load(f)
            cached_time = datetime.fromisoformat(cache["timestamp"])
            age_hours = (datetime.now() - cached_time).total_seconds() / 3600
            if age_hours < CACHE_MAX_AGE_HOURS and len(cache.get("tickers", [])) >= top_n:
                tickers = cache["tickers"][:top_n]
                print(f"  Loaded {len(tickers)} tickers from cache ({age_hours:.0f}h old)")
                return tickers
        except Exception:
            pass

    # Scrape Wikipedia
    print("  Scraping S&P 500 list from Wikipedia...")
    try:
        from io import StringIO
        import requests as _req
        resp = _req.get(WIKI_SP500_URL, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        sp500_df = tables[0]
        symbols = sp500_df["Symbol"].tolist()
    except Exception as e:
        print(f"  ERROR scraping Wikipedia: {e}")
        return []

    # Clean symbols for yfinance (BRK.B -> BRK-B)
    symbols = [s.replace(".", "-") for s in symbols]
    print(f"  Found {len(symbols)} S&P 500 symbols. Fetching market caps...")

    # Fetch market caps
    market_caps = {}
    for i, sym in enumerate(symbols):
        try:
            info = yf.Ticker(sym).info
            mc = info.get("marketCap", 0) or 0
            market_caps[sym] = mc
        except Exception:
            market_caps[sym] = 0
        if (i + 1) % 50 == 0:
            print(f"    ... {i+1}/{len(symbols)} market caps fetched")
        time.sleep(0.1)  # rate limit

    # Sort and take top N
    sorted_tickers = sorted(market_caps.keys(), key=lambda t: market_caps[t], reverse=True)
    top_tickers = sorted_tickers[:top_n]

    # Cache
    try:
        cache_data = {
            "timestamp": datetime.now().isoformat(),
            "top_n": top_n,
            "tickers": sorted_tickers,  # cache all, not just top N
            "market_caps": {t: market_caps[t] for t in sorted_tickers[:200]},
        }
        with open(SP100_CACHE_FILE, "w") as f:
            json.dump(cache_data, f, indent=2)
        print(f"  Cached {len(sorted_tickers)} tickers to {SP100_CACHE_FILE}")
    except Exception:
        pass

    print(f"  Top {top_n}: {', '.join(top_tickers[:10])}...")
    return top_tickers


def get_nasdaq100_tickers(use_cache: bool = True) -> list:
    """Get Nasdaq-100 tickers from Wikipedia.

    1. Checks cache file; returns cached list if < 7 days old.
    2. Scrapes Wikipedia Nasdaq-100 page.
    3. Returns list of ~100 tickers.
    """
    os.makedirs(OUT_DIR, exist_ok=True)

    # Check cache
    if use_cache and os.path.exists(NDX100_CACHE_FILE):
        try:
            with open(NDX100_CACHE_FILE, "r") as f:
                cache = json.load(f)
            cached_time = datetime.fromisoformat(cache["timestamp"])
            age_hours = (datetime.now() - cached_time).total_seconds() / 3600
            if age_hours < CACHE_MAX_AGE_HOURS and cache.get("tickers"):
                tickers = cache["tickers"]
                print(f"  Loaded {len(tickers)} Nasdaq-100 tickers from cache ({age_hours:.0f}h old)")
                return tickers
        except Exception:
            pass

    # Scrape Wikipedia
    print("  Scraping Nasdaq-100 list from Wikipedia...")
    try:
        from io import StringIO
        import requests as _req
        resp = _req.get(WIKI_NDX100_URL, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        # Find the table with a 'Ticker' or 'Symbol' column
        ndx_df = None
        for t in tables:
            cols_lower = [str(c).lower() for c in t.columns]
            if "ticker" in cols_lower:
                col_name = t.columns[cols_lower.index("ticker")]
                ndx_df = t
                sym_col = col_name
                break
            elif "symbol" in cols_lower:
                col_name = t.columns[cols_lower.index("symbol")]
                ndx_df = t
                sym_col = col_name
                break
        if ndx_df is None:
            print("  ERROR: Could not find ticker column in Nasdaq-100 Wikipedia tables")
            return []
        symbols = ndx_df[sym_col].tolist()
    except Exception as e:
        print(f"  ERROR scraping Wikipedia Nasdaq-100: {e}")
        return []

    # Clean symbols
    symbols = [str(s).replace(".", "-").strip() for s in symbols if pd.notna(s)]
    print(f"  Found {len(symbols)} Nasdaq-100 symbols")

    # Cache
    try:
        cache_data = {
            "timestamp": datetime.now().isoformat(),
            "tickers": symbols,
        }
        with open(NDX100_CACHE_FILE, "w") as f:
            json.dump(cache_data, f, indent=2)
        print(f"  Cached to {NDX100_CACHE_FILE}")
    except Exception:
        pass

    return symbols


# =============================================================================
# Section 2 — Earnings Announcement Date Resolution
# =============================================================================

def get_earnings_announcement_dates(ticker: str) -> pd.DataFrame:
    """Fetch actual earnings announcement dates from yfinance.

    Returns DataFrame indexed by announcement datetime with columns like
    'Reported EPS', 'Surprise(%)'. Filtered to past earnings only.
    """
    try:
        tk = yf.Ticker(ticker)
        ed = tk.earnings_dates
        if ed is not None and not ed.empty:
            # Filter to only past earnings (Reported EPS is not NaN)
            if "Reported EPS" in ed.columns:
                ed = ed.dropna(subset=["Reported EPS"])
            return ed
    except Exception:
        pass
    return pd.DataFrame()


def match_fiscal_to_announcement(
    scorer_results: list,
    announcement_dates: pd.DataFrame,
) -> dict:
    """Map fiscal quarter-end dates to actual earnings announcement dates.

    For each scored quarter's fiscal quarter-end (e.g. 2024-03-31), find
    the nearest earnings announcement within 15-75 days after the quarter-end.
    Falls back to quarter-end + 45 days if no match.

    Returns: dict mapping "YYYY-MM-DD" -> pd.Timestamp (announcement date)
    """
    mapping = {}

    if announcement_dates.empty:
        # No announcement data: fall back to quarter-end + 45 days
        for rec in scorer_results:
            fq_end = pd.Timestamp(rec["earnings_date"])
            mapping[rec["earnings_date"]] = fq_end + pd.Timedelta(days=45)
        return mapping

    # Get announcement dates as a sorted list of timestamps
    ann_dates = sorted(announcement_dates.index.tz_localize(None)
                       if announcement_dates.index.tz is not None
                       else announcement_dates.index)

    for rec in scorer_results:
        fq_end = pd.Timestamp(rec["earnings_date"])
        best_match = None
        best_dist = 999

        for ad in ann_dates:
            delta_days = (ad - fq_end).days
            if 15 <= delta_days <= 75:
                if delta_days < best_dist:
                    best_dist = delta_days
                    best_match = ad

        if best_match is not None:
            mapping[rec["earnings_date"]] = best_match
        else:
            # Fallback: quarter-end + 45 days
            mapping[rec["earnings_date"]] = fq_end + pd.Timedelta(days=45)

    return mapping


# =============================================================================
# Section 3 — Daily OHLCV Data
# =============================================================================

def fetch_daily_ohlcv(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch daily OHLCV data from yfinance.

    Returns DataFrame with columns: Open, High, Low, Close, Volume
    indexed by trading date (tz-naive DatetimeIndex).
    """
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(start=start_date, end=end_date, interval="1d")
        if hist is not None and not hist.empty:
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)
            return hist[["Open", "High", "Low", "Close", "Volume"]]
    except Exception:
        pass
    return pd.DataFrame()


# =============================================================================
# Section 4 — Post-Earnings Market Reaction Metrics
# =============================================================================

def _find_reaction_day(daily_df: pd.DataFrame, announcement_date: pd.Timestamp):
    """Determine the earnings reaction trading day and gap direction.

    Returns (reaction_date, prev_close, reaction_open) or (None, None, None).

    Strategy: compute gap from both perspectives:
      - same-day gap:  (open on ann_date - prior close) / prior close
      - next-day gap:  (next-day open - close on ann_date) / close on ann_date
    Use the one with the larger absolute value.
    """
    if daily_df.empty:
        return None, None, None

    dates = daily_df.index
    ann_date = pd.Timestamp(announcement_date)

    # Find ann_date or next available trading day
    ann_idx = dates.searchsorted(ann_date)
    if ann_idx >= len(dates):
        return None, None, None

    ann_trading = dates[ann_idx]

    # Same-day gap: need prior trading day
    if ann_idx < 1:
        return None, None, None

    prev_day = dates[ann_idx - 1]
    prev_close = daily_df.loc[prev_day, "Close"]
    same_day_open = daily_df.loc[ann_trading, "Open"]

    if prev_close == 0:
        return None, None, None

    same_day_gap = (same_day_open - prev_close) / prev_close * 100

    # Next-day gap: need a day after ann_trading
    if ann_idx + 1 < len(dates):
        next_day = dates[ann_idx + 1]
        ann_close = daily_df.loc[ann_trading, "Close"]
        next_day_open = daily_df.loc[next_day, "Open"]

        if ann_close != 0:
            next_day_gap = (next_day_open - ann_close) / ann_close * 100
        else:
            next_day_gap = 0.0

        # Use the one with larger absolute move
        if abs(next_day_gap) > abs(same_day_gap):
            # After-close earnings: reaction is next day
            return next_day, ann_close, next_day_open

    # Before-open or same-day reaction
    return ann_trading, prev_close, same_day_open


def compute_gap_pct(daily_df: pd.DataFrame, announcement_date: pd.Timestamp) -> tuple:
    """Compute post-earnings gap percentage.

    Returns (gap_pct, reaction_date, prev_close, reaction_open) or (None, None, None, None).
    """
    reaction_date, prev_close, reaction_open = _find_reaction_day(daily_df, announcement_date)
    if reaction_date is None:
        return None, None, None, None

    gap_pct = (reaction_open - prev_close) / prev_close * 100
    return round(gap_pct, 2), reaction_date, prev_close, reaction_open


def compute_volume_multiple(daily_df: pd.DataFrame, reaction_date: pd.Timestamp) -> float:
    """Volume multiple: reaction day volume / trailing 63-day average volume."""
    if daily_df.empty or reaction_date is None:
        return None

    dates = daily_df.index
    idx = dates.get_loc(reaction_date) if reaction_date in dates else None
    if idx is None:
        return None

    reaction_vol = daily_df.iloc[idx]["Volume"]
    if reaction_vol == 0:
        return None

    # Trailing 63 trading days before reaction day
    start_idx = max(0, idx - TRADING_DAYS_3MO)
    if start_idx == idx:
        return None

    trailing_vol = daily_df.iloc[start_idx:idx]["Volume"]
    avg_vol = trailing_vol.mean()

    if avg_vol == 0 or pd.isna(avg_vol):
        return None

    return round(reaction_vol / avg_vol, 2)


def compute_ud_ratio(daily_df: pd.DataFrame, reaction_date: pd.Timestamp) -> float:
    """U/D Volume Ratio using proportional range split on reaction day.

    up_vol   = volume * (close - low) / (high - low)
    down_vol = volume * (high - close) / (high - low)
    ud_ratio = up_vol / down_vol
    """
    if daily_df.empty or reaction_date is None:
        return None

    if reaction_date not in daily_df.index:
        return None

    row = daily_df.loc[reaction_date]
    high = row["High"]
    low = row["Low"]
    close = row["Close"]
    volume = row["Volume"]

    if volume == 0:
        return None

    day_range = high - low
    if day_range == 0:
        return 1.0  # flat day

    up_vol = volume * (close - low) / day_range
    down_vol = volume * (high - close) / day_range

    if down_vol == 0:
        return 99.0  # cap: close == high (all up)
    if up_vol == 0:
        return 0.0   # close == low (all down)

    return round(up_vol / down_vol, 2)


# =============================================================================
# Section 5 — Per-Ticker Orchestrator
# =============================================================================

def process_ticker(ticker: str) -> list:
    """Full pipeline for one ticker: score + market reaction.

    1. Run earnings quality scorer
    2. Resolve actual announcement dates
    3. Fetch daily OHLCV
    4. Compute gap_pct, volume_multiple, ud_ratio per quarter
    5. Return augmented list of dicts
    """
    # Step 1: Score
    scorer_results = score_ticker(ticker)
    if not scorer_results:
        return []

    # Step 2: Resolve announcement dates
    ann_df = get_earnings_announcement_dates(ticker)
    date_map = match_fiscal_to_announcement(scorer_results, ann_df)

    # Step 3: Fetch daily OHLCV for the full range
    all_ann_dates = list(date_map.values())
    if not all_ann_dates:
        return []

    earliest = min(all_ann_dates) - pd.Timedelta(days=120)  # 80 trading days buffer
    latest = max(all_ann_dates) + pd.Timedelta(days=10)
    daily_df = fetch_daily_ohlcv(
        ticker,
        earliest.strftime("%Y-%m-%d"),
        latest.strftime("%Y-%m-%d"),
    )

    # Step 4: Compute market reaction for each scored quarter
    augmented = []
    for rec in scorer_results:
        ann_date = date_map.get(rec["earnings_date"])

        # Market reaction metrics
        gap_pct, reaction_date, prev_close, reaction_open = compute_gap_pct(daily_df, ann_date)
        vol_mult = compute_volume_multiple(daily_df, reaction_date)
        ud = compute_ud_ratio(daily_df, reaction_date)

        # Reaction day OHLCV details
        rd_open = rd_close = rd_high = rd_low = rd_vol = None
        if reaction_date is not None and not daily_df.empty and reaction_date in daily_df.index:
            rd_row = daily_df.loc[reaction_date]
            rd_open = round(rd_row["Open"], 2)
            rd_close = round(rd_row["Close"], 2)
            rd_high = round(rd_row["High"], 2)
            rd_low = round(rd_row["Low"], 2)
            rd_vol = int(rd_row["Volume"])

        row = {
            "ticker": rec["ticker"],
            "earnings_date": rec["earnings_date"],
            "announcement_date": ann_date.strftime("%Y-%m-%d") if ann_date is not None else None,
            "fiscal_quarter": rec["fiscal_quarter"],
            "eq_score": rec["score"],
            "eq_grade": rec["grade"],
            "gap_pct": gap_pct,
            "volume_multiple": vol_mult,
            "ud_ratio": ud,
        }

        # Component scores
        for comp_key, comp_val in rec["components"].items():
            row[f"comp_{comp_key}"] = comp_val

        # Raw values
        for raw_key, raw_val in rec["raw_values"].items():
            row[f"raw_{raw_key}"] = raw_val

        # Reaction day details
        row["reaction_day_open"] = rd_open
        row["reaction_day_close"] = rd_close
        row["reaction_day_high"] = rd_high
        row["reaction_day_low"] = rd_low
        row["reaction_day_volume"] = rd_vol
        row["prev_close"] = round(prev_close, 2) if prev_close is not None else None

        augmented.append(row)

    return augmented


# =============================================================================
# Section 6 — Database Builder with Resume
# =============================================================================

def load_existing_results(csv_path: str = None) -> tuple:
    """Load existing CSV if present. Returns (DataFrame, set of completed tickers)."""
    path = csv_path or DB_OUTPUT_CSV
    if not os.path.exists(path):
        return pd.DataFrame(), set()

    try:
        df = pd.read_csv(path)
        completed = set(df["ticker"].unique())
        return df, completed
    except Exception:
        return pd.DataFrame(), set()


def _append_to_csv(rows: list, write_header: bool, csv_path: str = None):
    """Append rows to the database CSV."""
    path = csv_path or DB_OUTPUT_CSV
    df = pd.DataFrame(rows)
    # Reorder columns to match CSV_COLUMNS (add any missing, drop extras)
    for col in CSV_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[[c for c in CSV_COLUMNS if c in df.columns]]

    df.to_csv(path, mode="a", header=write_header, index=False)


def build_database(tickers: list = None, resume: bool = True, top_n: int = 100,
                   index: str = "sp500", csv_path: str = None):
    """Main orchestration: score and compute market reaction for all tickers."""
    os.makedirs(OUT_DIR, exist_ok=True)

    output_csv = csv_path or DB_OUTPUT_CSV

    # Get ticker list
    if tickers:
        ticker_list = [t.upper() for t in tickers]
        print(f"Processing {len(ticker_list)} specified tickers")
    elif index == "nasdaq100":
        print("Fetching Nasdaq-100 tickers...")
        ticker_list = get_nasdaq100_tickers()
        if not ticker_list:
            print("ERROR: Could not retrieve Nasdaq-100 ticker list.")
            return
    else:
        print(f"Fetching S&P 500 top {top_n} tickers...")
        ticker_list = get_sp100_tickers(top_n=top_n)
        if not ticker_list:
            print("ERROR: Could not retrieve ticker list.")
            return

    # Resume logic
    completed_tickers = set()
    if resume:
        existing_df, completed_tickers = load_existing_results(output_csv)
        if completed_tickers:
            print(f"Resuming: {len(completed_tickers)} tickers already processed, "
                  f"{len(ticker_list) - len(completed_tickers & set(ticker_list))} remaining")
    else:
        # Clear existing file
        if os.path.exists(output_csv):
            os.remove(output_csv)

    write_header = not os.path.exists(output_csv)
    success_count = 0
    fail_count = 0
    all_rows = []

    for i, ticker in enumerate(ticker_list):
        if ticker in completed_tickers:
            continue

        print(f"\n[{i+1}/{len(ticker_list)}] Processing {ticker}...")
        try:
            rows = process_ticker(ticker)
            if rows:
                _append_to_csv(rows, write_header=write_header, csv_path=output_csv)
                write_header = False  # only write header once
                all_rows.extend(rows)
                success_count += 1
                print(f"  [{ticker}] OK — {len(rows)} quarters with market reaction data")
            else:
                fail_count += 1
                print(f"  [{ticker}] No scored quarters returned")
        except Exception as e:
            fail_count += 1
            print(f"  [{ticker}] ERROR: {e}")

        # Rate limit between tickers
        if i < len(ticker_list) - 1:
            time.sleep(TICKER_SLEEP)

    # Summary
    print(f"\n{'='*60}")
    print(f"Database build complete")
    print(f"  Tickers processed: {success_count} success, {fail_count} failed")
    print(f"  Total rows: {len(all_rows)} (this run)")
    if os.path.exists(output_csv):
        total_df = pd.read_csv(output_csv)
        print(f"  Total rows in CSV: {len(total_df)} ({total_df['ticker'].nunique()} tickers)")
        print(f"  Output: {output_csv}")

        # Print a brief summary table of latest scores
        _print_summary(total_df)


def _print_summary(df: pd.DataFrame):
    """Print a concise summary table of the latest quarter per ticker."""
    if df.empty:
        return

    # Get latest quarter per ticker
    latest = df.sort_values("earnings_date").groupby("ticker").tail(1)
    latest = latest.sort_values("eq_score", ascending=False)

    print(f"\n  Latest Quarter Summary (top 20 by EQ Score):")
    print(f"  {'Ticker':<8} {'Score':>6} {'Grade':>5} {'Gap%':>8} {'VolMult':>8} {'U/D':>6}")
    print(f"  {'-'*8} {'-'*6} {'-'*5} {'-'*8} {'-'*8} {'-'*6}")

    for _, row in latest.head(20).iterrows():
        gap = f"{row['gap_pct']:>7.1f}%" if pd.notna(row.get("gap_pct")) else "    N/A"
        vm = f"{row['volume_multiple']:>7.1f}x" if pd.notna(row.get("volume_multiple")) else "    N/A"
        ud = f"{row['ud_ratio']:>5.1f}" if pd.notna(row.get("ud_ratio")) else "  N/A"
        print(f"  {row['ticker']:<8} {row['eq_score']:>6.1f} {row['eq_grade']:>5} {gap} {vm} {ud}")


# =============================================================================
# Section 7 — CLI Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Build Earnings Gappers Database"
    )
    parser.add_argument(
        "tickers", nargs="*",
        help="Specific tickers (default: index constituents)"
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="Ignore existing results, re-run from scratch"
    )
    parser.add_argument(
        "--top-n", type=int, default=100,
        help="Top N tickers by market cap (default: 100, S&P only)"
    )
    parser.add_argument(
        "--index", choices=["sp500", "nasdaq100"], default="sp500",
        help="Index to use for ticker list (default: sp500)"
    )
    args = parser.parse_args()

    # Determine output CSV based on index
    if args.index == "nasdaq100":
        csv_path = os.path.join(OUT_DIR, "ndx100_earnings_gappers.csv")
        label = "Nasdaq-100"
    else:
        csv_path = os.path.join(OUT_DIR, "sp100_earnings_gappers.csv")
        label = f"S&P 500 Top {args.top_n}"

    print("=" * 60)
    print(f"Earnings Gappers Database Builder — {label}")
    print("=" * 60)

    tickers = args.tickers if args.tickers else None
    build_database(
        tickers=tickers,
        resume=not args.no_resume,
        top_n=args.top_n,
        index=args.index,
        csv_path=csv_path,
    )


if __name__ == "__main__":
    main()

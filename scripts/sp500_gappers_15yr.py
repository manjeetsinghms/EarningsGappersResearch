"""
S&P 500 Earnings Gappers Database — 15-Year Version
Uses get_earnings_dates(limit=100) for deeper historical lookback.
Builds market reaction data (gap %, volume multiple, U/D ratio) for all S&P 500 stocks.

Usage:
    python sp500_gappers_15yr.py              # Full S&P 500 with resume
    python sp500_gappers_15yr.py --no-resume  # Force re-run
"""

import os
import sys
import json
import time
import argparse
import warnings
from datetime import datetime
from io import StringIO

import pandas as pd
import numpy as np
import yfinance as yf
import requests

warnings.filterwarnings("ignore", category=FutureWarning)

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SP500_CACHE_FILE = os.path.join(OUT_DIR, "sp500_tickers_cache.json")
DB_OUTPUT_CSV = os.path.join(OUT_DIR, "misc", "sp500_earnings_gappers_15yr.csv")
TRADING_DAYS_3MO = 63
CACHE_MAX_AGE_HOURS = 168


def get_sp500_tickers(use_cache=True):
    """Get all S&P 500 tickers from Wikipedia."""
    os.makedirs(OUT_DIR, exist_ok=True)

    if use_cache and os.path.exists(SP500_CACHE_FILE):
        try:
            with open(SP500_CACHE_FILE, "r") as f:
                cache = json.load(f)
            cached_time = datetime.fromisoformat(cache["timestamp"])
            age_hours = (datetime.now() - cached_time).total_seconds() / 3600
            if age_hours < CACHE_MAX_AGE_HOURS and cache.get("all_tickers"):
                tickers = cache["all_tickers"]
                print(f"  Loaded {len(tickers)} S&P 500 tickers from cache ({age_hours:.0f}h old)")
                return tickers
        except Exception:
            pass

    print("  Scraping S&P 500 list from Wikipedia...")
    try:
        resp = requests.get(WIKI_SP500_URL, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        sp500_df = tables[0]
        symbols = sp500_df["Symbol"].tolist()
    except Exception as e:
        print(f"  ERROR scraping Wikipedia: {e}")
        return []

    symbols = [s.replace(".", "-").strip() for s in symbols if pd.notna(s)]
    print(f"  Found {len(symbols)} S&P 500 symbols")

    try:
        cache_data = {
            "timestamp": datetime.now().isoformat(),
            "all_tickers": symbols,
        }
        with open(SP500_CACHE_FILE, "w") as f:
            json.dump(cache_data, f, indent=2)
    except Exception:
        pass

    return symbols


def process_ticker(ticker):
    """Process one ticker: fetch earnings dates (deep history), daily data, compute market reaction."""
    rows = []

    try:
        tk = yf.Ticker(ticker)
        # Use get_earnings_dates with high limit for 15+ years of data
        ed = tk.get_earnings_dates(limit=100)
        if ed is None or ed.empty:
            return []
        if "Reported EPS" in ed.columns:
            ed = ed.dropna(subset=["Reported EPS"])
        if ed.empty:
            return []
    except Exception:
        return []

    # Get announcement dates as tz-naive timestamps
    ann_dates = ed.index
    if ann_dates.tz is not None:
        ann_dates = ann_dates.tz_localize(None)
    ann_dates = sorted(ann_dates)

    if not ann_dates:
        return []

    # Filter to 15-year window: June 2011 - June 2026
    cutoff_start = pd.Timestamp("2011-01-01")
    cutoff_end = pd.Timestamp("2026-07-01")
    ann_dates = [d for d in ann_dates if cutoff_start <= d <= cutoff_end]

    if not ann_dates:
        return []

    # Fetch daily OHLCV for the full range (with buffer)
    start = (min(ann_dates) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    end = (max(ann_dates) + pd.Timedelta(days=10)).strftime("%Y-%m-%d")

    try:
        hist = tk.history(start=start, end=end, interval="1d")
        if hist is None or hist.empty:
            return []
        if hist.index.tz is not None:
            hist.index = hist.index.tz_localize(None)
        daily = hist[["Open", "High", "Low", "Close", "Volume"]]
    except Exception:
        return []

    dates_idx = daily.index

    for ann_date in ann_dates:
        ann_idx = dates_idx.searchsorted(ann_date)
        if ann_idx >= len(dates_idx) or ann_idx < 1:
            continue

        ann_trading = dates_idx[ann_idx]
        prev_day = dates_idx[ann_idx - 1]
        prev_close = daily.loc[prev_day, "Close"]

        if prev_close == 0:
            continue

        same_day_open = daily.loc[ann_trading, "Open"]
        same_day_gap = (same_day_open - prev_close) / prev_close * 100

        # Check next-day gap (after-close earnings)
        reaction_date = ann_trading
        reaction_prev_close = prev_close
        reaction_open = same_day_open

        if ann_idx + 1 < len(dates_idx):
            next_day = dates_idx[ann_idx + 1]
            ann_close = daily.loc[ann_trading, "Close"]
            if ann_close != 0:
                next_day_open = daily.loc[next_day, "Open"]
                next_day_gap = (next_day_open - ann_close) / ann_close * 100
                if abs(next_day_gap) > abs(same_day_gap):
                    reaction_date = next_day
                    reaction_prev_close = ann_close
                    reaction_open = next_day_open

        gap_pct = (reaction_open - reaction_prev_close) / reaction_prev_close * 100

        # Reaction day OHLCV
        rd = daily.loc[reaction_date]
        rd_open = rd["Open"]
        rd_close = rd["Close"]
        rd_high = rd["High"]
        rd_low = rd["Low"]
        rd_vol = rd["Volume"]

        # Volume multiple
        rd_idx = dates_idx.get_loc(reaction_date)
        start_vi = max(0, rd_idx - TRADING_DAYS_3MO)
        if start_vi < rd_idx and rd_vol > 0:
            avg_vol = daily.iloc[start_vi:rd_idx]["Volume"].mean()
            vol_mult = rd_vol / avg_vol if avg_vol > 0 else None
        else:
            vol_mult = None

        # U/D ratio
        day_range = rd_high - rd_low
        if day_range > 0 and rd_vol > 0:
            up_vol = rd_vol * (rd_close - rd_low) / day_range
            down_vol = rd_vol * (rd_high - rd_close) / day_range
            if down_vol == 0:
                ud_ratio = 99.0
            elif up_vol == 0:
                ud_ratio = 0.0
            else:
                ud_ratio = up_vol / down_vol
        elif day_range == 0:
            ud_ratio = 1.0
        else:
            ud_ratio = None

        rows.append({
            "ticker": ticker,
            "announcement_date": ann_date.strftime("%Y-%m-%d"),
            "gap_pct": round(gap_pct, 2),
            "volume_multiple": round(vol_mult, 2) if vol_mult is not None else None,
            "ud_ratio": round(ud_ratio, 2) if ud_ratio is not None else None,
            "reaction_day_open": round(rd_open, 2),
            "reaction_day_close": round(rd_close, 2),
            "reaction_day_high": round(rd_high, 2),
            "reaction_day_low": round(rd_low, 2),
            "reaction_day_volume": int(rd_vol),
            "prev_close": round(reaction_prev_close, 2),
        })

    return rows


def main():
    parser = argparse.ArgumentParser(description="S&P 500 Earnings Gappers — 15-Year Deep History")
    parser.add_argument("tickers", nargs="*", help="Specific tickers")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    csv_path = DB_OUTPUT_CSV
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    print("=" * 65)
    print("S&P 500 Earnings Gappers — 15-Year Database (Deep History)")
    print("=" * 65)

    if args.tickers:
        ticker_list = [t.upper() for t in args.tickers]
        print(f"Processing {len(ticker_list)} specified tickers")
    else:
        print("Fetching S&P 500 tickers...")
        ticker_list = get_sp500_tickers()
        if not ticker_list:
            print("ERROR: Could not retrieve ticker list.")
            return

    # Resume logic
    completed = set()
    if not args.no_resume and os.path.exists(csv_path):
        try:
            existing = pd.read_csv(csv_path)
            completed = set(existing["ticker"].unique())
            print(f"Resuming: {len(completed)} tickers already processed, "
                  f"{len(set(ticker_list) - completed)} remaining")
        except Exception:
            pass

    write_header = not os.path.exists(csv_path) or args.no_resume
    if args.no_resume and os.path.exists(csv_path):
        os.remove(csv_path)

    success = 0
    fail = 0
    total_rows = 0

    for i, ticker in enumerate(ticker_list):
        if ticker in completed:
            continue

        try:
            rows = process_ticker(ticker)
            if rows:
                df = pd.DataFrame(rows)
                df.to_csv(csv_path, mode="a", header=write_header, index=False)
                write_header = False
                success += 1
                total_rows += len(rows)
                if success % 20 == 0:
                    print(f"  [{i+1}/{len(ticker_list)}] {ticker}: {len(rows)} quarters OK  (total: {total_rows} rows)")
                else:
                    print(f"  [{i+1}/{len(ticker_list)}] {ticker}: {len(rows)} quarters OK")
            else:
                fail += 1
                if fail <= 5:
                    print(f"  [{i+1}/{len(ticker_list)}] {ticker}: no data")
        except Exception as e:
            fail += 1
            if fail <= 5:
                print(f"  [{i+1}/{len(ticker_list)}] {ticker}: ERROR {e}")

        time.sleep(0.4)

    print(f"\nDone: {success} success, {fail} failed, {total_rows} total rows this run")

    if os.path.exists(csv_path):
        final = pd.read_csv(csv_path)
        final["announcement_date"] = pd.to_datetime(final["announcement_date"])
        print(f"Total in CSV: {len(final)} rows, {final['ticker'].nunique()} tickers")
        print(f"Date range: {final['announcement_date'].min().date()} to {final['announcement_date'].max().date()}")
        print(f"Events per year:")
        print(final.groupby(final["announcement_date"].dt.year).size().to_string())


if __name__ == "__main__":
    main()

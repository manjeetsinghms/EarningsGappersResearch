"""
Russell 3000 Earnings Gappers Database
Reads the Bloomberg CSV (russell3000_earnings_10yr.csv), determines Day 1 using
AM/PM release_time, fetches OHLCV from yfinance, and builds a gapper database.

AM earnings (release_time < 12:00): Day 1 = announcement_date (same day)
PM earnings (release_time >= 12:00 or empty): Day 1 = next trading day

Filters: |gap_move_pct| >= 3%

Usage:
    python r3000_gappers.py              # Full run with resume
    python r3000_gappers.py --no-resume  # Force re-run
"""

import os
import sys
import time
import argparse
import warnings
from datetime import datetime

import pandas as pd
import numpy as np
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_CSV = os.path.join(SCRIPT_DIR, "data", "russell3000_earnings_10yr.csv")
OUT_DIR = os.path.join(SCRIPT_DIR, "output", "R3000")
DB_OUTPUT_CSV = os.path.join(OUT_DIR, "r3000_earnings_gappers.csv")
BUILD_LOG = os.path.join(OUT_DIR, "r3000_build_log.txt")
TRADING_DAYS_3MO = 63


def parse_release_time(rt_str):
    """Return True if AM (before market open), False if PM (after close)."""
    if pd.isna(rt_str) or str(rt_str).strip() == "":
        return False  # default to PM if missing
    try:
        parts = str(rt_str).strip().split(":")
        hour = int(parts[0])
        return hour < 12  # AM if hour < 12
    except (ValueError, IndexError):
        return False


def clean_ticker(bbg_ticker):
    """Convert Bloomberg ticker 'A UN Equity' -> 'A'."""
    parts = str(bbg_ticker).strip().split()
    return parts[0] if parts else bbg_ticker


def process_ticker(ticker, ticker_events, daily_cache=None):
    """Process all earnings events for one ticker. Returns list of row dicts."""
    rows = []

    # Sort events by date
    ticker_events = ticker_events.sort_values("announcement_date")
    ann_dates = pd.to_datetime(ticker_events["announcement_date"])

    if ann_dates.empty:
        return []

    # Fetch daily OHLCV for the full range
    start = (ann_dates.min() - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    end = (ann_dates.max() + pd.Timedelta(days=15)).strftime("%Y-%m-%d")

    try:
        hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
        if hist is None or hist.empty:
            return []
        if hist.index.tz is not None:
            hist.index = hist.index.tz_localize(None)
        daily = hist[["Open", "High", "Low", "Close", "Volume"]]
    except Exception:
        return []

    dates_idx = daily.index

    for _, event in ticker_events.iterrows():
        ann_date = pd.Timestamp(event["announcement_date"])
        is_am = event["is_am"]
        gap_pct = event["gap_move_pct"]
        realized_1d = event["realized_1d_move_pct"]

        # Determine reaction day (Day 1)
        ann_idx = dates_idx.searchsorted(ann_date)

        if is_am:
            # AM: Day 1 is the announcement date itself
            if ann_idx >= len(dates_idx):
                continue
            reaction_idx = ann_idx
            # prev close is the day before
            if ann_idx < 1:
                continue
            prev_idx = ann_idx - 1
        else:
            # PM: Day 1 is the next trading day after announcement
            next_idx = ann_idx + 1 if ann_idx < len(dates_idx) else None
            if next_idx is None or next_idx >= len(dates_idx):
                continue
            reaction_idx = next_idx
            # prev close is the announcement date close
            if ann_idx >= len(dates_idx):
                continue
            prev_idx = ann_idx

        prev_close = daily.iloc[prev_idx]["Close"]
        if prev_close == 0 or pd.isna(prev_close):
            continue

        rd = daily.iloc[reaction_idx]
        rd_open = rd["Open"]
        rd_close = rd["Close"]
        rd_high = rd["High"]
        rd_low = rd["Low"]
        rd_vol = rd["Volume"]

        # Compute actual gap from OHLCV
        computed_gap = (rd_open - prev_close) / prev_close * 100

        # Volume multiple (3-month avg)
        start_vi = max(0, reaction_idx - TRADING_DAYS_3MO)
        if start_vi < reaction_idx and rd_vol > 0:
            avg_vol = daily.iloc[start_vi:reaction_idx]["Volume"].mean()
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
            "fiscal_period": event["fiscal_period"],
            "release_time": event["release_time"],
            "is_am": is_am,
            "consensus_eps": event.get("consensus_eps"),
            "actual_eps": event.get("actual_eps"),
            "bbg_gap_pct": round(gap_pct, 2),
            "gap_pct": round(computed_gap, 2),
            "realized_1d_move_pct": round(realized_1d, 2) if pd.notna(realized_1d) else None,
            "volume_multiple": round(vol_mult, 2) if vol_mult is not None else None,
            "ud_ratio": round(ud_ratio, 2) if ud_ratio is not None else None,
            "reaction_day_open": round(rd_open, 2),
            "reaction_day_close": round(rd_close, 2),
            "reaction_day_high": round(rd_high, 2),
            "reaction_day_low": round(rd_low, 2),
            "reaction_day_volume": int(rd_vol),
            "prev_close": round(prev_close, 2),
            "reaction_date": dates_idx[reaction_idx].strftime("%Y-%m-%d"),
        })

    return rows


def main():
    parser = argparse.ArgumentParser(description="Russell 3000 Earnings Gappers")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--gap-threshold", type=float, default=3.0,
                        help="Min absolute gap %% to include (default: 3.0)")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 60)
    print("Russell 3000 Earnings Gappers Database")
    print("=" * 60)

    # Read Bloomberg CSV
    print(f"Reading {INPUT_CSV}...")
    raw = pd.read_csv(INPUT_CSV)
    print(f"  Raw rows: {len(raw)}")
    print(f"  Columns: {list(raw.columns)}")

    # Clean tickers
    raw["clean_ticker"] = raw["ticker"].apply(clean_ticker)
    raw["announcement_date"] = pd.to_datetime(raw["announcement_date"])
    raw["is_am"] = raw["release_time"].apply(parse_release_time)

    # Filter for significant gaps
    raw["abs_gap"] = raw["gap_move_pct"].abs()
    significant = raw[raw["abs_gap"] >= args.gap_threshold].copy()
    print(f"  Events with |gap| >= {args.gap_threshold}%: {len(significant)}")
    print(f"    Gap-ups (>= +{args.gap_threshold}%): {(significant['gap_move_pct'] >= args.gap_threshold).sum()}")
    print(f"    Gap-downs (<= -{args.gap_threshold}%): {(significant['gap_move_pct'] <= -args.gap_threshold).sum()}")
    print(f"  Unique tickers: {significant['clean_ticker'].nunique()}")

    am_count = significant["is_am"].sum()
    pm_count = len(significant) - am_count
    print(f"  AM announcements: {am_count} ({am_count/len(significant)*100:.1f}%)")
    print(f"  PM announcements: {pm_count} ({pm_count/len(significant)*100:.1f}%)")

    ticker_list = sorted(significant["clean_ticker"].unique())

    # Resume logic
    csv_path = DB_OUTPUT_CSV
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
    log_lines = []

    for i, ticker in enumerate(ticker_list):
        if ticker in completed:
            continue

        ticker_events = significant[significant["clean_ticker"] == ticker]

        try:
            rows = process_ticker(ticker, ticker_events)
            if rows:
                df = pd.DataFrame(rows)
                df.to_csv(csv_path, mode="a", header=write_header, index=False)
                write_header = False
                success += 1
                total_rows += len(rows)
                msg = f"  [{i+1}/{len(ticker_list)}] {ticker}: {len(rows)} events OK"
                print(msg)
                log_lines.append(msg)
            else:
                fail += 1
                msg = f"  [{i+1}/{len(ticker_list)}] {ticker}: no data"
                print(msg)
                log_lines.append(msg)
        except Exception as e:
            fail += 1
            msg = f"  [{i+1}/{len(ticker_list)}] {ticker}: ERROR {e}"
            print(msg)
            log_lines.append(msg)

        time.sleep(0.25)

    summary = (
        f"\nDone: {success} success, {fail} failed, {total_rows} total rows this run\n"
    )
    print(summary)
    log_lines.append(summary)

    if os.path.exists(csv_path):
        final = pd.read_csv(csv_path)
        final_msg = f"Total in CSV: {len(final)} rows, {final['ticker'].nunique()} tickers"
        print(final_msg)
        log_lines.append(final_msg)

        # Summary stats
        gap_ups = final[final["gap_pct"] > 0]
        gap_downs = final[final["gap_pct"] < 0]
        print(f"  Gap-ups: {len(gap_ups)} events")
        print(f"  Gap-downs: {len(gap_downs)} events")
        print(f"  AM events: {final['is_am'].sum()}")
        print(f"  PM events: {(~final['is_am']).sum()}")

    # Write build log
    with open(BUILD_LOG, "w") as f:
        f.write("Russell 3000 Earnings Gappers Build Log\n")
        f.write(f"Run: {datetime.now().isoformat()}\n")
        f.write(f"Gap threshold: {args.gap_threshold}%\n")
        f.write("=" * 60 + "\n")
        f.write("\n".join(log_lines))
    print(f"Build log: {BUILD_LOG}")


if __name__ == "__main__":
    main()

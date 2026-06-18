"""
Russell 3000 Post-earnings follow-through analysis (Long + Short).
Reads the R3000 gapper database, fetches day 2-6 OHLCV, runs analysis.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import time
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(SCRIPT_DIR, "output", "R3000")
DB_CSV = os.path.join(OUT_DIR, "r3000_earnings_gappers.csv")


def fetch_followthrough_data(qualified):
    """Fetch day 2-6 OHLCV for all qualifying cases."""
    results = []
    tickers_done = 0
    total = qualified["ticker"].nunique()

    for ticker, group in qualified.groupby("ticker"):
        tickers_done += 1
        try:
            ann_dates = pd.to_datetime(group["reaction_date"])
            start = (ann_dates.min() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
            end = (ann_dates.max() + pd.Timedelta(days=15)).strftime("%Y-%m-%d")

            hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
            if hist.empty:
                continue
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)

            for _, row in group.iterrows():
                reaction_date = pd.Timestamp(row["reaction_date"])
                dates = hist.index
                reaction_idx = dates.searchsorted(reaction_date)
                if reaction_idx >= len(dates):
                    continue

                rec = {
                    "ticker": row["ticker"],
                    "announcement_date": row["announcement_date"],
                    "reaction_date": row["reaction_date"],
                    "gap_pct": row["gap_pct"],
                    "volume_multiple": row["volume_multiple"],
                    "ud_ratio": row.get("ud_ratio"),
                    "is_am": row.get("is_am"),
                    "day1_open": hist.iloc[reaction_idx]["Open"],
                    "day1_close": hist.iloc[reaction_idx]["Close"],
                    "day1_high": hist.iloc[reaction_idx]["High"],
                    "day1_low": hist.iloc[reaction_idx]["Low"],
                }

                for day_offset in range(1, 6):
                    day_idx = reaction_idx + day_offset
                    if day_idx < len(dates):
                        d = day_offset + 1
                        rec[f"day{d}_open"] = hist.iloc[day_idx]["Open"]
                        rec[f"day{d}_close"] = hist.iloc[day_idx]["Close"]
                        rec[f"day{d}_high"] = hist.iloc[day_idx]["High"]
                        rec[f"day{d}_low"] = hist.iloc[day_idx]["Low"]

                results.append(rec)
        except Exception as e:
            print(f"  {ticker}: ERROR {e}")

        if tickers_done % 25 == 0:
            print(f"  ... {tickers_done}/{total} tickers done")
        time.sleep(0.25)

    return pd.DataFrame(results)


def run_long_analysis(data, label, log_file=None):
    """Run follow-through analysis for gap-up (long) events."""
    n = len(data)
    lines = []

    def p(s=""):
        lines.append(s)
        print(s)

    p()
    p("=" * 70)
    p(f"  {label}")
    p(f"  Sample: {n} earnings events across {data['ticker'].nunique()} tickers")
    p("=" * 70)

    # Day 2 & Day 3 open-to-close returns
    p("\n--- DAY 2 & DAY 3 OPEN-TO-CLOSE RETURNS ---\n")
    for day in [2, 3]:
        o_col, c_col = f"day{day}_open", f"day{day}_close"
        if o_col in data.columns:
            valid = data.dropna(subset=[o_col, c_col])
            ret = (valid[c_col] - valid[o_col]) / valid[o_col] * 100
            p(f"Day {day} Open-to-Close Return:")
            p(f"  N = {len(ret)}")
            p(f"  Mean:   {ret.mean():+.2f}%")
            p(f"  Median: {ret.median():+.2f}%")
            p(f"  Std:    {ret.std():.2f}%")
            p(f"  Win Rate (>0%): {(ret > 0).sum()}/{len(ret)} ({(ret > 0).mean()*100:.1f}%)")
            p(f"  Min: {ret.min():+.2f}%  Max: {ret.max():+.2f}%")
            p()

    # Closed below Day 1 CLOSE within N days
    p("--- CLOSED BELOW EARNINGS DAY 1 CLOSE WITHIN N TRADING DAYS ---\n")
    p(f"{'Days After':>12} {'Below':>8} {'of Total':>10} {'% Below':>10}")
    p("-" * 44)
    for lookback in [1, 2, 3, 4, 5]:
        valid_count = breached = 0
        for _, row in data.iterrows():
            d1c = row["day1_close"]
            has_all = all(pd.notna(row.get(f"day{d}_close")) for d in range(2, 2 + lookback))
            if not has_all:
                continue
            valid_count += 1
            for d in range(2, 2 + lookback):
                val = row.get(f"day{d}_close")
                if pd.notna(val) and val < d1c:
                    breached += 1
                    break
        pct = breached / valid_count * 100 if valid_count else 0
        p(f"{lookback:>12} {breached:>8} {valid_count:>10} {pct:>9.1f}%")

    # Closed below Day 1 LOW within N days
    p("\n--- CLOSED BELOW EARNINGS DAY 1 LOW WITHIN N TRADING DAYS ---\n")
    p(f"{'Days After':>12} {'Below':>8} {'of Total':>10} {'% Below':>10}")
    p("-" * 44)
    for lookback in [1, 2, 3, 4, 5]:
        valid_count = breached = 0
        for _, row in data.iterrows():
            d1_low = row["day1_low"]
            has_all = all(pd.notna(row.get(f"day{d}_close")) for d in range(2, 2 + lookback))
            if not has_all:
                continue
            valid_count += 1
            for d in range(2, 2 + lookback):
                val = row.get(f"day{d}_close")
                if pd.notna(val) and val < d1_low:
                    breached += 1
                    break
        pct = breached / valid_count * 100 if valid_count else 0
        p(f"{lookback:>12} {breached:>8} {valid_count:>10} {pct:>9.1f}%")

    # Average return from Day 1 close
    p("\n--- AVERAGE RETURN FROM DAY 1 CLOSE (close-to-close) ---\n")
    p(f"{'Day':>6} {'Mean Ret':>10} {'Median Ret':>12} {'Win Rate':>10} {'N':>6}")
    p("-" * 48)
    for day in [2, 3, 4, 5, 6]:
        c_col = f"day{day}_close"
        if c_col in data.columns:
            valid = data.dropna(subset=[c_col])
            ret = (valid[c_col] - valid["day1_close"]) / valid["day1_close"] * 100
            wr = (ret > 0).mean() * 100
            p(f"{day-1:>6}d {ret.mean():>+9.2f}% {ret.median():>+11.2f}% {wr:>9.1f}% {len(ret):>6}")

    if log_file:
        with open(log_file, "w") as f:
            f.write("\n".join(lines))
        print(f"\nLog saved: {log_file}")


def run_short_analysis(data, label, log_file=None):
    """Run follow-through analysis for gap-down (short) events."""
    n = len(data)
    lines = []

    def p(s=""):
        lines.append(s)
        print(s)

    p()
    p("=" * 70)
    p(f"  {label}")
    p(f"  Sample: {n} earnings events across {data['ticker'].nunique()} tickers")
    p("=" * 70)

    # Day 2 & Day 3 open-to-close returns (raw long perspective)
    p("\n--- DAY 2 & DAY 3 OPEN-TO-CLOSE RETURNS (raw, long perspective) ---\n")
    for day in [2, 3]:
        o_col, c_col = f"day{day}_open", f"day{day}_close"
        if o_col in data.columns:
            valid = data.dropna(subset=[o_col, c_col])
            ret = (valid[c_col] - valid[o_col]) / valid[o_col] * 100
            p(f"Day {day} Open-to-Close Return:")
            p(f"  N = {len(ret)}")
            p(f"  Mean:   {ret.mean():+.2f}%")
            p(f"  Median: {ret.median():+.2f}%")
            p(f"  Down Rate (short wins): {(ret < 0).sum()}/{len(ret)} ({(ret < 0).mean()*100:.1f}%)")
            p()

    # Closed above Day 1 CLOSE within N days (resistance breach for shorts)
    p("--- CLOSED ABOVE EARNINGS DAY 1 CLOSE WITHIN N TRADING DAYS ---\n")
    p(f"{'Days After':>12} {'Above':>8} {'of Total':>10} {'% Above':>10}")
    p("-" * 44)
    for lookback in [1, 2, 3, 4, 5]:
        valid_count = breached = 0
        for _, row in data.iterrows():
            d1c = row["day1_close"]
            has_all = all(pd.notna(row.get(f"day{d}_close")) for d in range(2, 2 + lookback))
            if not has_all:
                continue
            valid_count += 1
            for d in range(2, 2 + lookback):
                val = row.get(f"day{d}_close")
                if pd.notna(val) and val > d1c:
                    breached += 1
                    break
        pct = breached / valid_count * 100 if valid_count else 0
        p(f"{lookback:>12} {breached:>8} {valid_count:>10} {pct:>9.1f}%")

    # Closed above Day 1 HIGH within N days
    p("\n--- CLOSED ABOVE EARNINGS DAY 1 HIGH WITHIN N TRADING DAYS ---\n")
    p(f"{'Days After':>12} {'Above':>8} {'of Total':>10} {'% Above':>10}")
    p("-" * 44)
    for lookback in [1, 2, 3, 4, 5]:
        valid_count = breached = 0
        for _, row in data.iterrows():
            d1_high = row["day1_high"]
            has_all = all(pd.notna(row.get(f"day{d}_close")) for d in range(2, 2 + lookback))
            if not has_all:
                continue
            valid_count += 1
            for d in range(2, 2 + lookback):
                val = row.get(f"day{d}_close")
                if pd.notna(val) and val > d1_high:
                    breached += 1
                    break
        pct = breached / valid_count * 100 if valid_count else 0
        p(f"{lookback:>12} {breached:>8} {valid_count:>10} {pct:>9.1f}%")

    # Average return from Day 1 close (raw long perspective)
    p("\n--- AVERAGE RETURN FROM DAY 1 CLOSE (close-to-close, raw long) ---\n")
    p(f"{'Day':>6} {'Mean Ret':>10} {'Median Ret':>12} {'% Up':>10} {'N':>6}")
    p("-" * 48)
    for day in [2, 3, 4, 5, 6]:
        c_col = f"day{day}_close"
        if c_col in data.columns:
            valid = data.dropna(subset=[c_col])
            ret = (valid[c_col] - valid["day1_close"]) / valid["day1_close"] * 100
            pct_up = (ret > 0).mean() * 100
            p(f"{day-1:>6}d {ret.mean():>+9.2f}% {ret.median():>+11.2f}% {pct_up:>9.1f}% {len(ret):>6}")

    if log_file:
        with open(log_file, "w") as f:
            f.write("\n".join(lines))
        print(f"\nLog saved: {log_file}")


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else DB_CSV

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from {os.path.basename(csv_path)}")

    # --- LONG SIDE: gap > 3%, bullish close, vol > 1.5x ---
    mask_long = (
        (df["gap_pct"] > 3)
        & (df["reaction_day_close"] > df["reaction_day_open"])
        & (df["volume_multiple"] > 1.5)
    )
    qualified_long = df[mask_long].copy()
    print(f"\nLong filter (gap>3%, bullish close, vol>1.5x): {len(qualified_long)} cases")

    # --- SHORT SIDE: gap < -3%, bearish close, vol > 1.5x ---
    mask_short = (
        (df["gap_pct"] < -3)
        & (df["reaction_day_close"] < df["reaction_day_open"])
        & (df["volume_multiple"] > 1.5)
    )
    qualified_short = df[mask_short].copy()
    print(f"Short filter (gap<-3%, bearish close, vol>1.5x): {len(qualified_short)} cases")

    # Fetch follow-through data for both (or load from cache)
    long_cache = os.path.join(OUT_DIR, "r3000_long_followthrough_data.csv")
    short_cache = os.path.join(OUT_DIR, "r3000_short_followthrough_data.csv")

    if not qualified_long.empty:
        if os.path.exists(long_cache) and "--no-cache" not in sys.argv:
            print(f"\nLoading cached long follow-through data from {os.path.basename(long_cache)}...")
            rdf_long = pd.read_csv(long_cache)
            print(f"  Loaded {len(rdf_long)} cached long cases")
        else:
            print(f"\nFetching day 2-6 data for LONG ({qualified_long['ticker'].nunique()} tickers)...")
            rdf_long = fetch_followthrough_data(qualified_long)
            print(f"Got follow-through data for {len(rdf_long)} long cases")
            rdf_long.to_csv(long_cache, index=False)
            print(f"  Saved to: {long_cache}")

        run_long_analysis(
            rdf_long,
            "LONG: Gap >3%, Bullish Close Day 1, Volume >1.5x",
            log_file=os.path.join(OUT_DIR, "r3000_long_followthrough_log.txt"),
        )

    if not qualified_short.empty:
        if os.path.exists(short_cache) and "--no-cache" not in sys.argv:
            print(f"\nLoading cached short follow-through data from {os.path.basename(short_cache)}...")
            rdf_short = pd.read_csv(short_cache)
            print(f"  Loaded {len(rdf_short)} cached short cases")
        else:
            print(f"\nFetching day 2-6 data for SHORT ({qualified_short['ticker'].nunique()} tickers)...")
            rdf_short = fetch_followthrough_data(qualified_short)
            print(f"Got follow-through data for {len(rdf_short)} short cases")
            rdf_short.to_csv(short_cache, index=False)
            print(f"  Saved to: {short_cache}")

        run_short_analysis(
            rdf_short,
            "SHORT: Gap <-3%, Bearish Close Day 1, Volume >1.5x",
            log_file=os.path.join(OUT_DIR, "r3000_short_followthrough_log.txt"),
        )


if __name__ == "__main__":
    main()

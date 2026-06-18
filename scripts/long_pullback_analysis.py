"""
Long Pullback Analysis — Custom Setup

Setup:
  - Gap > 3%, bullish close (close > open), vol > 1.5x
  - Day 0 close in top 1/3 of Day 0 range
  - Day 1 or Day 2: close < 1/2 Day 0 range AND red bar (close < open)
  - Long next day: open-to-close AND close-to-close returns

Uses the 15-year SP500 earnings gappers database.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import time
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
DB_CSV = os.path.join(OUT_DIR, "misc", "sp500_earnings_gappers_15yr.csv")
ANALYSIS_DIR = os.path.join(OUT_DIR, "analysis_sp500")


def main():
    print("=" * 70)
    print("  LONG PULLBACK ANALYSIS — Custom Setup (15yr SP500)")
    print("=" * 70)

    db = pd.read_csv(DB_CSV)
    db["announcement_date"] = pd.to_datetime(db["announcement_date"])
    print(f"Loaded {len(db)} rows")

    # ================================================================
    # STEP 1: Filter qualifying gap-up events
    # ================================================================
    mask = (
        (db["gap_pct"] > 3)
        & (db["reaction_day_close"] > db["reaction_day_open"])  # bullish close
        & (db["volume_multiple"] > 1.5)
    )
    qual = db[mask].copy()

    # Day 0 close in top 1/3 of Day 0 range
    d0_range = qual["reaction_day_high"] - qual["reaction_day_low"]
    d0_close_position = (qual["reaction_day_close"] - qual["reaction_day_low"]) / d0_range
    qual["d0_range"] = d0_range
    qual["d0_close_pct"] = d0_close_position
    qual = qual[d0_range > 0]
    qual = qual[qual["d0_close_pct"] >= (2 / 3)]

    print(f"Qualifying gap-up events (gap>3%, bullish, vol>1.5x, close in top 1/3): {len(qual)}")
    print(f"  Tickers: {qual['ticker'].nunique()}")

    # ================================================================
    # STEP 2: Fetch Day 1-3 data and check pullback criteria
    # ================================================================
    all_tickers = sorted(qual["ticker"].unique())
    results = []

    done = 0
    total = len(all_tickers)

    for ticker in all_tickers:
        done += 1
        ticker_events = qual[qual["ticker"] == ticker]

        try:
            ann_dates = pd.to_datetime(ticker_events["announcement_date"])
            start = (ann_dates.min() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
            end = (ann_dates.max() + pd.Timedelta(days=25)).strftime("%Y-%m-%d")

            hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
            if hist.empty:
                continue
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)
            dates = hist.index

            for _, row in ticker_events.iterrows():
                ann_date = pd.Timestamp(row["announcement_date"])
                ann_idx = dates.searchsorted(ann_date)
                if ann_idx >= len(dates) or ann_idx < 1:
                    continue

                # Determine reaction day
                ann_trading = dates[ann_idx]
                prev_close_val = hist.loc[dates[ann_idx - 1], "Close"]
                same_gap = abs(
                    (hist.loc[ann_trading, "Open"] - prev_close_val) / prev_close_val * 100
                )
                if ann_idx + 1 < len(dates):
                    ann_close_val = hist.loc[ann_trading, "Close"]
                    next_gap = abs(
                        (hist.loc[dates[ann_idx + 1], "Open"] - ann_close_val)
                        / ann_close_val * 100
                    )
                    reaction_idx = ann_idx + 1 if next_gap > same_gap else ann_idx
                else:
                    reaction_idx = ann_idx

                # Need Day 0 + Day 1 + Day 2 + Day 3 + (Day 4 for C2C on Day 3 trigger)
                if reaction_idx + 4 >= len(dates):
                    continue

                d0_high = hist.iloc[reaction_idx]["High"]
                d0_low = hist.iloc[reaction_idx]["Low"]
                d0_range_val = d0_high - d0_low
                if d0_range_val <= 0:
                    continue
                d0_midpoint = d0_low + 0.5 * d0_range_val

                # Check Day 1 and Day 2 for pullback criteria
                for offset in [1, 2]:
                    check_idx = reaction_idx + offset
                    if check_idx >= len(dates):
                        continue

                    bar_open = hist.iloc[check_idx]["Open"]
                    bar_close = hist.iloc[check_idx]["Close"]

                    # Criteria: close < midpoint AND red bar (close < open)
                    if bar_close < d0_midpoint and bar_close < bar_open:
                        # TRIGGERED — long next day
                        long_day_idx = check_idx + 1
                        if long_day_idx + 1 >= len(dates):
                            continue

                        long_open = hist.iloc[long_day_idx]["Open"]
                        long_close = hist.iloc[long_day_idx]["Close"]
                        long_high = hist.iloc[long_day_idx]["High"]
                        long_low = hist.iloc[long_day_idx]["Low"]

                        # Next day close (for close-to-close)
                        next_close_idx = long_day_idx + 1
                        next_close = hist.iloc[next_close_idx]["Close"]

                        # Open-to-Close: buy at open, sell at close same day
                        o2c_ret = (long_close - long_open) / long_open * 100

                        # Close-to-Close: buy at trigger bar close, sell at long day close
                        c2c_ret = (long_close - bar_close) / bar_close * 100

                        # Where did pullback bar close in D0 range?
                        pullback_close_pct = (bar_close - d0_low) / d0_range_val

                        results.append({
                            "ticker": ticker,
                            "announcement_date": row["announcement_date"],
                            "gap_pct": row["gap_pct"],
                            "vol_mult": row["volume_multiple"],
                            "trigger_day": f"Day {offset}",
                            "pullback_close_pct_in_d0_range": round(pullback_close_pct, 3),
                            "d0_midpoint": round(d0_midpoint, 2),
                            "trigger_bar_close": round(bar_close, 2),
                            "long_day_open": round(long_open, 2),
                            "long_day_close": round(long_close, 2),
                            "long_day_high": round(long_high, 2),
                            "long_day_low": round(long_low, 2),
                            "o2c_ret_pct": round(o2c_ret, 4),
                            "c2c_ret_pct": round(c2c_ret, 4),
                        })
                        break  # Only take first trigger per event

        except Exception:
            pass

        if done % 25 == 0:
            print(f"  ... {done}/{total} tickers done ({len(results)} setups found)")
        time.sleep(0.3)

    if not results:
        print("No setups found!")
        return

    df = pd.DataFrame(results)
    df = df.sort_values("announcement_date").reset_index(drop=True)

    # ================================================================
    # STEP 3: Compute stats
    # ================================================================
    def print_stats(label, sub):
        n = len(sub)
        if n < 3:
            print(f"  {label}: {n} setups (insufficient)")
            return

        for ret_col, ret_label in [("o2c_ret_pct", "Open-to-Close"), ("c2c_ret_pct", "Close-to-Close")]:
            rets = sub[ret_col]
            wins = (rets > 0).sum()
            losses = (rets <= 0).sum()
            wr = wins / n * 100
            mean_ret = rets.mean()
            median_ret = rets.median()
            std_ret = rets.std()
            sharpe = mean_ret / std_ret * np.sqrt(252) if std_ret > 0 else 0
            gw = rets[rets > 0].sum()
            gl = abs(rets[rets <= 0].sum())
            pf = gw / gl if gl > 0 else float("inf")
            avg_win = rets[rets > 0].mean() if wins > 0 else 0
            avg_loss = rets[rets <= 0].mean() if losses > 0 else 0
            cumul = rets.sum()

            print(f"    {ret_label}:")
            print(f"      Win Rate:       {wr:.1f}%  ({wins}W / {losses}L)")
            print(f"      Mean Return:    {mean_ret:+.3f}%")
            print(f"      Median Return:  {median_ret:+.3f}%")
            print(f"      Sharpe (ann):   {sharpe:+.2f}")
            print(f"      Profit Factor:  {pf:.2f}")
            print(f"      Avg Win:        {avg_win:+.3f}%")
            print(f"      Avg Loss:       {avg_loss:+.3f}%")
            print(f"      Cumulative:     {cumul:+.1f}%")

    print("\n" + "=" * 70)
    print("  RESULTS: Long Next Day After Pullback Below D0 Midpoint")
    print("=" * 70)

    print(f"\n  OVERALL ({len(df)} setups)")
    print_stats("Overall", df)

    # By trigger day
    for day in ["Day 1", "Day 2"]:
        sub = df[df["trigger_day"] == day]
        print(f"\n  {day} Trigger ({len(sub)} setups)")
        print_stats(day, sub)

    # By volume bucket
    print("\n  BY VOLUME MULTIPLE:")
    for vol_label, vol_min in [("Vol >1.5x", 1.5), ("Vol >2.0x", 2.0), ("Vol >3.0x", 3.0)]:
        sub = df[df["vol_mult"] > vol_min]
        n_s = len(sub)
        if n_s < 5:
            print(f"    {vol_label}: {n_s} setups (insufficient)")
            continue
        o2c = sub["o2c_ret_pct"]
        c2c = sub["c2c_ret_pct"]
        o2c_wr = (o2c > 0).mean() * 100
        c2c_wr = (c2c > 0).mean() * 100
        o2c_gw = o2c[o2c > 0].sum(); o2c_gl = abs(o2c[o2c <= 0].sum())
        c2c_gw = c2c[c2c > 0].sum(); c2c_gl = abs(c2c[c2c <= 0].sum())
        o2c_pf = o2c_gw / o2c_gl if o2c_gl > 0 else float("inf")
        c2c_pf = c2c_gw / c2c_gl if c2c_gl > 0 else float("inf")
        print(f"    {vol_label} ({n_s}): O2C WR {o2c_wr:.1f}% Mean {o2c.mean():+.3f}% PF {o2c_pf:.2f} | C2C WR {c2c_wr:.1f}% Mean {c2c.mean():+.3f}% PF {c2c_pf:.2f}")

    # By gap severity
    print("\n  BY GAP SEVERITY:")
    for gap_label, gap_min in [("Gap >3%", 3), ("Gap >5%", 5), ("Gap >7%", 7)]:
        sub = df[df["gap_pct"] > gap_min]
        n_s = len(sub)
        if n_s < 5:
            print(f"    {gap_label}: {n_s} setups (insufficient)")
            continue
        o2c = sub["o2c_ret_pct"]
        c2c = sub["c2c_ret_pct"]
        o2c_wr = (o2c > 0).mean() * 100
        c2c_wr = (c2c > 0).mean() * 100
        o2c_gw = o2c[o2c > 0].sum(); o2c_gl = abs(o2c[o2c <= 0].sum())
        c2c_gw = c2c[c2c > 0].sum(); c2c_gl = abs(c2c[c2c <= 0].sum())
        o2c_pf = o2c_gw / o2c_gl if o2c_gl > 0 else float("inf")
        c2c_pf = c2c_gw / c2c_gl if c2c_gl > 0 else float("inf")
        print(f"    {gap_label} ({n_s}): O2C WR {o2c_wr:.1f}% Mean {o2c.mean():+.3f}% PF {o2c_pf:.2f} | C2C WR {c2c_wr:.1f}% Mean {c2c.mean():+.3f}% PF {c2c_pf:.2f}")

    # By pullback close position in D0 range
    print("\n  BY PULLBACK CLOSE POSITION IN D0 RANGE:")
    for label, lo, hi in [("<20%", -1, 0.20), ("20-33%", 0.20, 0.33), ("33-50%", 0.33, 0.50)]:
        sub = df[(df["pullback_close_pct_in_d0_range"] >= lo) & (df["pullback_close_pct_in_d0_range"] < hi)]
        n_s = len(sub)
        if n_s < 3:
            print(f"    {label}: {n_s} setups (insufficient)")
            continue
        o2c = sub["o2c_ret_pct"]
        c2c = sub["c2c_ret_pct"]
        o2c_wr = (o2c > 0).mean() * 100
        c2c_wr = (c2c > 0).mean() * 100
        print(f"    {label} ({n_s}): O2C WR {o2c_wr:.1f}% Mean {o2c.mean():+.3f}% | C2C WR {c2c_wr:.1f}% Mean {c2c.mean():+.3f}%")

    # Yearly breakdown
    df["year"] = pd.to_datetime(df["announcement_date"]).dt.year
    print("\n  YEARLY BREAKDOWN:")
    print(f"  {'Year':<6} {'N':>4} {'O2C WR':>8} {'O2C Mean':>10} {'O2C Cum':>9} {'C2C WR':>8} {'C2C Mean':>10} {'C2C Cum':>9}")
    print("  " + "-" * 70)
    for yr in sorted(df["year"].unique()):
        sub = df[df["year"] == yr]
        n_s = len(sub)
        o2c = sub["o2c_ret_pct"]
        c2c = sub["c2c_ret_pct"]
        o2c_wr = (o2c > 0).mean() * 100
        c2c_wr = (c2c > 0).mean() * 100
        print(f"  {yr:<6} {n_s:>4} {o2c_wr:>7.1f}% {o2c.mean():>+9.3f}% {o2c.sum():>+8.1f}% {c2c_wr:>7.1f}% {c2c.mean():>+9.3f}% {c2c.sum():>+8.1f}%")

    # Save
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    csv_path = os.path.join(ANALYSIS_DIR, "sp500_long_pullback_analysis.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    log_path = os.path.join(ANALYSIS_DIR, "sp500_long_pullback_analysis_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("LONG PULLBACK ANALYSIS — Custom Setup (15yr SP500)\n")
        f.write("=" * 70 + "\n\n")
        f.write("Setup:\n")
        f.write("  - Gap > 3%, bullish close (close > open), vol > 1.5x\n")
        f.write("  - Day 0 close in top 1/3 of Day 0 range\n")
        f.write("  - Day 1 or Day 2: close < 1/2 Day 0 range AND red bar (close < open)\n")
        f.write("  - Long next day: open-to-close AND close-to-close returns\n\n")

        n = len(df)
        for ret_col, ret_label in [("o2c_ret_pct", "Open-to-Close"), ("c2c_ret_pct", "Close-to-Close")]:
            rets = df[ret_col]
            wins = (rets > 0).sum()
            wr = wins / n * 100
            gw = rets[rets > 0].sum()
            gl = abs(rets[rets <= 0].sum())
            pf = gw / gl if gl > 0 else float("inf")
            sharpe = rets.mean() / rets.std() * np.sqrt(252) if rets.std() > 0 else 0

            f.write(f"{ret_label} ({n} setups):\n")
            f.write(f"  Win Rate:      {wr:.1f}%\n")
            f.write(f"  Mean Return:   {rets.mean():+.3f}%\n")
            f.write(f"  Median Return: {rets.median():+.3f}%\n")
            f.write(f"  Sharpe (ann):  {sharpe:+.2f}\n")
            f.write(f"  Profit Factor: {pf:.2f}\n")
            f.write(f"  Cumulative:    {rets.sum():+.1f}%\n\n")

    print(f"Saved: {log_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()

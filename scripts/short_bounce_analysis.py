"""
Short Bounce Analysis — Custom Setup

Setup:
  - Gap < -3%, bearish close (close < open), vol > 1.5x
  - Day 0 close in bottom 1/3 of Day 0 range
  - Day 1 or Day 2: close > 1/2 Day 0 range AND bar is green (close > open)
  - Short next day: open-to-close return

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
    print("  SHORT BOUNCE ANALYSIS — Custom Setup (15yr SP500)")
    print("=" * 70)

    db = pd.read_csv(DB_CSV)
    db["announcement_date"] = pd.to_datetime(db["announcement_date"])
    print(f"Loaded {len(db)} rows")

    # ================================================================
    # STEP 1: Filter qualifying gap-down events
    # ================================================================
    mask = (
        (db["gap_pct"] < -3)
        & (db["reaction_day_close"] < db["reaction_day_open"])  # bearish close
        & (db["volume_multiple"] > 1.5)
    )
    qual = db[mask].copy()

    # Day 0 close in bottom 1/3 of Day 0 range
    d0_range = qual["reaction_day_high"] - qual["reaction_day_low"]
    d0_close_position = (qual["reaction_day_close"] - qual["reaction_day_low"]) / d0_range
    qual["d0_range"] = d0_range
    qual["d0_close_pct"] = d0_close_position
    qual = qual[d0_range > 0]  # avoid div by zero
    qual = qual[qual["d0_close_pct"] <= (1/3)]

    print(f"Qualifying gap-down events (gap<-3%, bearish, vol>1.5x, close in bottom 1/3): {len(qual)}")
    print(f"  Tickers: {qual['ticker'].nunique()}")

    # ================================================================
    # STEP 2: Fetch Day 1-3 data and check bounce criteria
    # ================================================================
    # Day 0 midpoint = Day 0 low + 0.5 * range
    qual["d0_midpoint"] = qual["reaction_day_low"] + 0.5 * qual["d0_range"]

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

                # Determine reaction day (same logic as tiered_strategy)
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

                # Need Day 0 + Day 1 + Day 2 + Day 3 (for the short entry/exit)
                if reaction_idx + 3 >= len(dates):
                    continue

                d0_high = hist.iloc[reaction_idx]["High"]
                d0_low = hist.iloc[reaction_idx]["Low"]
                d0_range_val = d0_high - d0_low
                if d0_range_val <= 0:
                    continue
                d0_midpoint = d0_low + 0.5 * d0_range_val

                # Check Day 1 and Day 2 for bounce criteria
                for offset in [1, 2]:
                    check_idx = reaction_idx + offset
                    if check_idx >= len(dates):
                        continue

                    bar_open = hist.iloc[check_idx]["Open"]
                    bar_close = hist.iloc[check_idx]["Close"]
                    bar_high = hist.iloc[check_idx]["High"]
                    bar_low = hist.iloc[check_idx]["Low"]

                    # Criteria: close > midpoint AND green bar (close > open)
                    if bar_close > d0_midpoint and bar_close > bar_open:
                        # TRIGGERED — short next day open-to-close
                        short_day_idx = check_idx + 1
                        if short_day_idx >= len(dates):
                            continue

                        short_open = hist.iloc[short_day_idx]["Open"]
                        short_close = hist.iloc[short_day_idx]["Close"]
                        short_high = hist.iloc[short_day_idx]["High"]
                        short_low = hist.iloc[short_day_idx]["Low"]

                        # Short return: (open - close) / open * 100
                        # Positive = stock went down = win for short
                        o2c_ret = (short_open - short_close) / short_open * 100

                        # Where did bounce bar close in D0 range?
                        bounce_close_pct = (bar_close - d0_low) / d0_range_val

                        results.append({
                            "ticker": ticker,
                            "announcement_date": row["announcement_date"],
                            "gap_pct": row["gap_pct"],
                            "vol_mult": row["volume_multiple"],
                            "trigger_day": f"Day {offset}",
                            "bounce_close_pct_in_d0_range": round(bounce_close_pct, 3),
                            "d0_midpoint": round(d0_midpoint, 2),
                            "bounce_open": round(bar_open, 2),
                            "bounce_close": round(bar_close, 2),
                            "short_day_open": round(short_open, 2),
                            "short_day_close": round(short_close, 2),
                            "short_day_high": round(short_high, 2),
                            "short_day_low": round(short_low, 2),
                            "o2c_ret_pct": round(o2c_ret, 4),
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
    print("\n" + "=" * 70)
    print("  RESULTS: Short Next Day O2C After Bounce Into D0 Midpoint")
    print("=" * 70)

    n = len(df)
    wins = (df["o2c_ret_pct"] > 0).sum()
    losses = (df["o2c_ret_pct"] <= 0).sum()
    wr = wins / n * 100
    mean_ret = df["o2c_ret_pct"].mean()
    median_ret = df["o2c_ret_pct"].median()
    std_ret = df["o2c_ret_pct"].std()
    sharpe = mean_ret / std_ret * np.sqrt(252) if std_ret > 0 else 0

    gross_w = df.loc[df["o2c_ret_pct"] > 0, "o2c_ret_pct"].sum()
    gross_l = abs(df.loc[df["o2c_ret_pct"] <= 0, "o2c_ret_pct"].sum())
    pf = gross_w / gross_l if gross_l > 0 else float("inf")

    avg_win = df.loc[df["o2c_ret_pct"] > 0, "o2c_ret_pct"].mean() if wins > 0 else 0
    avg_loss = df.loc[df["o2c_ret_pct"] <= 0, "o2c_ret_pct"].mean() if losses > 0 else 0

    cumul = df["o2c_ret_pct"].sum()

    print(f"\n  OVERALL ({n} setups)")
    print(f"    Win Rate:       {wr:.1f}%  ({wins}W / {losses}L)")
    print(f"    Mean Return:    {mean_ret:+.3f}%")
    print(f"    Median Return:  {median_ret:+.3f}%")
    print(f"    Std Dev:        {std_ret:.3f}%")
    print(f"    Sharpe (ann):   {sharpe:+.2f}")
    print(f"    Profit Factor:  {pf:.2f}")
    print(f"    Avg Win:        {avg_win:+.3f}%")
    print(f"    Avg Loss:       {avg_loss:+.3f}%")
    print(f"    Cumulative:     {cumul:+.1f}%")

    # By trigger day
    for day in ["Day 1", "Day 2"]:
        sub = df[df["trigger_day"] == day]
        if len(sub) < 5:
            print(f"\n  {day}: {len(sub)} setups (insufficient)")
            continue
        n_s = len(sub)
        wr_s = (sub["o2c_ret_pct"] > 0).sum() / n_s * 100
        mean_s = sub["o2c_ret_pct"].mean()
        gw = sub.loc[sub["o2c_ret_pct"] > 0, "o2c_ret_pct"].sum()
        gl = abs(sub.loc[sub["o2c_ret_pct"] <= 0, "o2c_ret_pct"].sum())
        pf_s = gw / gl if gl > 0 else float("inf")
        print(f"\n  {day} Trigger ({n_s} setups)")
        print(f"    Win Rate:       {wr_s:.1f}%")
        print(f"    Mean Return:    {mean_s:+.3f}%")
        print(f"    Profit Factor:  {pf_s:.2f}")
        print(f"    Cumulative:     {sub['o2c_ret_pct'].sum():+.1f}%")

    # By volume bucket
    print("\n  BY VOLUME MULTIPLE:")
    for vol_label, vol_min in [("Vol >1.5x", 1.5), ("Vol >2.0x", 2.0), ("Vol >3.0x", 3.0)]:
        sub = df[df["vol_mult"] > vol_min]
        if len(sub) < 5:
            print(f"    {vol_label}: {len(sub)} setups (insufficient)")
            continue
        n_s = len(sub)
        wr_s = (sub["o2c_ret_pct"] > 0).sum() / n_s * 100
        mean_s = sub["o2c_ret_pct"].mean()
        gw = sub.loc[sub["o2c_ret_pct"] > 0, "o2c_ret_pct"].sum()
        gl = abs(sub.loc[sub["o2c_ret_pct"] <= 0, "o2c_ret_pct"].sum())
        pf_s = gw / gl if gl > 0 else float("inf")
        print(f"    {vol_label} ({n_s} setups): WR {wr_s:.1f}%, Mean {mean_s:+.3f}%, PF {pf_s:.2f}, Cumul {sub['o2c_ret_pct'].sum():+.1f}%")

    # By gap severity
    print("\n  BY GAP SEVERITY:")
    for gap_label, gap_max in [("Gap <-3%", -3), ("Gap <-5%", -5), ("Gap <-7%", -7)]:
        sub = df[df["gap_pct"] < gap_max]
        if len(sub) < 5:
            print(f"    {gap_label}: {len(sub)} setups (insufficient)")
            continue
        n_s = len(sub)
        wr_s = (sub["o2c_ret_pct"] > 0).sum() / n_s * 100
        mean_s = sub["o2c_ret_pct"].mean()
        gw = sub.loc[sub["o2c_ret_pct"] > 0, "o2c_ret_pct"].sum()
        gl = abs(sub.loc[sub["o2c_ret_pct"] <= 0, "o2c_ret_pct"].sum())
        pf_s = gw / gl if gl > 0 else float("inf")
        print(f"    {gap_label} ({n_s} setups): WR {wr_s:.1f}%, Mean {mean_s:+.3f}%, PF {pf_s:.2f}, Cumul {sub['o2c_ret_pct'].sum():+.1f}%")

    # By bounce close position in D0 range
    print("\n  BY BOUNCE CLOSE POSITION IN D0 RANGE:")
    for label, lo, hi in [("50-66%", 0.5, 0.66), ("66-80%", 0.66, 0.80), (">80%", 0.80, 2.0)]:
        sub = df[(df["bounce_close_pct_in_d0_range"] >= lo) & (df["bounce_close_pct_in_d0_range"] < hi)]
        if len(sub) < 3:
            print(f"    {label}: {len(sub)} setups (insufficient)")
            continue
        n_s = len(sub)
        wr_s = (sub["o2c_ret_pct"] > 0).sum() / n_s * 100
        mean_s = sub["o2c_ret_pct"].mean()
        print(f"    {label} ({n_s} setups): WR {wr_s:.1f}%, Mean {mean_s:+.3f}%, Cumul {sub['o2c_ret_pct'].sum():+.1f}%")

    # Yearly breakdown
    df["year"] = pd.to_datetime(df["announcement_date"]).dt.year
    print("\n  YEARLY BREAKDOWN:")
    yearly = df.groupby("year").agg(
        n=("o2c_ret_pct", "count"),
        wr=("o2c_ret_pct", lambda x: (x > 0).mean() * 100),
        mean=("o2c_ret_pct", "mean"),
        cumul=("o2c_ret_pct", "sum"),
    )
    for yr, r in yearly.iterrows():
        marker = " *" if r["cumul"] < 0 else ""
        print(f"    {yr}: {int(r['n']):>3} trades, WR {r['wr']:>5.1f}%, Mean {r['mean']:>+6.3f}%, Cumul {r['cumul']:>+7.1f}%{marker}")

    # Save
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    csv_path = os.path.join(ANALYSIS_DIR, "sp500_short_bounce_analysis.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    log_path = os.path.join(ANALYSIS_DIR, "sp500_short_bounce_analysis_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("SHORT BOUNCE ANALYSIS — Custom Setup (15yr SP500)\n")
        f.write("=" * 70 + "\n\n")
        f.write("Setup:\n")
        f.write("  - Gap < -3%, bearish close (close < open), vol > 1.5x\n")
        f.write("  - Day 0 close in bottom 1/3 of Day 0 range\n")
        f.write("  - Day 1 or Day 2: close > 1/2 Day 0 range AND green bar (close > open)\n")
        f.write("  - Short next day: open-to-close return\n\n")
        f.write(f"Total setups: {n}\n")
        f.write(f"Win Rate:      {wr:.1f}%\n")
        f.write(f"Mean Return:   {mean_ret:+.3f}%\n")
        f.write(f"Median Return: {median_ret:+.3f}%\n")
        f.write(f"Sharpe (ann):  {sharpe:+.2f}\n")
        f.write(f"Profit Factor: {pf:.2f}\n")
        f.write(f"Avg Win:       {avg_win:+.3f}%\n")
        f.write(f"Avg Loss:      {avg_loss:+.3f}%\n")
        f.write(f"Cumulative:    {cumul:+.1f}%\n")
    print(f"Saved: {log_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()

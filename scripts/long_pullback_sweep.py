"""
Long Pullback Sweep — Mega/Large/Mid Only

Sweeps across:
  - Gap size: 3%, 4%, 5%, 6%, 7%, 8%, 10%
  - Volume multiple: 1.5x, 2.0x, 2.5x, 3.0x, 4.0x
  - Day 0 close position: top 50%, top 40%, top 33%, top 25%, top 20%

Base setup:
  - Gap > X%, bullish close, vol > Y, close in top Z of D0 range
  - Day 1 or Day 2: close < 1/2 D0 range AND red bar
  - Long next day: O2C and C2C

Filtered to Mega (>$200B), Large ($50-200B), Mid ($15-50B) only.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import time
import os
import json

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
DB_CSV = os.path.join(OUT_DIR, "misc", "sp500_earnings_gappers_15yr.csv")
MCAP_CACHE = os.path.join(OUT_DIR, "misc", "sp500_marketcap_cache.json")
ANALYSIS_DIR = os.path.join(OUT_DIR, "analysis_sp500")

# Sweep parameters
GAP_THRESHOLDS = [3, 4, 5, 6, 7, 8, 10]
VOL_THRESHOLDS = [1.5, 2.0, 2.5, 3.0, 4.0]
# Close position: fraction from top (e.g., 0.50 = top 50%, 0.33 = top 33%)
CLOSE_TOP_FRACTIONS = [0.50, 0.40, 0.33, 0.25, 0.20]


def mcap_bucket(mcap_b):
    if mcap_b >= 200: return "Mega"
    elif mcap_b >= 50: return "Large"
    elif mcap_b >= 15: return "Mid"
    else: return "Small"


def main():
    print("=" * 70)
    print("  LONG PULLBACK SWEEP — Mega/Large/Mid Only (15yr SP500)")
    print("=" * 70)

    db = pd.read_csv(DB_CSV)
    db["announcement_date"] = pd.to_datetime(db["announcement_date"])
    print(f"Loaded {len(db)} rows")

    # Load market caps
    mcaps = {}
    if os.path.exists(MCAP_CACHE):
        with open(MCAP_CACHE) as f:
            mcaps = json.load(f)
    print(f"Market cap cache: {len(mcaps)} tickers")

    # Fetch missing market caps for qualifying tickers
    broad_mask = (
        (db["gap_pct"] > 3)
        & (db["reaction_day_close"] > db["reaction_day_open"])
        & (db["volume_multiple"] > 1.5)
    )
    broad_qual = db[broad_mask]
    all_tickers_needed = sorted(broad_qual["ticker"].unique())
    missing = [t for t in all_tickers_needed if t not in mcaps]
    if missing:
        print(f"Fetching market caps for {len(missing)} tickers...")
        for ticker in missing:
            try:
                info = yf.Ticker(ticker).fast_info
                mc = getattr(info, "market_cap", None)
                if mc and mc > 0:
                    mcaps[ticker] = mc
            except Exception:
                pass
        with open(MCAP_CACHE, "w") as f:
            json.dump(mcaps, f, indent=2)
        print(f"Updated cache: {len(mcaps)} tickers")

    # Tag tickers with buckets, filter to Mega/Large/Mid
    valid_tickers = set()
    ticker_buckets = {}
    for t in all_tickers_needed:
        mc = mcaps.get(t)
        if mc:
            b = mcap_bucket(mc / 1e9)
            if b in ("Mega", "Large", "Mid"):
                valid_tickers.add(t)
                ticker_buckets[t] = b

    print(f"Mega/Large/Mid tickers: {len(valid_tickers)}")
    bucket_counts = {}
    for b in ticker_buckets.values():
        bucket_counts[b] = bucket_counts.get(b, 0) + 1
    for b in ["Mega", "Large", "Mid"]:
        print(f"  {b}: {bucket_counts.get(b, 0)}")

    # ================================================================
    # STEP 1: Pre-compute D0 metrics for all qualifying events
    # ================================================================
    qual = db[broad_mask & db["ticker"].isin(valid_tickers)].copy()
    d0_range = qual["reaction_day_high"] - qual["reaction_day_low"]
    qual["d0_range"] = d0_range
    qual["d0_close_pct"] = (qual["reaction_day_close"] - qual["reaction_day_low"]) / d0_range
    qual = qual[d0_range > 0].copy()
    qual["d0_midpoint"] = qual["reaction_day_low"] + 0.5 * qual["d0_range"]
    qual["bucket"] = qual["ticker"].map(ticker_buckets)

    print(f"Broad qualifying events (Mega/Large/Mid, gap>3%, bullish, vol>1.5x): {len(qual)}")

    # ================================================================
    # STEP 2: Fetch price data for all tickers and find all pullback setups
    # ================================================================
    print("\nFetching price data and finding pullback setups...")

    # Store all potential setups with their attributes so we can filter later
    all_setups = []
    tickers = sorted(qual["ticker"].unique())
    done = 0
    total = len(tickers)

    for ticker in tickers:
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

                if reaction_idx + 4 >= len(dates):
                    continue

                d0_high = hist.iloc[reaction_idx]["High"]
                d0_low = hist.iloc[reaction_idx]["Low"]
                d0_range_val = d0_high - d0_low
                if d0_range_val <= 0:
                    continue
                d0_midpoint = d0_low + 0.5 * d0_range_val
                d0_close_pct = (hist.iloc[reaction_idx]["Close"] - d0_low) / d0_range_val

                # Check Day 1 and Day 2 for pullback
                for offset in [1, 2]:
                    check_idx = reaction_idx + offset
                    if check_idx >= len(dates):
                        continue

                    bar_open = hist.iloc[check_idx]["Open"]
                    bar_close = hist.iloc[check_idx]["Close"]

                    # Red bar and close below midpoint
                    if bar_close < d0_midpoint and bar_close < bar_open:
                        long_day_idx = check_idx + 1
                        if long_day_idx + 1 >= len(dates):
                            continue

                        long_open = hist.iloc[long_day_idx]["Open"]
                        long_close = hist.iloc[long_day_idx]["Close"]

                        o2c_ret = (long_close - long_open) / long_open * 100
                        c2c_ret = (long_close - bar_close) / bar_close * 100

                        pullback_close_pct = (bar_close - d0_low) / d0_range_val

                        all_setups.append({
                            "ticker": ticker,
                            "bucket": ticker_buckets.get(ticker, "?"),
                            "announcement_date": row["announcement_date"],
                            "gap_pct": row["gap_pct"],
                            "vol_mult": row["volume_multiple"],
                            "d0_close_pct": round(d0_close_pct, 4),
                            "trigger_day": offset,
                            "pullback_close_pct": round(pullback_close_pct, 4),
                            "o2c_ret_pct": round(o2c_ret, 4),
                            "c2c_ret_pct": round(c2c_ret, 4),
                        })
                        break

        except Exception:
            pass

        if done % 25 == 0:
            print(f"  ... {done}/{total} tickers ({len(all_setups)} setups)")
        time.sleep(0.3)

    print(f"\nTotal setups found: {len(all_setups)}")

    if not all_setups:
        print("No setups found!")
        return

    df = pd.DataFrame(all_setups)
    df["year"] = pd.to_datetime(df["announcement_date"]).dt.year

    # ================================================================
    # STEP 3: SWEEP
    # ================================================================
    print("\n" + "=" * 70)
    print("  PARAMETER SWEEP RESULTS")
    print("=" * 70)

    sweep_results = []

    for gap_min in GAP_THRESHOLDS:
        for vol_min in VOL_THRESHOLDS:
            for close_top in CLOSE_TOP_FRACTIONS:
                close_min = 1.0 - close_top  # e.g., top 33% = close_pct >= 0.667

                sub = df[
                    (df["gap_pct"] > gap_min)
                    & (df["vol_mult"] > vol_min)
                    & (df["d0_close_pct"] >= close_min)
                ]

                n = len(sub)
                if n < 10:
                    continue

                for ret_col, ret_label in [("o2c_ret_pct", "O2C"), ("c2c_ret_pct", "C2C")]:
                    rets = sub[ret_col]
                    wins = (rets > 0).sum()
                    wr = wins / n * 100
                    mean_ret = rets.mean()
                    std_ret = rets.std()
                    sharpe = mean_ret / std_ret * np.sqrt(252) if std_ret > 0 else 0
                    gw = rets[rets > 0].sum()
                    gl = abs(rets[rets <= 0].sum())
                    pf = gw / gl if gl > 0 else float("inf")
                    cumul = rets.sum()

                    # Yearly consistency
                    yearly_r = sub.groupby("year")[ret_col].sum()
                    winning_years = (yearly_r > 0).sum()
                    total_years = len(yearly_r)

                    sweep_results.append({
                        "gap_min": gap_min,
                        "vol_min": vol_min,
                        "close_top_pct": int(close_top * 100),
                        "ret_type": ret_label,
                        "n": n,
                        "wr": round(wr, 1),
                        "mean_ret": round(mean_ret, 3),
                        "sharpe": round(sharpe, 2),
                        "pf": round(pf, 2),
                        "cumul": round(cumul, 1),
                        "win_yrs": f"{winning_years}/{total_years}",
                    })

    sweep_df = pd.DataFrame(sweep_results)

    # ================================================================
    # STEP 4: Print top results by Sharpe
    # ================================================================

    for ret_type in ["O2C", "C2C"]:
        rdf = sweep_df[sweep_df["ret_type"] == ret_type].copy()
        rdf = rdf.sort_values("sharpe", ascending=False)

        print(f"\n  TOP 25 COMBINATIONS — {ret_type} (sorted by Sharpe)")
        print(f"  {'Gap':>5} {'Vol':>5} {'ClTop':>6} {'N':>5} {'WR%':>6} {'Mean':>8} {'Sharpe':>7} {'PF':>6} {'Cumul':>8} {'WinYrs':>8}")
        print("  " + "-" * 75)

        for _, r in rdf.head(25).iterrows():
            print(f"  {r['gap_min']:>4}% {r['vol_min']:>5.1f}x {r['close_top_pct']:>5}% {r['n']:>5} {r['wr']:>5.1f}% {r['mean_ret']:>+7.3f}% {r['sharpe']:>+6.2f} {r['pf']:>5.2f} {r['cumul']:>+7.1f}% {r['win_yrs']:>8}")

    # ================================================================
    # STEP 5: Print top results by Profit Factor (min 20 trades)
    # ================================================================
    for ret_type in ["O2C", "C2C"]:
        rdf = sweep_df[(sweep_df["ret_type"] == ret_type) & (sweep_df["n"] >= 20)].copy()
        rdf = rdf.sort_values("pf", ascending=False)

        print(f"\n  TOP 25 COMBINATIONS — {ret_type} (sorted by PF, min 20 trades)")
        print(f"  {'Gap':>5} {'Vol':>5} {'ClTop':>6} {'N':>5} {'WR%':>6} {'Mean':>8} {'Sharpe':>7} {'PF':>6} {'Cumul':>8} {'WinYrs':>8}")
        print("  " + "-" * 75)

        for _, r in rdf.head(25).iterrows():
            print(f"  {r['gap_min']:>4}% {r['vol_min']:>5.1f}x {r['close_top_pct']:>5}% {r['n']:>5} {r['wr']:>5.1f}% {r['mean_ret']:>+7.3f}% {r['sharpe']:>+6.2f} {r['pf']:>5.02f} {r['cumul']:>+7.1f}% {r['win_yrs']:>8}")

    # ================================================================
    # STEP 6: Best by bucket
    # ================================================================
    print("\n\n  BEST COMBOS BY MARKET CAP BUCKET (C2C, min 10 trades):")
    for bucket in ["Mega", "Large", "Mid"]:
        bdf = df[df["bucket"] == bucket]
        print(f"\n  --- {bucket} ---")

        best_sharpe = -999
        best_row = None

        for gap_min in GAP_THRESHOLDS:
            for vol_min in VOL_THRESHOLDS:
                for close_top in CLOSE_TOP_FRACTIONS:
                    close_min = 1.0 - close_top
                    sub = bdf[
                        (bdf["gap_pct"] > gap_min)
                        & (bdf["vol_mult"] > vol_min)
                        & (bdf["d0_close_pct"] >= close_min)
                    ]
                    n = len(sub)
                    if n < 10:
                        continue
                    rets = sub["c2c_ret_pct"]
                    mean_ret = rets.mean()
                    std_ret = rets.std()
                    sharpe = mean_ret / std_ret * np.sqrt(252) if std_ret > 0 else 0
                    gw = rets[rets > 0].sum()
                    gl = abs(rets[rets <= 0].sum())
                    pf = gw / gl if gl > 0 else float("inf")
                    wr = (rets > 0).mean() * 100

                    if sharpe > best_sharpe:
                        best_sharpe = sharpe
                        best_row = {
                            "gap_min": gap_min, "vol_min": vol_min,
                            "close_top": int(close_top * 100),
                            "n": n, "wr": wr, "mean": mean_ret,
                            "sharpe": sharpe, "pf": pf, "cumul": rets.sum(),
                        }

        if best_row:
            r = best_row
            print(f"    Best: Gap>{r['gap_min']}% Vol>{r['vol_min']}x CloseTop{r['close_top']}%")
            print(f"    N={r['n']}, WR={r['wr']:.1f}%, Mean={r['mean']:+.3f}%, Sharpe={r['sharpe']:+.2f}, PF={r['pf']:.2f}, Cumul={r['cumul']:+.1f}%")

    # ================================================================
    # STEP 7: Day 1 only vs Day 1+2
    # ================================================================
    print("\n\n  DAY 1 ONLY vs DAY 1+2 (C2C, best overall combo from sweep):")
    c2c_best = sweep_df[(sweep_df["ret_type"] == "C2C") & (sweep_df["n"] >= 20)].sort_values("sharpe", ascending=False)
    if len(c2c_best) > 0:
        best = c2c_best.iloc[0]
        gap_min = best["gap_min"]
        vol_min = best["vol_min"]
        close_min = 1.0 - best["close_top_pct"] / 100

        for day_label, day_filter in [("Day 1 only", [1]), ("Day 2 only", [2]), ("Day 1+2", [1, 2])]:
            sub = df[
                (df["gap_pct"] > gap_min)
                & (df["vol_mult"] > vol_min)
                & (df["d0_close_pct"] >= close_min)
                & (df["trigger_day"].isin(day_filter))
            ]
            n = len(sub)
            if n < 5:
                print(f"    {day_label}: {n} setups (insufficient)")
                continue
            rets = sub["c2c_ret_pct"]
            wr = (rets > 0).mean() * 100
            sharpe = rets.mean() / rets.std() * np.sqrt(252) if rets.std() > 0 else 0
            gw = rets[rets > 0].sum()
            gl = abs(rets[rets <= 0].sum())
            pf = gw / gl if gl > 0 else float("inf")
            print(f"    {day_label}: N={n}, WR={wr:.1f}%, Mean={rets.mean():+.3f}%, Sharpe={sharpe:+.2f}, PF={pf:.2f}, Cumul={rets.sum():+.1f}%")

    # ================================================================
    # STEP 8: Save
    # ================================================================
    os.makedirs(ANALYSIS_DIR, exist_ok=True)

    sweep_path = os.path.join(ANALYSIS_DIR, "sp500_long_pullback_sweep.csv")
    sweep_df.to_csv(sweep_path, index=False)
    print(f"\nSaved sweep: {sweep_path}")

    setups_path = os.path.join(ANALYSIS_DIR, "sp500_long_pullback_sweep_setups.csv")
    df.to_csv(setups_path, index=False)
    print(f"Saved setups: {setups_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()

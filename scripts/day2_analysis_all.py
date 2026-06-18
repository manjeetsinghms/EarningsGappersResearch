"""Day 2 follow-through analysis for ALL market cap buckets.

Mega/Large: gap>3%, vol>1.5x
Mid/Small:  gap>5%, vol>2.0x
All require bullish D1 close (close > open).
"""

import pandas as pd
import json
import os
import numpy as np
import yfinance as yf
import time

MISC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "misc")
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "day2_analysis")

gappers = pd.read_csv(os.path.join(MISC, "sp500_earnings_gappers.csv"))
with open(os.path.join(MISC, "sp500_marketcap_cache.json")) as f:
    mcaps = json.load(f)


def mcap_bucket(mcap_b):
    if mcap_b >= 200:
        return "Mega"
    elif mcap_b >= 50:
        return "Large"
    elif mcap_b >= 15:
        return "Mid"
    else:
        return "Small"


def mcap_group(bucket):
    return "Mega/Large" if bucket in ("Mega", "Large") else "Mid/Small"


# Assign buckets to all tickers
ticker_buckets = {}
for t, v in mcaps.items():
    ticker_buckets[t] = mcap_bucket(v / 1e9)

# Build qualifying mask using tiered thresholds
qualified_rows = []
for idx, row in gappers.iterrows():
    ticker = row["ticker"]
    bucket = ticker_buckets.get(ticker)
    if bucket is None:
        continue
    if row["reaction_day_close"] <= row["reaction_day_open"]:
        continue
    if bucket in ("Mega", "Large"):
        if row["gap_pct"] > 3 and row["volume_multiple"] > 1.5:
            qualified_rows.append(idx)
    else:  # Mid, Small
        if row["gap_pct"] > 5 and row["volume_multiple"] > 2.0:
            qualified_rows.append(idx)

qualified = gappers.loc[qualified_rows].copy()
print(f"Qualifying events (tiered thresholds): {len(qualified)}")
print(f"Unique tickers: {qualified['ticker'].nunique()}")

qualified["announcement_date"] = pd.to_datetime(qualified["announcement_date"])

results = []
done = 0
total = qualified["ticker"].nunique()

for ticker, group in qualified.groupby("ticker"):
    done += 1
    bucket = ticker_buckets.get(ticker, "?")
    grp = mcap_group(bucket)

    try:
        ann_dates = group["announcement_date"]
        start = (ann_dates.min() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        end = (ann_dates.max() + pd.Timedelta(days=15)).strftime("%Y-%m-%d")

        hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
        if hist.empty:
            continue
        if hist.index.tz is not None:
            hist.index = hist.index.tz_localize(None)
        dates = hist.index

        for _, row in group.iterrows():
            ann_date = row["announcement_date"]
            ann_idx = dates.searchsorted(ann_date)
            if ann_idx >= len(dates) or ann_idx < 1:
                continue

            ann_trading = dates[ann_idx]
            prev_close_val = hist.loc[dates[ann_idx - 1], "Close"]
            same_gap = abs(
                (hist.loc[ann_trading, "Open"] - prev_close_val) / prev_close_val * 100
            )

            if ann_idx + 1 < len(dates):
                ann_close_val = hist.loc[ann_trading, "Close"]
                next_gap = abs(
                    (hist.loc[dates[ann_idx + 1], "Open"] - ann_close_val)
                    / ann_close_val
                    * 100
                )
                reaction_idx = ann_idx + 1 if next_gap > same_gap else ann_idx
            else:
                reaction_idx = ann_idx

            d2_idx = reaction_idx + 1
            if d2_idx >= len(dates) or reaction_idx < 14:
                continue

            d1_high = hist.iloc[reaction_idx]["High"]
            d1_close = hist.iloc[reaction_idx]["Close"]
            d1_open = hist.iloc[reaction_idx]["Open"]
            d1_low = hist.iloc[reaction_idx]["Low"]
            d1_range = d1_high - d1_low

            d2_close = hist.iloc[d2_idx]["Close"]
            d2_high = hist.iloc[d2_idx]["High"]
            d2_low = hist.iloc[d2_idx]["Low"]
            d2_open = hist.iloc[d2_idx]["Open"]

            close_position = (d1_close - d1_low) / d1_range if d1_range > 0 else 0.5

            if close_position >= 0.667:
                close_zone = "Top 33%"
            elif close_position >= 0.333:
                close_zone = "Middle 33%"
            else:
                close_zone = "Bottom 33%"

            # ATR(14) using 14 days BEFORE reaction day
            tr_values = []
            for k in range(reaction_idx - 14, reaction_idx):
                h = hist.iloc[k]["High"]
                l = hist.iloc[k]["Low"]
                pc = hist.iloc[k - 1]["Close"] if k > 0 else l
                tr = max(h - l, abs(h - pc), abs(l - pc))
                tr_values.append(tr)
            atr_14 = np.mean(tr_values)

            d1_range_vs_atr = d1_range / atr_14 if atr_14 > 0 else 0

            results.append(
                {
                    "ticker": ticker,
                    "bucket": bucket,
                    "group": grp,
                    "announcement_date": ann_date.strftime("%Y-%m-%d"),
                    "gap_pct": row["gap_pct"],
                    "vol_mult": row["volume_multiple"],
                    "d1_open": round(d1_open, 2),
                    "d1_high": round(d1_high, 2),
                    "d1_low": round(d1_low, 2),
                    "d1_close": round(d1_close, 2),
                    "d1_range": round(d1_range, 2),
                    "atr_14": round(atr_14, 2),
                    "d1_range_vs_atr": round(d1_range_vs_atr, 2),
                    "close_position": round(close_position, 3),
                    "close_zone": close_zone,
                    "d2_open": round(d2_open, 2),
                    "d2_close": round(d2_close, 2),
                    "d2_high": round(d2_high, 2),
                    "d2_low": round(d2_low, 2),
                    "d2_close_above_d1_high": d2_close > d1_high,
                    "d2_high_above_d1_high": d2_high > d1_high,
                    "d2_low_below_d1_low": d2_low < d1_low,
                    "d2_low_below_d1_open": d2_low < d1_open,
                    "d2_close_above_d1_open": d2_close > d1_open,
                }
            )
    except Exception:
        pass

    if done % 20 == 0:
        print(f"  ... {done}/{total} tickers done")
    time.sleep(0.3)

df = pd.DataFrame(results)
os.makedirs(OUT_DIR, exist_ok=True)
df.to_csv(os.path.join(OUT_DIR, "day2_all_caps_data.csv"), index=False)


def print_stats(data, label):
    n = len(data)
    if n == 0:
        print(f"\n  {label}: no data")
        return
    na = data["d2_close_above_d1_high"].sum()
    nb = n - na
    nh = data["d2_high_above_d1_high"].sum()
    above = data[data["d2_close_above_d1_high"]]
    below = data[~data["d2_close_above_d1_high"]]

    print(f"\n{'='*70}")
    print(f"  {label}  ({n} events)")
    print(f"{'='*70}")
    print(f"  D2 close > D1 high: {na}/{n} = {na/n*100:.1f}%")
    print(f"  D2 high > D1 high (intraday): {nh}/{n} = {nh/n*100:.1f}%")

    print(f"\n  Close Zone:")
    for zone in ["Top 33%", "Middle 33%", "Bottom 33%"]:
        zall = data[data["close_zone"] == zone]
        zn = len(zall)
        if zn == 0:
            continue
        za = zall["d2_close_above_d1_high"].sum()
        print(f"    {zone}: {za}/{zn} = {za/zn*100:.1f}%")

    print(f"\n  Volume Bucket:")
    for vlo, vhi, vlabel in [(1.5, 2.0, "1.5-2x"), (2.0, 3.0, "2-3x"),
                              (3.0, 5.0, "3-5x"), (5.0, 100, "5x+")]:
        sub = data[(data["vol_mult"] >= vlo) & (data["vol_mult"] < vhi)]
        sn = len(sub)
        if sn == 0:
            continue
        sa = sub["d2_close_above_d1_high"].sum()
        print(f"    Vol {vlabel}: {sa}/{sn} = {sa/sn*100:.1f}%")

    print(f"\n  D1 Range/ATR Bucket:")
    for rlo, rhi, rlabel in [(0, 1.5, "<1.5x"), (1.5, 2.5, "1.5-2.5x"),
                              (2.5, 4.0, "2.5-4x"), (4.0, 100, "4x+")]:
        sub = data[(data["d1_range_vs_atr"] >= rlo) & (data["d1_range_vs_atr"] < rhi)]
        sn = len(sub)
        if sn == 0:
            continue
        sa = sub["d2_close_above_d1_high"].sum()
        print(f"    Range {rlabel}: {sa}/{sn} = {sa/sn*100:.1f}%")

    print(f"\n  Vol mult (mean): Above={above['vol_mult'].mean():.2f}x  Below={below['vol_mult'].mean():.2f}x")
    print(f"  Range/ATR (mean): Above={above['d1_range_vs_atr'].mean():.2f}x  Below={below['d1_range_vs_atr'].mean():.2f}x")


# Print stats for each group
print_stats(df, "ALL CAPS COMBINED")
print_stats(df[df["group"] == "Mega/Large"], "MEGA / LARGE (gap>3%, vol>1.5x)")
print_stats(df[df["group"] == "Mid/Small"], "MID / SMALL (gap>5%, vol>2x)")

for b in ["Mega", "Large", "Mid", "Small"]:
    print_stats(df[df["bucket"] == b], b.upper())

print(f"\nSaved data: {os.path.join(OUT_DIR, 'day2_all_caps_data.csv')}")
print("Done.")

"""Day 2 characteristics analysis: when does Day 2 close above Day 1 High?"""

import pandas as pd
import json
import os
import numpy as np
import yfinance as yf
import time

MISC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "misc")

gappers = pd.read_csv(os.path.join(MISC, "sp500_earnings_gappers.csv"))
with open(os.path.join(MISC, "sp500_marketcap_cache.json")) as f:
    mcaps = json.load(f)

mega_large = {t for t, v in mcaps.items() if v / 1e9 >= 50}

mask = (
    (gappers["gap_pct"] > 3)
    & (gappers["volume_multiple"] > 1.5)
    & (gappers["reaction_day_close"] > gappers["reaction_day_open"])
    & (gappers["ticker"].isin(mega_large))
)
qualified = gappers[mask].copy()
print(f"Qualifying events: {len(qualified)}")

qualified["announcement_date"] = pd.to_datetime(qualified["announcement_date"])

results = []
done = 0
total = qualified["ticker"].nunique()

for ticker, group in qualified.groupby("ticker"):
    done += 1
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

        mcap_val = mcaps.get(ticker, 0)
        bucket = "Mega" if mcap_val / 1e9 >= 200 else "Large"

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

            # D1 close position within D1 range (0=low, 1=high)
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
                    "d2_close": round(d2_close, 2),
                    "d2_high": round(d2_high, 2),
                    "d2_close_above_d1_high": d2_close > d1_high,
                    "d2_high_above_d1_high": d2_high > d1_high,
                }
            )
    except Exception:
        pass

    if done % 10 == 0:
        print(f"  ... {done}/{total} tickers done")
    time.sleep(0.3)

df = pd.DataFrame(results)
n = len(df)
above = df[df["d2_close_above_d1_high"]]
below = df[~df["d2_close_above_d1_high"]]
na = len(above)
nb = len(below)

print(f"\nTotal events: {n}")
print(f"Day 2 closed ABOVE D1 High: {na} ({na/n*100:.1f}%)")
print(f"Day 2 closed AT/BELOW D1 High: {nb} ({nb/n*100:.1f}%)")

print(f"\n{'='*80}")
print("1) DAY 1 CLOSE ZONE ANALYSIS")
print(f"{'='*80}")

for zone in ["Top 33%", "Middle 33%", "Bottom 33%"]:
    zone_all = df[df["close_zone"] == zone]
    zone_above = zone_all[zone_all["d2_close_above_d1_high"]]
    zn = len(zone_all)
    za = len(zone_above)
    if zn == 0:
        continue
    print(f"\n  {zone} of D1 range:")
    print(f"    Total events: {zn} ({zn/n*100:.1f}% of all)")
    print(f"    D2 close > D1 high: {za}/{zn} = {za/zn*100:.1f}%")

print(f"\n  Among D2-above-D1-high cases ({na} trades):")
for zone in ["Top 33%", "Middle 33%", "Bottom 33%"]:
    za = len(above[above["close_zone"] == zone])
    print(f"    {zone}: {za}/{na} = {za/na*100:.1f}%")

print(f"\n  Among D2-at/below-D1-high cases ({nb} trades):")
for zone in ["Top 33%", "Middle 33%", "Bottom 33%"]:
    zb = len(below[below["close_zone"] == zone])
    print(f"    {zone}: {zb}/{nb} = {zb/nb*100:.1f}%")

print(f"\n{'='*80}")
print("2) VOLUME MULTIPLE ON DAY 1")
print(f"{'='*80}")

print(f"\n  D2 closed ABOVE D1 High ({na} trades):")
print(f"    Mean vol mult:   {above['vol_mult'].mean():.2f}x")
print(f"    Median vol mult: {above['vol_mult'].median():.2f}x")
print(f"    Min:  {above['vol_mult'].min():.2f}x   Max: {above['vol_mult'].max():.2f}x")

print(f"\n  D2 closed AT/BELOW D1 High ({nb} trades):")
print(f"    Mean vol mult:   {below['vol_mult'].mean():.2f}x")
print(f"    Median vol mult: {below['vol_mult'].median():.2f}x")
print(f"    Min:  {below['vol_mult'].min():.2f}x   Max: {below['vol_mult'].max():.2f}x")

print(f"\n  By volume bucket:")
for vlo, vhi, vlabel in [
    (1.5, 2.0, "1.5-2x"),
    (2.0, 3.0, "2-3x"),
    (3.0, 5.0, "3-5x"),
    (5.0, 100, "5x+"),
]:
    sub = df[(df["vol_mult"] >= vlo) & (df["vol_mult"] < vhi)]
    sn = len(sub)
    if sn == 0:
        continue
    sa = sub["d2_close_above_d1_high"].sum()
    print(f"    Vol {vlabel}: D2 > D1 high: {sa}/{sn} = {sa/sn*100:.1f}%")

print(f"\n{'='*80}")
print("3) DAY 1 RANGE vs PRE-EARNINGS ATR(14)")
print(f"{'='*80}")

print(f"\n  D2 closed ABOVE D1 High ({na} trades):")
print(f"    Mean D1 range/ATR:   {above['d1_range_vs_atr'].mean():.2f}x")
print(f"    Median D1 range/ATR: {above['d1_range_vs_atr'].median():.2f}x")

print(f"\n  D2 closed AT/BELOW D1 High ({nb} trades):")
print(f"    Mean D1 range/ATR:   {below['d1_range_vs_atr'].mean():.2f}x")
print(f"    Median D1 range/ATR: {below['d1_range_vs_atr'].median():.2f}x")

print(f"\n  By D1 range/ATR bucket:")
for rlo, rhi, rlabel in [
    (0, 1.5, "<1.5x ATR"),
    (1.5, 2.5, "1.5-2.5x ATR"),
    (2.5, 4.0, "2.5-4x ATR"),
    (4.0, 100, "4x+ ATR"),
]:
    sub = df[(df["d1_range_vs_atr"] >= rlo) & (df["d1_range_vs_atr"] < rhi)]
    sn = len(sub)
    if sn == 0:
        continue
    sa = sub["d2_close_above_d1_high"].sum()
    print(f"    Range {rlabel}: D2 > D1 high: {sa}/{sn} = {sa/sn*100:.1f}%")

print(f"\n{'='*80}")
print("CROSS-TAB: Close Zone x D1 Range/ATR")
print(f"{'='*80}")
for zone in ["Top 33%", "Middle 33%", "Bottom 33%"]:
    print(f"\n  {zone}:")
    for rlo, rhi, rlabel in [
        (0, 1.5, "<1.5x ATR"),
        (1.5, 2.5, "1.5-2.5x ATR"),
        (2.5, 4.0, "2.5-4x ATR"),
        (4.0, 100, "4x+ ATR"),
    ]:
        sub = df[
            (df["close_zone"] == zone)
            & (df["d1_range_vs_atr"] >= rlo)
            & (df["d1_range_vs_atr"] < rhi)
        ]
        sn = len(sub)
        if sn < 3:
            continue
        sa = sub["d2_close_above_d1_high"].sum()
        print(f"    Range {rlabel}: D2 > D1 high: {sa}/{sn} = {sa/sn*100:.1f}%")

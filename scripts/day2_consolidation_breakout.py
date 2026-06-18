"""Consolidation-breakout pattern after earnings gap-up.

Pattern:
  D1: Qualifying earnings gap-up with bullish close (close > open)
  D2 & D3: Both open AND close within D1 range [D1 low, D1 high]
  D4: "breakout bar" — check if it breaks above D1 high

Tiered thresholds:
  Mega/Large: gap>3%, vol>1.5x
  Mid/Small:  gap>5%, vol>2.0x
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


ticker_buckets = {}
for t, v in mcaps.items():
    ticker_buckets[t] = mcap_bucket(v / 1e9)

# Build qualifying rows using tiered thresholds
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
    else:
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
        end = (ann_dates.max() + pd.Timedelta(days=20)).strftime("%Y-%m-%d")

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

            # Need D1, D2, D3, D4 — so reaction_idx + 3 must exist
            d2_idx = reaction_idx + 1
            d3_idx = reaction_idx + 2
            d4_idx = reaction_idx + 3
            if d4_idx >= len(dates):
                continue

            d1_high = hist.iloc[reaction_idx]["High"]
            d1_low = hist.iloc[reaction_idx]["Low"]
            d1_open = hist.iloc[reaction_idx]["Open"]
            d1_close = hist.iloc[reaction_idx]["Close"]
            d1_range = d1_high - d1_low

            d2_open = hist.iloc[d2_idx]["Open"]
            d2_close = hist.iloc[d2_idx]["Close"]
            d2_high = hist.iloc[d2_idx]["High"]
            d2_low = hist.iloc[d2_idx]["Low"]

            d3_open = hist.iloc[d3_idx]["Open"]
            d3_close = hist.iloc[d3_idx]["Close"]
            d3_high = hist.iloc[d3_idx]["High"]
            d3_low = hist.iloc[d3_idx]["Low"]

            d4_open = hist.iloc[d4_idx]["Open"]
            d4_close = hist.iloc[d4_idx]["Close"]
            d4_high = hist.iloc[d4_idx]["High"]
            d4_low = hist.iloc[d4_idx]["Low"]

            # Check consolidation: D2 and D3 open AND close within D1 range
            d2_inside = (d2_open >= d1_low and d2_open <= d1_high and
                         d2_close >= d1_low and d2_close <= d1_high)
            d3_inside = (d3_open >= d1_low and d3_open <= d1_high and
                         d3_close >= d1_low and d3_close <= d1_high)
            consolidation = d2_inside and d3_inside

            # Also check if D2/D3 highs/lows stay within range (tighter definition)
            d2_fully_inside = (d2_low >= d1_low and d2_high <= d1_high)
            d3_fully_inside = (d3_low >= d1_low and d3_high <= d1_high)
            tight_consolidation = d2_fully_inside and d3_fully_inside

            # D4 breakout checks
            d4_close_above_d1_high = d4_close > d1_high
            d4_high_above_d1_high = d4_high > d1_high

            # ATR(14) for context
            if reaction_idx >= 14:
                tr_values = []
                for k in range(reaction_idx - 14, reaction_idx):
                    h = hist.iloc[k]["High"]
                    l = hist.iloc[k]["Low"]
                    pc = hist.iloc[k - 1]["Close"] if k > 0 else l
                    tr = max(h - l, abs(h - pc), abs(l - pc))
                    tr_values.append(tr)
                atr_14 = np.mean(tr_values)
            else:
                atr_14 = d1_range  # fallback

            d1_range_vs_atr = d1_range / atr_14 if atr_14 > 0 else 0

            # D1 close position
            close_position = (d1_close - d1_low) / d1_range if d1_range > 0 else 0.5

            results.append({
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
                "d2_open": round(d2_open, 2), "d2_close": round(d2_close, 2),
                "d2_high": round(d2_high, 2), "d2_low": round(d2_low, 2),
                "d3_open": round(d3_open, 2), "d3_close": round(d3_close, 2),
                "d3_high": round(d3_high, 2), "d3_low": round(d3_low, 2),
                "d4_open": round(d4_open, 2), "d4_close": round(d4_close, 2),
                "d4_high": round(d4_high, 2), "d4_low": round(d4_low, 2),
                "d2_inside": d2_inside,
                "d3_inside": d3_inside,
                "consolidation": consolidation,
                "d2_fully_inside": d2_fully_inside,
                "d3_fully_inside": d3_fully_inside,
                "tight_consolidation": tight_consolidation,
                "d4_close_above_d1_high": d4_close_above_d1_high,
                "d4_high_above_d1_high": d4_high_above_d1_high,
            })
    except Exception:
        pass

    if done % 20 == 0:
        print(f"  ... {done}/{total} tickers done")
    time.sleep(0.3)

df = pd.DataFrame(results)
os.makedirs(OUT_DIR, exist_ok=True)
df.to_csv(os.path.join(OUT_DIR, "consolidation_breakout_data.csv"), index=False)
print(f"\nTotal events with D1-D4 data: {len(df)}")


# ---- Print stats ----
def print_consol_stats(data, label):
    n = len(data)
    if n == 0:
        print(f"\n  {label}: no data")
        return

    consol = data[data["consolidation"]]
    tight = data[data["tight_consolidation"]]
    cn = len(consol)
    tn = len(tight)

    print(f"\n{'='*70}")
    print(f"  {label}  ({n} total events)")
    print(f"{'='*70}")

    # Base rates
    d2_in = data["d2_inside"].sum()
    d3_in = data["d3_inside"].sum()
    print(f"\n  Base rates:")
    print(f"    D2 open & close inside D1 range: {d2_in}/{n} = {d2_in/n*100:.1f}%")
    print(f"    D3 open & close inside D1 range: {d3_in}/{n} = {d3_in/n*100:.1f}%")
    print(f"    BOTH D2 & D3 inside (consolidation): {cn}/{n} = {cn/n*100:.1f}%")

    d2f = data["d2_fully_inside"].sum()
    d3f = data["d3_fully_inside"].sum()
    print(f"\n    D2 fully inside (H/L within D1 range): {d2f}/{n} = {d2f/n*100:.1f}%")
    print(f"    D3 fully inside (H/L within D1 range): {d3f}/{n} = {d3f/n*100:.1f}%")
    print(f"    BOTH fully inside (tight consolidation): {tn}/{n} = {tn/n*100:.1f}%")

    # Consolidation -> D4 breakout
    if cn > 0:
        ca = consol["d4_close_above_d1_high"].sum()
        ch = consol["d4_high_above_d1_high"].sum()
        print(f"\n  CONSOLIDATION PATTERN ({cn} events):")
        print(f"    D4 close > D1 high (breakout): {ca}/{cn} = {ca/cn*100:.1f}%")
        print(f"    D4 high > D1 high (intraday): {ch}/{cn} = {ch/cn*100:.1f}%")

        # D4 close below D1 low (breakdown)
        d4_below = consol[consol["d4_close"] < consol["d1_low"]]
        print(f"    D4 close < D1 low (breakdown): {len(d4_below)}/{cn} = {len(d4_below)/cn*100:.1f}%")

        # D4 stays in range
        d4_in_range = consol[(consol["d4_close"] >= consol["d1_low"]) & (consol["d4_close"] <= consol["d1_high"])]
        print(f"    D4 close still in D1 range: {len(d4_in_range)}/{cn} = {len(d4_in_range)/cn*100:.1f}%")

        # Breakout magnitude
        breakouts = consol[consol["d4_close_above_d1_high"]]
        if len(breakouts) > 0:
            bo_dist = (breakouts["d4_close"] - breakouts["d1_high"]) / breakouts["atr_14"]
            print(f"\n    Breakout distance (D4 close - D1 high, in ATR):")
            print(f"      Mean: {bo_dist.mean():.2f}  Median: {bo_dist.median():.2f}  Max: {bo_dist.max():.2f}")

        # By D1 close zone
        print(f"\n    By D1 close zone:")
        for zone_lo, zone_hi, zlabel in [(0.667, 1.01, "Top 33%"), (0.333, 0.667, "Mid 33%"), (0, 0.333, "Bot 33%")]:
            sub = consol[(consol["close_position"] >= zone_lo) & (consol["close_position"] < zone_hi)]
            sn = len(sub)
            if sn < 2:
                continue
            sa = sub["d4_close_above_d1_high"].sum()
            print(f"      {zlabel}: {sa}/{sn} = {sa/sn*100:.1f}%")

        # By D1 range/ATR
        print(f"\n    By D1 range/ATR:")
        for rlo, rhi, rlabel in [(0, 1.5, "<1.5x"), (1.5, 2.5, "1.5-2.5x"), (2.5, 4.0, "2.5-4x"), (4.0, 100, "4x+")]:
            sub = consol[(consol["d1_range_vs_atr"] >= rlo) & (consol["d1_range_vs_atr"] < rhi)]
            sn = len(sub)
            if sn < 2:
                continue
            sa = sub["d4_close_above_d1_high"].sum()
            print(f"      Range {rlabel}: {sa}/{sn} = {sa/sn*100:.1f}%")

        # By volume multiple
        print(f"\n    By volume multiple:")
        for vlo, vhi, vlabel in [(1.5, 2.0, "1.5-2x"), (2.0, 3.0, "2-3x"), (3.0, 5.0, "3-5x"), (5.0, 100, "5x+")]:
            sub = consol[(consol["vol_mult"] >= vlo) & (consol["vol_mult"] < vhi)]
            sn = len(sub)
            if sn < 2:
                continue
            sa = sub["d4_close_above_d1_high"].sum()
            print(f"      Vol {vlabel}: {sa}/{sn} = {sa/sn*100:.1f}%")

    # Tight consolidation -> D4 breakout
    if tn > 0:
        ta = tight["d4_close_above_d1_high"].sum()
        th = tight["d4_high_above_d1_high"].sum()
        print(f"\n  TIGHT CONSOLIDATION ({tn} events — D2 & D3 fully inside D1 range):")
        print(f"    D4 close > D1 high (breakout): {ta}/{tn} = {ta/tn*100:.1f}%")
        print(f"    D4 high > D1 high (intraday): {th}/{tn} = {th/tn*100:.1f}%")
        d4_below_t = tight[tight["d4_close"] < tight["d1_low"]]
        print(f"    D4 close < D1 low (breakdown): {len(d4_below_t)}/{tn} = {len(d4_below_t)/tn*100:.1f}%")

    # Compare: non-consolidation D2 follow-through for reference
    non_consol = data[~data["consolidation"]]
    ncn = len(non_consol)
    if ncn > 0:
        # For non-consolidation, what % of D4 close above D1 high?
        nca = non_consol["d4_close_above_d1_high"].sum()
        print(f"\n  NON-CONSOLIDATION reference ({ncn} events):")
        print(f"    D4 close > D1 high: {nca}/{ncn} = {nca/ncn*100:.1f}%")


print_consol_stats(df, "ALL CAPS COMBINED")
print_consol_stats(df[df["group"] == "Mega/Large"], "MEGA + LARGE (gap>3%, vol>1.5x)")
print_consol_stats(df[df["group"] == "Mid/Small"], "MID + SMALL (gap>5%, vol>2x)")
print_consol_stats(df[df["bucket"] == "Mega"], "MEGA")
print_consol_stats(df[df["bucket"] == "Large"], "LARGE")
print_consol_stats(df[df["bucket"] == "Mid"], "MID")
print_consol_stats(df[df["bucket"] == "Small"], "SMALL")

print(f"\nSaved: {os.path.join(OUT_DIR, 'consolidation_breakout_data.csv')}")

"""Parameter sweep for Mega/Large pullback-to-D1-open strategy.

Stop: D1 low - 0.5 ATR. Hold to trigger day close.

Sweeps across:
  - D1 range/ATR buckets
  - D1 close position (close zone)
  - Volume multiple
  - Gap %
  - Trigger day (D2 vs D3)
  - D1 close vs D1 open (how far D1 closed above open, normalized)

Then tests all 2-way and 3-way combinations of the best single filters.
"""

import pandas as pd
import numpy as np
import os
from itertools import combinations

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "day2_analysis")
df = pd.read_csv(os.path.join(OUT_DIR, "pullback_to_open_trades.csv"))

# Focus on Mega + Large only
ml = df[df["group"] == "Mega/Large"].copy()

# Derived features
ml["d1_body"] = ml["d1_close"] - ml["d1_open"]
ml["d1_body_pct"] = ml["d1_body"] / ml["d1_open"] * 100
ml["d1_body_vs_range"] = ml["d1_body"] / ml["d1_range"]  # body as fraction of range (0-1 for bullish)
ml["d1_upper_wick_pct"] = (ml["d1_high"] - ml["d1_close"]) / ml["d1_range"]  # upper wick as fraction of range
ml["d1_lower_wick_pct"] = (ml["d1_open"] - ml["d1_low"]) / ml["d1_range"]  # lower wick (open-low) as fraction
ml["gap_vs_atr"] = ml["gap_pct"] * ml["d1_open"] / 100 / ml["atr_14"]  # gap in ATR units

print(f"Mega+Large trades: {len(ml)}")
print(f"Baseline: WR {ml['r_mult'].apply(lambda x: x>0).mean()*100:.1f}%, "
      f"Avg R {ml['r_mult'].mean():+.3f}, Cum R {ml['r_mult'].sum():+.1f}, "
      f"PF {ml[ml['r_mult']>0]['r_mult'].sum() / abs(ml[ml['r_mult']<=0]['r_mult'].sum()):.2f}")


def compute_stats(data):
    n = len(data)
    if n < 5:
        return None
    wins = data[data["r_mult"] > 0]
    losses = data[data["r_mult"] <= 0]
    wr = len(wins) / n * 100
    avg_r = data["r_mult"].mean()
    cum_r = data["r_mult"].sum()
    cum_pct = data["ret_pct"].sum()
    gross_w = wins["r_mult"].sum() if len(wins) > 0 else 0
    gross_l = abs(losses["r_mult"].sum()) if len(losses) > 0 else 0.001
    pf = gross_w / gross_l
    std_r = data["r_mult"].std()
    sharpe = avg_r / std_r * (n ** 0.5) if std_r > 0 else 0
    stopped = data["stopped"].sum()
    return {
        "n": n, "wr": wr, "avg_r": avg_r, "cum_r": cum_r,
        "cum_pct": cum_pct, "pf": pf, "sharpe": sharpe,
        "stopped_pct": stopped / n * 100,
    }


# ---- SINGLE FEATURE SWEEPS ----
print(f"\n{'='*90}")
print(f"  SINGLE FEATURE SWEEPS")
print(f"{'='*90}")

filters = {}

# 1) D1 Range/ATR
print(f"\n  D1 Range / ATR(14):")
for lo, hi, label in [(0, 1.0, "<1.0x"), (0, 1.5, "<1.5x"), (1.0, 2.0, "1.0-2.0x"),
                       (1.5, 2.5, "1.5-2.5x"), (0, 2.0, "<2.0x"), (0, 2.5, "<2.5x"),
                       (2.0, 3.5, "2.0-3.5x"), (2.5, 4.0, "2.5-4.0x"), (2.0, 100, "2.0x+"),
                       (3.0, 100, "3.0x+")]:
    sub = ml[(ml["d1_range_vs_atr"] >= lo) & (ml["d1_range_vs_atr"] < hi)]
    s = compute_stats(sub)
    if s:
        tag = f"range_{label}"
        filters[tag] = (lo, hi, "d1_range_vs_atr")
        print(f"    {label:12s}: n={s['n']:3d}  WR={s['wr']:5.1f}%  AvgR={s['avg_r']:+.3f}  "
              f"CumR={s['cum_r']:+6.1f}  PF={s['pf']:.2f}  Sharpe={s['sharpe']:.2f}  "
              f"Stop={s['stopped_pct']:.0f}%  Cum%={s['cum_pct']:+.1f}%")

# 2) Close Position
print(f"\n  D1 Close Position (in D1 range, 0=low, 1=high):")
for lo, hi, label in [(0, 0.333, "Bot 33%"), (0.333, 0.667, "Mid 33%"), (0.667, 1.01, "Top 33%"),
                       (0, 0.5, "Bot 50%"), (0.5, 1.01, "Top 50%"),
                       (0, 0.667, "Bot 67%"), (0.333, 1.01, "Top 67%"),
                       (0.5, 0.85, "50-85%"), (0.25, 0.667, "25-67%")]:
    sub = ml[(ml["close_position"] >= lo) & (ml["close_position"] < hi)]
    s = compute_stats(sub)
    if s:
        tag = f"close_{label}"
        filters[tag] = (lo, hi, "close_position")
        print(f"    {label:12s}: n={s['n']:3d}  WR={s['wr']:5.1f}%  AvgR={s['avg_r']:+.3f}  "
              f"CumR={s['cum_r']:+6.1f}  PF={s['pf']:.2f}  Sharpe={s['sharpe']:.2f}  "
              f"Stop={s['stopped_pct']:.0f}%  Cum%={s['cum_pct']:+.1f}%")

# 3) Volume Multiple
print(f"\n  Volume Multiple:")
for lo, hi, label in [(1.5, 2.0, "1.5-2x"), (2.0, 3.0, "2-3x"), (3.0, 5.0, "3-5x"),
                       (5.0, 100, "5x+"), (1.5, 3.0, "<3x"), (3.0, 100, "3x+"),
                       (2.0, 5.0, "2-5x"), (2.0, 100, "2x+"), (1.5, 4.0, "<4x")]:
    sub = ml[(ml["vol_mult"] >= lo) & (ml["vol_mult"] < hi)]
    s = compute_stats(sub)
    if s:
        tag = f"vol_{label}"
        filters[tag] = (lo, hi, "vol_mult")
        print(f"    {label:12s}: n={s['n']:3d}  WR={s['wr']:5.1f}%  AvgR={s['avg_r']:+.3f}  "
              f"CumR={s['cum_r']:+6.1f}  PF={s['pf']:.2f}  Sharpe={s['sharpe']:.2f}  "
              f"Stop={s['stopped_pct']:.0f}%  Cum%={s['cum_pct']:+.1f}%")

# 4) Gap %
print(f"\n  Gap %:")
for lo, hi, label in [(3, 5, "3-5%"), (5, 8, "5-8%"), (8, 12, "8-12%"),
                       (12, 100, "12%+"), (3, 8, "3-8%"), (3, 10, "3-10%"),
                       (5, 100, "5%+"), (8, 100, "8%+"), (3, 6, "3-6%"),
                       (6, 100, "6%+")]:
    sub = ml[(ml["gap_pct"] >= lo) & (ml["gap_pct"] < hi)]
    s = compute_stats(sub)
    if s:
        tag = f"gap_{label}"
        filters[tag] = (lo, hi, "gap_pct")
        print(f"    {label:12s}: n={s['n']:3d}  WR={s['wr']:5.1f}%  AvgR={s['avg_r']:+.3f}  "
              f"CumR={s['cum_r']:+6.1f}  PF={s['pf']:.2f}  Sharpe={s['sharpe']:.2f}  "
              f"Stop={s['stopped_pct']:.0f}%  Cum%={s['cum_pct']:+.1f}%")

# 5) Trigger Day
print(f"\n  Trigger Day:")
for day, label in [(2, "D2"), (3, "D3")]:
    sub = ml[ml["trigger_day"] == day]
    s = compute_stats(sub)
    if s:
        print(f"    {label:12s}: n={s['n']:3d}  WR={s['wr']:5.1f}%  AvgR={s['avg_r']:+.3f}  "
              f"CumR={s['cum_r']:+6.1f}  PF={s['pf']:.2f}  Sharpe={s['sharpe']:.2f}  "
              f"Stop={s['stopped_pct']:.0f}%  Cum%={s['cum_pct']:+.1f}%")

# 6) D1 Body / Range (how much of the bar is body vs wicks)
print(f"\n  D1 Body / Range (body as % of total range):")
for lo, hi, label in [(0, 0.3, "<30%"), (0.3, 0.5, "30-50%"), (0.5, 0.7, "50-70%"),
                       (0.7, 1.01, "70-100%"), (0, 0.5, "<50%"), (0.5, 1.01, "50%+"),
                       (0.3, 0.7, "30-70%")]:
    sub = ml[(ml["d1_body_vs_range"] >= lo) & (ml["d1_body_vs_range"] < hi)]
    s = compute_stats(sub)
    if s:
        tag = f"body_{label}"
        filters[tag] = (lo, hi, "d1_body_vs_range")
        print(f"    {label:12s}: n={s['n']:3d}  WR={s['wr']:5.1f}%  AvgR={s['avg_r']:+.3f}  "
              f"CumR={s['cum_r']:+6.1f}  PF={s['pf']:.2f}  Sharpe={s['sharpe']:.2f}  "
              f"Stop={s['stopped_pct']:.0f}%  Cum%={s['cum_pct']:+.1f}%")

# 7) Upper Wick %
print(f"\n  D1 Upper Wick % (wick as % of range — rejection from high):")
for lo, hi, label in [(0, 0.1, "<10%"), (0.1, 0.25, "10-25%"), (0.25, 0.5, "25-50%"),
                       (0, 0.2, "<20%"), (0.2, 1.01, "20%+"),
                       (0, 0.15, "<15%"), (0.15, 0.35, "15-35%"), (0.35, 1.01, "35%+")]:
    sub = ml[(ml["d1_upper_wick_pct"] >= lo) & (ml["d1_upper_wick_pct"] < hi)]
    s = compute_stats(sub)
    if s:
        tag = f"wick_{label}"
        filters[tag] = (lo, hi, "d1_upper_wick_pct")
        print(f"    {label:12s}: n={s['n']:3d}  WR={s['wr']:5.1f}%  AvgR={s['avg_r']:+.3f}  "
              f"CumR={s['cum_r']:+6.1f}  PF={s['pf']:.2f}  Sharpe={s['sharpe']:.2f}  "
              f"Stop={s['stopped_pct']:.0f}%  Cum%={s['cum_pct']:+.1f}%")

# 8) Gap in ATR units
print(f"\n  Gap / ATR (gap size in ATR units):")
for lo, hi, label in [(0, 1.5, "<1.5 ATR"), (1.5, 3.0, "1.5-3 ATR"), (3.0, 5.0, "3-5 ATR"),
                       (5.0, 100, "5+ ATR"), (0, 2.0, "<2 ATR"), (2.0, 100, "2+ ATR"),
                       (0, 3.0, "<3 ATR"), (1.0, 3.0, "1-3 ATR")]:
    sub = ml[(ml["gap_vs_atr"] >= lo) & (ml["gap_vs_atr"] < hi)]
    s = compute_stats(sub)
    if s:
        tag = f"gapatr_{label}"
        filters[tag] = (lo, hi, "gap_vs_atr")
        print(f"    {label:12s}: n={s['n']:3d}  WR={s['wr']:5.1f}%  AvgR={s['avg_r']:+.3f}  "
              f"CumR={s['cum_r']:+6.1f}  PF={s['pf']:.2f}  Sharpe={s['sharpe']:.2f}  "
              f"Stop={s['stopped_pct']:.0f}%  Cum%={s['cum_pct']:+.1f}%")

# 9) Market cap bucket
print(f"\n  Market Cap Bucket:")
for b in ["Mega", "Large"]:
    sub = ml[ml["bucket"] == b]
    s = compute_stats(sub)
    if s:
        print(f"    {b:12s}: n={s['n']:3d}  WR={s['wr']:5.1f}%  AvgR={s['avg_r']:+.3f}  "
              f"CumR={s['cum_r']:+6.1f}  PF={s['pf']:.2f}  Sharpe={s['sharpe']:.2f}  "
              f"Stop={s['stopped_pct']:.0f}%  Cum%={s['cum_pct']:+.1f}%")


# ---- COMBO SWEEP ----
# Pick the best non-overlapping single filters per dimension and test all 2-way and 3-way combos
print(f"\n{'='*90}")
print(f"  COMBINATION SWEEP (2-way and 3-way)")
print(f"{'='*90}")

# Define candidate filters by dimension (non-overlapping dimensions)
dim_filters = {
    "range": [
        ("range<1.5x", lambda d: d["d1_range_vs_atr"] < 1.5),
        ("range<2.0x", lambda d: d["d1_range_vs_atr"] < 2.0),
        ("range<2.5x", lambda d: d["d1_range_vs_atr"] < 2.5),
        ("range1.5-2.5x", lambda d: (d["d1_range_vs_atr"] >= 1.5) & (d["d1_range_vs_atr"] < 2.5)),
        ("range2.0-3.5x", lambda d: (d["d1_range_vs_atr"] >= 2.0) & (d["d1_range_vs_atr"] < 3.5)),
    ],
    "close": [
        ("closeTop33", lambda d: d["close_position"] >= 0.667),
        ("closeTop50", lambda d: d["close_position"] >= 0.5),
        ("closeBot67", lambda d: d["close_position"] < 0.667),
        ("closeMid33", lambda d: (d["close_position"] >= 0.333) & (d["close_position"] < 0.667)),
        ("closeTop67", lambda d: d["close_position"] >= 0.333),
        ("close25-67", lambda d: (d["close_position"] >= 0.25) & (d["close_position"] < 0.667)),
    ],
    "vol": [
        ("vol<3x", lambda d: d["vol_mult"] < 3.0),
        ("vol<4x", lambda d: d["vol_mult"] < 4.0),
        ("vol2-5x", lambda d: (d["vol_mult"] >= 2.0) & (d["vol_mult"] < 5.0)),
        ("vol3x+", lambda d: d["vol_mult"] >= 3.0),
        ("vol3-5x", lambda d: (d["vol_mult"] >= 3.0) & (d["vol_mult"] < 5.0)),
    ],
    "gap": [
        ("gap3-8%", lambda d: (d["gap_pct"] >= 3) & (d["gap_pct"] < 8)),
        ("gap3-10%", lambda d: (d["gap_pct"] >= 3) & (d["gap_pct"] < 10)),
        ("gap5%+", lambda d: d["gap_pct"] >= 5),
        ("gap8%+", lambda d: d["gap_pct"] >= 8),
        ("gap3-6%", lambda d: (d["gap_pct"] >= 3) & (d["gap_pct"] < 6)),
        ("gap6%+", lambda d: d["gap_pct"] >= 6),
    ],
    "body": [
        ("body<50%", lambda d: d["d1_body_vs_range"] < 0.5),
        ("body50%+", lambda d: d["d1_body_vs_range"] >= 0.5),
        ("body30-70%", lambda d: (d["d1_body_vs_range"] >= 0.3) & (d["d1_body_vs_range"] < 0.7)),
        ("body70%+", lambda d: d["d1_body_vs_range"] >= 0.7),
    ],
    "wick": [
        ("wick<15%", lambda d: d["d1_upper_wick_pct"] < 0.15),
        ("wick<20%", lambda d: d["d1_upper_wick_pct"] < 0.20),
        ("wick20%+", lambda d: d["d1_upper_wick_pct"] >= 0.20),
        ("wick<10%", lambda d: d["d1_upper_wick_pct"] < 0.10),
    ],
    "bucket": [
        ("Mega", lambda d: d["bucket"] == "Mega"),
        ("Large", lambda d: d["bucket"] == "Large"),
    ],
}

# Flatten all filter options with their dimension
all_filters = []
for dim, flist in dim_filters.items():
    for fname, ffunc in flist:
        all_filters.append((dim, fname, ffunc))

# Get all unique dimension names
dims = list(dim_filters.keys())

# Test all 2-way combos (pick one from each of 2 different dimensions)
results_2way = []
for d1, d2 in combinations(dims, 2):
    for fname1, ffunc1 in dim_filters[d1]:
        for fname2, ffunc2 in dim_filters[d2]:
            mask = ffunc1(ml) & ffunc2(ml)
            sub = ml[mask]
            s = compute_stats(sub)
            if s and s["n"] >= 8:
                results_2way.append({
                    "combo": f"{fname1} + {fname2}",
                    "dims": f"{d1}+{d2}",
                    **s
                })

results_2way.sort(key=lambda x: x["cum_r"], reverse=True)

print(f"\n  TOP 25 TWO-WAY COMBOS (by Cumulative R, min 8 trades):")
print(f"  {'Combo':<40s} {'n':>4s} {'WR':>6s} {'AvgR':>7s} {'CumR':>7s} {'PF':>5s} {'Sharpe':>7s} {'Stp%':>5s} {'Cum%':>8s}")
print(f"  {'-'*40} {'-'*4} {'-'*6} {'-'*7} {'-'*7} {'-'*5} {'-'*7} {'-'*5} {'-'*8}")
for r in results_2way[:25]:
    print(f"  {r['combo']:<40s} {r['n']:4d} {r['wr']:5.1f}% {r['avg_r']:+.3f} {r['cum_r']:+6.1f} {r['pf']:5.2f} {r['sharpe']:+6.2f} {r['stopped_pct']:4.0f}% {r['cum_pct']:+7.1f}%")

# Test all 3-way combos
results_3way = []
for d1, d2, d3 in combinations(dims, 3):
    for fname1, ffunc1 in dim_filters[d1]:
        for fname2, ffunc2 in dim_filters[d2]:
            for fname3, ffunc3 in dim_filters[d3]:
                mask = ffunc1(ml) & ffunc2(ml) & ffunc3(ml)
                sub = ml[mask]
                s = compute_stats(sub)
                if s and s["n"] >= 8:
                    results_3way.append({
                        "combo": f"{fname1} + {fname2} + {fname3}",
                        "dims": f"{d1}+{d2}+{d3}",
                        **s
                    })

results_3way.sort(key=lambda x: x["cum_r"], reverse=True)

print(f"\n  TOP 25 THREE-WAY COMBOS (by Cumulative R, min 8 trades):")
print(f"  {'Combo':<55s} {'n':>4s} {'WR':>6s} {'AvgR':>7s} {'CumR':>7s} {'PF':>5s} {'Sharpe':>7s} {'Stp%':>5s} {'Cum%':>8s}")
print(f"  {'-'*55} {'-'*4} {'-'*6} {'-'*7} {'-'*7} {'-'*5} {'-'*7} {'-'*5} {'-'*8}")
for r in results_3way[:25]:
    print(f"  {r['combo']:<55s} {r['n']:4d} {r['wr']:5.1f}% {r['avg_r']:+.3f} {r['cum_r']:+6.1f} {r['pf']:5.2f} {r['sharpe']:+6.2f} {r['stopped_pct']:4.0f}% {r['cum_pct']:+7.1f}%")

# Also show top by Sharpe
print(f"\n  TOP 15 TWO-WAY COMBOS (by R-Sharpe, min 10 trades):")
results_2way_sharpe = [r for r in results_2way if r["n"] >= 10]
results_2way_sharpe.sort(key=lambda x: x["sharpe"], reverse=True)
print(f"  {'Combo':<40s} {'n':>4s} {'WR':>6s} {'AvgR':>7s} {'CumR':>7s} {'PF':>5s} {'Sharpe':>7s} {'Stp%':>5s} {'Cum%':>8s}")
print(f"  {'-'*40} {'-'*4} {'-'*6} {'-'*7} {'-'*7} {'-'*5} {'-'*7} {'-'*5} {'-'*8}")
for r in results_2way_sharpe[:15]:
    print(f"  {r['combo']:<40s} {r['n']:4d} {r['wr']:5.1f}% {r['avg_r']:+.3f} {r['cum_r']:+6.1f} {r['pf']:5.2f} {r['sharpe']:+6.2f} {r['stopped_pct']:4.0f}% {r['cum_pct']:+7.1f}%")

print(f"\n  TOP 15 THREE-WAY COMBOS (by R-Sharpe, min 10 trades):")
results_3way_sharpe = [r for r in results_3way if r["n"] >= 10]
results_3way_sharpe.sort(key=lambda x: x["sharpe"], reverse=True)
print(f"  {'Combo':<55s} {'n':>4s} {'WR':>6s} {'AvgR':>7s} {'CumR':>7s} {'PF':>5s} {'Sharpe':>7s} {'Stp%':>5s} {'Cum%':>8s}")
print(f"  {'-'*55} {'-'*4} {'-'*6} {'-'*7} {'-'*7} {'-'*5} {'-'*7} {'-'*5} {'-'*8}")
for r in results_3way_sharpe[:15]:
    print(f"  {r['combo']:<55s} {r['n']:4d} {r['wr']:5.1f}% {r['avg_r']:+.3f} {r['cum_r']:+6.1f} {r['pf']:5.2f} {r['sharpe']:+6.2f} {r['stopped_pct']:4.0f}% {r['cum_pct']:+7.1f}%")

# Summary: best balanced (Sharpe * sqrt(n) as composite score)
print(f"\n  TOP 15 BALANCED SCORE (Sharpe * sqrt(n), min 10 trades):")
for r in results_2way:
    r["score"] = r["sharpe"] * (r["n"] ** 0.5)
for r in results_3way:
    r["score"] = r["sharpe"] * (r["n"] ** 0.5)

all_combos = [r for r in results_2way + results_3way if r["n"] >= 10]
all_combos.sort(key=lambda x: x["score"], reverse=True)
print(f"  {'Combo':<55s} {'n':>4s} {'WR':>6s} {'AvgR':>7s} {'CumR':>7s} {'PF':>5s} {'Sharpe':>7s} {'Score':>7s} {'Cum%':>8s}")
print(f"  {'-'*55} {'-'*4} {'-'*6} {'-'*7} {'-'*7} {'-'*5} {'-'*7} {'-'*7} {'-'*8}")
for r in all_combos[:15]:
    print(f"  {r['combo']:<55s} {r['n']:4d} {r['wr']:5.1f}% {r['avg_r']:+.3f} {r['cum_r']:+6.1f} {r['pf']:5.2f} {r['sharpe']:+6.2f} {r['score']:+6.1f} {r['cum_pct']:+7.1f}%")

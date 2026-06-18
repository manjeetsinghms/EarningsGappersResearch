"""Build a combined signal system for the pullback-to-D1-open strategy.

Uses the sweep findings to construct a composite filter that maximizes
sample size while maintaining strong returns.

Base: Mega+Large, gap>3%, vol>1.5x, bullish D1 close.
Entry: Buy at D1 open on D2/D3 pullback. Stop: D1 low - 0.5 ATR. Exit: day's close.
"""

import pandas as pd
import numpy as np
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "day2_analysis")
df = pd.read_csv(os.path.join(OUT_DIR, "pullback_to_open_trades.csv"))

ml = df[df["group"] == "Mega/Large"].copy()

# Derived features
ml["d1_body_vs_range"] = (ml["d1_close"] - ml["d1_open"]) / ml["d1_range"]
ml["d1_upper_wick_pct"] = (ml["d1_high"] - ml["d1_close"]) / ml["d1_range"]

print(f"Mega+Large total trades: {len(ml)}")
print()


def stats(data, label=""):
    n = len(data)
    if n == 0:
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
    avg_win = wins["r_mult"].mean() if len(wins) > 0 else 0
    avg_loss = losses["r_mult"].mean() if len(losses) > 0 else 0
    if label:
        print(f"  {label}")
        print(f"    Trades: {n}  |  WR: {len(wins)}/{n} = {wr:.1f}%  |  Stopped: {int(stopped)}/{n} = {stopped/n*100:.0f}%")
        print(f"    Avg R: {avg_r:+.3f}  |  Cum R: {cum_r:+.1f}  |  PF: {pf:.2f}  |  R-Sharpe: {sharpe:.2f}")
        print(f"    Avg Win: {avg_win:+.3f}R  |  Avg Loss: {avg_loss:+.3f}R")
        print(f"    Cum %: {cum_pct:+.1f}%")
    return {"n": n, "wr": wr, "avg_r": avg_r, "cum_r": cum_r, "pf": pf, "sharpe": sharpe,
            "cum_pct": cum_pct, "stopped_pct": stopped/n*100}


# ---- SCORING APPROACH ----
# Assign points based on favorable characteristics
# Each signal that showed edge in the sweep gets a point

print("="*70)
print("  SCORING SYSTEM: Assign points per favorable D1 characteristic")
print("="*70)

def score_trade(row):
    pts = 0
    # 1) D1 range < 2.5x ATR (vs >= 2.5x)
    if row["d1_range_vs_atr"] < 2.5:
        pts += 1
    # 2) Upper wick < 20% (strong close near high)
    if row["d1_upper_wick_pct"] < 0.20:
        pts += 1
    # 3) Body 30-70% of range (clean candle, not doji, not marubozu)
    if 0.30 <= row["d1_body_vs_range"] <= 0.70:
        pts += 1
    # 4) Volume < 4x (not exhaustion volume)
    if row["vol_mult"] < 4.0:
        pts += 1
    # 5) Close in top 67% of range (not bottom third)
    if row["close_position"] >= 0.333:
        pts += 1
    # 6) Gap 3-10% (not extreme gap)
    if row["gap_pct"] < 10:
        pts += 1
    return pts

ml["score"] = ml.apply(score_trade, axis=1)

print(f"\n  Score distribution:")
for s in sorted(ml["score"].unique()):
    sub = ml[ml["score"] == s]
    st = stats(sub)
    print(f"    Score {s}: n={st['n']:3d}  WR={st['wr']:5.1f}%  AvgR={st['avg_r']:+.3f}  "
          f"CumR={st['cum_r']:+6.1f}  PF={st['pf']:.2f}  Sharpe={st['sharpe']:.2f}  "
          f"Stop={st['stopped_pct']:.0f}%  Cum%={st['cum_pct']:+.1f}%")

print(f"\n  Cumulative from top (score >= threshold):")
for thresh in range(6, 1, -1):
    sub = ml[ml["score"] >= thresh]
    if len(sub) < 5:
        continue
    st = stats(sub)
    print(f"    Score >= {thresh}: n={st['n']:3d}  WR={st['wr']:5.1f}%  AvgR={st['avg_r']:+.3f}  "
          f"CumR={st['cum_r']:+6.1f}  PF={st['pf']:.2f}  Sharpe={st['sharpe']:.2f}  "
          f"Stop={st['stopped_pct']:.0f}%  Cum%={st['cum_pct']:+.1f}%")

# ---- TEST HARD FILTER SYSTEMS ----
print(f"\n{'='*70}")
print(f"  HARD FILTER SYSTEMS")
print(f"{'='*70}")

# System 1: Broadest — just remove the worst
print()
stats(ml, "BASELINE (all Mega+Large)")

# System A: range < 2.5x + close top 67%
print()
sysA = ml[(ml["d1_range_vs_atr"] < 2.5) & (ml["close_position"] >= 0.333)]
stats(sysA, "SYSTEM A: range<2.5x ATR + close in top 67%")

# System B: A + vol < 4x
print()
sysB = sysA[sysA["vol_mult"] < 4.0]
stats(sysB, "SYSTEM B: A + vol<4x")

# System C: B + gap < 10%
print()
sysC = sysB[sysB["gap_pct"] < 10]
stats(sysC, "SYSTEM C: B + gap<10%")

# System D: A + upper wick < 20%
print()
sysD = sysA[sysA["d1_upper_wick_pct"] < 0.20]
stats(sysD, "SYSTEM D: A + upper wick<20%")

# System E: B + body 30%+
print()
sysE = sysB[sysB["d1_body_vs_range"] >= 0.30]
stats(sysE, "SYSTEM E: B + body>=30%")

# System F: A + body 30-70% + wick < 20%
print()
sysF = sysA[(sysA["d1_body_vs_range"] >= 0.30) & (sysA["d1_body_vs_range"] <= 0.70) & (sysA["d1_upper_wick_pct"] < 0.20)]
stats(sysF, "SYSTEM F: A + body 30-70% + wick<20%")

# System G: score >= 5
print()
sysG = ml[ml["score"] >= 5]
stats(sysG, "SYSTEM G: Score >= 5 (at least 5 of 6 signals)")

# System H: score >= 4
print()
sysH = ml[ml["score"] >= 4]
stats(sysH, "SYSTEM H: Score >= 4 (at least 4 of 6 signals)")

# System I: range<2.5x + vol<4x + wick<20%
print()
sysI = ml[(ml["d1_range_vs_atr"] < 2.5) & (ml["vol_mult"] < 4.0) & (ml["d1_upper_wick_pct"] < 0.20)]
stats(sysI, "SYSTEM I: range<2.5x + vol<4x + wick<20%")

# System J: range<2.5x + vol<4x + body>=30%
print()
sysJ = ml[(ml["d1_range_vs_atr"] < 2.5) & (ml["vol_mult"] < 4.0) & (ml["d1_body_vs_range"] >= 0.30)]
stats(sysJ, "SYSTEM J: range<2.5x + vol<4x + body>=30%")

# System K: range<2.5x + close top 67% + vol<4x + body>=30%
print()
sysK = ml[(ml["d1_range_vs_atr"] < 2.5) & (ml["close_position"] >= 0.333) &
          (ml["vol_mult"] < 4.0) & (ml["d1_body_vs_range"] >= 0.30)]
stats(sysK, "SYSTEM K: range<2.5x + closeTop67 + vol<4x + body>=30%")

# System L: range<2.5x + wick<25% + body>=25%
print()
sysL = ml[(ml["d1_range_vs_atr"] < 2.5) & (ml["d1_upper_wick_pct"] < 0.25) & (ml["d1_body_vs_range"] >= 0.25)]
stats(sysL, "SYSTEM L: range<2.5x + wick<25% + body>=25%")

# System M: range<2.5x + vol<4x + wick<25%
print()
sysM = ml[(ml["d1_range_vs_atr"] < 2.5) & (ml["vol_mult"] < 4.0) & (ml["d1_upper_wick_pct"] < 0.25)]
stats(sysM, "SYSTEM M: range<2.5x + vol<4x + wick<25%")

# ---- BEST SYSTEM DETAIL BREAKDOWN ----
# Pick top 2-3 systems and break them down further
print(f"\n{'='*70}")
print(f"  DETAILED BREAKDOWN OF TOP SYSTEMS")
print(f"{'='*70}")

for sys_name, sys_data in [("SYSTEM B", sysB), ("SYSTEM G (score>=5)", sysG),
                            ("SYSTEM H (score>=4)", sysH), ("SYSTEM K", sysK)]:
    n = len(sys_data)
    if n < 5:
        continue
    print(f"\n  --- {sys_name} ({n} trades) ---")

    # By bucket
    for b in ["Mega", "Large"]:
        sub = sys_data[sys_data["bucket"] == b]
        if len(sub) >= 3:
            st = stats(sub)
            print(f"    {b}: n={st['n']}  WR={st['wr']:.1f}%  AvgR={st['avg_r']:+.3f}  CumR={st['cum_r']:+.1f}  Cum%={st['cum_pct']:+.1f}%")

    # By trigger day
    for d in [2, 3]:
        sub = sys_data[sys_data["trigger_day"] == d]
        if len(sub) >= 3:
            st = stats(sub)
            print(f"    D{d}: n={st['n']}  WR={st['wr']:.1f}%  AvgR={st['avg_r']:+.3f}  CumR={st['cum_r']:+.1f}")

    # Win/loss distribution
    wins = sys_data[sys_data["r_mult"] > 0]
    losses = sys_data[sys_data["r_mult"] <= 0]
    if len(wins) > 0:
        print(f"    Win R distribution: mean={wins['r_mult'].mean():.2f}  median={wins['r_mult'].median():.2f}  "
              f"max={wins['r_mult'].max():.2f}")
    if len(losses) > 0:
        print(f"    Loss R distribution: mean={losses['r_mult'].mean():.2f}  median={losses['r_mult'].median():.2f}  "
              f"min={losses['r_mult'].min():.2f}")

    # List all trades
    print(f"\n    All {n} trades:")
    for _, t in sys_data.sort_values("trigger_date").iterrows():
        wr_label = "WIN " if t["r_mult"] > 0 else "LOSS" if t["r_mult"] < 0 else "FLAT"
        stp = " STOPPED" if t["stopped"] else ""
        print(f"      {t['trigger_date']}  {t['ticker']:6s}  {t['bucket']:5s}  "
              f"gap={t['gap_pct']:5.1f}%  vol={t['vol_mult']:.1f}x  "
              f"R={t['r_mult']:+.3f}  ret={t['ret_pct']:+.2f}%  D{int(t['trigger_day'])}  {wr_label}{stp}")

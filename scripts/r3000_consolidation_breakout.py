"""
Russell 3000: Multi-Day Consolidation Breakout/Breakdown
=========================================================
BULLISH: gap>5%, positive D0 (C>O), vol>2x
  If D0 low NOT touched on D1 and D2, AND D1/D2 close above D0 open:
    -> probability D3 breaks above max high (D0-D2) and closes bullish?
    -> same for D4?

BEARISH: gap<-5%, negative D0 (C<O), vol>2x
  If D0 high NOT touched on D1 and D2, AND D1/D2 close below D0 open:
    -> probability D3 breaks below min low (D0-D2) and closes bearish?
    -> same for D4?
"""

import os, sys, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BULLISH_CSV = os.path.join(PROJECT_DIR, "output", "R3000", "r3000_bullish_day1to5.csv")
BEARISH_CSV = os.path.join(PROJECT_DIR, "output", "R3000", "r3000_bearish_day1to5.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")


def analyze_bullish():
    df = pd.read_csv(BULLISH_CSV)
    print(f"Bullish: Loaded {len(df):,} events (gap>=5%, C>O, vol>2x)")

    # Drop rows missing D1-D4 data
    needed = ["day0_open", "day0_close", "day0_high", "day0_low",
              "day1_open", "day1_close", "day1_high", "day1_low",
              "day2_open", "day2_close", "day2_high", "day2_low",
              "day3_open", "day3_close", "day3_high", "day3_low",
              "day4_open", "day4_close", "day4_high", "day4_low"]
    df = df.dropna(subset=needed)
    print(f"With valid D0-D4 data: {len(df):,}")

    # Confirm positive D0 close (C > O)
    df = df[df["day0_close"] > df["day0_open"]].copy()
    print(f"Positive D0 (C>O): {len(df):,}")

    # Condition: D0 low not touched on D1 and D2
    df["d1_holds_d0_low"] = df["day1_low"] >= df["day0_low"]
    df["d2_holds_d0_low"] = df["day2_low"] >= df["day0_low"]
    df["d1_close_above_d0_open"] = df["day1_close"] >= df["day0_open"]
    df["d2_close_above_d0_open"] = df["day2_close"] >= df["day0_open"]

    # Full consolidation filter
    df["consolidation"] = (df["d1_holds_d0_low"] & df["d2_holds_d0_low"] &
                           df["d1_close_above_d0_open"] & df["d2_close_above_d0_open"])

    consol = df[df["consolidation"]].copy()
    no_consol = df[~df["consolidation"]].copy()
    print(f"\nConsolidation (D0 low holds D1-D2, closes above D0 open): {len(consol):,} ({len(consol)/len(df)*100:.1f}%)")
    print(f"No consolidation: {len(no_consol):,} ({len(no_consol)/len(df)*100:.1f}%)")

    # Max high D0-D2
    consol["max_high_d0d2"] = consol[["day0_high", "day1_high", "day2_high"]].max(axis=1)

    # D3 analysis
    consol["d3_breaks_above"] = consol["day3_high"] > consol["max_high_d0d2"]
    consol["d3_closes_bullish"] = consol["day3_close"] > consol["day3_open"]
    consol["d3_closes_above_max"] = consol["day3_close"] > consol["max_high_d0d2"]
    consol["d3_breakout_bullish"] = consol["d3_breaks_above"] & consol["d3_closes_bullish"]
    consol["d3_breakout_and_holds"] = consol["d3_breaks_above"] & consol["d3_closes_above_max"]

    # D3 return
    consol["d3_oc_pct"] = (consol["day3_close"] - consol["day3_open"]) / consol["day3_open"] * 100
    consol["d3_from_d0c"] = (consol["day3_close"] - consol["day0_close"]) / consol["day0_close"] * 100

    # Max high D0-D3 for D4
    consol["max_high_d0d3"] = consol[["max_high_d0d2", "day3_high"]].max(axis=1)
    consol["d4_breaks_above"] = consol["day4_high"] > consol["max_high_d0d3"]
    consol["d4_closes_bullish"] = consol["day4_close"] > consol["day4_open"]
    consol["d4_closes_above_max"] = consol["day4_close"] > consol["max_high_d0d3"]
    consol["d4_breakout_bullish"] = consol["d4_breaks_above"] & consol["d4_closes_bullish"]
    consol["d4_breakout_and_holds"] = consol["d4_breaks_above"] & consol["d4_closes_above_max"]

    consol["d4_oc_pct"] = (consol["day4_close"] - consol["day4_open"]) / consol["day4_open"] * 100

    # Also: does D0 low continue to hold on D3, D4?
    consol["d3_holds_d0_low"] = consol["day3_low"] >= consol["day0_low"]
    consol["d4_holds_d0_low"] = consol["day4_low"] >= consol["day0_low"]

    print(f"\n{'='*90}")
    print("BULLISH CONSOLIDATION BREAKOUT ANALYSIS")
    print(f"{'='*90}")
    print(f"Qualifying events: {len(consol):,}")
    print(f"  (gap>=5%, D0 C>O, vol>2x, D0 low holds D1-D2, D1/D2 close >= D0 open)")

    print(f"\n--- DAY 3 ---")
    print(f"  D3 high > max high (D0-D2):           {consol['d3_breaks_above'].sum():>5,} ({consol['d3_breaks_above'].mean()*100:.1f}%)")
    print(f"  D3 closes bullish (C>O):               {consol['d3_closes_bullish'].sum():>5,} ({consol['d3_closes_bullish'].mean()*100:.1f}%)")
    print(f"  D3 breaks above AND closes bullish:    {consol['d3_breakout_bullish'].sum():>5,} ({consol['d3_breakout_bullish'].mean()*100:.1f}%)")
    print(f"  D3 breaks above AND closes above max:  {consol['d3_breakout_and_holds'].sum():>5,} ({consol['d3_breakout_and_holds'].mean()*100:.1f}%)")
    print(f"  D3 O->C return: mean={consol['d3_oc_pct'].mean():.3f}%, median={consol['d3_oc_pct'].median():.3f}%")
    print(f"  D0 low still holds on D3:              {consol['d3_holds_d0_low'].sum():>5,} ({consol['d3_holds_d0_low'].mean()*100:.1f}%)")

    print(f"\n--- DAY 4 ---")
    print(f"  D4 high > max high (D0-D3):           {consol['d4_breaks_above'].sum():>5,} ({consol['d4_breaks_above'].mean()*100:.1f}%)")
    print(f"  D4 closes bullish (C>O):               {consol['d4_closes_bullish'].sum():>5,} ({consol['d4_closes_bullish'].mean()*100:.1f}%)")
    print(f"  D4 breaks above AND closes bullish:    {consol['d4_breakout_bullish'].sum():>5,} ({consol['d4_breakout_bullish'].mean()*100:.1f}%)")
    print(f"  D4 breaks above AND closes above max:  {consol['d4_breakout_and_holds'].sum():>5,} ({consol['d4_breakout_and_holds'].mean()*100:.1f}%)")
    print(f"  D4 O->C return: mean={consol['d4_oc_pct'].mean():.3f}%, median={consol['d4_oc_pct'].median():.3f}%")
    print(f"  D0 low still holds on D4:              {consol['d4_holds_d0_low'].sum():>5,} ({consol['d4_holds_d0_low'].mean()*100:.1f}%)")

    # By gap bucket
    gap_bins = [5, 7, 10, 15, 200]
    gap_labels = ["5-7%", "7-10%", "10-15%", ">15%"]
    consol["gap_bin"] = pd.cut(consol["gap_pct"], bins=gap_bins, labels=gap_labels)

    print(f"\n--- BY GAP SIZE ---")
    print(f"{'Gap':<8} {'N':>6} | {'D3 Brk%':>8} {'D3 B+Bull':>10} {'D3 B+Hold':>10} {'D3 OC%':>7} | "
          f"{'D4 Brk%':>8} {'D4 B+Bull':>10} {'D4 B+Hold':>10} {'D4 OC%':>7}")
    print(f"{'-'*100}")
    for label in gap_labels:
        g = consol[consol["gap_bin"] == label]
        if len(g) < 10:
            continue
        print(f"{label:<8} {len(g):>6,} | "
              f"{g['d3_breaks_above'].mean()*100:>7.1f}% {g['d3_breakout_bullish'].mean()*100:>9.1f}% "
              f"{g['d3_breakout_and_holds'].mean()*100:>9.1f}% {g['d3_oc_pct'].mean():>7.3f} | "
              f"{g['d4_breaks_above'].mean()*100:>7.1f}% {g['d4_breakout_bullish'].mean()*100:>9.1f}% "
              f"{g['d4_breakout_and_holds'].mean()*100:>9.1f}% {g['d4_oc_pct'].mean():>7.3f}")

    # Comparison: non-consolidation events
    no_consol["max_high_d0d2"] = no_consol[["day0_high", "day1_high", "day2_high"]].max(axis=1)
    no_consol["d3_breaks_above"] = no_consol["day3_high"] > no_consol["max_high_d0d2"]
    no_consol["d3_closes_bullish"] = no_consol["day3_close"] > no_consol["day3_open"]
    no_consol["d3_breakout_bullish"] = no_consol["d3_breaks_above"] & no_consol["d3_closes_bullish"]
    no_consol["d3_oc_pct"] = (no_consol["day3_close"] - no_consol["day3_open"]) / no_consol["day3_open"] * 100

    print(f"\n--- COMPARISON: Consolidation vs No Consolidation ---")
    print(f"{'':25} {'Consolidation':>15} {'No Consol':>15}")
    print(f"{'N':25} {len(consol):>15,} {len(no_consol):>15,}")
    print(f"{'D3 breaks above max%':25} {consol['d3_breaks_above'].mean()*100:>14.1f}% {no_consol['d3_breaks_above'].mean()*100:>14.1f}%")
    print(f"{'D3 break + bullish%':25} {consol['d3_breakout_bullish'].mean()*100:>14.1f}% {no_consol['d3_breakout_bullish'].mean()*100:>14.1f}%")
    print(f"{'D3 mean O->C%':25} {consol['d3_oc_pct'].mean():>14.3f}% {no_consol['d3_oc_pct'].mean():>14.3f}%")

    # D0 close range position for consolidation vs not
    consol["d0_close_pct"] = (consol["day0_close"] - consol["day0_low"]) / (consol["day0_high"] - consol["day0_low"])
    no_consol["d0_close_pct"] = (no_consol["day0_close"] - no_consol["day0_low"]) / (no_consol["day0_high"] - no_consol["day0_low"])
    print(f"{'D0 close range pct':25} {consol['d0_close_pct'].mean():>14.1f}% {no_consol['d0_close_pct'].mean():>14.1f}%")

    return consol, no_consol


def analyze_bearish():
    df = pd.read_csv(BEARISH_CSV)
    print(f"\n\nBearish: Loaded {len(df):,} events (gap<=-5%)")

    needed = ["day0_open", "day0_close", "day0_high", "day0_low",
              "day1_open", "day1_close", "day1_high", "day1_low",
              "day2_open", "day2_close", "day2_high", "day2_low",
              "day3_open", "day3_close", "day3_high", "day3_low",
              "day4_open", "day4_close", "day4_high", "day4_low"]
    df = df.dropna(subset=needed)
    print(f"With valid D0-D4 data: {len(df):,}")

    # Negative D0 close (C < O)
    df = df[df["day0_close"] < df["day0_open"]].copy()
    print(f"Negative D0 (C<O): {len(df):,}")

    # Volume > 2x (check if already filtered)
    if "volume_multiple" in df.columns:
        df = df[df["volume_multiple"] > 2.0].copy()
        print(f"Volume > 2x: {len(df):,}")

    # Condition: D0 high not touched on D1 and D2
    df["d1_holds_d0_high"] = df["day1_high"] <= df["day0_high"]
    df["d2_holds_d0_high"] = df["day2_high"] <= df["day0_high"]
    df["d1_close_below_d0_open"] = df["day1_close"] <= df["day0_open"]
    df["d2_close_below_d0_open"] = df["day2_close"] <= df["day0_open"]

    df["consolidation"] = (df["d1_holds_d0_high"] & df["d2_holds_d0_high"] &
                           df["d1_close_below_d0_open"] & df["d2_close_below_d0_open"])

    consol = df[df["consolidation"]].copy()
    no_consol = df[~df["consolidation"]].copy()
    print(f"\nConsolidation (D0 high holds D1-D2, closes below D0 open): {len(consol):,} ({len(consol)/len(df)*100:.1f}%)")
    print(f"No consolidation: {len(no_consol):,} ({len(no_consol)/len(df)*100:.1f}%)")

    # Min low D0-D2
    consol["min_low_d0d2"] = consol[["day0_low", "day1_low", "day2_low"]].min(axis=1)

    # D3
    consol["d3_breaks_below"] = consol["day3_low"] < consol["min_low_d0d2"]
    consol["d3_closes_bearish"] = consol["day3_close"] < consol["day3_open"]
    consol["d3_closes_below_min"] = consol["day3_close"] < consol["min_low_d0d2"]
    consol["d3_breakdown_bearish"] = consol["d3_breaks_below"] & consol["d3_closes_bearish"]
    consol["d3_breakdown_and_holds"] = consol["d3_breaks_below"] & consol["d3_closes_below_min"]

    consol["d3_oc_pct"] = (consol["day3_close"] - consol["day3_open"]) / consol["day3_open"] * 100

    consol["d3_holds_d0_high"] = consol["day3_high"] <= consol["day0_high"]

    # D4
    consol["min_low_d0d3"] = consol[["min_low_d0d2", "day3_low"]].min(axis=1)
    consol["d4_breaks_below"] = consol["day4_low"] < consol["min_low_d0d3"]
    consol["d4_closes_bearish"] = consol["day4_close"] < consol["day4_open"]
    consol["d4_closes_below_min"] = consol["day4_close"] < consol["min_low_d0d3"]
    consol["d4_breakdown_bearish"] = consol["d4_breaks_below"] & consol["d4_closes_bearish"]
    consol["d4_breakdown_and_holds"] = consol["d4_breaks_below"] & consol["d4_closes_below_min"]

    consol["d4_oc_pct"] = (consol["day4_close"] - consol["day4_open"]) / consol["day4_open"] * 100
    consol["d4_holds_d0_high"] = consol["day4_high"] <= consol["day0_high"]

    print(f"\n{'='*90}")
    print("BEARISH CONSOLIDATION BREAKDOWN ANALYSIS")
    print(f"{'='*90}")
    print(f"Qualifying events: {len(consol):,}")
    print(f"  (gap<=-5%, D0 C<O, vol>2x, D0 high holds D1-D2, D1/D2 close <= D0 open)")

    print(f"\n--- DAY 3 ---")
    print(f"  D3 low < min low (D0-D2):              {consol['d3_breaks_below'].sum():>5,} ({consol['d3_breaks_below'].mean()*100:.1f}%)")
    print(f"  D3 closes bearish (C<O):                {consol['d3_closes_bearish'].sum():>5,} ({consol['d3_closes_bearish'].mean()*100:.1f}%)")
    print(f"  D3 breaks below AND closes bearish:     {consol['d3_breakdown_bearish'].sum():>5,} ({consol['d3_breakdown_bearish'].mean()*100:.1f}%)")
    print(f"  D3 breaks below AND closes below min:   {consol['d3_breakdown_and_holds'].sum():>5,} ({consol['d3_breakdown_and_holds'].mean()*100:.1f}%)")
    print(f"  D3 O->C return: mean={consol['d3_oc_pct'].mean():.3f}%, median={consol['d3_oc_pct'].median():.3f}%")
    print(f"  D0 high still holds on D3:              {consol['d3_holds_d0_high'].sum():>5,} ({consol['d3_holds_d0_high'].mean()*100:.1f}%)")

    print(f"\n--- DAY 4 ---")
    print(f"  D4 low < min low (D0-D3):              {consol['d4_breaks_below'].sum():>5,} ({consol['d4_breaks_below'].mean()*100:.1f}%)")
    print(f"  D4 closes bearish (C<O):                {consol['d4_closes_bearish'].sum():>5,} ({consol['d4_closes_bearish'].mean()*100:.1f}%)")
    print(f"  D4 breaks below AND closes bearish:     {consol['d4_breakdown_bearish'].sum():>5,} ({consol['d4_breakdown_bearish'].mean()*100:.1f}%)")
    print(f"  D4 breaks below AND closes below min:   {consol['d4_breakdown_and_holds'].sum():>5,} ({consol['d4_breakdown_and_holds'].mean()*100:.1f}%)")
    print(f"  D4 O->C return: mean={consol['d4_oc_pct'].mean():.3f}%, median={consol['d4_oc_pct'].median():.3f}%")
    print(f"  D0 high still holds on D4:              {consol['d4_holds_d0_high'].sum():>5,} ({consol['d4_holds_d0_high'].mean()*100:.1f}%)")

    gap_bins = [-200, -15, -10, -7, -5]
    gap_labels = ["<-15%", "-15/-10%", "-10/-7%", "-7/-5%"]
    consol["gap_bin"] = pd.cut(consol["gap_pct"], bins=gap_bins, labels=gap_labels)

    print(f"\n--- BY GAP SIZE ---")
    print(f"{'Gap':<10} {'N':>6} | {'D3 Brk%':>8} {'D3 B+Bear':>10} {'D3 B+Hold':>10} {'D3 OC%':>7} | "
          f"{'D4 Brk%':>8} {'D4 B+Bear':>10} {'D4 B+Hold':>10} {'D4 OC%':>7}")
    print(f"{'-'*105}")
    for label in gap_labels:
        g = consol[consol["gap_bin"] == label]
        if len(g) < 10:
            continue
        print(f"{label:<10} {len(g):>6,} | "
              f"{g['d3_breaks_below'].mean()*100:>7.1f}% {g['d3_breakdown_bearish'].mean()*100:>9.1f}% "
              f"{g['d3_breakdown_and_holds'].mean()*100:>9.1f}% {g['d3_oc_pct'].mean():>7.3f} | "
              f"{g['d4_breaks_below'].mean()*100:>7.1f}% {g['d4_breakdown_bearish'].mean()*100:>9.1f}% "
              f"{g['d4_breakdown_and_holds'].mean()*100:>9.1f}% {g['d4_oc_pct'].mean():>7.3f}")

    # Comparison
    no_consol["min_low_d0d2"] = no_consol[["day0_low", "day1_low", "day2_low"]].min(axis=1)
    no_consol["d3_breaks_below"] = no_consol["day3_low"] < no_consol["min_low_d0d2"]
    no_consol["d3_closes_bearish"] = no_consol["day3_close"] < no_consol["day3_open"]
    no_consol["d3_breakdown_bearish"] = no_consol["d3_breaks_below"] & no_consol["d3_closes_bearish"]
    no_consol["d3_oc_pct"] = (no_consol["day3_close"] - no_consol["day3_open"]) / no_consol["day3_open"] * 100

    print(f"\n--- COMPARISON: Consolidation vs No Consolidation ---")
    print(f"{'':25} {'Consolidation':>15} {'No Consol':>15}")
    print(f"{'N':25} {len(consol):>15,} {len(no_consol):>15,}")
    print(f"{'D3 breaks below min%':25} {consol['d3_breaks_below'].mean()*100:>14.1f}% {no_consol['d3_breaks_below'].mean()*100:>14.1f}%")
    print(f"{'D3 break + bearish%':25} {consol['d3_breakdown_bearish'].mean()*100:>14.1f}% {no_consol['d3_breakdown_bearish'].mean()*100:>14.1f}%")
    print(f"{'D3 mean O->C%':25} {consol['d3_oc_pct'].mean():>14.3f}% {no_consol['d3_oc_pct'].mean():>14.3f}%")

    return consol, no_consol


def plot_slide(bull_consol, bull_no, bear_consol, bear_no):
    fig = plt.figure(figsize=(24, 16))
    fig.patch.set_facecolor("#0d1117")

    fig.text(0.50, 0.98,
             "Multi-Day Consolidation After Earnings Gap: D3/D4 Breakout Probability",
             ha="center", va="top", fontsize=22, fontweight="bold", color="white")
    fig.text(0.50, 0.955,
             "Gap \u22655% | Positive D0 (C>O) | Vol>2x | D0 Low/High holds D1-D2 | D1/D2 close above D0 open (longs) / below (shorts)",
             ha="center", va="top", fontsize=10, color="#777777")

    # ---- BULLISH ----
    ax1 = fig.add_axes([0.04, 0.52, 0.44, 0.38])
    ax1.set_facecolor("#0f3460")
    for spine in ax1.spines.values():
        spine.set_color("#333366")

    # Bar chart: consolidation vs no-consol for various metrics
    metrics_b = [
        ("D3 Breaks\nAbove Max", bull_consol["d3_breaks_above"].mean()*100, bull_no["d3_breaks_above"].mean()*100),
        ("D3 Break +\nBullish Close", bull_consol["d3_breakout_bullish"].mean()*100, bull_no["d3_breakout_bullish"].mean()*100 if "d3_breakout_bullish" in bull_no else 0),
        ("D3 Break +\nClose > Max", bull_consol["d3_breakout_and_holds"].mean()*100, 0),
        ("D4 Breaks\nAbove Max", bull_consol["d4_breaks_above"].mean()*100, 0),
        ("D4 Break +\nBullish Close", bull_consol["d4_breakout_bullish"].mean()*100, 0),
        ("D0 Low Holds\nThrough D3", bull_consol["d3_holds_d0_low"].mean()*100, 0),
        ("D0 Low Holds\nThrough D4", bull_consol["d4_holds_d0_low"].mean()*100, 0),
    ]

    x = np.arange(len(metrics_b))
    vals_c = [m[1] for m in metrics_b]
    vals_nc = [m[2] for m in metrics_b]

    bars_c = ax1.bar(x - 0.18, vals_c, 0.35, color="#2ecc71", alpha=0.8, edgecolor="black", label=f"Consolidation (n={len(bull_consol):,})")
    bars_nc = ax1.bar(x[:3] + 0.18, vals_nc[:3], 0.35, color="#555577", alpha=0.7, edgecolor="black", label=f"No Consol (n={len(bull_no):,})")

    for i, v in enumerate(vals_c):
        ax1.text(i - 0.18, v + 1, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold", color="white")
    for i, v in enumerate(vals_nc[:3]):
        ax1.text(i + 0.18, v + 1, f"{v:.1f}%", ha="center", fontsize=8, color="#aaaaaa")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics_b], fontsize=8, color="white")
    ax1.set_ylabel("%", color="white")
    ax1.set_title(f"BULLISH: Consolidation Breakout (n={len(bull_consol):,})", fontsize=14,
                  fontweight="bold", color="#4ecca3")
    ax1.tick_params(colors="white")
    ax1.legend(fontsize=8, facecolor="#0f3460", edgecolor="#333366", labelcolor="white")
    ax1.set_ylim(0, 100)

    # ---- BEARISH ----
    ax2 = fig.add_axes([0.52, 0.52, 0.44, 0.38])
    ax2.set_facecolor("#3d0000")
    for spine in ax2.spines.values():
        spine.set_color("#663333")

    metrics_s = [
        ("D3 Breaks\nBelow Min", bear_consol["d3_breaks_below"].mean()*100, bear_no["d3_breaks_below"].mean()*100),
        ("D3 Break +\nBearish Close", bear_consol["d3_breakdown_bearish"].mean()*100, bear_no["d3_breakdown_bearish"].mean()*100),
        ("D3 Break +\nClose < Min", bear_consol["d3_breakdown_and_holds"].mean()*100, 0),
        ("D4 Breaks\nBelow Min", bear_consol["d4_breaks_below"].mean()*100, 0),
        ("D4 Break +\nBearish Close", bear_consol["d4_breakdown_bearish"].mean()*100, 0),
        ("D0 High Holds\nThrough D3", bear_consol["d3_holds_d0_high"].mean()*100, 0),
        ("D0 High Holds\nThrough D4", bear_consol["d4_holds_d0_high"].mean()*100, 0),
    ]

    vals_c_s = [m[1] for m in metrics_s]
    vals_nc_s = [m[2] for m in metrics_s]

    ax2.bar(x - 0.18, vals_c_s, 0.35, color="#e74c3c", alpha=0.8, edgecolor="black", label=f"Consolidation (n={len(bear_consol):,})")
    ax2.bar(x[:2] + 0.18, vals_nc_s[:2], 0.35, color="#555555", alpha=0.7, edgecolor="black", label=f"No Consol (n={len(bear_no):,})")

    for i, v in enumerate(vals_c_s):
        ax2.text(i - 0.18, v + 1, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold", color="white")
    for i, v in enumerate(vals_nc_s[:2]):
        ax2.text(i + 0.18, v + 1, f"{v:.1f}%", ha="center", fontsize=8, color="#aaaaaa")

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in metrics_s], fontsize=8, color="white")
    ax2.set_ylabel("%", color="white")
    ax2.set_title(f"BEARISH: Consolidation Breakdown (n={len(bear_consol):,})", fontsize=14,
                  fontweight="bold", color="#ff6b6b")
    ax2.tick_params(colors="white")
    ax2.legend(fontsize=8, facecolor="#3d0000", edgecolor="#663333", labelcolor="white")
    ax2.set_ylim(0, 100)

    # ---- Bottom row: by gap size ----
    gap_bins_b = [5, 7, 10, 15, 200]
    gap_labels_b = ["5-7%", "7-10%", "10-15%", ">15%"]
    bull_consol["gap_bin"] = pd.cut(bull_consol["gap_pct"], bins=gap_bins_b, labels=gap_labels_b)

    ax3 = fig.add_axes([0.04, 0.06, 0.44, 0.38])
    ax3.set_facecolor("#0f3460")
    for spine in ax3.spines.values():
        spine.set_color("#333366")

    for gi, label in enumerate(gap_labels_b):
        g = bull_consol[bull_consol["gap_bin"] == label]
        if len(g) < 5:
            continue
        metrics = [g["d3_breaks_above"].mean()*100, g["d3_breakout_bullish"].mean()*100,
                   g["d3_breakout_and_holds"].mean()*100, g["d4_breaks_above"].mean()*100,
                   g["d4_breakout_bullish"].mean()*100]
        x_m = np.arange(5)
        colors = ["#1abc9c", "#3498db", "#9b59b6", "#e67e22"]
        offset = (gi - 1.5) * 0.2
        ax3.bar(x_m + offset, metrics, 0.18, color=colors[gi], alpha=0.8, label=f"{label} (n={len(g):,})")

    ax3.set_xticks(np.arange(5))
    ax3.set_xticklabels(["D3 Brk", "D3 B+Bull", "D3 B+Hold", "D4 Brk", "D4 B+Bull"],
                        fontsize=9, color="white")
    ax3.set_ylabel("%", color="white")
    ax3.set_title("BULLISH: By Gap Size", fontsize=13, fontweight="bold", color="#4ecca3")
    ax3.tick_params(colors="white")
    ax3.legend(fontsize=7, facecolor="#0f3460", edgecolor="#333366", labelcolor="white", ncol=2)

    gap_bins_s = [-200, -15, -10, -7, -5]
    gap_labels_s = ["<-15%", "-15/-10%", "-10/-7%", "-7/-5%"]
    bear_consol["gap_bin"] = pd.cut(bear_consol["gap_pct"], bins=gap_bins_s, labels=gap_labels_s)

    ax4 = fig.add_axes([0.52, 0.06, 0.44, 0.38])
    ax4.set_facecolor("#3d0000")
    for spine in ax4.spines.values():
        spine.set_color("#663333")

    for gi, label in enumerate(gap_labels_s):
        g = bear_consol[bear_consol["gap_bin"] == label]
        if len(g) < 5:
            continue
        metrics = [g["d3_breaks_below"].mean()*100, g["d3_breakdown_bearish"].mean()*100,
                   g["d3_breakdown_and_holds"].mean()*100, g["d4_breaks_below"].mean()*100,
                   g["d4_breakdown_bearish"].mean()*100]
        x_m = np.arange(5)
        colors_s = ["#e74c3c", "#c0392b", "#e67e22", "#f39c12"]
        offset = (gi - 1.5) * 0.2
        ax4.bar(x_m + offset, metrics, 0.18, color=colors_s[gi], alpha=0.8, label=f"{label} (n={len(g):,})")

    ax4.set_xticks(np.arange(5))
    ax4.set_xticklabels(["D3 Brk", "D3 B+Bear", "D3 B+Hold", "D4 Brk", "D4 B+Bear"],
                        fontsize=9, color="white")
    ax4.set_ylabel("%", color="white")
    ax4.set_title("BEARISH: By Gap Size", fontsize=13, fontweight="bold", color="#ff6b6b")
    ax4.tick_params(colors="white")
    ax4.legend(fontsize=7, facecolor="#3d0000", edgecolor="#663333", labelcolor="white", ncol=2)

    out = os.path.join(OUTPUT_DIR, "consolidation_breakout_d3d4.png")
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    bull_consol, bull_no = analyze_bullish()
    bear_consol, bear_no = analyze_bearish()
    plot_slide(bull_consol, bull_no, bear_consol, bear_no)
    print("\nDone.")

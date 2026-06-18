"""
Russell 3000: Day-1 P&L by Day-0 Close Position
=================================================
Measures actual day-1 open-to-close returns conditioned on day-0 close bucket.
Tests both:
  1) Continuation: buy day-1 open after strong gap-up close, short after strong gap-down close
  2) Fade: short day-1 open after weak gap-up close, buy after weak gap-down close
"""

import os, sys, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_CSV = os.path.join(PROJECT_DIR, "output", "R3000", "r3000_all_day1.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")


def load_data():
    df = pd.read_csv(CACHE_CSV)
    df = df.dropna(subset=["day0_high", "day0_low", "day0_close", "day1_open", "day1_close", "day1_high", "day1_low"])
    df["day0_range"] = df["day0_high"] - df["day0_low"]
    df["day0_close_pct"] = (df["day0_close"] - df["day0_low"]) / df["day0_range"]
    df = df[df["day0_range"] > 0.001].copy()

    # Day-1 returns
    df["d1_oc_pct"] = (df["day1_close"] - df["day1_open"]) / df["day1_open"] * 100
    df["d1_from_d0c_pct"] = (df["day1_close"] - df["day0_close"]) / df["day0_close"] * 100
    # Day-1 gap (day1_open vs day0_close)
    df["d1_gap_pct"] = (df["day1_open"] - df["day0_close"]) / df["day0_close"] * 100

    print(f"Loaded {len(df):,} events")
    return df


def analyze_longs(df):
    """Gap-up events: does day-0 close position predict day-1 returns?"""
    longs = df[df["gap_pct"] > 0].copy()

    gap_bins = [0, 2, 5, 10, 200]
    gap_labels = ["0-2%", "2-5%", "5-10%", ">10%"]
    longs["gap_bin"] = pd.cut(longs["gap_pct"], bins=gap_bins, labels=gap_labels)

    close_bins = [0, 0.20, 0.33, 0.50, 0.67, 0.80, 1.0]
    close_labels = ["0-20%", "20-33%", "33-50%", "50-67%", "67-80%", "80-100%"]
    longs["close_bin"] = pd.cut(longs["day0_close_pct"], bins=close_bins, labels=close_labels)

    print(f"\n{'='*120}")
    print("LONGS (Gap Up): Day-1 Returns by Day-0 Close Position")
    print(f"{'='*120}")

    # Overall by close bin
    print(f"\n--- All gap sizes combined ---")
    print(f"{'Close Bin':<12} {'N':>7} {'D1 O->C':>8} {'Median':>8} {'Win%':>7} {'D0C->D1C':>9} {'D1 Gap':>7} {'Std':>7}")
    print(f"{'-'*75}")

    for cl in close_labels:
        g = longs[longs["close_bin"] == cl]
        if len(g) == 0:
            continue
        win = (g["d1_oc_pct"] > 0).mean() * 100
        print(f"{cl:<12} {len(g):>7,} {g['d1_oc_pct'].mean():>8.3f} {g['d1_oc_pct'].median():>8.3f} "
              f"{win:>6.1f}% {g['d1_from_d0c_pct'].mean():>9.3f} {g['d1_gap_pct'].mean():>7.3f} "
              f"{g['d1_oc_pct'].std():>7.2f}")

    # By gap bucket x close bucket
    for gap_label in gap_labels:
        gap_sub = longs[longs["gap_bin"] == gap_label]
        print(f"\n--- Gap {gap_label} (n={len(gap_sub):,}) ---")
        print(f"{'Close Bin':<12} {'N':>7} {'D1 O->C':>8} {'Median':>8} {'Win%':>7} {'D0C->D1C':>9} {'D1 Gap':>7}")
        print(f"{'-'*65}")
        for cl in close_labels:
            g = gap_sub[gap_sub["close_bin"] == cl]
            if len(g) < 10:
                continue
            win = (g["d1_oc_pct"] > 0).mean() * 100
            print(f"{cl:<12} {len(g):>7,} {g['d1_oc_pct'].mean():>8.3f} {g['d1_oc_pct'].median():>8.3f} "
                  f"{win:>6.1f}% {g['d1_from_d0c_pct'].mean():>9.3f} {g['d1_gap_pct'].mean():>7.3f}")

    # Strategy comparison: strong close continuation vs weak close fade
    print(f"\n{'='*80}")
    print("LONGS: Strategy Comparison")
    print(f"{'='*80}")

    for gap_label in ["All"] + gap_labels:
        if gap_label == "All":
            sub = longs
        else:
            sub = longs[longs["gap_bin"] == gap_label]

        weak = sub[sub["day0_close_pct"] <= 0.67]
        strong = sub[sub["day0_close_pct"] > 0.67]

        # Continuation: buy day-1 open after strong close
        cont_ret = strong["d1_oc_pct"]
        cont_win = (cont_ret > 0).mean() * 100

        # Fade: short day-1 open after weak close (invert sign)
        fade_ret = -weak["d1_oc_pct"]
        fade_win = (fade_ret > 0).mean() * 100

        # Baseline: buy day-1 open for all
        base_ret = sub["d1_oc_pct"]
        base_win = (base_ret > 0).mean() * 100

        print(f"\n  Gap {gap_label}:")
        print(f"    Baseline (buy all):          n={len(sub):>6,}  mean={base_ret.mean():>+.3f}%  median={base_ret.median():>+.3f}%  win={base_win:.1f}%")
        print(f"    Continuation (buy strong):   n={len(strong):>6,}  mean={cont_ret.mean():>+.3f}%  median={cont_ret.median():>+.3f}%  win={cont_win:.1f}%")
        print(f"    Fade (short weak):           n={len(weak):>6,}  mean={fade_ret.mean():>+.3f}%  median={fade_ret.median():>+.3f}%  win={fade_win:.1f}%")

    return longs


def analyze_shorts(df):
    """Gap-down events: does day-0 close position predict day-1 returns?"""
    shorts = df[df["gap_pct"] < 0].copy()

    gap_bins = [-200, -10, -5, -2, 0]
    gap_labels = ["<-10%", "-10/-5%", "-5/-2%", "-2/0%"]
    shorts["gap_bin"] = pd.cut(shorts["gap_pct"], bins=gap_bins, labels=gap_labels)

    close_bins = [0, 0.20, 0.33, 0.50, 0.67, 0.80, 1.0]
    close_labels = ["0-20%", "20-33%", "33-50%", "50-67%", "67-80%", "80-100%"]
    shorts["close_bin"] = pd.cut(shorts["day0_close_pct"], bins=close_bins, labels=close_labels)

    print(f"\n\n{'='*120}")
    print("SHORTS (Gap Down): Day-1 Returns by Day-0 Close Position")
    print(f"{'='*120}")

    print(f"\n--- All gap sizes combined ---")
    print(f"{'Close Bin':<12} {'N':>7} {'D1 O->C':>8} {'Median':>8} {'Win%':>7} {'D0C->D1C':>9} {'D1 Gap':>7} {'Std':>7}")
    print(f"{'-'*75}")

    for cl in close_labels:
        g = shorts[shorts["close_bin"] == cl]
        if len(g) == 0:
            continue
        win = (g["d1_oc_pct"] > 0).mean() * 100
        print(f"{cl:<12} {len(g):>7,} {g['d1_oc_pct'].mean():>8.3f} {g['d1_oc_pct'].median():>8.3f} "
              f"{win:>6.1f}% {g['d1_from_d0c_pct'].mean():>9.3f} {g['d1_gap_pct'].mean():>7.3f} "
              f"{g['d1_oc_pct'].std():>7.2f}")

    for gap_label in gap_labels:
        gap_sub = shorts[shorts["gap_bin"] == gap_label]
        print(f"\n--- Gap {gap_label} (n={len(gap_sub):,}) ---")
        print(f"{'Close Bin':<12} {'N':>7} {'D1 O->C':>8} {'Median':>8} {'Win%':>7} {'D0C->D1C':>9} {'D1 Gap':>7}")
        print(f"{'-'*65}")
        for cl in close_labels:
            g = gap_sub[gap_sub["close_bin"] == cl]
            if len(g) < 10:
                continue
            win = (g["d1_oc_pct"] > 0).mean() * 100
            print(f"{cl:<12} {len(g):>7,} {g['d1_oc_pct'].mean():>8.3f} {g['d1_oc_pct'].median():>8.3f} "
                  f"{win:>6.1f}% {g['d1_from_d0c_pct'].mean():>9.3f} {g['d1_gap_pct'].mean():>7.3f}")

    print(f"\n{'='*80}")
    print("SHORTS: Strategy Comparison")
    print(f"{'='*80}")

    for gap_label in ["All"] + gap_labels:
        if gap_label == "All":
            sub = shorts
        else:
            sub = shorts[shorts["gap_bin"] == gap_label]

        weak = sub[sub["day0_close_pct"] >= 0.33]  # weak short close = top 67%
        strong = sub[sub["day0_close_pct"] < 0.33]  # strong short close = bottom 33%

        # Continuation: short day-1 open after strong close (P&L = -d1_oc)
        cont_ret = -strong["d1_oc_pct"]
        cont_win = (cont_ret > 0).mean() * 100

        # Fade: buy day-1 open after weak close
        fade_ret = weak["d1_oc_pct"]
        fade_win = (fade_ret > 0).mean() * 100

        # Baseline: short day-1 open for all
        base_ret = -sub["d1_oc_pct"]
        base_win = (base_ret > 0).mean() * 100

        print(f"\n  Gap {gap_label}:")
        print(f"    Baseline (short all):        n={len(sub):>6,}  mean={base_ret.mean():>+.3f}%  median={base_ret.median():>+.3f}%  win={base_win:.1f}%")
        print(f"    Continuation (short strong): n={len(strong):>6,}  mean={cont_ret.mean():>+.3f}%  median={cont_ret.median():>+.3f}%  win={cont_win:.1f}%")
        print(f"    Fade (buy weak):             n={len(weak):>6,}  mean={fade_ret.mean():>+.3f}%  median={fade_ret.median():>+.3f}%  win={fade_win:.1f}%")

    return shorts


def plot_results(df):
    """Comprehensive plot of day-1 returns by day-0 close position."""
    longs = df[df["gap_pct"] > 0].copy()
    shorts = df[df["gap_pct"] < 0].copy()

    longs["d1_oc_pct"] = (longs["day1_close"] - longs["day1_open"]) / longs["day1_open"] * 100
    shorts["d1_oc_pct"] = (shorts["day1_close"] - shorts["day1_open"]) / shorts["day1_open"] * 100

    close_bins = [0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]
    close_labels = [f"{int(b*100)}-{int(close_bins[i+1]*100)}%" for i, b in enumerate(close_bins[:-1])]

    gap_configs = [
        ("0-2%", 0, 2), ("2-5%", 2, 5), ("5-10%", 5, 10), (">10%", 10, 200),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(20, 18))
    fig.patch.set_facecolor("#0d1117")

    # Row 1: Overall longs and shorts
    for col, (side_df, side_name, sign) in enumerate([
        (longs, "LONGS (Gap Up)", 1),
        (shorts, "SHORTS (Gap Down)", -1),
    ]):
        ax = axes[0, col]
        ax.set_facecolor("#111827" if col == 0 else "#1a0d0d")

        side_df = side_df.copy()
        side_df["close_bin"] = pd.cut(side_df["day0_close_pct"], bins=close_bins, labels=close_labels)

        # For shorts, the "strategy return" is -d1_oc when going short
        if sign == -1:
            side_df["strategy_ret"] = -side_df["d1_oc_pct"]
        else:
            side_df["strategy_ret"] = side_df["d1_oc_pct"]

        means = []
        medians = []
        wins = []
        ns = []
        for cl in close_labels:
            g = side_df[side_df["close_bin"] == cl]
            means.append(g["strategy_ret"].mean() if len(g) > 0 else 0)
            medians.append(g["strategy_ret"].median() if len(g) > 0 else 0)
            wins.append((g["strategy_ret"] > 0).mean() * 100 if len(g) > 0 else 50)
            ns.append(len(g))

        x = np.arange(len(close_labels))
        colors = ["#2ecc71" if m > 0 else "#e74c3c" for m in means]
        bars = ax.bar(x, means, color=colors, alpha=0.8, edgecolor="black", width=0.7)

        # Add median dots
        ax.scatter(x, medians, color="yellow", s=30, zorder=5, label="Median")

        for i in range(len(close_labels)):
            y_off = 0.02 if means[i] >= 0 else -0.04
            ax.text(i, means[i] + y_off, f"{means[i]:+.3f}%\nw:{wins[i]:.0f}%\nn={ns[i]:,}",
                    ha="center", fontsize=7, color="white", va="bottom" if means[i] >= 0 else "top")

        ax.set_xticks(x)
        ax.set_xticklabels(close_labels, rotation=45, ha="right", fontsize=8, color="white")
        ax.set_ylabel("Mean Day-1 Return (%)", color="white", fontsize=10)
        action = "Buy" if col == 0 else "Short"
        ax.set_title(f"{side_name}: {action} Day-1 Open\nReturn by Day-0 Close Position",
                     fontsize=13, fontweight="bold", color="#4ecca3" if col == 0 else "#ff6b6b")
        ax.axhline(0, color="white", linewidth=0.5)
        ax.tick_params(colors="white")
        ax.axvline(6.5, color="yellow", linewidth=1.5, linestyle="--", alpha=0.5, label="67% cutoff")
        ax.legend(fontsize=8, facecolor="#111827", edgecolor="#333355", labelcolor="white")

        for spine in ax.spines.values():
            spine.set_color("#333355")

    # Row 2: By gap bucket - longs
    ax = axes[1, 0]
    ax.set_facecolor("#111827")
    for spine in ax.spines.values():
        spine.set_color("#333355")

    width = 0.18
    x = np.arange(len(close_labels))
    for gi, (glabel, glo, ghi) in enumerate(gap_configs):
        sub = longs[(longs["gap_pct"] >= glo) & (longs["gap_pct"] < ghi)].copy()
        sub["close_bin"] = pd.cut(sub["day0_close_pct"], bins=close_bins, labels=close_labels)
        means = [sub[sub["close_bin"] == cl]["d1_oc_pct"].mean() if len(sub[sub["close_bin"] == cl]) > 0 else 0 for cl in close_labels]
        offset = (gi - 1.5) * width
        colors_map = ["#1abc9c", "#3498db", "#9b59b6", "#e67e22"]
        ax.bar(x + offset, means, width, color=colors_map[gi], alpha=0.8,
               label=f"Gap {glabel}", edgecolor="black")

    ax.set_xticks(x)
    ax.set_xticklabels(close_labels, rotation=45, ha="right", fontsize=8, color="white")
    ax.set_ylabel("Mean Day-1 O->C Return (%)", color="white", fontsize=10)
    ax.set_title("LONGS: Day-1 Return by Gap Size x Close Position", fontsize=13,
                 fontweight="bold", color="#4ecca3")
    ax.axhline(0, color="white", linewidth=0.5)
    ax.tick_params(colors="white")
    ax.legend(fontsize=8, facecolor="#111827", edgecolor="#333355", labelcolor="white")
    ax.axvline(6.5, color="yellow", linewidth=1.5, linestyle="--", alpha=0.5)

    # Row 2: By gap bucket - shorts
    ax = axes[1, 1]
    ax.set_facecolor("#1a0d0d")
    for spine in ax.spines.values():
        spine.set_color("#553333")

    sgap_configs = [("<-10%", -200, -10), ("-10/-5%", -10, -5), ("-5/-2%", -5, -2), ("-2/0%", -2, 0)]
    for gi, (glabel, glo, ghi) in enumerate(sgap_configs):
        sub = shorts[(shorts["gap_pct"] >= glo) & (shorts["gap_pct"] < ghi)].copy()
        sub["close_bin"] = pd.cut(sub["day0_close_pct"], bins=close_bins, labels=close_labels)
        # Short P&L = -d1_oc
        means = [-(sub[sub["close_bin"] == cl]["d1_oc_pct"].mean()) if len(sub[sub["close_bin"] == cl]) > 0 else 0 for cl in close_labels]
        offset = (gi - 1.5) * width
        colors_map = ["#e74c3c", "#c0392b", "#e67e22", "#f39c12"]
        ax.bar(x + offset, means, width, color=colors_map[gi], alpha=0.8,
               label=f"Gap {glabel}", edgecolor="black")

    ax.set_xticks(x)
    ax.set_xticklabels(close_labels, rotation=45, ha="right", fontsize=8, color="white")
    ax.set_ylabel("Mean Day-1 Short P&L (%)", color="white", fontsize=10)
    ax.set_title("SHORTS: Day-1 Short Return by Gap Size x Close Position", fontsize=13,
                 fontweight="bold", color="#ff6b6b")
    ax.axhline(0, color="white", linewidth=0.5)
    ax.tick_params(colors="white")
    ax.legend(fontsize=8, facecolor="#1a0d0d", edgecolor="#553333", labelcolor="white")
    ax.axvline(2.5, color="yellow", linewidth=1.5, linestyle="--", alpha=0.5, label="33% cutoff")

    # Row 3: Cumulative strategy comparison
    # Longs: continuation (buy strong) vs fade (short weak) vs baseline
    ax = axes[2, 0]
    ax.set_facecolor("#111827")
    for spine in ax.spines.values():
        spine.set_color("#333355")

    longs_sorted = longs.sort_values("reaction_date").copy()
    strong_l = longs_sorted[longs_sorted["day0_close_pct"] > 0.67].copy()
    weak_l = longs_sorted[longs_sorted["day0_close_pct"] <= 0.67].copy()

    strong_l["cum_ret"] = (1 + strong_l["d1_oc_pct"] / 100).cumprod()
    weak_l["cum_fade"] = (1 + (-weak_l["d1_oc_pct"]) / 100).cumprod()
    longs_sorted["cum_base"] = (1 + longs_sorted["d1_oc_pct"] / 100).cumprod()

    ax.plot(range(len(longs_sorted)), longs_sorted["cum_base"].values, color="#777777",
            linewidth=1, alpha=0.7, label=f"Baseline buy all (n={len(longs_sorted):,})")
    ax.plot(range(len(strong_l)), strong_l["cum_ret"].values, color="#2ecc71",
            linewidth=1.5, label=f"Buy strong close (n={len(strong_l):,})")
    ax.plot(range(len(weak_l)), weak_l["cum_fade"].values, color="#e74c3c",
            linewidth=1.5, label=f"Fade weak close (n={len(weak_l):,})")
    ax.axhline(1, color="white", linewidth=0.5)
    ax.set_ylabel("Cumulative Return (1.0 = breakeven)", color="white", fontsize=10)
    ax.set_xlabel("Trade #", color="white", fontsize=10)
    ax.set_title("LONGS: Cumulative Equity Curves", fontsize=13, fontweight="bold", color="#4ecca3")
    ax.tick_params(colors="white")
    ax.legend(fontsize=8, facecolor="#111827", edgecolor="#333355", labelcolor="white")

    # Shorts equity curves
    ax = axes[2, 1]
    ax.set_facecolor("#1a0d0d")
    for spine in ax.spines.values():
        spine.set_color("#553333")

    shorts_sorted = shorts.sort_values("reaction_date").copy()
    strong_s = shorts_sorted[shorts_sorted["day0_close_pct"] < 0.33].copy()
    weak_s = shorts_sorted[shorts_sorted["day0_close_pct"] >= 0.33].copy()

    strong_s["cum_ret"] = (1 + (-strong_s["d1_oc_pct"]) / 100).cumprod()
    weak_s["cum_fade"] = (1 + weak_s["d1_oc_pct"] / 100).cumprod()
    shorts_sorted["cum_base"] = (1 + (-shorts_sorted["d1_oc_pct"]) / 100).cumprod()

    ax.plot(range(len(shorts_sorted)), shorts_sorted["cum_base"].values, color="#777777",
            linewidth=1, alpha=0.7, label=f"Baseline short all (n={len(shorts_sorted):,})")
    ax.plot(range(len(strong_s)), strong_s["cum_ret"].values, color="#ff4444",
            linewidth=1.5, label=f"Short strong close (n={len(strong_s):,})")
    ax.plot(range(len(weak_s)), weak_s["cum_fade"].values, color="#2ecc71",
            linewidth=1.5, label=f"Fade weak close / buy (n={len(weak_s):,})")
    ax.axhline(1, color="white", linewidth=0.5)
    ax.set_ylabel("Cumulative Return (1.0 = breakeven)", color="white", fontsize=10)
    ax.set_xlabel("Trade #", color="white", fontsize=10)
    ax.set_title("SHORTS: Cumulative Equity Curves", fontsize=13, fontweight="bold", color="#ff6b6b")
    ax.tick_params(colors="white")
    ax.legend(fontsize=8, facecolor="#1a0d0d", edgecolor="#553333", labelcolor="white")

    plt.suptitle("Day-1 P&L Analysis: Trading Based on Day-0 Close Position",
                 fontsize=18, fontweight="bold", color="white", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUTPUT_DIR, "day1_pnl_by_d0close.png")
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    df = load_data()
    analyze_longs(df)
    analyze_shorts(df)
    plot_results(df)
    print("\nDone.")

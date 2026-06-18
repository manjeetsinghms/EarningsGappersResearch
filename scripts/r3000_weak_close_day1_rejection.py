"""
Russell 3000: Weak Day-0 Close -> Day-1 Rejection Analysis
============================================================
Filter: gap >= 5% (bullish day1to5 dataset)
Question: When day-0 closes in bottom 67% of its range,
how often does day-1 high exceed day-0 high but day-1 close
finishes below day-0 high? (failed breakout / rejection pattern)

Day-0 range position = (close - low) / (high - low)
Bottom 67% means close_pct <= 0.67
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


def analyze_side(csv_path, side_name):
    df = pd.read_csv(csv_path)
    print(f"\n{'='*80}")
    print(f"{side_name}: Loaded {len(df):,} events")
    print(f"{'='*80}")

    # Compute day-0 range position
    df["day0_range"] = df["day0_high"] - df["day0_low"]
    df["day0_close_pct"] = (df["day0_close"] - df["day0_low"]) / df["day0_range"]

    # Drop zero-range days
    df = df[df["day0_range"] > 0.001].copy()
    df = df.dropna(subset=["day1_high", "day1_close", "day1_low", "day1_open"])

    if side_name == "BULLISH":
        # Gap > 3% filter (data already >= 5%)
        df = df[df["gap_pct"] >= 3].copy()
        print(f"After gap >= 3% filter: {len(df):,}")

        # Weak close = bottom 67% of range
        weak = df[df["day0_close_pct"] <= 0.67].copy()
        strong = df[df["day0_close_pct"] > 0.67].copy()

        print(f"\nDay-0 close in bottom 67% of range: {len(weak):,} ({len(weak)/len(df)*100:.1f}%)")
        print(f"Day-0 close in top 33% of range:    {len(strong):,} ({len(strong)/len(df)*100:.1f}%)")

        # Day-1 rejection: high > day0_high BUT close < day0_high
        weak["d1_exceeded_d0_high"] = weak["day1_high"] > weak["day0_high"]
        weak["d1_closed_below_d0_high"] = weak["day1_close"] < weak["day0_high"]
        weak["d1_rejection"] = weak["d1_exceeded_d0_high"] & weak["d1_closed_below_d0_high"]

        # Also: day1 high didn't even reach day0 high
        weak["d1_failed_to_reach"] = ~weak["d1_exceeded_d0_high"]

        # Day1 exceeded AND closed above
        weak["d1_breakout"] = weak["d1_exceeded_d0_high"] & (~weak["d1_closed_below_d0_high"])

        # Same for strong close
        strong["d1_exceeded_d0_high"] = strong["day1_high"] > strong["day0_high"]
        strong["d1_closed_below_d0_high"] = strong["day1_close"] < strong["day0_high"]
        strong["d1_rejection"] = strong["d1_exceeded_d0_high"] & strong["d1_closed_below_d0_high"]
        strong["d1_failed_to_reach"] = ~strong["d1_exceeded_d0_high"]
        strong["d1_breakout"] = strong["d1_exceeded_d0_high"] & (~strong["d1_closed_below_d0_high"])

        print(f"\n--- WEAK CLOSE (bottom 67%) n={len(weak):,} ---")
        print(f"  Day-1 high > Day-0 high:             {weak['d1_exceeded_d0_high'].sum():>5,} ({weak['d1_exceeded_d0_high'].mean()*100:.1f}%)")
        print(f"    ...and closed BELOW Day-0 high (REJECTION): {weak['d1_rejection'].sum():>5,} ({weak['d1_rejection'].mean()*100:.1f}%)")
        print(f"    ...and closed ABOVE Day-0 high (BREAKOUT):  {weak['d1_breakout'].sum():>5,} ({weak['d1_breakout'].mean()*100:.1f}%)")
        print(f"  Day-1 high never reached Day-0 high: {weak['d1_failed_to_reach'].sum():>5,} ({weak['d1_failed_to_reach'].mean()*100:.1f}%)")

        print(f"\n--- STRONG CLOSE (top 33%) n={len(strong):,} ---")
        print(f"  Day-1 high > Day-0 high:             {strong['d1_exceeded_d0_high'].sum():>5,} ({strong['d1_exceeded_d0_high'].mean()*100:.1f}%)")
        print(f"    ...and closed BELOW Day-0 high (REJECTION): {strong['d1_rejection'].sum():>5,} ({strong['d1_rejection'].mean()*100:.1f}%)")
        print(f"    ...and closed ABOVE Day-0 high (BREAKOUT):  {strong['d1_breakout'].sum():>5,} ({strong['d1_breakout'].mean()*100:.1f}%)")
        print(f"  Day-1 high never reached Day-0 high: {strong['d1_failed_to_reach'].sum():>5,} ({strong['d1_failed_to_reach'].mean()*100:.1f}%)")

        # Breakdown by gap size
        gap_bins = [3, 5, 7, 10, 15, 20, 200]
        gap_labels = ["3-5", "5-7", "7-10", "10-15", "15-20", ">20"]

        # Only use weak close events for the gap breakdown
        weak["gap_bin"] = pd.cut(weak["gap_pct"], bins=gap_bins, labels=gap_labels)

        print(f"\n--- WEAK CLOSE: Breakdown by gap size ---")
        print(f"{'Gap%':<8} {'N':>6} {'Reached':>8} {'Reject':>8} {'Breakout':>9} {'NoReach':>8} {'MnD0Rng%':>9}")
        print(f"{'-'*65}")
        for label in gap_labels:
            g = weak[weak["gap_bin"] == label]
            if len(g) == 0:
                continue
            mn_range_pct = (g["day0_range"] / g["day0_open"] * 100).mean()
            print(f"{label:<8} {len(g):>6,} {g['d1_exceeded_d0_high'].mean()*100:>7.1f}% "
                  f"{g['d1_rejection'].mean()*100:>7.1f}% {g['d1_breakout'].mean()*100:>8.1f}% "
                  f"{g['d1_failed_to_reach'].mean()*100:>7.1f}% {mn_range_pct:>8.1f}%")

        # Breakdown by close position within the bottom 67%
        close_bins = [0, 0.20, 0.33, 0.50, 0.67]
        close_labels = ["0-20%", "20-33%", "33-50%", "50-67%"]
        weak["close_bin"] = pd.cut(weak["day0_close_pct"], bins=close_bins, labels=close_labels)

        print(f"\n--- WEAK CLOSE: Breakdown by day-0 close position ---")
        print(f"{'ClosePct':<10} {'N':>6} {'Reached':>8} {'Reject':>8} {'Breakout':>9} {'NoReach':>8}")
        print(f"{'-'*60}")
        for label in close_labels:
            g = weak[weak["close_bin"] == label]
            if len(g) == 0:
                continue
            print(f"{label:<10} {len(g):>6,} {g['d1_exceeded_d0_high'].mean()*100:>7.1f}% "
                  f"{g['d1_rejection'].mean()*100:>7.1f}% {g['d1_breakout'].mean()*100:>8.1f}% "
                  f"{g['d1_failed_to_reach'].mean()*100:>7.1f}%")

        # Day-1 return analysis for rejection vs breakout vs no-reach
        print(f"\n--- DAY-1 RETURN BY OUTCOME ---")
        weak["d1_return_pct"] = (weak["day1_close"] - weak["day1_open"]) / weak["day1_open"] * 100
        weak["d1_oc_from_d0c"] = (weak["day1_close"] - weak["day0_close"]) / weak["day0_close"] * 100
        for outcome, mask_col in [("Rejection", "d1_rejection"), ("Breakout", "d1_breakout"), ("No Reach", "d1_failed_to_reach")]:
            g = weak[weak[mask_col]]
            if len(g) == 0:
                continue
            print(f"  {outcome} (n={len(g):,}):")
            print(f"    Day-1 O->C return: mean={g['d1_return_pct'].mean():.2f}%, median={g['d1_return_pct'].median():.2f}%")
            print(f"    Day-0C->Day-1C:    mean={g['d1_oc_from_d0c'].mean():.2f}%, median={g['d1_oc_from_d0c'].median():.2f}%")

        return df, weak, strong

    else:  # BEARISH
        df = df[df["gap_pct"] <= -3].copy()
        print(f"After gap <= -3% filter: {len(df):,}")

        # For shorts: weak close = top 67% of range (close near highs = bad for shorts)
        weak = df[df["day0_close_pct"] >= 0.33].copy()
        strong = df[df["day0_close_pct"] < 0.33].copy()

        print(f"\nDay-0 close in top 67% of range (weak short): {len(weak):,} ({len(weak)/len(df)*100:.1f}%)")
        print(f"Day-0 close in bottom 33% (strong short):     {len(strong):,} ({len(strong)/len(df)*100:.1f}%)")

        # Day-1 rejection for shorts: low < day0_low BUT close > day0_low
        weak["d1_exceeded_d0_low"] = weak["day1_low"] < weak["day0_low"]
        weak["d1_closed_above_d0_low"] = weak["day1_close"] > weak["day0_low"]
        weak["d1_rejection"] = weak["d1_exceeded_d0_low"] & weak["d1_closed_above_d0_low"]
        weak["d1_failed_to_reach"] = ~weak["d1_exceeded_d0_low"]
        weak["d1_breakout"] = weak["d1_exceeded_d0_low"] & (~weak["d1_closed_above_d0_low"])

        strong["d1_exceeded_d0_low"] = strong["day1_low"] < strong["day0_low"]
        strong["d1_closed_above_d0_low"] = strong["day1_close"] > strong["day0_low"]
        strong["d1_rejection"] = strong["d1_exceeded_d0_low"] & strong["d1_closed_above_d0_low"]
        strong["d1_failed_to_reach"] = ~strong["d1_exceeded_d0_low"]
        strong["d1_breakout"] = strong["d1_exceeded_d0_low"] & (~strong["d1_closed_above_d0_low"])

        print(f"\n--- WEAK SHORT CLOSE (top 67% of range) n={len(weak):,} ---")
        print(f"  Day-1 low < Day-0 low:               {weak['d1_exceeded_d0_low'].sum():>5,} ({weak['d1_exceeded_d0_low'].mean()*100:.1f}%)")
        print(f"    ...and closed ABOVE Day-0 low (REJECTION): {weak['d1_rejection'].sum():>5,} ({weak['d1_rejection'].mean()*100:.1f}%)")
        print(f"    ...and closed BELOW Day-0 low (BREAKDOWN): {weak['d1_breakout'].sum():>5,} ({weak['d1_breakout'].mean()*100:.1f}%)")
        print(f"  Day-1 low never reached Day-0 low:   {weak['d1_failed_to_reach'].sum():>5,} ({weak['d1_failed_to_reach'].mean()*100:.1f}%)")

        print(f"\n--- STRONG SHORT CLOSE (bottom 33%) n={len(strong):,} ---")
        print(f"  Day-1 low < Day-0 low:               {strong['d1_exceeded_d0_low'].sum():>5,} ({strong['d1_exceeded_d0_low'].mean()*100:.1f}%)")
        print(f"    ...and closed ABOVE Day-0 low (REJECTION): {strong['d1_rejection'].sum():>5,} ({strong['d1_rejection'].mean()*100:.1f}%)")
        print(f"    ...and closed BELOW Day-0 low (BREAKDOWN): {strong['d1_breakout'].sum():>5,} ({strong['d1_breakout'].mean()*100:.1f}%)")
        print(f"  Day-1 low never reached Day-0 low:   {strong['d1_failed_to_reach'].sum():>5,} ({strong['d1_failed_to_reach'].mean()*100:.1f}%)")

        return df, weak, strong


def plot_bullish(df, weak, strong):
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    # 1: Distribution of day-0 close position
    ax = axes[0, 0]
    ax.hist(df["day0_close_pct"], bins=50, color="steelblue", alpha=0.7, edgecolor="black")
    ax.axvline(0.67, color="red", linewidth=2, linestyle="--", label="67% cutoff")
    ax.set_xlabel("Day-0 Close Position in Range (0=low, 1=high)")
    ax.set_ylabel("Count")
    ax.set_title(f"Day-0 Close Position Distribution\n(n={len(df):,}, gap >= 5%)")
    ax.legend()

    # 2: Stacked bar - outcome by close position
    ax = axes[0, 1]
    close_bins = [0, 0.20, 0.33, 0.50, 0.67, 1.0]
    close_labels = ["0-20%", "20-33%", "33-50%", "50-67%", "67-100%"]
    df_all = df.copy()
    df_all["d1_exceeded"] = df_all["day1_high"] > df_all["day0_high"]
    df_all["d1_rejection"] = df_all["d1_exceeded"] & (df_all["day1_close"] < df_all["day0_high"])
    df_all["d1_breakout"] = df_all["d1_exceeded"] & (df_all["day1_close"] >= df_all["day0_high"])
    df_all["d1_no_reach"] = ~df_all["d1_exceeded"]
    df_all["close_bin"] = pd.cut(df_all["day0_close_pct"], bins=close_bins, labels=close_labels)

    grp = df_all.groupby("close_bin", observed=False).agg(
        rejection=("d1_rejection", "mean"),
        breakout=("d1_breakout", "mean"),
        no_reach=("d1_no_reach", "mean"),
        n=("d1_rejection", "count"),
    )
    x = range(len(grp))
    ax.bar(x, grp["rejection"] * 100, color="red", alpha=0.7, label="Rejection")
    ax.bar(x, grp["breakout"] * 100, bottom=grp["rejection"] * 100, color="green", alpha=0.7, label="Breakout")
    ax.bar(x, grp["no_reach"] * 100, bottom=(grp["rejection"] + grp["breakout"]) * 100,
           color="gray", alpha=0.5, label="No Reach")
    ax.set_xticks(list(x))
    ax.set_xticklabels(close_labels, fontsize=8)
    ax.set_ylabel("% of Events")
    ax.set_title("Day-1 Outcome by Day-0 Close Position")
    ax.legend(fontsize=8)
    for i, (_, row) in enumerate(grp.iterrows()):
        ax.text(i, 102, f'n={int(row["n"]):,}', ha="center", fontsize=7)

    # 3: Rejection rate by gap size (weak close only)
    ax = axes[0, 2]
    gap_bins = [3, 5, 7, 10, 15, 20, 200]
    gap_labels = ["3-5", "5-7", "7-10", "10-15", "15-20", ">20"]
    weak_c = weak.copy()
    weak_c["gap_bin"] = pd.cut(weak_c["gap_pct"], bins=gap_bins, labels=gap_labels)
    grp_gap = weak_c.groupby("gap_bin", observed=False).agg(
        rejection=("d1_rejection", "mean"),
        breakout=("d1_breakout", "mean"),
        no_reach=("d1_failed_to_reach", "mean"),
        n=("d1_rejection", "count"),
    )
    x = range(len(grp_gap))
    ax.bar(x, grp_gap["rejection"] * 100, color="red", alpha=0.7, label="Rejection")
    ax.bar(x, grp_gap["breakout"] * 100, bottom=grp_gap["rejection"] * 100,
           color="green", alpha=0.7, label="Breakout")
    ax.bar(x, grp_gap["no_reach"] * 100, bottom=(grp_gap["rejection"] + grp_gap["breakout"]) * 100,
           color="gray", alpha=0.5, label="No Reach")
    ax.set_xticks(list(x))
    ax.set_xticklabels(gap_labels, fontsize=8)
    ax.set_ylabel("% of Weak-Close Events")
    ax.set_title("Day-1 Outcome by Gap Size\n(Weak Close Only)")
    ax.legend(fontsize=8)
    for i, (_, row) in enumerate(grp_gap.iterrows()):
        ax.text(i, 102, f'n={int(row["n"]):,}', ha="center", fontsize=7)

    # 4: Day-1 return distribution by outcome
    ax = axes[1, 0]
    weak["d1_return_pct"] = (weak["day1_close"] - weak["day1_open"]) / weak["day1_open"] * 100
    for outcome, mask_col, color in [
        ("Rejection", "d1_rejection", "red"),
        ("Breakout", "d1_breakout", "green"),
        ("No Reach", "d1_failed_to_reach", "gray"),
    ]:
        g = weak[weak[mask_col]]["d1_return_pct"]
        if len(g) > 0:
            ax.hist(g, bins=np.arange(-15, 15, 0.5), alpha=0.5, color=color,
                    label=f"{outcome} (n={len(g):,}, mn={g.mean():.2f}%)", density=True)
    ax.set_xlabel("Day-1 Open->Close Return (%)")
    ax.set_ylabel("Density")
    ax.set_title("Day-1 Return by Outcome (Weak Close)")
    ax.legend(fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)

    # 5: Scatter day0 close pct vs day1 return
    ax = axes[1, 1]
    df_all["d1_return_pct"] = (df_all["day1_close"] - df_all["day1_open"]) / df_all["day1_open"] * 100
    ax.scatter(df_all["day0_close_pct"], df_all["d1_return_pct"], alpha=0.1, s=5, color="steelblue")
    # Binned mean
    df_all["cpct_bin"] = pd.cut(df_all["day0_close_pct"], bins=20)
    binned = df_all.groupby("cpct_bin", observed=False)["d1_return_pct"].mean()
    bin_centers = [interval.mid for interval in binned.index]
    ax.plot(bin_centers, binned.values, "ro-", linewidth=2, markersize=5, label="Binned mean")
    ax.set_xlabel("Day-0 Close Position (0=low, 1=high)")
    ax.set_ylabel("Day-1 O->C Return (%)")
    ax.set_title("Day-0 Close Position vs Day-1 Return")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.legend()

    # 6: Summary table as text
    ax = axes[1, 2]
    ax.axis("off")
    weak_rej = weak[weak["d1_rejection"]]
    weak_brk = weak[weak["d1_breakout"]]
    weak_nr = weak[weak["d1_failed_to_reach"]]
    text = (
        f"WEAK CLOSE (bottom 67%) n={len(weak):,}\n"
        f"{'='*42}\n"
        f"Rejection (hi>d0hi, cl<d0hi): {len(weak_rej):>5,} ({weak['d1_rejection'].mean()*100:.1f}%)\n"
        f"Breakout  (hi>d0hi, cl>d0hi): {len(weak_brk):>5,} ({weak['d1_breakout'].mean()*100:.1f}%)\n"
        f"No Reach  (hi<d0hi):          {len(weak_nr):>5,} ({weak['d1_failed_to_reach'].mean()*100:.1f}%)\n"
        f"\n"
        f"STRONG CLOSE (top 33%) n={len(strong):,}\n"
        f"{'='*42}\n"
        f"Rejection: {strong['d1_rejection'].mean()*100:.1f}%\n"
        f"Breakout:  {strong['d1_breakout'].mean()*100:.1f}%\n"
        f"No Reach:  {strong['d1_failed_to_reach'].mean()*100:.1f}%\n"
        f"\n"
        f"Key insight:\n"
        f"Weak close rejection rate vs\n"
        f"strong close rejection rate:\n"
        f"  {weak['d1_rejection'].mean()*100:.1f}% vs {strong['d1_rejection'].mean()*100:.1f}%"
    )
    ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    plt.suptitle("Bullish Gaps: Weak Day-0 Close -> Day-1 Rejection Pattern", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "weak_close_day1_rejection.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    # Bullish
    df_b, weak_b, strong_b = analyze_side(BULLISH_CSV, "BULLISH")
    plot_bullish(df_b, weak_b, strong_b)

    # Bearish (mirror analysis)
    df_s, weak_s, strong_s = analyze_side(BEARISH_CSV, "BEARISH")

    print("\nDone.")

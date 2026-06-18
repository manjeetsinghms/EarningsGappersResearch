"""
Russell 3000: Day-0 returns for strong EPS surprise + above-median gap
=======================================================================
Longs:  EPS surprise > 50%  AND gap > median gap of that bucket
Shorts: EPS surprise < -50% AND gap < median gap of that bucket

Idea: filtering for events where the market "agrees" with the EPS surprise
(bigger-than-typical gap) should select for higher conviction moves.
"""

import os
import sys
import io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(PROJECT_DIR, "data", "russell3000_earnings_10yr.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    df = pd.read_csv(DATA_CSV)
    df["eps_surprise_pct"] = np.where(
        df["consensus_eps"].abs() > 0.001,
        (df["actual_eps"] - df["consensus_eps"]) / df["consensus_eps"].abs() * 100,
        np.nan,
    )
    def classify_ampm(t):
        try:
            return "AM" if int(str(t).split(":")[0]) < 12 else "PM"
        except Exception:
            return np.nan
    df["ampm"] = df["release_time"].apply(classify_ampm)
    df = df.dropna(subset=["gap_move_pct", "realized_1d_move_pct", "eps_surprise_pct"])
    df["intraday_move"] = df["realized_1d_move_pct"] - df["gap_move_pct"]
    return df


def analyze_filtered(df):
    # ----- Define buckets and filters -----
    # Longs: EPS > 50%, gap > 0, gap > median gap for EPS>50% bucket
    long_pool = df[(df["eps_surprise_pct"] > 50) & (df["gap_move_pct"] > 0)]
    long_median_gap = long_pool["gap_move_pct"].median()
    longs_above = long_pool[long_pool["gap_move_pct"] > long_median_gap]
    longs_below = long_pool[long_pool["gap_move_pct"] <= long_median_gap]

    # Shorts: EPS < -50%, gap < 0, gap < median gap for EPS<-50% bucket
    short_pool = df[(df["eps_surprise_pct"] < -50) & (df["gap_move_pct"] < 0)]
    short_median_gap = short_pool["gap_move_pct"].median()
    shorts_below = short_pool[short_pool["gap_move_pct"] < short_median_gap]
    shorts_above = short_pool[short_pool["gap_move_pct"] >= short_median_gap]

    print("=" * 90)
    print("LONGS: EPS Surprise > 50%, Gap > 0")
    print("=" * 90)
    print(f"  Pool: {len(long_pool):,} events, median gap: +{long_median_gap:.2f}%")
    print(f"  Above-median gap (>{long_median_gap:.2f}%): {len(longs_above):,}")
    print(f"  Below-median gap (<={long_median_gap:.2f}%): {len(longs_below):,}")

    print(f"\n{'':>30} {'Above-Med Gap':>18} {'Below-Med Gap':>18} {'All':>18}")
    print("-" * 90)
    for label, a, b, c in [
        ("N", len(longs_above), len(longs_below), len(long_pool)),
        ("Mean Gap %", longs_above["gap_move_pct"].mean(), longs_below["gap_move_pct"].mean(), long_pool["gap_move_pct"].mean()),
        ("Median Gap %", longs_above["gap_move_pct"].median(), longs_below["gap_move_pct"].median(), long_pool["gap_move_pct"].median()),
        ("Mean Day-0 %", longs_above["realized_1d_move_pct"].mean(), longs_below["realized_1d_move_pct"].mean(), long_pool["realized_1d_move_pct"].mean()),
        ("Median Day-0 %", longs_above["realized_1d_move_pct"].median(), longs_below["realized_1d_move_pct"].median(), long_pool["realized_1d_move_pct"].median()),
        ("Mean Intraday %", longs_above["intraday_move"].mean(), longs_below["intraday_move"].mean(), long_pool["intraday_move"].mean()),
        ("Median Intraday %", longs_above["intraday_move"].median(), longs_below["intraday_move"].median(), long_pool["intraday_move"].median()),
        ("Continuation % (Cl>Op)", (longs_above["intraday_move"] > 0).mean() * 100, (longs_below["intraday_move"] > 0).mean() * 100, (long_pool["intraday_move"] > 0).mean() * 100),
        ("Day-0 P10", longs_above["realized_1d_move_pct"].quantile(0.10), longs_below["realized_1d_move_pct"].quantile(0.10), long_pool["realized_1d_move_pct"].quantile(0.10)),
        ("Day-0 P25", longs_above["realized_1d_move_pct"].quantile(0.25), longs_below["realized_1d_move_pct"].quantile(0.25), long_pool["realized_1d_move_pct"].quantile(0.25)),
        ("Day-0 P75", longs_above["realized_1d_move_pct"].quantile(0.75), longs_below["realized_1d_move_pct"].quantile(0.75), long_pool["realized_1d_move_pct"].quantile(0.75)),
        ("Day-0 P90", longs_above["realized_1d_move_pct"].quantile(0.90), longs_below["realized_1d_move_pct"].quantile(0.90), long_pool["realized_1d_move_pct"].quantile(0.90)),
    ]:
        if label == "N":
            print(f"  {label:>28} {a:>18,} {b:>18,} {c:>18,}")
        else:
            print(f"  {label:>28} {a:>18.2f} {b:>18.2f} {c:>18.2f}")

    print(f"\n\n{'=' * 90}")
    print("SHORTS: EPS Surprise < -50%, Gap < 0")
    print("=" * 90)
    print(f"  Pool: {len(short_pool):,} events, median gap: {short_median_gap:.2f}%")
    print(f"  Below-median gap (<{short_median_gap:.2f}%): {len(shorts_below):,}")
    print(f"  Above-median gap (>={short_median_gap:.2f}%): {len(shorts_above):,}")

    print(f"\n{'':>30} {'Below-Med Gap':>18} {'Above-Med Gap':>18} {'All':>18}")
    print("-" * 90)
    for label, a, b, c in [
        ("N", len(shorts_below), len(shorts_above), len(short_pool)),
        ("Mean Gap %", shorts_below["gap_move_pct"].mean(), shorts_above["gap_move_pct"].mean(), short_pool["gap_move_pct"].mean()),
        ("Median Gap %", shorts_below["gap_move_pct"].median(), shorts_above["gap_move_pct"].median(), short_pool["gap_move_pct"].median()),
        ("Mean Day-0 %", shorts_below["realized_1d_move_pct"].mean(), shorts_above["realized_1d_move_pct"].mean(), short_pool["realized_1d_move_pct"].mean()),
        ("Median Day-0 %", shorts_below["realized_1d_move_pct"].median(), shorts_above["realized_1d_move_pct"].median(), short_pool["realized_1d_move_pct"].median()),
        ("Mean Intraday %", shorts_below["intraday_move"].mean(), shorts_above["intraday_move"].mean(), short_pool["intraday_move"].mean()),
        ("Median Intraday %", shorts_below["intraday_move"].median(), shorts_above["intraday_move"].median(), short_pool["intraday_move"].median()),
        ("Continuation % (Cl<Op)", (shorts_below["intraday_move"] < 0).mean() * 100, (shorts_above["intraday_move"] < 0).mean() * 100, (short_pool["intraday_move"] < 0).mean() * 100),
        ("Day-0 P10", shorts_below["realized_1d_move_pct"].quantile(0.10), shorts_above["realized_1d_move_pct"].quantile(0.10), short_pool["realized_1d_move_pct"].quantile(0.10)),
        ("Day-0 P25", shorts_below["realized_1d_move_pct"].quantile(0.25), shorts_above["realized_1d_move_pct"].quantile(0.25), short_pool["realized_1d_move_pct"].quantile(0.25)),
        ("Day-0 P75", shorts_below["realized_1d_move_pct"].quantile(0.75), shorts_above["realized_1d_move_pct"].quantile(0.75), short_pool["realized_1d_move_pct"].quantile(0.75)),
        ("Day-0 P90", shorts_below["realized_1d_move_pct"].quantile(0.90), shorts_above["realized_1d_move_pct"].quantile(0.90), short_pool["realized_1d_move_pct"].quantile(0.90)),
    ]:
        if label == "N":
            print(f"  {label:>28} {a:>18,} {b:>18,} {c:>18,}")
        else:
            print(f"  {label:>28} {a:>18.2f} {b:>18.2f} {c:>18.2f}")

    # ---- Further breakdown by gap size within filtered set ----
    print(f"\n\n{'=' * 90}")
    print("LONGS ABOVE-MEDIAN: Breakdown by gap size")
    print("=" * 90)
    long_gap_bins = [0, 3, 5, 7, 10, 15, 20, 200]
    long_gap_labels = ["0-3", "3-5", "5-7", "7-10", "10-15", "15-20", ">20"]
    longs_above = longs_above.copy()
    longs_above["gap_bin"] = pd.cut(longs_above["gap_move_pct"], bins=long_gap_bins, labels=long_gap_labels)

    print(f"{'Gap Bin':<10} {'N':>7} {'MnGap':>7} {'MnD0':>7} {'MdD0':>7} {'MnIntra':>8} {'MdIntra':>8} {'Cont%':>7} {'D0/Gap':>7}")
    print("-" * 75)
    for label in long_gap_labels:
        g = longs_above[longs_above["gap_bin"] == label]
        if len(g) == 0:
            continue
        ratio = g["realized_1d_move_pct"].mean() / g["gap_move_pct"].mean() * 100
        cont = (g["intraday_move"] > 0).mean() * 100
        print(f"{label:<10} {len(g):>7,} {g['gap_move_pct'].mean():>7.2f} "
              f"{g['realized_1d_move_pct'].mean():>7.2f} {g['realized_1d_move_pct'].median():>7.2f} "
              f"{g['intraday_move'].mean():>8.2f} {g['intraday_move'].median():>8.2f} "
              f"{cont:>6.1f}% {ratio:>6.0f}%")

    print(f"\n{'=' * 90}")
    print("SHORTS BELOW-MEDIAN: Breakdown by gap size")
    print("=" * 90)
    short_gap_bins = [-200, -20, -15, -10, -7, -5, -3, 0]
    short_gap_labels = ["<-20", "-20/-15", "-15/-10", "-10/-7", "-7/-5", "-5/-3", "-3/0"]
    shorts_below = shorts_below.copy()
    shorts_below["gap_bin"] = pd.cut(shorts_below["gap_move_pct"], bins=short_gap_bins, labels=short_gap_labels)

    print(f"{'Gap Bin':<10} {'N':>7} {'MnGap':>7} {'MnD0':>7} {'MdD0':>7} {'MnIntra':>8} {'MdIntra':>8} {'Cont%':>7} {'D0/Gap':>7}")
    print("-" * 75)
    for label in short_gap_labels:
        g = shorts_below[shorts_below["gap_bin"] == label]
        if len(g) == 0:
            continue
        ratio = g["realized_1d_move_pct"].mean() / g["gap_move_pct"].mean() * 100
        cont = (g["intraday_move"] < 0).mean() * 100
        print(f"{label:<10} {len(g):>7,} {g['gap_move_pct'].mean():>7.2f} "
              f"{g['realized_1d_move_pct'].mean():>7.2f} {g['realized_1d_move_pct'].median():>7.2f} "
              f"{g['intraday_move'].mean():>8.2f} {g['intraday_move'].median():>8.2f} "
              f"{cont:>6.1f}% {ratio:>6.0f}%")

    return long_pool, longs_above, longs_below, short_pool, shorts_below, shorts_above, long_median_gap, short_median_gap


def plot_results(long_pool, longs_above, longs_below,
                 short_pool, shorts_below, shorts_above,
                 long_median_gap, short_median_gap):

    fig, axes = plt.subplots(2, 4, figsize=(24, 12))

    # ---- Row 1: LONGS ----
    # 1a: Histogram of day-0 returns: above vs below median gap
    ax = axes[0, 0]
    bins = np.arange(-30, 50, 1)
    ax.hist(longs_below["realized_1d_move_pct"], bins=bins, alpha=0.5, color="gray",
            label=f"Gap <= {long_median_gap:.1f}% (n={len(longs_below):,})", edgecolor="gray", density=True)
    ax.hist(longs_above["realized_1d_move_pct"], bins=bins, alpha=0.6, color="green",
            label=f"Gap > {long_median_gap:.1f}% (n={len(longs_above):,})", edgecolor="darkgreen", density=True)
    ax.set_xlabel("Day-0 Return (%)")
    ax.set_ylabel("Density")
    ax.set_title(f"LONGS: Day-0 Return Distribution\n(EPS > 50%)")
    ax.legend(fontsize=7)
    ax.axvline(0, color="black", linewidth=0.8)

    # 1b: Intraday move histogram
    ax = axes[0, 1]
    bins_intra = np.arange(-20, 20, 0.5)
    ax.hist(longs_below["intraday_move"], bins=bins_intra, alpha=0.5, color="gray",
            label=f"Below-med gap", density=True)
    ax.hist(longs_above["intraday_move"], bins=bins_intra, alpha=0.6, color="green",
            label=f"Above-med gap", density=True)
    ax.set_xlabel("Intraday Move (%) [Day0 - Gap]")
    ax.set_ylabel("Density")
    ax.set_title("LONGS: Intraday Move Distribution")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.axvline(longs_above["intraday_move"].mean(), color="darkgreen", linewidth=2, linestyle="--",
               label=f"Above mean: {longs_above['intraday_move'].mean():.2f}%")
    ax.axvline(longs_below["intraday_move"].mean(), color="dimgray", linewidth=2, linestyle="--",
               label=f"Below mean: {longs_below['intraday_move'].mean():.2f}%")
    ax.legend(fontsize=7)

    # 1c: Scatter gap vs day0 for above-median
    ax = axes[0, 2]
    ax.scatter(longs_above["gap_move_pct"], longs_above["realized_1d_move_pct"],
               alpha=0.15, s=8, color="green", label="Above-med")
    ax.scatter(longs_below["gap_move_pct"], longs_below["realized_1d_move_pct"],
               alpha=0.10, s=8, color="gray", label="Below-med")
    lims = [0, 60]
    ax.plot(lims, lims, "r--", linewidth=1, label="Gap = Day0")
    ax.set_xlabel("Gap (%)")
    ax.set_ylabel("Day-0 Return (%)")
    ax.set_title("LONGS: Gap vs Day-0")
    ax.legend(fontsize=7)
    ax.set_xlim(0, 50)
    ax.set_ylim(-20, 70)

    # 1d: Bar chart summary
    ax = axes[0, 3]
    categories = ["Mean\nDay-0", "Median\nDay-0", "Mean\nIntraday", "Cont\nRate %"]
    above_vals = [longs_above["realized_1d_move_pct"].mean(),
                  longs_above["realized_1d_move_pct"].median(),
                  longs_above["intraday_move"].mean(),
                  (longs_above["intraday_move"] > 0).mean() * 100]
    below_vals = [longs_below["realized_1d_move_pct"].mean(),
                  longs_below["realized_1d_move_pct"].median(),
                  longs_below["intraday_move"].mean(),
                  (longs_below["intraday_move"] > 0).mean() * 100]
    all_vals = [long_pool["realized_1d_move_pct"].mean(),
                long_pool["realized_1d_move_pct"].median(),
                long_pool["intraday_move"].mean(),
                (long_pool["intraday_move"] > 0).mean() * 100]
    x = np.arange(len(categories))
    w = 0.25
    ax.bar(x - w, above_vals, w, color="green", alpha=0.8, label=f"Above-med (n={len(longs_above):,})")
    ax.bar(x, below_vals, w, color="gray", alpha=0.7, label=f"Below-med (n={len(longs_below):,})")
    ax.bar(x + w, all_vals, w, color="lightblue", alpha=0.7, label=f"All EPS>50% (n={len(long_pool):,})")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=8)
    ax.set_title("LONGS: Summary Comparison")
    ax.legend(fontsize=7)
    for i in range(len(categories)):
        for j, (v, offset) in enumerate(zip([above_vals[i], below_vals[i], all_vals[i]], [-w, 0, w])):
            ax.text(i + offset, v + 0.3, f"{v:.1f}", ha="center", fontsize=7)

    # ---- Row 2: SHORTS ----
    ax = axes[1, 0]
    bins = np.arange(-50, 30, 1)
    ax.hist(shorts_above["realized_1d_move_pct"], bins=bins, alpha=0.5, color="gray",
            label=f"Gap >= {short_median_gap:.1f}% (n={len(shorts_above):,})", edgecolor="gray", density=True)
    ax.hist(shorts_below["realized_1d_move_pct"], bins=bins, alpha=0.6, color="red",
            label=f"Gap < {short_median_gap:.1f}% (n={len(shorts_below):,})", edgecolor="darkred", density=True)
    ax.set_xlabel("Day-0 Return (%)")
    ax.set_ylabel("Density")
    ax.set_title(f"SHORTS: Day-0 Return Distribution\n(EPS < -50%)")
    ax.legend(fontsize=7)
    ax.axvline(0, color="black", linewidth=0.8)

    ax = axes[1, 1]
    ax.hist(shorts_above["intraday_move"], bins=bins_intra, alpha=0.5, color="gray",
            label=f"Above-med gap", density=True)
    ax.hist(shorts_below["intraday_move"], bins=bins_intra, alpha=0.6, color="red",
            label=f"Below-med gap", density=True)
    ax.set_xlabel("Intraday Move (%) [Day0 - Gap]")
    ax.set_ylabel("Density")
    ax.set_title("SHORTS: Intraday Move Distribution")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.axvline(shorts_below["intraday_move"].mean(), color="darkred", linewidth=2, linestyle="--",
               label=f"Below mean: {shorts_below['intraday_move'].mean():.2f}%")
    ax.axvline(shorts_above["intraday_move"].mean(), color="dimgray", linewidth=2, linestyle="--",
               label=f"Above mean: {shorts_above['intraday_move'].mean():.2f}%")
    ax.legend(fontsize=7)

    ax = axes[1, 2]
    ax.scatter(shorts_below["gap_move_pct"], shorts_below["realized_1d_move_pct"],
               alpha=0.15, s=8, color="red", label="Below-med")
    ax.scatter(shorts_above["gap_move_pct"], shorts_above["realized_1d_move_pct"],
               alpha=0.10, s=8, color="gray", label="Above-med")
    lims = [-60, 0]
    ax.plot(lims, lims, "r--", linewidth=1, label="Gap = Day0")
    ax.set_xlabel("Gap (%)")
    ax.set_ylabel("Day-0 Return (%)")
    ax.set_title("SHORTS: Gap vs Day-0")
    ax.legend(fontsize=7)
    ax.set_xlim(-50, 0)
    ax.set_ylim(-70, 20)

    ax = axes[1, 3]
    categories = ["Mean\nDay-0", "Median\nDay-0", "Mean\nIntraday", "Cont\nRate %"]
    below_vals_s = [shorts_below["realized_1d_move_pct"].mean(),
                    shorts_below["realized_1d_move_pct"].median(),
                    shorts_below["intraday_move"].mean(),
                    (shorts_below["intraday_move"] < 0).mean() * 100]
    above_vals_s = [shorts_above["realized_1d_move_pct"].mean(),
                    shorts_above["realized_1d_move_pct"].median(),
                    shorts_above["intraday_move"].mean(),
                    (shorts_above["intraday_move"] < 0).mean() * 100]
    all_vals_s = [short_pool["realized_1d_move_pct"].mean(),
                  short_pool["realized_1d_move_pct"].median(),
                  short_pool["intraday_move"].mean(),
                  (short_pool["intraday_move"] < 0).mean() * 100]
    ax.bar(x - w, below_vals_s, w, color="red", alpha=0.8, label=f"Below-med (n={len(shorts_below):,})")
    ax.bar(x, above_vals_s, w, color="gray", alpha=0.7, label=f"Above-med (n={len(shorts_above):,})")
    ax.bar(x + w, all_vals_s, w, color="lightblue", alpha=0.7, label=f"All EPS<-50% (n={len(short_pool):,})")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=8)
    ax.set_title("SHORTS: Summary Comparison")
    ax.legend(fontsize=7)
    for i in range(len(categories)):
        for j, (v, offset) in enumerate(zip([below_vals_s[i], above_vals_s[i], all_vals_s[i]], [-w, 0, w])):
            ax.text(i + offset, v - 0.5 if v < 0 else v + 0.3, f"{v:.1f}", ha="center", fontsize=7)

    plt.suptitle("Day-0 Returns: EPS Surprise >50% / <-50% with Above/Below Median Gap",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "eps50_abovemedian_gap_day0.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    df = load_data()
    results = analyze_filtered(df)
    plot_results(*results)
    print("\nDone.")

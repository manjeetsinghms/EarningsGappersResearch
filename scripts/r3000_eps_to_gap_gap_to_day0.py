"""
Russell 3000: Two Prediction Questions
========================================
1) Given EPS surprise bucket, what gap should we expect?
   - Distribution per bucket (box/violin), median, percentiles, win rates
2) Given gap bucket, what day-0 return should we expect? (longs vs shorts)
   - Longs = gap up, Shorts = gap down
   - Intraday continuation vs fade rates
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
    df = df.dropna(subset=["gap_move_pct", "realized_1d_move_pct"])
    print(f"Loaded: {len(df):,} events with valid gap & day-0 data")
    return df


# =========================================================================
# PART 1: EPS Surprise -> Gap prediction
# =========================================================================

def eps_to_gap_analysis(df):
    sub = df.dropna(subset=["eps_surprise_pct"])
    sub = sub[sub["eps_surprise_pct"].between(-200, 200)].copy()
    print(f"\nPart 1: {len(sub):,} events with valid EPS surprise")

    eps_bins = [-200, -50, -20, -10, -5, -2, 0, 2, 5, 10, 20, 50, 200]
    eps_labels = ["<-50", "-50/-20", "-20/-10", "-10/-5", "-5/-2", "-2/0",
                  "0/2", "2/5", "5/10", "10/20", "20/50", ">50"]
    sub["eps_bin"] = pd.cut(sub["eps_surprise_pct"], bins=eps_bins, labels=eps_labels)

    # --- Stats table ---
    print("\n" + "=" * 100)
    print("EPS SURPRISE BUCKET -> GAP PREDICTION")
    print("=" * 100)
    print(f"{'EPS Surprise':<12} {'N':>7} {'Mean':>7} {'Med':>7} {'P25':>7} {'P75':>7} "
          f"{'P10':>7} {'P90':>7} {'Std':>7} {'%Gap>0':>7}")
    print("-" * 100)

    stats_rows = []
    for label in eps_labels:
        g = sub[sub["eps_bin"] == label]["gap_move_pct"]
        if len(g) == 0:
            continue
        row = {
            "label": label, "n": len(g),
            "mean": g.mean(), "median": g.median(),
            "p25": g.quantile(0.25), "p75": g.quantile(0.75),
            "p10": g.quantile(0.10), "p90": g.quantile(0.90),
            "std": g.std(), "pct_pos": (g > 0).mean() * 100,
        }
        stats_rows.append(row)
        print(f"{label:<12} {row['n']:>7,} {row['mean']:>7.2f} {row['median']:>7.2f} "
              f"{row['p25']:>7.2f} {row['p75']:>7.2f} {row['p10']:>7.2f} {row['p90']:>7.2f} "
              f"{row['std']:>7.2f} {row['pct_pos']:>6.1f}%")

    stats_df = pd.DataFrame(stats_rows)

    # --- Plot 1: Box plot of gap by EPS bucket ---
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    ax = axes[0, 0]
    box_data = [sub[sub["eps_bin"] == l]["gap_move_pct"].values for l in eps_labels]
    bp = ax.boxplot(box_data, labels=eps_labels, patch_artist=True, showfliers=False,
                    whis=[10, 90], medianprops=dict(color="black", linewidth=2))
    colors_box = plt.cm.RdYlGn(np.linspace(0.1, 0.9, len(eps_labels)))
    for patch, color in zip(bp["boxes"], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xticklabels(eps_labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Gap Move (%)")
    ax.set_title("Gap Distribution by EPS Surprise Bucket\n(box=25-75th, whiskers=10-90th)")
    ax.axhline(0, color="black", linewidth=0.8)

    # --- Plot 2: Mean + median gap by bucket ---
    ax = axes[0, 1]
    x = range(len(stats_df))
    ax.bar([i - 0.15 for i in x], stats_df["mean"], width=0.3, color="steelblue",
           alpha=0.8, label="Mean", edgecolor="black")
    ax.bar([i + 0.15 for i in x], stats_df["median"], width=0.3, color="darkorange",
           alpha=0.8, label="Median", edgecolor="black")
    ax.set_xticks(list(x))
    ax.set_xticklabels(stats_df["label"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Gap Move (%)")
    ax.set_title("Mean vs Median Gap by EPS Surprise Bucket")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
    for i, row in stats_df.iterrows():
        ax.text(i, max(row["mean"], row["median"]) + 0.2,
                f'n={row["n"]:,}', ha="center", fontsize=6)

    # --- Plot 3: P10 / P25 / Median / P75 / P90 fan chart ---
    ax = axes[1, 0]
    x = range(len(stats_df))
    ax.fill_between(x, stats_df["p10"], stats_df["p90"], alpha=0.15, color="blue", label="10-90th")
    ax.fill_between(x, stats_df["p25"], stats_df["p75"], alpha=0.3, color="blue", label="25-75th")
    ax.plot(x, stats_df["median"], "o-", color="red", linewidth=2, markersize=5, label="Median")
    ax.plot(x, stats_df["mean"], "s--", color="black", linewidth=1.5, markersize=4, label="Mean")
    ax.set_xticks(list(x))
    ax.set_xticklabels(stats_df["label"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Gap Move (%)")
    ax.set_title("Gap Percentile Fan by EPS Surprise Bucket")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.legend(fontsize=8)

    # --- Plot 4: % positive gap by bucket ---
    ax = axes[1, 1]
    colors_pct = ["darkred" if p < 50 else "darkgreen" for p in stats_df["pct_pos"]]
    ax.bar(x, stats_df["pct_pos"], color=colors_pct, alpha=0.7, edgecolor="black")
    ax.axhline(50, color="black", linewidth=1, linestyle="--", label="50%")
    ax.set_xticks(list(x))
    ax.set_xticklabels(stats_df["label"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("% of Gaps that are Positive")
    ax.set_title("Probability of Positive Gap by EPS Surprise Bucket")
    ax.set_ylim(0, 100)
    ax.legend()
    for i, row in stats_df.iterrows():
        ax.text(i, row["pct_pos"] + 1.5, f'{row["pct_pos"]:.1f}%', ha="center", fontsize=7)

    plt.suptitle("Part 1: EPS Surprise -> Gap Prediction", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "eps_surprise_to_gap.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\nSaved: {out}")


# =========================================================================
# PART 2: Gap -> Day-0 return prediction (longs vs shorts)
# =========================================================================

def gap_to_day0_analysis(df):
    df = df.copy()
    print(f"\nPart 2: {len(df):,} events")

    # Longs = positive gap, Shorts = negative gap
    longs = df[df["gap_move_pct"] > 0].copy()
    shorts = df[df["gap_move_pct"] < 0].copy()
    print(f"  Longs (gap > 0): {len(longs):,}")
    print(f"  Shorts (gap < 0): {len(shorts):,}")

    # Day-0 return relative to gap direction:
    # For longs: continuation = day0 > gap (kept going), fade = day0 < gap
    # More useful: intraday move = day0 - gap (how much did it move AFTER the open)
    # But realized_1d_move_pct is close-to-close, so intraday contribution = realized - gap
    longs["intraday_move"] = longs["realized_1d_move_pct"] - longs["gap_move_pct"]
    shorts["intraday_move"] = shorts["realized_1d_move_pct"] - shorts["gap_move_pct"]

    # Longs: winner if day0 close > open (intraday_move > 0 means continuation)
    longs["continuation"] = longs["intraday_move"] > 0
    # Shorts: winner if day0 close < open (intraday_move < 0 means continuation)
    shorts["continuation"] = shorts["intraday_move"] < 0

    # Gap bins
    long_bins = [0, 1, 2, 3, 5, 7, 10, 15, 20, 100]
    long_labels = ["0-1", "1-2", "2-3", "3-5", "5-7", "7-10", "10-15", "15-20", ">20"]
    short_bins = [-100, -20, -15, -10, -7, -5, -3, -2, -1, 0]
    short_labels = ["<-20", "-20/-15", "-15/-10", "-10/-7", "-7/-5", "-5/-3", "-3/-2", "-2/-1", "-1/0"]

    longs["gap_bin"] = pd.cut(longs["gap_move_pct"], bins=long_bins, labels=long_labels)
    shorts["gap_bin"] = pd.cut(shorts["gap_move_pct"], bins=short_bins, labels=short_labels)

    # --- Stats tables ---
    for side_name, side_df, side_labels in [("LONGS", longs, long_labels), ("SHORTS", shorts, short_labels)]:
        print(f"\n{'=' * 120}")
        print(f"GAP BUCKET -> DAY-0 RETURN: {side_name}")
        print(f"{'=' * 120}")
        print(f"{'Gap Bucket':<12} {'N':>7} {'MeanGap':>8} {'MeanD0':>8} {'MedD0':>8} "
              f"{'MeanIntra':>9} {'MedIntra':>9} {'Cont%':>7} {'P25D0':>7} {'P75D0':>7} "
              f"{'P10D0':>7} {'P90D0':>7}")
        print("-" * 120)

        for label in side_labels:
            g = side_df[side_df["gap_bin"] == label]
            if len(g) == 0:
                continue
            d0 = g["realized_1d_move_pct"]
            intra = g["intraday_move"]
            cont_rate = g["continuation"].mean() * 100
            print(f"{label:<12} {len(g):>7,} {g['gap_move_pct'].mean():>8.2f} "
                  f"{d0.mean():>8.2f} {d0.median():>8.2f} "
                  f"{intra.mean():>9.2f} {intra.median():>9.2f} "
                  f"{cont_rate:>6.1f}% {d0.quantile(0.25):>7.2f} {d0.quantile(0.75):>7.2f} "
                  f"{d0.quantile(0.10):>7.2f} {d0.quantile(0.90):>7.2f}")

    # ---- PLOTS ----
    fig, axes = plt.subplots(2, 3, figsize=(21, 13))

    # Helper to compute stats per bin
    def bin_stats(side_df, labels_list):
        rows = []
        for label in labels_list:
            g = side_df[side_df["gap_bin"] == label]
            if len(g) == 0:
                continue
            rows.append({
                "label": label, "n": len(g),
                "mean_gap": g["gap_move_pct"].mean(),
                "mean_d0": g["realized_1d_move_pct"].mean(),
                "median_d0": g["realized_1d_move_pct"].median(),
                "mean_intra": g["intraday_move"].mean(),
                "median_intra": g["intraday_move"].median(),
                "cont_rate": g["continuation"].mean() * 100,
                "p10": g["realized_1d_move_pct"].quantile(0.10),
                "p25": g["realized_1d_move_pct"].quantile(0.25),
                "p75": g["realized_1d_move_pct"].quantile(0.75),
                "p90": g["realized_1d_move_pct"].quantile(0.90),
                "p10_intra": g["intraday_move"].quantile(0.10),
                "p25_intra": g["intraday_move"].quantile(0.25),
                "p75_intra": g["intraday_move"].quantile(0.75),
                "p90_intra": g["intraday_move"].quantile(0.90),
            })
        return pd.DataFrame(rows)

    long_stats = bin_stats(longs, long_labels)
    short_stats = bin_stats(shorts, short_labels)

    # Row 1: LONGS
    # 1a: Mean day-0 return vs mean gap (how much return do you keep?)
    ax = axes[0, 0]
    x = range(len(long_stats))
    ax.bar([i - 0.15 for i in x], long_stats["mean_gap"], width=0.3, color="lightgreen",
           alpha=0.8, label="Mean Gap", edgecolor="black")
    ax.bar([i + 0.15 for i in x], long_stats["mean_d0"], width=0.3, color="darkgreen",
           alpha=0.8, label="Mean Day-0 Return", edgecolor="black")
    ax.set_xticks(list(x))
    ax.set_xticklabels(long_stats["label"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("%")
    ax.set_title("LONGS: Gap vs Day-0 Return")
    ax.legend(fontsize=8)
    for i, row in long_stats.iterrows():
        ratio = row["mean_d0"] / row["mean_gap"] * 100 if row["mean_gap"] != 0 else 0
        ax.text(i, max(row["mean_gap"], row["mean_d0"]) + 0.3,
                f'{ratio:.0f}%', ha="center", fontsize=7, color="navy")
    ax.text(0.02, 0.95, "Labels = Day0/Gap ratio", transform=ax.transAxes,
            fontsize=7, color="navy", verticalalignment="top")

    # 1b: Mean intraday move (continuation/fade) with fan
    ax = axes[0, 1]
    ax.fill_between(x, long_stats["p10_intra"], long_stats["p90_intra"],
                    alpha=0.15, color="green", label="10-90th")
    ax.fill_between(x, long_stats["p25_intra"], long_stats["p75_intra"],
                    alpha=0.3, color="green", label="25-75th")
    ax.plot(x, long_stats["mean_intra"], "s-", color="black", linewidth=2, markersize=5, label="Mean")
    ax.plot(x, long_stats["median_intra"], "o--", color="red", linewidth=1.5, markersize=4, label="Median")
    ax.set_xticks(list(x))
    ax.set_xticklabels(long_stats["label"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Intraday Move (%) [Day0 - Gap]")
    ax.set_title("LONGS: Intraday Move After Open\n(>0 = continuation, <0 = fade)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(fontsize=7)

    # 1c: Continuation rate
    ax = axes[0, 2]
    colors_c = ["darkgreen" if c > 50 else "darkred" for c in long_stats["cont_rate"]]
    ax.bar(x, long_stats["cont_rate"], color=colors_c, alpha=0.7, edgecolor="black")
    ax.axhline(50, color="black", linewidth=1, linestyle="--")
    ax.set_xticks(list(x))
    ax.set_xticklabels(long_stats["label"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Continuation Rate (%)")
    ax.set_title("LONGS: % Day-0 Close > Open\n(continuation vs fade)")
    ax.set_ylim(0, 100)
    for i, row in long_stats.iterrows():
        ax.text(i, row["cont_rate"] + 1.5, f'{row["cont_rate"]:.1f}%\nn={row["n"]:,}',
                ha="center", fontsize=6)

    # Row 2: SHORTS
    ax = axes[1, 0]
    x = range(len(short_stats))
    ax.bar([i - 0.15 for i in x], short_stats["mean_gap"], width=0.3, color="lightsalmon",
           alpha=0.8, label="Mean Gap", edgecolor="black")
    ax.bar([i + 0.15 for i in x], short_stats["mean_d0"], width=0.3, color="darkred",
           alpha=0.8, label="Mean Day-0 Return", edgecolor="black")
    ax.set_xticks(list(x))
    ax.set_xticklabels(short_stats["label"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("%")
    ax.set_title("SHORTS: Gap vs Day-0 Return")
    ax.legend(fontsize=8)
    for i, row in short_stats.iterrows():
        ratio = row["mean_d0"] / row["mean_gap"] * 100 if row["mean_gap"] != 0 else 0
        ax.text(i, min(row["mean_gap"], row["mean_d0"]) - 0.5,
                f'{ratio:.0f}%', ha="center", fontsize=7, color="navy")
    ax.text(0.02, 0.05, "Labels = Day0/Gap ratio", transform=ax.transAxes,
            fontsize=7, color="navy")

    ax = axes[1, 1]
    ax.fill_between(x, short_stats["p10_intra"], short_stats["p90_intra"],
                    alpha=0.15, color="red", label="10-90th")
    ax.fill_between(x, short_stats["p25_intra"], short_stats["p75_intra"],
                    alpha=0.3, color="red", label="25-75th")
    ax.plot(x, short_stats["mean_intra"], "s-", color="black", linewidth=2, markersize=5, label="Mean")
    ax.plot(x, short_stats["median_intra"], "o--", color="blue", linewidth=1.5, markersize=4, label="Median")
    ax.set_xticks(list(x))
    ax.set_xticklabels(short_stats["label"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Intraday Move (%) [Day0 - Gap]")
    ax.set_title("SHORTS: Intraday Move After Open\n(<0 = continuation, >0 = fade/bounce)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(fontsize=7)

    ax = axes[1, 2]
    # For shorts, continuation = close < open
    colors_c = ["darkred" if c > 50 else "darkgreen" for c in short_stats["cont_rate"]]
    ax.bar(x, short_stats["cont_rate"], color=colors_c, alpha=0.7, edgecolor="black")
    ax.axhline(50, color="black", linewidth=1, linestyle="--")
    ax.set_xticks(list(x))
    ax.set_xticklabels(short_stats["label"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Continuation Rate (%)")
    ax.set_title("SHORTS: % Day-0 Close < Open\n(continuation vs bounce)")
    ax.set_ylim(0, 100)
    for i, row in short_stats.iterrows():
        ax.text(i, row["cont_rate"] + 1.5, f'{row["cont_rate"]:.1f}%\nn={row["n"]:,}',
                ha="center", fontsize=6)

    plt.suptitle("Part 2: Gap Bucket -> Day-0 Return Prediction (Longs vs Shorts)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "gap_to_day0_longs_vs_shorts.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\nSaved: {out}")

    # ---- AM vs PM breakdown for longs and shorts ----
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    for row_idx, (side_name, side_df, bins_list, labels_list) in enumerate([
        ("LONGS", longs, long_bins, long_labels),
        ("SHORTS", shorts, short_bins, short_labels),
    ]):
        for col_idx, ampm in enumerate(["AM", "PM"]):
            ax = axes[row_idx, col_idx]
            sub = side_df[side_df["ampm"] == ampm]
            st = bin_stats(sub, labels_list)
            if len(st) == 0:
                continue
            x = range(len(st))

            # Intraday move fan + continuation rate as text
            ax.fill_between(x, st["p25_intra"], st["p75_intra"], alpha=0.3,
                            color="green" if side_name == "LONGS" else "red", label="25-75th")
            ax.plot(x, st["mean_intra"], "s-", color="black", linewidth=2, markersize=5, label="Mean")
            ax.plot(x, st["median_intra"], "o--", color="blue" if side_name == "SHORTS" else "red",
                    linewidth=1.5, markersize=4, label="Median")
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xticks(list(x))
            ax.set_xticklabels(st["label"], rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("Intraday Move (%)")
            ax.set_title(f"{side_name} - {ampm} (n={len(sub):,})")
            ax.legend(fontsize=7)
            for i, r in st.iterrows():
                ax.text(i, st["p75_intra"].max() * 0.9,
                        f'C:{r["cont_rate"]:.0f}%', ha="center", fontsize=7, color="navy")

    plt.suptitle("Intraday Move After Open: AM vs PM (Longs & Shorts)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "gap_to_day0_ampm_split.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    df = load_data()
    eps_to_gap_analysis(df)
    gap_to_day0_analysis(df)
    print("\nDone — all plots saved to:", OUTPUT_DIR)

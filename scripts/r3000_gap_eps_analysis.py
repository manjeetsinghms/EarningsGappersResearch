"""
Russell 3000 Earnings Gap & EPS Analysis
=========================================
1) Histogram of gap distributions (positive vs negative)
2) Gaps vs Day-0 returns (AM/PM aware)
3) Gaps vs EPS beat/miss %
4) Day-0 returns vs EPS beat/miss %
"""

import os
import sys
import io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fix Windows console encoding
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(PROJECT_DIR, "data", "russell3000_earnings_10yr.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    df = pd.read_csv(DATA_CSV)
    print(f"Loaded {len(df):,} earnings events")

    # Parse release_time to determine AM vs PM
    # AM = before 12:00 (pre-market), PM = 12:00 or later (after-hours)
    def classify_ampm(t):
        try:
            parts = str(t).split(":")
            hour = int(parts[0])
            return "AM" if hour < 12 else "PM"
        except Exception:
            return np.nan

    df["ampm"] = df["release_time"].apply(classify_ampm)

    # For PM earnings, the gap is overnight so day-0 return = realized_1d_move_pct
    # For AM earnings, the gap happens pre-market same day, day-0 return = realized_1d_move_pct
    # In both cases realized_1d_move_pct already represents the reaction-day return,
    # but the "gap" (gap_move_pct) means:
    #   PM: close-to-next-open gap
    #   AM: prev-close-to-open gap (same day)
    # The day-0 return is the full reaction day move which is realized_1d_move_pct.

    # EPS beat/miss %
    df["eps_surprise_pct"] = np.where(
        df["consensus_eps"].abs() > 0.001,
        (df["actual_eps"] - df["consensus_eps"]) / df["consensus_eps"].abs() * 100,
        np.nan,
    )

    # Drop rows with missing key columns
    df = df.dropna(subset=["gap_move_pct", "realized_1d_move_pct"])
    print(f"Events with valid gap & day-0 data: {len(df):,}")
    return df


def plot_gap_histogram(df):
    """1) Histogram of gap distributions — positive and negative overlaid."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    pos = df[df["gap_move_pct"] > 0]["gap_move_pct"]
    neg = df[df["gap_move_pct"] < 0]["gap_move_pct"]

    # Combined histogram
    ax = axes[0]
    bins = np.arange(-30, 31, 1)
    ax.hist(neg, bins=bins, color="red", alpha=0.6, label=f"Gap Down (n={len(neg):,})", edgecolor="darkred")
    ax.hist(pos, bins=bins, color="green", alpha=0.6, label=f"Gap Up (n={len(pos):,})", edgecolor="darkgreen")
    ax.set_xlabel("Gap Move (%)")
    ax.set_ylabel("Count")
    ax.set_title("Earnings Gap Distribution (Russell 3000)")
    ax.legend()
    ax.axvline(0, color="black", linewidth=0.8)

    # Summary stats
    ax = axes[1]
    ax.axis("off")
    stats_text = (
        f"Total Events: {len(df):,}\n"
        f"\nPositive Gaps: {len(pos):,} ({len(pos)/len(df)*100:.1f}%)\n"
        f"  Mean: +{pos.mean():.2f}%\n"
        f"  Median: +{pos.median():.2f}%\n"
        f"  Std: {pos.std():.2f}%\n"
        f"\nNegative Gaps: {len(neg):,} ({len(neg)/len(df)*100:.1f}%)\n"
        f"  Mean: {neg.mean():.2f}%\n"
        f"  Median: {neg.median():.2f}%\n"
        f"  Std: {neg.std():.2f}%\n"
        f"\nAll Gaps:\n"
        f"  Mean: {df['gap_move_pct'].mean():.2f}%\n"
        f"  Median: {df['gap_move_pct'].median():.2f}%\n"
        f"  Std: {df['gap_move_pct'].std():.2f}%"
    )
    ax.text(0.1, 0.95, stats_text, transform=ax.transAxes, fontsize=11,
            verticalalignment="top", fontfamily="monospace")
    ax.set_title("Summary Statistics")

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "gap_histogram.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_gap_vs_day0(df):
    """2) Scatter: Gap % vs Day-0 return, split by AM/PM."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for ax, subset_label, color in [
        (axes[0], "All", "steelblue"),
        (axes[1], "AM", "darkorange"),
        (axes[2], "PM", "purple"),
    ]:
        if subset_label == "All":
            sub = df
        else:
            sub = df[df["ampm"] == subset_label]

        ax.scatter(sub["gap_move_pct"], sub["realized_1d_move_pct"],
                   alpha=0.05, s=4, color=color)

        # Fit line
        mask = sub[["gap_move_pct", "realized_1d_move_pct"]].dropna()
        if len(mask) > 10:
            z = np.polyfit(mask["gap_move_pct"], mask["realized_1d_move_pct"], 1)
            p = np.poly1d(z)
            x_range = np.linspace(mask["gap_move_pct"].min(), mask["gap_move_pct"].max(), 100)
            ax.plot(x_range, p(x_range), "r-", linewidth=2,
                    label=f"y={z[0]:.3f}x+{z[1]:.3f}")
            corr = mask["gap_move_pct"].corr(mask["realized_1d_move_pct"])
            ax.set_title(f"{subset_label} (n={len(sub):,}, r={corr:.3f})")
        else:
            ax.set_title(f"{subset_label} (n={len(sub):,})")

        ax.set_xlabel("Gap Move (%)")
        ax.set_ylabel("Day-0 Return (%)")
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.axvline(0, color="gray", linewidth=0.5)
        ax.legend(fontsize=9)
        ax.set_xlim(-30, 30)
        ax.set_ylim(-30, 30)

    plt.suptitle("Earnings Gap vs Day-0 Return (AM vs PM)", fontsize=14)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "gap_vs_day0_return.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_gap_vs_eps_surprise(df):
    """3) Scatter: Gap % vs EPS surprise %."""
    sub = df.dropna(subset=["eps_surprise_pct"])
    # Clip extreme EPS surprises for readability
    sub = sub[sub["eps_surprise_pct"].between(-200, 200)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Scatter
    ax = axes[0]
    ax.scatter(sub["eps_surprise_pct"], sub["gap_move_pct"], alpha=0.05, s=4, color="teal")
    mask = sub[["eps_surprise_pct", "gap_move_pct"]].dropna()
    if len(mask) > 10:
        z = np.polyfit(mask["eps_surprise_pct"], mask["gap_move_pct"], 1)
        p = np.poly1d(z)
        x_range = np.linspace(mask["eps_surprise_pct"].quantile(0.01),
                              mask["eps_surprise_pct"].quantile(0.99), 100)
        ax.plot(x_range, p(x_range), "r-", linewidth=2,
                label=f"y={z[0]:.3f}x+{z[1]:.3f}")
        corr = mask["eps_surprise_pct"].corr(mask["gap_move_pct"])
        ax.set_title(f"Gap vs EPS Surprise (n={len(sub):,}, r={corr:.3f})")
    ax.set_xlabel("EPS Surprise (%)")
    ax.set_ylabel("Gap Move (%)")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.legend(fontsize=9)

    # Binned bar chart
    ax = axes[1]
    bins = [-200, -50, -20, -10, -5, 0, 5, 10, 20, 50, 200]
    labels = ["<-50", "-50/-20", "-20/-10", "-10/-5", "-5/0",
              "0/5", "5/10", "10/20", "20/50", ">50"]
    sub = sub.copy()
    sub["eps_bin"] = pd.cut(sub["eps_surprise_pct"], bins=bins, labels=labels)
    grouped = sub.groupby("eps_bin", observed=False)["gap_move_pct"].agg(["mean", "count"])
    colors = ["darkred" if m < 0 else "darkgreen" for m in grouped["mean"]]
    bars = ax.bar(range(len(grouped)), grouped["mean"], color=colors, alpha=0.7, edgecolor="black")
    ax.set_xticks(range(len(grouped)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Mean Gap Move (%)")
    ax.set_title("Mean Gap by EPS Surprise Bucket")
    ax.axhline(0, color="black", linewidth=0.8)
    # Add count labels
    for i, (_, row) in enumerate(grouped.iterrows()):
        ax.text(i, row["mean"] + (0.3 if row["mean"] >= 0 else -0.5),
                f'n={int(row["count"]):,}', ha="center", fontsize=7)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "gap_vs_eps_surprise.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_day0_vs_eps_surprise(df):
    """4) Scatter: Day-0 return vs EPS surprise %."""
    sub = df.dropna(subset=["eps_surprise_pct"])
    sub = sub[sub["eps_surprise_pct"].between(-200, 200)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Scatter
    ax = axes[0]
    ax.scatter(sub["eps_surprise_pct"], sub["realized_1d_move_pct"],
               alpha=0.05, s=4, color="darkblue")
    mask = sub[["eps_surprise_pct", "realized_1d_move_pct"]].dropna()
    if len(mask) > 10:
        z = np.polyfit(mask["eps_surprise_pct"], mask["realized_1d_move_pct"], 1)
        p = np.poly1d(z)
        x_range = np.linspace(mask["eps_surprise_pct"].quantile(0.01),
                              mask["eps_surprise_pct"].quantile(0.99), 100)
        ax.plot(x_range, p(x_range), "r-", linewidth=2,
                label=f"y={z[0]:.3f}x+{z[1]:.3f}")
        corr = mask["eps_surprise_pct"].corr(mask["realized_1d_move_pct"])
        ax.set_title(f"Day-0 Return vs EPS Surprise (n={len(sub):,}, r={corr:.3f})")
    ax.set_xlabel("EPS Surprise (%)")
    ax.set_ylabel("Day-0 Return (%)")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.legend(fontsize=9)

    # Binned bar chart
    ax = axes[1]
    bins = [-200, -50, -20, -10, -5, 0, 5, 10, 20, 50, 200]
    labels = ["<-50", "-50/-20", "-20/-10", "-10/-5", "-5/0",
              "0/5", "5/10", "10/20", "20/50", ">50"]
    sub = sub.copy()
    sub["eps_bin"] = pd.cut(sub["eps_surprise_pct"], bins=bins, labels=labels)
    grouped = sub.groupby("eps_bin", observed=False)["realized_1d_move_pct"].agg(["mean", "count"])
    colors = ["darkred" if m < 0 else "darkgreen" for m in grouped["mean"]]
    bars = ax.bar(range(len(grouped)), grouped["mean"], color=colors, alpha=0.7, edgecolor="black")
    ax.set_xticks(range(len(grouped)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Mean Day-0 Return (%)")
    ax.set_title("Mean Day-0 Return by EPS Surprise Bucket")
    ax.axhline(0, color="black", linewidth=0.8)
    for i, (_, row) in enumerate(grouped.iterrows()):
        ax.text(i, row["mean"] + (0.3 if row["mean"] >= 0 else -0.5),
                f'n={int(row["count"]):,}', ha="center", fontsize=7)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "day0_vs_eps_surprise.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    df = load_data()
    plot_gap_histogram(df)
    plot_gap_vs_day0(df)
    plot_gap_vs_eps_surprise(df)
    plot_day0_vs_eps_surprise(df)
    print("\nDone — all plots saved to:", OUTPUT_DIR)

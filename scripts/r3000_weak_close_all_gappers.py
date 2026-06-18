"""
Russell 3000: Weak Day-0 Close -> Day-1 Touches Day-0 Extreme
==============================================================
ALL gappers (35k events), bucketed by gap size:
  Longs:  0-2%, 2-5%, 5-10%, >10%
  Shorts: 0 to -2%, -2 to -5%, -5 to -10%, <-10%

Longs:  If day-0 closes in bottom 67% of range, % day-1 touches day-0 high
Shorts: If day-0 closes in top 67% of range, % day-1 touches day-0 low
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
CACHE_CSV = os.path.join(PROJECT_DIR, "output", "R3000", "r3000_all_day1.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")


def load_data():
    df = pd.read_csv(CACHE_CSV)
    df = df.dropna(subset=["day0_high", "day0_low", "day0_close", "day1_high", "day1_low", "day1_close"])
    df["day0_range"] = df["day0_high"] - df["day0_low"]
    df["day0_close_pct"] = (df["day0_close"] - df["day0_low"]) / df["day0_range"]
    df = df[df["day0_range"] > 0.001].copy()
    print(f"Loaded {len(df):,} events with valid day-0 & day-1 OHLC")
    return df


def analyze(df):
    longs = df[df["gap_pct"] > 0].copy()
    shorts = df[df["gap_pct"] < 0].copy()

    long_bins = [0, 2, 5, 10, 200]
    long_labels = ["0-2%", "2-5%", "5-10%", ">10%"]
    short_bins = [-200, -10, -5, -2, 0]
    short_labels = ["<-10%", "-10 to -5%", "-5 to -2%", "-2 to 0%"]

    longs["gap_bin"] = pd.cut(longs["gap_pct"], bins=long_bins, labels=long_labels)
    shorts["gap_bin"] = pd.cut(shorts["gap_pct"], bins=short_bins, labels=short_labels)

    # Longs: weak close = bottom 67% of range
    longs["weak_close"] = longs["day0_close_pct"] <= 0.67
    longs["strong_close"] = longs["day0_close_pct"] > 0.67
    longs["d1_touched_d0_high"] = longs["day1_high"] >= longs["day0_high"]
    longs["d1_exceeded_and_closed_above"] = (longs["day1_high"] >= longs["day0_high"]) & (longs["day1_close"] >= longs["day0_high"])
    longs["d1_exceeded_and_closed_below"] = (longs["day1_high"] >= longs["day0_high"]) & (longs["day1_close"] < longs["day0_high"])

    # Shorts: weak close = top 67% of range
    shorts["weak_close"] = shorts["day0_close_pct"] >= 0.33
    shorts["strong_close"] = shorts["day0_close_pct"] < 0.33
    shorts["d1_touched_d0_low"] = shorts["day1_low"] <= shorts["day0_low"]
    shorts["d1_exceeded_and_closed_below"] = (shorts["day1_low"] <= shorts["day0_low"]) & (shorts["day1_close"] <= shorts["day0_low"])
    shorts["d1_exceeded_and_closed_above"] = (shorts["day1_low"] <= shorts["day0_low"]) & (shorts["day1_close"] > shorts["day0_low"])

    # ---- LONGS TABLE ----
    print(f"\n{'='*100}")
    print("LONGS: Weak Close (bottom 67% of range) -> Day-1 Touches Day-0 High")
    print(f"{'='*100}")
    print(f"{'Gap Bucket':<12} {'N Total':>8} {'N Weak':>8} {'%Weak':>7} | {'Touch%':>7} {'Reject%':>8} {'Break%':>8} | {'Strong N':>9} {'Touch%':>7} {'Reject%':>8} {'Break%':>8}")
    print(f"{'-'*100}")

    long_rows = []
    for label in long_labels:
        total = longs[longs["gap_bin"] == label]
        weak = total[total["weak_close"]]
        strong = total[total["strong_close"]]
        if len(weak) == 0:
            continue
        w_touch = weak["d1_touched_d0_high"].mean() * 100
        w_reject = weak["d1_exceeded_and_closed_below"].mean() * 100
        w_break = weak["d1_exceeded_and_closed_above"].mean() * 100
        s_touch = strong["d1_touched_d0_high"].mean() * 100 if len(strong) > 0 else 0
        s_reject = strong["d1_exceeded_and_closed_below"].mean() * 100 if len(strong) > 0 else 0
        s_break = strong["d1_exceeded_and_closed_above"].mean() * 100 if len(strong) > 0 else 0
        pct_weak = len(weak) / len(total) * 100

        row = {"label": label, "n_total": len(total), "n_weak": len(weak), "pct_weak": pct_weak,
               "w_touch": w_touch, "w_reject": w_reject, "w_break": w_break,
               "n_strong": len(strong), "s_touch": s_touch, "s_reject": s_reject, "s_break": s_break}
        long_rows.append(row)
        print(f"{label:<12} {len(total):>8,} {len(weak):>8,} {pct_weak:>6.1f}% | "
              f"{w_touch:>6.1f}% {w_reject:>7.1f}% {w_break:>7.1f}% | "
              f"{len(strong):>8,} {s_touch:>6.1f}% {s_reject:>7.1f}% {s_break:>7.1f}%")

    # ---- SHORTS TABLE ----
    print(f"\n{'='*100}")
    print("SHORTS: Weak Close (top 67% of range) -> Day-1 Touches Day-0 Low")
    print(f"{'='*100}")
    print(f"{'Gap Bucket':<14} {'N Total':>8} {'N Weak':>8} {'%Weak':>7} | {'Touch%':>7} {'Reject%':>8} {'Break%':>8} | {'Strong N':>9} {'Touch%':>7} {'Reject%':>8} {'Break%':>8}")
    print(f"{'-'*100}")

    short_rows = []
    for label in short_labels:
        total = shorts[shorts["gap_bin"] == label]
        weak = total[total["weak_close"]]
        strong = total[total["strong_close"]]
        if len(weak) == 0:
            continue
        w_touch = weak["d1_touched_d0_low"].mean() * 100
        w_reject = weak["d1_exceeded_and_closed_above"].mean() * 100
        w_break = weak["d1_exceeded_and_closed_below"].mean() * 100
        s_touch = strong["d1_touched_d0_low"].mean() * 100 if len(strong) > 0 else 0
        s_reject = strong["d1_exceeded_and_closed_above"].mean() * 100 if len(strong) > 0 else 0
        s_break = strong["d1_exceeded_and_closed_below"].mean() * 100 if len(strong) > 0 else 0
        pct_weak = len(weak) / len(total) * 100

        row = {"label": label, "n_total": len(total), "n_weak": len(weak), "pct_weak": pct_weak,
               "w_touch": w_touch, "w_reject": w_reject, "w_break": w_break,
               "n_strong": len(strong), "s_touch": s_touch, "s_reject": s_reject, "s_break": s_break}
        short_rows.append(row)
        print(f"{label:<14} {len(total):>8,} {len(weak):>8,} {pct_weak:>6.1f}% | "
              f"{w_touch:>6.1f}% {w_reject:>7.1f}% {w_break:>7.1f}% | "
              f"{len(strong):>8,} {s_touch:>6.1f}% {s_reject:>7.1f}% {s_break:>7.1f}%")

    return longs, shorts, long_labels, short_labels, long_rows, short_rows


def plot_slide(longs, shorts, long_labels, short_labels, long_rows, short_rows):
    fig = plt.figure(figsize=(22, 14))
    fig.patch.set_facecolor("#1a1a2e")

    fig.text(0.50, 0.97,
             "Weak Day-0 Close: How Often Does Day-1 Touch the Day-0 Extreme?",
             ha="center", va="top", fontsize=24, fontweight="bold", color="white")
    fig.text(0.50, 0.935,
             "Russell 3000 Earnings Gaps (35k events)  |  Weak = bottom 67% of range (longs) / top 67% (shorts)",
             ha="center", va="top", fontsize=11, color="#aaaaaa")

    # ======= LEFT: LONGS =======
    ax_l = fig.add_axes([0.04, 0.06, 0.44, 0.83])
    ax_l.set_facecolor("#0f3460")
    for spine in ax_l.spines.values():
        spine.set_color("#333366")
        spine.set_linewidth(2)

    ax_l.text(0.50, 0.97, "LONGS (Gap Up)", ha="center", va="top",
              fontsize=18, fontweight="bold", color="#4ecca3", transform=ax_l.transAxes)
    ax_l.text(0.50, 0.92, "Day-1 touches Day-0 High?", ha="center", va="top",
              fontsize=13, color="#cccccc", transform=ax_l.transAxes)

    # Grouped bar chart
    n_bins = len(long_rows)
    x = np.arange(n_bins)
    bar_w = 0.35

    weak_touch = [r["w_touch"] for r in long_rows]
    strong_touch = [r["s_touch"] for r in long_rows]
    weak_no_touch = [100 - r["w_touch"] for r in long_rows]
    strong_no_touch = [100 - r["s_touch"] for r in long_rows]
    labels_l = [r["label"] for r in long_rows]

    # Stacked bars: weak
    bars_w_no = ax_l.bar(x - bar_w / 2, weak_no_touch, bar_w, color="#555577",
                          label="No Touch (weak)", edgecolor="#333355")
    bars_w_touch = ax_l.bar(x - bar_w / 2, weak_touch, bar_w, bottom=weak_no_touch,
                             color="#e74c3c", label="Touched (weak)", edgecolor="#aa3333")

    # Stacked bars: strong
    bars_s_no = ax_l.bar(x + bar_w / 2, strong_no_touch, bar_w, color="#336655",
                          label="No Touch (strong)", edgecolor="#224433")
    bars_s_touch = ax_l.bar(x + bar_w / 2, strong_touch, bar_w, bottom=strong_no_touch,
                             color="#2ecc71", label="Touched (strong)", edgecolor="#22aa55")

    # Annotate
    for i, r in enumerate(long_rows):
        # Weak: no-touch % in center of no-touch bar
        ax_l.text(i - bar_w / 2, weak_no_touch[i] / 2, f"{weak_no_touch[i]:.0f}%\nNo Touch",
                  ha="center", va="center", fontsize=8, fontweight="bold", color="white")
        # Weak: touch % on top
        ax_l.text(i - bar_w / 2, weak_no_touch[i] + weak_touch[i] / 2, f"{weak_touch[i]:.0f}%",
                  ha="center", va="center", fontsize=9, fontweight="bold", color="white")
        # Strong: no-touch %
        ax_l.text(i + bar_w / 2, strong_no_touch[i] / 2, f"{strong_no_touch[i]:.0f}%\nNo Touch",
                  ha="center", va="center", fontsize=8, fontweight="bold", color="white")
        # Strong: touch %
        ax_l.text(i + bar_w / 2, strong_no_touch[i] + strong_touch[i] / 2, f"{strong_touch[i]:.0f}%",
                  ha="center", va="center", fontsize=9, fontweight="bold", color="white")
        # N labels above
        ax_l.text(i - bar_w / 2, 103, f"n={r['n_weak']:,}", ha="center", fontsize=7, color="#aaaaaa")
        ax_l.text(i + bar_w / 2, 103, f"n={r['n_strong']:,}", ha="center", fontsize=7, color="#aaaaaa")

    ax_l.set_xticks(x)
    ax_l.set_xticklabels(labels_l, fontsize=11, color="white")
    ax_l.set_ylim(0, 112)
    ax_l.set_ylabel("% of Events", fontsize=11, color="white")
    ax_l.tick_params(colors="white")

    # Custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#555577", edgecolor="#333355", label="Weak Close - No Touch"),
        Patch(facecolor="#e74c3c", edgecolor="#aa3333", label="Weak Close - Touched D0 High"),
        Patch(facecolor="#336655", edgecolor="#224433", label="Strong Close - No Touch"),
        Patch(facecolor="#2ecc71", edgecolor="#22aa55", label="Strong Close - Touched D0 High"),
    ]
    ax_l.legend(handles=legend_elements, loc="upper left", fontsize=8,
                facecolor="#0f3460", edgecolor="#333366", labelcolor="white")

    # ======= RIGHT: SHORTS =======
    ax_r = fig.add_axes([0.52, 0.06, 0.44, 0.83])
    ax_r.set_facecolor("#3d0000")
    for spine in ax_r.spines.values():
        spine.set_color("#663333")
        spine.set_linewidth(2)

    ax_r.text(0.50, 0.97, "SHORTS (Gap Down)", ha="center", va="top",
              fontsize=18, fontweight="bold", color="#ff6b6b", transform=ax_r.transAxes)
    ax_r.text(0.50, 0.92, "Day-1 touches Day-0 Low?", ha="center", va="top",
              fontsize=13, color="#cccccc", transform=ax_r.transAxes)

    n_bins_s = len(short_rows)
    x_s = np.arange(n_bins_s)

    weak_touch_s = [r["w_touch"] for r in short_rows]
    strong_touch_s = [r["s_touch"] for r in short_rows]
    weak_no_touch_s = [100 - r["w_touch"] for r in short_rows]
    strong_no_touch_s = [100 - r["s_touch"] for r in short_rows]
    labels_s = [r["label"] for r in short_rows]

    bars_w_no_s = ax_r.bar(x_s - bar_w / 2, weak_no_touch_s, bar_w, color="#555555",
                            label="No Touch (weak)", edgecolor="#333333")
    bars_w_touch_s = ax_r.bar(x_s - bar_w / 2, weak_touch_s, bar_w, bottom=weak_no_touch_s,
                               color="#e74c3c", label="Touched (weak)", edgecolor="#aa3333")
    bars_s_no_s = ax_r.bar(x_s + bar_w / 2, strong_no_touch_s, bar_w, color="#553333",
                            label="No Touch (strong)", edgecolor="#442222")
    bars_s_touch_s = ax_r.bar(x_s + bar_w / 2, strong_touch_s, bar_w, bottom=strong_no_touch_s,
                               color="#ff4444", label="Touched (strong)", edgecolor="#cc2222")

    for i, r in enumerate(short_rows):
        ax_r.text(i - bar_w / 2, weak_no_touch_s[i] / 2, f"{weak_no_touch_s[i]:.0f}%\nNo Touch",
                  ha="center", va="center", fontsize=8, fontweight="bold", color="white")
        ax_r.text(i - bar_w / 2, weak_no_touch_s[i] + weak_touch_s[i] / 2, f"{weak_touch_s[i]:.0f}%",
                  ha="center", va="center", fontsize=9, fontweight="bold", color="white")
        ax_r.text(i + bar_w / 2, strong_no_touch_s[i] / 2, f"{strong_no_touch_s[i]:.0f}%\nNo Touch",
                  ha="center", va="center", fontsize=8, fontweight="bold", color="white")
        ax_r.text(i + bar_w / 2, strong_no_touch_s[i] + strong_touch_s[i] / 2, f"{strong_touch_s[i]:.0f}%",
                  ha="center", va="center", fontsize=9, fontweight="bold", color="white")
        ax_r.text(i - bar_w / 2, 103, f"n={r['n_weak']:,}", ha="center", fontsize=7, color="#aaaaaa")
        ax_r.text(i + bar_w / 2, 103, f"n={r['n_strong']:,}", ha="center", fontsize=7, color="#aaaaaa")

    ax_r.set_xticks(x_s)
    ax_r.set_xticklabels(labels_s, fontsize=11, color="white")
    ax_r.set_ylim(0, 112)
    ax_r.set_ylabel("% of Events", fontsize=11, color="white")
    ax_r.tick_params(colors="white")

    legend_elements_s = [
        Patch(facecolor="#555555", edgecolor="#333333", label="Weak Close - No Touch"),
        Patch(facecolor="#e74c3c", edgecolor="#aa3333", label="Weak Close - Touched D0 Low"),
        Patch(facecolor="#553333", edgecolor="#442222", label="Strong Close - No Touch"),
        Patch(facecolor="#ff4444", edgecolor="#cc2222", label="Strong Close - Touched D0 Low"),
    ]
    ax_r.legend(handles=legend_elements_s, loc="upper left", fontsize=8,
                facecolor="#3d0000", edgecolor="#663333", labelcolor="white")

    out = os.path.join(OUTPUT_DIR, "slide_weak_close_all_gappers.png")
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    df = load_data()
    longs, shorts, ll, sl, lr, sr = analyze(df)
    plot_slide(longs, shorts, ll, sl, lr, sr)
    print("\nDone.")

"""
Slide: Weak Day-0 Close -> Day-1 Touch Analysis (All Gappers)
==============================================================
Clean presentation slide with key data points.
"""

import os, sys, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe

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
    return df


def compute_stats(df):
    longs = df[df["gap_pct"] > 0].copy()
    shorts = df[df["gap_pct"] < 0].copy()

    long_bins = [0, 2, 5, 10, 200]
    long_labels = ["0-2%", "2-5%", "5-10%", ">10%"]
    short_bins = [-200, -10, -5, -2, 0]
    short_labels = ["<-10%", "-10/-5%", "-5/-2%", "-2/0%"]

    longs["gap_bin"] = pd.cut(longs["gap_pct"], bins=long_bins, labels=long_labels)
    shorts["gap_bin"] = pd.cut(shorts["gap_pct"], bins=short_bins, labels=short_labels)

    long_rows = []
    for label in long_labels:
        total = longs[longs["gap_bin"] == label]
        weak = total[total["day0_close_pct"] <= 0.67]
        strong = total[total["day0_close_pct"] > 0.67]
        if len(total) == 0:
            continue
        w_touch = weak["day1_high"].ge(weak["day0_high"]).mean() * 100 if len(weak) > 0 else 0
        w_no = 100 - w_touch
        s_touch = strong["day1_high"].ge(strong["day0_high"]).mean() * 100 if len(strong) > 0 else 0
        s_no = 100 - s_touch
        long_rows.append({"label": label, "n_weak": len(weak), "n_strong": len(strong),
                          "w_touch": w_touch, "w_no": w_no, "s_touch": s_touch, "s_no": s_no})

    short_rows = []
    for label in short_labels:
        total = shorts[shorts["gap_bin"] == label]
        weak = total[total["day0_close_pct"] >= 0.33]
        strong = total[total["day0_close_pct"] < 0.33]
        if len(total) == 0:
            continue
        w_touch = weak["day1_low"].le(weak["day0_low"]).mean() * 100 if len(weak) > 0 else 0
        w_no = 100 - w_touch
        s_touch = strong["day1_low"].le(strong["day0_low"]).mean() * 100 if len(strong) > 0 else 0
        s_no = 100 - s_touch
        short_rows.append({"label": label, "n_weak": len(weak), "n_strong": len(strong),
                           "w_touch": w_touch, "w_no": w_no, "s_touch": s_touch, "s_no": s_no})

    # Overall stats
    l_weak_all = longs[longs["day0_close_pct"] <= 0.67]
    l_strong_all = longs[longs["day0_close_pct"] > 0.67]
    s_weak_all = shorts[shorts["day0_close_pct"] >= 0.33]
    s_strong_all = shorts[shorts["day0_close_pct"] < 0.33]

    overall = {
        "l_weak_touch": l_weak_all["day1_high"].ge(l_weak_all["day0_high"]).mean() * 100,
        "l_strong_touch": l_strong_all["day1_high"].ge(l_strong_all["day0_high"]).mean() * 100,
        "s_weak_touch": s_weak_all["day1_low"].le(s_weak_all["day0_low"]).mean() * 100,
        "s_strong_touch": s_strong_all["day1_low"].le(s_strong_all["day0_low"]).mean() * 100,
        "l_weak_n": len(l_weak_all), "l_strong_n": len(l_strong_all),
        "s_weak_n": len(s_weak_all), "s_strong_n": len(s_strong_all),
    }

    return long_rows, short_rows, overall


def make_slide(long_rows, short_rows, overall):
    fig = plt.figure(figsize=(24, 14))
    fig.patch.set_facecolor("#0d1117")

    # ---- TITLE ----
    fig.text(0.50, 0.97,
             "After a Weak Day-0 Close, Day-1 Almost Never Reaches the Day-0 Extreme",
             ha="center", va="top", fontsize=24, fontweight="bold", color="white")
    fig.text(0.50, 0.935,
             "Russell 3000  |  35,600+ earnings gap events  |  Weak = close in bottom 67% of day range (longs) / top 67% (shorts)",
             ha="center", va="top", fontsize=11, color="#777777")

    # ---- TOP ROW: BIG HEADLINE NUMBERS ----
    # Left headline: Longs
    ax_hl = fig.add_axes([0.03, 0.72, 0.22, 0.18])
    ax_hl.set_facecolor("#0d1117")
    ax_hl.axis("off")
    ax_hl.text(0.5, 0.95, "LONGS - Weak Close", ha="center", va="top",
               fontsize=14, fontweight="bold", color="#4ecca3")
    ax_hl.text(0.5, 0.55, f"{100 - overall['l_weak_touch']:.0f}%", ha="center", va="center",
               fontsize=52, fontweight="bold", color="#ff4444",
               path_effects=[pe.withStroke(linewidth=2, foreground="#0d1117")])
    ax_hl.text(0.5, 0.12, "never touch Day-0 High", ha="center", va="center",
               fontsize=11, color="#aaaaaa")

    # Center: arrow showing contrast
    ax_ctr = fig.add_axes([0.25, 0.72, 0.12, 0.18])
    ax_ctr.set_facecolor("#0d1117")
    ax_ctr.axis("off")
    ax_ctr.text(0.5, 0.70, "vs", ha="center", va="center",
                fontsize=18, color="#555555", fontweight="bold")
    ax_ctr.text(0.5, 0.35, "Strong Close:", ha="center", va="center",
                fontsize=11, color="#888888")
    ax_ctr.text(0.5, 0.10, f"only {100 - overall['l_strong_touch']:.0f}% miss",
                ha="center", va="center", fontsize=11, color="#4ecca3", fontweight="bold")

    # Right-of-center headline: Shorts
    ax_hr = fig.add_axes([0.52, 0.72, 0.22, 0.18])
    ax_hr.set_facecolor("#0d1117")
    ax_hr.axis("off")
    ax_hr.text(0.5, 0.95, "SHORTS - Weak Close", ha="center", va="top",
               fontsize=14, fontweight="bold", color="#ff6b6b")
    ax_hr.text(0.5, 0.55, f"{100 - overall['s_weak_touch']:.0f}%", ha="center", va="center",
               fontsize=52, fontweight="bold", color="#ff4444",
               path_effects=[pe.withStroke(linewidth=2, foreground="#0d1117")])
    ax_hr.text(0.5, 0.12, "never touch Day-0 Low", ha="center", va="center",
               fontsize=11, color="#aaaaaa")

    # Far right: arrow showing contrast
    ax_ctr2 = fig.add_axes([0.74, 0.72, 0.12, 0.18])
    ax_ctr2.set_facecolor("#0d1117")
    ax_ctr2.axis("off")
    ax_ctr2.text(0.5, 0.70, "vs", ha="center", va="center",
                 fontsize=18, color="#555555", fontweight="bold")
    ax_ctr2.text(0.5, 0.35, "Strong Close:", ha="center", va="center",
                 fontsize=11, color="#888888")
    ax_ctr2.text(0.5, 0.10, f"only {100 - overall['s_strong_touch']:.0f}% miss",
                 ha="center", va="center", fontsize=11, color="#4ecca3", fontweight="bold")

    # ---- MIDDLE: HORIZONTAL BAR CHARTS BY GAP BUCKET ----
    # Longs
    ax_lb = fig.add_axes([0.05, 0.22, 0.40, 0.47])
    ax_lb.set_facecolor("#111827")
    for spine in ax_lb.spines.values():
        spine.set_color("#333355")

    n_bins = len(long_rows)
    y_pos = np.arange(n_bins * 2)  # alternating weak/strong
    bar_h = 0.38

    y_labels = []
    y_ticks = []
    for i, r in enumerate(long_rows):
        y_w = i * 2 + 0.7
        y_s = i * 2 + 0.2

        # Weak bar
        ax_lb.barh(y_w, r["w_no"], height=bar_h, color="#444466", edgecolor="#333355")
        ax_lb.barh(y_w, r["w_touch"], left=r["w_no"], height=bar_h, color="#e74c3c", edgecolor="#cc3333")
        ax_lb.text(r["w_no"] / 2, y_w, f'{r["w_no"]:.0f}%', ha="center", va="center",
                   fontsize=10, fontweight="bold", color="white")
        ax_lb.text(r["w_no"] + r["w_touch"] / 2, y_w, f'{r["w_touch"]:.0f}%', ha="center", va="center",
                   fontsize=9, fontweight="bold", color="white")
        ax_lb.text(101, y_w, f'n={r["n_weak"]:,}', va="center", fontsize=8, color="#888888")

        # Strong bar
        ax_lb.barh(y_s, r["s_no"], height=bar_h, color="#2d4a3e", edgecolor="#224433")
        ax_lb.barh(y_s, r["s_touch"], left=r["s_no"], height=bar_h, color="#2ecc71", edgecolor="#22aa55")
        ax_lb.text(r["s_no"] / 2, y_s, f'{r["s_no"]:.0f}%', ha="center", va="center",
                   fontsize=10, fontweight="bold", color="white")
        ax_lb.text(r["s_no"] + r["s_touch"] / 2, y_s, f'{r["s_touch"]:.0f}%', ha="center", va="center",
                   fontsize=9, fontweight="bold", color="white")
        ax_lb.text(101, y_s, f'n={r["n_strong"]:,}', va="center", fontsize=8, color="#888888")

        y_ticks.append(i * 2 + 0.45)
        y_labels.append(r["label"])

    ax_lb.set_yticks(y_ticks)
    ax_lb.set_yticklabels(y_labels, fontsize=12, fontweight="bold", color="white")
    ax_lb.set_xlim(0, 115)
    ax_lb.set_xlabel("% of events", fontsize=10, color="#aaaaaa")
    ax_lb.tick_params(colors="#aaaaaa")
    ax_lb.set_title("LONGS: Day-1 Touches Day-0 High?", fontsize=14,
                    fontweight="bold", color="#4ecca3", pad=10)
    ax_lb.invert_yaxis()

    # Shorts
    ax_rb = fig.add_axes([0.55, 0.22, 0.40, 0.47])
    ax_rb.set_facecolor("#1a0d0d")
    for spine in ax_rb.spines.values():
        spine.set_color("#553333")

    for i, r in enumerate(short_rows):
        y_w = i * 2 + 0.7
        y_s = i * 2 + 0.2

        # Weak bar
        ax_rb.barh(y_w, r["w_no"], height=bar_h, color="#444444", edgecolor="#333333")
        ax_rb.barh(y_w, r["w_touch"], left=r["w_no"], height=bar_h, color="#e74c3c", edgecolor="#cc3333")
        ax_rb.text(r["w_no"] / 2, y_w, f'{r["w_no"]:.0f}%', ha="center", va="center",
                   fontsize=10, fontweight="bold", color="white")
        ax_rb.text(r["w_no"] + r["w_touch"] / 2, y_w, f'{r["w_touch"]:.0f}%', ha="center", va="center",
                   fontsize=9, fontweight="bold", color="white")
        ax_rb.text(101, y_w, f'n={r["n_weak"]:,}', va="center", fontsize=8, color="#888888")

        # Strong bar
        ax_rb.barh(y_s, r["s_no"], height=bar_h, color="#4a2d2d", edgecolor="#442222")
        ax_rb.barh(y_s, r["s_touch"], left=r["s_no"], height=bar_h, color="#ff4444", edgecolor="#cc2222")
        ax_rb.text(r["s_no"] / 2, y_s, f'{r["s_no"]:.0f}%', ha="center", va="center",
                   fontsize=10, fontweight="bold", color="white")
        ax_rb.text(r["s_no"] + r["s_touch"] / 2, y_s, f'{r["s_touch"]:.0f}%', ha="center", va="center",
                   fontsize=9, fontweight="bold", color="white")
        ax_rb.text(101, y_s, f'n={r["n_strong"]:,}', va="center", fontsize=8, color="#888888")

    s_labels = [r["label"] for r in short_rows]
    s_ticks = [i * 2 + 0.45 for i in range(len(short_rows))]
    ax_rb.set_yticks(s_ticks)
    ax_rb.set_yticklabels(s_labels, fontsize=12, fontweight="bold", color="white")
    ax_rb.set_xlim(0, 115)
    ax_rb.set_xlabel("% of events", fontsize=10, color="#aaaaaa")
    ax_rb.tick_params(colors="#aaaaaa")
    ax_rb.set_title("SHORTS: Day-1 Touches Day-0 Low?", fontsize=14,
                    fontweight="bold", color="#ff6b6b", pad=10)
    ax_rb.invert_yaxis()

    # ---- BOTTOM LEGEND ----
    fig.text(0.15, 0.08, "Weak Close", fontsize=12, fontweight="bold", color="#ff6b6b")
    fig.patches.append(FancyBboxPatch((0.22, 0.073), 0.015, 0.018, boxstyle="round,pad=0.003",
                                       facecolor="#444466", edgecolor="#333355", transform=fig.transFigure))
    fig.text(0.24, 0.08, "No Touch", fontsize=10, color="#aaaaaa")
    fig.patches.append(FancyBboxPatch((0.29, 0.073), 0.015, 0.018, boxstyle="round,pad=0.003",
                                       facecolor="#e74c3c", edgecolor="#cc3333", transform=fig.transFigure))
    fig.text(0.31, 0.08, "Touched", fontsize=10, color="#aaaaaa")

    fig.text(0.50, 0.08, "Strong Close", fontsize=12, fontweight="bold", color="#4ecca3")
    fig.patches.append(FancyBboxPatch((0.58, 0.073), 0.015, 0.018, boxstyle="round,pad=0.003",
                                       facecolor="#2d4a3e", edgecolor="#224433", transform=fig.transFigure))
    fig.text(0.60, 0.08, "No Touch", fontsize=10, color="#aaaaaa")
    fig.patches.append(FancyBboxPatch((0.65, 0.073), 0.015, 0.018, boxstyle="round,pad=0.003",
                                       facecolor="#2ecc71", edgecolor="#22aa55", transform=fig.transFigure))
    fig.text(0.67, 0.08, "Touched", fontsize=10, color="#aaaaaa")

    fig.text(0.50, 0.025,
             "Weak close = Day-0 closes in bottom 67% of its range (longs) or top 67% (shorts)  |  "
             "Touch = Day-1 high \u2265 Day-0 high (longs) or Day-1 low \u2264 Day-0 low (shorts)",
             ha="center", fontsize=9, color="#555555")

    out = os.path.join(OUTPUT_DIR, "slide_weak_close_touch_rates.png")
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    df = load_data()
    long_rows, short_rows, overall = compute_stats(df)
    make_slide(long_rows, short_rows, overall)
    print("Done.")

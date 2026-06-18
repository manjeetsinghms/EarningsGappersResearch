"""
Slide: Weak Day-0 Close -> Day-1 Rarely Reaches Day-0 Extreme
===============================================================
Single polished slide emphasizing:
- Longs: 73% of weak closes never see day-1 reach day-0 high
- Shorts: 78% of weak closes never see day-1 reach day-0 low
"""

import os, sys, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.patheffects as pe

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BULLISH_CSV = os.path.join(PROJECT_DIR, "output", "R3000", "r3000_bullish_day1to5.csv")
BEARISH_CSV = os.path.join(PROJECT_DIR, "output", "R3000", "r3000_bearish_day1to5.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")


def load_bullish():
    df = pd.read_csv(BULLISH_CSV)
    df["day0_range"] = df["day0_high"] - df["day0_low"]
    df["day0_close_pct"] = (df["day0_close"] - df["day0_low"]) / df["day0_range"]
    df = df[df["day0_range"] > 0.001].copy()
    df = df.dropna(subset=["day1_high", "day1_close"])
    df = df[df["gap_pct"] >= 3].copy()
    return df


def load_bearish():
    df = pd.read_csv(BEARISH_CSV)
    df["day0_range"] = df["day0_high"] - df["day0_low"]
    df["day0_close_pct"] = (df["day0_close"] - df["day0_low"]) / df["day0_range"]
    df = df[df["day0_range"] > 0.001].copy()
    df = df.dropna(subset=["day1_low", "day1_close"])
    df = df[df["gap_pct"] <= -3].copy()
    return df


def make_slide(bull, bear):
    fig = plt.figure(figsize=(20, 11))
    fig.patch.set_facecolor("#1a1a2e")

    # Title
    fig.text(0.50, 0.95,
             "Weak Day-0 Close = No Follow-Through on Day 1",
             ha="center", va="top", fontsize=26, fontweight="bold", color="white",
             fontfamily="sans-serif")
    fig.text(0.50, 0.91,
             "Russell 3000 Earnings Gaps  |  Weak close = bottom 67% of day range (longs) / top 67% (shorts)",
             ha="center", va="top", fontsize=12, color="#aaaaaa", fontfamily="sans-serif")

    # ---- Compute stats ----
    # Bullish
    b_weak = bull[bull["day0_close_pct"] <= 0.67]
    b_strong = bull[bull["day0_close_pct"] > 0.67]
    b_weak_no_reach = (b_weak["day1_high"] <= b_weak["day0_high"]).mean() * 100
    b_strong_no_reach = (b_strong["day1_high"] <= b_strong["day0_high"]).mean() * 100
    b_weak_reject = ((b_weak["day1_high"] > b_weak["day0_high"]) & (b_weak["day1_close"] < b_weak["day0_high"])).mean() * 100
    b_weak_break = ((b_weak["day1_high"] > b_weak["day0_high"]) & (b_weak["day1_close"] >= b_weak["day0_high"])).mean() * 100
    b_strong_reject = ((b_strong["day1_high"] > b_strong["day0_high"]) & (b_strong["day1_close"] < b_strong["day0_high"])).mean() * 100
    b_strong_break = ((b_strong["day1_high"] > b_strong["day0_high"]) & (b_strong["day1_close"] >= b_strong["day0_high"])).mean() * 100

    # Bearish
    s_weak = bear[bear["day0_close_pct"] >= 0.33]
    s_strong = bear[bear["day0_close_pct"] < 0.33]
    s_weak_no_reach = (s_weak["day1_low"] >= s_weak["day0_low"]).mean() * 100
    s_strong_no_reach = (s_strong["day1_low"] >= s_strong["day0_low"]).mean() * 100
    s_weak_reject = ((s_weak["day1_low"] < s_weak["day0_low"]) & (s_weak["day1_close"] > s_weak["day0_low"])).mean() * 100
    s_weak_break = ((s_weak["day1_low"] < s_weak["day0_low"]) & (s_weak["day1_close"] <= s_weak["day0_low"])).mean() * 100
    s_strong_reject = ((s_strong["day1_low"] < s_strong["day0_low"]) & (s_strong["day1_close"] > s_strong["day0_low"])).mean() * 100
    s_strong_break = ((s_strong["day1_low"] < s_strong["day0_low"]) & (s_strong["day1_close"] <= s_strong["day0_low"])).mean() * 100

    # ======== LEFT PANEL: LONGS ========
    ax_l = fig.add_axes([0.04, 0.08, 0.44, 0.78])
    ax_l.set_facecolor("#0f3460")
    for spine in ax_l.spines.values():
        spine.set_color("#333366")
        spine.set_linewidth(2)

    ax_l.text(0.50, 0.97, "BULLISH GAPS (gap \u2265 5%)",
              ha="center", va="top", fontsize=18, fontweight="bold", color="#4ecca3",
              transform=ax_l.transAxes)

    # Big number
    ax_l.text(0.50, 0.82, f"{b_weak_no_reach:.0f}%",
              ha="center", va="top", fontsize=72, fontweight="bold", color="white",
              transform=ax_l.transAxes,
              path_effects=[pe.withStroke(linewidth=3, foreground="#0f3460")])
    ax_l.text(0.50, 0.62, "of weak closes\nDay-1 never reaches Day-0 high",
              ha="center", va="top", fontsize=14, color="#cccccc",
              transform=ax_l.transAxes, linespacing=1.4)

    # Stacked bars: weak vs strong
    bar_y_start = 0.12
    bar_height = 0.08
    bar_gap = 0.14

    # Weak close bar
    y_w = bar_y_start + bar_gap
    ax_l.text(0.05, y_w + bar_height + 0.025,
              f"Weak Close (n={len(b_weak):,})", color="#ff6b6b", fontsize=11,
              fontweight="bold", transform=ax_l.transAxes)
    # No reach
    ax_l.barh(y_w, b_weak_no_reach, height=bar_height, color="#555577",
              transform=ax_l.transAxes, clip_on=False)
    ax_l.text(b_weak_no_reach / 200, y_w + bar_height / 2,
              f"No Reach {b_weak_no_reach:.1f}%", color="white", fontsize=10,
              fontweight="bold", va="center", transform=ax_l.transAxes)
    # Rejection
    ax_l.barh(y_w, b_weak_reject, left=b_weak_no_reach,
              height=bar_height, color="#e74c3c",
              transform=ax_l.transAxes, clip_on=False)
    if b_weak_reject > 5:
        ax_l.text((b_weak_no_reach + b_weak_reject / 2) / 100, y_w + bar_height / 2,
                  f"Rej\n{b_weak_reject:.1f}%", color="white", fontsize=8,
                  va="center", ha="center", transform=ax_l.transAxes)
    # Breakout
    ax_l.barh(y_w, b_weak_break, left=b_weak_no_reach + b_weak_reject,
              height=bar_height, color="#2ecc71",
              transform=ax_l.transAxes, clip_on=False)
    if b_weak_break > 5:
        ax_l.text((b_weak_no_reach + b_weak_reject + b_weak_break / 2) / 100, y_w + bar_height / 2,
                  f"Brk\n{b_weak_break:.1f}%", color="white", fontsize=8,
                  va="center", ha="center", transform=ax_l.transAxes)

    # Strong close bar
    y_s = bar_y_start
    ax_l.text(0.05, y_s + bar_height + 0.025,
              f"Strong Close (n={len(b_strong):,})", color="#4ecca3", fontsize=11,
              fontweight="bold", transform=ax_l.transAxes)
    ax_l.barh(y_s, b_strong_no_reach, height=bar_height, color="#555577",
              transform=ax_l.transAxes, clip_on=False)
    ax_l.text(b_strong_no_reach / 200, y_s + bar_height / 2,
              f"No Reach {b_strong_no_reach:.1f}%", color="white", fontsize=10,
              fontweight="bold", va="center", transform=ax_l.transAxes)
    ax_l.barh(y_s, b_strong_reject, left=b_strong_no_reach,
              height=bar_height, color="#e74c3c",
              transform=ax_l.transAxes, clip_on=False)
    ax_l.text((b_strong_no_reach + b_strong_reject / 2) / 100, y_s + bar_height / 2,
              f"Rej\n{b_strong_reject:.1f}%", color="white", fontsize=8,
              va="center", ha="center", transform=ax_l.transAxes)
    ax_l.barh(y_s, b_strong_break, left=b_strong_no_reach + b_strong_reject,
              height=bar_height, color="#2ecc71",
              transform=ax_l.transAxes, clip_on=False)
    ax_l.text((b_strong_no_reach + b_strong_reject + b_strong_break / 2) / 100, y_s + bar_height / 2,
              f"Brk\n{b_strong_break:.1f}%", color="white", fontsize=8,
              va="center", ha="center", transform=ax_l.transAxes)

    ax_l.set_xlim(0, 100)
    ax_l.set_ylim(0, 1)
    ax_l.axis("off")

    # ======== RIGHT PANEL: SHORTS ========
    ax_r = fig.add_axes([0.52, 0.08, 0.44, 0.78])
    ax_r.set_facecolor("#3d0000")
    for spine in ax_r.spines.values():
        spine.set_color("#663333")
        spine.set_linewidth(2)

    ax_r.text(0.50, 0.97, "BEARISH GAPS (gap \u2264 -5%)",
              ha="center", va="top", fontsize=18, fontweight="bold", color="#ff6b6b",
              transform=ax_r.transAxes)

    ax_r.text(0.50, 0.82, f"{s_weak_no_reach:.0f}%",
              ha="center", va="top", fontsize=72, fontweight="bold", color="white",
              transform=ax_r.transAxes,
              path_effects=[pe.withStroke(linewidth=3, foreground="#3d0000")])
    ax_r.text(0.50, 0.62, "of weak closes\nDay-1 never reaches Day-0 low",
              ha="center", va="top", fontsize=14, color="#cccccc",
              transform=ax_r.transAxes, linespacing=1.4)

    # Weak close bar
    y_w = bar_y_start + bar_gap
    ax_r.text(0.05, y_w + bar_height + 0.025,
              f"Weak Close (n={len(s_weak):,})", color="#ff6b6b", fontsize=11,
              fontweight="bold", transform=ax_r.transAxes)
    ax_r.barh(y_w, s_weak_no_reach, height=bar_height, color="#555555",
              transform=ax_r.transAxes, clip_on=False)
    ax_r.text(s_weak_no_reach / 200, y_w + bar_height / 2,
              f"No Reach {s_weak_no_reach:.1f}%", color="white", fontsize=10,
              fontweight="bold", va="center", transform=ax_r.transAxes)
    ax_r.barh(y_w, s_weak_reject, left=s_weak_no_reach,
              height=bar_height, color="#e74c3c",
              transform=ax_r.transAxes, clip_on=False)
    if s_weak_reject > 5:
        ax_r.text((s_weak_no_reach + s_weak_reject / 2) / 100, y_w + bar_height / 2,
                  f"Rej\n{s_weak_reject:.1f}%", color="white", fontsize=8,
                  va="center", ha="center", transform=ax_r.transAxes)
    ax_r.barh(y_w, s_weak_break, left=s_weak_no_reach + s_weak_reject,
              height=bar_height, color="#2ecc71",
              transform=ax_r.transAxes, clip_on=False)
    if s_weak_break > 5:
        ax_r.text((s_weak_no_reach + s_weak_reject + s_weak_break / 2) / 100, y_w + bar_height / 2,
                  f"Brk\n{s_weak_break:.1f}%", color="white", fontsize=8,
                  va="center", ha="center", transform=ax_r.transAxes)

    # Strong close bar
    y_s = bar_y_start
    ax_r.text(0.05, y_s + bar_height + 0.025,
              f"Strong Close (n={len(s_strong):,})", color="#4ecca3", fontsize=11,
              fontweight="bold", transform=ax_r.transAxes)
    ax_r.barh(y_s, s_strong_no_reach, height=bar_height, color="#555555",
              transform=ax_r.transAxes, clip_on=False)
    ax_r.text(s_strong_no_reach / 200, y_s + bar_height / 2,
              f"No Reach {s_strong_no_reach:.1f}%", color="white", fontsize=10,
              fontweight="bold", va="center", transform=ax_r.transAxes)
    ax_r.barh(y_s, s_strong_reject, left=s_strong_no_reach,
              height=bar_height, color="#e74c3c",
              transform=ax_r.transAxes, clip_on=False)
    ax_r.text((s_strong_no_reach + s_strong_reject / 2) / 100, y_s + bar_height / 2,
              f"Rej\n{s_strong_reject:.1f}%", color="white", fontsize=8,
              va="center", ha="center", transform=ax_r.transAxes)
    ax_r.barh(y_s, s_strong_break, left=s_strong_no_reach + s_strong_reject,
              height=bar_height, color="#2ecc71",
              transform=ax_r.transAxes, clip_on=False)
    ax_r.text((s_strong_no_reach + s_strong_reject + s_strong_break / 2) / 100, y_s + bar_height / 2,
              f"Brk\n{s_strong_break:.1f}%", color="white", fontsize=8,
              va="center", ha="center", transform=ax_r.transAxes)

    ax_r.set_xlim(0, 100)
    ax_r.set_ylim(0, 1)
    ax_r.axis("off")

    # Legend at bottom
    fig.text(0.50, 0.03,
             "\u2588 No Reach (Day-1 never tests Day-0 extreme)     "
             "\u2588 Rejection (tests then fails)     "
             "\u2588 Breakout (tests and holds)",
             ha="center", fontsize=11, color="#aaaaaa")
    # Color the legend squares
    fig.text(0.175, 0.03, "\u2588", ha="center", fontsize=11, color="#555577")
    fig.text(0.42, 0.03, "\u2588", ha="center", fontsize=11, color="#e74c3c")
    fig.text(0.645, 0.03, "\u2588", ha="center", fontsize=11, color="#2ecc71")

    out = os.path.join(OUTPUT_DIR, "slide_weak_close_no_followthrough.png")
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    bull = load_bullish()
    bear = load_bearish()
    print(f"Bullish: {len(bull):,} events, Bearish: {len(bear):,} events")
    make_slide(bull, bear)
    print("Done.")

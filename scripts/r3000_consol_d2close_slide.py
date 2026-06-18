"""
Slide: Consolidation Breakout with D2 Close Position Filter
============================================================
Presentation slide showing how D2 close in top/bottom 20% of D0 range
nearly doubles the D3 breakout probability.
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
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
BULL_CSV = os.path.join(OUTPUT_DIR, "r3000_bullish_day1to5.csv")
BEAR_CSV = os.path.join(OUTPUT_DIR, "r3000_bearish_day1to5.csv")


def compute_data():
    bull = pd.read_csv(BULL_CSV)
    bear = pd.read_csv(BEAR_CSV)

    # --- BULLISH ---
    b = bull.copy()
    b["d0_range"] = b["day0_high"] - b["day0_low"]
    b = b[b["d0_range"] > 0.001].copy()

    # Consolidation: D0 low holds D1-D2, D1/D2 close > D0 open
    b_consol = b[
        (b["day1_low"] >= b["day0_low"]) &
        (b["day2_low"] >= b["day0_low"]) &
        (b["day1_close"] >= b["day0_open"]) &
        (b["day2_close"] >= b["day0_open"])
    ].copy()

    b_consol["d2_pos"] = (b_consol["day2_close"] - b_consol["day0_low"]) / b_consol["d0_range"]
    b_consol["max_high_d0d2"] = b_consol[["day0_high", "day1_high", "day2_high"]].max(axis=1)

    # D2 top 20% filter
    b_top = b_consol[b_consol["d2_pos"] >= 0.80].copy()
    b_bot = b_consol[b_consol["d2_pos"] < 0.80].copy()

    def bull_metrics(df):
        n = len(df)
        if n == 0:
            return {}
        max_h = df["max_high_d0d2"]
        d3_brk = (df["day3_high"] > max_h).mean() * 100
        d3_brk_bull = ((df["day3_high"] > max_h) & (df["day3_close"] > df["day3_open"])).mean() * 100
        d4_brk = (df["day4_high"] > max_h).mean() * 100
        d4_brk_bull = ((df["day4_high"] > max_h) & (df["day4_close"] > df["day4_open"])).mean() * 100
        d3ord4 = ((df["day3_high"] > max_h) | (df["day4_high"] > max_h)).mean() * 100
        d0_holds = (df["day3_low"] >= df["day0_low"]).mean() * 100
        return {"n": n, "d3_brk": d3_brk, "d3_bull": d3_brk_bull, "d4_brk": d4_brk,
                "d4_bull": d4_brk_bull, "d3ord4": d3ord4, "d0_holds": d0_holds}

    # D2 close buckets for bullish
    bull_buckets = []
    bins = [(0, 0.40, "0-40%"), (0.40, 0.60, "40-60%"), (0.60, 0.80, "60-80%"),
            (0.80, 0.90, "80-90%"), (0.90, 1.00, "90-100%"), (1.00, 999, ">100%")]
    for lo, hi, label in bins:
        sub = b_consol[(b_consol["d2_pos"] >= lo) & (b_consol["d2_pos"] < hi)]
        if len(sub) == 0:
            continue
        max_h = sub["max_high_d0d2"]
        d3_brk = (sub["day3_high"] > max_h).mean() * 100
        bull_buckets.append({"label": label, "n": len(sub), "d3_brk": d3_brk})

    bull_all = bull_metrics(b_consol)
    bull_filtered = bull_metrics(b_top)
    bull_unfiltered = bull_metrics(b_bot)

    # --- BEARISH ---
    s = bear.copy()
    s["d0_range"] = s["day0_high"] - s["day0_low"]
    s = s[s["d0_range"] > 0.001].copy()

    s_consol = s[
        (s["day1_high"] <= s["day0_high"]) &
        (s["day2_high"] <= s["day0_high"]) &
        (s["day1_close"] <= s["day0_open"]) &
        (s["day2_close"] <= s["day0_open"])
    ].copy()

    s_consol["d2_pos"] = (s_consol["day2_close"] - s_consol["day0_low"]) / s_consol["d0_range"]
    s_consol["min_low_d0d2"] = s_consol[["day0_low", "day1_low", "day2_low"]].min(axis=1)

    s_bot = s_consol[s_consol["d2_pos"] <= 0.20].copy()
    s_top = s_consol[s_consol["d2_pos"] > 0.20].copy()

    def bear_metrics(df):
        n = len(df)
        if n == 0:
            return {}
        min_l = df["min_low_d0d2"]
        d3_brk = (df["day3_low"] < min_l).mean() * 100
        d3_bear = ((df["day3_low"] < min_l) & (df["day3_close"] < df["day3_open"])).mean() * 100
        d4_brk = (df["day4_low"] < min_l).mean() * 100
        d4_bear = ((df["day4_low"] < min_l) & (df["day4_close"] < df["day4_open"])).mean() * 100
        d3ord4 = ((df["day3_low"] < min_l) | (df["day4_low"] < min_l)).mean() * 100
        d0_holds = (df["day3_high"] <= df["day0_high"]).mean() * 100
        return {"n": n, "d3_brk": d3_brk, "d3_bull": d3_bear, "d4_brk": d4_brk,
                "d4_bull": d4_bear, "d3ord4": d3ord4, "d0_holds": d0_holds}

    bear_buckets = []
    bear_bins = [(0, 0.10, "0-10%"), (0.10, 0.20, "10-20%"), (0.20, 0.40, "20-40%"),
                 (0.40, 0.60, "40-60%"), (0.60, 1.01, "60-100%")]
    # Add <0% bucket
    sub_neg = s_consol[s_consol["d2_pos"] < 0]
    if len(sub_neg) > 0:
        min_l = sub_neg["min_low_d0d2"]
        d3_brk = (sub_neg["day3_low"] < min_l).mean() * 100
        bear_buckets.append({"label": "<0%", "n": len(sub_neg), "d3_brk": d3_brk})
    for lo, hi, label in bear_bins:
        sub = s_consol[(s_consol["d2_pos"] >= lo) & (s_consol["d2_pos"] < hi)]
        if len(sub) == 0:
            continue
        min_l = sub["min_low_d0d2"]
        d3_brk = (sub["day3_low"] < min_l).mean() * 100
        bear_buckets.append({"label": label, "n": len(sub), "d3_brk": d3_brk})

    bear_all = bear_metrics(s_consol)
    bear_filtered = bear_metrics(s_bot)
    bear_unfiltered = bear_metrics(s_top)

    return (bull_all, bull_filtered, bull_unfiltered, bull_buckets,
            bear_all, bear_filtered, bear_unfiltered, bear_buckets,
            len(b), len(b_consol), len(bear), len(s_consol))


def make_slide(bull_all, bull_filt, bull_unfilt, bull_bkts,
               bear_all, bear_filt, bear_unfilt, bear_bkts,
               n_bull_base, n_bull_consol, n_bear_base, n_bear_consol):

    fig = plt.figure(figsize=(24, 15))
    fig.patch.set_facecolor("#0d1117")

    # ---- TITLE ----
    fig.text(0.50, 0.97,
             "D2 Close Position Doubles the Breakout Probability",
             ha="center", va="top", fontsize=26, fontweight="bold", color="white")
    fig.text(0.50, 0.940,
             "Consolidation Pattern  |  Gap >=5%  |  Positive D0  |  Vol >2x  |  D0 Low/High Holds D1-D2  |  D1/D2 Close Above/Below D0 Open",
             ha="center", va="top", fontsize=10, color="#666666")

    # ===================== TOP ROW: HEADLINE NUMBERS =====================
    # Bullish headline
    ax_bl = fig.add_axes([0.02, 0.74, 0.23, 0.16])
    ax_bl.set_facecolor("#0d1117"); ax_bl.axis("off")
    ax_bl.text(0.5, 0.95, "BULLISH", ha="center", va="top",
               fontsize=16, fontweight="bold", color="#4ecca3")
    ax_bl.text(0.5, 0.72, "D2 Close in Top 20% of D0 Range", ha="center", va="top",
               fontsize=9, color="#888888")
    ax_bl.text(0.5, 0.40, f"{bull_filt['d3_brk']:.0f}%", ha="center", va="center",
               fontsize=54, fontweight="bold", color="#4ecca3",
               path_effects=[pe.withStroke(linewidth=2, foreground="#0d1117")])
    ax_bl.text(0.5, 0.05, f"D3 breakout  (n={bull_filt['n']:,})", ha="center", va="center",
               fontsize=10, color="#aaaaaa")

    # Bullish comparison
    ax_bc = fig.add_axes([0.25, 0.74, 0.14, 0.16])
    ax_bc.set_facecolor("#0d1117"); ax_bc.axis("off")
    ax_bc.text(0.5, 0.80, "vs", ha="center", va="center",
               fontsize=20, color="#444444", fontweight="bold")
    ax_bc.text(0.5, 0.55, "All Consolidation:", ha="center", va="center",
               fontsize=10, color="#777777")
    ax_bc.text(0.5, 0.35, f"{bull_all['d3_brk']:.0f}%", ha="center", va="center",
               fontsize=28, fontweight="bold", color="#888888")
    ax_bc.text(0.5, 0.15, f"(n={bull_all['n']:,})", ha="center", va="center",
               fontsize=9, color="#666666")

    # Bearish headline
    ax_sr = fig.add_axes([0.55, 0.74, 0.23, 0.16])
    ax_sr.set_facecolor("#0d1117"); ax_sr.axis("off")
    ax_sr.text(0.5, 0.95, "BEARISH", ha="center", va="top",
               fontsize=16, fontweight="bold", color="#ff6b6b")
    ax_sr.text(0.5, 0.72, "D2 Close in Bottom 20% of D0 Range", ha="center", va="top",
               fontsize=9, color="#888888")
    ax_sr.text(0.5, 0.40, f"{bear_filt['d3_brk']:.0f}%", ha="center", va="center",
               fontsize=54, fontweight="bold", color="#ff6b6b",
               path_effects=[pe.withStroke(linewidth=2, foreground="#0d1117")])
    ax_sr.text(0.5, 0.05, f"D3 breakout  (n={bear_filt['n']:,})", ha="center", va="center",
               fontsize=10, color="#aaaaaa")

    # Bearish comparison
    ax_sc = fig.add_axes([0.78, 0.74, 0.14, 0.16])
    ax_sc.set_facecolor("#0d1117"); ax_sc.axis("off")
    ax_sc.text(0.5, 0.80, "vs", ha="center", va="center",
               fontsize=20, color="#444444", fontweight="bold")
    ax_sc.text(0.5, 0.55, "All Consolidation:", ha="center", va="center",
               fontsize=10, color="#777777")
    ax_sc.text(0.5, 0.35, f"{bear_all['d3_brk']:.0f}%", ha="center", va="center",
               fontsize=28, fontweight="bold", color="#888888")
    ax_sc.text(0.5, 0.15, f"(n={bear_all['n']:,})", ha="center", va="center",
               fontsize=9, color="#666666")

    # ===================== MIDDLE: D2 CLOSE BUCKET BARS =====================
    # Bullish buckets
    ax_lb = fig.add_axes([0.05, 0.28, 0.40, 0.42])
    ax_lb.set_facecolor("#111827")
    for spine in ax_lb.spines.values():
        spine.set_color("#333355")

    n_b = len(bull_bkts)
    y_pos = np.arange(n_b)
    bars_bull = ax_lb.barh(y_pos, [b["d3_brk"] for b in bull_bkts],
                           height=0.6, color="#1a3a2a", edgecolor="#2a5a3a")
    # Color the top-20% bars differently (80-90%, 90-100%, >100%)
    for i, b in enumerate(bull_bkts):
        if b["label"] in ("80-90%", "90-100%", ">100%"):
            bars_bull[i].set_facecolor("#2d6b4a")
            bars_bull[i].set_edgecolor("#4ecca3")
        # Labels
        val = b["d3_brk"]
        ax_lb.text(val + 1, i, f'{val:.0f}%', va="center", ha="left",
                   fontsize=12, fontweight="bold",
                   color="#4ecca3" if b["label"] in ("80-90%", "90-100%", ">100%") else "#aaaaaa")
        ax_lb.text(max(val - 2, 1), i, f'n={b["n"]:,}', va="center", ha="right",
                   fontsize=8, color="white", alpha=0.6)

    ax_lb.set_yticks(y_pos)
    ax_lb.set_yticklabels([b["label"] for b in bull_bkts], fontsize=12, fontweight="bold", color="white")
    ax_lb.set_xlim(0, 70)
    ax_lb.set_xlabel("D3 Breakout %", fontsize=10, color="#aaaaaa")
    ax_lb.tick_params(colors="#aaaaaa")
    ax_lb.set_title("BULLISH: D3 Breakout by D2 Close Position", fontsize=13,
                     fontweight="bold", color="#4ecca3", pad=10)
    ax_lb.invert_yaxis()
    ax_lb.set_ylabel("D2 Close in D0 Range", fontsize=10, color="#888888")

    # Bearish buckets
    ax_rb = fig.add_axes([0.55, 0.28, 0.40, 0.42])
    ax_rb.set_facecolor("#1a0d0d")
    for spine in ax_rb.spines.values():
        spine.set_color("#553333")

    n_s = len(bear_bkts)
    y_pos_s = np.arange(n_s)
    bars_bear = ax_rb.barh(y_pos_s, [b["d3_brk"] for b in bear_bkts],
                           height=0.6, color="#3a1a1a", edgecolor="#5a2a2a")
    # Color the bottom-20% bars differently (<0%, 0-10%, 10-20%)
    for i, b in enumerate(bear_bkts):
        if b["label"] in ("<0%", "0-10%", "10-20%"):
            bars_bear[i].set_facecolor("#6b2d2d")
            bars_bear[i].set_edgecolor("#ff6b6b")
        val = b["d3_brk"]
        ax_rb.text(val + 1, i, f'{val:.0f}%', va="center", ha="left",
                   fontsize=12, fontweight="bold",
                   color="#ff6b6b" if b["label"] in ("<0%", "0-10%", "10-20%") else "#aaaaaa")
        ax_rb.text(max(val - 2, 1), i, f'n={b["n"]:,}', va="center", ha="right",
                   fontsize=8, color="white", alpha=0.6)

    ax_rb.set_yticks(y_pos_s)
    ax_rb.set_yticklabels([b["label"] for b in bear_bkts], fontsize=12, fontweight="bold", color="white")
    ax_rb.set_xlim(0, 70)
    ax_rb.set_xlabel("D3 Breakout %", fontsize=10, color="#aaaaaa")
    ax_rb.tick_params(colors="#aaaaaa")
    ax_rb.set_title("BEARISH: D3 Breakdown by D2 Close Position", fontsize=13,
                     fontweight="bold", color="#ff6b6b", pad=10)
    ax_rb.invert_yaxis()
    ax_rb.set_ylabel("D2 Close in D0 Range", fontsize=10, color="#888888")

    # ===================== BOTTOM: KEY STATS ROW =====================
    stats_y = 0.14
    stat_boxes = [
        ("D0 Support Holds", f"{bull_filt['d0_holds']:.0f}%", f"{bear_filt['d0_holds']:.0f}%",
         "D0 Low holds D3 (bull) | D0 High holds D3 (bear)"),
        ("D3+D4 Breakout", f"{bull_filt['d3ord4']:.0f}%", f"{bear_filt['d3ord4']:.0f}%",
         "Breaks out on either D3 or D4"),
        ("D3 Break + Trend Close", f"{bull_filt['d3_bull']:.0f}%", f"{bear_filt['d3_bull']:.0f}%",
         "D3 breaks out AND closes in trend direction"),
    ]

    for i, (title, bull_val, bear_val, desc) in enumerate(stat_boxes):
        x_start = 0.07 + i * 0.30
        ax_s = fig.add_axes([x_start, stats_y - 0.04, 0.26, 0.12])
        ax_s.set_facecolor("#151b27")
        for spine in ax_s.spines.values():
            spine.set_color("#333355")
            spine.set_linewidth(1)
        ax_s.axis("off")

        ax_s.text(0.5, 0.92, title, ha="center", va="top",
                  fontsize=11, fontweight="bold", color="white")
        ax_s.text(0.30, 0.48, bull_val, ha="center", va="center",
                  fontsize=26, fontweight="bold", color="#4ecca3")
        ax_s.text(0.50, 0.48, "|", ha="center", va="center",
                  fontsize=20, color="#333355")
        ax_s.text(0.70, 0.48, bear_val, ha="center", va="center",
                  fontsize=26, fontweight="bold", color="#ff6b6b")
        ax_s.text(0.30, 0.12, "Bull", ha="center", va="center",
                  fontsize=8, color="#4ecca3")
        ax_s.text(0.70, 0.12, "Bear", ha="center", va="center",
                  fontsize=8, color="#ff6b6b")

    # ---- FOOTER ----
    fig.text(0.50, 0.025,
             f"Russell 3000  |  10yr data  |  Bullish base: {n_bull_base:,} events, "
             f"{n_bull_consol:,} consolidate  |  Bearish base: {n_bear_base:,} events, "
             f"{n_bear_consol:,} consolidate  |  "
             "D2 close position = (D2 close - D0 low) / (D0 high - D0 low)",
             ha="center", fontsize=9, color="#555555")

    out = os.path.join(OUTPUT_DIR, "slide_consol_d2close_filter.png")
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    (bull_all, bull_filt, bull_unfilt, bull_bkts,
     bear_all, bear_filt, bear_unfilt, bear_bkts,
     n_bb, n_bc, n_sb, n_sc) = compute_data()
    make_slide(bull_all, bull_filt, bull_unfilt, bull_bkts,
               bear_all, bear_filt, bear_unfilt, bear_bkts,
               n_bb, n_bc, n_sb, n_sc)
    print("Done.")

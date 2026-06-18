"""
Consolidation + D2 close >90% of D0 range (bull) / <10% (bear)
D3 open-to-close returns: avg, median, distribution, win rate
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
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
BULL_CSV = os.path.join(OUTPUT_DIR, "r3000_bullish_day1to5.csv")
BEAR_CSV = os.path.join(OUTPUT_DIR, "r3000_bearish_day1to5.csv")


def run():
    bull = pd.read_csv(BULL_CSV)
    bear = pd.read_csv(BEAR_CSV)

    # ---- BULLISH ----
    b = bull.copy()
    b["d0_range"] = b["day0_high"] - b["day0_low"]
    b = b[b["d0_range"] > 0.001].copy()

    b_consol = b[
        (b["day1_low"] >= b["day0_low"]) &
        (b["day2_low"] >= b["day0_low"]) &
        (b["day1_close"] >= b["day0_open"]) &
        (b["day2_close"] >= b["day0_open"])
    ].copy()

    b_consol["d2_pos"] = (b_consol["day2_close"] - b_consol["day0_low"]) / b_consol["d0_range"]
    b_consol["max_high_d0d2"] = b_consol[["day0_high", "day1_high", "day2_high"]].max(axis=1)
    b_consol["d3_oc_pct"] = (b_consol["day3_close"] - b_consol["day3_open"]) / b_consol["day3_open"] * 100
    b_consol["d3_breakout"] = b_consol["day3_high"] > b_consol["max_high_d0d2"]

    b90 = b_consol[b_consol["d2_pos"] >= 0.90].copy()
    b90_all = b_consol.copy()  # for comparison

    # ---- BEARISH ----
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
    s_consol["d3_oc_pct"] = (s_consol["day3_close"] - s_consol["day3_open"]) / s_consol["day3_open"] * 100
    s_consol["d3_breakout"] = s_consol["day3_low"] < s_consol["min_low_d0d2"]

    s10 = s_consol[s_consol["d2_pos"] <= 0.10].copy()
    s10_all = s_consol.copy()

    # ---- PRINT STATS ----
    def print_stats(label, df, side):
        n = len(df)
        brk = df[df["d3_breakout"]]
        n_brk = len(brk)
        oc = df["d3_oc_pct"].dropna()
        oc_brk = brk["d3_oc_pct"].dropna()

        if side == "bull":
            win = (oc > 0).sum()
            win_brk = (oc_brk > 0).sum()
        else:
            win = (oc < 0).sum()
            win_brk = (oc_brk < 0).sum()

        print(f"\n{'='*70}")
        print(f"  {label}  (n={n:,})")
        print(f"{'='*70}")
        print(f"\n  ALL D3 bars (n={len(oc):,}):")
        print(f"    Mean O->C return:   {oc.mean():+.3f}%")
        print(f"    Median O->C return: {oc.median():+.3f}%")
        print(f"    Std dev:            {oc.std():.3f}%")
        print(f"    Win rate ({'C>O' if side=='bull' else 'C<O'}):     {win}/{len(oc)} = {win/len(oc)*100:.1f}%")
        print(f"    25th percentile:    {oc.quantile(0.25):+.3f}%")
        print(f"    75th percentile:    {oc.quantile(0.75):+.3f}%")
        print(f"    10th percentile:    {oc.quantile(0.10):+.3f}%")
        print(f"    90th percentile:    {oc.quantile(0.90):+.3f}%")

        print(f"\n  D3 BREAKOUT bars only (n={len(oc_brk):,}, {n_brk/n*100:.1f}% of total):")
        if len(oc_brk) > 0:
            print(f"    Mean O->C return:   {oc_brk.mean():+.3f}%")
            print(f"    Median O->C return: {oc_brk.median():+.3f}%")
            print(f"    Std dev:            {oc_brk.std():.3f}%")
            print(f"    Win rate ({'C>O' if side=='bull' else 'C<O'}):     {win_brk}/{len(oc_brk)} = {win_brk/len(oc_brk)*100:.1f}%")
            print(f"    25th percentile:    {oc_brk.quantile(0.25):+.3f}%")
            print(f"    75th percentile:    {oc_brk.quantile(0.75):+.3f}%")

        # Non-breakout
        non_brk = df[~df["d3_breakout"]]["d3_oc_pct"].dropna()
        if len(non_brk) > 0:
            if side == "bull":
                w_nb = (non_brk > 0).sum()
            else:
                w_nb = (non_brk < 0).sum()
            print(f"\n  D3 NON-BREAKOUT bars (n={len(non_brk):,}):")
            print(f"    Mean O->C return:   {non_brk.mean():+.3f}%")
            print(f"    Median O->C return: {non_brk.median():+.3f}%")
            print(f"    Win rate ({'C>O' if side=='bull' else 'C<O'}):     {w_nb}/{len(non_brk)} = {w_nb/len(non_brk)*100:.1f}%")

    print_stats("BULLISH: D2 close >=90% of D0 range", b90, "bull")
    print_stats("BULLISH: All consolidation (comparison)", b90_all, "bull")
    print_stats("BEARISH: D2 close <=10% of D0 range", s10, "bear")
    print_stats("BEARISH: All consolidation (comparison)", s10_all, "bear")

    # ---- PLOT ----
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle("D3 Open-to-Close Returns | Consolidation + Extreme D2 Close",
                 fontsize=18, fontweight="bold", color="white", y=0.98)

    def plot_hist(ax, data, title, color, side):
        data = data.dropna()
        data = data.clip(-15, 15)
        ax.set_facecolor("#111827")
        for spine in ax.spines.values():
            spine.set_color("#333355")

        bins = np.arange(-15, 15.5, 0.5)
        n_vals, bin_edges, patches = ax.hist(data, bins=bins, color=color, alpha=0.7,
                                              edgecolor="black", linewidth=0.3)
        # Color positive/negative differently
        for patch, left_edge in zip(patches, bin_edges[:-1]):
            if side == "bull":
                if left_edge >= 0:
                    patch.set_facecolor("#4ecca3")
                else:
                    patch.set_facecolor("#e74c3c")
            else:
                if left_edge <= 0:
                    patch.set_facecolor("#ff6b6b")
                else:
                    patch.set_facecolor("#e74c3c")

        ax.axvline(0, color="white", linewidth=1, alpha=0.5, linestyle="--")
        ax.axvline(data.mean(), color="#ffcc00", linewidth=2, linestyle="-", label=f"Mean: {data.mean():+.2f}%")
        ax.axvline(data.median(), color="#00ccff", linewidth=2, linestyle="--", label=f"Median: {data.median():+.2f}%")

        if side == "bull":
            wr = (data > 0).mean() * 100
        else:
            wr = (data < 0).mean() * 100

        ax.set_title(title, fontsize=13, fontweight="bold", color="white", pad=8)
        ax.set_xlabel("D3 Open-to-Close %", fontsize=10, color="#aaaaaa")
        ax.set_ylabel("Count", fontsize=10, color="#aaaaaa")
        ax.tick_params(colors="#aaaaaa")
        ax.legend(loc="upper right", fontsize=9, facecolor="#1a1a2e", edgecolor="#333355",
                  labelcolor="white")

        # Stats text box
        stats_text = f"n={len(data):,}\nWin: {wr:.1f}%\nStd: {data.std():.2f}%"
        ax.text(0.02, 0.95, stats_text, transform=ax.transAxes, fontsize=10,
                verticalalignment="top", color="white",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a1a2e", edgecolor="#333355"))

    # Bullish D2>=90%: all D3 bars
    plot_hist(axes[0, 0], b90["d3_oc_pct"],
              f"BULLISH D2>=90%: All D3 Bars (n={len(b90):,})", "#4ecca3", "bull")

    # Bullish D2>=90%: D3 breakout bars only
    b90_brk_oc = b90[b90["d3_breakout"]]["d3_oc_pct"]
    plot_hist(axes[0, 1], b90_brk_oc,
              f"BULLISH D2>=90%: D3 Breakout Bars Only (n={len(b90_brk_oc):,})", "#4ecca3", "bull")

    # Bearish D2<=10%: all D3 bars
    s10_oc_inv = -s10["d3_oc_pct"]  # invert for display consistency (positive = winning short)
    plot_hist(axes[1, 0], s10["d3_oc_pct"],
              f"BEARISH D2<=10%: All D3 Bars (n={len(s10):,})", "#ff6b6b", "bear")

    # Bearish D2<=10%: D3 breakout bars only
    s10_brk_oc = s10[s10["d3_breakout"]]["d3_oc_pct"]
    plot_hist(axes[1, 1], s10_brk_oc,
              f"BEARISH D2<=10%: D3 Breakout Bars Only (n={len(s10_brk_oc):,})", "#ff6b6b", "bear")

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    out = os.path.join(OUTPUT_DIR, "consol_d2_90pct_d3_returns.png")
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    run()
    print("Done.")

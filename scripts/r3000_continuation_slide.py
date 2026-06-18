"""
Russell 3000 - Bullish Earnings Gap Continuation Strategy Slide
================================================================
Strategy: Buy Day 1 Open, Stop at Day 0 Close
"If Day 1 never dips below Day 0 Close, it rips"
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
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
CACHE_CSV = os.path.join(OUTPUT_DIR, "r3000_bullish_day1to5.csv")


def main():
    df = pd.read_csv(CACHE_CSV)
    df = df.dropna(subset=["day1_open", "day1_close", "day1_high", "day1_low"])

    # Filter: top 1/3 close position
    d0_range = df["day0_high"] - df["day0_low"]
    df["day0_range_pos"] = (df["day0_close"] - df["day0_low"]) / d0_range.replace(0, np.nan)
    top = df[df["day0_range_pos"] > 0.667].copy()

    # Strategy: Buy Day 1 Open, Stop at Day 0 Close
    top["stop_price"] = top["day0_close"]
    top["stop_hit"] = top["day1_low"] <= top["stop_price"]
    stop_ret = (top["stop_price"] - top["day1_open"]) / top["day1_open"] * 100
    top["ret_no_stop"] = (top["day1_close"] - top["day1_open"]) / top["day1_open"] * 100
    top["ret_with_stop"] = np.where(top["stop_hit"], stop_ret, top["ret_no_stop"])
    top["winner"] = np.where(top["stop_hit"], False, top["day1_close"] > top["day1_open"])

    # Stats
    n_trades = len(top)
    n_stopped = top["stop_hit"].sum()
    n_not_stopped = n_trades - n_stopped
    winners = top["winner"].sum()
    wr = winners / n_trades * 100
    avg_ret = top["ret_with_stop"].mean()
    w_mask = top["winner"].astype(bool)
    avg_winner = top[w_mask]["ret_with_stop"].mean()
    avg_loser = top[~w_mask]["ret_with_stop"].mean()
    pf_w = top[w_mask]["ret_with_stop"].sum()
    pf_l = abs(top[~w_mask]["ret_with_stop"].sum())
    pf = pf_w / pf_l if pf_l > 0 else 999

    # Not-stopped subset
    ns = top[~top["stop_hit"]]
    ns_wr = (ns["day1_close"] > ns["day1_open"]).mean() * 100
    ns_avg = ns["ret_no_stop"].mean()
    ns_w = ns[ns["day1_close"] > ns["day1_open"]]["ret_no_stop"].sum()
    ns_l = abs(ns[ns["day1_close"] <= ns["day1_open"]]["ret_no_stop"].sum())
    ns_pf = ns_w / ns_l if ns_l > 0 else 999

    # Hold periods (not stopped only)
    hold_stats = []
    for label, col in [("Day 1", "day1_close"), ("Day 2", "day2_close"), ("Day 3", "day3_close"), ("Day 5", "day5_close")]:
        sub = ns.dropna(subset=[col])
        ret = (sub[col] - sub["day1_open"]) / sub["day1_open"] * 100
        wr_h = (ret > 0).mean() * 100
        hold_stats.append((label, len(sub), wr_h, ret.mean()))

    # --- CREATE SLIDE ---
    BG = "#181C20"
    CARD = "#23272E"
    GREEN = "#4CAF50"
    RED = "#EF5350"
    GOLD = "#FFD700"
    WHITE = "#FFFFFF"
    GRAY = "#B0B0B0"
    BLUE = "#42A5F5"

    fig = plt.figure(figsize=(16, 10), facecolor=BG)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.92, bottom=0.04)

    # Title
    fig.text(0.5, 0.96, "BULLISH EARNINGS GAP - DAY 1 CONTINUATION STRATEGY",
             ha="center", va="top", fontsize=20, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925, 'Russell 3000 | 10-Year Backtest | "If it holds Day 0 Close, it rips"',
             ha="center", va="top", fontsize=12, color=GRAY)

    # --- TOP LEFT: Setup Conditions ---
    ax1 = fig.add_axes([0.03, 0.55, 0.44, 0.33], facecolor=CARD)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("SETUP CONDITIONS", fontsize=13, fontweight="bold", color=GOLD, pad=10)

    conditions = [
        ("Gap", ">= +5% on earnings"),
        ("Day 0 Close", "> Day 0 Open (positive close)"),
        ("Volume", "> 2x 63-day average"),
        ("Day 0 Close Pos", "Top 1/3 of Day 0 range (near high)"),
    ]
    for i, (label, desc) in enumerate(conditions):
        y = 8.5 - i * 2.0
        ax1.text(0.5, y, f"{label}:", fontsize=11, fontweight="bold", color=GREEN, va="center")
        ax1.text(4.0, y, desc, fontsize=11, color=WHITE, va="center")

    ax1.text(0.5, 0.8, "ENTRY:", fontsize=10, fontweight="bold", color=BLUE, va="center")
    ax1.text(2.5, 0.8, "Buy Day 1 Open", fontsize=10, color=WHITE, va="center")
    ax1.text(5.5, 0.8, "STOP:", fontsize=10, fontweight="bold", color=RED, va="center")
    ax1.text(7.2, 0.8, "Day 0 Close", fontsize=10, color=WHITE, va="center")

    # --- TOP RIGHT: Key Insight ---
    ax2 = fig.add_axes([0.52, 0.55, 0.44, 0.33], facecolor=CARD)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("KEY INSIGHT", fontsize=13, fontweight="bold", color=GOLD, pad=10)

    ax2.text(5, 8.8, f"Total Qualifying Events: {n_trades:,}",
             fontsize=12, color=WHITE, ha="center", va="center")
    ax2.text(5, 7.2, f"Stopped Out (dips below Day 0 Close): {n_stopped:,} ({n_stopped/n_trades*100:.0f}%)",
             fontsize=10, color=RED, ha="center", va="center")
    ax2.text(5, 5.8, f"NOT Stopped (holds above Day 0 Close): {n_not_stopped:,} ({n_not_stopped/n_trades*100:.0f}%)",
             fontsize=10, color=GREEN, ha="center", va="center")

    ax2.text(5, 4.2, "--- When NOT stopped (holds D0 Close) ---",
             fontsize=10, color=GRAY, ha="center", va="center")
    ax2.text(5, 3.0, f"Win Rate: {ns_wr:.1f}%   |   Avg Return: +{ns_avg:.2f}%   |   PF: {ns_pf:.2f}",
             fontsize=12, fontweight="bold", color=GREEN, ha="center", va="center")
    ax2.text(5, 1.3, '"If Day 1 never dips below Day 0 Close,\ncontinuation is strong"',
             fontsize=10, fontweight="bold", color=GOLD, ha="center", va="center", style="italic")

    # --- BOTTOM LEFT: Overall Stats ---
    ax3 = fig.add_axes([0.03, 0.05, 0.28, 0.43], facecolor=CARD)
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.axis("off")
    ax3.set_title("OVERALL STATS (with stop)", fontsize=11, fontweight="bold", color=GOLD, pad=8)

    stats_lines = [
        (f"Trades: {n_trades:,}", WHITE),
        (f"Win Rate: {wr:.1f}%", WHITE),
        (f"Avg Return: {avg_ret:+.2f}%", GREEN if avg_ret > 0 else RED),
        (f"Avg Winner: {avg_winner:+.2f}%", GREEN),
        (f"Avg Loser: {avg_loser:.2f}%", RED),
        (f"Profit Factor: {pf:.2f}", GREEN if pf > 1 else RED),
        (f"Stop Hit Rate: {n_stopped/n_trades*100:.0f}%", GRAY),
    ]
    for i, (text, color) in enumerate(stats_lines):
        ax3.text(0.5, 9 - i * 1.25, text, fontsize=10, color=color, va="center")

    # --- BOTTOM MIDDLE: Hold Period ---
    ax4 = fig.add_axes([0.34, 0.05, 0.30, 0.43], facecolor=CARD)
    ax4.set_xlim(0, 10)
    ax4.set_ylim(0, 10)
    ax4.axis("off")
    ax4.set_title("HOLD PERIOD (not stopped only)", fontsize=11, fontweight="bold", color=GOLD, pad=8)

    ax4.text(1, 9.2, "Exit", fontsize=9, fontweight="bold", color=GRAY, va="center")
    ax4.text(3.5, 9.2, "N", fontsize=9, fontweight="bold", color=GRAY, va="center")
    ax4.text(5.5, 9.2, "WR", fontsize=9, fontweight="bold", color=GRAY, va="center")
    ax4.text(8, 9.2, "Avg Ret", fontsize=9, fontweight="bold", color=GRAY, va="center")

    for i, (label, n, wr_h, avg_h) in enumerate(hold_stats):
        y = 7.8 - i * 1.8
        ax4.text(1, y, label, fontsize=10, color=WHITE, va="center")
        ax4.text(3.5, y, f"{n:,}", fontsize=9, color=GRAY, va="center")
        ax4.text(5.5, y, f"{wr_h:.1f}%", fontsize=10, color=GREEN if wr_h > 50 else WHITE, va="center")
        ax4.text(8, y, f"{avg_h:+.2f}%", fontsize=10, color=GREEN if avg_h > 0 else RED, va="center")

    # --- BOTTOM RIGHT: Visual ---
    ax5 = fig.add_axes([0.67, 0.05, 0.30, 0.43], facecolor=CARD)
    ax5.set_xlim(0, 10)
    ax5.set_ylim(0, 10)
    ax5.axis("off")
    ax5.set_title("TRADE LOGIC", fontsize=11, fontweight="bold", color=GOLD, pad=8)

    # Day 0 candle (bullish, close near high)
    ax5.plot([3, 3], [2, 8.5], color=GREEN, linewidth=2)
    ax5.add_patch(plt.Rectangle((2.4, 3.5), 1.2, 4.5, facecolor=GREEN, edgecolor=GREEN, alpha=0.6))
    ax5.text(3, 1.5, "Day 0", fontsize=9, color=WHITE, ha="center")
    ax5.text(1.2, 8.5, "High", fontsize=8, color=GRAY, va="center")
    ax5.text(1.2, 2, "Low", fontsize=8, color=GRAY, va="center")
    ax5.text(1.2, 8.0, "Close", fontsize=8, color=GREEN, va="center")

    # Day 0 close line (stop level)
    ax5.plot([3.6, 9], [8.0, 8.0], color=GOLD, linewidth=1.5, linestyle="--", alpha=0.8)
    ax5.text(9.2, 8.0, "STOP\n(D0 Close)", fontsize=8, color=GOLD, ha="left", va="center")

    # Day 1 candle (holds above, continuation)
    ax5.plot([6.5, 6.5], [8.3, 9.5], color=GREEN, linewidth=2)
    ax5.add_patch(plt.Rectangle((5.9, 8.3), 1.2, 1.0, facecolor=GREEN, edgecolor=GREEN, alpha=0.6))
    ax5.text(6.5, 7.8, "Day 1", fontsize=9, color=WHITE, ha="center")

    # Entry arrow
    ax5.annotate("BUY\nOPEN", xy=(5.9, 8.3), xytext=(4.5, 6.5),
                fontsize=8, color=BLUE, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.5))

    outpath = os.path.join(OUTPUT_DIR, "r3000_bullish_continuation_slide.png")
    plt.savefig(outpath, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Slide saved to: {outpath}")
    plt.close()


if __name__ == "__main__":
    main()

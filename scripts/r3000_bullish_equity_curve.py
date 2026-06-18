"""
Russell 3000 - Bullish Earnings Gap: All Breakouts with Stop at Day 0 Close
=============================================================================
Strategy: Buy Day 1 Open, Stop at Day 0 Close, Exit Day 1 Close
ALL qualifying events (gap >= +5%, positive close Day 0, volume > 2x)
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
    print(f"Qualifying bullish events (gap>=5%, C>O, vol>2x): {len(df):,}")

    # Strategy: Buy Day 1 Open, Stop = Day 0 Close
    df["entry"] = df["day1_open"]
    df["stop_price"] = df["day0_close"]
    df["stop_hit"] = df["day1_low"] <= df["stop_price"]

    # Returns
    stop_ret = (df["stop_price"] - df["entry"]) / df["entry"] * 100
    hold_ret = (df["day1_close"] - df["entry"]) / df["entry"] * 100
    df["ret"] = np.where(df["stop_hit"], stop_ret, hold_ret)
    df["winner"] = df["ret"] > 0

    # Sort by date for equity curve
    df["date"] = pd.to_datetime(df["reaction_date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Stats
    n = len(df)
    n_stopped = df["stop_hit"].sum()
    n_winners = df["winner"].sum()
    wr = n_winners / n * 100
    avg_ret = df["ret"].mean()
    med_ret = df["ret"].median()
    avg_win = df[df["winner"]]["ret"].mean()
    avg_loss = df[~df["winner"]]["ret"].mean()
    pf_w = df[df["ret"] > 0]["ret"].sum()
    pf_l = abs(df[df["ret"] <= 0]["ret"].sum())
    pf = pf_w / pf_l if pf_l > 0 else 999
    cumul = df["ret"].sum()

    # Not-stopped subset
    ns = df[~df["stop_hit"]]
    ns_wr = (ns["ret"] > 0).mean() * 100
    ns_avg = ns["ret"].mean()
    ns_pf_w = ns[ns["ret"] > 0]["ret"].sum()
    ns_pf_l = abs(ns[ns["ret"] <= 0]["ret"].sum())
    ns_pf = ns_pf_w / ns_pf_l if ns_pf_l > 0 else 999

    print()
    print("=" * 70)
    print("STRATEGY: Buy Day 1 Open, Stop at Day 0 Close, Exit Day 1 Close")
    print("ALL qualifying events (no close-position filter)")
    print("=" * 70)
    print(f"  Trades:            {n:,}")
    print(f"  Stopped Out:       {n_stopped:,} ({n_stopped/n*100:.1f}%)")
    print(f"  Not Stopped:       {n - n_stopped:,} ({(n-n_stopped)/n*100:.1f}%)")
    print(f"  Winners:           {n_winners:,} ({wr:.1f}%)")
    print(f"  Avg Return:        {avg_ret:+.2f}%")
    print(f"  Median Return:     {med_ret:+.2f}%")
    print(f"  Avg Winner:        {avg_win:+.2f}%")
    print(f"  Avg Loser:         {avg_loss:.2f}%")
    print(f"  Profit Factor:     {pf:.2f}")
    print(f"  Cumulative Return: {cumul:+.1f}%")

    print()
    print("  --- When NOT stopped (holds above Day 0 Close) ---")
    print(f"  Trades:            {len(ns):,}")
    print(f"  Win Rate:          {ns_wr:.1f}%")
    print(f"  Avg Return:        {ns_avg:+.2f}%")
    print(f"  Profit Factor:     {ns_pf:.2f}")

    # Hold period analysis (not stopped only, hold to Day 2-5)
    print()
    print("  --- Hold Period (not stopped, from Day 1 Open) ---")
    for label, col in [("Day 1 Close", "day1_close"), ("Day 2 Close", "day2_close"),
                       ("Day 3 Close", "day3_close"), ("Day 5 Close", "day5_close")]:
        sub = ns.dropna(subset=[col])
        ret = (sub[col] - sub["entry"]) / sub["entry"] * 100
        h_wr = (ret > 0).mean() * 100
        h_pf_w = ret[ret > 0].sum()
        h_pf_l = abs(ret[ret <= 0].sum())
        h_pf = h_pf_w / h_pf_l if h_pf_l > 0 else 999
        print(f"  {label:<13} N={len(sub):,} | WR: {h_wr:.1f}% | Avg: {ret.mean():+.2f}% | PF: {h_pf:.2f}")

    # Equity curve
    df["cumul_ret"] = df["ret"].cumsum()

    # By year stats
    df["year"] = df["date"].dt.year
    print()
    print("  --- By Year ---")
    print(f"  {'Year':<6} {'N':<8} {'WR':<8} {'Avg Ret':<10} {'PF':<8} {'Cumul'}")
    print(f"  {'-'*50}")
    for yr, grp in df.groupby("year"):
        y_wr = grp["winner"].mean() * 100
        y_avg = grp["ret"].mean()
        y_pw = grp[grp["ret"] > 0]["ret"].sum()
        y_pl = abs(grp[grp["ret"] <= 0]["ret"].sum())
        y_pf = y_pw / y_pl if y_pl > 0 else 999
        y_cum = grp["ret"].sum()
        print(f"  {yr:<6} {len(grp):<8} {y_wr:<8.1f}% {y_avg:<10.2f}% {y_pf:<8.2f} {y_cum:+.1f}%")

    # --- DRAW EQUITY CURVE SLIDE ---
    BG = "#181C20"
    CARD = "#23272E"
    GREEN = "#4CAF50"
    RED = "#EF5350"
    GOLD = "#FFD700"
    WHITE = "#FFFFFF"
    GRAY = "#B0B0B0"
    BLUE = "#42A5F5"
    CYAN = "#00E5FF"

    fig = plt.figure(figsize=(16, 10), facecolor=BG)
    fig.subplots_adjust(left=0.06, right=0.96, top=0.88, bottom=0.32)

    # Title
    fig.text(0.5, 0.96, "BULLISH EARNINGS GAP - ALL BREAKOUTS",
             ha="center", va="top", fontsize=20, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925, "Buy Day 1 Open | Stop at Day 0 Close | Exit Day 1 Close | Russell 3000 10yr",
             ha="center", va="top", fontsize=12, color=GRAY)

    # Equity curve
    ax = fig.add_subplot(111)
    ax.set_facecolor(CARD)
    ax.plot(range(len(df)), df["cumul_ret"].values, color=CYAN, linewidth=1.2, alpha=0.9)
    ax.fill_between(range(len(df)), 0, df["cumul_ret"].values,
                    where=df["cumul_ret"].values >= 0, color=CYAN, alpha=0.1)
    ax.fill_between(range(len(df)), 0, df["cumul_ret"].values,
                    where=df["cumul_ret"].values < 0, color=RED, alpha=0.1)
    ax.axhline(0, color=GRAY, linewidth=0.5, alpha=0.5)

    # Year markers
    year_changes = df[df["year"] != df["year"].shift(1)].index
    for idx in year_changes:
        ax.axvline(idx, color=GRAY, linewidth=0.3, alpha=0.3)
        ax.text(idx, ax.get_ylim()[0] if ax.get_ylim()[0] != 0 else -5,
                str(df.loc[idx, "year"]), fontsize=7, color=GRAY, ha="center", va="top")

    ax.set_xlabel("Trade # (chronological)", fontsize=10, color=GRAY)
    ax.set_ylabel("Cumulative Return (%)", fontsize=10, color=GRAY)
    ax.tick_params(colors=GRAY, labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    ax.grid(axis="y", color=GRAY, alpha=0.2, linewidth=0.5)

    # Stats box bottom
    stats_text = (
        f"Trades: {n:,}  |  Stopped: {n_stopped/n*100:.0f}%  |  "
        f"Win Rate: {wr:.1f}%  |  Avg Ret: {avg_ret:+.2f}%  |  "
        f"PF: {pf:.2f}  |  Cumulative: {cumul:+.0f}%"
    )
    fig.text(0.5, 0.25, stats_text,
             ha="center", va="top", fontsize=11, color=WHITE,
             bbox=dict(boxstyle="round,pad=0.5", facecolor=CARD, edgecolor=CYAN, alpha=0.9))

    # Not-stopped stats
    ns_text = (
        f"When NOT stopped (holds D0 Close):  "
        f"N={len(ns):,}  |  WR: {ns_wr:.1f}%  |  Avg: {ns_avg:+.2f}%  |  PF: {ns_pf:.2f}"
    )
    fig.text(0.5, 0.19, ns_text,
             ha="center", va="top", fontsize=10, color=GREEN)

    # Conditions
    fig.text(0.5, 0.12, "Conditions: Gap >= +5%  |  Day 0 Close > Open  |  Volume > 2x avg",
             ha="center", va="top", fontsize=9, color=GRAY)

    # Key insight
    fig.text(0.5, 0.06,
             f"Key: {n_stopped/n*100:.0f}% get stopped (avg loss {avg_loss:.2f}%) but the "
             f"{(n-n_stopped)/n*100:.0f}% that hold show {ns_wr:.0f}% WR with {ns_avg:+.2f}% avg",
             ha="center", va="top", fontsize=10, fontweight="bold", color=GOLD)

    outpath = os.path.join(OUTPUT_DIR, "r3000_bullish_all_breakouts_equity.png")
    plt.savefig(outpath, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"\nSlide saved to: {outpath}")
    plt.close()


if __name__ == "__main__":
    main()

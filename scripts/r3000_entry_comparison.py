"""
Russell 3000 - Entry Level Comparison Analysis
================================================
Compares 3 entry methods for both longs and shorts:

LONGS (gap>=+5%, C>O, vol>2x, D0 close top 1/3):
  A) Buy Day 1 Open (if open > D0 close), stop D0 close
  B) Buy at D0 High breakout (or D1 open if gaps above D0 high), stop D0 close
     - If D1 high >= D0 high: entry = max(D0 high, D1 open), triggered
     - If D1 high < D0 high: no trade (never broke out)

SHORTS (gap<=-5%, C<O, vol>2x, D0 close bottom 1/3):
  A) Short Day 1 Open (if open < D0 close), stop D0 close
  B) Short at D0 Low breakdown (or D1 open if gaps below D0 low), stop D0 close
     - If D1 low <= D0 low: entry = min(D0 low, D1 open), triggered
     - If D1 low > D0 low: no trade (never broke down)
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
BULL_CSV = os.path.join(OUTPUT_DIR, "r3000_bullish_day1to5.csv")
BEAR_CSV = os.path.join(OUTPUT_DIR, "r3000_bearish_day1to5.csv")


def analyze_longs():
    df = pd.read_csv(BULL_CSV)
    df = df.dropna(subset=["day1_open", "day1_close", "day1_high", "day1_low"])

    # D0 close in top 1/3
    d0_range = df["day0_high"] - df["day0_low"]
    df["day0_range_pos"] = (df["day0_close"] - df["day0_low"]) / d0_range.replace(0, np.nan)
    df = df[df["day0_range_pos"] > 0.667].copy()
    print(f"LONGS - Qualifying (gap>=+5%, C>O, vol>2x, top 1/3): {len(df):,}")

    results = {}

    # --- METHOD A: Buy D1 Open, stop D0 Close ---
    # Valid if D1 open > D0 close (not gapped below stop)
    a = df[df["day1_open"] > df["day0_close"]].copy()
    a["entry"] = a["day1_open"]
    a["stop"] = a["day0_close"]
    a["stopped"] = a["day1_low"] <= a["stop"]
    stop_ret = (a["stop"] - a["entry"]) / a["entry"] * 100
    hold_ret = (a["day1_close"] - a["entry"]) / a["entry"] * 100
    a["ret"] = np.where(a["stopped"], stop_ret, hold_ret)
    a["risk_dist"] = (a["entry"] - a["stop"]) / a["entry"] * 100
    a["pos_size"] = (1.0 / a["risk_dist"].replace(0, np.nan)).clip(upper=10)
    a["port_ret"] = a["ret"] * a["pos_size"]
    results["A_open_above_close"] = a

    # --- METHOD B: Buy at D0 High breakout, stop D0 Close ---
    # Entry triggers only if D1 high >= D0 high (breakout happened)
    # Entry price = D0 high (limit order) OR D1 open if D1 opens above D0 high (gap breakout)
    b = df.copy()
    b["breakout_triggered"] = b["day1_high"] >= b["day0_high"]
    b = b[b["breakout_triggered"]].copy()
    # Entry: max(D0 high, D1 open) — if gaps above D0 high, enter at open; otherwise at D0 high
    b["entry"] = np.maximum(b["day0_high"], b["day1_open"])
    b["stop"] = b["day0_close"]

    # Stop check: did price go from entry back down to D0 close?
    # If entry is at D0 high (D1 opened below D0 high, then broke out):
    #   stop hit if D1 low <= D0 close (but D1 low might be BEFORE breakout)
    #   Conservative: since we use daily bars, if D1 low <= stop, we assume stopped
    # If entry is at D1 open (gapped above D0 high):
    #   stop hit if D1 low <= D0 close
    b["stopped"] = b["day1_low"] <= b["stop"]
    stop_ret_b = (b["stop"] - b["entry"]) / b["entry"] * 100
    hold_ret_b = (b["day1_close"] - b["entry"]) / b["entry"] * 100
    b["ret"] = np.where(b["stopped"], stop_ret_b, hold_ret_b)
    b["risk_dist"] = (b["entry"] - b["stop"]) / b["entry"] * 100
    b["pos_size"] = (1.0 / b["risk_dist"].replace(0, np.nan)).clip(upper=10)
    b["port_ret"] = b["ret"] * b["pos_size"]
    results["B_breakout_d0_high"] = b

    return results


def analyze_shorts():
    df = pd.read_csv(BEAR_CSV)
    df = df.dropna(subset=["day1_open", "day1_close", "day1_high", "day1_low"])

    # D0 close in bottom 1/3
    d0_range = df["day0_high"] - df["day0_low"]
    df["day0_range_pos"] = (df["day0_close"] - df["day0_low"]) / d0_range.replace(0, np.nan)
    df = df[df["day0_range_pos"] < 0.333].copy()
    print(f"SHORTS - Qualifying (gap<=-5%, C<O, vol>2x, bottom 1/3): {len(df):,}")

    results = {}

    # --- METHOD A: Short D1 Open, stop D0 Close ---
    # Valid if D1 open < D0 close (not gapped above stop)
    a = df[df["day1_open"] < df["day0_close"]].copy()
    a["entry"] = a["day1_open"]
    a["stop"] = a["day0_close"]
    a["stopped"] = a["day1_high"] >= a["stop"]
    stop_ret = (a["entry"] - a["stop"]) / a["entry"] * 100  # negative (loss)
    hold_ret = (a["entry"] - a["day1_close"]) / a["entry"] * 100  # positive if drops
    a["ret"] = np.where(a["stopped"], stop_ret, hold_ret)
    a["risk_dist"] = (a["stop"] - a["entry"]) / a["entry"] * 100
    a["pos_size"] = (1.0 / a["risk_dist"].replace(0, np.nan)).clip(upper=10)
    a["port_ret"] = a["ret"] * a["pos_size"]
    results["A_open_below_close"] = a

    # --- METHOD B: Short at D0 Low breakdown, stop D0 Close ---
    # Entry triggers only if D1 low <= D0 low (breakdown happened)
    # Entry price = min(D0 low, D1 open) — if gaps below D0 low, enter at open; otherwise at D0 low
    b = df.copy()
    b["breakdown_triggered"] = b["day1_low"] <= b["day0_low"]
    b = b[b["breakdown_triggered"]].copy()
    b["entry"] = np.minimum(b["day0_low"], b["day1_open"])
    b["stop"] = b["day0_close"]
    # Stop: D1 high >= D0 close
    b["stopped"] = b["day1_high"] >= b["stop"]
    stop_ret_b = (b["entry"] - b["stop"]) / b["entry"] * 100
    hold_ret_b = (b["entry"] - b["day1_close"]) / b["entry"] * 100
    b["ret"] = np.where(b["stopped"], stop_ret_b, hold_ret_b)
    b["risk_dist"] = (b["stop"] - b["entry"]) / b["entry"] * 100
    b["pos_size"] = (1.0 / b["risk_dist"].replace(0, np.nan)).clip(upper=10)
    b["port_ret"] = b["ret"] * b["pos_size"]
    results["B_breakdown_d0_low"] = b

    return results


def print_method_stats(trades, label):
    n = len(trades)
    if n == 0:
        print(f"  {label}: No trades")
        return

    winners = trades["ret"] > 0
    wr = winners.mean() * 100
    avg_ret = trades["ret"].mean()
    avg_win = trades[winners]["ret"].mean() if winners.any() else 0
    avg_loss = trades[~winners]["ret"].mean() if (~winners).any() else 0
    pf_w = trades[winners]["ret"].sum() if winners.any() else 0
    pf_l = abs(trades[~winners]["ret"].sum()) if (~winners).any() else 1
    pf = pf_w / pf_l if pf_l > 0 else 999
    n_stopped = trades["stopped"].sum()

    # Portfolio
    port_winners = trades["port_ret"] > 0
    port_pf_w = trades[port_winners]["port_ret"].sum() if port_winners.any() else 0
    port_pf_l = abs(trades[~port_winners]["port_ret"].sum()) if (~port_winners).any() else 1
    port_pf = port_pf_w / port_pf_l if port_pf_l > 0 else 999
    port_cumul = trades["port_ret"].sum()

    # Not stopped
    ns = trades[~trades["stopped"]]
    ns_wr = (ns["ret"] > 0).mean() * 100 if len(ns) > 0 else 0
    ns_avg = ns["ret"].mean() if len(ns) > 0 else 0

    print(f"\n  {label}")
    print(f"  {'-'*60}")
    print(f"  Trades:        {n:,}")
    print(f"  Stopped:       {n_stopped:,} ({n_stopped/n*100:.1f}%)")
    print(f"  Win Rate:      {wr:.1f}%")
    print(f"  Avg Return:    {avg_ret:+.3f}%")
    print(f"  Avg Winner:    {avg_win:+.2f}%")
    print(f"  Avg Loser:     {avg_loss:.2f}%")
    print(f"  Profit Factor: {pf:.2f}")
    print(f"  Cumulative:    {trades['ret'].sum():+.1f}%")
    print(f"  Avg Risk Dist: {trades['risk_dist'].mean():.2f}%")
    print(f"  --- 1% Risk ---")
    print(f"  Port PF:       {port_pf:.2f}")
    print(f"  Port Cumul:    {port_cumul:+.1f}%")
    print(f"  --- Not Stopped ---")
    print(f"  N: {len(ns):,} ({len(ns)/n*100:.1f}%) | WR: {ns_wr:.1f}% | Avg: {ns_avg:+.2f}%")


def main():
    print("=" * 70)
    print("  ENTRY LEVEL COMPARISON: Open vs Breakout/Breakdown")
    print("  Stop at Day 0 Close for all methods")
    print("=" * 70)
    print()

    # Longs
    long_results = analyze_longs()
    print()
    print("=" * 70)
    print("LONG COMPARISON")
    print("=" * 70)
    print_method_stats(long_results["A_open_above_close"],
                       "A) Buy D1 Open (if open > D0 Close)")
    print_method_stats(long_results["B_breakout_d0_high"],
                       "B) Buy at D0 High breakout (or open if gaps above)")

    # Shorts
    short_results = analyze_shorts()
    print()
    print("=" * 70)
    print("SHORT COMPARISON")
    print("=" * 70)
    print_method_stats(short_results["A_open_below_close"],
                       "A) Short D1 Open (if open < D0 Close)")
    print_method_stats(short_results["B_breakdown_d0_low"],
                       "B) Short at D0 Low breakdown (or open if gaps below)")

    # Summary comparison table
    print()
    print("=" * 70)
    print("SUMMARY COMPARISON")
    print("=" * 70)
    print()
    print(f"  {'Method':<45} {'N':<7} {'WR':<7} {'Avg':<8} {'PF':<6} {'Stop%':<7} {'1%Risk PF':<9} {'1%Cumul'}")
    print(f"  {'-'*95}")

    all_methods = [
        ("LONG A: Buy Open > D0 Close", long_results["A_open_above_close"]),
        ("LONG B: Buy D0 High Breakout", long_results["B_breakout_d0_high"]),
        ("SHORT A: Short Open < D0 Close", short_results["A_open_below_close"]),
        ("SHORT B: Short D0 Low Breakdown", short_results["B_breakdown_d0_low"]),
    ]

    for label, t in all_methods:
        n = len(t)
        wr = (t["ret"] > 0).mean() * 100
        avg = t["ret"].mean()
        pw = t[t["ret"] > 0]["ret"].sum()
        pl = abs(t[t["ret"] <= 0]["ret"].sum())
        pf = pw / pl if pl > 0 else 999
        stop_pct = t["stopped"].mean() * 100
        ppw = t[t["port_ret"] > 0]["port_ret"].sum()
        ppl = abs(t[t["port_ret"] <= 0]["port_ret"].sum())
        ppf = ppw / ppl if ppl > 0 else 999
        pcum = t["port_ret"].sum()
        print(f"  {label:<45} {n:<7,} {wr:<7.1f}% {avg:<8.3f}% {pf:<6.2f} {stop_pct:<7.1f}% {ppf:<9.2f} {pcum:+.0f}%")

    # Additional insight: what happens with method B when D1 opens above D0 high vs below?
    print()
    print("=" * 70)
    print("LONG B DETAIL: Gap-Up Breakout vs Intraday Breakout")
    print("=" * 70)
    b = long_results["B_breakout_d0_high"]
    gap_bo = b[b["day1_open"] >= b["day0_high"]]  # opened above D0 high (gap breakout)
    intra_bo = b[b["day1_open"] < b["day0_high"]]  # opened below D0 high, broke out intraday

    print(f"\n  Gap-Up Breakout (D1 opens >= D0 High): {len(gap_bo):,}")
    if len(gap_bo) > 0:
        g_wr = (gap_bo["ret"] > 0).mean() * 100
        g_avg = gap_bo["ret"].mean()
        g_pw = gap_bo[gap_bo["ret"] > 0]["ret"].sum()
        g_pl = abs(gap_bo[gap_bo["ret"] <= 0]["ret"].sum())
        g_pf = g_pw / g_pl if g_pl > 0 else 999
        g_stop = gap_bo["stopped"].mean() * 100
        print(f"    WR: {g_wr:.1f}% | Avg: {g_avg:+.3f}% | PF: {g_pf:.2f} | Stopped: {g_stop:.1f}%")
        ns = gap_bo[~gap_bo["stopped"]]
        if len(ns) > 0:
            print(f"    Not stopped: {len(ns):,} | WR: {(ns['ret']>0).mean()*100:.1f}% | Avg: {ns['ret'].mean():+.2f}%")

    print(f"\n  Intraday Breakout (D1 opens < D0 High, breaks out): {len(intra_bo):,}")
    if len(intra_bo) > 0:
        i_wr = (intra_bo["ret"] > 0).mean() * 100
        i_avg = intra_bo["ret"].mean()
        i_pw = intra_bo[intra_bo["ret"] > 0]["ret"].sum()
        i_pl = abs(intra_bo[intra_bo["ret"] <= 0]["ret"].sum())
        i_pf = i_pw / i_pl if i_pl > 0 else 999
        i_stop = intra_bo["stopped"].mean() * 100
        print(f"    WR: {i_wr:.1f}% | Avg: {i_avg:+.3f}% | PF: {i_pf:.2f} | Stopped: {i_stop:.1f}%")
        ns = intra_bo[~intra_bo["stopped"]]
        if len(ns) > 0:
            print(f"    Not stopped: {len(ns):,} | WR: {(ns['ret']>0).mean()*100:.1f}% | Avg: {ns['ret'].mean():+.2f}%")

    # Same for shorts
    print()
    print("=" * 70)
    print("SHORT B DETAIL: Gap-Down Breakdown vs Intraday Breakdown")
    print("=" * 70)
    bs = short_results["B_breakdown_d0_low"]
    gap_bd = bs[bs["day1_open"] <= bs["day0_low"]]  # opened below D0 low (gap breakdown)
    intra_bd = bs[bs["day1_open"] > bs["day0_low"]]  # opened above D0 low, broke down intraday

    print(f"\n  Gap-Down Breakdown (D1 opens <= D0 Low): {len(gap_bd):,}")
    if len(gap_bd) > 0:
        g_wr = (gap_bd["ret"] > 0).mean() * 100
        g_avg = gap_bd["ret"].mean()
        g_pw = gap_bd[gap_bd["ret"] > 0]["ret"].sum()
        g_pl = abs(gap_bd[gap_bd["ret"] <= 0]["ret"].sum())
        g_pf = g_pw / g_pl if g_pl > 0 else 999
        g_stop = gap_bd["stopped"].mean() * 100
        print(f"    WR: {g_wr:.1f}% | Avg: {g_avg:+.3f}% | PF: {g_pf:.2f} | Stopped: {g_stop:.1f}%")
        ns = gap_bd[~gap_bd["stopped"]]
        if len(ns) > 0:
            print(f"    Not stopped: {len(ns):,} | WR: {(ns['ret']>0).mean()*100:.1f}% | Avg: {ns['ret'].mean():+.2f}%")

    print(f"\n  Intraday Breakdown (D1 opens > D0 Low, breaks down): {len(intra_bd):,}")
    if len(intra_bd) > 0:
        i_wr = (intra_bd["ret"] > 0).mean() * 100
        i_avg = intra_bd["ret"].mean()
        i_pw = intra_bd[intra_bd["ret"] > 0]["ret"].sum()
        i_pl = abs(intra_bd[intra_bd["ret"] <= 0]["ret"].sum())
        i_pf = i_pw / i_pl if i_pl > 0 else 999
        i_stop = intra_bd["stopped"].mean() * 100
        print(f"    WR: {i_wr:.1f}% | Avg: {i_avg:+.3f}% | PF: {i_pf:.2f} | Stopped: {i_stop:.1f}%")
        ns = intra_bd[~intra_bd["stopped"]]
        if len(ns) > 0:
            print(f"    Not stopped: {len(ns):,} | WR: {(ns['ret']>0).mean()*100:.1f}% | Avg: {ns['ret'].mean():+.2f}%")


if __name__ == "__main__":
    main()

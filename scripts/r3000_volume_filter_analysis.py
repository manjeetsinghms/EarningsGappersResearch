"""
Russell 3000 - Volume Filter Analysis
=======================================
Same strategy (Buy/Short D1 Open, Stop D0 Close) filtered by avg daily volume.
Tests: All, >500K avg vol, >1M avg vol
"""

import os
import sys
import io
import pandas as pd
import numpy as np

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
BULL_CSV = os.path.join(OUTPUT_DIR, "r3000_bullish_day1to5.csv")
BEAR_CSV = os.path.join(OUTPUT_DIR, "r3000_bearish_day1to5.csv")


def run_strategy(df, side, slippage_on=True):
    """Run strategy, return stats dict or None."""
    if len(df) == 0:
        return None

    df = df.copy()
    if side == "long":
        d0_range = df["day0_high"] - df["day0_low"]
        df["day0_range_pos"] = (df["day0_close"] - df["day0_low"]) / d0_range.replace(0, np.nan)
        df = df[df["day0_range_pos"] > 0.667].copy()
        df = df[df["day1_open"] > df["day0_close"]].copy()
        if len(df) == 0:
            return None
        df["entry"] = df["day1_open"]
        df["stop"] = df["day0_close"]
        df["risk_dist"] = (df["entry"] - df["stop"]) / df["entry"] * 100
        df = df[df["risk_dist"] >= 0.5].copy()
        if len(df) == 0:
            return None

        if slippage_on:
            slip = np.where(df["volume_multiple"] >= 5, 0.05,
                   np.where(df["volume_multiple"] >= 3, 0.10, 0.15))
            slip = slip + np.where(df["entry"] < 5, 0.15,
                           np.where(df["entry"] < 10, 0.08,
                           np.where(df["entry"] < 20, 0.03, 0.0)))
            entry_adj = df["entry"].values * (1 + slip / 100)
            stop_exit = df["stop"].values * (1 - slip / 100)
            hold_exit = df["day1_close"].values * (1 - slip / 100)
        else:
            entry_adj = df["entry"].values
            stop_exit = df["stop"].values
            hold_exit = df["day1_close"].values
            slip = np.zeros(len(df))

        df["stopped"] = df["day1_low"].values <= df["stop"].values
        df["ret"] = np.where(df["stopped"],
                             (stop_exit - entry_adj) / entry_adj * 100,
                             (hold_exit - entry_adj) / entry_adj * 100)
        df["slip"] = slip

    else:  # short
        d0_range = df["day0_high"] - df["day0_low"]
        df["day0_range_pos"] = (df["day0_close"] - df["day0_low"]) / d0_range.replace(0, np.nan)
        df = df[df["day0_range_pos"] < 0.333].copy()
        df = df[df["day1_open"] < df["day0_close"]].copy()
        if len(df) == 0:
            return None
        df["entry"] = df["day1_open"]
        df["stop"] = df["day0_close"]
        df["risk_dist"] = (df["stop"] - df["entry"]) / df["entry"] * 100
        df = df[df["risk_dist"] >= 0.5].copy()
        if len(df) == 0:
            return None

        if slippage_on:
            slip = np.where(df["volume_multiple"] >= 5, 0.05,
                   np.where(df["volume_multiple"] >= 3, 0.10, 0.15))
            slip = slip + np.where(df["entry"] < 5, 0.15,
                           np.where(df["entry"] < 10, 0.08,
                           np.where(df["entry"] < 20, 0.03, 0.0)))
            entry_adj = df["entry"].values * (1 - slip / 100)
            stop_exit = df["stop"].values * (1 + slip / 100)
            hold_exit = df["day1_close"].values * (1 + slip / 100)
        else:
            entry_adj = df["entry"].values
            stop_exit = df["stop"].values
            hold_exit = df["day1_close"].values
            slip = np.zeros(len(df))

        df["stopped"] = df["day1_high"].values >= df["stop"].values
        df["ret"] = np.where(df["stopped"],
                             (entry_adj - stop_exit) / entry_adj * 100,
                             (entry_adj - hold_exit) / entry_adj * 100)
        df["slip"] = slip

    # Position sizing
    df["pos_size"] = (1.0 / df["risk_dist"]).clip(upper=5.0)
    df["port_ret"] = df["ret"] * df["pos_size"]

    # Compute stats
    n_t = len(df)
    n_stop = int(df["stopped"].sum())
    winners = df["ret"] > 0
    wr = winners.mean() * 100
    avg_ret = df["ret"].mean()
    avg_win = df[winners]["ret"].mean() if winners.any() else 0
    avg_loss = df[~winners]["ret"].mean() if (~winners).any() else 0
    pw = df[winners]["ret"].sum() if winners.any() else 0
    pl = abs(df[~winners]["ret"].sum()) if (~winners).any() else 1
    pf = pw / pl if pl > 0 else 999

    ppw = df[df["port_ret"] > 0]["port_ret"].sum()
    ppl = abs(df[df["port_ret"] <= 0]["port_ret"].sum())
    ppf = ppw / ppl if ppl > 0 else 999
    pcum = df["port_ret"].sum()
    eq = df["port_ret"].cumsum()
    max_dd = (eq - eq.cummax()).min()

    ns = df[~df["stopped"]]
    ns_wr = (ns["ret"] > 0).mean() * 100 if len(ns) > 0 else 0
    ns_avg = ns["ret"].mean() if len(ns) > 0 else 0

    return {
        "n": n_t, "stop_pct": n_stop / n_t * 100,
        "wr": wr, "avg_ret": avg_ret, "avg_win": avg_win, "avg_loss": avg_loss,
        "pf": pf, "cumul_raw": df["ret"].sum(),
        "port_pf": ppf, "port_cumul": pcum, "max_dd": max_dd,
        "ns_n": len(ns), "ns_pct": len(ns) / n_t * 100, "ns_wr": ns_wr, "ns_avg": ns_avg,
        "avg_risk_dist": df["risk_dist"].mean(), "avg_slip": df["slip"].mean(),
    }


def print_row(label, r):
    if r is None:
        print(f"  {label:<24} NO TRADES")
        return
    print(f"  {label:<24} {r['n']:<6,} {r['wr']:<6.1f}% {r['avg_ret']:+7.3f}% "
          f"{r['pf']:<5.2f} {r['stop_pct']:<5.0f}% {r['port_pf']:<6.2f} "
          f"{r['port_cumul']:+8.1f}% {r['max_dd']:+7.1f}%  "
          f"{r['ns_n']:<5} {r['ns_wr']:<5.1f}% {r['ns_avg']:+.2f}%")


def main():
    bull = pd.read_csv(BULL_CSV)
    bear = pd.read_csv(BEAR_CSV)
    bull = bull.dropna(subset=["day1_open", "day1_close", "day1_high", "day1_low"])
    bear = bear.dropna(subset=["day1_open", "day1_close", "day1_high", "day1_low"])

    # Compute avg volume
    bull["avg_vol"] = bull["day0_volume"] / bull["volume_multiple"]
    bear["avg_vol"] = bear["day0_volume"] / bear["volume_multiple"]

    vol_filters = [
        ("All stocks", 0),
        ("Avg Vol > 500K", 500000),
        ("Avg Vol > 1M", 1000000),
    ]

    print("=" * 100)
    print("  VOLUME FILTER ANALYSIS - Strategy: D1 Open, Stop D0 Close, w/ Slippage")
    print("  Min risk dist: 0.5% | Max leverage: 5x | Slippage by liquidity+price")
    print("=" * 100)

    # LONGS
    print()
    print("=" * 100)
    print("  LONG STRATEGY (gap>=+5%, C>O, vol>2x, D0 close top 1/3)")
    print("=" * 100)
    header = f"  {'Filter':<24} {'N':<6} {'WR':<6} {'AvgRet':<8} {'PF':<5} {'Stp%':<5} {'PrtPF':<6} {'PrtCum':<9} {'MaxDD':<8}  {'NS_N':<5} {'NS_WR':<5} {'NS_Avg'}"
    print(header)
    print(f"  {'-'*95}")

    for label, vol_min in vol_filters:
        bf = bull[bull["avg_vol"] >= vol_min].copy() if vol_min > 0 else bull.copy()
        r = run_strategy(bf, "long", slippage_on=True)
        print_row(label, r)

    # No slippage for comparison
    print(f"  {'-'*95}")
    print("  (No slippage comparison):")
    for label, vol_min in vol_filters:
        bf = bull[bull["avg_vol"] >= vol_min].copy() if vol_min > 0 else bull.copy()
        r = run_strategy(bf, "long", slippage_on=False)
        print_row(f"{label} (no slip)", r)

    # SHORTS
    print()
    print("=" * 100)
    print("  SHORT STRATEGY (gap<=-5%, C<O, vol>2x, D0 close bottom 1/3)")
    print("=" * 100)
    print(header)
    print(f"  {'-'*95}")

    for label, vol_min in vol_filters:
        bf = bear[bear["avg_vol"] >= vol_min].copy() if vol_min > 0 else bear.copy()
        r = run_strategy(bf, "short", slippage_on=True)
        print_row(label, r)

    print(f"  {'-'*95}")
    print("  (No slippage comparison):")
    for label, vol_min in vol_filters:
        bf = bear[bear["avg_vol"] >= vol_min].copy() if vol_min > 0 else bear.copy()
        r = run_strategy(bf, "short", slippage_on=False)
        print_row(f"{label} (no slip)", r)

    # Price filter analysis
    print()
    print("=" * 100)
    print("  BONUS: PRICE FILTER (stocks > $10 only, avg vol > 500K)")
    print("=" * 100)
    print(header)
    print(f"  {'-'*95}")

    bull_hq = bull[(bull["avg_vol"] >= 500000) & (bull["day1_open"] >= 10)].copy()
    bear_hq = bear[(bear["avg_vol"] >= 500000) & (bear["day1_open"] >= 10)].copy()
    r = run_strategy(bull_hq, "long", slippage_on=True)
    print_row("LONG >$10, >500K vol", r)
    r = run_strategy(bear_hq, "short", slippage_on=True)
    print_row("SHORT >$10, >500K vol", r)

    bull_hq2 = bull[(bull["avg_vol"] >= 1000000) & (bull["day1_open"] >= 10)].copy()
    bear_hq2 = bear[(bear["avg_vol"] >= 1000000) & (bear["day1_open"] >= 10)].copy()
    r = run_strategy(bull_hq2, "long", slippage_on=True)
    print_row("LONG >$10, >1M vol", r)
    r = run_strategy(bear_hq2, "short", slippage_on=True)
    print_row("SHORT >$10, >1M vol", r)


if __name__ == "__main__":
    main()

"""
Russell 3000 - Pullback Buy Strategy at Lower 1/3 of Day 0 Range
================================================================
Strategy: On Day 1, buy if price pulls back to lower 1/3 of Day 0 range.
Stop: Below Day 0 low.
Exit: Day 1 close (and extended holds to Day 2, 3, 5).

Qualifying: gap >= +5%, positive close Day 0, volume > 2x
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
CACHE_CSV = os.path.join(OUTPUT_DIR, "r3000_bullish_day1to5.csv")


def main():
    df = pd.read_csv(CACHE_CSV)
    df = df.dropna(subset=["day1_open", "day1_close", "day1_high", "day1_low"])
    print(f"Total qualifying events (gap>=5%, C>O, vol>2x): {len(df):,}")

    # Entry level = lower 1/3 of Day 0 range
    df["day0_range"] = df["day0_high"] - df["day0_low"]
    df["entry_price"] = df["day0_low"] + df["day0_range"] * (1 / 3)
    df["stop_price"] = df["day0_low"]

    # Did Day 1 hit our entry? (Day 1 low <= entry price)
    df["entry_hit"] = df["day1_low"] <= df["entry_price"]
    triggered = df[df["entry_hit"]].copy()
    print(f"Day 1 hit lower 1/3 level (entry triggered): {len(triggered):,} ({len(triggered)/len(df)*100:.1f}%)")

    # Did stop get hit? Day 1 low <= Day 0 low
    triggered["stop_hit"] = triggered["day1_low"] <= triggered["stop_price"]
    stopped = triggered[triggered["stop_hit"]]
    not_stopped = triggered[~triggered["stop_hit"]]
    print(f"  Stop hit (Day1 low <= Day0 low): {len(stopped):,} ({len(stopped)/len(triggered)*100:.1f}%)")
    print(f"  Not stopped out: {len(not_stopped):,} ({len(not_stopped)/len(triggered)*100:.1f}%)")

    # Returns
    triggered["ret_no_stop"] = (triggered["day1_close"] - triggered["entry_price"]) / triggered["entry_price"] * 100
    triggered["ret_with_stop"] = np.where(
        triggered["stop_hit"],
        (triggered["stop_price"] - triggered["entry_price"]) / triggered["entry_price"] * 100,
        (triggered["day1_close"] - triggered["entry_price"]) / triggered["entry_price"] * 100,
    )
    triggered["winner_no_stop"] = triggered["day1_close"] > triggered["entry_price"]
    triggered["winner_with_stop"] = np.where(triggered["stop_hit"], False, triggered["day1_close"] > triggered["entry_price"])

    print()
    print("=" * 70)
    print("STRATEGY: Buy at lower 1/3 of Day 0 range on Day 1")
    print("=" * 70)

    # --- WITHOUT STOP ---
    print()
    print("--- WITHOUT STOP ---")
    winners_ns = triggered["winner_no_stop"].sum()
    wr_ns = winners_ns / len(triggered) * 100
    print(f"  Trades triggered:  {len(triggered):,}")
    print(f"  Winners (C>entry): {winners_ns:,} ({wr_ns:.1f}%)")
    print(f"  Losers:            {len(triggered)-winners_ns:,} ({100-wr_ns:.1f}%)")
    print(f"  Avg return:        {triggered['ret_no_stop'].mean():.2f}%")
    print(f"  Median return:     {triggered['ret_no_stop'].median():.2f}%")
    w_ns = triggered[triggered["winner_no_stop"]]
    l_ns = triggered[~triggered["winner_no_stop"]]
    print(f"  Avg winner:        {w_ns['ret_no_stop'].mean():.2f}%")
    print(f"  Avg loser:         {l_ns['ret_no_stop'].mean():.2f}%")
    pf_w = w_ns["ret_no_stop"].sum()
    pf_l = abs(l_ns["ret_no_stop"].sum())
    print(f"  Profit factor:     {pf_w/pf_l:.2f}" if pf_l > 0 else "  Profit factor: inf")

    # --- WITH STOP ---
    print()
    print("--- WITH STOP AT DAY 0 LOW ---")
    winners_ws = triggered["winner_with_stop"].sum()
    wr_ws = winners_ws / len(triggered) * 100
    losers_ws = len(triggered) - winners_ws
    print(f"  Trades triggered:  {len(triggered):,}")
    print(f"  Winners (C>entry): {winners_ws:,} ({wr_ws:.1f}%)")
    print(f"  Stopped out:       {len(stopped):,} ({len(stopped)/len(triggered)*100:.1f}%)")
    print(f"  Closed below entry:{losers_ws - len(stopped):,}")
    print(f"  Avg return:        {triggered['ret_with_stop'].mean():.2f}%")
    print(f"  Median return:     {triggered['ret_with_stop'].median():.2f}%")
    w_ws = triggered[triggered["winner_with_stop"].astype(bool)]
    l_ws = triggered[~triggered["winner_with_stop"].astype(bool)]
    print(f"  Avg winner:        {w_ws['ret_with_stop'].mean():.2f}%")
    print(f"  Avg loser:         {l_ws['ret_with_stop'].mean():.2f}%")
    avg_stop_loss = triggered[triggered["stop_hit"]]["ret_with_stop"].mean()
    print(f"  Avg stop loss:     {avg_stop_loss:.2f}% (fixed)")
    pf_w2 = w_ws["ret_with_stop"].sum()
    pf_l2 = abs(l_ws["ret_with_stop"].sum())
    print(f"  Profit factor:     {pf_w2/pf_l2:.2f}" if pf_l2 > 0 else "  Profit factor: inf")

    avg_risk = abs(triggered["entry_price"] - triggered["stop_price"]).mean()
    avg_entry = triggered["entry_price"].mean()
    print(f"  Avg risk (entry-stop): {avg_risk/avg_entry*100:.2f}% of price")

    # --- BREAKDOWN BY GAP SIZE ---
    print()
    print("--- BREAKDOWN BY GAP SIZE (with stop) ---")
    gap_bins = [5, 7, 10, 15, 20, 100]
    gap_labels = ["5-7%", "7-10%", "10-15%", "15-20%", "20%+"]
    triggered["gap_bucket"] = pd.cut(triggered["gap_pct"], bins=gap_bins, labels=gap_labels, include_lowest=True)
    print(f"  {'Gap':<10} {'Trades':<10} {'WinRate':<10} {'AvgRet':<10} {'PF':<8}")
    print(f"  {'-'*48}")
    for bucket in gap_labels:
        sub = triggered[triggered["gap_bucket"] == bucket]
        if len(sub) == 0:
            continue
        sw = sub["winner_with_stop"].sum()
        swr = sw / len(sub) * 100
        sr = sub["ret_with_stop"].mean()
        spf_w = sub[sub["winner_with_stop"].astype(bool)]["ret_with_stop"].sum()
        spf_l = abs(sub[~sub["winner_with_stop"].astype(bool)]["ret_with_stop"].sum())
        spf = spf_w / spf_l if spf_l > 0 else 999
        print(f"  {bucket:<10} {len(sub):<10,} {swr:<10.1f}% {sr:<10.2f}% {spf:<8.2f}")

    # --- BREAKDOWN BY VOLUME ---
    print()
    print("--- BREAKDOWN BY VOLUME MULTIPLE (with stop) ---")
    vol_bins = [2, 3, 4, 5, 7, 100]
    vol_labels = ["2-3x", "3-4x", "4-5x", "5-7x", "7x+"]
    triggered["vol_bucket"] = pd.cut(triggered["volume_multiple"], bins=vol_bins, labels=vol_labels, include_lowest=True)
    print(f"  {'Vol':<10} {'Trades':<10} {'WinRate':<10} {'AvgRet':<10} {'PF':<8}")
    print(f"  {'-'*48}")
    for bucket in vol_labels:
        sub = triggered[triggered["vol_bucket"] == bucket]
        if len(sub) == 0:
            continue
        sw = sub["winner_with_stop"].sum()
        swr = sw / len(sub) * 100
        sr = sub["ret_with_stop"].mean()
        spf_w = sub[sub["winner_with_stop"].astype(bool)]["ret_with_stop"].sum()
        spf_l = abs(sub[~sub["winner_with_stop"].astype(bool)]["ret_with_stop"].sum())
        spf = spf_w / spf_l if spf_l > 0 else 999
        print(f"  {bucket:<10} {len(sub):<10,} {swr:<10.1f}% {sr:<10.2f}% {spf:<8.2f}")

    # --- DAY 0 CLOSE POSITION ---
    print()
    print("--- DAY 0 CLOSE POSITION (with stop) ---")
    triggered["day0_range_pos"] = (triggered["day0_close"] - triggered["day0_low"]) / (
        triggered["day0_high"] - triggered["day0_low"]
    ).replace(0, np.nan)
    range_bins = [-0.001, 0.333, 0.667, 1.001]
    range_labels = ["Bottom 1/3", "Middle 1/3", "Top 1/3"]
    triggered["range_third"] = pd.cut(triggered["day0_range_pos"], bins=range_bins, labels=range_labels, include_lowest=True)
    print(f"  {'Day0 Close':<14} {'Trades':<10} {'WinRate':<10} {'AvgRet':<10} {'PF':<8}")
    print(f"  {'-'*52}")
    for bucket in range_labels:
        sub = triggered[triggered["range_third"] == bucket]
        if len(sub) == 0:
            continue
        sw = sub["winner_with_stop"].sum()
        swr = sw / len(sub) * 100
        sr = sub["ret_with_stop"].mean()
        spf_w = sub[sub["winner_with_stop"].astype(bool)]["ret_with_stop"].sum()
        spf_l = abs(sub[~sub["winner_with_stop"].astype(bool)]["ret_with_stop"].sum())
        spf = spf_w / spf_l if spf_l > 0 else 999
        print(f"  {bucket:<14} {len(sub):<10,} {swr:<10.1f}% {sr:<10.2f}% {spf:<8.2f}")

    # --- HOLD PERIOD COMPARISON ---
    print()
    print("--- HOLD PERIOD COMPARISON (with stop at Day 0 low) ---")
    print("  (Stop checked on Day 1 only; if not stopped, hold to exit day close)")
    for hold_day, col in [("Day1 Close", "day1_close"), ("Day2 Close", "day2_close"), ("Day3 Close", "day3_close"), ("Day5 Close", "day5_close")]:
        sub = triggered.dropna(subset=[col]).copy()
        sub_ret = np.where(
            sub["stop_hit"],
            (sub["stop_price"] - sub["entry_price"]) / sub["entry_price"] * 100,
            (sub[col] - sub["entry_price"]) / sub["entry_price"] * 100,
        )
        sub_win = np.where(sub["stop_hit"], False, sub[col] > sub["entry_price"])
        wr = sub_win.sum() / len(sub) * 100
        avg_r = sub_ret.mean()
        pf_w_h = sub_ret[sub_win.astype(bool)].sum()
        pf_l_h = abs(sub_ret[~sub_win.astype(bool)].sum())
        pf_h = pf_w_h / pf_l_h if pf_l_h > 0 else 999
        print(f"  {hold_day:<12} Trades: {len(sub):,} | WR: {wr:.1f}% | Avg Ret: {avg_r:.2f}% | PF: {pf_h:.2f}")

    # --- EPS FACTOR ---
    print()
    print("--- EPS BEAT vs MISS (with stop) ---")
    eps_valid = triggered.dropna(subset=["actual_eps", "consensus_eps"])
    eps_beat = eps_valid[eps_valid["actual_eps"] > eps_valid["consensus_eps"]]
    eps_miss = eps_valid[eps_valid["actual_eps"] < eps_valid["consensus_eps"]]
    for label, sub in [("EPS Beat", eps_beat), ("EPS Miss", eps_miss)]:
        if len(sub) == 0:
            continue
        sw = sub["winner_with_stop"].sum()
        swr = sw / len(sub) * 100
        sr = sub["ret_with_stop"].mean()
        spf_w = sub[sub["winner_with_stop"].astype(bool)]["ret_with_stop"].sum()
        spf_l = abs(sub[~sub["winner_with_stop"].astype(bool)]["ret_with_stop"].sum())
        spf = spf_w / spf_l if spf_l > 0 else 999
        print(f"  {label:<10} Trades: {len(sub):,} | WR: {swr:.1f}% | Avg Ret: {sr:.2f}% | PF: {spf:.2f}")


if __name__ == "__main__":
    main()

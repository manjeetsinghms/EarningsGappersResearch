"""
Russell 3000 Day 0 (Earnings Reaction Day) Analysis
====================================================
Day 0 = same day for AM earnings, next trading day for PM earnings.
Uses saved r3000_earnings_gappers.csv — no external data fetching.

Answers:
1) How many gapped up/down +-3% and +-5%?
2) How many Day 0 winners (close > open for longs, close < open for shorts)?
3) Gap-up on EPS MISS — count and win rate?
4) Gap-down on EPS BEAT — count and win rate?
5) AM vs PM comparison of Day 0 stats?
"""

import os
import sys
import io
import pandas as pd
import numpy as np

# Fix Windows console encoding
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
GAPPER_CSV = os.path.join(OUTPUT_DIR, "r3000_earnings_gappers.csv")


def load_data():
    if not os.path.exists(GAPPER_CSV):
        print(f"ERROR: Gapper database not found: {GAPPER_CSV}")
        sys.exit(1)
    df = pd.read_csv(GAPPER_CSV)
    print(f"Loaded {len(df):,} events from gapper database")
    # Drop rows missing OHLC
    df = df.dropna(subset=["reaction_day_open", "reaction_day_close"])
    print(f"Events with valid Day 0 OHLC: {len(df):,}")
    return df


def day0_winner_long(row):
    """Long winner: close > open on Day 0"""
    return row["reaction_day_close"] > row["reaction_day_open"]


def day0_winner_short(row):
    """Short winner: close < open on Day 0"""
    return row["reaction_day_close"] < row["reaction_day_open"]


def day0_return_long(row):
    """Long return: (close - open) / open"""
    if row["reaction_day_open"] == 0:
        return 0
    return (row["reaction_day_close"] - row["reaction_day_open"]) / row["reaction_day_open"] * 100


def day0_return_short(row):
    """Short return: (open - close) / open"""
    if row["reaction_day_open"] == 0:
        return 0
    return (row["reaction_day_open"] - row["reaction_day_close"]) / row["reaction_day_open"] * 100


def print_section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def analyze_threshold(df, threshold, lines):
    pct = f"{threshold}%"
    lines.append(f"\n{'#'*70}")
    lines.append(f"#  GAP THRESHOLD: +/-{pct}")
    lines.append(f"{'#'*70}")

    # Split into gap-up and gap-down
    gap_up = df[df["gap_pct"] >= threshold].copy()
    gap_down = df[df["gap_pct"] <= -threshold].copy()

    # --- QUESTION 1: Counts ---
    lines.append(f"\n{'-'*70}")
    lines.append(f"  Q1: How many gapped +/-{pct}?")
    lines.append(f"{'-'*70}")
    lines.append(f"  Gap UP  >= +{pct}: {len(gap_up):,} events")
    lines.append(f"  Gap DOWN <= -{pct}: {len(gap_down):,} events")
    lines.append(f"  Total:             {len(gap_up) + len(gap_down):,} events")

    # ---QUESTION 2: Day 0 Winners ---
    lines.append(f"\n{'-'*70}")
    lines.append(f"  Q2: Day 0 Winners (Long: C>O | Short: C<O)")
    lines.append(f"{'-'*70}")

    # Longs (gap-up)
    gap_up["is_winner"] = gap_up.apply(day0_winner_long, axis=1)
    gap_up["day0_ret"] = gap_up.apply(day0_return_long, axis=1)
    long_winners = gap_up["is_winner"].sum()
    long_wr = long_winners / len(gap_up) * 100 if len(gap_up) > 0 else 0
    long_avg_ret = gap_up["day0_ret"].mean()

    lines.append(f"\n  LONGS (gap up >= +{pct}):")
    lines.append(f"    Total events:   {len(gap_up):,}")
    lines.append(f"    Winners (C>O):  {long_winners:,}")
    lines.append(f"    Losers (C<=O):  {len(gap_up) - long_winners:,}")
    lines.append(f"    Win Rate:       {long_wr:.1f}%")
    lines.append(f"    Avg Day0 Ret:   {long_avg_ret:.2f}%")
    lines.append(f"    Median Day0 Ret:{gap_up['day0_ret'].median():.2f}%")

    # Shorts (gap-down)
    gap_down["is_winner"] = gap_down.apply(day0_winner_short, axis=1)
    gap_down["day0_ret"] = gap_down.apply(day0_return_short, axis=1)
    short_winners = gap_down["is_winner"].sum()
    short_wr = short_winners / len(gap_down) * 100 if len(gap_down) > 0 else 0
    short_avg_ret = gap_down["day0_ret"].mean()

    lines.append(f"\n  SHORTS (gap down <= -{pct}):")
    lines.append(f"    Total events:   {len(gap_down):,}")
    lines.append(f"    Winners (C<O):  {short_winners:,}")
    lines.append(f"    Losers (C>=O):  {len(gap_down) - short_winners:,}")
    lines.append(f"    Win Rate:       {short_wr:.1f}%")
    lines.append(f"    Avg Day0 Ret:   {short_avg_ret:.2f}%")
    lines.append(f"    Median Day0 Ret:{gap_down['day0_ret'].median():.2f}%")

    # ---QUESTION 3: Gap UP on EPS MISS ---
    lines.append(f"\n{'-'*70}")
    lines.append(f"  Q3: Gap UP >= +{pct} on EPS MISS (actual < consensus)")
    lines.append(f"{'-'*70}")

    # Need valid EPS data
    gap_up_eps = gap_up.dropna(subset=["actual_eps", "consensus_eps"])
    eps_miss_up = gap_up_eps[gap_up_eps["actual_eps"] < gap_up_eps["consensus_eps"]]
    miss_up_winners = eps_miss_up["is_winner"].sum() if len(eps_miss_up) > 0 else 0
    miss_up_wr = miss_up_winners / len(eps_miss_up) * 100 if len(eps_miss_up) > 0 else 0

    lines.append(f"  Gap-ups with valid EPS data: {len(gap_up_eps):,}")
    lines.append(f"  Gap-ups on EPS MISS:         {len(eps_miss_up):,} ({len(eps_miss_up)/len(gap_up_eps)*100:.1f}% of gap-ups)" if len(gap_up_eps) > 0 else "  Gap-ups on EPS MISS: 0")
    lines.append(f"  Day 0 Winners (C>O):         {miss_up_winners:,}")
    lines.append(f"  Win Rate:                    {miss_up_wr:.1f}%")
    if len(eps_miss_up) > 0:
        lines.append(f"  Avg Day0 Return:             {eps_miss_up['day0_ret'].mean():.2f}%")
        lines.append(f"  Median Day0 Return:          {eps_miss_up['day0_ret'].median():.2f}%")

    # Compare to gap-up on EPS BEAT
    eps_beat_up = gap_up_eps[gap_up_eps["actual_eps"] >= gap_up_eps["consensus_eps"]]
    beat_up_wr = eps_beat_up["is_winner"].sum() / len(eps_beat_up) * 100 if len(eps_beat_up) > 0 else 0
    lines.append(f"\n  For comparison — Gap UP on EPS BEAT:")
    lines.append(f"    Count:    {len(eps_beat_up):,}")
    lines.append(f"    Win Rate: {beat_up_wr:.1f}%")
    if len(eps_beat_up) > 0:
        lines.append(f"    Avg Ret:  {eps_beat_up['day0_ret'].mean():.2f}%")

    # ---QUESTION 4: Gap DOWN on EPS BEAT ---
    lines.append(f"\n{'-'*70}")
    lines.append(f"  Q4: Gap DOWN <= -{pct} on EPS BEAT (actual > consensus)")
    lines.append(f"{'-'*70}")

    gap_down_eps = gap_down.dropna(subset=["actual_eps", "consensus_eps"])
    eps_beat_down = gap_down_eps[gap_down_eps["actual_eps"] > gap_down_eps["consensus_eps"]]
    beat_down_winners = eps_beat_down["is_winner"].sum() if len(eps_beat_down) > 0 else 0
    beat_down_wr = beat_down_winners / len(eps_beat_down) * 100 if len(eps_beat_down) > 0 else 0

    lines.append(f"  Gap-downs with valid EPS data: {len(gap_down_eps):,}")
    lines.append(f"  Gap-downs on EPS BEAT:         {len(eps_beat_down):,} ({len(eps_beat_down)/len(gap_down_eps)*100:.1f}% of gap-downs)" if len(gap_down_eps) > 0 else "  Gap-downs on EPS BEAT: 0")
    lines.append(f"  Day 0 Winners (C<O):           {beat_down_winners:,}")
    lines.append(f"  Win Rate:                      {beat_down_wr:.1f}%")
    if len(eps_beat_down) > 0:
        lines.append(f"  Avg Day0 Return:               {eps_beat_down['day0_ret'].mean():.2f}%")
        lines.append(f"  Median Day0 Return:            {eps_beat_down['day0_ret'].median():.2f}%")

    # Compare to gap-down on EPS MISS
    eps_miss_down = gap_down_eps[gap_down_eps["actual_eps"] <= gap_down_eps["consensus_eps"]]
    miss_down_wr = eps_miss_down["is_winner"].sum() / len(eps_miss_down) * 100 if len(eps_miss_down) > 0 else 0
    lines.append(f"\n  For comparison — Gap DOWN on EPS MISS:")
    lines.append(f"    Count:    {len(eps_miss_down):,}")
    lines.append(f"    Win Rate: {miss_down_wr:.1f}%")
    if len(eps_miss_down) > 0:
        lines.append(f"    Avg Ret:  {eps_miss_down['day0_ret'].mean():.2f}%")

    # ---QUESTION 5: AM vs PM Comparison ---
    lines.append(f"\n{'-'*70}")
    lines.append(f"  Q5: AM vs PM Comparison (Day 0 = same day for AM, next day for PM)")
    lines.append(f"{'-'*70}")

    for direction, subset, winner_fn in [("LONGS (gap up)", gap_up, "long"), ("SHORTS (gap down)", gap_down, "short")]:
        lines.append(f"\n  {direction} >= {pct}:")
        am = subset[subset["is_am"] == True]
        pm = subset[subset["is_am"] == False]

        am_wr = am["is_winner"].sum() / len(am) * 100 if len(am) > 0 else 0
        pm_wr = pm["is_winner"].sum() / len(pm) * 100 if len(pm) > 0 else 0
        am_ret = am["day0_ret"].mean() if len(am) > 0 else 0
        pm_ret = pm["day0_ret"].mean() if len(pm) > 0 else 0

        lines.append(f"    {'Metric':<25} {'AM (same day)':<20} {'PM (next day)':<20}")
        lines.append(f"    {'-'*65}")
        am_count_str = f"{len(am):,}"
        pm_count_str = f"{len(pm):,}"
        am_win_str = f"{am['is_winner'].sum():,}"
        pm_win_str = f"{pm['is_winner'].sum():,}"
        lines.append(f"    {'Count':<25} {am_count_str:<20} {pm_count_str:<20}")
        lines.append(f"    {'Winners':<25} {am_win_str:<20} {pm_win_str:<20}")
        lines.append(f"    {'Win Rate':<25} {am_wr:.1f}%{'':<15} {pm_wr:.1f}%")
        lines.append(f"    {'Avg Day0 Return':<25} {am_ret:.2f}%{'':<14} {pm_ret:.2f}%")
        lines.append(f"    {'Median Day0 Return':<25} {am['day0_ret'].median():.2f}%{'':<14} {pm['day0_ret'].median():.2f}%")

        # Volume comparison
        am_vol = am["volume_multiple"].mean() if len(am) > 0 else 0
        pm_vol = pm["volume_multiple"].mean() if len(pm) > 0 else 0
        lines.append(f"    {'Avg Volume Multiple':<25} {am_vol:.2f}x{'':<15} {pm_vol:.2f}x")

        # Gap size comparison
        am_gap = am["gap_pct"].abs().mean() if len(am) > 0 else 0
        pm_gap = pm["gap_pct"].abs().mean() if len(pm) > 0 else 0
        lines.append(f"    {'Avg |Gap| Size':<25} {am_gap:.1f}%{'':<16} {pm_gap:.1f}%")

    return gap_up, gap_down


def main():
    print_section("Russell 3000 — Day 0 (Earnings Reaction Day) Analysis")
    print("  Day 0 = same day for AM earnings, next trading day for PM earnings")
    print("  Long winner = Close > Open | Short winner = Close < Open")

    df = load_data()

    # Summary of AM vs PM in full dataset
    am_count = df["is_am"].sum()
    pm_count = len(df) - am_count
    print(f"\n  AM earnings (same-day reaction): {am_count:,} ({am_count/len(df)*100:.1f}%)")
    print(f"  PM earnings (next-day reaction): {pm_count:,} ({pm_count/len(df)*100:.1f}%)")

    lines = []
    lines.append("Russell 3000 — Day 0 (Earnings Reaction Day) Analysis")
    lines.append("=" * 70)
    lines.append(f"Total events: {len(df):,}")
    lines.append(f"AM earnings (same-day): {am_count:,} | PM earnings (next-day): {pm_count:,}")
    lines.append(f"Day 0 definition: same day for AM, next trading day for PM")
    lines.append(f"Long winner: Close > Open | Short winner: Close < Open")

    # Run for both thresholds
    for threshold in [3.0, 5.0]:
        analyze_threshold(df, threshold, lines)

    # Print and save
    output = "\n".join(lines)
    print("\n" + output)

    outfile = os.path.join(OUTPUT_DIR, "r3000_day0_analysis.txt")
    with open(outfile, "w") as f:
        f.write(output)
    print(f"\n\nResults saved to: {outfile}")


if __name__ == "__main__":
    main()

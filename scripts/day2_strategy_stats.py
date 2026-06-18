"""Compute detailed stats to support Day 2 trading strategy suggestions."""

import pandas as pd
import numpy as np
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "day2_analysis")
df = pd.read_csv(os.path.join(OUT_DIR, "day2_all_caps_data.csv"))


def stats_for(data, label):
    n = len(data)
    if n == 0:
        return
    print(f"\n{'='*70}")
    print(f"  {label}  ({n} events)")
    print(f"{'='*70}")

    # --- Strategy 1: D1 High Fade ---
    # D2 breaches D1 high intraday but closes below it
    breach_intraday = data[data["d2_high"] > data["d1_high"]]
    fade_back = data[(data["d2_high"] > data["d1_high"]) & (data["d2_close"] <= data["d1_high"])]
    never_breach = data[data["d2_high"] <= data["d1_high"]]
    print(f"\n  STRATEGY 1: D1 HIGH FADE")
    print(f"    D2 high > D1 high (intraday): {len(breach_intraday)}/{n} = {len(breach_intraday)/n*100:.1f}%")
    print(f"    Breaches but fades back (D2 close <= D1 high): {len(fade_back)}/{n} = {len(fade_back)/n*100:.1f}%")
    if len(breach_intraday) > 0:
        print(f"    Fade rate when breached: {len(fade_back)}/{len(breach_intraday)} = {len(fade_back)/len(breach_intraday)*100:.1f}%")
    print(f"    Never breaches D1 high: {len(never_breach)}/{n} = {len(never_breach)/n*100:.1f}%")

    # How far above D1 high does D2 high go? (for stop placement)
    if len(breach_intraday) > 0:
        overshoot = (breach_intraday["d2_high"] - breach_intraday["d1_high"]) / breach_intraday["atr_14"]
        print(f"    Overshoot above D1 high (in ATR): mean={overshoot.mean():.2f}, median={overshoot.median():.2f}, p75={overshoot.quantile(0.75):.2f}, p90={overshoot.quantile(0.9):.2f}")

    # For fades: how far does D2 close below D1 high?
    if len(fade_back) > 0:
        fade_dist = (fade_back["d1_high"] - fade_back["d2_close"]) / fade_back["atr_14"]
        print(f"    Fade profit (D1 high - D2 close, in ATR): mean={fade_dist.mean():.2f}, median={fade_dist.median():.2f}")

    # --- Strategy 2: D1 Open Bounce ---
    dips_to_open = data[data["d2_low"] < data["d1_open"]]
    dips_recovers = data[(data["d2_low"] < data["d1_open"]) & (data["d2_close"] > data["d1_open"])]
    print(f"\n  STRATEGY 2: D1 OPEN BOUNCE")
    print(f"    D2 dips below D1 open: {len(dips_to_open)}/{n} = {len(dips_to_open)/n*100:.1f}%")
    if len(dips_to_open) > 0:
        print(f"    Recovers (D2 close > D1 open): {len(dips_recovers)}/{len(dips_to_open)} = {len(dips_recovers)/len(dips_to_open)*100:.1f}%")
        # How far below D1 open does it dip? (for entry timing)
        undershoot = (dips_to_open["d1_open"] - dips_to_open["d2_low"]) / dips_to_open["atr_14"]
        print(f"    Dip below D1 open (in ATR): mean={undershoot.mean():.2f}, median={undershoot.median():.2f}, p75={undershoot.quantile(0.75):.2f}")
        # Where does D2 close when it recovers?
        if len(dips_recovers) > 0:
            recovery_target = (dips_recovers["d2_close"] - dips_recovers["d1_open"]) / dips_recovers["atr_14"]
            closes_above_d1_high = dips_recovers[dips_recovers["d2_close"] > dips_recovers["d1_high"]]
            print(f"    Recovery distance above D1 open (in ATR): mean={recovery_target.mean():.2f}, median={recovery_target.median():.2f}")
            print(f"    Of recoveries, D2 close > D1 high: {len(closes_above_d1_high)}/{len(dips_recovers)} = {len(closes_above_d1_high)/len(dips_recovers)*100:.1f}%")

    # --- Strategy 3: D1 Low as hard floor ---
    dips_to_low = data[data["d2_low"] < data["d1_low"]]
    holds_low = data[data["d2_low"] >= data["d1_low"]]
    print(f"\n  STRATEGY 3: D1 LOW = HARD FLOOR")
    print(f"    D2 low stays above D1 low: {len(holds_low)}/{n} = {len(holds_low)/n*100:.1f}%")
    print(f"    D2 low breaches D1 low: {len(dips_to_low)}/{n} = {len(dips_to_low)/n*100:.1f}%")
    if len(dips_to_low) > 0:
        breach_depth = (dips_to_low["d1_low"] - dips_to_low["d2_low"]) / dips_to_low["atr_14"]
        print(f"    Breach depth below D1 low (in ATR): mean={breach_depth.mean():.2f}, median={breach_depth.median():.2f}")

    # --- Strategy 4: Range trade D1 open to D1 high ---
    # D2 close between D1 open and D1 high
    in_range = data[(data["d2_close"] > data["d1_open"]) & (data["d2_close"] <= data["d1_high"])]
    print(f"\n  STRATEGY 4: D2 RANGE (closes between D1 open and D1 high)")
    print(f"    D2 close in [D1 open, D1 high]: {len(in_range)}/{n} = {len(in_range)/n*100:.1f}%")
    below_open = data[data["d2_close"] <= data["d1_open"]]
    above_high = data[data["d2_close"] > data["d1_high"]]
    print(f"    D2 close < D1 open: {len(below_open)}/{n} = {len(below_open)/n*100:.1f}%")
    print(f"    D2 close > D1 high: {len(above_high)}/{n} = {len(above_high)/n*100:.1f}%")

    # --- Strategy 5: Selective follow-through (only sweet spot) ---
    sweet = data[(data["close_zone"] == "Top 33%") & (data["d1_range_vs_atr"] >= 1.5) & (data["d1_range_vs_atr"] < 2.5)]
    print(f"\n  STRATEGY 5: SWEET SPOT FILTER (Top 33% close + 1.5-2.5x ATR)")
    sn = len(sweet)
    if sn > 0:
        sa = sweet["d2_close_above_d1_high"].sum()
        print(f"    Events: {sn}")
        print(f"    D2 close > D1 high: {sa}/{sn} = {sa/sn*100:.1f}%")
        # D2 open position
        sweet_d2_opens_above_d1_high = sweet[sweet["d2_open"] > sweet["d1_high"]]
        print(f"    D2 opens above D1 high: {len(sweet_d2_opens_above_d1_high)}/{sn} = {len(sweet_d2_opens_above_d1_high)/sn*100:.1f}%")

    # --- D2 open stats (useful for all strategies) ---
    d2_opens_above_d1_close = data[data["d2_open"] > data["d1_close"]]
    d2_opens_above_d1_high = data[data["d2_open"] > data["d1_high"]]
    d2_opens_below_d1_open = data[data["d2_open"] < data["d1_open"]]
    print(f"\n  D2 OPEN POSITIONING:")
    print(f"    D2 opens above D1 close: {len(d2_opens_above_d1_close)}/{n} = {len(d2_opens_above_d1_close)/n*100:.1f}%")
    print(f"    D2 opens above D1 high: {len(d2_opens_above_d1_high)}/{n} = {len(d2_opens_above_d1_high)/n*100:.1f}%")
    print(f"    D2 opens below D1 open: {len(d2_opens_below_d1_open)}/{n} = {len(d2_opens_below_d1_open)/n*100:.1f}%")

    # Gap up on D2 open
    d2_gap = (data["d2_open"] - data["d1_close"]) / data["atr_14"]
    print(f"    D2 open gap (from D1 close, in ATR): mean={d2_gap.mean():.2f}, median={d2_gap.median():.2f}")


stats_for(df[df["bucket"] == "Mega"], "MEGA (gap>3%, vol>1.5x)")
stats_for(df[df["bucket"] == "Large"], "LARGE (gap>3%, vol>1.5x)")
stats_for(df[df["group"] == "Mega/Large"], "MEGA + LARGE COMBINED")
print("\n" + "~"*70)
stats_for(df[df["bucket"] == "Mid"], "MID (gap>5%, vol>2x)")
stats_for(df[df["bucket"] == "Small"], "SMALL (gap>5%, vol>2x)")
stats_for(df[df["group"] == "Mid/Small"], "MID + SMALL COMBINED")

"""Day 2 low analysis: how often does D2 dip below D1 low/open but close above D1 open?"""

import pandas as pd
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "day2_analysis")
df = pd.read_csv(os.path.join(OUT_DIR, "day2_all_caps_data.csv"))


def print_d2_low_stats(data, label):
    n = len(data)
    if n == 0:
        print(f"\n  {label}: no data")
        return

    # Condition 1: D2 low < D1 low AND D2 close > D1 open
    cond1 = data[(data["d2_low"] < data["d1_low"]) & (data["d2_close"] > data["d1_open"])]
    # Condition 2: D2 low < D1 open AND D2 close > D1 open
    cond2 = data[(data["d2_low"] < data["d1_open"]) & (data["d2_close"] > data["d1_open"])]

    # Also show the base rates (without the close > open filter)
    d2_low_below_d1_low = data[data["d2_low"] < data["d1_low"]]
    d2_low_below_d1_open = data[data["d2_low"] < data["d1_open"]]
    d2_close_above_d1_open = data[data["d2_close"] > data["d1_open"]]

    print(f"\n{'='*70}")
    print(f"  {label}  ({n} events)")
    print(f"{'='*70}")

    print(f"\n  Base rates:")
    print(f"    D2 low < D1 low:       {len(d2_low_below_d1_low)}/{n} = {len(d2_low_below_d1_low)/n*100:.1f}%")
    print(f"    D2 low < D1 open:      {len(d2_low_below_d1_open)}/{n} = {len(d2_low_below_d1_open)/n*100:.1f}%")
    print(f"    D2 close > D1 open:    {len(d2_close_above_d1_open)}/{n} = {len(d2_close_above_d1_open)/n*100:.1f}%")

    print(f"\n  Combined conditions:")
    print(f"    1) D2 low < D1 LOW  AND  D2 close > D1 open:")
    print(f"       {len(cond1)}/{n} = {len(cond1)/n*100:.1f}% of all events")
    if len(d2_low_below_d1_low) > 0:
        print(f"       {len(cond1)}/{len(d2_low_below_d1_low)} = {len(cond1)/len(d2_low_below_d1_low)*100:.1f}% of cases where D2 low < D1 low")

    print(f"\n    2) D2 low < D1 OPEN  AND  D2 close > D1 open:")
    print(f"       {len(cond2)}/{n} = {len(cond2)/n*100:.1f}% of all events")
    if len(d2_low_below_d1_open) > 0:
        print(f"       {len(cond2)}/{len(d2_low_below_d1_open)} = {len(cond2)/len(d2_low_below_d1_open)*100:.1f}% of cases where D2 low < D1 open")


# Mega/Large (gap>3%, vol>1.5x)
mega = df[df["bucket"] == "Mega"]
large = df[df["bucket"] == "Large"]
mega_large = df[df["group"] == "Mega/Large"]

# Mid/Small (gap>5%, vol>2x)
mid = df[df["bucket"] == "Mid"]
small = df[df["bucket"] == "Small"]
mid_small = df[df["group"] == "Mid/Small"]

print_d2_low_stats(mega, "MEGA (gap>3%, vol>1.5x)")
print_d2_low_stats(large, "LARGE (gap>3%, vol>1.5x)")
print_d2_low_stats(mega_large, "MEGA + LARGE COMBINED (gap>3%, vol>1.5x)")

print("\n")
print_d2_low_stats(mid, "MID (gap>5%, vol>2x)")
print_d2_low_stats(small, "SMALL (gap>5%, vol>2x)")
print_d2_low_stats(mid_small, "MID + SMALL COMBINED (gap>5%, vol>2x)")

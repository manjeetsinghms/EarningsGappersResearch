"""Pullback-to-D1-open strategy on D2 or D3.

Strategy:
  After qualifying bullish earnings gap-up (D1 close > open):
  - Buy limit at D1 open price
  - Trigger: D2 low touches D1 open (or D3 if D2 doesn't trigger)
  - Stop: D1 low (exit at D1 low if intraday low breaches it)
  - Exit: close of the trigger day
  - Only first trigger counts (D2 checked first, then D3)

Tiered thresholds:
  Mega/Large: gap>3%, vol>1.5x
  Mid/Small:  gap>5%, vol>2.0x
"""

import pandas as pd
import json
import os
import numpy as np
import yfinance as yf
import time

MISC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "misc")
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "day2_analysis")

gappers = pd.read_csv(os.path.join(MISC, "sp500_earnings_gappers.csv"))
with open(os.path.join(MISC, "sp500_marketcap_cache.json")) as f:
    mcaps = json.load(f)


def mcap_bucket(mcap_b):
    if mcap_b >= 200:
        return "Mega"
    elif mcap_b >= 50:
        return "Large"
    elif mcap_b >= 15:
        return "Mid"
    else:
        return "Small"


def mcap_group(bucket):
    return "Mega/Large" if bucket in ("Mega", "Large") else "Mid/Small"


ticker_buckets = {}
for t, v in mcaps.items():
    ticker_buckets[t] = mcap_bucket(v / 1e9)

qualified_rows = []
for idx, row in gappers.iterrows():
    ticker = row["ticker"]
    bucket = ticker_buckets.get(ticker)
    if bucket is None:
        continue
    if row["reaction_day_close"] <= row["reaction_day_open"]:
        continue
    if bucket in ("Mega", "Large"):
        if row["gap_pct"] > 3 and row["volume_multiple"] > 1.5:
            qualified_rows.append(idx)
    else:
        if row["gap_pct"] > 5 and row["volume_multiple"] > 2.0:
            qualified_rows.append(idx)

qualified = gappers.loc[qualified_rows].copy()
print(f"Qualifying events: {len(qualified)}")
print(f"Unique tickers: {qualified['ticker'].nunique()}")

qualified["announcement_date"] = pd.to_datetime(qualified["announcement_date"])

trades = []
done = 0
total = qualified["ticker"].nunique()

for ticker, group in qualified.groupby("ticker"):
    done += 1
    bucket = ticker_buckets.get(ticker, "?")
    grp = mcap_group(bucket)

    try:
        ann_dates = group["announcement_date"]
        start = (ann_dates.min() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        end = (ann_dates.max() + pd.Timedelta(days=20)).strftime("%Y-%m-%d")

        hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
        if hist.empty:
            continue
        if hist.index.tz is not None:
            hist.index = hist.index.tz_localize(None)
        dates = hist.index

        for _, row in group.iterrows():
            ann_date = row["announcement_date"]
            ann_idx = dates.searchsorted(ann_date)
            if ann_idx >= len(dates) or ann_idx < 1:
                continue

            ann_trading = dates[ann_idx]
            prev_close_val = hist.loc[dates[ann_idx - 1], "Close"]
            same_gap = abs(
                (hist.loc[ann_trading, "Open"] - prev_close_val) / prev_close_val * 100
            )

            if ann_idx + 1 < len(dates):
                ann_close_val = hist.loc[ann_trading, "Close"]
                next_gap = abs(
                    (hist.loc[dates[ann_idx + 1], "Open"] - ann_close_val)
                    / ann_close_val
                    * 100
                )
                reaction_idx = ann_idx + 1 if next_gap > same_gap else ann_idx
            else:
                reaction_idx = ann_idx

            d1_high = hist.iloc[reaction_idx]["High"]
            d1_low = hist.iloc[reaction_idx]["Low"]
            d1_open = hist.iloc[reaction_idx]["Open"]
            d1_close = hist.iloc[reaction_idx]["Close"]
            d1_range = d1_high - d1_low

            # ATR(14)
            if reaction_idx >= 14:
                tr_values = []
                for k in range(reaction_idx - 14, reaction_idx):
                    h = hist.iloc[k]["High"]
                    l = hist.iloc[k]["Low"]
                    pc = hist.iloc[k - 1]["Close"] if k > 0 else l
                    tr = max(h - l, abs(h - pc), abs(l - pc))
                    tr_values.append(tr)
                atr_14 = np.mean(tr_values)
            else:
                continue

            d1_range_vs_atr = d1_range / atr_14 if atr_14 > 0 else 0
            close_position = (d1_close - d1_low) / d1_range if d1_range > 0 else 0.5

            # Check D2 and D3 for trigger
            buy_price = d1_open
            stop_price = d1_low - 0.5 * atr_14

            # Skip if stop is at or above entry (no risk room)
            if stop_price >= buy_price:
                continue

            stop_distance = buy_price - stop_price

            triggered = False
            for day_offset in [1, 2]:  # D2 = offset 1, D3 = offset 2
                check_idx = reaction_idx + day_offset
                if check_idx >= len(dates):
                    break

                day_low = hist.iloc[check_idx]["Low"]
                day_high = hist.iloc[check_idx]["High"]
                day_close = hist.iloc[check_idx]["Close"]
                day_open = hist.iloc[check_idx]["Open"]

                # Does the day's low reach D1 open? (limit order fill)
                if day_low <= buy_price:
                    triggered = True
                    trigger_day = day_offset + 1  # D2=2, D3=3
                    trigger_date = dates[check_idx]

                    # Check if stopped out: did low breach D1 low?
                    if day_low <= stop_price:
                        # Stopped out
                        exit_price = stop_price
                        stopped = True
                        raw_ret = (exit_price - buy_price) / buy_price * 100
                        r_mult = -1.0
                    else:
                        # Hold to close
                        exit_price = day_close
                        stopped = False
                        raw_ret = (exit_price - buy_price) / buy_price * 100
                        pnl = exit_price - buy_price
                        r_mult = pnl / stop_distance if stop_distance > 0 else 0

                    trades.append({
                        "ticker": ticker,
                        "bucket": bucket,
                        "group": grp,
                        "announcement_date": ann_date.strftime("%Y-%m-%d"),
                        "gap_pct": row["gap_pct"],
                        "vol_mult": row["volume_multiple"],
                        "d1_open": round(d1_open, 2),
                        "d1_high": round(d1_high, 2),
                        "d1_low": round(d1_low, 2),
                        "d1_close": round(d1_close, 2),
                        "d1_range": round(d1_range, 2),
                        "atr_14": round(atr_14, 2),
                        "d1_range_vs_atr": round(d1_range_vs_atr, 2),
                        "close_position": round(close_position, 3),
                        "trigger_day": trigger_day,
                        "trigger_date": trigger_date.strftime("%Y-%m-%d"),
                        "buy_price": round(buy_price, 2),
                        "stop_price": round(stop_price, 2),
                        "exit_price": round(exit_price, 2),
                        "stopped": stopped,
                        "ret_pct": round(raw_ret, 3),
                        "r_mult": round(r_mult, 3),
                    })
                    break  # only first trigger

    except Exception:
        pass

    if done % 20 == 0:
        print(f"  ... {done}/{total} tickers done")
    time.sleep(0.3)

df = pd.DataFrame(trades)
os.makedirs(OUT_DIR, exist_ok=True)
df.to_csv(os.path.join(OUT_DIR, "pullback_to_open_trades.csv"), index=False)
print(f"\nTotal trades: {len(df)}")


# ---- Print stats ----
def print_stats(data, label):
    n = len(data)
    if n == 0:
        print(f"\n  {label}: no trades")
        return

    wins = data[data["r_mult"] > 0]
    losses = data[data["r_mult"] <= 0]
    stopped = data[data["stopped"]]
    d2_triggers = data[data["trigger_day"] == 2]
    d3_triggers = data[data["trigger_day"] == 3]

    wr = len(wins) / n * 100
    avg_r = data["r_mult"].mean()
    med_r = data["r_mult"].median()
    cum_r = data["r_mult"].sum()
    avg_ret = data["ret_pct"].mean()
    cum_ret = data["ret_pct"].sum()

    avg_win_r = wins["r_mult"].mean() if len(wins) > 0 else 0
    avg_loss_r = losses["r_mult"].mean() if len(losses) > 0 else 0
    gross_wins = wins["r_mult"].sum() if len(wins) > 0 else 0
    gross_losses = abs(losses["r_mult"].sum()) if len(losses) > 0 else 0
    pf = gross_wins / gross_losses if gross_losses > 0 else float("inf")

    r_std = data["r_mult"].std()
    sharpe = avg_r / r_std * (n ** 0.5) if r_std > 0 else 0

    print(f"\n{'='*70}")
    print(f"  {label}  ({n} trades)")
    print(f"{'='*70}")
    print(f"  Win Rate:      {len(wins)}/{n} = {wr:.1f}%")
    print(f"  Stopped Out:   {len(stopped)}/{n} = {len(stopped)/n*100:.1f}%")
    print(f"  Avg R:         {avg_r:+.3f}R")
    print(f"  Median R:      {med_r:+.3f}R")
    print(f"  Cumulative R:  {cum_r:+.1f}R")
    print(f"  Avg Win R:     {avg_win_r:+.3f}R   Avg Loss R: {avg_loss_r:+.3f}R")
    print(f"  Profit Factor: {pf:.2f}")
    print(f"  R-Sharpe:      {sharpe:.2f}")
    print(f"  Avg Return:    {avg_ret:+.3f}%")
    print(f"  Cumulative %:  {cum_ret:+.1f}%")

    print(f"\n  Trigger day:")
    if len(d2_triggers) > 0:
        d2wr = d2_triggers["r_mult"].apply(lambda x: x > 0).sum()
        print(f"    D2: {len(d2_triggers)} trades, WR {d2wr}/{len(d2_triggers)} = {d2wr/len(d2_triggers)*100:.1f}%, "
              f"Avg R {d2_triggers['r_mult'].mean():+.3f}, Cum R {d2_triggers['r_mult'].sum():+.1f}")
    if len(d3_triggers) > 0:
        d3wr = d3_triggers["r_mult"].apply(lambda x: x > 0).sum()
        print(f"    D3: {len(d3_triggers)} trades, WR {d3wr}/{len(d3_triggers)} = {d3wr/len(d3_triggers)*100:.1f}%, "
              f"Avg R {d3_triggers['r_mult'].mean():+.3f}, Cum R {d3_triggers['r_mult'].sum():+.1f}")

    # By D1 close zone
    print(f"\n  By D1 close zone:")
    for zone_lo, zone_hi, zlabel in [(0.667, 1.01, "Top 33%"), (0.333, 0.667, "Mid 33%"), (0, 0.333, "Bot 33%")]:
        sub = data[(data["close_position"] >= zone_lo) & (data["close_position"] < zone_hi)]
        sn = len(sub)
        if sn < 3:
            continue
        sw = sub[sub["r_mult"] > 0]
        print(f"    {zlabel}: {len(sw)}/{sn} = {len(sw)/sn*100:.1f}% WR, "
              f"Avg R {sub['r_mult'].mean():+.3f}, Cum R {sub['r_mult'].sum():+.1f}")

    # By D1 range/ATR
    print(f"\n  By D1 range/ATR:")
    for rlo, rhi, rlabel in [(0, 1.5, "<1.5x"), (1.5, 2.5, "1.5-2.5x"), (2.5, 4.0, "2.5-4x"), (4.0, 100, "4x+")]:
        sub = data[(data["d1_range_vs_atr"] >= rlo) & (data["d1_range_vs_atr"] < rhi)]
        sn = len(sub)
        if sn < 3:
            continue
        sw = sub[sub["r_mult"] > 0]
        ss = sub[sub["stopped"]]
        print(f"    Range {rlabel}: {len(sw)}/{sn} = {len(sw)/sn*100:.1f}% WR, "
              f"Avg R {sub['r_mult'].mean():+.3f}, Cum R {sub['r_mult'].sum():+.1f}, "
              f"Stopped {len(ss)}/{sn} = {len(ss)/sn*100:.1f}%")

    # By volume multiple
    print(f"\n  By volume multiple:")
    for vlo, vhi, vlabel in [(1.5, 2.0, "1.5-2x"), (2.0, 3.0, "2-3x"), (3.0, 5.0, "3-5x"), (5.0, 100, "5x+")]:
        sub = data[(data["vol_mult"] >= vlo) & (data["vol_mult"] < vhi)]
        sn = len(sub)
        if sn < 3:
            continue
        sw = sub[sub["r_mult"] > 0]
        print(f"    Vol {vlabel}: {len(sw)}/{sn} = {len(sw)/sn*100:.1f}% WR, "
              f"Avg R {sub['r_mult'].mean():+.3f}, Cum R {sub['r_mult'].sum():+.1f}")


print_stats(df, "ALL CAPS COMBINED")
print_stats(df[df["group"] == "Mega/Large"], "MEGA + LARGE (gap>3%, vol>1.5x)")
print_stats(df[df["group"] == "Mid/Small"], "MID + SMALL (gap>5%, vol>2x)")
print_stats(df[df["bucket"] == "Mega"], "MEGA")
print_stats(df[df["bucket"] == "Large"], "LARGE")
print_stats(df[df["bucket"] == "Mid"], "MID")
print_stats(df[df["bucket"] == "Small"], "SMALL")

# How many qualifying events did NOT trigger (never pulled back to D1 open)?
total_qualified = len(qualified)
total_trades = len(df)
print(f"\n{'='*70}")
print(f"  TRIGGER RATE")
print(f"{'='*70}")
print(f"  Qualifying events: {total_qualified}")
print(f"  Triggered (D2 or D3 low <= D1 open): {total_trades} = {total_trades/total_qualified*100:.1f}%")
print(f"  No trigger: {total_qualified - total_trades} = {(total_qualified - total_trades)/total_qualified*100:.1f}%")

print(f"\nSaved: {os.path.join(OUT_DIR, 'pullback_to_open_trades.csv')}")

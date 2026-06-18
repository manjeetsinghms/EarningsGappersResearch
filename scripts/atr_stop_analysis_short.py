"""
Bounce-Short Strategy with 1 ATR Stop (Short Side)
Entry: close above Day 1 close, below Day 1 high (after gap-down)
Stop: entry price + 1 ATR(14)
Hold: 1, 5, and 10 days max
"""

import pandas as pd
import numpy as np
import yfinance as yf
import time
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
DB_CSV = os.path.join(OUT_DIR, "sp500_earnings_gappers.csv")


def main(csv_path=None, trades_output=None):
    db_csv = csv_path or DB_CSV
    df = pd.read_csv(db_csv)
    print(f"Loaded {len(df)} rows from {os.path.basename(db_csv)}")

    # Short-side filter: gap DOWN > 3%, bearish close, high volume
    mask = (
        (df["gap_pct"] < -3)
        & (df["reaction_day_close"] < df["reaction_day_open"])
        & (df["volume_multiple"] > 1.5)
    )
    qualified = df[mask].copy()
    print(f"Qualifying cases (gap-down): {len(qualified)} across {qualified['ticker'].nunique()} tickers")
    print("Fetching daily data (need 14-day ATR + 10-day hold)...")

    trades = []
    done = 0
    total = qualified["ticker"].nunique()

    for ticker, group in qualified.groupby("ticker"):
        done += 1
        try:
            ann_dates = pd.to_datetime(group["announcement_date"])
            start = (ann_dates.min() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
            end = (ann_dates.max() + pd.Timedelta(days=25)).strftime("%Y-%m-%d")
            hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
            if hist.empty:
                continue
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)

            for _, row in group.iterrows():
                ann_date = pd.Timestamp(row["announcement_date"])
                dates = hist.index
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

                d1_close = hist.iloc[reaction_idx]["Close"]
                d1_high = hist.iloc[reaction_idx]["High"]

                # 14-day ATR as of reaction day
                if reaction_idx < 14:
                    continue
                tr_values = []
                for k in range(reaction_idx - 13, reaction_idx + 1):
                    h = hist.iloc[k]["High"]
                    l = hist.iloc[k]["Low"]
                    pc = hist.iloc[k - 1]["Close"] if k > 0 else l
                    tr = max(h - l, abs(h - pc), abs(l - pc))
                    tr_values.append(tr)
                atr_14 = np.mean(tr_values)

                # Look for bounce entry on days 2-5 after reaction
                # Entry: close ABOVE Day 1 close but BELOW Day 1 high
                for entry_offset in range(1, 6):
                    entry_idx = reaction_idx + entry_offset
                    if entry_idx >= len(dates):
                        continue
                    entry_close = hist.iloc[entry_idx]["Close"]

                    if entry_close > d1_close and entry_close < d1_high:
                        short_price = entry_close
                        stop_price = short_price + atr_14  # stop ABOVE for shorts

                        for max_hold in [1, 5, 10]:
                            exit_price = None
                            exit_day = None
                            stopped_out = False
                            max_favorable = 0.0

                            for hold_d in range(1, max_hold + 1):
                                check_idx = entry_idx + hold_d
                                if check_idx >= len(dates):
                                    break
                                day_high = hist.iloc[check_idx]["High"]
                                day_low = hist.iloc[check_idx]["Low"]
                                day_close = hist.iloc[check_idx]["Close"]

                                # Track max favorable excursion (for shorts: price going DOWN)
                                mfe = (short_price - day_low) / short_price * 100
                                if mfe > max_favorable:
                                    max_favorable = mfe

                                # Check if stop hit intraday (price goes UP to stop)
                                if day_high >= stop_price:
                                    exit_price = stop_price
                                    exit_day = hold_d
                                    stopped_out = True
                                    break

                                if hold_d == max_hold:
                                    exit_price = day_close
                                    exit_day = hold_d

                            if exit_price is not None:
                                # Short return: (entry - exit) / entry
                                ret_pct = (short_price - exit_price) / short_price * 100
                                trades.append(
                                    {
                                        "ticker": row["ticker"],
                                        "announcement_date": row["announcement_date"],
                                        "gap_pct": row["gap_pct"],
                                        "volume_multiple": row["volume_multiple"],
                                        "max_hold": max_hold,
                                        "entry_day": entry_offset + 1,
                                        "short_price": round(short_price, 2),
                                        "stop_price": round(stop_price, 2),
                                        "atr_14": round(atr_14, 2),
                                        "exit_price": round(exit_price, 2),
                                        "exit_day": exit_day,
                                        "stopped_out": stopped_out,
                                        "ret_pct": round(ret_pct, 2),
                                        "max_favorable_pct": round(max_favorable, 2),
                                        "d1_close": round(d1_close, 2),
                                        "d1_high": round(d1_high, 2),
                                    }
                                )

                        break  # only first bounce entry per event

        except Exception as e:
            print(f"  {ticker}: ERROR {e}")
        if done % 10 == 0:
            print(f"  ... {done}/{total} tickers done")
        time.sleep(0.3)

    tdf = pd.DataFrame(trades)
    print(f"\nTotal trade records: {len(tdf)}")

    if tdf.empty:
        print("No trades found.")
        return

    tdf_15 = tdf.copy()
    tdf_30 = tdf[tdf["volume_multiple"] > 3.0].copy()

    for vol_label, subset in [("Vol >1.5x", tdf_15), ("Vol >3.0x", tdf_30)]:
        print()
        print("=" * 70)
        print(f"  BOUNCE-SHORT WITH 1 ATR STOP  --  {vol_label}")
        print(f"  Entry: close above Day 1 close, below Day 1 high")
        print(f"  Stop: entry price + 1 ATR(14)")
        print("=" * 70)

        for max_hold in [1, 5, 10]:
            sub = subset[subset["max_hold"] == max_hold]
            if sub.empty:
                continue

            n = len(sub)
            rets = sub["ret_pct"]
            winners = (rets > 0).sum()
            losers = (rets <= 0).sum()
            stopped = sub["stopped_out"].sum()
            win_rate = winners / n * 100
            mean_ret = rets.mean()
            median_ret = rets.median()
            avg_win = rets[rets > 0].mean() if winners > 0 else 0
            avg_loss = rets[rets <= 0].mean() if losers > 0 else 0
            max_win = rets.max()
            max_loss = rets.min()

            gross_wins = rets[rets > 0].sum()
            gross_losses = abs(rets[rets <= 0].sum())
            pf = gross_wins / gross_losses if gross_losses > 0 else float("inf")

            expectancy = (win_rate / 100 * avg_win) + ((1 - win_rate / 100) * avg_loss)

            sharpe = (rets.mean() / rets.std() * np.sqrt(252 / max_hold)) if rets.std() > 0 else 0.0

            mfe = sub["max_favorable_pct"]

            print(f"\n  --- Hold {max_hold} Day{'s' if max_hold > 1 else ''} (max) ---")
            print(f"  Trades:        {n}")
            print(f"  Win Rate:      {win_rate:.1f}% ({winners}W / {losers}L)")
            print(f"  Stopped Out:   {stopped} ({stopped/n*100:.1f}%)")
            print(f"  Mean Return:   {mean_ret:+.2f}%")
            print(f"  Median Return: {median_ret:+.2f}%")
            print(f"  Avg Win:       {avg_win:+.2f}%")
            print(f"  Avg Loss:      {avg_loss:+.2f}%")
            print(f"  Max Win:       {max_win:+.2f}%")
            print(f"  Max Loss:      {max_loss:+.2f}%")
            print(f"  Profit Factor: {pf:.2f}")
            print(f"  Expectancy:    {expectancy:+.3f}% per trade")
            print(f"  Sharpe Ratio:  {sharpe:.2f} (annualized)")
            print(f"  Cumulative:    {rets.sum():+.1f}% over {n} trades")
            print(f"  Avg MFE:       {mfe.mean():+.2f}% (max intraday gain before exit)")

            exit_days = sub["exit_day"].value_counts().sort_index()
            print(f"  Exit Day Distribution:")
            for day, count in exit_days.items():
                bar = "#" * int(count / n * 40)
                pct = count / n * 100
                print(f"    Day {day:>2}: {count:>3} ({pct:>5.1f}%) {bar}")

            stopped_sub = sub[sub["stopped_out"]]
            held_sub = sub[~sub["stopped_out"]]
            if len(stopped_sub) > 0 and len(held_sub) > 0:
                print(f"  Stopped trades avg return: {stopped_sub['ret_pct'].mean():+.2f}%")
                print(f"  Held-to-expiry avg return: {held_sub['ret_pct'].mean():+.2f}% "
                      f"(WR: {(held_sub['ret_pct'] > 0).mean()*100:.0f}%)")

    # Save trades to CSV
    out_path = trades_output or os.path.join(OUT_DIR, "sp500_short_atr_stop_trades.csv")
    tdf.to_csv(out_path, index=False)
    print(f"\nTrades saved to: {out_path}")


if __name__ == "__main__":
    import sys
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else None
    trades_arg = sys.argv[2] if len(sys.argv) > 2 else None
    main(csv_path=csv_arg, trades_output=trades_arg)

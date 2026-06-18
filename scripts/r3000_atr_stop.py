"""
Russell 3000 Pullback-Buy + Bounce-Short Strategies with 1 ATR Stop.
Long: close below Day 1 close, above Day 1 low  (after gap-up)
Short: close above Day 1 close, below Day 1 high (after gap-down)
Stop: entry price +/- 1 ATR(14)
Hold: 1, 5, and 10 days max
"""

import pandas as pd
import numpy as np
import yfinance as yf
import time
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(SCRIPT_DIR, "output", "R3000")
DB_CSV = os.path.join(OUT_DIR, "r3000_earnings_gappers.csv")


def compute_atr(hist, reaction_idx):
    """Compute 14-day ATR as of reaction_idx."""
    if reaction_idx < 14:
        return None
    tr_values = []
    for k in range(reaction_idx - 13, reaction_idx + 1):
        h = hist.iloc[k]["High"]
        l = hist.iloc[k]["Low"]
        pc = hist.iloc[k - 1]["Close"] if k > 0 else l
        tr = max(h - l, abs(h - pc), abs(l - pc))
        tr_values.append(tr)
    return np.mean(tr_values)


def run_long_trades(qualified):
    """Pullback-buy strategy for gap-up events."""
    trades = []
    done = 0
    total = qualified["ticker"].nunique()

    for ticker, group in qualified.groupby("ticker"):
        done += 1
        try:
            reaction_dates = pd.to_datetime(group["reaction_date"])
            start = (reaction_dates.min() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
            end = (reaction_dates.max() + pd.Timedelta(days=25)).strftime("%Y-%m-%d")
            hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
            if hist.empty:
                continue
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)

            for _, row in group.iterrows():
                reaction_date = pd.Timestamp(row["reaction_date"])
                dates = hist.index
                reaction_idx = dates.searchsorted(reaction_date)
                if reaction_idx >= len(dates):
                    continue

                d1_close = hist.iloc[reaction_idx]["Close"]
                d1_low = hist.iloc[reaction_idx]["Low"]

                atr_14 = compute_atr(hist, reaction_idx)
                if atr_14 is None:
                    continue

                for entry_offset in range(1, 6):
                    entry_idx = reaction_idx + entry_offset
                    if entry_idx >= len(dates):
                        continue
                    entry_close = hist.iloc[entry_idx]["Close"]

                    if entry_close < d1_close and entry_close > d1_low:
                        buy_price = entry_close
                        stop_price = buy_price - atr_14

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

                                mfe = (day_high - buy_price) / buy_price * 100
                                if mfe > max_favorable:
                                    max_favorable = mfe

                                if day_low <= stop_price:
                                    exit_price = stop_price
                                    exit_day = hold_d
                                    stopped_out = True
                                    break

                                if hold_d == max_hold:
                                    exit_price = day_close
                                    exit_day = hold_d

                            if exit_price is not None:
                                ret_pct = (exit_price - buy_price) / buy_price * 100
                                trades.append({
                                    "ticker": row["ticker"],
                                    "announcement_date": row["announcement_date"],
                                    "gap_pct": row["gap_pct"],
                                    "volume_multiple": row["volume_multiple"],
                                    "max_hold": max_hold,
                                    "entry_day": entry_offset + 1,
                                    "buy_price": round(buy_price, 2),
                                    "stop_price": round(stop_price, 2),
                                    "atr_14": round(atr_14, 2),
                                    "exit_price": round(exit_price, 2),
                                    "exit_day": exit_day,
                                    "stopped_out": stopped_out,
                                    "ret_pct": round(ret_pct, 2),
                                    "max_favorable_pct": round(max_favorable, 2),
                                    "d1_close": round(d1_close, 2),
                                    "d1_low": round(d1_low, 2),
                                })
                        break

        except Exception as e:
            print(f"  {ticker}: ERROR {e}")
        if done % 25 == 0:
            print(f"  ... {done}/{total} tickers done (long)")
        time.sleep(0.25)

    return pd.DataFrame(trades)


def run_short_trades(qualified):
    """Bounce-short strategy for gap-down events."""
    trades = []
    done = 0
    total = qualified["ticker"].nunique()

    for ticker, group in qualified.groupby("ticker"):
        done += 1
        try:
            reaction_dates = pd.to_datetime(group["reaction_date"])
            start = (reaction_dates.min() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
            end = (reaction_dates.max() + pd.Timedelta(days=25)).strftime("%Y-%m-%d")
            hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
            if hist.empty:
                continue
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)

            for _, row in group.iterrows():
                reaction_date = pd.Timestamp(row["reaction_date"])
                dates = hist.index
                reaction_idx = dates.searchsorted(reaction_date)
                if reaction_idx >= len(dates):
                    continue

                d1_close = hist.iloc[reaction_idx]["Close"]
                d1_high = hist.iloc[reaction_idx]["High"]

                atr_14 = compute_atr(hist, reaction_idx)
                if atr_14 is None:
                    continue

                for entry_offset in range(1, 6):
                    entry_idx = reaction_idx + entry_offset
                    if entry_idx >= len(dates):
                        continue
                    entry_close = hist.iloc[entry_idx]["Close"]

                    if entry_close > d1_close and entry_close < d1_high:
                        short_price = entry_close
                        stop_price = short_price + atr_14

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

                                mfe = (short_price - day_low) / short_price * 100
                                if mfe > max_favorable:
                                    max_favorable = mfe

                                if day_high >= stop_price:
                                    exit_price = stop_price
                                    exit_day = hold_d
                                    stopped_out = True
                                    break

                                if hold_d == max_hold:
                                    exit_price = day_close
                                    exit_day = hold_d

                            if exit_price is not None:
                                ret_pct = (short_price - exit_price) / short_price * 100
                                trades.append({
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
                                })
                        break

        except Exception as e:
            print(f"  {ticker}: ERROR {e}")
        if done % 25 == 0:
            print(f"  ... {done}/{total} tickers done (short)")
        time.sleep(0.25)

    return pd.DataFrame(trades)


def print_stats(tdf, side_label, log_file=None):
    """Print strategy stats for a set of trades."""
    lines = []

    def p(s=""):
        lines.append(s)
        print(s)

    if tdf.empty:
        p(f"No {side_label} trades found.")
        return

    tdf_15 = tdf.copy()
    tdf_30 = tdf[tdf["volume_multiple"] > 3.0].copy()

    for vol_label, subset in [("Vol >1.5x", tdf_15), ("Vol >3.0x", tdf_30)]:
        if subset.empty:
            continue
        p()
        p("=" * 70)
        p(f"  {side_label} WITH 1 ATR STOP  --  {vol_label}")
        p("=" * 70)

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

            gross_wins = rets[rets > 0].sum()
            gross_losses = abs(rets[rets <= 0].sum())
            pf = gross_wins / gross_losses if gross_losses > 0 else float("inf")

            expectancy = (win_rate / 100 * avg_win) + ((1 - win_rate / 100) * avg_loss)
            sharpe = (rets.mean() / rets.std() * np.sqrt(252 / max_hold)) if rets.std() > 0 else 0.0
            mfe = sub["max_favorable_pct"]

            p(f"\n  --- Hold {max_hold} Day{'s' if max_hold > 1 else ''} (max) ---")
            p(f"  Trades:        {n}")
            p(f"  Win Rate:      {win_rate:.1f}% ({winners}W / {losers}L)")
            p(f"  Stopped Out:   {stopped} ({stopped/n*100:.1f}%)")
            p(f"  Mean Return:   {mean_ret:+.2f}%")
            p(f"  Median Return: {median_ret:+.2f}%")
            p(f"  Avg Win:       {avg_win:+.2f}%")
            p(f"  Avg Loss:      {avg_loss:+.2f}%")
            p(f"  Max Win:       {rets.max():+.2f}%")
            p(f"  Max Loss:      {rets.min():+.2f}%")
            p(f"  Profit Factor: {pf:.2f}")
            p(f"  Expectancy:    {expectancy:+.3f}% per trade")
            p(f"  Sharpe Ratio:  {sharpe:.2f} (annualized)")
            p(f"  Cumulative:    {rets.sum():+.1f}% over {n} trades")
            p(f"  Avg MFE:       {mfe.mean():+.2f}% (max intraday gain before exit)")

            exit_days = sub["exit_day"].value_counts().sort_index()
            p(f"  Exit Day Distribution:")
            for day, count in exit_days.items():
                bar = "#" * int(count / n * 40)
                pct = count / n * 100
                p(f"    Day {day:>2}: {count:>3} ({pct:>5.1f}%) {bar}")

            stopped_sub = sub[sub["stopped_out"]]
            held_sub = sub[~sub["stopped_out"]]
            if len(stopped_sub) > 0 and len(held_sub) > 0:
                p(f"  Stopped trades avg return: {stopped_sub['ret_pct'].mean():+.2f}%")
                p(f"  Held-to-expiry avg return: {held_sub['ret_pct'].mean():+.2f}% "
                  f"(WR: {(held_sub['ret_pct'] > 0).mean()*100:.0f}%)")

    if log_file:
        with open(log_file, "w") as f:
            f.write("\n".join(lines))
        print(f"\nLog saved: {log_file}")


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else DB_CSV

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from {os.path.basename(csv_path)}")

    # --- LONG ---
    mask_long = (
        (df["gap_pct"] > 3)
        & (df["reaction_day_close"] > df["reaction_day_open"])
        & (df["volume_multiple"] > 1.5)
    )
    qualified_long = df[mask_long].copy()
    print(f"\nLong qualifying: {len(qualified_long)} across {qualified_long['ticker'].nunique()} tickers")
    print("Fetching daily data for long pullback trades...")

    long_trades = run_long_trades(qualified_long)
    print(f"\nLong trade records: {len(long_trades)}")
    print_stats(
        long_trades, "PULLBACK-BUY (LONG)",
        log_file=os.path.join(OUT_DIR, "r3000_long_atr_stop_log.txt"),
    )
    if not long_trades.empty:
        long_path = os.path.join(OUT_DIR, "r3000_long_atr_stop_trades.csv")
        long_trades.to_csv(long_path, index=False)
        print(f"Long trades saved: {long_path}")

    # --- SHORT ---
    mask_short = (
        (df["gap_pct"] < -3)
        & (df["reaction_day_close"] < df["reaction_day_open"])
        & (df["volume_multiple"] > 1.5)
    )
    qualified_short = df[mask_short].copy()
    print(f"\nShort qualifying: {len(qualified_short)} across {qualified_short['ticker'].nunique()} tickers")
    print("Fetching daily data for short bounce trades...")

    short_trades = run_short_trades(qualified_short)
    print(f"\nShort trade records: {len(short_trades)}")
    print_stats(
        short_trades, "BOUNCE-SHORT",
        log_file=os.path.join(OUT_DIR, "r3000_short_atr_stop_log.txt"),
    )
    if not short_trades.empty:
        short_path = os.path.join(OUT_DIR, "r3000_short_atr_stop_trades.csv")
        short_trades.to_csv(short_path, index=False)
        print(f"Short trades saved: {short_path}")


if __name__ == "__main__":
    main()

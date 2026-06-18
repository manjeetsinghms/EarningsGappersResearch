"""Russell 3000 — Compare open-to-close vs close-to-close returns for 1-day hold pullback strategy."""

import pandas as pd
import numpy as np
import yfinance as yf
import time
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(SCRIPT_DIR, "output", "R3000")
DB_CSV = os.path.join(OUT_DIR, "r3000_earnings_gappers.csv")

SEP = "=" * 60


def run(label, db_csv, side="long"):
    df = pd.read_csv(db_csv)

    if side == "long":
        mask = (
            (df["gap_pct"] > 3)
            & (df["reaction_day_close"] > df["reaction_day_open"])
            & (df["volume_multiple"] > 1.5)
        )
    else:
        mask = (
            (df["gap_pct"] < -3)
            & (df["reaction_day_close"] < df["reaction_day_open"])
            & (df["volume_multiple"] > 1.5)
        )

    qualified = df[mask].copy()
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
                d1_high = hist.iloc[reaction_idx]["High"]

                for entry_offset in range(1, 6):
                    entry_idx = reaction_idx + entry_offset
                    if entry_idx >= len(dates):
                        continue
                    entry_close = hist.iloc[entry_idx]["Close"]

                    if side == "long":
                        entry_ok = entry_close < d1_close and entry_close > d1_low
                    else:
                        entry_ok = entry_close > d1_close and entry_close < d1_high

                    if entry_ok:
                        next_idx = entry_idx + 1
                        if next_idx < len(dates):
                            next_open = hist.iloc[next_idx]["Open"]
                            next_close = hist.iloc[next_idx]["Close"]

                            if side == "long":
                                o2c_ret = (next_close - next_open) / next_open * 100
                                c2c_ret = (next_close - entry_close) / entry_close * 100
                            else:
                                # Short perspective
                                o2c_ret = (next_open - next_close) / next_open * 100
                                c2c_ret = (entry_close - next_close) / entry_close * 100

                            trades.append({
                                "ticker": row["ticker"],
                                "o2c_ret": round(o2c_ret, 4),
                                "c2c_ret": round(c2c_ret, 4),
                            })
                        break
        except Exception:
            pass
        if done % 50 == 0:
            print(f"  {label}: {done}/{total}")
        time.sleep(0.25)

    tdf = pd.DataFrame(trades)
    if tdf.empty:
        print(f"No {label} trades found.")
        return []

    o2c = tdf["o2c_ret"]
    c2c = tdf["c2c_ret"]
    n = len(tdf)

    sharpe_o2c = (o2c.mean() / o2c.std() * np.sqrt(252)) if o2c.std() > 0 else 0
    sharpe_c2c = (c2c.mean() / c2c.std() * np.sqrt(252)) if c2c.std() > 0 else 0

    gross_w_o2c = o2c[o2c > 0].sum()
    gross_l_o2c = abs(o2c[o2c <= 0].sum())
    pf_o2c = gross_w_o2c / gross_l_o2c if gross_l_o2c > 0 else float("inf")

    gross_w_c2c = c2c[c2c > 0].sum()
    gross_l_c2c = abs(c2c[c2c <= 0].sum())
    pf_c2c = gross_w_c2c / gross_l_c2c if gross_l_c2c > 0 else float("inf")

    lines = []

    def p(s=""):
        lines.append(s)
        print(s)

    p()
    p(SEP)
    p(f"  {label} -- 1-Day Hold After Pullback Entry ({n} trades)")
    p(SEP)
    p(f"                    Open-to-Close    Close-to-Close")
    p(f"  Mean Return:      {o2c.mean():>+10.2f}%      {c2c.mean():>+10.2f}%")
    p(f"  Median Return:    {o2c.median():>+10.2f}%      {c2c.median():>+10.2f}%")
    p(f"  Std Dev:          {o2c.std():>10.2f}%      {c2c.std():>10.2f}%")
    p(f"  Win Rate:         {(o2c>0).mean()*100:>9.1f}%       {(c2c>0).mean()*100:>9.1f}%")
    p(f"  Avg Win:          {o2c[o2c>0].mean():>+10.2f}%      {c2c[c2c>0].mean():>+10.2f}%")
    p(f"  Avg Loss:         {o2c[o2c<=0].mean():>+10.2f}%      {c2c[c2c<=0].mean():>+10.2f}%")
    p(f"  Profit Factor:    {pf_o2c:>10.2f}       {pf_c2c:>10.2f}")
    p(f"  Sharpe (ann):     {sharpe_o2c:>10.2f}       {sharpe_c2c:>10.2f}")
    p(f"  Cumulative:       {o2c.sum():>+10.1f}%      {c2c.sum():>+10.1f}%")

    return lines


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else DB_CSV
    all_lines = []

    long_lines = run("R3000 Long", csv_path, side="long")
    all_lines.extend(long_lines)

    short_lines = run("R3000 Short", csv_path, side="short")
    all_lines.extend(short_lines)

    log_path = os.path.join(OUT_DIR, "r3000_o2c_vs_c2c_log.txt")
    with open(log_path, "w") as f:
        f.write("\n".join(all_lines))
    print(f"\nLog saved: {log_path}")


if __name__ == "__main__":
    main()

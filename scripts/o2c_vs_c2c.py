"""Compare open-to-close vs close-to-close returns for 1-day hold pullback strategy."""

import pandas as pd
import numpy as np
import yfinance as yf
import time
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")

SEP = "=" * 60


def run(label, db_csv):
    df = pd.read_csv(db_csv)
    mask = (
        (df["gap_pct"] > 3)
        & (df["reaction_day_close"] > df["reaction_day_open"])
        & (df["volume_multiple"] > 1.5)
    )
    qualified = df[mask].copy()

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
                d1_low = hist.iloc[reaction_idx]["Low"]

                for entry_offset in range(1, 6):
                    entry_idx = reaction_idx + entry_offset
                    if entry_idx >= len(dates):
                        continue
                    entry_close = hist.iloc[entry_idx]["Close"]

                    if entry_close < d1_close and entry_close > d1_low:
                        next_idx = entry_idx + 1
                        if next_idx < len(dates):
                            next_open = hist.iloc[next_idx]["Open"]
                            next_close = hist.iloc[next_idx]["Close"]
                            o2c_ret = (next_close - next_open) / next_open * 100
                            c2c_ret = (next_close - entry_close) / entry_close * 100
                            trades.append({
                                "ticker": row["ticker"],
                                "o2c_ret": round(o2c_ret, 4),
                                "c2c_ret": round(c2c_ret, 4),
                            })
                        break
        except Exception:
            pass
        if done % 20 == 0:
            print(f"  {label}: {done}/{total}")
        time.sleep(0.3)

    tdf = pd.DataFrame(trades)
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

    print()
    print(SEP)
    print(f"  {label} -- 1-Day Hold After Pullback Entry ({n} trades)")
    print(SEP)
    print(f"                    Open-to-Close    Close-to-Close")
    print(f"  Mean Return:      {o2c.mean():>+10.2f}%      {c2c.mean():>+10.2f}%")
    print(f"  Median Return:    {o2c.median():>+10.2f}%      {c2c.median():>+10.2f}%")
    print(f"  Std Dev:          {o2c.std():>10.2f}%      {c2c.std():>10.2f}%")
    print(f"  Win Rate:         {(o2c>0).mean()*100:>9.1f}%       {(c2c>0).mean()*100:>9.1f}%")
    print(f"  Avg Win:          {o2c[o2c>0].mean():>+10.2f}%      {c2c[c2c>0].mean():>+10.2f}%")
    print(f"  Avg Loss:         {o2c[o2c<=0].mean():>+10.2f}%      {c2c[c2c<=0].mean():>+10.2f}%")
    print(f"  Profit Factor:    {pf_o2c:>10.2f}       {pf_c2c:>10.2f}")
    print(f"  Sharpe (ann):     {sharpe_o2c:>10.2f}       {sharpe_c2c:>10.2f}")
    print(f"  Cumulative:       {o2c.sum():>+10.1f}%      {c2c.sum():>+10.1f}%")


def main():
    run("S&P 100", os.path.join(OUT_DIR, "sp100_earnings_gappers.csv"))
    run("Nasdaq-100", os.path.join(OUT_DIR, "ndx100_earnings_gappers.csv"))


if __name__ == "__main__":
    main()

"""
SP500 Earnings Gap Long/Short Portfolio Backtest
=================================================

LONG SIDE:
- Gap > 3%, positive close D0, volume > 1.5x
- D0 low not touched by D1 or D2
- D1 close > D0 open, D2 close > D0 open
- D2 close in top 20% of D0 range
- Buy breakout on D3 or D4 above max high(D0-D2); if gap above, buy open
- Hold 5 trading days
- 1% risk per trade
- Two stops: (A) No stop, (B) Stop below min(D1 low, D2 low)

SHORT SIDE:
- Gap < -3%, negative close D0, volume > 1.5x
- D0 high not touched by D1 or D2
- D1 close < D0 open, D2 close < D0 open
- D2 close in bottom 20% of D0 range
- Short breakdown on D3 or D4 below min low(D0-D2); if gap below, short open
- Hold 5 trading days
- 1% risk per trade
- Two stops: (A) No stop, (B) Stop above max(D1 high, D2 high)
"""

import os
import sys
import io
import time
import pandas as pd
import numpy as np
import yfinance as yf

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "output")
CACHE_LONG = os.path.join(OUT, "analysis_sp500", "sp500_ls_long_extended.csv")
CACHE_SHORT = os.path.join(OUT, "analysis_sp500", "sp500_ls_short_extended.csv")


def get_sp500_keys():
    sp500 = pd.read_csv(os.path.join(OUT, "misc", "sp500_earnings_gappers.csv"))
    return set(zip(sp500["ticker"], sp500["announcement_date"]))


def identify_long_candidates():
    """Identify long-side candidates with D2 top 20% filter + intraday breakout trigger."""
    sp500_keys = get_sp500_keys()
    df = pd.read_csv(os.path.join(OUT, "R3000", "r3000_bullish_day1to5.csv"))
    df["key"] = list(zip(df["ticker"], df["announcement_date"]))
    df = df[df["key"].isin(sp500_keys)].copy()
    df.drop(columns=["key"], inplace=True)

    # Setup filters
    mask = (
        (df["gap_pct"] > 3)
        & (df["day0_close"] > df["prev_close"])
        & (df["volume_multiple"] > 1.5)
        & (df["day1_low"] > df["day0_low"])
        & (df["day2_low"] > df["day0_low"])
        & (df["day1_close"] > df["day0_open"])
        & (df["day2_close"] > df["day0_open"])
    )
    qualified = df[mask].copy()

    # D2 close in top 20% of D0 range
    qualified["day0_range"] = qualified["day0_high"] - qualified["day0_low"]
    qualified["d2_pos"] = (qualified["day2_close"] - qualified["day0_low"]) / qualified["day0_range"]
    qualified = qualified[qualified["d2_pos"] >= 0.80].copy()

    # Max high D0-D2
    qualified["max_high"] = qualified[["day0_high", "day1_high", "day2_high"]].max(axis=1)

    # Check intraday breakout on D3 or D4
    qualified["d3_trigger"] = qualified["day3_high"] > qualified["max_high"]
    qualified["d4_trigger"] = qualified["day4_high"] > qualified["max_high"]
    qualified["triggered"] = qualified["d3_trigger"] | qualified["d4_trigger"]

    # Entry day: first day that triggers
    qualified["entry_day"] = np.where(
        qualified["d3_trigger"], 3,
        np.where(qualified["d4_trigger"], 4, 0)
    )

    # Entry price: if open > max_high, buy at open; else buy at max_high
    qualified["entry_price"] = np.where(
        qualified["entry_day"] == 3,
        np.where(qualified["day3_open"] > qualified["max_high"], qualified["day3_open"], qualified["max_high"]),
        np.where(qualified["entry_day"] == 4,
                 np.where(qualified["day4_open"] > qualified["max_high"], qualified["day4_open"], qualified["max_high"]),
                 np.nan)
    )

    # Stop level: min(D1 low, D2 low)
    qualified["stop_level"] = qualified[["day1_low", "day2_low"]].min(axis=1)

    triggered = qualified[qualified["triggered"]].copy()
    print(f"LONG: {len(df)} SP500 bullish -> {mask.sum()} qualified -> {len(qualified)} D2 top 20% -> {len(triggered)} triggered")
    return triggered


def identify_short_candidates():
    """Identify short-side candidates with D2 bottom 20% filter + intraday breakdown trigger."""
    sp500_keys = get_sp500_keys()
    df = pd.read_csv(os.path.join(OUT, "R3000", "r3000_bearish_day1to5.csv"))
    df["key"] = list(zip(df["ticker"], df["announcement_date"]))
    df = df[df["key"].isin(sp500_keys)].copy()
    df.drop(columns=["key"], inplace=True)

    # Setup filters
    mask = (
        (df["gap_pct"] < -3)
        & (df["day0_close"] < df["prev_close"])
        & (df["volume_multiple"] > 1.5)
        & (df["day1_high"] < df["day0_high"])
        & (df["day2_high"] < df["day0_high"])
        & (df["day1_close"] < df["day0_open"])
        & (df["day2_close"] < df["day0_open"])
    )
    qualified = df[mask].copy()

    # D2 close in bottom 20% of D0 range
    qualified["day0_range"] = qualified["day0_high"] - qualified["day0_low"]
    qualified["d2_pos"] = (qualified["day2_close"] - qualified["day0_low"]) / qualified["day0_range"]
    qualified = qualified[qualified["d2_pos"] <= 0.20].copy()

    # Min low D0-D2
    qualified["min_low"] = qualified[["day0_low", "day1_low", "day2_low"]].min(axis=1)

    # Check intraday breakdown on D3 or D4
    qualified["d3_trigger"] = qualified["day3_low"] < qualified["min_low"]
    qualified["d4_trigger"] = qualified["day4_low"] < qualified["min_low"]
    qualified["triggered"] = qualified["d3_trigger"] | qualified["d4_trigger"]

    # Entry day: first day that triggers
    qualified["entry_day"] = np.where(
        qualified["d3_trigger"], 3,
        np.where(qualified["d4_trigger"], 4, 0)
    )

    # Entry price: if open < min_low, short at open; else short at min_low
    qualified["entry_price"] = np.where(
        qualified["entry_day"] == 3,
        np.where(qualified["day3_open"] < qualified["min_low"], qualified["day3_open"], qualified["min_low"]),
        np.where(qualified["entry_day"] == 4,
                 np.where(qualified["day4_open"] < qualified["min_low"], qualified["day4_open"], qualified["min_low"]),
                 np.nan)
    )

    # Stop level: max(D1 high, D2 high)
    qualified["stop_level"] = qualified[["day1_high", "day2_high"]].max(axis=1)

    triggered = qualified[qualified["triggered"]].copy()
    print(f"SHORT: {len(df)} SP500 bearish -> {mask.sum()} qualified -> {len(qualified)} D2 bot 20% -> {len(triggered)} triggered")
    return triggered


def fetch_extended(candidates, side_label):
    """Fetch day 0-20 extended OHLC for candidate events."""
    results = []
    tickers_done = 0
    total_tickers = candidates["ticker"].nunique()

    for ticker, group in candidates.groupby("ticker"):
        tickers_done += 1
        try:
            reaction_dates = pd.to_datetime(group["reaction_date"])
            start = (reaction_dates.min() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
            end = (reaction_dates.max() + pd.Timedelta(days=35)).strftime("%Y-%m-%d")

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

                rec = {
                    "ticker": row["ticker"],
                    "announcement_date": row["announcement_date"],
                    "reaction_date": row["reaction_date"],
                    "gap_pct": row["gap_pct"],
                    "volume_multiple": row["volume_multiple"],
                    "day0_open": row["day0_open"],
                    "day0_close": row["day0_close"],
                    "day0_high": row["day0_high"],
                    "day0_low": row["day0_low"],
                    "entry_day": row["entry_day"],
                    "entry_price": row["entry_price"],
                    "stop_level": row["stop_level"],
                }
                if "max_high" in row:
                    rec["breakout_level"] = row["max_high"]
                if "min_low" in row:
                    rec["breakdown_level"] = row["min_low"]

                for day_offset in range(0, 21):
                    day_idx = reaction_idx + day_offset
                    if day_idx < len(dates):
                        rec[f"d{day_offset}_o"] = hist.iloc[day_idx]["Open"]
                        rec[f"d{day_offset}_c"] = hist.iloc[day_idx]["Close"]
                        rec[f"d{day_offset}_h"] = hist.iloc[day_idx]["High"]
                        rec[f"d{day_offset}_l"] = hist.iloc[day_idx]["Low"]
                    else:
                        rec[f"d{day_offset}_o"] = np.nan
                        rec[f"d{day_offset}_c"] = np.nan
                        rec[f"d{day_offset}_h"] = np.nan
                        rec[f"d{day_offset}_l"] = np.nan

                results.append(rec)
        except Exception as e:
            print(f"  {ticker}: ERROR - {e}")

        if tickers_done % 20 == 0:
            print(f"  [{side_label}] {tickers_done}/{total_tickers} tickers ({len(results)} events)")
        time.sleep(0.15)

    return pd.DataFrame(results)


def run_backtest(longs_df, shorts_df):
    """Run the full portfolio backtest."""
    INITIAL_EQUITY = 100000.0
    RISK_PCT = 0.01  # 1% risk per trade

    all_trades = []

    # ---- Process LONG trades ----
    for _, row in longs_df.iterrows():
        ed = int(row["entry_day"])
        entry_price = row["entry_price"]
        stop = row["stop_level"]
        breakout_level = row["breakout_level"]

        if pd.isna(entry_price) or entry_price <= 0:
            continue

        # Exit day = entry_day + 5
        exit_day = ed + 5
        exit_col = f"d{exit_day}_c"
        if exit_col not in longs_df.columns or pd.isna(row.get(exit_col)):
            continue

        # --- Variant A: No stop ---
        exit_price_a = row[exit_col]
        ret_a = (exit_price_a - entry_price) / entry_price

        # --- Variant B: Stop at min(D1 low, D2 low) ---
        stopped_b = False
        exit_price_b = row[exit_col]
        exit_day_b = exit_day

        for d in range(ed, exit_day + 1):
            low_col = f"d{d}_l"
            if low_col in longs_df.columns and not pd.isna(row.get(low_col)):
                if row[low_col] <= stop:
                    stopped_b = True
                    exit_price_b = stop
                    exit_day_b = d
                    break

        ret_b = (exit_price_b - entry_price) / entry_price
        risk_per_share_b = entry_price - stop if entry_price > stop else entry_price * 0.05

        # Get entry date for sorting
        entry_date_col = f"d{ed}_o"  # use the open date
        # Approximate entry date from reaction_date + entry_day business days
        reaction_date = pd.Timestamp(row["reaction_date"])

        all_trades.append({
            "ticker": row["ticker"],
            "announcement_date": row["announcement_date"],
            "reaction_date": row["reaction_date"],
            "side": "LONG",
            "gap_pct": row["gap_pct"],
            "volume_multiple": row["volume_multiple"],
            "entry_day": ed,
            "entry_price": entry_price,
            "stop_level": stop,
            "risk_per_share": risk_per_share_b,
            "exit_price_nostop": exit_price_a,
            "ret_nostop": ret_a,
            "exit_price_stop": exit_price_b,
            "stopped": stopped_b,
            "exit_day_stop": exit_day_b,
            "ret_stop": ret_b,
        })

    # ---- Process SHORT trades ----
    for _, row in shorts_df.iterrows():
        ed = int(row["entry_day"])
        entry_price = row["entry_price"]
        stop = row["stop_level"]
        breakdown_level = row["breakdown_level"]

        if pd.isna(entry_price) or entry_price <= 0:
            continue

        exit_day = ed + 5
        exit_col = f"d{exit_day}_c"
        if exit_col not in shorts_df.columns or pd.isna(row.get(exit_col)):
            continue

        # --- Variant A: No stop ---
        exit_price_a = row[exit_col]
        ret_a = (entry_price - exit_price_a) / entry_price  # short: profit when price drops

        # --- Variant B: Stop at max(D1 high, D2 high) ---
        stopped_b = False
        exit_price_b = row[exit_col]
        exit_day_b = exit_day

        for d in range(ed, exit_day + 1):
            high_col = f"d{d}_h"
            if high_col in shorts_df.columns and not pd.isna(row.get(high_col)):
                if row[high_col] >= stop:
                    stopped_b = True
                    exit_price_b = stop
                    exit_day_b = d
                    break

        ret_b = (entry_price - exit_price_b) / entry_price
        risk_per_share_b = stop - entry_price if stop > entry_price else entry_price * 0.05

        reaction_date = pd.Timestamp(row["reaction_date"])

        all_trades.append({
            "ticker": row["ticker"],
            "announcement_date": row["announcement_date"],
            "reaction_date": row["reaction_date"],
            "side": "SHORT",
            "gap_pct": row["gap_pct"],
            "volume_multiple": row["volume_multiple"],
            "entry_day": ed,
            "entry_price": entry_price,
            "stop_level": stop,
            "risk_per_share": risk_per_share_b,
            "exit_price_nostop": exit_price_a,
            "ret_nostop": ret_a,
            "exit_price_stop": exit_price_b,
            "stopped": stopped_b,
            "exit_day_stop": exit_day_b,
            "ret_stop": ret_b,
        })

    trades = pd.DataFrame(all_trades)
    trades.sort_values("reaction_date", inplace=True)
    trades.reset_index(drop=True, inplace=True)

    print(f"\n{'=' * 80}")
    print(f"PORTFOLIO BACKTEST RESULTS")
    print(f"{'=' * 80}")
    print(f"Total trades: {len(trades)}")
    print(f"  Long trades:  {(trades['side']=='LONG').sum()}")
    print(f"  Short trades: {(trades['side']=='SHORT').sum()}")

    date_range = f"{trades['reaction_date'].min()} to {trades['reaction_date'].max()}"
    print(f"  Date range: {date_range}")

    # ---- VARIANT A: No Stop ----
    print(f"\n{'=' * 80}")
    print("VARIANT A: NO STOP (5-day hold, 1% equity per trade)")
    print(f"{'=' * 80}")

    # 1% equity per trade = fixed dollar allocation
    equity_a = INITIAL_EQUITY
    equity_curve_a = [equity_a]
    trades["pnl_nostop"] = 0.0

    for i, row in trades.iterrows():
        position_dollar = equity_a * RISK_PCT  # 1% of current equity allocated
        shares = position_dollar / row["entry_price"]
        if row["side"] == "LONG":
            pnl = shares * (row["exit_price_nostop"] - row["entry_price"])
        else:
            pnl = shares * (row["entry_price"] - row["exit_price_nostop"])
        trades.at[i, "pnl_nostop"] = pnl
        equity_a += pnl
        equity_curve_a.append(equity_a)

    print_stats(trades, "ret_nostop", "pnl_nostop", INITIAL_EQUITY, equity_a, "NO STOP")

    # ---- VARIANT B: With Stop ----
    print(f"\n{'=' * 80}")
    print("VARIANT B: WITH STOP (stop at D1/D2 extreme, 1% risk per trade)")
    print(f"{'=' * 80}")

    # 1% risk: position_size = (1% of equity) / risk_per_share
    equity_b = INITIAL_EQUITY
    equity_curve_b = [equity_b]
    trades["pnl_stop"] = 0.0

    for i, row in trades.iterrows():
        risk_dollar = equity_b * RISK_PCT
        risk_per_share = row["risk_per_share"]
        if risk_per_share <= 0:
            risk_per_share = row["entry_price"] * 0.05
        shares = risk_dollar / risk_per_share

        if row["side"] == "LONG":
            pnl = shares * (row["exit_price_stop"] - row["entry_price"])
        else:
            pnl = shares * (row["entry_price"] - row["exit_price_stop"])

        trades.at[i, "pnl_stop"] = pnl
        equity_b += pnl
        equity_curve_b.append(equity_b)

    print_stats(trades, "ret_stop", "pnl_stop", INITIAL_EQUITY, equity_b, "WITH STOP")

    # ---- Breakdown by side ----
    for side in ["LONG", "SHORT"]:
        sub = trades[trades["side"] == side]
        if len(sub) == 0:
            continue
        print(f"\n{'=' * 80}")
        print(f"{side} SIDE DETAILED STATS")
        print(f"{'=' * 80}")
        print(f"  Trades: {len(sub)}")

        for var_label, ret_col in [("No Stop", "ret_nostop"), ("With Stop", "ret_stop")]:
            wins = (sub[ret_col] > 0).sum()
            losses = (sub[ret_col] <= 0).sum()
            wr = wins / len(sub) if len(sub) > 0 else 0
            avg_win = sub.loc[sub[ret_col] > 0, ret_col].mean() if wins > 0 else 0
            avg_loss = sub.loc[sub[ret_col] <= 0, ret_col].mean() if losses > 0 else 0
            avg_ret = sub[ret_col].mean()
            med_ret = sub[ret_col].median()
            total_ret = sub[ret_col].sum()
            gross_profit = sub.loc[sub[ret_col] > 0, ret_col].sum()
            gross_loss = abs(sub.loc[sub[ret_col] <= 0, ret_col].sum())
            pf = gross_profit / gross_loss if gross_loss > 0 else float("inf")

            print(f"\n  --- {var_label} ---")
            print(f"    Win Rate:     {wins}/{len(sub)} = {wr:.1%}")
            print(f"    Avg Return:   {avg_ret:.2%}")
            print(f"    Median Return:{med_ret:.2%}")
            print(f"    Avg Win:      {avg_win:.2%}")
            print(f"    Avg Loss:     {avg_loss:.2%}")
            print(f"    Profit Factor:{pf:.2f}")
            print(f"    Total Return: {total_ret:.2%}")

            if var_label == "With Stop" and side == "LONG":
                stopped = sub["stopped"].sum()
                print(f"    Stopped Out:  {stopped}/{len(sub)} = {stopped/len(sub):.1%}")
            elif var_label == "With Stop" and side == "SHORT":
                stopped = sub["stopped"].sum()
                print(f"    Stopped Out:  {stopped}/{len(sub)} = {stopped/len(sub):.1%}")

    # ---- Entry day breakdown ----
    print(f"\n{'=' * 80}")
    print("BREAKDOWN BY ENTRY DAY")
    print(f"{'=' * 80}")
    for ed_val in [3, 4]:
        sub = trades[trades["entry_day"] == ed_val]
        if len(sub) == 0:
            continue
        longs_sub = sub[sub["side"] == "LONG"]
        shorts_sub = sub[sub["side"] == "SHORT"]
        print(f"\n  Day {ed_val} entries: {len(sub)} total ({len(longs_sub)} long, {len(shorts_sub)} short)")
        for var_label, ret_col in [("No Stop", "ret_nostop"), ("With Stop", "ret_stop")]:
            wr = (sub[ret_col] > 0).sum() / len(sub) if len(sub) > 0 else 0
            avg = sub[ret_col].mean()
            print(f"    {var_label}: WR={wr:.1%}, Avg={avg:.2%}")

    # ---- Year-by-year ----
    print(f"\n{'=' * 80}")
    print("YEAR-BY-YEAR PERFORMANCE")
    print(f"{'=' * 80}")
    trades["year"] = pd.to_datetime(trades["reaction_date"]).dt.year

    header = f"{'Year':<6} {'N':>5} {'L':>4} {'S':>4}  {'WR(NS)':>8} {'Avg(NS)':>9} {'Tot(NS)':>9}  {'WR(WS)':>8} {'Avg(WS)':>9} {'Tot(WS)':>9}"
    print(header)
    print("-" * len(header))

    for yr, grp in trades.groupby("year"):
        n = len(grp)
        nl = (grp["side"] == "LONG").sum()
        ns = (grp["side"] == "SHORT").sum()
        wr_ns = (grp["ret_nostop"] > 0).sum() / n
        avg_ns = grp["ret_nostop"].mean()
        tot_ns = grp["pnl_nostop"].sum()
        wr_ws = (grp["ret_stop"] > 0).sum() / n
        avg_ws = grp["ret_stop"].mean()
        tot_ws = grp["pnl_stop"].sum()
        print(f"{yr:<6} {n:>5} {nl:>4} {ns:>4}  {wr_ns:>7.1%} {avg_ns:>8.2%} {tot_ns:>+9.0f}  {wr_ws:>7.1%} {avg_ws:>8.2%} {tot_ws:>+9.0f}")

    # Print sample trades
    print(f"\n{'=' * 80}")
    print("SAMPLE TRADES (first 20)")
    print(f"{'=' * 80}")
    cols = ["ticker", "reaction_date", "side", "gap_pct", "entry_day",
            "entry_price", "stop_level", "exit_price_nostop", "ret_nostop",
            "exit_price_stop", "stopped", "ret_stop"]
    print(trades[cols].head(20).to_string(index=False))

    # Save trades
    trades_path = os.path.join(OUT, "analysis_sp500", "sp500_ls_portfolio_trades.csv")
    trades.to_csv(trades_path, index=False)
    print(f"\nTrades saved to: {trades_path}")


def print_stats(trades, ret_col, pnl_col, init_eq, final_eq, label):
    """Print aggregate portfolio stats."""
    n = len(trades)
    wins = (trades[ret_col] > 0).sum()
    losses = (trades[ret_col] <= 0).sum()
    wr = wins / n if n > 0 else 0
    avg_ret = trades[ret_col].mean()
    med_ret = trades[ret_col].median()
    std_ret = trades[ret_col].std()
    avg_win = trades.loc[trades[ret_col] > 0, ret_col].mean() if wins > 0 else 0
    avg_loss = trades.loc[trades[ret_col] <= 0, ret_col].mean() if losses > 0 else 0

    gross_profit = trades.loc[trades[ret_col] > 0, ret_col].sum()
    gross_loss = abs(trades.loc[trades[ret_col] <= 0, ret_col].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    # Payoff ratio
    payoff = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")

    # Expectancy per trade in R-multiples (for stop variant)
    expectancy = wr * payoff - (1 - wr)

    # Max drawdown on equity curve
    cum_pnl = trades[pnl_col].cumsum()
    running_max = cum_pnl.cummax()
    drawdown = cum_pnl - running_max
    max_dd = drawdown.min()
    max_dd_pct = max_dd / (init_eq + running_max.iloc[drawdown.idxmin()]) if len(drawdown) > 0 else 0

    total_return = (final_eq - init_eq) / init_eq

    # Sharpe-like: avg_ret / std_ret (per-trade)
    sharpe_trade = avg_ret / std_ret if std_ret > 0 else 0

    print(f"\n  --- {label} ---")
    print(f"  Total Trades:      {n}")
    print(f"  Win Rate:          {wins}/{n} = {wr:.1%}")
    print(f"  Avg Return/Trade:  {avg_ret:.2%}")
    print(f"  Median Return:     {med_ret:.2%}")
    print(f"  Std Dev:           {std_ret:.2%}")
    print(f"  Avg Win:           {avg_win:.2%}")
    print(f"  Avg Loss:          {avg_loss:.2%}")
    print(f"  Payoff Ratio:      {payoff:.2f}")
    print(f"  Profit Factor:     {pf:.2f}")
    print(f"  Expectancy (R):    {expectancy:.2f}")
    print(f"  Sharpe (per-trade):{sharpe_trade:.3f}")
    print(f"  Total P&L:         ${trades[pnl_col].sum():,.0f}")
    print(f"  Total Return:      {total_return:.1%}")
    print(f"  Final Equity:      ${final_eq:,.0f}")
    print(f"  Max Drawdown:      ${max_dd:,.0f} ({max_dd_pct:.1%})")

    if "stopped" in trades.columns:
        stopped = trades["stopped"].sum()
        print(f"  Stopped Out:       {stopped}/{n} = {stopped/n:.1%}")


def main():
    print("=" * 80)
    print("  SP500 EARNINGS GAP LONG/SHORT PORTFOLIO BACKTEST")
    print("  1% risk per trade | 5-day hold | Two stop variants")
    print("=" * 80)

    # Check caches
    use_cache = "--no-cache" not in sys.argv

    if use_cache and os.path.exists(CACHE_LONG) and os.path.exists(CACHE_SHORT):
        print("\nLoading cached extended data...")
        longs_df = pd.read_csv(CACHE_LONG)
        shorts_df = pd.read_csv(CACHE_SHORT)
        print(f"  Longs: {len(longs_df)} events")
        print(f"  Shorts: {len(shorts_df)} events")
    else:
        long_cands = identify_long_candidates()
        short_cands = identify_short_candidates()

        print(f"\nFetching extended data for {long_cands['ticker'].nunique()} long tickers...")
        longs_df = fetch_extended(long_cands, "LONG")
        print(f"Fetched {len(longs_df)} long events")

        print(f"\nFetching extended data for {short_cands['ticker'].nunique()} short tickers...")
        shorts_df = fetch_extended(short_cands, "SHORT")
        print(f"Fetched {len(shorts_df)} short events")

        os.makedirs(os.path.dirname(CACHE_LONG), exist_ok=True)
        longs_df.to_csv(CACHE_LONG, index=False)
        shorts_df.to_csv(CACHE_SHORT, index=False)
        print(f"Saved caches")

    run_backtest(longs_df, shorts_df)


if __name__ == "__main__":
    main()

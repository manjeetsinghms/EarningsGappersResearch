"""
ATR Stop Multiplier Sweep — Long & Short, by Market Cap Bucket.
Sweeps 0.5x, 1.0x, 1.5x, 2.0x ATR stops for 1-day hold.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import time
import os
import json

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
ANALYSIS_DIR = os.path.join(OUT_DIR, "analysis_sp500")
MCAP_CACHE = os.path.join(OUT_DIR, "sp500_marketcap_cache.json")

BG = "#181C20"
CARD = "#23272E"
TEXT = "#E0E0E0"
GRID = "#333840"
DIM = "#888888"
CYAN = "#00E5FF"
GREEN = "#69F0AE"
AMBER = "#FFD740"
RED = "#FF5252"
MAGENTA = "#FF4081"
WHITE = "#FFFFFF"
BLUE = "#448AFF"

ATR_MULTS = [0.5, 1.0, 1.5, 2.0]
BUCKET_ORDER = ["Mega (>$200B)", "Large ($50-200B)", "Mid ($15-50B)", "Small (<$15B)"]
BUCKET_COLORS = [GREEN, CYAN, AMBER, RED]


def mcap_bucket(mcap_b):
    if mcap_b >= 200: return "Mega (>$200B)"
    elif mcap_b >= 50: return "Large ($50-200B)"
    elif mcap_b >= 15: return "Mid ($15-50B)"
    else: return "Small (<$15B)"


def simulate_trades(hist, reaction_idx, d1_close, d1_low, d1_high, atr_14,
                    side, atr_mult, max_hold=1):
    """Simulate a trade for a given ATR multiplier. Returns dict or None.

    Returns both raw return and risk-normalized return (in R-multiples).
    R = stop distance. Position sized so each trade risks 1R.
    If stopped out, return = -1R. Otherwise, return = P&L / stop_distance.
    """
    dates = hist.index
    stop_distance = atr_mult * atr_14

    if side == "long":
        for entry_offset in range(1, 6):
            entry_idx = reaction_idx + entry_offset
            if entry_idx >= len(dates):
                continue
            entry_close = hist.iloc[entry_idx]["Close"]
            if entry_close < d1_close and entry_close > d1_low:
                buy_price = entry_close
                stop_price = buy_price - stop_distance

                for hold_d in range(1, max_hold + 1):
                    check_idx = entry_idx + hold_d
                    if check_idx >= len(dates):
                        return None
                    day_low = hist.iloc[check_idx]["Low"]
                    day_close = hist.iloc[check_idx]["Close"]

                    if day_low <= stop_price:
                        raw_ret = (stop_price - buy_price) / buy_price * 100
                        r_mult = -1.0  # stopped out = -1R always
                        return {"ret_pct": raw_ret, "r_mult": r_mult, "stopped": True}

                    if hold_d == max_hold:
                        raw_ret = (day_close - buy_price) / buy_price * 100
                        pnl = day_close - buy_price
                        r_mult = pnl / stop_distance if stop_distance > 0 else 0
                        return {"ret_pct": raw_ret, "r_mult": r_mult, "stopped": False}
                return None
        return None

    else:  # short
        for entry_offset in range(1, 6):
            entry_idx = reaction_idx + entry_offset
            if entry_idx >= len(dates):
                continue
            entry_close = hist.iloc[entry_idx]["Close"]
            if entry_close > d1_close and entry_close < d1_high:
                short_price = entry_close
                stop_price = short_price + stop_distance

                for hold_d in range(1, max_hold + 1):
                    check_idx = entry_idx + hold_d
                    if check_idx >= len(dates):
                        return None
                    day_high = hist.iloc[check_idx]["High"]
                    day_close = hist.iloc[check_idx]["Close"]

                    if day_high >= stop_price:
                        raw_ret = (short_price - stop_price) / short_price * 100
                        r_mult = -1.0  # stopped out = -1R always
                        return {"ret_pct": raw_ret, "r_mult": r_mult, "stopped": True}

                    if hold_d == max_hold:
                        raw_ret = (short_price - day_close) / short_price * 100
                        pnl = short_price - day_close
                        r_mult = pnl / stop_distance if stop_distance > 0 else 0
                        return {"ret_pct": raw_ret, "r_mult": r_mult, "stopped": False}
                return None
        return None


def compute_stats(rets_list):
    """Compute strategy stats from list of return dicts.

    Returns both raw (fixed-size) and risk-normalized (R-multiple) stats.
    R-multiple: position sized so each trade risks 1R (= stop distance).
    """
    if len(rets_list) < 5:
        return None
    rets = pd.Series([r["ret_pct"] for r in rets_list])
    r_mults = pd.Series([r["r_mult"] for r in rets_list])
    stopped_count = sum(1 for r in rets_list if r["stopped"])
    n = len(rets)
    winners = (rets > 0).sum()
    wr = winners / n * 100

    # Raw stats (fixed position size)
    gross_w = rets[rets > 0].sum()
    gross_l = abs(rets[rets <= 0].sum())
    pf = gross_w / gross_l if gross_l > 0 else float("inf")
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0

    # Risk-normalized stats (R-multiples)
    r_gross_w = r_mults[r_mults > 0].sum()
    r_gross_l = abs(r_mults[r_mults <= 0].sum())
    r_pf = r_gross_w / r_gross_l if r_gross_l > 0 else float("inf")
    r_sharpe = (r_mults.mean() / r_mults.std() * np.sqrt(252)) if r_mults.std() > 0 else 0
    r_expectancy = r_mults.mean()  # average R per trade

    return {
        "trades": n,
        "win_rate": round(wr, 1),
        "mean_ret": round(rets.mean(), 3),
        "pf": round(pf, 2),
        "sharpe": round(sharpe, 2),
        "cumulative": round(rets.sum(), 1),
        "stopped_pct": round(stopped_count / n * 100, 1),
        # Risk-normalized
        "r_mean": round(r_expectancy, 3),
        "r_pf": round(r_pf, 2),
        "r_sharpe": round(r_sharpe, 2),
        "r_cumul": round(r_mults.sum(), 1),
    }


def main():
    db = pd.read_csv(os.path.join(OUT_DIR, "sp500_earnings_gappers.csv"))
    print(f"Loaded {len(db)} rows from database")

    # Market caps
    mcaps = {}
    if os.path.exists(MCAP_CACHE):
        with open(MCAP_CACHE) as f:
            mcaps = json.load(f)
    print(f"Market cap cache: {len(mcaps)} tickers")

    # Prepare qualifying sets
    long_mask = (
        (db["gap_pct"] > 3)
        & (db["reaction_day_close"] > db["reaction_day_open"])
        & (db["volume_multiple"] > 1.5)
    )
    short_mask = (
        (db["gap_pct"] < -3)
        & (db["reaction_day_close"] < db["reaction_day_open"])
        & (db["volume_multiple"] > 1.5)
    )
    long_q = db[long_mask].copy()
    short_q = db[short_mask].copy()
    print(f"Long qualifying: {len(long_q)} across {long_q['ticker'].nunique()} tickers")
    print(f"Short qualifying: {len(short_q)} across {short_q['ticker'].nunique()} tickers")

    # Combine all qualifying tickers
    all_tickers = sorted(set(long_q["ticker"].unique()) | set(short_q["ticker"].unique()))
    print(f"Total unique tickers to fetch: {len(all_tickers)}")

    # Results storage: {side: {atr_mult: {bucket: [rets]}}}
    results = {}
    for side in ["long", "short"]:
        results[side] = {}
        for mult in ATR_MULTS:
            results[side][mult] = {b: [] for b in BUCKET_ORDER}
            results[side][mult]["ALL"] = []

    done = 0
    total = len(all_tickers)

    for ticker in all_tickers:
        done += 1
        mcap_val = mcaps.get(ticker)
        if not mcap_val:
            continue
        bucket = mcap_bucket(mcap_val / 1e9)

        # Get qualifying events for this ticker
        long_events = long_q[long_q["ticker"] == ticker]
        short_events = short_q[short_q["ticker"] == ticker]

        if long_events.empty and short_events.empty:
            continue

        try:
            all_events = pd.concat([long_events, short_events])
            ann_dates = pd.to_datetime(all_events["announcement_date"])
            start = (ann_dates.min() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
            end = (ann_dates.max() + pd.Timedelta(days=25)).strftime("%Y-%m-%d")

            hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
            if hist.empty:
                continue
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)

            dates = hist.index

            for side, events in [("long", long_events), ("short", short_events)]:
                for _, row in events.iterrows():
                    ann_date = pd.Timestamp(row["announcement_date"])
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
                            / ann_close_val * 100
                        )
                        reaction_idx = ann_idx + 1 if next_gap > same_gap else ann_idx
                    else:
                        reaction_idx = ann_idx

                    if reaction_idx < 14:
                        continue

                    d1_close = hist.iloc[reaction_idx]["Close"]
                    d1_low = hist.iloc[reaction_idx]["Low"]
                    d1_high = hist.iloc[reaction_idx]["High"]

                    # ATR(14)
                    tr_values = []
                    for k in range(reaction_idx - 13, reaction_idx + 1):
                        h = hist.iloc[k]["High"]
                        l = hist.iloc[k]["Low"]
                        pc = hist.iloc[k - 1]["Close"] if k > 0 else l
                        tr = max(h - l, abs(h - pc), abs(l - pc))
                        tr_values.append(tr)
                    atr_14 = np.mean(tr_values)

                    # Simulate for each ATR multiplier
                    for mult in ATR_MULTS:
                        result = simulate_trades(
                            hist, reaction_idx, d1_close, d1_low, d1_high,
                            atr_14, side, mult, max_hold=1
                        )
                        if result:
                            results[side][mult][bucket].append(result)
                            results[side][mult]["ALL"].append(result)

        except Exception as e:
            pass

        if done % 10 == 0:
            print(f"  ... {done}/{total} tickers done")
        time.sleep(0.3)

    # ====================================================================
    # Print results
    # ====================================================================
    for side in ["long", "short"]:
        side_label = "LONG (Pullback-Buy)" if side == "long" else "SHORT (Bounce-Short)"
        print("\n\n" + "=" * 80)
        print(f"  ATR STOP SWEEP — {side_label} — 1-Day Hold")
        print("=" * 80)

        for bucket in BUCKET_ORDER + ["ALL"]:
            print(f"\n  --- {bucket} ---")
            print(f"    {'ATR':>5} {'Trades':>7} {'WR':>6} {'Stop%':>6} "
                  f"|| {'RawMean':>8} {'RawPF':>6} {'RawShp':>7} "
                  f"|| {'R/trade':>8} {'R-PF':>6} {'R-Shp':>7} {'R-Cumul':>8}")
            print("    " + "-" * 90)
            for mult in ATR_MULTS:
                stats = compute_stats(results[side][mult][bucket])
                if stats:
                    print(f"    {mult:>4.1f}x {stats['trades']:>7} {stats['win_rate']:>5.1f}% "
                          f"{stats['stopped_pct']:>5.1f}% "
                          f"|| {stats['mean_ret']:>+7.3f}% {stats['pf']:>5.2f} "
                          f"{stats['sharpe']:>+6.2f} "
                          f"|| {stats['r_mean']:>+7.3f}R {stats['r_pf']:>5.2f} "
                          f"{stats['r_sharpe']:>+6.2f} {stats['r_cumul']:>+7.1f}R")
                else:
                    n = len(results[side][mult][bucket])
                    print(f"    {mult:>4.1f}x {n:>7}   (insufficient)")

    # ====================================================================
    # Charts
    # ====================================================================
    os.makedirs(ANALYSIS_DIR, exist_ok=True)

    for side in ["long", "short"]:
        side_label = "Pullback-Buy (Long)" if side == "long" else "Bounce-Short (Short)"
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.patch.set_facecolor(BG)
        fig.suptitle(f"ATR Stop Multiplier Sweep — {side_label} — 1-Day Hold (Risk-Normalized)",
                     color=WHITE, fontsize=16, fontweight="bold", y=0.97)
        fig.text(0.5, 0.935,
                 "S&P 500  |  Position sized: each trade risks 1R  |  0.5x, 1.0x, 1.5x, 2.0x ATR stops",
                 ha="center", fontsize=11, color=DIM)

        metric_info = [
            ("r_sharpe", "Sharpe Ratio (R-normalized)", 0),
            ("win_rate", "Win Rate (%)", 50),
            ("r_pf", "Profit Factor (R-normalized)", 1.0),
            ("r_cumul", "Cumulative Return (R-multiples)", 0),
            ("stopped_pct", "Stopped Out (%)", None),
            ("r_mean", "Expectancy (R per trade)", 0),
        ]

        for ax_i, (metric, label, ref_line) in enumerate(metric_info):
            ax = axes[ax_i // 3, ax_i % 3]
            ax.set_facecolor(CARD)

            x = np.arange(len(ATR_MULTS))
            total_w = 0.7
            w = total_w / len(BUCKET_ORDER)

            for bi, bucket in enumerate(BUCKET_ORDER):
                vals = []
                for mult in ATR_MULTS:
                    stats = compute_stats(results[side][mult][bucket])
                    vals.append(stats[metric] if stats else 0)

                offset = (bi - len(BUCKET_ORDER) / 2 + 0.5) * w
                bars = ax.bar(x + offset, vals, w * 0.9,
                              color=BUCKET_COLORS[bi], alpha=0.8,
                              label=bucket.split(" ")[0] if ax_i == 0 else None)

            # ALL line
            all_vals = []
            for mult in ATR_MULTS:
                stats = compute_stats(results[side][mult]["ALL"])
                all_vals.append(stats[metric] if stats else 0)
            ax.plot(x, all_vals, "o-", color=WHITE, linewidth=2, markersize=6,
                    label="ALL" if ax_i == 0 else None, zorder=5)

            if ref_line is not None:
                ax.axhline(ref_line, color=AMBER, linewidth=1, linestyle="--", alpha=0.5)

            ax.set_xticks(x)
            ax.set_xticklabels([f"{m:.1f}x" for m in ATR_MULTS], fontsize=10, color=TEXT)
            ax.set_xlabel("ATR Multiplier", fontsize=9, color=TEXT)
            ax.set_title(label, fontsize=11, color=TEXT, fontweight="bold", pad=8)
            ax.tick_params(colors=TEXT, labelsize=8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(GRID)
            ax.spines["bottom"].set_color(GRID)
            ax.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)

        axes[0, 0].legend(fontsize=8, loc="best", facecolor=CARD, edgecolor=GRID,
                          labelcolor=TEXT, ncol=1)

        fig.subplots_adjust(left=0.05, right=0.97, top=0.9, bottom=0.06,
                            wspace=0.25, hspace=0.3)
        fname = f"sp500_atr_sweep_{'long' if side == 'long' else 'short'}.png"
        path = os.path.join(ANALYSIS_DIR, fname)
        fig.savefig(path, dpi=150, facecolor=BG)
        print(f"\nSaved: {path}")
        plt.close(fig)

    print("\nDone.")


if __name__ == "__main__":
    main()

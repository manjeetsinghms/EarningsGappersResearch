"""
Tiered Strategy — Combined tiered thresholds + tiered ATR stops.

Mega/Large:  gap >3%, vol >1.5x, 0.5x ATR stop
Mid/Small:   gap >5%, vol >2.0x, 1.0x ATR stop

Risk-normalized position sizing: each trade risks 1R.
Generates equity curve and full stats.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
WHITE = "#FFFFFF"
MAGENTA = "#FF4081"

BUCKET_ORDER = ["Mega (>$200B)", "Large ($50-200B)", "Mid ($15-50B)", "Small (<$15B)"]
BUCKET_COLORS = {"Mega (>$200B)": GREEN, "Large ($50-200B)": CYAN,
                 "Mid ($15-50B)": AMBER, "Small (<$15B)": RED}

# Tiered config
TIER_CONFIG = {
    "Mega (>$200B)":   {"gap_min": 3, "vol_min": 1.5, "atr_mult": 0.5},
    "Large ($50-200B)": {"gap_min": 3, "vol_min": 1.5, "atr_mult": 0.5},
    "Mid ($15-50B)":    {"gap_min": 5, "vol_min": 2.0, "atr_mult": 1.0},
    "Small (<$15B)":    {"gap_min": 5, "vol_min": 2.0, "atr_mult": 1.0},
}


def mcap_bucket(mcap_b):
    if mcap_b >= 200: return "Mega (>$200B)"
    elif mcap_b >= 50: return "Large ($50-200B)"
    elif mcap_b >= 15: return "Mid ($15-50B)"
    else: return "Small (<$15B)"


def simulate_trade(hist, reaction_idx, d1_close, d1_low, atr_14, atr_mult, max_hold=1):
    """Simulate long pullback-buy trades with re-entry after stop-out.

    If stopped out within the 5-day window, continue scanning remaining days
    for another valid pullback entry. Returns a list of trade dicts (may be
    empty, one, or multiple trades per earnings event).
    """
    dates = hist.index
    stop_distance = atr_mult * atr_14
    trades = []

    entry_offset = 1
    while entry_offset <= 5:
        entry_idx = reaction_idx + entry_offset
        if entry_idx >= len(dates):
            entry_offset += 1
            continue
        entry_close = hist.iloc[entry_idx]["Close"]
        if entry_close < d1_close and entry_close > d1_low:
            buy_price = entry_close
            stop_price = buy_price - stop_distance
            entry_date = dates[entry_idx]

            traded = False
            for hold_d in range(1, max_hold + 1):
                check_idx = entry_idx + hold_d
                if check_idx >= len(dates):
                    return trades
                day_low = hist.iloc[check_idx]["Low"]
                day_close = hist.iloc[check_idx]["Close"]
                exit_date = dates[check_idx]

                if day_low <= stop_price:
                    raw_ret = (stop_price - buy_price) / buy_price * 100
                    r_mult = -1.0
                    trades.append({"ret_pct": raw_ret, "r_mult": r_mult, "stopped": True,
                                   "entry_date": entry_date, "exit_date": exit_date,
                                   "entry_price": buy_price, "exit_price": stop_price})
                    # Resume scanning from the day after exit
                    entry_offset = (check_idx - reaction_idx) + 1
                    traded = True
                    break

                if hold_d == max_hold:
                    raw_ret = (day_close - buy_price) / buy_price * 100
                    pnl = day_close - buy_price
                    r_mult = pnl / stop_distance if stop_distance > 0 else 0
                    trades.append({"ret_pct": raw_ret, "r_mult": r_mult, "stopped": False,
                                   "entry_date": entry_date, "exit_date": exit_date,
                                   "entry_price": buy_price, "exit_price": day_close})
                    return trades  # Normal exit — done for this event
            if not traded:
                return trades
        else:
            entry_offset += 1
    return trades


def main():
    db = pd.read_csv(os.path.join(OUT_DIR, "sp500_earnings_gappers.csv"))
    print(f"Loaded {len(db)} rows from database")

    # Market caps
    mcaps = {}
    if os.path.exists(MCAP_CACHE):
        with open(MCAP_CACHE) as f:
            mcaps = json.load(f)
    print(f"Market cap cache: {len(mcaps)} tickers")

    # All long qualifying events (broad filter first — gap >3%, vol >1.5x)
    long_mask = (
        (db["gap_pct"] > 3)
        & (db["reaction_day_close"] > db["reaction_day_open"])
        & (db["volume_multiple"] > 1.5)
    )
    long_q = db[long_mask].copy()
    print(f"Long qualifying (broad): {len(long_q)} across {long_q['ticker'].nunique()} tickers")

    all_tickers = sorted(long_q["ticker"].unique())

    # Storage: list of trade dicts with bucket info
    all_trades = []

    done = 0
    total = len(all_tickers)

    for ticker in all_tickers:
        done += 1
        mcap_val = mcaps.get(ticker)
        if not mcap_val:
            continue
        bucket = mcap_bucket(mcap_val / 1e9)
        cfg = TIER_CONFIG[bucket]

        # Filter events for this ticker using tiered thresholds
        ticker_events = long_q[long_q["ticker"] == ticker]
        ticker_events = ticker_events[
            (ticker_events["gap_pct"] > cfg["gap_min"])
            & (ticker_events["volume_multiple"] > cfg["vol_min"])
        ]
        if ticker_events.empty:
            continue

        try:
            ann_dates = pd.to_datetime(ticker_events["announcement_date"])
            start = (ann_dates.min() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
            end = (ann_dates.max() + pd.Timedelta(days=25)).strftime("%Y-%m-%d")

            hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
            if hist.empty:
                continue
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)

            dates = hist.index

            for _, row in ticker_events.iterrows():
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

                # ATR(14)
                tr_values = []
                for k in range(reaction_idx - 13, reaction_idx + 1):
                    h = hist.iloc[k]["High"]
                    l = hist.iloc[k]["Low"]
                    pc = hist.iloc[k - 1]["Close"] if k > 0 else l
                    tr = max(h - l, abs(h - pc), abs(l - pc))
                    tr_values.append(tr)
                atr_14 = np.mean(tr_values)

                results = simulate_trade(
                    hist, reaction_idx, d1_close, d1_low,
                    atr_14, cfg["atr_mult"], max_hold=1
                )
                for result in results:
                    result["ticker"] = ticker
                    result["bucket"] = bucket
                    result["gap_pct"] = row["gap_pct"]
                    result["vol_mult"] = row["volume_multiple"]
                    result["atr_mult"] = cfg["atr_mult"]
                    all_trades.append(result)

        except Exception:
            pass

        if done % 10 == 0:
            print(f"  ... {done}/{total} tickers done")
        time.sleep(0.3)

    # ====================================================================
    # RESULTS
    # ====================================================================
    trades_df = pd.DataFrame(all_trades)
    trades_df = trades_df.sort_values("entry_date").reset_index(drop=True)
    trades_df["cumul_r"] = trades_df["r_mult"].cumsum()

    print("\n" + "=" * 80)
    print("  TIERED STRATEGY — Risk-Normalized Results (1-Day Hold)")
    print("  Mega/Large: gap>3% vol>1.5x, 0.5x ATR stop")
    print("  Mid/Small:  gap>5% vol>2.0x, 1.0x ATR stop")
    print("=" * 80)

    # Stats by bucket
    for bucket in BUCKET_ORDER:
        bdf = trades_df[trades_df["bucket"] == bucket]
        if len(bdf) < 5:
            print(f"\n  {bucket}: {len(bdf)} trades (insufficient)")
            continue
        rets = bdf["ret_pct"]
        r_mults = bdf["r_mult"]
        n = len(bdf)
        wr = (rets > 0).sum() / n * 100
        stopped = bdf["stopped"].sum() / n * 100
        gross_w = r_mults[r_mults > 0].sum()
        gross_l = abs(r_mults[r_mults <= 0].sum())
        r_pf = gross_w / gross_l if gross_l > 0 else float("inf")
        r_sharpe = (r_mults.mean() / r_mults.std() * np.sqrt(252)) if r_mults.std() > 0 else 0

        cfg = TIER_CONFIG[bucket]
        print(f"\n  {bucket}  (gap>{cfg['gap_min']}%, vol>{cfg['vol_min']}x, {cfg['atr_mult']}x ATR)")
        print(f"    Trades:      {n}")
        print(f"    Win Rate:    {wr:.1f}%")
        print(f"    Stopped Out: {stopped:.1f}%")
        print(f"    R/trade:     {r_mults.mean():+.3f}R")
        print(f"    R-PF:        {r_pf:.2f}")
        print(f"    R-Sharpe:    {r_sharpe:+.2f}")
        print(f"    R-Cumul:     {r_mults.sum():+.1f}R")
        print(f"    Raw Mean:    {rets.mean():+.3f}%")
        print(f"    Raw Cumul:   {rets.sum():+.1f}%")

    # Combined stats
    print("\n  " + "-" * 60)
    print("  COMBINED (ALL BUCKETS)")
    rets = trades_df["ret_pct"]
    r_mults = trades_df["r_mult"]
    n = len(trades_df)
    wr = (rets > 0).sum() / n * 100
    stopped = trades_df["stopped"].sum() / n * 100
    gross_w = r_mults[r_mults > 0].sum()
    gross_l = abs(r_mults[r_mults <= 0].sum())
    r_pf = gross_w / gross_l if gross_l > 0 else float("inf")
    r_sharpe = (r_mults.mean() / r_mults.std() * np.sqrt(252)) if r_mults.std() > 0 else 0
    raw_sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0

    print(f"    Trades:      {n}")
    print(f"    Win Rate:    {wr:.1f}%")
    print(f"    Stopped Out: {stopped:.1f}%")
    print(f"    R/trade:     {r_mults.mean():+.3f}R")
    print(f"    R-PF:        {r_pf:.2f}")
    print(f"    R-Sharpe:    {r_sharpe:+.2f}")
    print(f"    R-Cumul:     {r_mults.sum():+.1f}R")
    print(f"    Raw Mean:    {rets.mean():+.3f}%")
    print(f"    Raw Sharpe:  {raw_sharpe:+.2f}")
    print(f"    Raw Cumul:   {rets.sum():+.1f}%")

    # ====================================================================
    # EQUITY CURVE
    # ====================================================================
    os.makedirs(ANALYSIS_DIR, exist_ok=True)

    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    # Header
    fig.text(0.5, 0.96, "Tiered Strategy: Equity Curve (Risk-Normalized)",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925,
             "Mega/Large: Gap>3% Vol>1.5x, 0.5 ATR Stop  |  Mid/Small: Gap>5% Vol>2x, 1.0 ATR Stop  |  1R per trade",
             ha="center", va="top", fontsize=11, color=DIM)

    # Main equity curve
    ax1 = fig.add_axes([0.06, 0.40, 0.88, 0.48])
    ax1.set_facecolor(CARD)

    # Plot by bucket (stacked contribution)
    entry_dates = pd.to_datetime(trades_df["entry_date"])

    # Overall equity curve
    ax1.plot(entry_dates, trades_df["cumul_r"], color=WHITE, linewidth=2.5,
             label=f"Combined ({n} trades)", zorder=5)
    ax1.fill_between(entry_dates, 0, trades_df["cumul_r"],
                     where=trades_df["cumul_r"] >= 0, alpha=0.15, color=GREEN)
    ax1.fill_between(entry_dates, 0, trades_df["cumul_r"],
                     where=trades_df["cumul_r"] < 0, alpha=0.15, color=RED)

    # Per-bucket equity curves
    for bucket in BUCKET_ORDER:
        bdf = trades_df[trades_df["bucket"] == bucket].copy()
        if len(bdf) < 5:
            continue
        bdf = bdf.sort_values("entry_date")
        bdf["bucket_cumul_r"] = bdf["r_mult"].cumsum()
        b_dates = pd.to_datetime(bdf["entry_date"])
        ax1.plot(b_dates, bdf["bucket_cumul_r"], linewidth=1.2,
                 color=BUCKET_COLORS[bucket], alpha=0.7,
                 label=f"{bucket.split(' ')[0]} ({len(bdf)})")

    ax1.axhline(0, color=AMBER, linewidth=0.8, linestyle="--", alpha=0.5)
    ax1.set_ylabel("Cumulative R-Multiples", fontsize=11, color=TEXT)
    ax1.set_xlabel("Trade Date", fontsize=11, color=TEXT)
    ax1.legend(fontsize=9, loc="upper left", facecolor=CARD, edgecolor=GRID,
               labelcolor=TEXT, ncol=3)
    ax1.tick_params(colors=TEXT, labelsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(GRID)
    ax1.spines["bottom"].set_color(GRID)
    ax1.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)

    # Stat cards at bottom
    card_y = 0.04
    card_h = 0.26
    card_w = 0.17
    gap_x = 0.025

    cards = [
        {"title": "TRADES", "value": str(n), "sub": "",
         "color": CYAN},
        {"title": "WIN RATE", "value": f"{wr:.1f}%", "sub": f"Stopped: {stopped:.1f}%",
         "color": GREEN if wr > 55 else AMBER},
        {"title": "R / TRADE", "value": f"{r_mults.mean():+.3f}R", "sub": "Expectancy per trade",
         "color": GREEN if r_mults.mean() > 0 else RED},
        {"title": "R-SHARPE", "value": f"{r_sharpe:+.2f}", "sub": "Annualized",
         "color": GREEN if r_sharpe > 2 else AMBER},
        {"title": "R-CUMULATIVE", "value": f"{r_mults.sum():+.1f}R", "sub": f"PF: {r_pf:.2f}",
         "color": GREEN if r_mults.sum() > 0 else RED},
    ]

    for ci, c in enumerate(cards):
        cx = 0.03 + ci * (card_w + gap_x)
        rect = mpatches.FancyBboxPatch(
            (cx, card_y), card_w, card_h,
            boxstyle="round,pad=0.01", facecolor=CARD,
            edgecolor=c["color"], linewidth=2, transform=fig.transFigure,
        )
        fig.patches.append(rect)
        fig.text(cx + card_w / 2, card_y + card_h - 0.015, c["title"],
                 ha="center", va="top", fontsize=9, fontweight="bold", color=c["color"])
        fig.text(cx + card_w / 2, card_y + card_h / 2 + 0.01, c["value"],
                 ha="center", va="center", fontsize=22, fontweight="bold", color=WHITE)
        if c["sub"]:
            fig.text(cx + card_w / 2, card_y + 0.03, c["sub"],
                     ha="center", va="center", fontsize=8, color=DIM)

    # Footer
    fig.text(0.5, 0.008,
             "Data: yfinance  |  S&P 500  |  Risk-normalized: 1R = stop distance per trade  |  Market caps as of June 2025",
             ha="center", fontsize=8, color=DIM)

    path = os.path.join(ANALYSIS_DIR, "sp500_tiered_strategy_equity_curve.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"\nSaved: {path}")
    plt.close(fig)

    # Save trades CSV
    csv_path = os.path.join(OUT_DIR, "sp500_tiered_strategy_trades.csv")
    trades_df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()

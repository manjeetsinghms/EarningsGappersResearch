"""
Tiered Strategy — 15-Year Backtest (June 2011 – June 2026)

Combined tiered thresholds + tiered ATR stops.
Mega/Large:  gap >3%, vol >1.5x, 0.5x ATR stop
Mid/Small:   gap >5%, vol >2.0x, 1.0x ATR stop

Risk-normalized position sizing: each trade risks 1R.
Generates equity curve, stats, and presentation slide.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import time
import os
import json
import sys

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
ANALYSIS_DIR = os.path.join(OUT_DIR, "analysis_sp500")
MCAP_CACHE = os.path.join(OUT_DIR, "misc", "sp500_marketcap_cache.json")
DB_CSV = os.path.join(OUT_DIR, "misc", "sp500_earnings_gappers_15yr.csv")

# 15-year window
START_DATE = "2011-06-15"
END_DATE = "2026-06-15"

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


def fetch_market_caps(tickers, mcaps):
    """Fetch missing market caps from yfinance."""
    missing = [t for t in tickers if t not in mcaps]
    if not missing:
        return mcaps

    print(f"  Fetching market caps for {len(missing)} tickers...")
    batch_size = 50
    for i in range(0, len(missing), batch_size):
        batch = missing[i:i+batch_size]
        for ticker in batch:
            try:
                info = yf.Ticker(ticker).fast_info
                mc = getattr(info, "market_cap", None)
                if mc and mc > 0:
                    mcaps[ticker] = mc
            except Exception:
                pass
        if i + batch_size < len(missing):
            print(f"    ... {min(i+batch_size, len(missing))}/{len(missing)} done")
            time.sleep(1)

    # Save updated cache
    try:
        with open(MCAP_CACHE, "w") as f:
            json.dump(mcaps, f, indent=2)
        print(f"  Updated market cap cache: {len(mcaps)} tickers")
    except Exception:
        pass

    return mcaps


def simulate_trade(hist, reaction_idx, d1_close, d1_low, atr_14, atr_mult, max_hold=1):
    """Simulate long pullback-buy trades with re-entry after stop-out."""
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
                    return trades
            if not traded:
                return trades
        else:
            entry_offset += 1
    return trades


def main():
    print("=" * 70)
    print("  TIERED STRATEGY — 15-Year Backtest (June 2011 – June 2026)")
    print("=" * 70)

    db = pd.read_csv(DB_CSV)
    db["announcement_date"] = pd.to_datetime(db["announcement_date"])
    print(f"Loaded {len(db)} rows from database")
    print(f"  Full date range: {db['announcement_date'].min().date()} to {db['announcement_date'].max().date()}")

    # Filter to 15-year window
    db = db[(db["announcement_date"] >= START_DATE) & (db["announcement_date"] <= END_DATE)]
    print(f"  After 15yr filter ({START_DATE} to {END_DATE}): {len(db)} rows")

    # Market caps
    mcaps = {}
    if os.path.exists(MCAP_CACHE):
        with open(MCAP_CACHE) as f:
            mcaps = json.load(f)
    print(f"Market cap cache: {len(mcaps)} tickers")

    # All long qualifying events (broad filter first)
    long_mask = (
        (db["gap_pct"] > 3)
        & (db["reaction_day_close"] > db["reaction_day_open"])
        & (db["volume_multiple"] > 1.5)
    )
    long_q = db[long_mask].copy()
    print(f"Long qualifying (broad): {len(long_q)} across {long_q['ticker'].nunique()} tickers")

    all_tickers = sorted(long_q["ticker"].unique())

    # Fetch missing market caps
    mcaps = fetch_market_caps(all_tickers, mcaps)

    # Storage
    all_trades = []
    skipped_no_mcap = 0

    done = 0
    total = len(all_tickers)

    for ticker in all_tickers:
        done += 1
        mcap_val = mcaps.get(ticker)
        if not mcap_val:
            skipped_no_mcap += 1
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

        except Exception as e:
            pass

        if done % 20 == 0:
            print(f"  ... {done}/{total} tickers done ({len(all_trades)} trades so far)")
        time.sleep(0.3)

    print(f"\n  Skipped {skipped_no_mcap} tickers (no market cap)")

    if not all_trades:
        print("ERROR: No trades generated!")
        return

    # ====================================================================
    # RESULTS
    # ====================================================================
    trades_df = pd.DataFrame(all_trades)
    trades_df = trades_df.sort_values("entry_date").reset_index(drop=True)
    trades_df["cumul_r"] = trades_df["r_mult"].cumsum()

    print("\n" + "=" * 80)
    print("  TIERED STRATEGY — 15-Year Risk-Normalized Results (1-Day Hold)")
    print("  Period: June 2011 – June 2026")
    print("  Mega/Large: gap>3% vol>1.5x, 0.5x ATR stop")
    print("  Mid/Small:  gap>5% vol>2.0x, 1.0x ATR stop")
    print("=" * 80)

    # Collect stats for slide generation
    bucket_stats = {}

    for bucket in BUCKET_ORDER:
        bdf = trades_df[trades_df["bucket"] == bucket]
        if len(bdf) < 2:
            print(f"\n  {bucket}: {len(bdf)} trades (insufficient)")
            bucket_stats[bucket] = None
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
        r_cumul = r_mults.sum()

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

        bucket_stats[bucket] = {
            "n": n, "wr": wr, "stopped": stopped,
            "r_per_trade": r_mults.mean(), "r_pf": r_pf,
            "r_sharpe": r_sharpe, "r_cumul": r_cumul,
        }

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

    combined_stats = {
        "n": n, "wr": wr, "stopped": stopped,
        "r_per_trade": r_mults.mean(), "r_pf": r_pf,
        "r_sharpe": r_sharpe, "r_cumul": r_mults.sum(),
        "raw_sharpe": raw_sharpe, "raw_cumul": rets.sum(),
    }

    # ====================================================================
    # SAVE TRADES CSV
    # ====================================================================
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    csv_path = os.path.join(ANALYSIS_DIR, "sp500_tiered_15yr_trades.csv")
    trades_df.to_csv(csv_path, index=False)
    print(f"\nSaved trades: {csv_path}")

    # ====================================================================
    # EQUITY CURVE
    # ====================================================================
    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    fig.text(0.5, 0.96, "Tiered Strategy: Equity Curve — 15-Year Backtest (2011–2026)",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925,
             "Mega/Large: Gap>3% Vol>1.5x, 0.5 ATR Stop  |  Mid/Small: Gap>5% Vol>2x, 1.0 ATR Stop  |  1R per trade",
             ha="center", va="top", fontsize=11, color=DIM)

    ax1 = fig.add_axes([0.06, 0.40, 0.88, 0.48])
    ax1.set_facecolor(CARD)

    entry_dates = pd.to_datetime(trades_df["entry_date"])

    ax1.plot(entry_dates, trades_df["cumul_r"], color=WHITE, linewidth=2.5,
             label=f"Combined ({n} trades)", zorder=5)
    ax1.fill_between(entry_dates, 0, trades_df["cumul_r"],
                     where=trades_df["cumul_r"] >= 0, alpha=0.15, color=GREEN)
    ax1.fill_between(entry_dates, 0, trades_df["cumul_r"],
                     where=trades_df["cumul_r"] < 0, alpha=0.15, color=RED)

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

    # Stat cards
    card_y = 0.04
    card_h = 0.26
    card_w = 0.17
    gap_x = 0.025

    cards_data = [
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

    for ci, c in enumerate(cards_data):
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

    fig.text(0.5, 0.008,
             "Data: yfinance  |  S&P 500  |  15-Year Period (Jun 2011 – Jun 2026)  |  1R risk per trade",
             ha="center", fontsize=8, color=DIM)

    eq_path = os.path.join(ANALYSIS_DIR, "sp500_tiered_15yr_equity_curve.png")
    fig.savefig(eq_path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {eq_path}")
    plt.close(fig)

    # ====================================================================
    # PRESENTATION SLIDE
    # ====================================================================
    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    fig.text(0.5, 0.96, "Tiered Strategy: 15-Year Backtest (2011–2026)",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925,
             "S&P 500  |  Mega/Large: Gap>3% Vol>1.5x, 0.5 ATR  |  Mid/Small: Gap>5% Vol>2x, 1.0 ATR  |  1-Day Hold  |  1R per trade",
             ha="center", va="top", fontsize=10, color=DIM)

    # Headline stat cards
    card_y = 0.76
    card_h = 0.12
    card_w = 0.155

    headline_cards = [
        {"x": 0.03, "title": "R-SHARPE", "value": f"{r_sharpe:.2f}", "sub": "Annualized", "color": GREEN},
        {"x": 0.20, "title": "WIN RATE", "value": f"{wr:.1f}%", "sub": f"Stopped: {stopped:.1f}%", "color": GREEN},
        {"x": 0.37, "title": "R / TRADE", "value": f"{r_mults.mean():+.3f}R", "sub": "Expectancy", "color": GREEN},
        {"x": 0.54, "title": "PROFIT FACTOR", "value": f"{r_pf:.2f}", "sub": "R-normalized", "color": GREEN},
        {"x": 0.71, "title": "R-CUMULATIVE", "value": f"{r_mults.sum():+.1f}R", "sub": f"{n} trades", "color": CYAN},
        {"x": 0.88, "title": "RAW CUMUL", "value": f"{rets.sum():+.0f}%", "sub": f"Sharpe {raw_sharpe:.2f}", "color": CYAN},
    ]

    for c in headline_cards:
        rect = mpatches.FancyBboxPatch(
            (c["x"], card_y), card_w, card_h,
            boxstyle="round,pad=0.01", facecolor=CARD,
            edgecolor=c["color"], linewidth=2, transform=fig.transFigure,
        )
        fig.patches.append(rect)
        fig.text(c["x"] + card_w / 2, card_y + card_h - 0.012, c["title"],
                 ha="center", va="top", fontsize=8, fontweight="bold", color=c["color"])
        fig.text(c["x"] + card_w / 2, card_y + card_h / 2 + 0.005, c["value"],
                 ha="center", va="center", fontsize=20, fontweight="bold", color=WHITE)
        fig.text(c["x"] + card_w / 2, card_y + 0.025, c["sub"],
                 ha="center", va="center", fontsize=8, color=DIM)

    # Bar chart
    ax1 = fig.add_axes([0.06, 0.32, 0.42, 0.36])
    ax1.set_facecolor(CARD)

    buckets_labels = ["Mega\n>$200B", "Large\n$50-200B", "Mid\n$15-50B", "Small\n<$15B"]
    r_sharpes_list = []
    r_per_trade_list = []
    trades_n_list = []
    bcolors = [GREEN, CYAN, AMBER, RED]

    for bucket in BUCKET_ORDER:
        bs = bucket_stats.get(bucket)
        if bs:
            r_sharpes_list.append(bs["r_sharpe"])
            r_per_trade_list.append(bs["r_per_trade"])
            trades_n_list.append(bs["n"])
        else:
            r_sharpes_list.append(0)
            r_per_trade_list.append(0)
            trades_n_list.append(0)

    x = np.arange(len(buckets_labels))
    w = 0.3

    bars_s = ax1.bar(x - w / 2, r_sharpes_list, w, color=bcolors, alpha=0.85, label="R-Sharpe")
    bars_r = ax1.bar(x + w / 2, [r * 10 for r in r_per_trade_list], w,
                     color=bcolors, alpha=0.4, label="R/trade \u00d710")

    for i, (bar, s) in enumerate(zip(bars_s, r_sharpes_list)):
        ax1.text(bar.get_x() + bar.get_width() / 2, s + 0.15,
                 f"{s:.2f}", ha="center", fontsize=8, color=bcolors[i], fontweight="bold")

    for i, (bar, r, n_b) in enumerate(zip(bars_r, r_per_trade_list, trades_n_list)):
        ax1.text(bar.get_x() + bar.get_width() / 2, r * 10 + 0.15,
                 f"+{r:.3f}R\n(n={n_b})", ha="center", fontsize=7, color=bcolors[i])

    ax1.axhline(0, color=TEXT, linewidth=0.5, alpha=0.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(buckets_labels, fontsize=9, color=TEXT)
    ax1.set_title("R-Sharpe & Expectancy by Market Cap Bucket",
                  fontsize=11, color=TEXT, fontweight="bold", pad=10)
    ax1.legend(fontsize=9, loc="upper right", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    max_val = max(max(r_sharpes_list), max([r * 10 for r in r_per_trade_list])) if r_sharpes_list else 6
    ax1.set_ylim(0, max(6, max_val + 1))
    ax1.tick_params(colors=TEXT, labelsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(GRID)
    ax1.spines["bottom"].set_color(GRID)
    ax1.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)

    # Table
    ax2 = fig.add_axes([0.55, 0.32, 0.42, 0.36])
    ax2.set_facecolor(CARD)
    ax2.axis("off")
    ax2.set_title("Per-Bucket Breakdown", fontsize=12, color=TEXT, fontweight="bold", pad=12)

    table_data = [["", "Trades", "WR", "Stop%", "R/trade", "R-PF", "R-Sharpe", "R-Cumul"]]
    bucket_short = ["Mega", "Large", "Mid", "Small"]
    row_colors = [CYAN]

    for i, bucket in enumerate(BUCKET_ORDER):
        bs = bucket_stats.get(bucket)
        if bs:
            table_data.append([
                bucket_short[i], str(bs["n"]), f"{bs['wr']:.1f}%", f"{bs['stopped']:.1f}%",
                f"{bs['r_per_trade']:+.3f}R", f"{bs['r_pf']:.2f}",
                f"{bs['r_sharpe']:.2f}", f"{bs['r_cumul']:+.1f}R"
            ])
        else:
            table_data.append([bucket_short[i], "0", "—", "—", "—", "—", "—", "—"])
        row_colors.append(bcolors[i])

    table_data.append([
        "ALL", str(n), f"{wr:.1f}%", f"{stopped:.1f}%",
        f"{r_mults.mean():+.3f}R", f"{r_pf:.2f}",
        f"{r_sharpe:.2f}", f"{r_mults.sum():+.1f}R"
    ])
    row_colors.append(WHITE)

    col_x = [0.01, 0.11, 0.22, 0.34, 0.47, 0.61, 0.74, 0.88]

    for ri, row_data in enumerate(table_data):
        y = 0.92 - ri * 0.14
        for ci, cell in enumerate(row_data):
            if ri == 0:
                color = CYAN; weight = "bold"; size = 9
            elif ci == 0:
                color = row_colors[ri]; weight = "bold"; size = 10
            elif ri == len(table_data) - 1:
                color = WHITE; weight = "bold"; size = 10
            else:
                color = TEXT; weight = "normal"; size = 9

            ha = "left" if ci == 0 else "center"
            ax2.text(col_x[ci], y, cell, ha=ha, va="center", fontsize=size,
                     color=color, fontweight=weight, transform=ax2.transAxes)

        if ri == 0:
            ax2.plot([0.0, 1.0], [0.84, 0.84], color=GRID, linewidth=0.8,
                     transform=ax2.transAxes, clip_on=False)
        if ri == len(table_data) - 2:
            ax2.plot([0.0, 1.0], [y - 0.07, y - 0.07], color=GRID, linewidth=1.2,
                     transform=ax2.transAxes, clip_on=False)

    # Tier rules card
    ins_x = 0.55
    ins_y = 0.04
    ins_w = 0.42
    ins_h = 0.22
    rect_ins = mpatches.FancyBboxPatch(
        (ins_x, ins_y), ins_w, ins_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=GREEN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_ins)

    fig.text(ins_x + 0.015, ins_y + ins_h - 0.015, "TIERED FILTER RULES",
             va="top", fontsize=11, fontweight="bold", color=GREEN)

    tier_lines = [
        (GREEN, "Mega (>$200B):",  "Gap>3%, Vol>1.5x, 0.5 ATR stop"),
        (CYAN,  "Large ($50-200B):", "Gap>3%, Vol>1.5x, 0.5 ATR stop"),
        (AMBER, "Mid ($15-50B):",  "Gap>5%, Vol>2.0x, 1.0 ATR stop"),
        (RED,   "Small (<$15B):",  "Gap>5%, Vol>2.0x, 1.0 ATR stop"),
    ]

    for i, (color, label, rule) in enumerate(tier_lines):
        y_pos = ins_y + ins_h - 0.055 - i * 0.042
        fig.text(ins_x + 0.015, y_pos, label, fontsize=9, fontweight="bold", color=color)
        fig.text(ins_x + 0.17, y_pos, rule, fontsize=9, color=WHITE)

    # Yearly breakdown card
    ev_x = 0.06
    ev_y = 0.04
    ev_w = 0.42
    ev_h = 0.22
    rect_ev = mpatches.FancyBboxPatch(
        (ev_x, ev_y), ev_w, ev_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=CYAN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_ev)

    fig.text(ev_x + 0.015, ev_y + ev_h - 0.015, "YEARLY R-PERFORMANCE",
             va="top", fontsize=11, fontweight="bold", color=CYAN)

    trades_df["entry_year"] = pd.to_datetime(trades_df["entry_date"]).dt.year
    yearly = trades_df.groupby("entry_year")["r_mult"].agg(["sum", "count"])

    # Show up to 7 years in the card
    years_to_show = yearly.tail(7)
    for i, (yr, row_yr) in enumerate(years_to_show.iterrows()):
        y_pos = ev_y + ev_h - 0.055 - i * 0.025
        r_sum = row_yr["sum"]
        n_yr = int(row_yr["count"])
        yr_color = GREEN if r_sum > 0 else RED
        fig.text(ev_x + 0.015, y_pos, f"{yr}:", fontsize=8, fontweight="bold", color=DIM)
        fig.text(ev_x + 0.06, y_pos, f"{r_sum:+.1f}R  ({n_yr} trades)", fontsize=8, color=yr_color)

    # Footer
    fig.text(0.5, 0.008,
             f"Data: yfinance  |  S&P 500  |  15-Year Period (Jun 2011 – Jun 2026)  |  1R risk per trade  |  Market caps as of Jun 2025",
             ha="center", fontsize=8, color=DIM)

    slide_path = os.path.join(ANALYSIS_DIR, "sp500_tiered_15yr_slide.png")
    fig.savefig(slide_path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {slide_path}")
    plt.close(fig)

    # ====================================================================
    # SAVE LOG
    # ====================================================================
    log_path = os.path.join(ANALYSIS_DIR, "sp500_tiered_15yr_log.txt")
    with open(log_path, "w") as f:
        f.write("TIERED STRATEGY — 15-Year Backtest (June 2011 – June 2026)\n")
        f.write("=" * 70 + "\n")
        f.write(f"Period: {START_DATE} to {END_DATE}\n")
        f.write(f"Mega/Large: gap>3% vol>1.5x, 0.5x ATR stop\n")
        f.write(f"Mid/Small:  gap>5% vol>2.0x, 1.0x ATR stop\n\n")

        for bucket in BUCKET_ORDER:
            bs = bucket_stats.get(bucket)
            if not bs:
                f.write(f"{bucket}: insufficient data\n\n")
                continue
            cfg = TIER_CONFIG[bucket]
            f.write(f"{bucket}  (gap>{cfg['gap_min']}%, vol>{cfg['vol_min']}x, {cfg['atr_mult']}x ATR)\n")
            f.write(f"  Trades:      {bs['n']}\n")
            f.write(f"  Win Rate:    {bs['wr']:.1f}%\n")
            f.write(f"  Stopped Out: {bs['stopped']:.1f}%\n")
            f.write(f"  R/trade:     {bs['r_per_trade']:+.3f}R\n")
            f.write(f"  R-PF:        {bs['r_pf']:.2f}\n")
            f.write(f"  R-Sharpe:    {bs['r_sharpe']:+.2f}\n")
            f.write(f"  R-Cumul:     {bs['r_cumul']:+.1f}R\n\n")

        f.write("-" * 60 + "\n")
        f.write("COMBINED (ALL BUCKETS)\n")
        f.write(f"  Trades:      {n}\n")
        f.write(f"  Win Rate:    {wr:.1f}%\n")
        f.write(f"  Stopped Out: {stopped:.1f}%\n")
        f.write(f"  R/trade:     {r_mults.mean():+.3f}R\n")
        f.write(f"  R-PF:        {r_pf:.2f}\n")
        f.write(f"  R-Sharpe:    {r_sharpe:+.2f}\n")
        f.write(f"  R-Cumul:     {r_mults.sum():+.1f}R\n")
        f.write(f"  Raw Mean:    {rets.mean():+.3f}%\n")
        f.write(f"  Raw Sharpe:  {raw_sharpe:+.2f}\n")
        f.write(f"  Raw Cumul:   {rets.sum():+.1f}%\n\n")

        f.write("YEARLY BREAKDOWN\n")
        for yr, row_yr in yearly.iterrows():
            f.write(f"  {yr}: {row_yr['sum']:+.1f}R  ({int(row_yr['count'])} trades)\n")

    print(f"Saved: {log_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()

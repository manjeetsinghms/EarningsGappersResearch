"""
Post-Earnings Gap-Up Follow-Through Analysis — Charts
Plots support-level stats and pullback-buy strategy returns.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import time
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
DB_CSV = os.path.join(OUT_DIR, "sp100_earnings_gappers.csv")

# Dark theme colors
BG = "#181C20"
CARD = "#23272E"
TEXT = "#E0E0E0"
GRID = "#333840"
CYAN = "#00E5FF"
MAGENTA = "#FF4081"
GREEN = "#69F0AE"
AMBER = "#FFD740"
ORANGE = "#FF7043"
BLUE = "#448AFF"


def fetch_followthrough(qualified):
    """Fetch day 2-6 OHLCV for qualifying cases."""
    results = []
    done = 0
    total = qualified["ticker"].nunique()
    for ticker, group in qualified.groupby("ticker"):
        done += 1
        try:
            ann_dates = pd.to_datetime(group["announcement_date"])
            start = (ann_dates.min() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
            end = (ann_dates.max() + pd.Timedelta(days=15)).strftime("%Y-%m-%d")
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
                prev_close = hist.loc[dates[ann_idx - 1], "Close"]
                same_gap = abs(
                    (hist.loc[ann_trading, "Open"] - prev_close) / prev_close * 100
                )
                if ann_idx + 1 < len(dates):
                    ann_close = hist.loc[ann_trading, "Close"]
                    next_gap = abs(
                        (hist.loc[dates[ann_idx + 1], "Open"] - ann_close)
                        / ann_close
                        * 100
                    )
                    reaction_idx = (
                        ann_idx + 1 if next_gap > same_gap else ann_idx
                    )
                else:
                    reaction_idx = ann_idx

                rec = {
                    "ticker": row["ticker"],
                    "announcement_date": row["announcement_date"],
                    "gap_pct": row["gap_pct"],
                    "volume_multiple": row["volume_multiple"],
                    "day1_open": hist.iloc[reaction_idx]["Open"],
                    "day1_close": hist.iloc[reaction_idx]["Close"],
                    "day1_high": hist.iloc[reaction_idx]["High"],
                    "day1_low": hist.iloc[reaction_idx]["Low"],
                }
                for off in range(1, 8):  # day2 through day8
                    di = reaction_idx + off
                    if di < len(dates):
                        d = off + 1
                        rec[f"day{d}_open"] = hist.iloc[di]["Open"]
                        rec[f"day{d}_close"] = hist.iloc[di]["Close"]
                        rec[f"day{d}_high"] = hist.iloc[di]["High"]
                        rec[f"day{d}_low"] = hist.iloc[di]["Low"]
                results.append(rec)
        except Exception as e:
            print(f"  {ticker}: ERROR {e}")
        if done % 10 == 0:
            print(f"  ... {done}/{total} tickers done")
        time.sleep(0.3)
    return pd.DataFrame(results)


def compute_breach_rates(rdf, ref_col):
    """Compute % of cases that closed below ref_col within 1-5 days."""
    rates = []
    for lookback in range(1, 6):
        valid = breached = 0
        for _, row in rdf.iterrows():
            ref = row[ref_col]
            has_all = all(
                pd.notna(row.get(f"day{d}_close")) for d in range(2, 2 + lookback)
            )
            if not has_all:
                continue
            valid += 1
            for d in range(2, 2 + lookback):
                val = row.get(f"day{d}_close")
                if pd.notna(val) and val < ref:
                    breached += 1
                    break
        rates.append(breached / valid * 100 if valid else 0)
    return rates


def compute_pullback_strategy(rdf):
    """
    Strategy: after a qualifying gap-up, if a subsequent day closes
    below Day 1 close BUT above Day 1 low, buy at that close.
    Hold for 1, 2, or 3 days. Compute returns.
    """
    trades_1d = []
    trades_2d = []
    trades_3d = []

    for _, row in rdf.iterrows():
        d1_close = row["day1_close"]
        d1_low = row["day1_low"]

        # Look for a pullback entry on days 2-5
        for entry_day in range(2, 6):
            entry_close_col = f"day{entry_day}_close"
            entry_close = row.get(entry_close_col)
            if pd.isna(entry_close):
                continue

            # Entry condition: close below day1 close but above day1 low
            if entry_close < d1_close and entry_close > d1_low:
                buy_price = entry_close

                # Hold 1 day
                exit_1d = row.get(f"day{entry_day + 1}_close")
                if pd.notna(exit_1d):
                    trades_1d.append(
                        {
                            "ticker": row["ticker"],
                            "entry_day": entry_day,
                            "buy": buy_price,
                            "sell": exit_1d,
                            "ret_pct": (exit_1d - buy_price) / buy_price * 100,
                            "gap_pct": row["gap_pct"],
                            "volume_multiple": row["volume_multiple"],
                        }
                    )

                # Hold 2 days
                exit_2d = row.get(f"day{entry_day + 2}_close")
                if pd.notna(exit_2d):
                    trades_2d.append(
                        {
                            "ticker": row["ticker"],
                            "entry_day": entry_day,
                            "buy": buy_price,
                            "sell": exit_2d,
                            "ret_pct": (exit_2d - buy_price) / buy_price * 100,
                        }
                    )

                # Hold 3 days
                exit_3d = row.get(f"day{entry_day + 3}_close")
                if pd.notna(exit_3d):
                    trades_3d.append(
                        {
                            "ticker": row["ticker"],
                            "entry_day": entry_day,
                            "buy": buy_price,
                            "sell": exit_3d,
                            "ret_pct": (exit_3d - buy_price) / buy_price * 100,
                        }
                    )
                break  # only take first pullback entry per earnings event

    return (
        pd.DataFrame(trades_1d),
        pd.DataFrame(trades_2d),
        pd.DataFrame(trades_3d),
    )


def style_ax(ax):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, alpha=0.5, linewidth=0.5)


def main(csv_path=None, prefix="earnings_gapup"):
    db_csv = csv_path or DB_CSV
    df = pd.read_csv(db_csv)
    print(f"Loaded {len(df)} rows from {os.path.basename(db_csv)}")

    # Two volume thresholds
    thresholds = [
        ("Vol > 1.5x", 1.5),
        ("Vol > 3.0x", 3.0),
    ]

    datasets = {}
    for label, vol_min in thresholds:
        mask = (
            (df["gap_pct"] > 3)
            & (df["reaction_day_close"] > df["reaction_day_open"])
            & (df["volume_multiple"] > vol_min)
        )
        qualified = df[mask].copy()
        print(f"{label}: {len(qualified)} qualifying cases")
        datasets[label] = qualified

    # Fetch follow-through data for the larger set (1.5x superset of 3.0x)
    print("\nFetching follow-through data...")
    all_qualified = datasets["Vol > 1.5x"]
    rdf_all = fetch_followthrough(all_qualified)
    print(f"Got data for {len(rdf_all)} cases")

    # Split by volume threshold
    rdf_15 = rdf_all.copy()
    rdf_30 = rdf_all[rdf_all["volume_multiple"] > 3.0].copy()

    print(f"Vol >1.5x: {len(rdf_15)} cases")
    print(f"Vol >3.0x: {len(rdf_30)} cases")

    # === FIGURE 1: Breach Rates Comparison ===
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "Post-Earnings Gap-Up: How Often Does Support Break?",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5, 0.915,
        "Filter: Gap >3%  |  Bullish Close Day 1  |  High Volume",
        color="#888", fontsize=10, ha="center",
    )

    days = [1, 2, 3, 4, 5]
    bar_width = 0.35

    for ax_idx, (ref_col, ref_label) in enumerate(
        [("day1_close", "Day 1 Close"), ("day1_low", "Day 1 Low")]
    ):
        ax = axes[ax_idx]
        style_ax(ax)

        rates_15 = compute_breach_rates(rdf_15, ref_col)
        rates_30 = compute_breach_rates(rdf_30, ref_col)

        x = np.arange(len(days))
        bars1 = ax.bar(
            x - bar_width / 2, rates_15, bar_width,
            label=f"Vol >1.5x (n={len(rdf_15)})",
            color=CYAN, alpha=0.85, edgecolor="none",
        )
        bars2 = ax.bar(
            x + bar_width / 2, rates_30, bar_width,
            label=f"Vol >3.0x (n={len(rdf_30)})",
            color=MAGENTA, alpha=0.85, edgecolor="none",
        )

        # Value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2, h + 1,
                    f"{h:.1f}%", ha="center", va="bottom",
                    fontsize=8, color=TEXT, fontweight="bold",
                )

        ax.set_xlabel("Trading Days After Earnings", color=TEXT, fontsize=10)
        ax.set_ylabel("% Closed Below Level", color=TEXT, fontsize=10)
        ax.set_title(f"Closed Below {ref_label}", color=TEXT, fontsize=12, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(days)
        ax.legend(loc="upper left", fontsize=9, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)

        if ref_col == "day1_low":
            ax.set_ylim(0, 35)
        else:
            ax.set_ylim(0, 95)

        # Add "HOLDS" annotation for day1_low
        if ref_col == "day1_low":
            hold_pct_15 = 100 - rates_15[-1]
            hold_pct_30 = 100 - rates_30[-1]
            ax.text(
                0.97, 0.95,
                f"Day 1 Low holds:\n"
                f"  1.5x: {hold_pct_15:.0f}% of the time\n"
                f"  3.0x: {hold_pct_30:.0f}% of the time",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9, color=GREEN, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.4", facecolor=BG, edgecolor=GREEN, alpha=0.8),
            )

    fig.subplots_adjust(left=0.07, right=0.97, top=0.85, bottom=0.1, wspace=0.25)
    path1 = os.path.join(OUT_DIR, f"{prefix}_support_levels.png")
    fig.savefig(path1, dpi=150, facecolor=BG)
    print(f"Saved: {path1}")
    plt.close(fig)

    # === FIGURE 2: Pullback-Buy Strategy Returns ===
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "Pullback-Buy Strategy: Enter Below Day 1 Close, Above Day 1 Low",
        color=TEXT, fontsize=14, fontweight="bold", y=0.97,
    )
    fig.text(
        0.5, 0.92,
        "Buy at close when price pulls back into the Day 1 range  |  Hold for 1, 2, or 3 days",
        color="#888", fontsize=10, ha="center",
    )

    for row_idx, (rdf, vol_label) in enumerate(
        [(rdf_15, "Vol >1.5x"), (rdf_30, "Vol >3.0x")]
    ):
        t1d, t2d, t3d = compute_pullback_strategy(rdf)

        for col_idx, (trades, hold_label) in enumerate(
            [(t1d, "Hold 1 Day"), (t2d, "Hold 2 Days"), (t3d, "Hold 3 Days")]
        ):
            ax = axes[row_idx, col_idx]
            style_ax(ax)

            if trades.empty:
                ax.text(
                    0.5, 0.5, "No trades", transform=ax.transAxes,
                    ha="center", va="center", color=TEXT, fontsize=12,
                )
                continue

            rets = trades["ret_pct"]
            n = len(rets)
            winners = (rets > 0).sum()
            losers = (rets <= 0).sum()
            win_rate = winners / n * 100
            avg_win = rets[rets > 0].mean() if winners > 0 else 0
            avg_loss = rets[rets <= 0].mean() if losers > 0 else 0
            mean_ret = rets.mean()
            median_ret = rets.median()

            # Histogram
            bins = np.linspace(rets.min() - 0.5, rets.max() + 0.5, 30)
            n_pos = rets[rets > 0]
            n_neg = rets[rets <= 0]
            ax.hist(n_pos, bins=bins, color=GREEN, alpha=0.8, edgecolor="none", label="Winners")
            ax.hist(n_neg, bins=bins, color=MAGENTA, alpha=0.8, edgecolor="none", label="Losers")

            # Mean line
            ax.axvline(mean_ret, color=AMBER, linewidth=2, linestyle="--", label=f"Mean: {mean_ret:+.2f}%")
            ax.axvline(0, color=TEXT, linewidth=0.8, alpha=0.4)

            ax.set_title(
                f"{vol_label} — {hold_label}",
                color=TEXT, fontsize=11, fontweight="bold", pad=8,
            )
            ax.set_xlabel("Return %", color=TEXT, fontsize=9)
            ax.set_ylabel("# Trades", color=TEXT, fontsize=9)

            # Stats box
            stats_text = (
                f"Trades: {n}\n"
                f"Win Rate: {win_rate:.0f}%\n"
                f"Mean: {mean_ret:+.2f}%\n"
                f"Median: {median_ret:+.2f}%\n"
                f"Avg Win: {avg_win:+.2f}%\n"
                f"Avg Loss: {avg_loss:+.2f}%"
            )
            box_color = GREEN if mean_ret > 0 else MAGENTA
            ax.text(
                0.97, 0.97, stats_text,
                transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color=TEXT, fontfamily="monospace",
                bbox=dict(
                    boxstyle="round,pad=0.4", facecolor=BG,
                    edgecolor=box_color, alpha=0.9,
                ),
            )
            ax.legend(loc="upper left", fontsize=7, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)

    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.07, wspace=0.25, hspace=0.35)
    path2 = os.path.join(OUT_DIR, f"{prefix}_pullback_strategy.png")
    fig.savefig(path2, dpi=150, facecolor=BG)
    print(f"Saved: {path2}")
    plt.close(fig)

    # === FIGURE 3: Edge Summary — clean investor-facing chart ===
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    fig.patch.set_facecolor(BG)
    style_ax(ax)

    # Compute win rates and mean returns for each hold period and vol threshold
    hold_days = [1, 2, 3]
    for rdf, vol_label, color, offset in [
        (rdf_15, "Vol >1.5x", CYAN, -0.15),
        (rdf_30, "Vol >3.0x", MAGENTA, 0.15),
    ]:
        t1d, t2d, t3d = compute_pullback_strategy(rdf)
        win_rates = []
        mean_rets = []
        ns = []
        for trades in [t1d, t2d, t3d]:
            if trades.empty:
                win_rates.append(0)
                mean_rets.append(0)
                ns.append(0)
            else:
                rets = trades["ret_pct"]
                win_rates.append((rets > 0).mean() * 100)
                mean_rets.append(rets.mean())
                ns.append(len(trades))

        x = np.arange(len(hold_days))
        bars = ax.bar(
            x + offset, win_rates, 0.28,
            color=color, alpha=0.85, edgecolor="none",
            label=f"{vol_label} (n={ns[0]}–{ns[-1]})",
        )
        for bar, wr, mr, n in zip(bars, win_rates, mean_rets, ns):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{wr:.0f}%\n({mr:+.2f}%)",
                ha="center", va="bottom", fontsize=9,
                color=TEXT, fontweight="bold",
            )

    # 50% reference line
    ax.axhline(50, color=AMBER, linewidth=1.5, linestyle="--", alpha=0.7, label="50% (no edge)")

    ax.set_xticks(np.arange(len(hold_days)))
    ax.set_xticklabels([f"Hold {d} Day{'s' if d > 1 else ''}" for d in hold_days], fontsize=11)
    ax.set_ylabel("Win Rate %", color=TEXT, fontsize=11)
    ax.set_ylim(0, 85)
    ax.set_title(
        "Pullback-Buy Edge: Win Rate by Hold Period\n"
        "Buy close below Day 1 close but above Day 1 low",
        color=TEXT, fontsize=13, fontweight="bold", pad=12,
    )
    ax.legend(
        loc="lower right", fontsize=10,
        facecolor=CARD, edgecolor=GRID, labelcolor=TEXT,
    )

    fig.subplots_adjust(left=0.08, right=0.95, top=0.85, bottom=0.1)
    path3 = os.path.join(OUT_DIR, f"{prefix}_pullback_edge.png")
    fig.savefig(path3, dpi=150, facecolor=BG)
    print(f"Saved: {path3}")
    plt.close(fig)

    print("\nDone.")


if __name__ == "__main__":
    import sys
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else None
    prefix_arg = sys.argv[2] if len(sys.argv) > 2 else "earnings_gapup"
    main(csv_path=csv_arg, prefix=prefix_arg)

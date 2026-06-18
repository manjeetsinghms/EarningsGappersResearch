"""
Russell 3000 — EPS Beat/Miss Filter Analysis
Uses ALREADY SAVED data (no yfinance calls needed):
  - r3000_earnings_gappers.csv (database with EPS + Day 1 OHLCV)
  - r3000_long_atr_stop_trades.csv (long pullback trade results)
  - r3000_short_atr_stop_trades.csv (short bounce trade results)

Compares:
  - Gap UP >3% with EPS BEAT (actual > consensus) vs all gap-ups
  - Gap DOWN <-3% with EPS MISS (actual < consensus) vs all gap-downs
"""

import pandas as pd
import numpy as np
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(SCRIPT_DIR, "output", "R3000")
DB_CSV = os.path.join(OUT_DIR, "r3000_earnings_gappers.csv")
LONG_TRADES = os.path.join(OUT_DIR, "r3000_long_atr_stop_trades.csv")
SHORT_TRADES = os.path.join(OUT_DIR, "r3000_short_atr_stop_trades.csv")


def trade_stats(tdf, label):
    """Compute and format trade stats for a subset."""
    if tdf.empty:
        return f"    {label:<18}: No trades"
    n = len(tdf)
    rets = tdf["ret_pct"]
    winners = (rets > 0).sum()
    win_rate = winners / n * 100
    mean_ret = rets.mean()
    median_ret = rets.median()
    stopped = tdf["stopped_out"].sum()
    gross_w = rets[rets > 0].sum()
    gross_l = abs(rets[rets <= 0].sum())
    pf = gross_w / gross_l if gross_l > 0 else float("inf")
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0
    return (f"    {label:<18}: {n:>5} trades | WR: {win_rate:>5.1f}% | "
            f"Mean: {mean_ret:>+5.2f}% | Median: {median_ret:>+5.2f}% | "
            f"PF: {pf:.2f} | Sharpe: {sharpe:>5.2f} | "
            f"Stopped: {stopped/n*100:.1f}% | Cumul: {rets.sum():>+.1f}%")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gap", type=float, default=3.0, help="Gap threshold %% (default: 3.0)")
    args = parser.parse_args()
    GAP_THRESH = args.gap

    lines = []

    def p(s=""):
        lines.append(s)
        print(s)

    # Load data
    df = pd.read_csv(DB_CSV)
    p(f"Loaded {len(df)} rows from r3000_earnings_gappers.csv")
    p(f"Gap threshold: +/-{GAP_THRESH}%")

    # EPS classification
    df_eps = df.dropna(subset=["consensus_eps", "actual_eps"]).copy()
    df_eps["eps_beat"] = df_eps["actual_eps"] > df_eps["consensus_eps"]
    df_eps["eps_miss"] = df_eps["actual_eps"] < df_eps["consensus_eps"]
    df_eps["eps_meet"] = df_eps["actual_eps"] == df_eps["consensus_eps"]

    p(f"Rows with valid EPS: {len(df_eps)}")
    p(f"  EPS beats: {df_eps['eps_beat'].sum()} ({df_eps['eps_beat'].mean()*100:.1f}%)")
    p(f"  EPS misses: {df_eps['eps_miss'].sum()} ({df_eps['eps_miss'].mean()*100:.1f}%)")
    p(f"  EPS meets: {df_eps['eps_meet'].sum()} ({df_eps['eps_meet'].mean()*100:.1f}%)")

    # ================================================================
    # SECTION 1: DATABASE-LEVEL STATS (Day 1 behavior)
    # ================================================================
    p("\n" + "=" * 80)
    p("  SECTION 1: DAY 1 BEHAVIOR — EPS BEAT vs ALL")
    p("=" * 80)

    # LONG: gap > threshold
    long_all = df_eps[df_eps["gap_pct"] > GAP_THRESH].copy()
    long_beat = long_all[long_all["eps_beat"]].copy()
    long_nobeat = long_all[~long_all["eps_beat"]].copy()

    p(f"\n  GAP UP > {GAP_THRESH}%:")
    p(f"  {'':30} {'ALL':>12} {'EPS BEAT':>12} {'NO BEAT':>12}")
    p(f"  {'-'*70}")
    p(f"  {'Events':<30} {len(long_all):>12} {len(long_beat):>12} {len(long_nobeat):>12}")
    p(f"  {'Unique tickers':<30} {long_all['ticker'].nunique():>12} {long_beat['ticker'].nunique():>12} {long_nobeat['ticker'].nunique():>12}")
    p(f"  {'Mean gap %':<30} {long_all['gap_pct'].mean():>+11.1f}% {long_beat['gap_pct'].mean():>+11.1f}% {long_nobeat['gap_pct'].mean():>+11.1f}%")

    # Bullish close rate
    bc_all = (long_all["reaction_day_close"] > long_all["reaction_day_open"]).mean() * 100
    bc_beat = (long_beat["reaction_day_close"] > long_beat["reaction_day_open"]).mean() * 100
    bc_nobeat = (long_nobeat["reaction_day_close"] > long_nobeat["reaction_day_open"]).mean() * 100
    p(f"  {'Bullish close (C>O) %':<30} {bc_all:>11.1f}% {bc_beat:>11.1f}% {bc_nobeat:>11.1f}%")

    # Mean volume multiple
    vm_all = long_all["volume_multiple"].dropna().mean()
    vm_beat = long_beat["volume_multiple"].dropna().mean()
    vm_nobeat = long_nobeat["volume_multiple"].dropna().mean()
    p(f"  {'Mean volume multiple':<30} {vm_all:>11.1f}x {vm_beat:>11.1f}x {vm_nobeat:>11.1f}x")

    # Realized 1D move
    r1d_all = long_all["realized_1d_move_pct"].dropna().mean()
    r1d_beat = long_beat["realized_1d_move_pct"].dropna().mean()
    r1d_nobeat = long_nobeat["realized_1d_move_pct"].dropna().mean()
    p(f"  {'Mean realized 1D move %':<30} {r1d_all:>+11.2f}% {r1d_beat:>+11.2f}% {r1d_nobeat:>+11.2f}%")

    # Qualified subset (bullish close + vol > 1.5x)
    long_qual_all = long_all[(long_all["reaction_day_close"] > long_all["reaction_day_open"]) & (long_all["volume_multiple"] > 1.5)]
    long_qual_beat = long_beat[(long_beat["reaction_day_close"] > long_beat["reaction_day_open"]) & (long_beat["volume_multiple"] > 1.5)]
    long_qual_nobeat = long_nobeat[(long_nobeat["reaction_day_close"] > long_nobeat["reaction_day_open"]) & (long_nobeat["volume_multiple"] > 1.5)]
    p(f"\n  Qualified (bullish close + vol>1.5x):")
    p(f"  {'':30} {'ALL':>12} {'EPS BEAT':>12} {'NO BEAT':>12}")
    p(f"  {'-'*70}")
    p(f"  {'Qualifying events':<30} {len(long_qual_all):>12} {len(long_qual_beat):>12} {len(long_qual_nobeat):>12}")
    p(f"  {'% of gap-ups that qualify':<30} {len(long_qual_all)/len(long_all)*100:>11.1f}% {len(long_qual_beat)/len(long_beat)*100:>11.1f}% {len(long_qual_nobeat)/len(long_nobeat)*100:>11.1f}%")

    # SHORT: gap < -threshold
    p(f"\n  GAP DOWN < -{GAP_THRESH}%:")
    short_all = df_eps[df_eps["gap_pct"] < -GAP_THRESH].copy()
    short_miss = short_all[short_all["eps_miss"]].copy()
    short_nomiss = short_all[~short_all["eps_miss"]].copy()

    p(f"  {'':30} {'ALL':>12} {'EPS MISS':>12} {'NO MISS':>12}")
    p(f"  {'-'*70}")
    p(f"  {'Events':<30} {len(short_all):>12} {len(short_miss):>12} {len(short_nomiss):>12}")
    p(f"  {'Unique tickers':<30} {short_all['ticker'].nunique():>12} {short_miss['ticker'].nunique():>12} {short_nomiss['ticker'].nunique():>12}")
    p(f"  {'Mean gap %':<30} {short_all['gap_pct'].mean():>+11.1f}% {short_miss['gap_pct'].mean():>+11.1f}% {short_nomiss['gap_pct'].mean():>+11.1f}%")

    bc_all_s = (short_all["reaction_day_close"] < short_all["reaction_day_open"]).mean() * 100
    bc_miss = (short_miss["reaction_day_close"] < short_miss["reaction_day_open"]).mean() * 100
    bc_nomiss = (short_nomiss["reaction_day_close"] < short_nomiss["reaction_day_open"]).mean() * 100
    p(f"  {'Bearish close (C<O) %':<30} {bc_all_s:>11.1f}% {bc_miss:>11.1f}% {bc_nomiss:>11.1f}%")

    r1d_all_s = short_all["realized_1d_move_pct"].dropna().mean()
    r1d_miss = short_miss["realized_1d_move_pct"].dropna().mean()
    r1d_nomiss = short_nomiss["realized_1d_move_pct"].dropna().mean()
    p(f"  {'Mean realized 1D move %':<30} {r1d_all_s:>+11.2f}% {r1d_miss:>+11.2f}% {r1d_nomiss:>+11.2f}%")

    short_qual_all = short_all[(short_all["reaction_day_close"] < short_all["reaction_day_open"]) & (short_all["volume_multiple"] > 1.5)]
    short_qual_miss = short_miss[(short_miss["reaction_day_close"] < short_miss["reaction_day_open"]) & (short_miss["volume_multiple"] > 1.5)]
    short_qual_nomiss = short_nomiss[(short_nomiss["reaction_day_close"] < short_nomiss["reaction_day_open"]) & (short_nomiss["volume_multiple"] > 1.5)]
    p(f"\n  Qualified (bearish close + vol>1.5x):")
    p(f"  {'':30} {'ALL':>12} {'EPS MISS':>12} {'NO MISS':>12}")
    p(f"  {'-'*70}")
    p(f"  {'Qualifying events':<30} {len(short_qual_all):>12} {len(short_qual_miss):>12} {len(short_qual_nomiss):>12}")
    if len(short_all) > 0 and len(short_miss) > 0 and len(short_nomiss) > 0:
        p(f"  {'% of gap-downs that qualify':<30} {len(short_qual_all)/len(short_all)*100:>11.1f}% {len(short_qual_miss)/len(short_miss)*100:>11.1f}% {len(short_qual_nomiss)/len(short_nomiss)*100:>11.1f}%")

    # ================================================================
    # SECTION 2: PULLBACK TRADE STATS — EPS FILTERED
    # ================================================================
    p("\n" + "=" * 80)
    p("  SECTION 2: PULLBACK-BUY TRADE STATS — EPS BEAT vs ALL")
    p("=" * 80)

    if os.path.exists(LONG_TRADES):
        lt = pd.read_csv(LONG_TRADES)
        lt = lt[lt["gap_pct"] > GAP_THRESH].copy()
        # Merge EPS info
        eps_map = df_eps[["ticker", "announcement_date", "eps_beat"]].drop_duplicates()
        lt = lt.merge(eps_map, on=["ticker", "announcement_date"], how="left")
        lt["eps_beat"] = lt["eps_beat"].fillna(False)

        for max_hold in [1, 5, 10]:
            sub = lt[lt["max_hold"] == max_hold]
            sub_beat = sub[sub["eps_beat"] == True]
            sub_nobeat = sub[sub["eps_beat"] == False]

            p(f"\n  --- LONG: Hold {max_hold} Day{'s' if max_hold > 1 else ''} ---")
            p(trade_stats(sub, "ALL"))
            p(trade_stats(sub_beat, "EPS BEAT"))
            p(trade_stats(sub_nobeat, "NO BEAT"))

            # Delta
            if not sub_beat.empty and not sub.empty:
                all_wr = (sub["ret_pct"] > 0).mean() * 100
                beat_wr = (sub_beat["ret_pct"] > 0).mean() * 100
                all_mean = sub["ret_pct"].mean()
                beat_mean = sub_beat["ret_pct"].mean()
                p(f"    {'DELTA (Beat-All)':<18}: WR {beat_wr-all_wr:+.1f}pp | Mean {beat_mean-all_mean:+.2f}pp")
    else:
        p("\n  WARNING: r3000_long_atr_stop_trades.csv not found. Run r3000_atr_stop.bat first.")

    # ================================================================
    # SECTION 3: BOUNCE-SHORT TRADE STATS — EPS MISS
    # ================================================================
    p("\n" + "=" * 80)
    p("  SECTION 3: BOUNCE-SHORT TRADE STATS — EPS MISS vs ALL")
    p("=" * 80)

    if os.path.exists(SHORT_TRADES):
        st = pd.read_csv(SHORT_TRADES)
        st = st[st["gap_pct"] < -GAP_THRESH].copy()
        eps_map_miss = df_eps[["ticker", "announcement_date", "eps_miss"]].drop_duplicates()
        st = st.merge(eps_map_miss, on=["ticker", "announcement_date"], how="left")
        st["eps_miss"] = st["eps_miss"].fillna(False)

        for max_hold in [1, 5, 10]:
            sub = st[st["max_hold"] == max_hold]
            sub_miss = sub[sub["eps_miss"] == True]
            sub_nomiss = sub[sub["eps_miss"] == False]

            p(f"\n  --- SHORT: Hold {max_hold} Day{'s' if max_hold > 1 else ''} ---")
            p(trade_stats(sub, "ALL"))
            p(trade_stats(sub_miss, "EPS MISS"))
            p(trade_stats(sub_nomiss, "NO MISS"))

            if not sub_miss.empty and not sub.empty:
                all_wr = (sub["ret_pct"] > 0).mean() * 100
                miss_wr = (sub_miss["ret_pct"] > 0).mean() * 100
                all_mean = sub["ret_pct"].mean()
                miss_mean = sub_miss["ret_pct"].mean()
                p(f"    {'DELTA (Miss-All)':<18}: WR {miss_wr-all_wr:+.1f}pp | Mean {miss_mean-all_mean:+.2f}pp")
    else:
        p("\n  WARNING: r3000_short_atr_stop_trades.csv not found. Run r3000_atr_stop.bat first.")

    # ================================================================
    # SECTION 4: EPS SURPRISE MAGNITUDE
    # ================================================================
    p("\n" + "=" * 80)
    p("  SECTION 4: EPS SURPRISE MAGNITUDE — DOES SIZE OF BEAT MATTER?")
    p("=" * 80)

    if os.path.exists(LONG_TRADES):
        lt = pd.read_csv(LONG_TRADES)
        lt = lt[lt["gap_pct"] > GAP_THRESH].copy()
        eps_full = df_eps[["ticker", "announcement_date", "consensus_eps", "actual_eps"]].drop_duplicates()
        lt = lt.merge(eps_full, on=["ticker", "announcement_date"], how="left")
        lt["eps_surprise_pct"] = ((lt["actual_eps"] - lt["consensus_eps"]) / lt["consensus_eps"].abs().replace(0, np.nan)) * 100

        lt_1d = lt[lt["max_hold"] == 1].dropna(subset=["eps_surprise_pct"])

        p(f"\n  LONG (1D Hold) — Bucketed by EPS Surprise %:")
        p(f"  {'Surprise Bucket':<20} {'Trades':>7} {'WR':>7} {'Mean Ret':>10} {'PF':>7} {'Cumul':>10}")
        p(f"  {'-'*65}")

        buckets = [
            ("< -10%", lt_1d[lt_1d["eps_surprise_pct"] < -10]),
            ("-10% to 0%", lt_1d[(lt_1d["eps_surprise_pct"] >= -10) & (lt_1d["eps_surprise_pct"] < 0)]),
            ("0% to +10%", lt_1d[(lt_1d["eps_surprise_pct"] >= 0) & (lt_1d["eps_surprise_pct"] <= 10)]),
            ("+10% to +25%", lt_1d[(lt_1d["eps_surprise_pct"] > 10) & (lt_1d["eps_surprise_pct"] <= 25)]),
            ("> +25%", lt_1d[lt_1d["eps_surprise_pct"] > 25]),
        ]

        for bkt_label, bkt_data in buckets:
            if bkt_data.empty:
                p(f"  {bkt_label:<20} {'--':>7}")
                continue
            n = len(bkt_data)
            rets = bkt_data["ret_pct"]
            wr = (rets > 0).mean() * 100
            mean_r = rets.mean()
            gw = rets[rets > 0].sum()
            gl = abs(rets[rets <= 0].sum())
            pf = gw / gl if gl > 0 else float("inf")
            p(f"  {bkt_label:<20} {n:>7} {wr:>6.1f}% {mean_r:>+9.2f}% {pf:>6.2f} {rets.sum():>+9.1f}%")

    # ================================================================
    # SUMMARY
    # ================================================================
    p("\n" + "=" * 80)
    p("  SUMMARY")
    p("=" * 80)
    p()
    p("  This analysis uses SAVED trade data — no yfinance fetching required.")
    p("  The EPS beat/miss filter is applied to the existing ATR stop trade results.")
    p()

    # Save log
    log_path = os.path.join(OUT_DIR, f"r3000_eps_filter_{GAP_THRESH:.0f}pct.txt")
    with open(log_path, "w") as f:
        f.write("\n".join(lines))
    p(f"\nLog saved: {log_path}")


if __name__ == "__main__":
    main()

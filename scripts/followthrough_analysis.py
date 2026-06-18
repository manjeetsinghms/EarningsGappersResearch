"""Post-earnings gap-up follow-through analysis."""

import pandas as pd
import numpy as np
import yfinance as yf
import time
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
DB_CSV = os.path.join(OUT_DIR, "sp100_earnings_gappers.csv")


def fetch_followthrough_data(qualified):
    """Fetch day 2-6 OHLCV for all qualifying cases."""
    results = []
    tickers_done = 0
    total = qualified['ticker'].nunique()

    for ticker, group in qualified.groupby('ticker'):
        tickers_done += 1
        try:
            ann_dates = pd.to_datetime(group['announcement_date'])
            start = (ann_dates.min() - pd.Timedelta(days=5)).strftime('%Y-%m-%d')
            end = (ann_dates.max() + pd.Timedelta(days=15)).strftime('%Y-%m-%d')

            hist = yf.Ticker(ticker).history(start=start, end=end, interval='1d')
            if hist.empty:
                continue
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)

            for _, row in group.iterrows():
                ann_date = pd.Timestamp(row['announcement_date'])
                dates = hist.index
                ann_idx = dates.searchsorted(ann_date)
                if ann_idx >= len(dates) or ann_idx < 1:
                    continue

                ann_trading = dates[ann_idx]
                prev_close = hist.loc[dates[ann_idx - 1], 'Close']
                same_gap = abs((hist.loc[ann_trading, 'Open'] - prev_close) / prev_close * 100)

                if ann_idx + 1 < len(dates):
                    ann_close = hist.loc[ann_trading, 'Close']
                    next_gap = abs((hist.loc[dates[ann_idx + 1], 'Open'] - ann_close) / ann_close * 100)
                    reaction_idx = ann_idx + 1 if next_gap > same_gap else ann_idx
                else:
                    reaction_idx = ann_idx

                rec = {
                    'ticker': row['ticker'],
                    'announcement_date': row['announcement_date'],
                    'gap_pct': row['gap_pct'],
                    'volume_multiple': row['volume_multiple'],
                    'ud_ratio': row.get('ud_ratio'),
                    'eq_score': row.get('eq_score'),
                    'prev_eq_score': row.get('prev_eq_score'),
                    'score_improved': row.get('score_improved', False),
                    'day1_open': hist.iloc[reaction_idx]['Open'],
                    'day1_close': hist.iloc[reaction_idx]['Close'],
                    'day1_high': hist.iloc[reaction_idx]['High'],
                    'day1_low': hist.iloc[reaction_idx]['Low'],
                }

                for day_offset in range(1, 6):
                    day_idx = reaction_idx + day_offset
                    if day_idx < len(dates):
                        d = day_offset + 1
                        rec[f'day{d}_open'] = hist.iloc[day_idx]['Open']
                        rec[f'day{d}_close'] = hist.iloc[day_idx]['Close']
                        rec[f'day{d}_high'] = hist.iloc[day_idx]['High']
                        rec[f'day{d}_low'] = hist.iloc[day_idx]['Low']

                results.append(rec)
        except Exception as e:
            print(f"  {ticker}: ERROR {e}")

        if tickers_done % 10 == 0:
            print(f"  ... {tickers_done}/{total} tickers done")
        time.sleep(0.3)

    return pd.DataFrame(results)


def run_analysis(data, label):
    """Run full follow-through analysis on a dataset."""
    n = len(data)
    print()
    print("=" * 70)
    print(f"  {label}")
    print(f"  Sample: {n} earnings events across {data['ticker'].nunique()} tickers")
    print("=" * 70)

    # Day 2 & Day 3 open-to-close returns
    print("\n--- DAY 2 & DAY 3 OPEN-TO-CLOSE RETURNS ---\n")
    for day in [2, 3]:
        o_col, c_col = f'day{day}_open', f'day{day}_close'
        if o_col in data.columns:
            valid = data.dropna(subset=[o_col, c_col])
            ret = (valid[c_col] - valid[o_col]) / valid[o_col] * 100
            print(f"Day {day} Open-to-Close Return:")
            print(f"  N = {len(ret)}")
            print(f"  Mean:   {ret.mean():+.2f}%")
            print(f"  Median: {ret.median():+.2f}%")
            print(f"  Std:    {ret.std():.2f}%")
            print(f"  Win Rate (>0%): {(ret > 0).sum()}/{len(ret)} ({(ret > 0).mean()*100:.1f}%)")
            print(f"  Min: {ret.min():+.2f}%  Max: {ret.max():+.2f}%")
            print()

    # Closed below Day 1 CLOSE within N days
    print("--- CLOSED BELOW EARNINGS DAY 1 CLOSE WITHIN N TRADING DAYS ---\n")
    print(f"{'Days After':>12} {'Below':>8} {'of Total':>10} {'% Below':>10}")
    print("-" * 44)
    for lookback in [1, 2, 3, 4, 5]:
        valid_count = breached = 0
        for _, row in data.iterrows():
            d1c = row['day1_close']
            has_all = all(
                pd.notna(row.get(f'day{d}_close'))
                for d in range(2, 2 + lookback)
            )
            if not has_all:
                continue
            valid_count += 1
            for d in range(2, 2 + lookback):
                val = row.get(f'day{d}_close')
                if pd.notna(val) and val < d1c:
                    breached += 1
                    break
        pct = breached / valid_count * 100 if valid_count else 0
        print(f"{lookback:>12} {breached:>8} {valid_count:>10} {pct:>9.1f}%")

    # Closed below Day 1 LOW within N days
    print("\n--- CLOSED BELOW EARNINGS DAY 1 LOW WITHIN N TRADING DAYS ---\n")
    print(f"{'Days After':>12} {'Below':>8} {'of Total':>10} {'% Below':>10}")
    print("-" * 44)
    for lookback in [1, 2, 3, 4, 5]:
        valid_count = breached = 0
        for _, row in data.iterrows():
            d1_low = row['day1_low']
            has_all = all(
                pd.notna(row.get(f'day{d}_close'))
                for d in range(2, 2 + lookback)
            )
            if not has_all:
                continue
            valid_count += 1
            for d in range(2, 2 + lookback):
                val = row.get(f'day{d}_close')
                if pd.notna(val) and val < d1_low:
                    breached += 1
                    break
        pct = breached / valid_count * 100 if valid_count else 0
        print(f"{lookback:>12} {breached:>8} {valid_count:>10} {pct:>9.1f}%")

    # Average return from Day 1 close
    print("\n--- AVERAGE RETURN FROM DAY 1 CLOSE (close-to-close) ---\n")
    print(f"{'Day':>6} {'Mean Ret':>10} {'Median Ret':>12} {'Win Rate':>10} {'N':>6}")
    print("-" * 48)
    for day in [2, 3, 4, 5, 6]:
        c_col = f'day{day}_close'
        if c_col in data.columns:
            valid = data.dropna(subset=[c_col])
            ret = (valid[c_col] - valid['day1_close']) / valid['day1_close'] * 100
            wr = (ret > 0).mean() * 100
            print(f"{day-1:>6}d {ret.mean():>+9.2f}% {ret.median():>+11.2f}% {wr:>9.1f}% {len(ret):>6}")


def main(csv_path=None):
    db_csv = csv_path or DB_CSV
    df = pd.read_csv(db_csv)
    print(f"Loaded {len(df)} rows from {os.path.basename(db_csv)}")

    # Add previous quarter score (if eq_score column exists)
    has_eq_score = 'eq_score' in df.columns
    date_col = 'earnings_date' if 'earnings_date' in df.columns else 'announcement_date'
    df = df.sort_values(['ticker', date_col])
    if has_eq_score:
        df['prev_eq_score'] = df.groupby('ticker')['eq_score'].shift(1)
        df['score_improved'] = df['eq_score'] > df['prev_eq_score']
    else:
        df['score_improved'] = False

    # Base filter
    mask_base = (
        (df['gap_pct'] > 3)
        & (df['reaction_day_close'] > df['reaction_day_open'])
        & (df['volume_multiple'] > 1.5)
    )
    qualified_base = df[mask_base].copy()

    # Score-improved subset
    if has_eq_score:
        qualified_improved = df[mask_base & df['score_improved']].copy()
    else:
        qualified_improved = pd.DataFrame()

    print(f"Base filter (gap>3%, bullish close, vol>1.5x): {len(qualified_base)} cases")
    if has_eq_score:
        print(f"+ Score improved from prior quarter:           {len(qualified_improved)} cases")
    print()
    print(f"Fetching day 2-6 data for {qualified_base['ticker'].nunique()} unique tickers...")

    rdf = fetch_followthrough_data(qualified_base)
    print(f"\nGot follow-through data for {len(rdf)} cases")

    # Run base analysis
    run_analysis(rdf, "BASE: Gap >3%, Bullish Close Day 1, Volume >1.5x")

    if has_eq_score and not qualified_improved.empty:
        rdf_improved = rdf[rdf['score_improved'] == True].copy()
        run_analysis(rdf_improved, "FILTERED: Base + EQ Score Improved vs Prior Quarter")

        # Side-by-side comparison
        print("\n")
        print("=" * 70)
        print("  SIDE-BY-SIDE COMPARISON")
        print("=" * 70)

        for day in [2, 3]:
            o_col, c_col = f'day{day}_open', f'day{day}_close'
            base_valid = rdf.dropna(subset=[o_col, c_col])
            imp_valid = rdf_improved.dropna(subset=[o_col, c_col])
            base_ret = (base_valid[c_col] - base_valid[o_col]) / base_valid[o_col] * 100
            imp_ret = (imp_valid[c_col] - imp_valid[o_col]) / imp_valid[o_col] * 100
            print(f"\nDay {day} O2C:  Base = {base_ret.mean():+.2f}% "
                  f"({(base_ret>0).mean()*100:.0f}% WR, n={len(base_ret)})  |  "
                  f"Score Improved = {imp_ret.mean():+.2f}% "
                  f"({(imp_ret>0).mean()*100:.0f}% WR, n={len(imp_ret)})")

        for stat_name, col_key in [("Day 1 Close", "day1_close"), ("Day 1 Low", "day1_low")]:
            print(f"\nClosed below {stat_name} within 5 days:")
            for subset, label in [(rdf, 'Base'), (rdf_improved, 'Score Improved')]:
                cnt = valid = 0
                for _, row in subset.iterrows():
                    ref = row[col_key]
                    has_all = all(pd.notna(row.get(f'day{d}_close')) for d in range(2, 7))
                    if not has_all:
                        continue
                    valid += 1
                    for d in range(2, 7):
                        val = row.get(f'day{d}_close')
                        if pd.notna(val) and val < ref:
                            cnt += 1
                            break
                pct = cnt / valid * 100 if valid else 0
                print(f"  {label:>16}: {cnt}/{valid} ({pct:.1f}%)")


if __name__ == "__main__":
    import sys
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else None
    main(csv_path=csv_arg)

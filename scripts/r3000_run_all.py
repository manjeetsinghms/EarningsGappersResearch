"""
Russell 3000 Earnings Gap Analysis — Master Runner
Runs the full pipeline in order:
  1. Build gapper database (r3000_gappers.py)
  2. Follow-through analysis (r3000_followthrough.py)
  3. ATR stop strategy (r3000_atr_stop.py)
  4. VIX regime analysis (r3000_vix_regime.py)
  5. O2C vs C2C comparison (r3000_o2c_vs_c2c.py)
  6. Summary slide (r3000_create_slide.py)

Usage:
    python r3000_run_all.py              # Full pipeline
    python r3000_run_all.py --skip-db    # Skip step 1 (use existing database)
    python r3000_run_all.py --db-only    # Only build the database
"""

import subprocess
import sys
import os
import argparse
import time

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(PROJECT_DIR, "scripts")


def run_step(step_num, description, script_name, extra_args=None):
    """Run a pipeline step."""
    script_path = os.path.join(SCRIPTS_DIR, script_name)
    cmd = [sys.executable, script_path]
    if extra_args:
        cmd.extend(extra_args)

    print()
    print("=" * 70)
    print(f"  STEP {step_num}: {description}")
    print(f"  Running: {script_name}")
    print("=" * 70)
    print()

    start = time.time()
    result = subprocess.run(cmd, cwd=SCRIPTS_DIR)
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"\n  WARNING: Step {step_num} exited with code {result.returncode}")
    else:
        print(f"\n  Step {step_num} completed in {elapsed:.0f}s")

    return result.returncode


def main():
    parser = argparse.ArgumentParser(description="R3000 Full Pipeline Runner")
    parser.add_argument("--skip-db", action="store_true", help="Skip database build step")
    parser.add_argument("--db-only", action="store_true", help="Only build the database")
    parser.add_argument("--no-resume", action="store_true", help="Force database re-run")
    args = parser.parse_args()

    print("=" * 70)
    print("  RUSSELL 3000 EARNINGS GAP ANALYSIS — FULL PIPELINE")
    print("=" * 70)

    total_start = time.time()

    if not args.skip_db:
        db_args = ["--no-resume"] if args.no_resume else []
        run_step(1, "Build R3000 Gapper Database", "r3000_gappers.py", db_args)

    if args.db_only:
        print("\n--db-only flag set. Stopping after database build.")
        return

    run_step(2, "Follow-Through Analysis (Long + Short)", "r3000_followthrough.py")
    run_step(3, "ATR Stop Strategy (Long + Short)", "r3000_atr_stop.py")
    run_step(4, "VIX Regime Analysis", "r3000_vix_regime.py")
    run_step(5, "O2C vs C2C Comparison", "r3000_o2c_vs_c2c.py")
    run_step(6, "Generate Summary Slide", "r3000_create_slide.py")

    total_elapsed = time.time() - total_start
    print()
    print("=" * 70)
    print(f"  ALL STEPS COMPLETE  |  Total time: {total_elapsed/60:.1f} minutes")
    print("=" * 70)
    print()
    print("Output files in: EarningsGappersResearch/output/R3000/")
    print("  r3000_earnings_gappers.csv            - Full gapper database")
    print("  r3000_long_followthrough_log.txt      - Long follow-through analysis")
    print("  r3000_short_followthrough_log.txt     - Short follow-through analysis")
    print("  r3000_long_atr_stop_log.txt           - Long ATR stop strategy")
    print("  r3000_long_atr_stop_trades.csv        - Long trade records")
    print("  r3000_short_atr_stop_log.txt          - Short ATR stop strategy")
    print("  r3000_short_atr_stop_trades.csv       - Short trade records")
    print("  r3000_vix_regime_log.txt              - VIX regime analysis")
    print("  r3000_vix_regime_long.png             - VIX regime chart")
    print("  r3000_o2c_vs_c2c_log.txt             - O2C vs C2C comparison")
    print("  r3000_earnings_gap_strategy_slide.png - Summary slide")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import time
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.deployment.paper_trade_runner import run_paper_trade_cycle


def seconds_until_next_hour(delay_seconds: int) -> float:
    now = datetime.now(timezone.utc)
    next_hour = (now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1))
    target = next_hour + timedelta(seconds=delay_seconds)
    return max(0.0, (target - now).total_seconds())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the paper trader continuously on each new 1h bar.")
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument("--state-path", default="deployment/paper_runtime_state.json")
    parser.add_argument("--signal-log-path", default="deployment/paper_signal_log.csv")
    parser.add_argument("--trade-log-path", default="deployment/paper_trade_log.csv")
    parser.add_argument("--initial-equity-usd", type=float, default=100_000.0)
    parser.add_argument("--position-notional-usd", type=float, default=10_000.0)
    parser.add_argument("--lookback-bars", type=int, default=400)
    parser.add_argument("--lookback-weeks", type=int, default=250)
    parser.add_argument("--delay-seconds", type=int, default=300, help="Wait this long after the hour before each cycle.")
    parser.add_argument("--run-immediately", action="store_true")
    args = parser.parse_args()

    if args.run_immediately:
        print(run_paper_trade_cycle(
            manifest_path=args.manifest_path,
            state_path=args.state_path,
            signal_log_path=args.signal_log_path,
            trade_log_path=args.trade_log_path,
            initial_equity_usd=args.initial_equity_usd,
            position_notional_usd=args.position_notional_usd,
            lookback_bars=args.lookback_bars,
            lookback_weeks=args.lookback_weeks,
        ))

    while True:
        sleep_seconds = seconds_until_next_hour(args.delay_seconds)
        print(f"[paper-daemon] sleeping {sleep_seconds:.0f}s until next cycle")
        time.sleep(sleep_seconds)
        try:
            result = run_paper_trade_cycle(
                manifest_path=args.manifest_path,
                state_path=args.state_path,
                signal_log_path=args.signal_log_path,
                trade_log_path=args.trade_log_path,
                initial_equity_usd=args.initial_equity_usd,
                position_notional_usd=args.position_notional_usd,
                lookback_bars=args.lookback_bars,
                lookback_weeks=args.lookback_weeks,
            )
            print(result)
        except Exception as exc:
            print(f"[paper-daemon] cycle failed: {exc}")
            time.sleep(60)


if __name__ == "__main__":
    main()

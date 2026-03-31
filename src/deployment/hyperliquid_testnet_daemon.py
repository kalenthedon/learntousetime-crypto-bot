from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import time
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.deployment.hyperliquid_testnet_runner import run_hyperliquid_testnet_cycle


def seconds_until_next_hour(delay_seconds: int) -> float:
    now = datetime.now(timezone.utc)
    next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    target = next_hour + timedelta(seconds=delay_seconds)
    return max(0.0, (target - now).total_seconds())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Hyperliquid testnet executor continuously on each new 1h bar.")
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument("--state-path", default="deployment/hyperliquid_testnet_state.json")
    parser.add_argument("--signal-log-path", default="deployment/hyperliquid_testnet_signal_log.csv")
    parser.add_argument("--order-log-path", default="deployment/hyperliquid_testnet_order_log.csv")
    parser.add_argument("--position-notional-usd", type=float, default=10_000.0)
    parser.add_argument("--slippage-bps", type=float, default=10.0)
    parser.add_argument("--retry-slippage-bps", default="10,25,50,100,200")
    parser.add_argument("--lookback-bars", type=int, default=400)
    parser.add_argument("--settle-wait-seconds", type=float, default=2.0)
    parser.add_argument("--max-account-leverage", type=float, default=3.0)
    parser.add_argument("--min-notional-usd", type=float, default=100.0)
    parser.add_argument("--delay-seconds", type=int, default=300)
    parser.add_argument("--run-immediately", action="store_true")
    args = parser.parse_args()

    if args.run_immediately:
        print(
            run_hyperliquid_testnet_cycle(
                manifest_path=args.manifest_path,
                state_path=args.state_path,
                signal_log_path=args.signal_log_path,
                order_log_path=args.order_log_path,
                position_notional_usd=args.position_notional_usd,
                slippage_bps=args.slippage_bps,
                retry_slippage_bps=args.retry_slippage_bps,
                lookback_bars=args.lookback_bars,
                settle_wait_seconds=args.settle_wait_seconds,
                max_account_leverage=args.max_account_leverage,
                min_notional_usd=args.min_notional_usd,
            )
        )

    while True:
        sleep_seconds = seconds_until_next_hour(args.delay_seconds)
        print(f"[hyperliquid-testnet-daemon] sleeping {sleep_seconds:.0f}s until next cycle")
        time.sleep(sleep_seconds)
        try:
            result = run_hyperliquid_testnet_cycle(
                manifest_path=args.manifest_path,
                state_path=args.state_path,
                signal_log_path=args.signal_log_path,
                order_log_path=args.order_log_path,
                position_notional_usd=args.position_notional_usd,
                slippage_bps=args.slippage_bps,
                retry_slippage_bps=args.retry_slippage_bps,
                lookback_bars=args.lookback_bars,
                settle_wait_seconds=args.settle_wait_seconds,
                max_account_leverage=args.max_account_leverage,
                min_notional_usd=args.min_notional_usd,
            )
            print(result)
        except Exception as exc:
            print(f"[hyperliquid-testnet-daemon] cycle failed: {exc}")
            time.sleep(60)


if __name__ == "__main__":
    main()

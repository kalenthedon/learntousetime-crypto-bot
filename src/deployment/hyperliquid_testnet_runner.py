from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import sys
import time

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.deployment.hyperliquid_testnet import (
    cap_notional_to_account_size,
    dump_json_compact,
    fetch_account_snapshot,
    fetch_position_snapshot,
    make_testnet_exchange,
    submit_short_entry_with_retries,
    submit_short_exit,
)
from src.deployment.live_strategy_manifest import load_live_strategy_manifest
from src.deployment.runtime_state import load_runtime_state, save_runtime_state
from src.deployment.signal_runner import run_signal_cycle


HL_TESTNET_STATE_PATH = "deployment/hyperliquid_testnet_state.json"
HL_TESTNET_SIGNAL_LOG_PATH = "deployment/hyperliquid_testnet_signal_log.csv"
HL_TESTNET_ORDER_LOG_PATH = "deployment/hyperliquid_testnet_order_log.csv"


def append_order_log(row: dict, path: str = HL_TESTNET_ORDER_LOG_PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "bar_timestamp",
        "signal_action",
        "exchange_action",
        "symbol",
        "signal_data_source",
        "requested_notional_usd",
        "requested_size",
        "slippage_bps",
        "attempt_count",
        "position_size_before",
        "position_size_after",
        "entry_price_after",
        "account_value_after_usd",
        "withdrawable_after_usd",
        "response_json",
    ]
    file_exists = Path(path).exists() and Path(path).stat().st_size > 0
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def sync_exchange_state_into_runtime_state(
    state_path: str,
    manifest: dict,
    position_snapshot: dict,
    account_snapshot: dict,
    runtime_signal_source: str,
    execution_venue: str = "hyperliquid_testnet",
) -> dict:
    state = load_runtime_state(path=state_path)
    state["in_short_position"] = bool(position_snapshot.get("in_short_position", False))
    state["entry_price"] = position_snapshot.get("entry_price")
    if not state["in_short_position"]:
        state["held_bars"] = 0
    state["execution_venue"] = execution_venue
    state["execution_symbol"] = manifest["symbol"]
    state["research_data_source"] = manifest["data_source"]
    state["signal_data_source"] = runtime_signal_source
    state["exchange_position_size"] = float(position_snapshot.get("size", 0.0))
    state["exchange_position_value_usd"] = float(position_snapshot.get("position_value_usd", 0.0))
    state["exchange_unrealized_pnl_usd"] = float(position_snapshot.get("unrealized_pnl_usd", 0.0))
    state["exchange_margin_used_usd"] = float(position_snapshot.get("margin_used_usd", 0.0))
    state["exchange_account_value_usd"] = float(account_snapshot.get("account_value_usd", 0.0))
    state["exchange_perp_account_value_usd"] = float(account_snapshot.get("perp_account_value_usd", 0.0))
    state["exchange_withdrawable_usd"] = float(account_snapshot.get("withdrawable_usd", 0.0))
    state["exchange_spot_usdc_total"] = float(account_snapshot.get("spot_usdc_total", 0.0))
    state["exchange_account_value_source"] = account_snapshot.get("account_value_source")
    save_runtime_state(state, path=state_path)
    return state


def run_hyperliquid_testnet_cycle(
    manifest_path: str | None = None,
    state_path: str = HL_TESTNET_STATE_PATH,
    signal_log_path: str = HL_TESTNET_SIGNAL_LOG_PATH,
    order_log_path: str = HL_TESTNET_ORDER_LOG_PATH,
    position_notional_usd: float = 10_000.0,
    slippage_bps: float = 10.0,
    retry_slippage_bps: str = "10,25,50,100,200",
    lookback_bars: int = 400,
    settle_wait_seconds: float = 2.0,
    max_account_leverage: float = 3.0,
    min_notional_usd: float = 100.0,
) -> dict:
    manifest = load_live_strategy_manifest(path=manifest_path) if manifest_path else load_live_strategy_manifest()
    exchange, info, creds = make_testnet_exchange()
    runtime_signal_source = "hyperliquid"

    position_before = fetch_position_snapshot(info, creds["account_address"], manifest["symbol"])
    account_before = fetch_account_snapshot(info, creds["account_address"])
    effective_position_notional_usd = cap_notional_to_account_size(
        requested_notional_usd=position_notional_usd,
        account_value_usd=account_before.get("account_value_usd", 0.0),
        max_account_leverage=max_account_leverage,
        min_notional_usd=min_notional_usd,
    )
    sync_exchange_state_into_runtime_state(
        state_path, manifest, position_before, account_before, runtime_signal_source=runtime_signal_source
    )

    result = run_signal_cycle(
        manifest_path=manifest_path,
        state_path=state_path,
        signal_log_path=signal_log_path,
        lookback_bars=lookback_bars,
        runtime_data_source=runtime_signal_source,
        runtime_lookback_weeks=8,
    )

    exchange_action = "none"
    order_response = None
    slippage_ladder = [float(x.strip()) for x in retry_slippage_bps.split(",") if x.strip()]
    if not slippage_ladder:
        slippage_ladder = [float(slippage_bps)]
    if result.get("status") == "ok" and bool(manifest.get("trade_enabled", False)):
        if result["action"] == "enter_short" and not position_before["in_short_position"]:
            exchange_action = "submit_enter_short"
            order_response = submit_short_entry_with_retries(
                exchange=exchange,
                info=info,
                symbol=manifest["symbol"],
                notional_usd=effective_position_notional_usd,
                slippage_bps_ladder=slippage_ladder,
            )
        elif result["action"] == "exit_short" and position_before["in_short_position"]:
            exchange_action = "submit_exit_short"
            order_response = submit_short_exit(
                exchange=exchange,
                symbol=manifest["symbol"],
                slippage_bps=slippage_bps,
            )

    if order_response is not None and settle_wait_seconds > 0:
        time.sleep(settle_wait_seconds)

    position_after = fetch_position_snapshot(info, creds["account_address"], manifest["symbol"])
    account_after = fetch_account_snapshot(info, creds["account_address"])
    synced_state = sync_exchange_state_into_runtime_state(
        state_path, manifest, position_after, account_after, runtime_signal_source=runtime_signal_source
    )

    if order_response is not None:
        append_order_log(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "bar_timestamp": result.get("bar_timestamp"),
                "signal_action": result.get("action"),
                "exchange_action": exchange_action,
                "symbol": manifest["symbol"],
                "signal_data_source": runtime_signal_source,
                "requested_notional_usd": effective_position_notional_usd,
                "requested_size": order_response.get("requested_size"),
                "slippage_bps": order_response.get("slippage_bps", slippage_bps),
                "attempt_count": order_response.get("attempt_count", 1),
                "position_size_before": position_before.get("size"),
                "position_size_after": position_after.get("size"),
                "entry_price_after": position_after.get("entry_price"),
                "account_value_after_usd": account_after.get("account_value_usd"),
                "withdrawable_after_usd": account_after.get("withdrawable_usd"),
                "response_json": dump_json_compact(order_response),
            },
            path=order_log_path,
        )

    return {
        **result,
        "execution_venue": "hyperliquid_testnet",
        "exchange_action": exchange_action,
        "research_data_source": manifest["data_source"],
        "signal_data_source": runtime_signal_source,
        "symbol": manifest["symbol"],
        "position_notional_usd": float(effective_position_notional_usd),
        "requested_position_notional_usd": float(position_notional_usd),
        "slippage_bps": float(slippage_bps),
        "slippage_bps_ladder": slippage_ladder,
        "exchange_position_size_before": float(position_before.get("size", 0.0)),
        "exchange_position_size_after": float(position_after.get("size", 0.0)),
        "exchange_entry_price_after": position_after.get("entry_price"),
        "exchange_account_value_usd": float(account_after.get("account_value_usd", 0.0)),
        "exchange_perp_account_value_usd": float(account_after.get("perp_account_value_usd", 0.0)),
        "exchange_withdrawable_usd": float(account_after.get("withdrawable_usd", 0.0)),
        "exchange_spot_usdc_total": float(account_after.get("spot_usdc_total", 0.0)),
        "exchange_account_value_source": account_after.get("account_value_source"),
        "order_response": order_response,
        "runtime_state_path": state_path,
        "runtime_state": synced_state,
        "warning": (
            "Signal model is validated on "
            f"{manifest['data_source']} data and currently inferred on live {runtime_signal_source} bars."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one Hyperliquid testnet execution cycle for the approved bot.")
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument("--state-path", default=HL_TESTNET_STATE_PATH)
    parser.add_argument("--signal-log-path", default=HL_TESTNET_SIGNAL_LOG_PATH)
    parser.add_argument("--order-log-path", default=HL_TESTNET_ORDER_LOG_PATH)
    parser.add_argument("--position-notional-usd", type=float, default=10_000.0)
    parser.add_argument("--slippage-bps", type=float, default=10.0)
    parser.add_argument("--retry-slippage-bps", default="10,25,50,100,200")
    parser.add_argument("--lookback-bars", type=int, default=400)
    parser.add_argument("--settle-wait-seconds", type=float, default=2.0)
    parser.add_argument("--max-account-leverage", type=float, default=3.0)
    parser.add_argument("--min-notional-usd", type=float, default=100.0)
    args = parser.parse_args()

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
    except RuntimeError as exc:
        print(f"hyperliquid_testnet_setup_error={exc}")
        raise SystemExit(1)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

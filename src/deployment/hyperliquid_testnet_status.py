from __future__ import annotations

import csv
import json
from json import JSONDecodeError
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))


HL_TESTNET_STATE_PATH = "deployment/hyperliquid_testnet_state.json"
HL_TESTNET_SIGNAL_LOG_PATH = "deployment/hyperliquid_testnet_signal_log.csv"
HL_TESTNET_ORDER_LOG_PATH = "deployment/hyperliquid_testnet_order_log.csv"


def _load_json(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_csv_rows(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return []
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_status() -> dict:
    state = _load_json(HL_TESTNET_STATE_PATH)
    signals = _load_csv_rows(HL_TESTNET_SIGNAL_LOG_PATH)
    orders = _load_csv_rows(HL_TESTNET_ORDER_LOG_PATH)
    return {
        "state_exists": bool(state),
        "execution_venue": state.get("execution_venue"),
        "execution_symbol": state.get("execution_symbol"),
        "signal_data_source": state.get("signal_data_source"),
        "research_data_source": state.get("research_data_source"),
        "deployment_status": state.get("deployment_status"),
        "trade_enabled": state.get("trade_enabled"),
        "in_short_position": state.get("in_short_position"),
        "held_bars": state.get("held_bars"),
        "entry_price": state.get("entry_price"),
        "exchange_position_size": state.get("exchange_position_size"),
        "exchange_unrealized_pnl_usd": state.get("exchange_unrealized_pnl_usd"),
        "exchange_account_value_usd": state.get("exchange_account_value_usd"),
        "exchange_perp_account_value_usd": state.get("exchange_perp_account_value_usd"),
        "exchange_withdrawable_usd": state.get("exchange_withdrawable_usd"),
        "exchange_spot_usdc_total": state.get("exchange_spot_usdc_total"),
        "exchange_account_value_source": state.get("exchange_account_value_source"),
        "last_bar_timestamp": state.get("last_bar_timestamp"),
        "last_signal": state.get("last_signal"),
        "last_probability": state.get("last_probability"),
        "latest_signal_row": signals[-1] if signals else {},
        "latest_order_row": orders[-1] if orders else {},
        "signal_log_rows": len(signals),
        "order_log_rows": len(orders),
    }


def _parse_order_response(row: dict) -> dict:
    payload = (row or {}).get("response_json")
    if not payload:
        return {}
    try:
        return json.loads(payload)
    except JSONDecodeError:
        return {}


def _extract_order_errors(order_payload: dict) -> list[str]:
    if not isinstance(order_payload, dict):
        return []
    root = (order_payload.get("response") or {}).get("response") or {}
    data = root.get("data") or {}
    statuses = list(data.get("statuses") or [])
    errors = []
    for status in statuses:
        error = status.get("error")
        if error:
            errors.append(str(error))
    attempts = list(order_payload.get("attempts") or [])
    for attempt in attempts:
        for error in attempt.get("errors") or []:
            errors.append(str(error))
    return errors


def render_report(status: dict) -> str:
    latest_signal = status.get("latest_signal_row") or {}
    latest_order = status.get("latest_order_row") or {}
    latest_order_payload = _parse_order_response(latest_order)
    latest_order_errors = _extract_order_errors(latest_order_payload)
    lines = [
        "Hyperliquid Testnet Report",
        (
            f"Venue: {status.get('execution_venue') or 'n/a'}"
            f" | symbol={status.get('execution_symbol') or 'n/a'}"
            f" | signal_source={status.get('signal_data_source') or 'n/a'}"
        ),
        f"Research Source: {status.get('research_data_source') or 'n/a'}",
        (
            f"Status: {status.get('deployment_status') or 'n/a'}"
            f" | trade_enabled={status.get('trade_enabled')}"
            f" | in_position={status.get('in_short_position')}"
        ),
        (
            f"Position: size={status.get('exchange_position_size')}"
            f" | entry={status.get('entry_price')}"
            f" | unrealized_pnl=${status.get('exchange_unrealized_pnl_usd')}"
        ),
        (
            f"Account: value=${status.get('exchange_account_value_usd')}"
            f" | perp_value=${status.get('exchange_perp_account_value_usd')}"
            f" | spot_usdc=${status.get('exchange_spot_usdc_total')}"
            f" | withdrawable=${status.get('exchange_withdrawable_usd')}"
            f" | source={status.get('exchange_account_value_source') or 'n/a'}"
        ),
        f"Logs: signals={status.get('signal_log_rows')} | orders={status.get('order_log_rows')}",
        (
            f"Latest Signal: bar={latest_signal.get('bar_timestamp') or 'n/a'}"
            f" | action={latest_signal.get('action') or status.get('last_signal') or 'n/a'}"
            f" | proba={latest_signal.get('proba') or status.get('last_probability') or 'n/a'}"
            f" | regime={latest_signal.get('regime') or 'n/a'}"
        ),
        (
            f"Latest Order: ts={latest_order.get('timestamp') or 'n/a'}"
            f" | signal_action={latest_order.get('signal_action') or 'n/a'}"
            f" | exchange_action={latest_order.get('exchange_action') or 'n/a'}"
            f" | size_after={latest_order.get('position_size_after') or 'n/a'}"
            f" | attempts={latest_order.get('attempt_count') or '1'}"
        ),
    ]
    if latest_order_errors:
        lines.append(f"Latest Order Errors: {' | '.join(latest_order_errors)}")
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--json":
        print(json.dumps(build_status(), indent=2, sort_keys=True, default=str))
        return
    print(render_report(build_status()))


if __name__ == "__main__":
    main()

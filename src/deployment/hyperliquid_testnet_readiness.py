from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.deployment.hyperliquid_testnet_status import (
    HL_TESTNET_ORDER_LOG_PATH,
    HL_TESTNET_SIGNAL_LOG_PATH,
    build_status,
)


def _load_csv_rows(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return []
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _order_errors(row: dict) -> list[str]:
    payload_raw = (row or {}).get("response_json")
    if not payload_raw:
        return []
    try:
        payload = json.loads(payload_raw)
    except json.JSONDecodeError:
        return ["invalid_response_json"]
    errors = []
    root = (payload.get("response") or {}).get("response") or {}
    data = root.get("data") or {}
    for status in data.get("statuses") or []:
        error = status.get("error")
        if error:
            errors.append(str(error))
    for attempt in payload.get("attempts") or []:
        for error in attempt.get("errors") or []:
            errors.append(str(error))
    return errors


def _order_filled(row: dict) -> bool:
    try:
        before = float(row.get("position_size_before") or 0.0)
        after = float(row.get("position_size_after") or 0.0)
    except ValueError:
        before = after = 0.0
    if before != after:
        return True
    payload_raw = (row or {}).get("response_json")
    if not payload_raw:
        return False
    try:
        payload = json.loads(payload_raw)
    except json.JSONDecodeError:
        return False
    root = (payload.get("response") or {}).get("response") or {}
    data = root.get("data") or {}
    for status in data.get("statuses") or []:
        if status.get("filled"):
            return True
    for attempt in payload.get("attempts") or []:
        if attempt.get("filled"):
            return True
    return False


def build_readiness() -> dict:
    status = build_status()
    signals = _load_csv_rows(HL_TESTNET_SIGNAL_LOG_PATH)
    orders = _load_csv_rows(HL_TESTNET_ORDER_LOG_PATH)

    signal_times = [_parse_ts(row.get("timestamp")) for row in signals]
    signal_times = [ts for ts in signal_times if ts is not None]
    now = datetime.now(timezone.utc)
    first_signal_ts = min(signal_times) if signal_times else None
    last_signal_ts = max(signal_times) if signal_times else None
    paper_days = (now - first_signal_ts).total_seconds() / 86400.0 if first_signal_ts else 0.0

    actionable_signals = [
        row for row in signals if (row.get("action") or "").strip() in {"enter_short", "exit_short"}
    ]
    filled_orders = [row for row in orders if _order_filled(row)]
    rejected_orders = [row for row in orders if _order_errors(row)]
    rejected_error_examples = []
    for row in rejected_orders[-3:]:
        rejected_error_examples.extend(_order_errors(row))

    fill_rate = len(filled_orders) / len(orders) if orders else 0.0
    order_reject_rate = len(rejected_orders) / len(orders) if orders else 0.0

    blockers = []
    if paper_days < 30:
        blockers.append(f"paper duration too short ({paper_days:.1f}d < 30d minimum)")
    if len(actionable_signals) < 3:
        blockers.append(f"not enough actionable signals ({len(actionable_signals)} < 3 minimum)")
    if len(orders) < 3:
        blockers.append(f"not enough exchange order attempts ({len(orders)} < 3 minimum)")
    if orders and fill_rate < 0.9:
        blockers.append(f"order fill rate too low ({fill_rate:.0%} < 90%)")
    if rejected_orders:
        blockers.append("exchange execution still showing rejected orders")
    if status.get("runtime_stale"):
        blockers.append(
            f"runtime state is stale ({float(status.get('last_bar_age_hours') or 0.0):.1f}h since last bar update)"
        )

    return {
        "status": status,
        "paper_days": round(paper_days, 2),
        "first_signal_ts": first_signal_ts.isoformat() if first_signal_ts else None,
        "last_signal_ts": last_signal_ts.isoformat() if last_signal_ts else None,
        "signal_rows": len(signals),
        "actionable_signal_rows": len(actionable_signals),
        "order_rows": len(orders),
        "filled_order_rows": len(filled_orders),
        "rejected_order_rows": len(rejected_orders),
        "fill_rate": round(fill_rate, 4),
        "order_reject_rate": round(order_reject_rate, 4),
        "ready_for_small_capital": not blockers,
        "blockers": blockers,
        "recent_reject_errors": rejected_error_examples[-5:],
    }


def render_report(readiness: dict) -> str:
    lines = [
        "Hyperliquid Go-Live Readiness",
        f"Ready: {readiness['ready_for_small_capital']}",
        (
            f"Window: {readiness['paper_days']} days"
            f" | signals={readiness['signal_rows']}"
            f" | actionable_signals={readiness['actionable_signal_rows']}"
            f" | orders={readiness['order_rows']}"
        ),
        (
            f"Execution: fills={readiness['filled_order_rows']}"
            f" | rejects={readiness['rejected_order_rows']}"
            f" | fill_rate={readiness['fill_rate']:.0%}"
            f" | reject_rate={readiness['order_reject_rate']:.0%}"
        ),
    ]
    blockers = readiness.get("blockers") or []
    if blockers:
        lines.append("Blockers:")
        for blocker in blockers:
            lines.append(f"- {blocker}")
    if readiness.get("recent_reject_errors"):
        lines.append("Recent reject errors:")
        for error in readiness["recent_reject_errors"]:
            lines.append(f"- {error}")
    return "\n".join(lines)


def main() -> None:
    readiness = build_readiness()
    if len(sys.argv) > 1 and sys.argv[1] == "--json":
        print(json.dumps(readiness, indent=2, sort_keys=True, default=str))
        return
    print(render_report(readiness))


if __name__ == "__main__":
    main()

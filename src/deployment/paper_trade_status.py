from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))


PAPER_STATE_PATH = "deployment/paper_runtime_state.json"
PAPER_SIGNAL_LOG_PATH = "deployment/paper_signal_log.csv"
PAPER_TRADE_LOG_PATH = "deployment/paper_trade_log.csv"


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


def _safe_float(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def build_status() -> dict:
    state = _load_json(PAPER_STATE_PATH)
    signals = _load_csv_rows(PAPER_SIGNAL_LOG_PATH)
    trades = _load_csv_rows(PAPER_TRADE_LOG_PATH)

    latest_signal = signals[-1] if signals else {}
    latest_trade = trades[-1] if trades else {}

    closed_trade_count = len(trades)
    total_net_pnl = sum(_safe_float(r.get("net_pnl_usd")) for r in trades)
    wins = sum(1 for r in trades if _safe_float(r.get("net_pnl_usd")) > 0)
    losses = sum(1 for r in trades if _safe_float(r.get("net_pnl_usd")) < 0)
    win_rate = (wins / closed_trade_count) if closed_trade_count else None

    return {
        "paper_state_exists": bool(state),
        "in_short_position": bool(state.get("in_short_position", False)),
        "held_bars": int(state.get("held_bars", 0) or 0),
        "entry_price": state.get("entry_price"),
        "last_bar_timestamp": state.get("last_bar_timestamp"),
        "last_signal": state.get("last_signal"),
        "last_shadow_signal": state.get("last_shadow_signal"),
        "last_probability": state.get("last_probability"),
        "manifest_variant": state.get("manifest_variant"),
        "deployment_status": state.get("deployment_status"),
        "trade_enabled": state.get("trade_enabled"),
        "paper_equity_usd": state.get("paper_equity_usd"),
        "paper_cash_balance_usd": state.get("paper_cash_balance_usd"),
        "paper_realized_pnl_usd": state.get("paper_realized_pnl_usd"),
        "paper_fees_paid_usd": state.get("paper_fees_paid_usd"),
        "paper_trade_count_state": state.get("paper_trade_count"),
        "paper_trade_count_closed": closed_trade_count,
        "paper_win_rate": win_rate,
        "paper_total_net_pnl_usd": total_net_pnl,
        "latest_signal_row": latest_signal,
        "latest_trade_row": latest_trade,
        "signal_log_rows": len(signals),
        "trade_log_rows": len(trades),
    }


def main() -> None:
    print(json.dumps(build_status(), indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

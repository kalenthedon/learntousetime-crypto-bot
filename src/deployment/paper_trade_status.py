from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.deployment.live_strategy_manifest import load_live_strategy_manifest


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


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except Exception:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _window_summary(trades: list[dict], cutoff: datetime | None) -> dict:
    rows = [
        row for row in trades
        if cutoff is None or ((_parse_timestamp(row.get("timestamp")) or datetime.min.replace(tzinfo=timezone.utc)) >= cutoff)
    ]
    trade_count = len(rows)
    net_pnl = sum(_safe_float(r.get("net_pnl_usd")) for r in rows)
    gross_pnl = sum(_safe_float(r.get("gross_pnl_usd")) for r in rows)
    fees = sum(_safe_float(r.get("entry_fee_usd")) + _safe_float(r.get("exit_fee_usd")) for r in rows)
    wins = sum(1 for r in rows if _safe_float(r.get("net_pnl_usd")) > 0)
    losses = sum(1 for r in rows if _safe_float(r.get("net_pnl_usd")) < 0)
    avg_trade = (net_pnl / trade_count) if trade_count else None
    avg_return_pct = (
        sum(_safe_float(r.get("return_pct_on_notional")) for r in rows) / trade_count if trade_count else None
    )
    gross_profit = sum(max(_safe_float(r.get("net_pnl_usd")), 0.0) for r in rows)
    gross_loss = -sum(min(_safe_float(r.get("net_pnl_usd")), 0.0) for r in rows)
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else None
    return {
        "trade_count": trade_count,
        "wins": wins,
        "losses": losses,
        "win_rate": (wins / trade_count) if trade_count else None,
        "net_pnl_usd": net_pnl,
        "gross_pnl_usd": gross_pnl,
        "fees_usd": fees,
        "avg_trade_usd": avg_trade,
        "avg_return_pct_on_notional": avg_return_pct,
        "profit_factor": profit_factor,
    }


def _format_pct(value: float | None, scale: float = 100.0) -> str:
    if value is None:
        return "n/a"
    return f"{value * scale:.2f}%"


def _format_num(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}"


def build_status() -> dict:
    manifest = load_live_strategy_manifest()
    commission = float((manifest.get("execution_cost_resilience") or {}).get("base_commission", 0.001))
    state = _load_json(PAPER_STATE_PATH)
    signals = _load_csv_rows(PAPER_SIGNAL_LOG_PATH)
    trades = _load_csv_rows(PAPER_TRADE_LOG_PATH)
    now = datetime.now(timezone.utc)

    latest_signal = signals[-1] if signals else {}
    latest_trade = trades[-1] if trades else {}

    closed_trade_count = len(trades)
    total_net_pnl = sum(_safe_float(r.get("net_pnl_usd")) for r in trades)
    wins = sum(1 for r in trades if _safe_float(r.get("net_pnl_usd")) > 0)
    losses = sum(1 for r in trades if _safe_float(r.get("net_pnl_usd")) < 0)
    win_rate = (wins / closed_trade_count) if closed_trade_count else None
    daily = _window_summary(trades, now - timedelta(days=1))
    weekly = _window_summary(trades, now - timedelta(days=7))
    monthly = _window_summary(trades, now - timedelta(days=30))
    inception = _window_summary(trades, None)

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
        "paper_slippage_bps": state.get("paper_slippage_bps"),
        "paper_entry_mid_price": state.get("paper_entry_mid_price"),
        "paper_base_commission": commission,
        "latest_signal_row": latest_signal,
        "latest_trade_row": latest_trade,
        "signal_log_rows": len(signals),
        "trade_log_rows": len(trades),
        "daily_summary": daily,
        "weekly_summary": weekly,
        "monthly_summary": monthly,
        "inception_summary": inception,
    }


def render_report(status: dict) -> str:
    latest_signal = status.get("latest_signal_row") or {}
    latest_trade = status.get("latest_trade_row") or {}
    lines = [
        "Paper Trading Report",
        f"Variant: {status.get('manifest_variant') or 'n/a'}",
        (
            f"Status: {status.get('deployment_status') or 'n/a'}"
            f" | trade_enabled={status.get('trade_enabled')}"
            f" | in_position={status.get('in_short_position')}"
        ),
        (
            f"Equity: ${_format_num(_safe_float(status.get('paper_equity_usd'), None))}"
            f" | Cash: ${_format_num(_safe_float(status.get('paper_cash_balance_usd'), None))}"
            f" | Realized PnL: ${_format_num(_safe_float(status.get('paper_realized_pnl_usd'), None))}"
            f" | Fees: ${_format_num(_safe_float(status.get('paper_fees_paid_usd'), None))}"
        ),
        (
            f"Assumptions: commission={_format_pct(_safe_float(status.get('paper_base_commission'), 0.0), 100.0)}"
            f" | slippage={_format_num(_safe_float(status.get('paper_slippage_bps'), 0.0))} bps"
        ),
    ]

    for label, key in [
        ("Last 24h", "daily_summary"),
        ("Last 7d", "weekly_summary"),
        ("Last 30d", "monthly_summary"),
        ("Since Start", "inception_summary"),
    ]:
        summary = status.get(key) or {}
        lines.append(
            (
                f"{label}: trades={summary.get('trade_count', 0)}"
                f" | win_rate={_format_pct(summary.get('win_rate'))}"
                f" | PF={_format_num(summary.get('profit_factor'))}"
                f" | net=${_format_num(summary.get('net_pnl_usd'))}"
                f" | avg_trade=${_format_num(summary.get('avg_trade_usd'))}"
                f" | avg_return={_format_num(summary.get('avg_return_pct_on_notional'))}%"
                f" | fees=${_format_num(summary.get('fees_usd'))}"
            )
        )

    lines.append(
        (
            f"Latest Signal: bar={latest_signal.get('bar_timestamp') or 'n/a'}"
            f" | action={latest_signal.get('action') or status.get('last_signal') or 'n/a'}"
            f" | proba={_format_num(_safe_float(latest_signal.get('proba'), None))}"
            f" | regime={latest_signal.get('regime') or 'n/a'}"
            f" | price={_format_num(_safe_float(latest_signal.get('current_price'), None))}"
        )
    )
    lines.append(
        (
            f"Latest Trade: exit={latest_trade.get('exit_bar_timestamp') or 'n/a'}"
            f" | net=${_format_num(_safe_float(latest_trade.get('net_pnl_usd'), None))}"
            f" | return={_format_num(_safe_float(latest_trade.get('return_pct_on_notional'), None))}%"
            f" | bars={latest_trade.get('bars_held') or 'n/a'}"
        )
    )
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--json":
        print(json.dumps(build_status(), indent=2, sort_keys=True, default=str))
        return
    print(render_report(build_status()))


if __name__ == "__main__":
    main()

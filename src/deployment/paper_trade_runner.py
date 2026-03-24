from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.deployment.live_strategy_manifest import load_live_strategy_manifest
from src.deployment.runtime_state import load_runtime_state, save_runtime_state
from src.deployment.signal_runner import run_signal_cycle
from src.data.binance_futures import load_or_fetch as load_or_fetch_binance_futures
from src.data.hyperliquid import load_or_fetch as load_or_fetch_hyperliquid


PAPER_STATE_PATH = "deployment/paper_runtime_state.json"
PAPER_SIGNAL_LOG_PATH = "deployment/paper_signal_log.csv"
PAPER_TRADE_LOG_PATH = "deployment/paper_trade_log.csv"


def _load_trade_log(path: str) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _next_trade_id(path: str) -> int:
    rows = _load_trade_log(path)
    if not rows:
        return 1
    return max(int(float(row["trade_id"])) for row in rows if row.get("trade_id")) + 1


def append_paper_trade(row: dict, path: str = PAPER_TRADE_LOG_PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "trade_id",
        "symbol",
        "interval",
        "variant",
        "slippage_bps",
        "entry_bar_timestamp",
        "exit_bar_timestamp",
        "entry_mid_price",
        "exit_mid_price",
        "entry_fill_price",
        "exit_fill_price",
        "bars_held",
        "notional_usd",
        "gross_pnl_usd",
        "entry_fee_usd",
        "exit_fee_usd",
        "net_pnl_usd",
        "return_pct_on_notional",
        "equity_after_usd",
    ]
    file_exists = Path(path).exists() and Path(path).stat().st_size > 0
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def _base_commission(manifest: dict) -> float:
    cost = manifest.get("execution_cost_resilience") or {}
    return float(cost.get("base_commission", 0.001))


def _paper_defaults(initial_equity_usd: float, position_notional_usd: float) -> dict:
    return {
        "paper_initial_equity_usd": float(initial_equity_usd),
        "paper_cash_balance_usd": float(initial_equity_usd),
        "paper_equity_usd": float(initial_equity_usd),
        "paper_realized_pnl_usd": 0.0,
        "paper_fees_paid_usd": 0.0,
        "paper_trade_count": 0,
        "paper_position_notional_usd": float(position_notional_usd),
        "paper_open_trade_id": None,
        "paper_entry_bar_timestamp": None,
        "paper_entry_mid_price": None,
        "paper_entry_fee_usd": 0.0,
        "paper_slippage_bps": 0.0,
    }


def _adverse_short_entry_fill(mid_price: float, slippage_bps: float) -> float:
    return mid_price * (1.0 - slippage_bps / 10_000.0)


def _adverse_short_exit_fill(mid_price: float, slippage_bps: float) -> float:
    return mid_price * (1.0 + slippage_bps / 10_000.0)


def refresh_manifest_market_data(manifest: dict, lookback_weeks: int = 250) -> dict:
    data_source = str(manifest["data_source"]).strip().lower()
    symbol = str(manifest["symbol"]).strip().upper()
    interval = str(manifest["interval"]).strip()

    if data_source == "binance_futures":
        df = load_or_fetch_binance_futures(symbol, interval, lookback_weeks)
    elif data_source == "hyperliquid":
        df = load_or_fetch_hyperliquid(symbol, interval, lookback_weeks)
    else:
        raise ValueError(f"Unsupported data_source for paper refresh: {data_source}")

    return {
        "data_source": data_source,
        "symbol": symbol,
        "interval": interval,
        "rows": int(len(df)),
        "last_bar_timestamp": str(df.index.max()) if len(df) else None,
    }


def run_paper_trade_cycle(
    manifest_path: str | None = None,
    state_path: str = PAPER_STATE_PATH,
    signal_log_path: str = PAPER_SIGNAL_LOG_PATH,
    trade_log_path: str = PAPER_TRADE_LOG_PATH,
    initial_equity_usd: float = 100_000.0,
    position_notional_usd: float = 10_000.0,
    slippage_bps: float = 5.0,
    lookback_bars: int = 400,
    refresh_market_data: bool = True,
    lookback_weeks: int = 250,
) -> dict:
    manifest = load_live_strategy_manifest(path=manifest_path) if manifest_path else load_live_strategy_manifest()
    prior_state = load_runtime_state(path=state_path)
    refresh_info = None

    if "paper_initial_equity_usd" not in prior_state:
        prior_state.update(_paper_defaults(initial_equity_usd, position_notional_usd))
        save_runtime_state(prior_state, path=state_path)

    if refresh_market_data:
        refresh_info = refresh_manifest_market_data(manifest, lookback_weeks=lookback_weeks)

    result = run_signal_cycle(
        manifest_path=manifest_path,
        state_path=state_path,
        signal_log_path=signal_log_path,
        lookback_bars=lookback_bars,
    )

    state = load_runtime_state(path=state_path)
    if result.get("status") != "ok":
        return {
            **result,
            "market_refresh": refresh_info,
            "paper_equity_usd": float(state.get("paper_equity_usd", initial_equity_usd)),
            "paper_trade_count": int(state.get("paper_trade_count", 0)),
        }

    commission = _base_commission(manifest)
    current_price = float(result["current_price"])

    paper_cash = float(state.get("paper_cash_balance_usd", initial_equity_usd))
    paper_realized = float(state.get("paper_realized_pnl_usd", 0.0))
    paper_fees = float(state.get("paper_fees_paid_usd", 0.0))
    paper_trade_count = int(state.get("paper_trade_count", 0))
    open_notional = float(state.get("paper_position_notional_usd", position_notional_usd))
    applied_slippage_bps = float(slippage_bps)

    if result["action"] == "enter_short" and not bool(prior_state.get("in_short_position", False)):
        entry_fee = open_notional * commission
        entry_fill_price = _adverse_short_entry_fill(current_price, applied_slippage_bps)
        paper_cash -= entry_fee
        paper_fees += entry_fee
        state["paper_open_trade_id"] = _next_trade_id(trade_log_path)
        state["paper_entry_bar_timestamp"] = result["bar_timestamp"]
        state["paper_entry_mid_price"] = current_price
        state["paper_entry_fee_usd"] = entry_fee
        state["entry_price"] = entry_fill_price

    elif result["action"] == "exit_short" and bool(prior_state.get("in_short_position", False)):
        entry_fill_price = float(prior_state["entry_price"])
        exit_fill_price = _adverse_short_exit_fill(current_price, applied_slippage_bps)
        entry_fee = float(prior_state.get("paper_entry_fee_usd", open_notional * commission))
        exit_fee = open_notional * commission
        gross_pnl = open_notional * ((entry_fill_price - exit_fill_price) / entry_fill_price)
        paper_cash += gross_pnl - exit_fee
        paper_realized += gross_pnl - (entry_fee + exit_fee)
        paper_fees += exit_fee
        paper_trade_count += 1

        append_paper_trade(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "trade_id": prior_state.get("paper_open_trade_id") or _next_trade_id(trade_log_path),
                "symbol": manifest["symbol"],
                "interval": manifest["interval"],
                "variant": manifest["variant"],
                "slippage_bps": applied_slippage_bps,
                "entry_bar_timestamp": prior_state.get("paper_entry_bar_timestamp"),
                "exit_bar_timestamp": result["bar_timestamp"],
                "entry_mid_price": prior_state.get("paper_entry_mid_price"),
                "exit_mid_price": current_price,
                "entry_fill_price": entry_fill_price,
                "exit_fill_price": exit_fill_price,
                "bars_held": int(prior_state.get("held_bars", 0)),
                "notional_usd": open_notional,
                "gross_pnl_usd": gross_pnl,
                "entry_fee_usd": entry_fee,
                "exit_fee_usd": exit_fee,
                "net_pnl_usd": gross_pnl - (entry_fee + exit_fee),
                "return_pct_on_notional": ((gross_pnl - (entry_fee + exit_fee)) / open_notional) * 100.0,
                "equity_after_usd": paper_cash,
            },
            path=trade_log_path,
        )

        state["paper_open_trade_id"] = None
        state["paper_entry_bar_timestamp"] = None
        state["paper_entry_fee_usd"] = 0.0
        state["paper_entry_mid_price"] = None

    mark_to_market_equity = paper_cash
    if bool(state.get("in_short_position", False)) and state.get("entry_price") is not None:
        entry_fill_price = float(state["entry_price"])
        open_exit_fill_price = _adverse_short_exit_fill(current_price, applied_slippage_bps)
        open_gross_pnl = open_notional * ((entry_fill_price - open_exit_fill_price) / entry_fill_price)
        estimated_exit_fee = open_notional * commission
        mark_to_market_equity = paper_cash + open_gross_pnl - estimated_exit_fee

    state["paper_cash_balance_usd"] = paper_cash
    state["paper_equity_usd"] = mark_to_market_equity
    state["paper_realized_pnl_usd"] = paper_realized
    state["paper_fees_paid_usd"] = paper_fees
    state["paper_trade_count"] = paper_trade_count
    state["paper_position_notional_usd"] = open_notional
    state["paper_slippage_bps"] = applied_slippage_bps
    save_runtime_state(state, path=state_path)

    return {
        **result,
        "market_refresh": refresh_info,
        "paper_equity_usd": mark_to_market_equity,
        "paper_cash_balance_usd": paper_cash,
        "paper_realized_pnl_usd": paper_realized,
        "paper_fees_paid_usd": paper_fees,
        "paper_trade_count": paper_trade_count,
        "paper_position_notional_usd": open_notional,
        "paper_slippage_bps": applied_slippage_bps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one paper-trading cycle for the approved live strategy.")
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument("--state-path", default=PAPER_STATE_PATH)
    parser.add_argument("--signal-log-path", default=PAPER_SIGNAL_LOG_PATH)
    parser.add_argument("--trade-log-path", default=PAPER_TRADE_LOG_PATH)
    parser.add_argument("--initial-equity-usd", type=float, default=100_000.0)
    parser.add_argument("--position-notional-usd", type=float, default=10_000.0)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--lookback-bars", type=int, default=400)
    parser.add_argument("--lookback-weeks", type=int, default=250)
    parser.add_argument("--skip-refresh-market-data", action="store_true")
    args = parser.parse_args()

    result = run_paper_trade_cycle(
        manifest_path=args.manifest_path,
        state_path=args.state_path,
        signal_log_path=args.signal_log_path,
        trade_log_path=args.trade_log_path,
        initial_equity_usd=args.initial_equity_usd,
        position_notional_usd=args.position_notional_usd,
        slippage_bps=args.slippage_bps,
        lookback_bars=args.lookback_bars,
        refresh_market_data=not args.skip_refresh_market_data,
        lookback_weeks=args.lookback_weeks,
    )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import pandas as pd

from src.data.binance_futures import load_or_fetch as load_or_fetch_binance_futures
from src.data.hyperliquid import load_or_fetch as load_or_fetch_hyperliquid
from src.deployment.live_inference import predict_live_probability_from_bars
from src.deployment.live_signal_runtime import decide_action_from_manifest
from src.deployment.live_strategy_manifest import load_live_strategy_manifest
from src.deployment.runtime_state import (
    append_signal_log,
    load_runtime_state,
    save_runtime_state,
)


def resolve_market_data_path(manifest: dict, lookback_weeks: int = 250) -> str:
    data_source = str(manifest["data_source"]).strip().lower()
    symbol = str(manifest["symbol"]).strip().upper()
    interval = str(manifest["interval"]).strip()

    if data_source == "binance_futures":
        return f"centralized_data/binance-{symbol}USDT-{interval}-{lookback_weeks}w.csv"
    if data_source == "hyperliquid":
        return f"centralized_data/{symbol}-{interval}-{lookback_weeks}w.csv"
    raise ValueError(f"Unsupported data_source for runtime path resolution: {data_source}")


def load_runtime_bars(
    manifest: dict,
    runtime_data_source: str | None = None,
    runtime_lookback_weeks: int | None = None,
    lookback_bars: int = 400,
) -> tuple[pd.DataFrame, str, str, int]:
    data_source = str(runtime_data_source or manifest["data_source"]).strip().lower()
    symbol = str(manifest["symbol"]).strip().upper()
    interval = str(manifest["interval"]).strip()

    if runtime_lookback_weeks is None:
        runtime_lookback_weeks = 8 if data_source == "hyperliquid" else 250

    if data_source == "binance_futures":
        df = load_or_fetch_binance_futures(symbol, interval, runtime_lookback_weeks)
    elif data_source == "hyperliquid":
        df = load_or_fetch_hyperliquid(symbol, interval, runtime_lookback_weeks)
    else:
        raise ValueError(f"Unsupported runtime_data_source: {data_source}")

    raw_bars = df.tail(lookback_bars)
    if raw_bars.empty:
        raise ValueError(f"No market data rows available for {data_source} {symbol} {interval}")
    market_data_path = resolve_market_data_path(
        {"data_source": data_source, "symbol": symbol, "interval": interval},
        lookback_weeks=runtime_lookback_weeks,
    )
    return raw_bars, market_data_path, data_source, runtime_lookback_weeks


def run_signal_cycle(
    manifest_path: str = None,
    state_path: str = None,
    signal_log_path: str = None,
    lookback_bars: int = 400,
    runtime_data_source: str | None = None,
    runtime_lookback_weeks: int | None = None,
) -> dict:
    manifest = load_live_strategy_manifest(path=manifest_path) if manifest_path else load_live_strategy_manifest()
    raw_bars, market_data_path, effective_data_source, effective_lookback_weeks = load_runtime_bars(
        manifest=manifest,
        runtime_data_source=runtime_data_source,
        runtime_lookback_weeks=runtime_lookback_weeks,
        lookback_bars=lookback_bars,
    )

    state = load_runtime_state(path=state_path) if state_path else load_runtime_state()
    inference = predict_live_probability_from_bars(
        raw_bars=raw_bars,
        bundle_path=manifest["model_bundle_path"],
    )

    bar_timestamp = str(inference["timestamp"])
    regime = inference.get("market_regime")
    current_price = float(raw_bars["Close"].iloc[-1])

    if state.get("last_bar_timestamp") == bar_timestamp:
        return {
            "status": "skipped_duplicate_bar",
            "bar_timestamp": bar_timestamp,
            "last_signal": state.get("last_signal"),
            "last_shadow_signal": state.get("last_shadow_signal"),
            "trade_enabled": state.get("trade_enabled"),
            "deployment_status": state.get("deployment_status"),
            "current_price": current_price,
        }

    in_short_before = bool(state.get("in_short_position", False))
    held_bars_before = int(state.get("held_bars", 0))
    entry_price_before = state.get("entry_price")
    unrealized_return_pct = None
    if in_short_before and entry_price_before is not None:
        entry_price_before = float(entry_price_before)
        unrealized_return_pct = ((entry_price_before - current_price) / entry_price_before) * 100.0

    action = decide_action_from_manifest(
        probability=float(inference["proba"]),
        regime=regime,
        price_vs_ema50=float(inference.get("price_vs_ema50", float("nan"))),
        vol_ratio=float(inference.get("vol_ratio", float("nan"))),
        unrealized_return_pct=unrealized_return_pct,
        in_short_position=in_short_before,
        held_bars=held_bars_before,
        manifest=manifest,
    )
    shadow_action = decide_action_from_manifest(
        probability=float(inference["proba"]),
        regime=regime,
        price_vs_ema50=float(inference.get("price_vs_ema50", float("nan"))),
        vol_ratio=float(inference.get("vol_ratio", float("nan"))),
        unrealized_return_pct=unrealized_return_pct,
        in_short_position=in_short_before,
        held_bars=held_bars_before,
        manifest=manifest,
        allow_unapproved=True,
    )
    trade_enabled = bool(manifest.get("trade_enabled", False))

    in_short_after = in_short_before
    held_bars_after = held_bars_before
    entry_price_after = entry_price_before

    if in_short_before:
        held_bars_after += 1

    if action == "enter_short" and not in_short_before:
        in_short_after = True
        held_bars_after = 0
        entry_price_after = current_price
    elif action == "exit_short" and in_short_before:
        in_short_after = False
        held_bars_after = 0
        entry_price_after = None

    new_state = {
        "in_short_position": in_short_after,
        "held_bars": held_bars_after,
        "entry_price": entry_price_after,
        "last_bar_timestamp": bar_timestamp,
        "last_signal": action,
        "last_shadow_signal": shadow_action,
        "last_probability": float(inference["proba"]),
        "last_probability_raw": float(inference["proba_raw"]),
        "last_price_vs_ema50": float(inference.get("price_vs_ema50", float("nan"))),
        "last_vol_ratio": float(inference.get("vol_ratio", float("nan"))),
        "manifest_variant": manifest["variant"],
        "model_fold_id": inference.get("fold_id"),
        "trade_enabled": trade_enabled,
        "deployment_status": manifest.get("deployment_status", "unknown"),
        "runtime_data_source": effective_data_source,
        "runtime_lookback_weeks": effective_lookback_weeks,
    }

    if state_path:
        save_runtime_state(new_state, path=state_path)
    else:
        save_runtime_state(new_state)

    signal_row = {
        "timestamp": datetime.utcnow().isoformat(),
        "bar_timestamp": bar_timestamp,
        "action": action,
        "shadow_action": shadow_action,
        "trade_enabled": trade_enabled,
        "deployment_status": manifest.get("deployment_status", "unknown"),
        "proba": float(inference["proba"]),
        "proba_raw": float(inference["proba_raw"]),
        "price_vs_ema50": float(inference.get("price_vs_ema50", float("nan"))),
        "vol_ratio": float(inference.get("vol_ratio", float("nan"))),
        "regime": regime or "",
        "in_short_before": in_short_before,
        "held_bars_before": held_bars_before,
        "in_short_after": in_short_after,
        "held_bars_after": held_bars_after,
        "entry_price": entry_price_after,
        "current_price": current_price,
        "unrealized_return_pct": unrealized_return_pct,
        "manifest_variant": manifest["variant"],
        "model_fold_id": inference.get("fold_id"),
        "runtime_data_source": effective_data_source,
    }

    if signal_log_path:
        append_signal_log(signal_row, path=signal_log_path)
    else:
        append_signal_log(signal_row)

    return {
        "status": "ok",
        "market_data_path": market_data_path,
        "runtime_data_source": effective_data_source,
        "runtime_lookback_weeks": effective_lookback_weeks,
        "bar_timestamp": bar_timestamp,
        "action": action,
        "shadow_action": shadow_action,
        "trade_enabled": trade_enabled,
        "deployment_status": manifest.get("deployment_status", "unknown"),
        "proba": float(inference["proba"]),
        "proba_raw": float(inference["proba_raw"]),
        "price_vs_ema50": float(inference.get("price_vs_ema50", float("nan"))),
        "vol_ratio": float(inference.get("vol_ratio", float("nan"))),
        "regime": regime,
        "current_price": current_price,
        "unrealized_return_pct": unrealized_return_pct,
        "manifest_variant": manifest["variant"],
        "in_short_after": in_short_after,
        "held_bars_after": held_bars_after,
        "model_fold_id": inference.get("fold_id"),
    }


if __name__ == "__main__":
    result = run_signal_cycle()
    for key, value in result.items():
        print(f"{key}={value}")

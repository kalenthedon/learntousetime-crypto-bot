import argparse
import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))

import pandas as pd
from backtesting import Backtest

from src.analysis.market_regime import classify_market_regime
from src.backtests.run_ml_backtest import (
    evaluate_recent_windows,
    evaluate_temporal_stability,
    get_model_factory,
    load_dataset,
    summarize_bt_stats,
    summarize_recent_windows,
    summarize_temporal_stability,
)
from src.ml.features import make_features, make_labels
from src.ml.walkforward_train import WalkForwardRunConfig, walk_forward_train_predict
from src.strategies.ml_signal_strategy_short import MLSignalStrategyShort


CROSS_MARKET_DIAGNOSTICS_PATH = "experiments/cross_market_diagnostics.csv"
DEFAULT_CASES = [
    ("ETH", "binance_futures", 250),
    ("BTC", "binance_futures", 250),
    ("ETH", "hyperliquid", 250),
]


def get_git_file_json(revision: str, path: str) -> dict:
    raw = subprocess.check_output(["git", "show", f"{revision}:{path}"], text=True)
    return json.loads(raw)


def load_policy_payload(policy_source: str) -> dict:
    if policy_source == "workspace":
        with open("experiments/live_candidate_policy.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return get_git_file_json(policy_source, "experiments/live_candidate_policy.json")


def evaluate_case(symbol: str, data_source: str, lookback_weeks: int, candidate: dict, horizon_bars: int, threshold: float) -> dict:
    df = load_dataset(data_source, symbol, "1h", lookback_weeks)
    feat_df = make_features(df)
    feat_df["y"] = make_labels(feat_df, horizon=horizon_bars, threshold=threshold)
    feat_df = feat_df.dropna()

    ohlcv_cols = {"Open", "High", "Low", "Close", "Volume"}
    feature_cols = [c for c in feat_df.columns if c not in ohlcv_cols and c != "y"]
    cfg = WalkForwardRunConfig(
        feature_cols=feature_cols,
        label_col="y",
        train_size=24 * 7 * 20,
        test_size=24 * 7 * 4,
        step_size=24 * 7 * 4,
        purge_size=horizon_bars,
        embargo_size=0,
        enable_early_stopping=True,
        early_stopping_rounds=100,
        early_stop_val_frac=0.15,
        calibrate=True,
        calibrator_method="sigmoid",
        calibrator_val_frac=0.15,
        save_models=False,
        save_latest_model_bundle=False,
        latest_model_path="deployment/live_model_bundle.joblib",
    )

    pred_df, diag = walk_forward_train_predict(
        feat_df,
        get_model_factory("logreg"),
        cfg,
        time_col=None,
    )
    merged = feat_df.join(pred_df, how="inner")
    merged = classify_market_regime(merged, lookback_bars=24, bull_thr=0.02, bear_thr=-0.02)

    max_close = float(merged["Close"].max())
    bt = Backtest(
        merged,
        MLSignalStrategyShort,
        cash=max(100_000.0, max_close * 20.0),
        commission=0.001,
        exclusive_orders=True,
        finalize_trades=True,
    )
    stats = bt.run(**candidate["params"])
    metrics = summarize_bt_stats(candidate["variant"], candidate["strategy_name"], stats, candidate["params"])
    diag_cash = max(100_000.0, max_close * 20.0)

    temporal_df = evaluate_temporal_stability(
        merged=merged,
        strategy_cls=MLSignalStrategyShort,
        strategy_name=candidate["strategy_name"],
        variant=candidate["variant"],
        params=candidate["params"],
        commission=0.001,
        cash=diag_cash,
        segment_count=6,
    )
    recent_df = evaluate_recent_windows(
        merged=merged,
        strategy_cls=MLSignalStrategyShort,
        strategy_name=candidate["strategy_name"],
        variant=candidate["variant"],
        params=candidate["params"],
        commission=0.001,
        cash=diag_cash,
        trailing_weeks=[13, 26, 52],
    )

    temporal = summarize_temporal_stability(temporal_df)
    recent = summarize_recent_windows(recent_df)

    return {
        "symbol": symbol,
        "data_source": data_source,
        "interval": "1h",
        "lookback_weeks": int(lookback_weeks),
        "rows": int(len(merged)),
        "oos_auc": float(diag.get("oos_auc", float("nan"))),
        "oos_logloss": float(diag.get("oos_logloss", float("nan"))),
        "return_pct": float(metrics["return_pct"]),
        "profit_factor": float(metrics["profit_factor"]),
        "max_drawdown_pct": float(metrics["max_drawdown_pct"]),
        "trades": int(metrics["trades"]),
        "trades_per_year": float(metrics["trades_per_year"]),
        "avg_trade_duration_hours": float(metrics["avg_trade_duration_hours"]),
        "non_negative_segment_share": float(temporal.get("non_negative_segment_share", float("nan"))),
        "worst_segment_return_pct": float(temporal.get("worst_segment_return_pct", float("nan"))),
        "recent_min_return_pct": float(recent.get("min_window_return_pct", float("nan"))),
        "recent_min_profit_factor": float(recent.get("min_window_profit_factor", float("nan"))),
        "recent_window_count": int(recent.get("window_count", 0)),
    }


def log_rows(rows: list[dict], policy_variant: str, policy_run_id: str, policy_commit: str) -> None:
    if not rows:
        return

    path = Path(CROSS_MARKET_DIAGNOSTICS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    timestamp = datetime.utcnow().isoformat()

    enriched = []
    for row in rows:
        enriched.append(
            {
                "run_id": run_id,
                "timestamp": timestamp,
                "policy_variant": policy_variant,
                "policy_run_id": policy_run_id,
                "policy_git_commit": policy_commit,
                **row,
            }
        )

    fieldnames = list(enriched[0].keys())
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, [])
        if header != fieldnames:
            path.unlink()

    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(enriched)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the current approved execution template across nearby markets.")
    parser.add_argument(
        "--policy-source",
        default="HEAD",
        help="Where to read experiments/live_candidate_policy.json from. Use 'workspace' or a git revision like HEAD.",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Custom case in SYMBOL:DATA_SOURCE:LOOKBACK_WEEKS format. Can be passed multiple times.",
    )
    args = parser.parse_args()

    payload = load_policy_payload(args.policy_source)
    candidate = payload["current_live_candidate"]

    cases = DEFAULT_CASES
    if args.case:
        cases = []
        for raw in args.case:
            symbol, data_source, lookback_weeks = raw.split(":")
            cases.append((symbol.strip().upper(), data_source.strip(), int(lookback_weeks)))

    rows = []
    print(f"policy_source={args.policy_source}")
    print(f"policy_variant={candidate['variant']}")
    for symbol, data_source, lookback_weeks in cases:
        print(f"\n=== {symbol} {data_source} ===")
        row = evaluate_case(
            symbol=symbol,
            data_source=data_source,
            lookback_weeks=lookback_weeks,
            candidate=candidate,
            horizon_bars=int(payload["horizon_bars"]),
            threshold=float(payload["threshold"]),
        )
        rows.append(row)
        print(row)

    log_rows(
        rows,
        policy_variant=str(candidate["variant"]),
        policy_run_id=str(payload.get("run_id", "unknown")),
        policy_commit=str(payload.get("git_commit", "unknown")),
    )
    print(f"\nLogged -> {CROSS_MARKET_DIAGNOSTICS_PATH}")


if __name__ == "__main__":
    main()

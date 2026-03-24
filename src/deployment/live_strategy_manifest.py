import json
import os
import math
from datetime import datetime

from src.deployment.short_signal_policy import validate_short_policy_params


LIVE_STRATEGY_MANIFEST_PATH = "deployment/live_strategy_manifest.json"
LIVE_MODEL_BUNDLE_PATH = "deployment/live_model_bundle.joblib"
DEPLOYMENT_MIN_TRADES_HARD_FLOOR = 90
DEPLOYMENT_MIN_TRADES_PER_YEAR = 20.0
DEPLOYMENT_MAX_TRADES_PER_YEAR = 120.0
DEPLOYMENT_MIN_AVG_HOLD_HOURS = 6.0
DEPLOYMENT_MIN_PROFIT_FACTOR = 1.05
DEPLOYMENT_MIN_RETURN_PCT = 0.0
DEPLOYMENT_MIN_MAX_DRAWDOWN_PCT = -25.0
DEPLOYMENT_MIN_NON_NEGATIVE_SEGMENT_SHARE = 2.0 / 3.0
DEPLOYMENT_MIN_WORST_SEGMENT_RETURN_PCT = -10.0
DEPLOYMENT_REQUIRED_RECENT_WINDOWS = [26, 52]
DEPLOYMENT_MIN_RECENT_WINDOW_RETURN_PCT = 0.0
DEPLOYMENT_MIN_RECENT_WINDOW_PROFIT_FACTOR = 1.05


def _require(payload: dict, key: str):
    if key not in payload:
        raise ValueError(f"Missing required manifest field: {key}")
    return payload[key]


def required_min_trades_from_metrics(trades: int, trades_per_year: float) -> int:
    trades = int(trades)
    trades_per_year = float(trades_per_year)
    if trades <= 0 or trades_per_year <= 0:
        return DEPLOYMENT_MIN_TRADES_HARD_FLOOR

    evaluation_years = trades / trades_per_year
    scaled_requirement = math.ceil(DEPLOYMENT_MIN_TRADES_PER_YEAR * evaluation_years)
    return max(DEPLOYMENT_MIN_TRADES_HARD_FLOOR, int(scaled_requirement))


def evaluate_deployment_readiness(
    metrics: dict,
    promotion_gate_passed: bool,
    cost_resilience: dict = None,
    temporal_stability: dict = None,
    recent_window_robustness: dict = None,
) -> dict:
    blockers = []

    trades = int(_require(metrics, "trades"))
    trades_per_year = float(_require(metrics, "trades_per_year"))
    avg_hold_hours = float(_require(metrics, "avg_trade_duration_hours"))
    profit_factor = float(_require(metrics, "profit_factor"))
    max_drawdown_pct = float(_require(metrics, "max_drawdown_pct"))
    return_pct = float(_require(metrics, "return_pct"))
    required_min_trades = required_min_trades_from_metrics(trades=trades, trades_per_year=trades_per_year)

    if not promotion_gate_passed:
        blockers.append("policy promotion gate did not pass")
    if trades < required_min_trades:
        blockers.append(f"trades {trades} < {required_min_trades}")
    if trades_per_year < DEPLOYMENT_MIN_TRADES_PER_YEAR:
        blockers.append(
            f"trades_per_year {trades_per_year:.1f} < {DEPLOYMENT_MIN_TRADES_PER_YEAR:.1f}"
        )
    if trades_per_year > DEPLOYMENT_MAX_TRADES_PER_YEAR:
        blockers.append(
            f"trades_per_year {trades_per_year:.1f} > {DEPLOYMENT_MAX_TRADES_PER_YEAR:.1f}"
        )
    if avg_hold_hours < DEPLOYMENT_MIN_AVG_HOLD_HOURS:
        blockers.append(
            f"avg_trade_duration_hours {avg_hold_hours:.1f} < {DEPLOYMENT_MIN_AVG_HOLD_HOURS:.1f}"
        )
    if profit_factor < DEPLOYMENT_MIN_PROFIT_FACTOR:
        blockers.append(f"profit_factor {profit_factor:.3f} < {DEPLOYMENT_MIN_PROFIT_FACTOR:.3f}")
    if return_pct <= DEPLOYMENT_MIN_RETURN_PCT:
        blockers.append(f"return_pct {return_pct:.2f} <= {DEPLOYMENT_MIN_RETURN_PCT:.2f}")
    if max_drawdown_pct < DEPLOYMENT_MIN_MAX_DRAWDOWN_PCT:
        blockers.append(
            f"max_drawdown_pct {max_drawdown_pct:.2f} < {DEPLOYMENT_MIN_MAX_DRAWDOWN_PCT:.2f}"
        )
    if cost_resilience is not None and not bool(cost_resilience.get("passes", False)):
        blockers.append("execution cost resilience failed")
    if temporal_stability is None or not bool(temporal_stability.get("available", False)):
        blockers.append("temporal stability unavailable")
    else:
        non_negative_segment_share = float(temporal_stability.get("non_negative_segment_share", float("nan")))
        worst_segment_return_pct = float(temporal_stability.get("worst_segment_return_pct", float("nan")))
        if non_negative_segment_share < DEPLOYMENT_MIN_NON_NEGATIVE_SEGMENT_SHARE:
            blockers.append(
                "non_negative_segment_share "
                f"{non_negative_segment_share:.2f} < {DEPLOYMENT_MIN_NON_NEGATIVE_SEGMENT_SHARE:.2f}"
            )
        if worst_segment_return_pct < DEPLOYMENT_MIN_WORST_SEGMENT_RETURN_PCT:
            blockers.append(
                "worst_segment_return_pct "
                f"{worst_segment_return_pct:.2f} < {DEPLOYMENT_MIN_WORST_SEGMENT_RETURN_PCT:.2f}"
            )
    if recent_window_robustness is None or not bool(recent_window_robustness.get("available", False)):
        blockers.append("recent window robustness unavailable")
    else:
        window_lookup = {
            int(window.get("window_weeks")): window
            for window in list(recent_window_robustness.get("windows", []))
            if window.get("window_weeks") is not None
        }
        for required_window in DEPLOYMENT_REQUIRED_RECENT_WINDOWS:
            if required_window not in window_lookup:
                blockers.append(f"recent_window_{required_window}w unavailable")
                continue
            window = window_lookup[required_window]
            window_return_pct = float(window.get("return_pct", float("nan")))
            window_profit_factor = float(window.get("profit_factor", float("nan")))
            if window_return_pct < DEPLOYMENT_MIN_RECENT_WINDOW_RETURN_PCT:
                blockers.append(
                    f"recent_window_{required_window}w_return_pct "
                    f"{window_return_pct:.2f} < {DEPLOYMENT_MIN_RECENT_WINDOW_RETURN_PCT:.2f}"
                )
            if window_profit_factor < DEPLOYMENT_MIN_RECENT_WINDOW_PROFIT_FACTOR:
                blockers.append(
                    f"recent_window_{required_window}w_profit_factor "
                    f"{window_profit_factor:.3f} < {DEPLOYMENT_MIN_RECENT_WINDOW_PROFIT_FACTOR:.3f}"
                )

    return {
        "trade_enabled": not blockers,
        "deployment_status": "approved" if not blockers else "shadow",
        "deployment_blockers": blockers,
        "deployment_requirements": {
            "promotion_gate_must_pass": True,
            "min_trades": required_min_trades,
            "min_trades_hard_floor": DEPLOYMENT_MIN_TRADES_HARD_FLOOR,
            "min_trades_per_year": DEPLOYMENT_MIN_TRADES_PER_YEAR,
            "max_trades_per_year": DEPLOYMENT_MAX_TRADES_PER_YEAR,
            "min_avg_trade_duration_hours": DEPLOYMENT_MIN_AVG_HOLD_HOURS,
            "min_profit_factor": DEPLOYMENT_MIN_PROFIT_FACTOR,
            "min_return_pct": DEPLOYMENT_MIN_RETURN_PCT,
            "min_max_drawdown_pct": DEPLOYMENT_MIN_MAX_DRAWDOWN_PCT,
            "min_non_negative_segment_share": DEPLOYMENT_MIN_NON_NEGATIVE_SEGMENT_SHARE,
            "min_worst_segment_return_pct": DEPLOYMENT_MIN_WORST_SEGMENT_RETURN_PCT,
            "required_recent_windows": list(DEPLOYMENT_REQUIRED_RECENT_WINDOWS),
            "min_recent_window_return_pct": DEPLOYMENT_MIN_RECENT_WINDOW_RETURN_PCT,
            "min_recent_window_profit_factor": DEPLOYMENT_MIN_RECENT_WINDOW_PROFIT_FACTOR,
        },
    }


def build_live_strategy_manifest(live_policy: dict) -> dict:
    if not live_policy:
        raise ValueError("Cannot build live strategy manifest from empty live policy payload.")

    candidate = _require(live_policy, "current_live_candidate")
    params = _require(candidate, "params")
    metrics = _require(candidate, "metrics")

    execution_side = str(_require(live_policy, "execution_side")).strip().lower()
    label_target = str(_require(live_policy, "label_target")).strip().lower()
    if execution_side != "short":
        raise ValueError(f"Live strategy manifest only supports short execution, got: {execution_side}")
    if label_target != "downside":
        raise ValueError(f"Live strategy manifest only supports downside labels, got: {label_target}")

    readiness = evaluate_deployment_readiness(
        metrics=metrics,
        promotion_gate_passed=bool(live_policy.get("promotion_gate_has_recommendation", False)),
        cost_resilience=live_policy.get("execution_cost_resilience"),
        temporal_stability=live_policy.get("temporal_stability"),
        recent_window_robustness=live_policy.get("recent_window_robustness"),
    )

    manifest = {
        "manifest_version": 2,
        "generated_at": datetime.utcnow().isoformat(),
        "strategy_name": str(_require(candidate, "strategy_name")),
        "variant": str(_require(candidate, "variant")),
        "execution_side": execution_side,
        "label_target": label_target,
        "promotion_source": str(live_policy.get("current_live_candidate_source", "unknown")),
        "promotion_gate_passed": bool(live_policy.get("promotion_gate_has_recommendation", False)),
        "symbol": str(_require(live_policy, "symbol")),
        "interval": str(_require(live_policy, "interval")),
        "data_source": str(_require(live_policy, "data_source")),
        "horizon_bars": int(_require(live_policy, "horizon_bars")),
        "threshold": float(_require(live_policy, "threshold")),
        "git_commit": str(_require(live_policy, "git_commit")),
        "run_id": str(_require(live_policy, "run_id")),
        "model_bundle_path": LIVE_MODEL_BUNDLE_PATH,
        "runtime_params": {
            "short_thr": float(_require(params, "short_thr")),
            "short_entry_max_prob": float(_require(params, "short_entry_max_prob")),
            "exit_thr": float(_require(params, "exit_thr")),
            "min_hold_bars": int(_require(params, "min_hold_bars")),
            "max_hold_bars": int(params.get("max_hold_bars", -1)),
            "use_prev_bar_signal": bool(_require(params, "use_prev_bar_signal")),
            "block_bull_regime": bool(_require(params, "block_bull_regime")),
            "sideways_only": bool(_require(params, "sideways_only")),
            "require_above_ema50": bool(params.get("require_above_ema50", False)),
            "min_price_vs_ema50": float(params.get("min_price_vs_ema50", float("-inf"))),
            "max_vol_ratio": float(params.get("max_vol_ratio", float("inf"))),
            "exit_on_bull_regime": bool(params.get("exit_on_bull_regime", False)),
            "exit_price_vs_ema50": float(params.get("exit_price_vs_ema50", float("-inf"))),
            "stop_loss_pct": float(params.get("stop_loss_pct", -1.0)),
        },
        "validation_metrics": {
            "trades": int(_require(metrics, "trades")),
            "trades_per_year": float(_require(metrics, "trades_per_year")),
            "avg_trade_duration_hours": float(_require(metrics, "avg_trade_duration_hours")),
            "profit_factor": float(_require(metrics, "profit_factor")),
            "max_drawdown_pct": float(_require(metrics, "max_drawdown_pct")),
            "return_pct": float(_require(metrics, "return_pct")),
            "net_pnl_total": float(metrics.get("net_pnl_total", float("nan"))),
            "net_pnl_per_trade": float(metrics.get("net_pnl_per_trade", float("nan"))),
            "fee_drag_return_pct": float(metrics.get("fee_drag_return_pct", float("nan"))),
            "pre_fee_return_pct_est": float(metrics.get("pre_fee_return_pct_est", float("nan"))),
            "pre_fee_pnl_per_trade_est": float(metrics.get("pre_fee_pnl_per_trade_est", float("nan"))),
            "execution_quality_score": float(_require(metrics, "execution_quality_score")),
        },
        "trade_enabled": bool(readiness["trade_enabled"]),
        "deployment_status": str(readiness["deployment_status"]),
        "deployment_blockers": list(readiness["deployment_blockers"]),
        "deployment_requirements": dict(readiness["deployment_requirements"]),
        "execution_cost_resilience": live_policy.get("execution_cost_resilience"),
        "temporal_stability": live_policy.get("temporal_stability"),
        "recent_window_robustness": live_policy.get("recent_window_robustness"),
    }

    validate_live_strategy_manifest(manifest)
    return manifest


def validate_live_strategy_manifest(manifest: dict) -> dict:
    runtime = _require(manifest, "runtime_params")
    validate_short_policy_params(runtime)

    if str(_require(manifest, "execution_side")).lower() != "short":
        raise ValueError("Manifest execution_side must be 'short'.")
    if str(_require(manifest, "label_target")).lower() != "downside":
        raise ValueError("Manifest label_target must be 'downside'.")
    _require(manifest, "trade_enabled")
    _require(manifest, "deployment_status")
    _require(manifest, "deployment_blockers")
    _require(manifest, "deployment_requirements")
    _require(manifest, "execution_cost_resilience")
    _require(manifest, "temporal_stability")
    _require(manifest, "recent_window_robustness")

    return manifest


def write_live_strategy_manifest(live_policy: dict, output_path: str = LIVE_STRATEGY_MANIFEST_PATH) -> dict:
    manifest = build_live_strategy_manifest(live_policy)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def load_live_strategy_manifest(path: str = LIVE_STRATEGY_MANIFEST_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    return validate_live_strategy_manifest(manifest)

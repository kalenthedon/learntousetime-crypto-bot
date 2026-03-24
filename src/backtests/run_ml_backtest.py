import os
import csv
import json
import subprocess
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from datetime import datetime

import pandas as pd
from backtesting import Backtest
from lightgbm import LGBMClassifier

from src.data.hyperliquid import load_or_fetch as load_or_fetch_hyperliquid
from src.data.binance_futures import load_or_fetch as load_or_fetch_binance_futures
from src.analysis.market_regime import classify_market_regime
from src.ml.features import make_features, make_labels
from src.ml.walkforward_train import WalkForwardRunConfig, walk_forward_train_predict
from src.deployment.live_inference import LIVE_MODEL_BUNDLE_PATH
from src.deployment.live_strategy_manifest import (
    DEPLOYMENT_MIN_MAX_DRAWDOWN_PCT,
    DEPLOYMENT_MIN_TRADES_PER_YEAR,
    LIVE_STRATEGY_MANIFEST_PATH,
    required_min_trades_from_metrics,
    write_live_strategy_manifest,
)
from src.strategies.ml_signal_strategy import MLSignalStrategy
from src.strategies.ml_signal_strategy_short import MLSignalStrategyShort

ACTIVE_LABEL_TARGET = "downside"
ACTIVE_BASELINE_VARIANT = "short_only_block_bull"
ACTIVE_POLICY_BASELINE_VARIANT = "policy_block_bull_hold_0_cap_0.62"
LIVE_CANDIDATE_POLICY_PATH = "experiments/live_candidate_policy.json"
EXECUTION_COST_SENSITIVITY_PATH = "experiments/execution_cost_sensitivity.csv"
TEMPORAL_STABILITY_PATH = "experiments/temporal_stability_diagnostics.csv"
RECENT_WINDOW_DIAGNOSTICS_PATH = "experiments/recent_window_diagnostics.csv"
RECENT_WINDOW_WEEKS = [13, 26, 52]
PROMOTION_MIN_RETURN_PCT = 10.0
PROMOTION_MIN_PROFIT_FACTOR = 1.15


def get_git_commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def classify_regime(buy_hold_return_pct: float) -> str:
    if buy_hold_return_pct >= 10:
        return "bull"
    if buy_hold_return_pct <= -10:
        return "bear"
    return "sideways"

def summarize_market_regime_signal(merged: pd.DataFrame) -> pd.DataFrame:
    if merged.empty:
        return pd.DataFrame(columns=[
            "market_regime", "n", "pos_rate", "auc", "auc_inverted", "auc_gap", "logloss"
        ])

    proba_col = None
    for c in merged.columns:
        if str(c).startswith("proba_"):
            proba_col = c
            break

    if proba_col is None:
        raise ValueError("No probability column found in merged dataframe")

    required = ["y", "market_regime", proba_col]
    missing = [c for c in required if c not in merged.columns]
    if missing:
        raise ValueError(f"Missing columns for regime signal summary: {missing}")

    rows = []

    for regime in ["bull", "bear", "sideways", "unknown"]:
        g = merged.loc[merged["market_regime"] == regime, ["y", proba_col]].dropna().copy()

        n = int(len(g))
        pos_rate = float(g["y"].mean()) if n > 0 else float("nan")

        auc = float("nan")
        auc_inverted = float("nan")
        ll = float("nan")

        if n >= 2 and g["y"].nunique() >= 2:
            auc = float(roc_auc_score(g["y"], g[proba_col]))
            auc_inverted = float(roc_auc_score(g["y"], 1.0 - g[proba_col]))
            ll = float(log_loss(g["y"], g[proba_col], labels=[0, 1]))

        rows.append({
            "market_regime": regime,
            "n": n,
            "pos_rate": pos_rate,
            "auc": auc,
            "auc_inverted": auc_inverted,
            "auc_gap": auc - auc_inverted if pd.notna(auc) and pd.notna(auc_inverted) else float("nan"),
            "logloss": ll,
        })

    return pd.DataFrame(rows)


def print_market_regime_signal_summary(regime_df: pd.DataFrame) -> None:
    print("\n=== MARKET REGIME SIGNAL SUMMARY ===")

    if regime_df.empty:
        print("No regime summary rows.")
        print("===================================\n")
        return

    for _, row in regime_df.iterrows():
        auc = row["auc"]
        inv_auc = row["auc_inverted"]
        gap = row["auc_gap"]
        ll = row["logloss"]
        pos_rate = row["pos_rate"]

        print(
            f"{row['market_regime']:>8} | "
            f"n={int(row['n']):>5} | "
            f"pos_rate={pos_rate:.4f} | "
            f"auc={auc:.4f} | "
            f"invAUC={inv_auc:.4f} | "
            f"gap={gap:.4f} | "
            f"logloss={ll:.6f}"
        )

    print("===================================\n")

def print_prediction_regime_trade_diagnostic(merged: pd.DataFrame) -> None:
    print("\n=== PREDICTION REGIME TRADE DIAGNOSTIC ===")

    proba_col = None
    for c in merged.columns:
        if str(c).startswith("proba_"):
            proba_col = c
            break

    if proba_col is None:
        print("No probability column found.")
        print("=========================================\n")
        return

    required = ["market_regime", "y", proba_col]
    missing = [c for c in required if c not in merged.columns]
    if missing:
        print(f"Missing columns: {missing}")
        print("=========================================\n")
        return

    x = merged[required].dropna().copy()

    for regime in ["bull", "bear", "sideways", "unknown"]:
        g = x[x["market_regime"] == regime].copy()
        if g.empty:
            print(f"{regime:>8} | no rows")
            continue

        avg_p = float(g[proba_col].mean())
        hit_rate = float(g["y"].mean())
        p90 = float(g[proba_col].quantile(0.90))
        p95 = float(g[proba_col].quantile(0.95))
        p99 = float(g[proba_col].quantile(0.99))

        print(
            f"{regime:>8} | "
            f"rows={len(g):>5} | "
            f"avg_proba={avg_p:.4f} | "
            f"label_rate={hit_rate:.4f} | "
            f"p90={p90:.4f} | "
            f"p95={p95:.4f} | "
            f"p99={p99:.4f}"
        )

    print("=========================================\n")

def log_market_regime_diags(
    regime_df: pd.DataFrame,
    run_id: str,
    git_commit: str,
    data_source: str,
    symbol: str,
    interval: str,
    log_path: str = "experiments/market_regime_diagnostics.csv",
) -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    fieldnames = [
        "run_id",
        "timestamp",
        "git_commit",
        "data_source",
        "symbol",
        "interval",
        "market_regime",
        "n",
        "pos_rate",
        "auc",
        "auc_inverted",
        "auc_gap",
        "logloss",
    ]

    if regime_df.empty:
        return

    out = regime_df.copy()
    out["run_id"] = run_id
    out["timestamp"] = datetime.utcnow().isoformat()
    out["git_commit"] = git_commit
    out["data_source"] = data_source
    out["symbol"] = symbol
    out["interval"] = interval
    out = out[fieldnames]

    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        try:
            existing = pd.read_csv(log_path, nrows=1)
            if list(existing.columns) != fieldnames:
                print("⚠️ Market regime schema mismatch -> resetting regime log")
                os.remove(log_path)
        except Exception:
            print("⚠️ Corrupt market regime CSV -> resetting")
            os.remove(log_path)

    file_exists = os.path.isfile(log_path) and os.path.getsize(log_path) > 0

    out.to_csv(
        log_path,
        mode="a",
        header=not file_exists,
        index=False,
    )


def make_execution_policy_diagnostic(rows: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()

    x = pd.DataFrame(rows).copy()
    x["return_pct"] = pd.to_numeric(x["return_pct"], errors="coerce")
    x["max_drawdown_pct"] = pd.to_numeric(x["max_drawdown_pct"], errors="coerce")
    x["profit_factor"] = pd.to_numeric(x["profit_factor"], errors="coerce")
    x["trades"] = pd.to_numeric(x["trades"], errors="coerce")
    x["trades_per_year"] = pd.to_numeric(x["trades_per_year"], errors="coerce")
    x["commissions_paid"] = pd.to_numeric(x["commissions_paid"], errors="coerce")
    x["commission_per_trade"] = pd.to_numeric(x["commission_per_trade"], errors="coerce")
    x["avg_trade_duration_hours"] = pd.to_numeric(x["avg_trade_duration_hours"], errors="coerce")

    # Non-PnL-led operational score: lower churn/cost drag and longer holds are preferred.
    x["execution_quality_score"] = (
        -x["commission_per_trade"].fillna(np.inf).rank(method="average")
        -x["trades_per_year"].fillna(np.inf).rank(method="average")
        +x["avg_trade_duration_hours"].fillna(0).rank(method="average")
    )

    x = x.sort_values(
        ["execution_quality_score", "trades", "commission_per_trade"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    return annotate_execution_policy_candidates(x)


def annotate_execution_policy_candidates(policy_df: pd.DataFrame) -> pd.DataFrame:
    if policy_df.empty:
        return policy_df

    x = policy_df.copy()
    x["is_current_policy_baseline"] = x["variant"] == ACTIVE_POLICY_BASELINE_VARIANT
    x["passes_promotion_gate"] = False
    x["is_recommended_candidate"] = False
    x["promotion_status"] = "rejected"

    baseline_rows = x[x["is_current_policy_baseline"]]
    if baseline_rows.empty:
        return x

    baseline = baseline_rows.iloc[0]
    baseline_score = float(baseline["execution_quality_score"])
    baseline_trades_per_year = float(baseline["trades_per_year"])
    baseline_hold_hours = float(baseline["avg_trade_duration_hours"])
    baseline_viable = bool(
        baseline["profit_factor"] >= PROMOTION_MIN_PROFIT_FACTOR
        and baseline["return_pct"] >= PROMOTION_MIN_RETURN_PCT
        and baseline["max_drawdown_pct"] >= DEPLOYMENT_MIN_MAX_DRAWDOWN_PCT
    )

    def qualifies(row) -> bool:
        required_min_trades = required_min_trades_from_metrics(
            trades=row["trades"],
            trades_per_year=row["trades_per_year"],
        )
        execution_improves = row["execution_quality_score"] > baseline_score
        economics_improve = (
            row["profit_factor"] > baseline["profit_factor"]
            and row["return_pct"] > baseline["return_pct"]
            and row["max_drawdown_pct"] > baseline["max_drawdown_pct"]
        )
        return (
            row["variant"] != ACTIVE_POLICY_BASELINE_VARIANT
            and row["trades"] >= required_min_trades
            and row["trades_per_year"] >= DEPLOYMENT_MIN_TRADES_PER_YEAR
            and row["trades_per_year"] <= baseline_trades_per_year * 0.85
            and row["avg_trade_duration_hours"] >= baseline_hold_hours + 2.0
            and row["profit_factor"] >= PROMOTION_MIN_PROFIT_FACTOR
            and row["return_pct"] >= PROMOTION_MIN_RETURN_PCT
            and row["max_drawdown_pct"] >= DEPLOYMENT_MIN_MAX_DRAWDOWN_PCT
            and (execution_improves or (not baseline_viable and economics_improve))
        )

    x.loc[x["is_current_policy_baseline"], "promotion_status"] = "baseline"
    qualify_mask = x.apply(qualifies, axis=1)
    x.loc[qualify_mask, "passes_promotion_gate"] = True
    x.loc[qualify_mask, "promotion_status"] = "candidate"

    candidates = x[x["passes_promotion_gate"]].copy()
    if not candidates.empty:
        best_idx = candidates.sort_values(
            ["execution_quality_score", "profit_factor", "return_pct"],
            ascending=[False, False, False],
        ).index[0]
        x.loc[best_idx, "is_recommended_candidate"] = True
        x.loc[best_idx, "promotion_status"] = "recommended"

    return x


def print_execution_policy_diagnostic(policy_df: pd.DataFrame) -> None:
    print("\n=== EXECUTION POLICY DIAGNOSTIC ===")
    if policy_df.empty:
        print("No policy rows.")
        print("==================================\n")
        return

    for _, row in policy_df.iterrows():
        print(
            f"{row['variant']:<28} | "
            f"band={row['short_thr']:.2f}-{row['short_entry_max_prob']:.2f} | "
            f"hold={int(row['min_hold_bars']):>2d} | "
            f"status={row['promotion_status']:<11} | "
            f"score={row['execution_quality_score']:>6.1f} | "
            f"trades={int(row['trades']):>4d} | "
            f"trades/yr={row['trades_per_year']:>7.1f} | "
            f"comm/trade=${row['commission_per_trade']:>7.2f} | "
            f"avg_hold_h={row['avg_trade_duration_hours']:>6.1f}"
        )
    print("==================================\n")


def print_execution_policy_recommendation(policy_df: pd.DataFrame) -> None:
    print("\n=== EXECUTION POLICY RECOMMENDATION ===")
    if policy_df.empty:
        print("No policy rows.")
        print("======================================\n")
        return

    baseline_rows = policy_df[policy_df["is_current_policy_baseline"]]
    if baseline_rows.empty:
        print("Current policy baseline row not found.")
        print("======================================\n")
        return

    baseline = baseline_rows.iloc[0]
    print(
        f"baseline={baseline['variant']} | "
        f"band={baseline['short_thr']:.2f}-{baseline['short_entry_max_prob']:.2f} | "
        f"hold={int(baseline['min_hold_bars'])} | "
        f"score={baseline['execution_quality_score']:.1f} | "
        f"pf={baseline['profit_factor']:.3f} | "
        f"dd={baseline['max_drawdown_pct']:.2f}%"
    )

    recommended = policy_df[policy_df["is_recommended_candidate"]]
    if recommended.empty:
        print("recommended=none | no policy clears the promotion gate yet")
        print("======================================\n")
        return

    row = recommended.iloc[0]
    print(
        f"recommended={row['variant']} | "
        f"band={row['short_thr']:.2f}-{row['short_entry_max_prob']:.2f} | "
        f"hold={int(row['min_hold_bars'])} | "
        f"score={row['execution_quality_score']:.1f} | "
        f"pf={row['profit_factor']:.3f} | "
        f"dd={row['max_drawdown_pct']:.2f}% | "
        f"ret={row['return_pct']:.2f}%"
    )
    print("======================================\n")


def log_execution_policy_diags(
    policy_df: pd.DataFrame,
    run_id: str,
    git_commit: str,
    data_source: str,
    symbol: str,
    interval: str,
    horizon_bars: int,
    threshold: float,
    log_path: str = "experiments/execution_policy_diagnostics.csv",
) -> None:
    if policy_df.empty:
        return

    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    fieldnames = [
        "run_id",
        "timestamp",
        "git_commit",
        "data_source",
        "symbol",
        "interval",
        "horizon_bars",
        "threshold",
        "variant",
        "strategy_name",
        "short_thr",
        "short_entry_max_prob",
        "exit_thr",
        "min_hold_bars",
        "max_hold_bars",
        "use_prev_bar_signal",
        "block_bull_regime",
        "sideways_only",
        "require_above_ema50",
        "min_price_vs_ema50",
        "max_vol_ratio",
        "exit_on_bull_regime",
        "exit_price_vs_ema50",
        "stop_loss_pct",
        "return_pct",
        "max_drawdown_pct",
        "sharpe",
        "profit_factor",
        "trades",
        "exposure_pct",
        "buy_hold_return_pct",
        "commissions_paid",
        "commission_per_trade",
        "net_pnl_total",
        "net_pnl_per_trade",
        "fee_drag_return_pct",
        "pre_fee_return_pct_est",
        "pre_fee_pnl_per_trade_est",
        "avg_trade_duration_hours",
        "trades_per_year",
        "execution_quality_score",
        "is_current_policy_baseline",
        "passes_promotion_gate",
        "is_recommended_candidate",
        "promotion_status",
    ]

    out = policy_df.copy()
    out["run_id"] = run_id
    out["timestamp"] = datetime.utcnow().isoformat()
    out["git_commit"] = git_commit
    out["data_source"] = data_source
    out["symbol"] = symbol
    out["interval"] = interval
    out["horizon_bars"] = horizon_bars
    out["threshold"] = threshold
    out = out[fieldnames]

    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        try:
            existing = pd.read_csv(log_path, nrows=1)
            if list(existing.columns) != fieldnames:
                print("⚠️ Execution policy schema mismatch -> resetting execution policy log")
                os.remove(log_path)
        except Exception:
            print("⚠️ Corrupt execution policy CSV -> resetting")
            os.remove(log_path)

    file_exists = os.path.isfile(log_path) and os.path.getsize(log_path) > 0
    out.to_csv(log_path, mode="a", header=not file_exists, index=False)


def make_execution_cost_sensitivity_df(rows: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    sort_cols = ["commission_multiplier"]
    ascending = [True]
    df = pd.DataFrame(rows)
    if "variant" in df.columns:
        sort_cols = ["variant", "commission_multiplier"]
        ascending = [True, True]
    return df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)


def print_execution_cost_sensitivity(cost_df: pd.DataFrame) -> None:
    print("\n=== EXECUTION COST SENSITIVITY ===")
    if cost_df.empty:
        print("No cost sensitivity rows.")
        print("=================================\n")
        return

    group_key = "variant" if "variant" in cost_df.columns else None
    groups = cost_df.groupby(group_key, sort=False) if group_key else [(None, cost_df)]

    for variant, group in groups:
        if variant is not None:
            print(f"variant={variant}")
        for _, row in group.iterrows():
            print(
                f"mult={row['commission_multiplier']:.2f}x | "
                f"commission={row['commission']:.4f} | "
                f"ret={row['return_pct']:>7.2f}% | "
                f"pf={row['profit_factor']:.3f} | "
                f"dd={row['max_drawdown_pct']:>7.2f}% | "
                f"net/trade=${row['net_pnl_per_trade']:>7.2f}"
            )

        robust_mask = (
            (group["commission_multiplier"] <= 1.5)
            & (group["return_pct"] >= 0.0)
            & (group["profit_factor"] >= 1.0)
        )
        passes = bool(robust_mask.sum() == (group["commission_multiplier"] <= 1.5).sum())
        label = f"{variant} cost_resilience" if variant is not None else "cost_resilience"
        print(f"{label}={'passed' if passes else 'failed'}")
    print("=================================\n")


def log_execution_cost_sensitivity(
    cost_df: pd.DataFrame,
    run_id: str,
    git_commit: str,
    data_source: str,
    symbol: str,
    interval: str,
    horizon_bars: int,
    threshold: float,
    log_path: str = EXECUTION_COST_SENSITIVITY_PATH,
) -> None:
    if cost_df.empty:
        return

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    fieldnames = [
        "run_id",
        "timestamp",
        "git_commit",
        "data_source",
        "symbol",
        "interval",
        "horizon_bars",
        "threshold",
        "variant",
        "strategy_name",
        "commission_multiplier",
        "commission",
        "return_pct",
        "max_drawdown_pct",
        "sharpe",
        "profit_factor",
        "trades",
        "commissions_paid",
        "commission_per_trade",
        "net_pnl_total",
        "net_pnl_per_trade",
        "fee_drag_return_pct",
        "pre_fee_return_pct_est",
        "pre_fee_pnl_per_trade_est",
        "avg_trade_duration_hours",
        "trades_per_year",
    ]

    out = cost_df.copy()
    out["run_id"] = run_id
    out["timestamp"] = datetime.utcnow().isoformat()
    out["git_commit"] = git_commit
    out["data_source"] = data_source
    out["symbol"] = symbol
    out["interval"] = interval
    out["horizon_bars"] = horizon_bars
    out["threshold"] = threshold
    out = out[fieldnames]

    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        try:
            existing = pd.read_csv(log_path, nrows=1)
            if list(existing.columns) != fieldnames:
                print("⚠️ Cost sensitivity schema mismatch -> resetting cost sensitivity log")
                os.remove(log_path)
        except Exception:
            print("⚠️ Corrupt cost sensitivity CSV -> resetting")
            os.remove(log_path)

    file_exists = os.path.isfile(log_path) and os.path.getsize(log_path) > 0
    out.to_csv(log_path, mode="a", header=not file_exists, index=False)


def make_temporal_stability_df(rows: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.sort_values(["variant", "segment_id"], ascending=[True, True]).reset_index(drop=True)


def make_recent_window_df(rows: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.sort_values(["variant", "window_weeks"], ascending=[True, True]).reset_index(drop=True)


def summarize_temporal_stability(stability_df: pd.DataFrame) -> dict:
    if stability_df.empty:
        return {
            "available": False,
            "segment_count": 0,
            "positive_segment_share": float("nan"),
            "non_negative_segment_share": float("nan"),
            "segments_with_trades": 0,
            "worst_segment_return_pct": float("nan"),
            "worst_segment_drawdown_pct": float("nan"),
            "median_segment_return_pct": float("nan"),
        }

    return {
        "available": True,
        "segment_count": int(len(stability_df)),
        "positive_segment_share": float((stability_df["return_pct"] > 0.0).mean()),
        "non_negative_segment_share": float((stability_df["return_pct"] >= 0.0).mean()),
        "segments_with_trades": int((stability_df["trades"] > 0).sum()),
        "worst_segment_return_pct": float(stability_df["return_pct"].min()),
        "worst_segment_drawdown_pct": float(stability_df["max_drawdown_pct"].min()),
        "median_segment_return_pct": float(stability_df["return_pct"].median()),
    }


def summarize_recent_windows(recent_window_df: pd.DataFrame) -> dict:
    if recent_window_df.empty:
        return {
            "available": False,
            "window_count": 0,
            "min_window_return_pct": float("nan"),
            "min_window_profit_factor": float("nan"),
            "non_negative_return_share": float("nan"),
            "pf_ge_1_share": float("nan"),
            "windows": [],
        }

    windows = recent_window_df.sort_values("window_weeks").copy()
    return {
        "available": True,
        "window_count": int(len(windows)),
        "min_window_return_pct": float(windows["return_pct"].min()),
        "min_window_profit_factor": float(windows["profit_factor"].min()),
        "non_negative_return_share": float((windows["return_pct"] >= 0.0).mean()),
        "pf_ge_1_share": float((windows["profit_factor"] >= 1.0).mean()),
        "windows": windows[
            [
                "window_weeks",
                "window_start",
                "window_end",
                "window_rows",
                "return_pct",
                "profit_factor",
                "max_drawdown_pct",
                "trades",
                "trades_per_year",
                "avg_trade_duration_hours",
            ]
        ].to_dict("records"),
    }


def print_temporal_stability(stability_df: pd.DataFrame) -> None:
    print("\n=== TEMPORAL STABILITY ===")
    if stability_df.empty:
        print("No temporal stability rows.")
        print("==========================\n")
        return

    for variant, group in stability_df.groupby("variant", sort=False):
        print(f"variant={variant}")
        for _, row in group.iterrows():
            print(
                f"seg={int(row['segment_id'])} | "
                f"{row['segment_start']} -> {row['segment_end']} | "
                f"ret={row['return_pct']:>7.2f}% | "
                f"pf={row['profit_factor']:.3f} | "
                f"dd={row['max_drawdown_pct']:>7.2f}% | "
                f"trades={int(row['trades']):>4d} | "
                f"trades/yr={row['trades_per_year']:>6.1f}"
            )

        summary = summarize_temporal_stability(group)
        print(
            "summary="
            f"positive_share={summary['positive_segment_share']:.2f} | "
            f"non_negative_share={summary['non_negative_segment_share']:.2f} | "
            f"worst_seg_ret={summary['worst_segment_return_pct']:.2f}% | "
            f"worst_seg_dd={summary['worst_segment_drawdown_pct']:.2f}%"
        )
    print("==========================\n")


def print_recent_windows(recent_window_df: pd.DataFrame) -> None:
    print("\n=== RECENT WINDOW ROBUSTNESS ===")
    if recent_window_df.empty:
        print("No recent window rows.")
        print("================================\n")
        return

    for variant, group in recent_window_df.groupby("variant", sort=False):
        print(f"variant={variant}")
        for _, row in group.iterrows():
            print(
                f"window={int(row['window_weeks']):>3d}w | "
                f"{row['window_start']} -> {row['window_end']} | "
                f"ret={row['return_pct']:>7.2f}% | "
                f"pf={row['profit_factor']:.3f} | "
                f"dd={row['max_drawdown_pct']:>7.2f}% | "
                f"trades={int(row['trades']):>4d} | "
                f"trades/yr={row['trades_per_year']:>6.1f}"
            )

        summary = summarize_recent_windows(group)
        print(
            "summary="
            f"min_ret={summary['min_window_return_pct']:.2f}% | "
            f"min_pf={summary['min_window_profit_factor']:.3f} | "
            f"non_negative_share={summary['non_negative_return_share']:.2f}"
        )
    print("================================\n")


def log_temporal_stability_diags(
    stability_df: pd.DataFrame,
    run_id: str,
    git_commit: str,
    data_source: str,
    symbol: str,
    interval: str,
    horizon_bars: int,
    threshold: float,
    log_path: str = TEMPORAL_STABILITY_PATH,
) -> None:
    if stability_df.empty:
        return

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    fieldnames = [
        "run_id",
        "timestamp",
        "git_commit",
        "data_source",
        "symbol",
        "interval",
        "horizon_bars",
        "threshold",
        "variant",
        "strategy_name",
        "segment_id",
        "segment_start",
        "segment_end",
        "segment_rows",
        "return_pct",
        "max_drawdown_pct",
        "sharpe",
        "profit_factor",
        "trades",
        "commissions_paid",
        "commission_per_trade",
        "net_pnl_total",
        "net_pnl_per_trade",
        "fee_drag_return_pct",
        "pre_fee_return_pct_est",
        "pre_fee_pnl_per_trade_est",
        "avg_trade_duration_hours",
        "trades_per_year",
    ]

    out = stability_df.copy()
    out["run_id"] = run_id
    out["timestamp"] = datetime.utcnow().isoformat()
    out["git_commit"] = git_commit
    out["data_source"] = data_source
    out["symbol"] = symbol
    out["interval"] = interval
    out["horizon_bars"] = horizon_bars
    out["threshold"] = threshold
    out = out[fieldnames]

    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        try:
            existing = pd.read_csv(log_path, nrows=1)
            if list(existing.columns) != fieldnames:
                print("⚠️ Temporal stability schema mismatch -> resetting stability log")
                os.remove(log_path)
        except Exception:
            print("⚠️ Corrupt temporal stability CSV -> resetting")
            os.remove(log_path)

    file_exists = os.path.isfile(log_path) and os.path.getsize(log_path) > 0
    out.to_csv(log_path, mode="a", header=not file_exists, index=False)


def log_recent_window_diags(
    recent_window_df: pd.DataFrame,
    run_id: str,
    git_commit: str,
    data_source: str,
    symbol: str,
    interval: str,
    horizon_bars: int,
    threshold: float,
    log_path: str = RECENT_WINDOW_DIAGNOSTICS_PATH,
) -> None:
    if recent_window_df.empty:
        return

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    fieldnames = [
        "run_id",
        "timestamp",
        "git_commit",
        "data_source",
        "symbol",
        "interval",
        "horizon_bars",
        "threshold",
        "variant",
        "strategy_name",
        "window_weeks",
        "window_start",
        "window_end",
        "window_rows",
        "return_pct",
        "max_drawdown_pct",
        "sharpe",
        "profit_factor",
        "trades",
        "commissions_paid",
        "commission_per_trade",
        "net_pnl_total",
        "net_pnl_per_trade",
        "fee_drag_return_pct",
        "pre_fee_return_pct_est",
        "pre_fee_pnl_per_trade_est",
        "avg_trade_duration_hours",
        "trades_per_year",
    ]

    out = recent_window_df.copy()
    out["run_id"] = run_id
    out["timestamp"] = datetime.utcnow().isoformat()
    out["git_commit"] = git_commit
    out["data_source"] = data_source
    out["symbol"] = symbol
    out["interval"] = interval
    out["horizon_bars"] = horizon_bars
    out["threshold"] = threshold
    out = out[fieldnames]

    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        try:
            existing = pd.read_csv(log_path, nrows=1)
            if list(existing.columns) != fieldnames:
                print("⚠️ Recent window schema mismatch -> resetting recent window log")
                os.remove(log_path)
        except Exception:
            print("⚠️ Corrupt recent window CSV -> resetting")
            os.remove(log_path)

    file_exists = os.path.isfile(log_path) and os.path.getsize(log_path) > 0
    out.to_csv(log_path, mode="a", header=not file_exists, index=False)


def evaluate_temporal_stability(
    merged: pd.DataFrame,
    strategy_cls,
    strategy_name: str,
    variant: str,
    params: dict,
    commission: float,
    cash: float = 100_000,
    segment_count: int = 6,
) -> pd.DataFrame:
    if merged.empty or segment_count <= 0:
        return pd.DataFrame()

    total_rows = len(merged)
    segment_size = total_rows // segment_count
    if segment_size < 500:
        return pd.DataFrame()

    rows = []
    for seg_idx in range(segment_count):
        start = seg_idx * segment_size
        end = total_rows if seg_idx == segment_count - 1 else (seg_idx + 1) * segment_size
        seg = merged.iloc[start:end].copy()
        if len(seg) < 500:
            continue

        bt = Backtest(
            seg,
            strategy_cls,
            cash=cash,
            commission=commission,
            exclusive_orders=True,
            finalize_trades=True,
        )
        stats = bt.run(**params)
        row = summarize_bt_stats(variant, strategy_name, stats, params)
        row["segment_id"] = int(seg_idx + 1)
        row["segment_start"] = str(seg.index.min())
        row["segment_end"] = str(seg.index.max())
        row["segment_rows"] = int(len(seg))
        rows.append(row)

    return make_temporal_stability_df(rows)


def evaluate_recent_windows(
    merged: pd.DataFrame,
    strategy_cls,
    strategy_name: str,
    variant: str,
    params: dict,
    commission: float,
    cash: float = 100_000,
    trailing_weeks: list[int] = None,
) -> pd.DataFrame:
    if merged.empty:
        return pd.DataFrame()

    trailing_weeks = trailing_weeks or RECENT_WINDOW_WEEKS
    if not trailing_weeks:
        return pd.DataFrame()

    rows = []
    max_index = merged.index.max()
    for weeks in trailing_weeks:
        window_start = max_index - pd.Timedelta(weeks=int(weeks))
        window_df = merged.loc[merged.index >= window_start].copy()
        if len(window_df) < 500:
            continue

        bt = Backtest(
            window_df,
            strategy_cls,
            cash=cash,
            commission=commission,
            exclusive_orders=True,
            finalize_trades=True,
        )
        stats = bt.run(**params)
        row = summarize_bt_stats(variant, strategy_name, stats, params)
        row["window_weeks"] = int(weeks)
        row["window_start"] = str(window_df.index.min())
        row["window_end"] = str(window_df.index.max())
        row["window_rows"] = int(len(window_df))
        rows.append(row)

    return make_recent_window_df(rows)


def write_live_candidate_policy(
    policy_df: pd.DataFrame,
    run_id: str,
    git_commit: str,
    data_source: str,
    symbol: str,
    interval: str,
    horizon_bars: int,
    threshold: float,
    cost_sensitivity_df: pd.DataFrame = None,
    temporal_stability_df: pd.DataFrame = None,
    recent_window_df: pd.DataFrame = None,
    output_path: str = LIVE_CANDIDATE_POLICY_PATH,
) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    payload = {
        "run_id": run_id,
        "timestamp": datetime.utcnow().isoformat(),
        "git_commit": git_commit,
        "data_source": data_source,
        "symbol": symbol,
        "interval": interval,
        "horizon_bars": int(horizon_bars),
        "threshold": float(threshold),
        "execution_side": "short",
        "label_target": ACTIVE_LABEL_TARGET,
        "active_research_baseline_variant": ACTIVE_BASELINE_VARIANT,
        "active_policy_baseline_variant": ACTIVE_POLICY_BASELINE_VARIANT,
        "promotion_gate_has_recommendation": False,
        "current_live_candidate_source": "policy_baseline",
        "baseline_policy": None,
        "recommended_policy": None,
        "current_live_candidate": None,
        "promotion_evidence": None,
        "execution_cost_resilience": None,
        "temporal_stability": None,
        "recent_window_robustness": None,
    }

    if not policy_df.empty:
        baseline_rows = policy_df[policy_df["is_current_policy_baseline"]]
        recommended_rows = policy_df[policy_df["is_recommended_candidate"]]

        def serialize_policy_row(row: pd.Series) -> dict:
            return {
                "variant": str(row.get("variant", "")),
                "strategy_name": str(row.get("strategy_name", "")),
                "promotion_status": str(row.get("promotion_status", "")),
                "passes_promotion_gate": bool(row.get("passes_promotion_gate", False)),
                "is_current_policy_baseline": bool(row.get("is_current_policy_baseline", False)),
                "is_recommended_candidate": bool(row.get("is_recommended_candidate", False)),
                "params": {
                    "short_thr": float(row.get("short_thr", float("nan"))),
                    "short_entry_max_prob": float(row.get("short_entry_max_prob", float("nan"))),
                    "exit_thr": float(row.get("exit_thr", float("nan"))),
                    "min_hold_bars": int(row.get("min_hold_bars", 0)),
                    "max_hold_bars": int(row.get("max_hold_bars", -1)),
                    "use_prev_bar_signal": bool(row.get("use_prev_bar_signal", False)),
                    "block_bull_regime": bool(row.get("block_bull_regime", False)),
                    "sideways_only": bool(row.get("sideways_only", False)),
                    "require_above_ema50": bool(row.get("require_above_ema50", False)),
                    "min_price_vs_ema50": float(row.get("min_price_vs_ema50", float("-inf"))),
                    "max_vol_ratio": float(row.get("max_vol_ratio", float("inf"))),
                    "exit_on_bull_regime": bool(row.get("exit_on_bull_regime", False)),
                    "exit_price_vs_ema50": float(row.get("exit_price_vs_ema50", float("-inf"))),
                    "stop_loss_pct": float(row.get("stop_loss_pct", -1.0)),
                },
                "metrics": {
                    "return_pct": float(row.get("return_pct", float("nan"))),
                    "max_drawdown_pct": float(row.get("max_drawdown_pct", float("nan"))),
                    "sharpe": float(row.get("sharpe", float("nan"))),
                    "profit_factor": float(row.get("profit_factor", float("nan"))),
                    "trades": int(row.get("trades", 0)),
                    "trades_per_year": float(row.get("trades_per_year", float("nan"))),
                    "commissions_paid": float(row.get("commissions_paid", float("nan"))),
                    "commission_per_trade": float(row.get("commission_per_trade", float("nan"))),
                    "net_pnl_total": float(row.get("net_pnl_total", float("nan"))),
                    "net_pnl_per_trade": float(row.get("net_pnl_per_trade", float("nan"))),
                    "fee_drag_return_pct": float(row.get("fee_drag_return_pct", float("nan"))),
                    "pre_fee_return_pct_est": float(row.get("pre_fee_return_pct_est", float("nan"))),
                    "pre_fee_pnl_per_trade_est": float(row.get("pre_fee_pnl_per_trade_est", float("nan"))),
                    "avg_trade_duration_hours": float(row.get("avg_trade_duration_hours", float("nan"))),
                    "execution_quality_score": float(row.get("execution_quality_score", float("nan"))),
                },
            }

        if not baseline_rows.empty:
            baseline_payload = serialize_policy_row(baseline_rows.iloc[0])
            payload["baseline_policy"] = baseline_payload
            payload["current_live_candidate"] = baseline_payload

        if not recommended_rows.empty:
            recommended_payload = serialize_policy_row(recommended_rows.iloc[0])
            payload["promotion_gate_has_recommendation"] = True
            payload["current_live_candidate_source"] = "recommended_policy"
            payload["recommended_policy"] = recommended_payload
            payload["current_live_candidate"] = recommended_payload

            if payload["baseline_policy"] is not None:
                baseline_metrics = payload["baseline_policy"]["metrics"]
                recommended_metrics = recommended_payload["metrics"]
                payload["promotion_evidence"] = {
                    "execution_quality_score_delta": (
                        recommended_metrics["execution_quality_score"] - baseline_metrics["execution_quality_score"]
                    ),
                    "profit_factor_delta": recommended_metrics["profit_factor"] - baseline_metrics["profit_factor"],
                    "return_pct_delta": recommended_metrics["return_pct"] - baseline_metrics["return_pct"],
                    "max_drawdown_pct_delta": (
                        recommended_metrics["max_drawdown_pct"] - baseline_metrics["max_drawdown_pct"]
                    ),
                    "trades_per_year_delta": (
                        recommended_metrics["trades_per_year"] - baseline_metrics["trades_per_year"]
                    ),
                    "avg_trade_duration_hours_delta": (
                        recommended_metrics["avg_trade_duration_hours"] - baseline_metrics["avg_trade_duration_hours"]
                    ),
                }

    current_candidate = payload.get("current_live_candidate")
    current_variant = str(current_candidate.get("variant", "")) if current_candidate else ""
    if cost_sensitivity_df is not None and not cost_sensitivity_df.empty:
        candidate_cost_df = cost_sensitivity_df.copy()
        if current_variant and "variant" in candidate_cost_df.columns:
            candidate_cost_df = candidate_cost_df[candidate_cost_df["variant"] == current_variant].copy()

        if candidate_cost_df.empty:
            payload["execution_cost_resilience"] = {
                "passes": False,
                "available": False,
                "tested_variant": current_variant,
                "base_commission": None,
                "stress_window_max_multiplier": 1.5,
                "scenarios": [],
            }
        else:
            stress_rows = candidate_cost_df[candidate_cost_df["commission_multiplier"] <= 1.5].copy()
            passes_cost_resilience = bool(
                not stress_rows.empty
                and (stress_rows["return_pct"] >= 0.0).all()
                and (stress_rows["profit_factor"] >= 1.0).all()
            )
            payload["execution_cost_resilience"] = {
                "passes": passes_cost_resilience,
                "available": True,
                "tested_variant": str(candidate_cost_df.iloc[0].get("variant", "")),
                "base_commission": float(candidate_cost_df.iloc[0].get("commission", float("nan"))),
                "stress_window_max_multiplier": 1.5,
                "scenarios": candidate_cost_df[
                    [
                        "commission_multiplier",
                        "commission",
                        "return_pct",
                        "profit_factor",
                        "max_drawdown_pct",
                        "net_pnl_per_trade",
                        "pre_fee_pnl_per_trade_est",
                    ]
                ].to_dict("records"),
            }

    if temporal_stability_df is not None and not temporal_stability_df.empty:
        candidate_stability_df = temporal_stability_df.copy()
        if current_variant and "variant" in candidate_stability_df.columns:
            candidate_stability_df = candidate_stability_df[
                candidate_stability_df["variant"] == current_variant
            ].copy()

        summary = summarize_temporal_stability(candidate_stability_df)
        payload["temporal_stability"] = {
            **summary,
            "tested_variant": current_variant,
            "segments": candidate_stability_df[
                [
                    "segment_id",
                    "segment_start",
                    "segment_end",
                    "segment_rows",
                    "return_pct",
                    "profit_factor",
                    "max_drawdown_pct",
                    "trades",
                    "trades_per_year",
                    "avg_trade_duration_hours",
                ]
            ].to_dict("records") if not candidate_stability_df.empty else [],
        }

    if recent_window_df is not None and not recent_window_df.empty:
        candidate_recent_df = recent_window_df.copy()
        if current_variant and "variant" in candidate_recent_df.columns:
            candidate_recent_df = candidate_recent_df[candidate_recent_df["variant"] == current_variant].copy()
        summary = summarize_recent_windows(candidate_recent_df)
        payload["recent_window_robustness"] = {
            **summary,
            "tested_variant": current_variant,
        }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)

    write_live_strategy_manifest(payload)

def print_run_snapshot(config: dict, metrics: dict) -> None:
    auc = metrics.get("oos_auc", float("nan"))
    inv_auc = metrics.get("oos_auc_inverted", float("nan"))
    logloss = metrics.get("oos_logloss", float("nan"))
    trades = metrics.get("trades", float("nan"))
    ret = metrics.get("return_pct", float("nan"))
    dd = metrics.get("max_drawdown_pct", float("nan"))

    gap = float("nan")
    if pd.notna(auc) and pd.notna(inv_auc):
        gap = auc - inv_auc

    print("\n--- RUN SNAPSHOT ---")
    print(f"source/model   : {config.get('data_source')} / {config.get('model')}")
    print(f"market         : {config.get('symbol')} {config.get('interval')}")
    print(f"lookback_weeks : {config.get('lookback_weeks')}")
    print(f"horizon/thresh : {config.get('horizon_bars')} / {config.get('threshold')}")
    print(f"OOS AUC        : {auc:.4f}" if pd.notna(auc) else "OOS AUC        : nan")
    print(f"OOS invAUC     : {inv_auc:.4f}" if pd.notna(inv_auc) else "OOS invAUC     : nan")
    print(f"AUC gap        : {gap:.4f}" if pd.notna(gap) else "AUC gap        : nan")
    print(f"OOS LogLoss    : {logloss:.6f}" if pd.notna(logloss) else "OOS LogLoss    : nan")
    print(f"Trades         : {int(trades)}" if pd.notna(trades) else "Trades         : nan")
    print(f"Return %       : {ret:.2f}" if pd.notna(ret) else "Return %       : nan")
    print(f"Max DD %       : {dd:.2f}" if pd.notna(dd) else "Max DD %       : nan")
    print("--------------------\n")

def summarize_bt_stats(name: str, strategy_name: str, stats, params=None) -> dict:
    params = params or {}
    trades = int(stats["# Trades"])
    return_pct = float(stats["Return [%]"])
    equity_final = float(stats["Equity Final [$]"])
    commissions_paid = float(stats["Commissions [$]"])
    avg_trade_duration_hours = float("nan")
    trades_per_year = float("nan")
    start_equity = float("nan")
    net_pnl_total = float("nan")
    net_pnl_per_trade = float("nan")
    pre_fee_return_pct_est = float("nan")
    fee_drag_return_pct = float("nan")
    pre_fee_pnl_per_trade_est = float("nan")

    try:
        avg_trade_duration = pd.to_timedelta(stats["Avg. Trade Duration"])
        avg_trade_duration_hours = float(avg_trade_duration / pd.Timedelta(hours=1))
    except Exception:
        avg_trade_duration_hours = float("nan")

    try:
        duration = pd.to_timedelta(stats["Duration"])
        duration_years = float(duration / pd.Timedelta(days=365.25))
        if duration_years > 0:
            trades_per_year = trades / duration_years
    except Exception:
        trades_per_year = float("nan")

    if return_pct > -100:
        start_equity = equity_final / (1.0 + return_pct / 100.0)
    if pd.notna(start_equity):
        net_pnl_total = equity_final - start_equity
        fee_drag_return_pct = commissions_paid / start_equity * 100.0 if start_equity != 0 else float("nan")
        pre_fee_return_pct_est = return_pct + fee_drag_return_pct
    if trades > 0 and pd.notna(net_pnl_total):
        net_pnl_per_trade = net_pnl_total / trades
        pre_fee_pnl_per_trade_est = net_pnl_per_trade + (commissions_paid / trades)

    return {
        "variant": name,
        "strategy_name": strategy_name,
        "return_pct": return_pct,
        "max_drawdown_pct": float(stats["Max. Drawdown [%]"]),
        "sharpe": float(stats["Sharpe Ratio"]),
        "profit_factor": float(stats["Profit Factor"]),
        "trades": trades,
        "exposure_pct": float(stats["Exposure Time [%]"]),
        "buy_hold_return_pct": float(stats["Buy & Hold Return [%]"]),
        "commissions_paid": commissions_paid,
        "commission_per_trade": commissions_paid / trades if trades > 0 else float("nan"),
        "net_pnl_total": net_pnl_total,
        "net_pnl_per_trade": net_pnl_per_trade,
        "fee_drag_return_pct": fee_drag_return_pct,
        "pre_fee_return_pct_est": pre_fee_return_pct_est,
        "pre_fee_pnl_per_trade_est": pre_fee_pnl_per_trade_est,
        "avg_trade_duration_hours": avg_trade_duration_hours,
        "trades_per_year": trades_per_year,
        "short_thr": float(params.get("short_thr", float("nan"))),
        "short_entry_max_prob": float(params.get("short_entry_max_prob", float("nan"))),
        "exit_thr": float(params.get("exit_thr", float("nan"))),
        "min_hold_bars": int(params.get("min_hold_bars", 0)),
        "max_hold_bars": int(params.get("max_hold_bars", -1)),
        "use_prev_bar_signal": bool(params.get("use_prev_bar_signal", True)),
        "block_bull_regime": bool(params.get("block_bull_regime", False)),
        "sideways_only": bool(params.get("sideways_only", False)),
        "require_above_ema50": bool(params.get("require_above_ema50", False)),
        "min_price_vs_ema50": float(params.get("min_price_vs_ema50", float("-inf"))),
        "max_vol_ratio": float(params.get("max_vol_ratio", float("inf"))),
        "exit_on_bull_regime": bool(params.get("exit_on_bull_regime", False)),
        "exit_price_vs_ema50": float(params.get("exit_price_vs_ema50", float("-inf"))),
        "stop_loss_pct": float(params.get("stop_loss_pct", -1.0)),
    }

def print_strategy_ablation_summary(rows: list) -> None:
    print("\n=== STRATEGY ABLATION SUMMARY ===")
    if not rows:
        print("No ablation rows.")
        print("================================\n")
        return

    for r in rows:
        print(
            f"{r['variant']:<28} | "
            f"strategy={r['strategy_name']:<20} | "
            f"ret={r['return_pct']:>8.2f}% | "
            f"dd={r['max_drawdown_pct']:>8.2f}% | "
            f"sharpe={r['sharpe']:>7.3f} | "
            f"pf={r['profit_factor']:>6.3f} | "
            f"trades={r['trades']:>4d} | "
            f"exposure={r['exposure_pct']:>7.2f}% | "
            f"comm/trade=${r['commission_per_trade']:>7.2f} | "
            f"avg_hold_h={r['avg_trade_duration_hours']:>6.1f}"
        )
    print("================================\n")


def print_execution_drag_summary(rows: list) -> None:
    print("\n=== EXECUTION DRAG SUMMARY ===")
    if not rows:
        print("No execution rows.")
        print("==============================\n")
        return

    for r in rows:
        print(
            f"{r['variant']:<28} | "
            f"trades/yr={r['trades_per_year']:>7.1f} | "
            f"commissions=${r['commissions_paid']:>10.2f} | "
            f"comm/trade=${r['commission_per_trade']:>7.2f} | "
            f"avg_hold_h={r['avg_trade_duration_hours']:>6.1f}"
        )
    print("==============================\n")


def print_trade_economics_summary(rows: list) -> None:
    print("\n=== TRADE ECONOMICS SUMMARY ===")
    if not rows:
        print("No economics rows.")
        print("================================\n")
        return

    ranked = sorted(rows, key=lambda r: (r.get("return_pct", float("-inf"))), reverse=True)
    for r in ranked:
        print(
            f"{r['variant']:<32} | "
            f"net/trade=${r['net_pnl_per_trade']:>8.2f} | "
            f"pre_fee/trade=${r['pre_fee_pnl_per_trade_est']:>8.2f} | "
            f"fee_drag={r['fee_drag_return_pct']:>7.2f}% | "
            f"pre_fee_ret={r['pre_fee_return_pct_est']:>7.2f}% | "
            f"net_ret={r['return_pct']:>7.2f}%"
        )
    print("================================\n")


def build_execution_policy_runs(policy_run_set: str = "full") -> list:
    block_bull_base = {
        "short_thr": 0.48,
        "exit_thr": 0.50,
        "use_prev_bar_signal": True,
        "block_bull_regime": True,
        "sideways_only": False,
    }
    sideways_only_base = {
        "short_thr": 0.48,
        "exit_thr": 0.50,
        "use_prev_bar_signal": True,
        "block_bull_regime": False,
        "sideways_only": True,
        "require_above_ema50": False,
    }
    sideways_above_ema50_base = {
        **sideways_only_base,
        "require_above_ema50": True,
    }
    sideways_pv_floor_base = {
        **sideways_only_base,
        "require_above_ema50": False,
    }

    policy_specs = [
        {"name": "policy_block_bull_hold_0_cap_0.62", "base": block_bull_base, "min_hold_bars": 0, "short_entry_max_prob": 0.62},
        {"name": "policy_block_bull_hold_1_cap_0.62", "base": block_bull_base, "min_hold_bars": 1, "short_entry_max_prob": 0.62},
        {"name": "policy_block_bull_hold_3_cap_0.62", "base": block_bull_base, "min_hold_bars": 3, "short_entry_max_prob": 0.62},
        {"name": "policy_block_bull_hold_6_cap_0.62", "base": block_bull_base, "min_hold_bars": 6, "short_entry_max_prob": 0.62},
        {"name": "policy_block_bull_hold_0_cap_0.58", "base": block_bull_base, "min_hold_bars": 0, "short_entry_max_prob": 0.58},
        {"name": "policy_block_bull_hold_0_cap_0.66", "base": block_bull_base, "min_hold_bars": 0, "short_entry_max_prob": 0.66},
        {"name": "policy_block_bull_hold_8_band_0.50_0.70", "base": {**block_bull_base, "short_thr": 0.50}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_block_bull_hold_9_band_0.50_0.70", "base": {**block_bull_base, "short_thr": 0.50}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_block_bull_hold_10_band_0.50_0.70", "base": {**block_bull_base, "short_thr": 0.50}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_block_bull_hold_10_band_0.50_0.72", "base": {**block_bull_base, "short_thr": 0.50}, "min_hold_bars": 10, "short_entry_max_prob": 0.72},
        {"name": "policy_block_bull_above_ema50_hold_8_band_0.49_0.70", "base": {**block_bull_base, "short_thr": 0.49, "require_above_ema50": True}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_block_bull_above_ema50_hold_9_band_0.49_0.70", "base": {**block_bull_base, "short_thr": 0.49, "require_above_ema50": True}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_block_bull_above_ema50_hold_10_band_0.50_0.70", "base": {**block_bull_base, "short_thr": 0.50, "require_above_ema50": True}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_block_bull_pvfloor_0p0025_hold_9_band_0.49_0.70", "base": {**block_bull_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0025}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_block_bull_pvfloor_0p0052_hold_9_band_0.49_0.70", "base": {**block_bull_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0052}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_block_bull_pvfloor_0p0067_hold_9_band_0.49_0.70", "base": {**block_bull_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0067}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_0_cap_0.62", "base": sideways_only_base, "min_hold_bars": 0, "short_entry_max_prob": 0.62},
        {"name": "policy_sideways_only_hold_3_cap_0.62", "base": sideways_only_base, "min_hold_bars": 3, "short_entry_max_prob": 0.62},
        {"name": "policy_sideways_only_hold_6_cap_0.62", "base": sideways_only_base, "min_hold_bars": 6, "short_entry_max_prob": 0.62},
        {"name": "policy_sideways_only_hold_3_band_0.52_0.70", "base": {**sideways_only_base, "short_thr": 0.52}, "min_hold_bars": 3, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_3_band_0.55_0.75", "base": {**sideways_only_base, "short_thr": 0.55}, "min_hold_bars": 3, "short_entry_max_prob": 0.75},
        {"name": "policy_sideways_only_hold_6_band_0.55_0.75", "base": {**sideways_only_base, "short_thr": 0.55}, "min_hold_bars": 6, "short_entry_max_prob": 0.75},
        {"name": "policy_sideways_only_hold_3_band_0.50_0.68", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 3, "short_entry_max_prob": 0.68},
        {"name": "policy_sideways_only_hold_3_band_0.50_0.70", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 3, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_3_band_0.50_0.72", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 3, "short_entry_max_prob": 0.72},
        {"name": "policy_sideways_only_hold_3_band_0.51_0.70", "base": {**sideways_only_base, "short_thr": 0.51}, "min_hold_bars": 3, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_3_band_0.52_0.68", "base": {**sideways_only_base, "short_thr": 0.52}, "min_hold_bars": 3, "short_entry_max_prob": 0.68},
        {"name": "policy_sideways_only_hold_3_band_0.52_0.72", "base": {**sideways_only_base, "short_thr": 0.52}, "min_hold_bars": 3, "short_entry_max_prob": 0.72},
        {"name": "policy_sideways_only_hold_6_band_0.50_0.70", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 6, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_7_band_0.50_0.70", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 7, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_7_band_0.50_0.72", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 7, "short_entry_max_prob": 0.72},
        {"name": "policy_sideways_only_hold_6_band_0.52_0.70", "base": {**sideways_only_base, "short_thr": 0.52}, "min_hold_bars": 6, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_6_band_0.49_0.70", "base": {**sideways_only_base, "short_thr": 0.49}, "min_hold_bars": 6, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_6_band_0.50_0.68", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 6, "short_entry_max_prob": 0.68},
        {"name": "policy_sideways_only_hold_6_band_0.50_0.69", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 6, "short_entry_max_prob": 0.69},
        {"name": "policy_sideways_only_hold_6_band_0.51_0.68", "base": {**sideways_only_base, "short_thr": 0.51}, "min_hold_bars": 6, "short_entry_max_prob": 0.68},
        {"name": "policy_sideways_only_hold_6_band_0.51_0.70", "base": {**sideways_only_base, "short_thr": 0.51}, "min_hold_bars": 6, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_8_band_0.50_0.70", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_8_band_0.50_0.72", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 8, "short_entry_max_prob": 0.72},
        {"name": "policy_sideways_only_hold_8_band_0.51_0.70", "base": {**sideways_only_base, "short_thr": 0.51}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_8_band_0.52_0.70", "base": {**sideways_only_base, "short_thr": 0.52}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_9_band_0.50_0.70", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_9_band_0.50_0.72", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 9, "short_entry_max_prob": 0.72},
        {"name": "policy_sideways_only_hold_9_band_0.50_0.70_maxhold_16", "base": {**sideways_only_base, "short_thr": 0.50, "max_hold_bars": 16}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_9_band_0.50_0.70_maxhold_18", "base": {**sideways_only_base, "short_thr": 0.50, "max_hold_bars": 18}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_9_band_0.50_0.70_exitbull", "base": {**sideways_only_base, "short_thr": 0.50, "exit_on_bull_regime": True}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_9_band_0.50_0.70_exitp2ema_0p0000", "base": {**sideways_only_base, "short_thr": 0.50, "exit_price_vs_ema50": 0.0}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_9_band_0.50_0.70_exitbull_p2ema_0p0000", "base": {**sideways_only_base, "short_thr": 0.50, "exit_on_bull_regime": True, "exit_price_vs_ema50": 0.0}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_9_band_0.50_0.70_stoploss_5p5", "base": {**sideways_only_base, "short_thr": 0.50, "stop_loss_pct": 5.5}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_9_band_0.50_0.70_stoploss_6p0", "base": {**sideways_only_base, "short_thr": 0.50, "stop_loss_pct": 6.0}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_9_band_0.49_0.70", "base": {**sideways_only_base, "short_thr": 0.49}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_9_band_0.51_0.70", "base": {**sideways_only_base, "short_thr": 0.51}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_9_band_0.52_0.70", "base": {**sideways_only_base, "short_thr": 0.52}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_10_band_0.50_0.70", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_10_band_0.50_0.72", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 10, "short_entry_max_prob": 0.72},
        {"name": "policy_sideways_only_hold_10_band_0.50_0.70_maxhold_14", "base": {**sideways_only_base, "short_thr": 0.50, "max_hold_bars": 14}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_10_band_0.50_0.70_maxhold_16", "base": {**sideways_only_base, "short_thr": 0.50, "max_hold_bars": 16}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_10_band_0.50_0.70_maxhold_18", "base": {**sideways_only_base, "short_thr": 0.50, "max_hold_bars": 18}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_10_band_0.50_0.70_exitbull", "base": {**sideways_only_base, "short_thr": 0.50, "exit_on_bull_regime": True}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_10_band_0.50_0.70_exitp2ema_0p0000", "base": {**sideways_only_base, "short_thr": 0.50, "exit_price_vs_ema50": 0.0}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_10_band_0.50_0.70_exitbull_p2ema_0p0000", "base": {**sideways_only_base, "short_thr": 0.50, "exit_on_bull_regime": True, "exit_price_vs_ema50": 0.0}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_10_band_0.50_0.70_stoploss_5p5", "base": {**sideways_only_base, "short_thr": 0.50, "stop_loss_pct": 5.5}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_10_band_0.50_0.70_stoploss_6p0", "base": {**sideways_only_base, "short_thr": 0.50, "stop_loss_pct": 6.0}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_10_band_0.49_0.70", "base": {**sideways_only_base, "short_thr": 0.49}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_10_band_0.51_0.70", "base": {**sideways_only_base, "short_thr": 0.51}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_10_band_0.52_0.70", "base": {**sideways_only_base, "short_thr": 0.52}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_11_band_0.50_0.70", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 11, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_11_band_0.50_0.72", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 11, "short_entry_max_prob": 0.72},
        {"name": "policy_sideways_only_hold_11_band_0.49_0.70", "base": {**sideways_only_base, "short_thr": 0.49}, "min_hold_bars": 11, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_12_band_0.50_0.70", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 12, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_only_hold_12_band_0.50_0.72", "base": {**sideways_only_base, "short_thr": 0.50}, "min_hold_bars": 12, "short_entry_max_prob": 0.72},
        {"name": "policy_sideways_only_hold_12_band_0.49_0.70", "base": {**sideways_only_base, "short_thr": 0.49}, "min_hold_bars": 12, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_hold_6_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49}, "min_hold_bars": 6, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_1p00_hold_6_band_0.49_0.70_exitbull", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 1.00, "exit_on_bull_regime": True}, "min_hold_bars": 6, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_pvfloor_0p0025_vrmax_1p00_hold_6_band_0.49_0.70_exitbull", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0025, "max_vol_ratio": 1.00, "exit_on_bull_regime": True}, "min_hold_bars": 6, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_hold_6_band_0.50_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.50}, "min_hold_bars": 6, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_hold_8_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_0p90_hold_8_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 0.90}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_0p95_hold_8_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 0.95}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_1p00_hold_8_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 1.00}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_1p05_hold_8_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 1.05}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_1p05_hold_8_band_0.49_0.70_exitbull", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 1.05, "exit_on_bull_regime": True}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_hold_8_band_0.50_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.50}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_hold_9_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_0p90_hold_9_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 0.90}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_0p95_hold_9_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 0.95}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_1p00_hold_9_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 1.00}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_1p05_hold_9_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 1.05}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_1p05_hold_9_band_0.49_0.70_exitbull", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 1.05, "exit_on_bull_regime": True}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_hold_9_band_0.50_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.50}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_hold_10_band_0.50_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.50}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_0p95_hold_10_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 0.95}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_1p00_hold_10_band_0.49_0.70", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 1.00}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_hold_10_band_0.50_0.70_maxhold_16", "base": {**sideways_above_ema50_base, "short_thr": 0.50, "max_hold_bars": 16}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_1p05_hold_6_band_0.49_0.70_exitbull", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 1.05, "exit_on_bull_regime": True}, "min_hold_bars": 6, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_1p05_hold_7_band_0.49_0.70_exitbull", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 1.05, "exit_on_bull_regime": True}, "min_hold_bars": 7, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_vrmax_1p00_hold_7_band_0.49_0.70_exitbull", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "max_vol_ratio": 1.00, "exit_on_bull_regime": True}, "min_hold_bars": 7, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_pvfloor_0p0025_vrmax_1p00_hold_7_band_0.49_0.70_exitbull", "base": {**sideways_above_ema50_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0025, "max_vol_ratio": 1.00, "exit_on_bull_regime": True}, "min_hold_bars": 7, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_hold_9_band_0.50_0.70_exitp2ema_0p0000", "base": {**sideways_above_ema50_base, "short_thr": 0.50, "exit_price_vs_ema50": 0.0}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_above_ema50_hold_10_band_0.50_0.70_exitp2ema_0p0000", "base": {**sideways_above_ema50_base, "short_thr": 0.50, "exit_price_vs_ema50": 0.0}, "min_hold_bars": 10, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_pvfloor_0p0025_hold_8_band_0.49_0.70", "base": {**sideways_pv_floor_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0025}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_pvfloor_0p0025_hold_9_band_0.49_0.70", "base": {**sideways_pv_floor_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0025}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_pvfloor_0p0052_hold_8_band_0.49_0.70", "base": {**sideways_pv_floor_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0052}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_pvfloor_0p0052_hold_9_band_0.49_0.70", "base": {**sideways_pv_floor_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0052}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_pvfloor_0p0067_hold_8_band_0.49_0.70", "base": {**sideways_pv_floor_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0067}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_pvfloor_0p0067_hold_9_band_0.49_0.70", "base": {**sideways_pv_floor_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0067}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_pvfloor_0p0084_hold_8_band_0.49_0.70", "base": {**sideways_pv_floor_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0084}, "min_hold_bars": 8, "short_entry_max_prob": 0.70},
        {"name": "policy_sideways_pvfloor_0p0084_hold_9_band_0.49_0.70", "base": {**sideways_pv_floor_base, "short_thr": 0.49, "min_price_vs_ema50": 0.0084}, "min_hold_bars": 9, "short_entry_max_prob": 0.70},
    ]

    runs = [
        {
            "name": spec["name"],
            "strategy_cls": MLSignalStrategyShort,
            "strategy_name": "MLSignalStrategyShort",
            "params": {
                **spec["base"],
                "min_hold_bars": spec["min_hold_bars"],
                "short_entry_max_prob": spec["short_entry_max_prob"],
            },
        }
        for spec in policy_specs
    ]

    if policy_run_set == "full":
        return runs

    if policy_run_set == "focused":
        focused_names = {
            ACTIVE_POLICY_BASELINE_VARIANT,
            "policy_block_bull_hold_8_band_0.50_0.70",
            "policy_block_bull_hold_9_band_0.50_0.70",
            "policy_block_bull_hold_10_band_0.50_0.70",
            "policy_block_bull_hold_10_band_0.50_0.72",
            "policy_block_bull_above_ema50_hold_8_band_0.49_0.70",
            "policy_block_bull_above_ema50_hold_9_band_0.49_0.70",
            "policy_block_bull_above_ema50_hold_10_band_0.50_0.70",
            "policy_block_bull_pvfloor_0p0025_hold_9_band_0.49_0.70",
            "policy_block_bull_pvfloor_0p0052_hold_9_band_0.49_0.70",
            "policy_block_bull_pvfloor_0p0067_hold_9_band_0.49_0.70",
            "policy_sideways_only_hold_6_band_0.49_0.70",
            "policy_sideways_only_hold_6_band_0.50_0.70",
            "policy_sideways_only_hold_7_band_0.50_0.70",
            "policy_sideways_only_hold_7_band_0.50_0.72",
            "policy_sideways_only_hold_8_band_0.50_0.70",
            "policy_sideways_only_hold_8_band_0.50_0.72",
            "policy_sideways_only_hold_9_band_0.49_0.70",
            "policy_sideways_only_hold_9_band_0.50_0.70",
            "policy_sideways_only_hold_9_band_0.50_0.72",
            "policy_sideways_only_hold_9_band_0.50_0.70_maxhold_16",
            "policy_sideways_only_hold_9_band_0.50_0.70_maxhold_18",
            "policy_sideways_only_hold_9_band_0.50_0.70_exitbull",
            "policy_sideways_only_hold_9_band_0.50_0.70_exitp2ema_0p0000",
            "policy_sideways_only_hold_9_band_0.50_0.70_exitbull_p2ema_0p0000",
            "policy_sideways_only_hold_9_band_0.50_0.70_stoploss_5p5",
            "policy_sideways_only_hold_9_band_0.50_0.70_stoploss_6p0",
            "policy_sideways_only_hold_9_band_0.52_0.70",
            "policy_sideways_only_hold_10_band_0.49_0.70",
            "policy_sideways_only_hold_10_band_0.50_0.70",
            "policy_sideways_only_hold_10_band_0.50_0.72",
            "policy_sideways_only_hold_10_band_0.50_0.70_maxhold_14",
            "policy_sideways_only_hold_10_band_0.50_0.70_maxhold_16",
            "policy_sideways_only_hold_10_band_0.50_0.70_maxhold_18",
            "policy_sideways_only_hold_10_band_0.50_0.70_exitbull",
            "policy_sideways_only_hold_10_band_0.50_0.70_exitp2ema_0p0000",
            "policy_sideways_only_hold_10_band_0.50_0.70_exitbull_p2ema_0p0000",
            "policy_sideways_only_hold_10_band_0.50_0.70_stoploss_5p5",
            "policy_sideways_only_hold_10_band_0.50_0.70_stoploss_6p0",
            "policy_sideways_only_hold_11_band_0.49_0.70",
            "policy_sideways_only_hold_11_band_0.50_0.70",
            "policy_sideways_only_hold_11_band_0.50_0.72",
            "policy_sideways_only_hold_12_band_0.49_0.70",
            "policy_sideways_only_hold_12_band_0.50_0.70",
            "policy_sideways_only_hold_12_band_0.50_0.72",
            "policy_sideways_above_ema50_hold_8_band_0.49_0.70",
            "policy_sideways_above_ema50_vrmax_1p00_hold_6_band_0.49_0.70_exitbull",
            "policy_sideways_above_ema50_pvfloor_0p0025_vrmax_1p00_hold_6_band_0.49_0.70_exitbull",
            "policy_sideways_above_ema50_vrmax_0p90_hold_8_band_0.49_0.70",
            "policy_sideways_above_ema50_vrmax_0p95_hold_8_band_0.49_0.70",
            "policy_sideways_above_ema50_vrmax_1p00_hold_8_band_0.49_0.70",
            "policy_sideways_above_ema50_vrmax_1p05_hold_8_band_0.49_0.70",
            "policy_sideways_above_ema50_vrmax_1p05_hold_8_band_0.49_0.70_exitbull",
            "policy_sideways_above_ema50_hold_9_band_0.49_0.70",
            "policy_sideways_above_ema50_vrmax_0p90_hold_9_band_0.49_0.70",
            "policy_sideways_above_ema50_vrmax_0p95_hold_9_band_0.49_0.70",
            "policy_sideways_above_ema50_vrmax_1p00_hold_9_band_0.49_0.70",
            "policy_sideways_above_ema50_vrmax_1p05_hold_9_band_0.49_0.70",
            "policy_sideways_above_ema50_vrmax_1p05_hold_9_band_0.49_0.70_exitbull",
            "policy_sideways_above_ema50_hold_9_band_0.50_0.70",
            "policy_sideways_above_ema50_hold_10_band_0.50_0.70",
            "policy_sideways_above_ema50_vrmax_0p95_hold_10_band_0.49_0.70",
            "policy_sideways_above_ema50_vrmax_1p00_hold_10_band_0.49_0.70",
            "policy_sideways_above_ema50_hold_10_band_0.50_0.70_maxhold_16",
            "policy_sideways_above_ema50_vrmax_1p05_hold_6_band_0.49_0.70_exitbull",
            "policy_sideways_above_ema50_vrmax_1p05_hold_7_band_0.49_0.70_exitbull",
            "policy_sideways_above_ema50_vrmax_1p00_hold_7_band_0.49_0.70_exitbull",
            "policy_sideways_above_ema50_pvfloor_0p0025_vrmax_1p00_hold_7_band_0.49_0.70_exitbull",
            "policy_sideways_above_ema50_hold_9_band_0.50_0.70_exitp2ema_0p0000",
            "policy_sideways_above_ema50_hold_10_band_0.50_0.70_exitp2ema_0p0000",
            "policy_sideways_pvfloor_0p0025_hold_9_band_0.49_0.70",
            "policy_sideways_pvfloor_0p0052_hold_9_band_0.49_0.70",
            "policy_sideways_pvfloor_0p0067_hold_9_band_0.49_0.70",
            "policy_sideways_pvfloor_0p0084_hold_9_band_0.49_0.70",
        }
        return [run for run in runs if run["name"] in focused_names]

    raise ValueError(
        f"Unsupported policy_run_set={policy_run_set}. "
        f"Expected one of: ['full', 'focused']"
    )

def make_sideways_probability_buckets(
    merged: pd.DataFrame,
    n_buckets: int = 10,
) -> pd.DataFrame:
    proba_col = None
    for c in merged.columns:
        if str(c).startswith("proba_"):
            proba_col = c
            break

    if proba_col is None:
        raise ValueError("No probability column found for sideways probability buckets")

    required = ["market_regime", "y", "Close", proba_col]
    missing = [c for c in required if c not in merged.columns]
    if missing:
        raise ValueError(f"Missing columns for sideways probability buckets: {missing}")

    x = merged.loc[merged["market_regime"] == "sideways", ["y", "Close", proba_col]].copy()
    x = x.dropna().copy()

    if x.empty:
        return pd.DataFrame()

    # realized forward return aligned with current label horizon
    x["fwd_ret"] = x["Close"].shift(-1) / x["Close"] - 1.0

    # rank probabilities into quantile buckets
    x["bucket"] = pd.qcut(
        x[proba_col],
        q=n_buckets,
        labels=False,
        duplicates="drop",
    )

    out = (
        x.groupby("bucket")
        .agg(
            n=("y", "size"),
            avg_proba=(proba_col, "mean"),
            pos_rate=("y", "mean"),
            mean_1bar_ret=("fwd_ret", "mean"),
        )
        .reset_index()
        .sort_values("bucket")
    )

    out["bucket"] = out["bucket"].astype(int)
    return out


def print_sideways_probability_buckets(bucket_df: pd.DataFrame) -> None:
    print("\n=== SIDEWAYS PROBABILITY BUCKETS ===")
    if bucket_df.empty:
        print("No sideways bucket rows.")
        print("===================================\n")
        return

    for _, row in bucket_df.iterrows():
        print(
            f"bucket={int(row['bucket']):>2d} | "
            f"n={int(row['n']):>5d} | "
            f"avg_proba={row['avg_proba']:.4f} | "
            f"pos_rate={row['pos_rate']:.4f} | "
            f"mean_1bar_ret={row['mean_1bar_ret']:.6f}"
        )
    print("===================================\n")       

def summarize_fold_diags(fold_diags: list) -> dict:
    if not fold_diags:
        return {
            "fold_count": 0,
            "fold_auc_mean": float("nan"),
            "fold_auc_median": float("nan"),
            "fold_auc_std": float("nan"),
            "fold_auc_min": float("nan"),
            "fold_auc_max": float("nan"),
            "fold_auc_gt_0_5": 0,
            "fold_auc_lt_0_5": 0,
            "fold_auc_lt_0_45": 0,
            "fold_invauc_mean": float("nan"),
            "fold_invauc_median": float("nan"),
            "fold_invauc_std": float("nan"),
            "fold_invauc_min": float("nan"),
            "fold_invauc_max": float("nan"),
            "fold_logloss_mean": float("nan"),
            "fold_logloss_median": float("nan"),
        }

    x = pd.DataFrame(fold_diags).copy()
    x["auc"] = pd.to_numeric(x["auc"], errors="coerce")
    x["auc_inverted"] = pd.to_numeric(x["auc_inverted"], errors="coerce")
    x["logloss"] = pd.to_numeric(x["logloss"], errors="coerce")

    return {
        "fold_count": int(len(x)),
        "fold_auc_mean": float(x["auc"].mean()),
        "fold_auc_median": float(x["auc"].median()),
        "fold_auc_std": float(x["auc"].std()),
        "fold_auc_min": float(x["auc"].min()),
        "fold_auc_max": float(x["auc"].max()),
        "fold_auc_gt_0_5": int((x["auc"] > 0.5).sum()),
        "fold_auc_lt_0_5": int((x["auc"] < 0.5).sum()),
        "fold_auc_lt_0_45": int((x["auc"] < 0.45).sum()),
        "fold_invauc_mean": float(x["auc_inverted"].mean()),
        "fold_invauc_median": float(x["auc_inverted"].median()),
        "fold_invauc_std": float(x["auc_inverted"].std()),
        "fold_invauc_min": float(x["auc_inverted"].min()),
        "fold_invauc_max": float(x["auc_inverted"].max()),
        "fold_logloss_mean": float(x["logloss"].mean()),
        "fold_logloss_median": float(x["logloss"].median()),
    }
def print_fold_summary(fold_summary: dict) -> None:
    print("\n=== FOLD STABILITY SUMMARY ===")
    print(f"Folds           : {fold_summary.get('fold_count')}")
    print(f"AUC mean        : {fold_summary.get('fold_auc_mean', float('nan')):.4f}")
    print(f"AUC median      : {fold_summary.get('fold_auc_median', float('nan')):.4f}")
    print(f"AUC std         : {fold_summary.get('fold_auc_std', float('nan')):.4f}")
    print(f"AUC min/max     : {fold_summary.get('fold_auc_min', float('nan')):.4f} / {fold_summary.get('fold_auc_max', float('nan')):.4f}")
    print(f"AUC > 0.5       : {fold_summary.get('fold_auc_gt_0_5')}")
    print(f"AUC < 0.5       : {fold_summary.get('fold_auc_lt_0_5')}")
    print(f"AUC < 0.45      : {fold_summary.get('fold_auc_lt_0_45')}")
    print(f"invAUC mean     : {fold_summary.get('fold_invauc_mean', float('nan')):.4f}")
    print(f"invAUC median   : {fold_summary.get('fold_invauc_median', float('nan')):.4f}")
    print(f"invAUC std      : {fold_summary.get('fold_invauc_std', float('nan')):.4f}")
    print(f"LogLoss mean    : {fold_summary.get('fold_logloss_mean', float('nan')):.6f}")
    print(f"LogLoss median  : {fold_summary.get('fold_logloss_median', float('nan')):.6f}")
    print("==============================\n")

def interval_to_pandas_freq(interval: str) -> str:
    unit = interval[-1]
    value = int(interval[:-1])

    if unit == "m":
        return f"{value}min"
    if unit == "h":
        return f"{value}h"
    if unit == "d":
        return f"{value}D"

    raise ValueError(f"Unsupported interval for timestamp validation: {interval}")


def validate_time_index(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    if df.empty:
        return df

    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Expected DatetimeIndex on loaded OHLCV data.")

    if not df.index.is_monotonic_increasing:
        print("Index not sorted -> sorting by timestamp")
        df = df.sort_index(kind="stable")

    duplicate_mask = df.index.duplicated(keep=False)
    duplicate_count = int(duplicate_mask.sum())
    if duplicate_count > 0:
        dupes = df.index[duplicate_mask]
        sample_dupes = list(dict.fromkeys(str(ts) for ts in dupes[:10]))
        raise ValueError(
            f"Duplicate timestamps detected: {duplicate_count} rows across "
            f"{df.index.nunique()} unique timestamps. Sample: {sample_dupes}"
        )

    expected_freq = interval_to_pandas_freq(interval)
    expected_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq=expected_freq)
    missing_index = expected_index.difference(df.index)
    missing_count = int(len(missing_index))

    if missing_count > 0:
        sample_missing = [str(ts) for ts in missing_index[:10]]
        raise ValueError(
            f"Missing timestamps detected: {missing_count}. Sample: {sample_missing}"
        )

    print(
        f"Timestamp integrity OK -> rows={len(df)}, duplicates=0, missing=0, "
        f"range=({df.index.min()} -> {df.index.max()}), freq={expected_freq}"
    )
    return df


def load_dataset(data_source: str, symbol: str, interval: str, lookback_weeks: int) -> pd.DataFrame:
    if data_source == "hyperliquid":
        return load_or_fetch_hyperliquid(symbol, interval, lookback_weeks)

    if data_source == "binance_futures":
        return load_or_fetch_binance_futures(symbol, interval, lookback_weeks)

    raise ValueError(
        f"Unsupported data_source={data_source}. "
        f"Expected one of: ['hyperliquid', 'binance_futures']"
    )


def log_experiment(config: dict, metrics: dict, log_path: str = "experiments/experiment_log.csv") -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    fieldnames = [
        "run_id",
        "timestamp",
        "git_commit",
        "data_source",
        "symbol",
        "interval",
        "lookback_weeks",
        "model",
        "commission",
        "horizon_bars",
        "threshold",
        "train_size",
        "test_size",
        "step_size",
        "purge_size",
        "embargo_size",
        "calibrate",
        "calibrator_method",
        "calibrator_val_frac",
        "selected_variant",
        "selected_strategy_name",
        "execution_side",
        "label_target",
        "latest_model_path",
        "strategy_short_entry_min_prob",
        "strategy_short_entry_max_prob",
        "strategy_exit_prob",
        "strategy_min_hold_bars",
        "strategy_max_hold_bars",
        "strategy_min_price_vs_ema50",
        "strategy_max_vol_ratio",
        "strategy_exit_on_bull_regime",
        "strategy_exit_price_vs_ema50",
        "strategy_stop_loss_pct",
        "strategy_use_prev_bar_signal",
        "rows_backtest",
        "oos_auc",
        "oos_auc_inverted",
        "oos_logloss",
        "fold_count",
        "fold_auc_mean",
        "fold_auc_median",
        "fold_auc_std",
        "fold_auc_min",
        "fold_auc_max",
        "fold_auc_gt_0_5",
        "fold_auc_lt_0_5",
        "fold_auc_lt_0_45",
        "fold_invauc_mean",
        "fold_invauc_median",
        "fold_invauc_std",
        "fold_invauc_min",
        "fold_invauc_max",
        "fold_logloss_mean",
        "fold_logloss_median",
        "buy_hold_return_pct",
        "return_over_bh",
        "score_ret_dd",
        "regime_tag",
        "return_pct",
        "max_drawdown_pct",
        "sharpe",
        "profit_factor",
        "trades",
        "exposure_pct",
        "commissions_paid",
        "equity_final",
        "bull_auc",
        "bear_auc",
        "sideways_auc",
        "bull_n",
        "bear_n",
        "sideways_n",
        "ablation_no_gate_return_pct",
        "ablation_no_gate_dd_pct",
        "ablation_no_gate_sharpe",
        "ablation_no_gate_pf",
        "ablation_no_gate_trades",
        "ablation_no_gate_exposure_pct",

        "ablation_block_bull_return_pct",
        "ablation_block_bull_dd_pct",
        "ablation_block_bull_sharpe",
        "ablation_block_bull_pf",
        "ablation_block_bull_trades",
        "ablation_block_bull_exposure_pct",

        "ablation_sideways_only_return_pct",
        "ablation_sideways_only_dd_pct",
        "ablation_sideways_only_sharpe",
        "ablation_sideways_only_pf",
        "ablation_sideways_only_trades",
        "ablation_sideways_only_exposure_pct",
        
    ]

    row = {k: "" for k in fieldnames}
    row.update({
        "timestamp": datetime.utcnow().isoformat(),
        **config,
        **metrics,
    })

    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        try:
            existing = pd.read_csv(log_path)
            effective_fieldnames = list(existing.columns)
            for col in fieldnames:
                if col not in effective_fieldnames:
                    effective_fieldnames.append(col)

            if list(existing.columns) != effective_fieldnames:
                print("Experiment log schema update -> preserving history and adding new columns")
                existing = existing.reindex(columns=effective_fieldnames, fill_value="")
                existing.to_csv(log_path, index=False)

            fieldnames = effective_fieldnames
        except Exception:
            print("⚠️ Corrupt CSV detected -> rebuilding experiment log with current row only")
            fieldnames = fieldnames

    file_exists = os.path.isfile(log_path) and os.path.getsize(log_path) > 0

    with open(log_path, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def log_fold_diags(fold_diags: list, run_id: str, log_path: str = "experiments/fold_diagnostics.csv") -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    fieldnames = [
        "run_id",
        "timestamp",
        "git_commit",
        "data_source",
        "symbol",
        "interval",
        "fold_id",
        "n",
        "pos_rate",
        "proba_col",
        "auc",
        "auc_inverted",
        "logloss",
        "start",
        "end",
    ]

    rows = []

    for r in fold_diags:
        row = {
            "run_id": run_id,
            "timestamp": datetime.utcnow().isoformat(),
            "git_commit": r.get("git_commit", ""),
            "data_source": r.get("data_source", ""),
            "symbol": r.get("symbol", ""),
            "interval": r.get("interval", ""),
            "fold_id": r.get("fold_id"),
            "n": r.get("n"),
            "pos_rate": r.get("pos_rate"),
            "proba_col": r.get("proba_col"),
            "auc": r.get("auc"),
            "auc_inverted": r.get("auc_inverted"),
            "logloss": r.get("logloss"),
            "start": r.get("start"),
            "end": r.get("end"),
        }

        rows.append(row)

    df = pd.DataFrame(rows)

    # 🔒 enforce strict column order (prevents corruption)
    df = df[fieldnames]

    # 🔒 drop any fully empty rows (safety)
    df = df.dropna(how="all")

    # 🔒 reset file if schema mismatch
    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        try:
            existing = pd.read_csv(log_path, nrows=1)
            if list(existing.columns) != fieldnames:
                print("⚠️ Fold schema mismatch -> resetting fold log")
                os.remove(log_path)
        except Exception:
            print("⚠️ Corrupt fold CSV -> resetting")
            os.remove(log_path)

    file_exists = os.path.isfile(log_path) and os.path.getsize(log_path) > 0

    df.to_csv(
        log_path,
        mode="a",
        header=not file_exists,
        index=False,
    )


def make_model() -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary",
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=5,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

def make_logreg_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            penalty="l2",
            solver="lbfgs",
            max_iter=5000,
            random_state=42,
        ),
    )
    

def get_model_factory(model_type: str):
    if model_type == "lightgbm":
        return make_model

    if model_type == "logreg":
        return make_logreg_model

    raise ValueError(
        f"Unsupported model_type={model_type}. "
        f"Expected one of: ['lightgbm', 'logreg']"
    )

def make_sideways_threshold_diagnostic(
    merged: pd.DataFrame,
    horizon_bars: int,
    thresholds: list = None,
) -> pd.DataFrame:
    if thresholds is None:
        thresholds = [0.55, 0.60, 0.65, 0.70]

    proba_col = None
    for c in merged.columns:
        if str(c).startswith("proba_"):
            proba_col = c
            break

    if proba_col is None:
        raise ValueError("No probability column found for sideways threshold diagnostic")

    required = ["market_regime", "y", "Close", proba_col]
    missing = [c for c in required if c not in merged.columns]
    if missing:
        raise ValueError(f"Missing columns for sideways threshold diagnostic: {missing}")

    x = merged.loc[merged["market_regime"] == "sideways", ["Close", "y", proba_col]].copy()
    x = x.dropna().copy()

    if x.empty:
        return pd.DataFrame()

    # realized forward return aligned to the current label horizon
    x["fwd_ret_h"] = x["Close"].shift(-horizon_bars) / x["Close"] - 1.0
    x = x.dropna().copy()

    rows = []

    for thr in thresholds:
        g = x.loc[x[proba_col] > thr].copy()
        n = int(len(g))

        if n == 0:
            rows.append({
                "threshold": thr,
                "n": 0,
                "avg_proba": float("nan"),
                "pos_rate": float("nan"),
                "mean_fwd_ret_h": float("nan"),
                "median_fwd_ret_h": float("nan"),
                "hit_rate_ret_gt_0": float("nan"),
                "hit_rate_ret_gt_label": float("nan"),
            })
            continue

        rows.append({
            "threshold": thr,
            "n": n,
            "avg_proba": float(g[proba_col].mean()),
            "pos_rate": float(g["y"].mean()),
            "mean_fwd_ret_h": float(g["fwd_ret_h"].mean()),
            "median_fwd_ret_h": float(g["fwd_ret_h"].median()),
            "hit_rate_ret_gt_0": float((g["fwd_ret_h"] > 0).mean()),
            "hit_rate_ret_gt_label": float((g["fwd_ret_h"] >= 0.005).mean()),
        })

    return pd.DataFrame(rows)


def print_sideways_threshold_diagnostic(threshold_df: pd.DataFrame) -> None:
    print("\n=== SIDEWAYS THRESHOLD DIAGNOSTIC ===")

    if threshold_df.empty:
        print("No sideways threshold rows.")
        print("====================================\n")
        return

    for _, row in threshold_df.iterrows():
        n = int(row["n"]) if pd.notna(row["n"]) else 0

        if n == 0:
            print(f"thr={row['threshold']:.2f} | n=0")
            continue

        print(
            f"thr={row['threshold']:.2f} | "
            f"n={n:>5d} | "
            f"avg_proba={row['avg_proba']:.4f} | "
            f"pos_rate={row['pos_rate']:.4f} | "
            f"mean_fwd_ret_h={row['mean_fwd_ret_h']:.6f} | "
            f"median_fwd_ret_h={row['median_fwd_ret_h']:.6f} | "
            f"hit_ret>0={row['hit_rate_ret_gt_0']:.4f} | "
            f"hit_ret>label={row['hit_rate_ret_gt_label']:.4f}"
        )

    print("====================================\n")

def label_return_diagnostic(merged: pd.DataFrame, horizon_bars: int):
    print("\n=== LABEL RETURN DIAGNOSTIC ===")

    if "Close" not in merged.columns or "y" not in merged.columns:
        print("Missing required columns.")
        print("================================\n")
        return

    x = merged[["Close", "y"]].copy()
    x["fwd_ret_h"] = x["Close"].shift(-horizon_bars) / x["Close"] - 1.0
    x = x.dropna()

    pos = x[x["y"] == 1]
    neg = x[x["y"] == 0]

    print(f"Positive label mean return : {pos['fwd_ret_h'].mean():.6f}")
    print(f"Negative label mean return : {neg['fwd_ret_h'].mean():.6f}")
    print(f"Positive median return     : {pos['fwd_ret_h'].median():.6f}")
    print(f"Negative median return     : {neg['fwd_ret_h'].median():.6f}")

    print("================================\n")

def run(
    symbol: str = "ETH",
    interval: str = "1h",
    lookback_weeks: int = 250,
    data_source: str = "binance_futures",
    model_type: str = "logreg",
    override_horizon_bars: int = None,
    override_threshold: float = None,
    policy_run_set: str = "full",
    skip_ablation: bool = False,
) -> None:
    df = load_dataset(data_source, symbol, interval, lookback_weeks)
    if df.empty:
        print("No data loaded.")
        return

    actual_start = df.index.min()
    actual_end = df.index.max()
    actual_span = actual_end - actual_start
    actual_weeks = actual_span / pd.Timedelta(weeks=1)
    coverage_ratio = actual_span / pd.Timedelta(weeks=lookback_weeks)

    print(
        f"Coverage check -> source={data_source}, requested={lookback_weeks}w, "
        f"actual_start={actual_start}, actual_end={actual_end}, "
        f"coverage_ratio={coverage_ratio:.3f}"
    )
    print(
        f"Actual loaded span -> {actual_weeks:.2f} weeks "
        f"({actual_start} -> {actual_end})"
    )

    if coverage_ratio < 0.95:
        raise RuntimeError(
            f"Insufficient history for requested lookback_weeks={lookback_weeks}. "
            f"Only {coverage_ratio:.1%} of requested span is available."
        )

    df = validate_time_index(df, interval)

    # =========================
    # 🔹 Defaults
    # =========================
    horizon_bars = 8
    train_size = 50_000
    test_size = 10_000
    step_size = 10_000

    if interval.endswith("h"):
        # practical hourly defaults that actually produce folds
        train_size = 24 * 7 * 20   # 3360
        test_size = 24 * 7 * 4     # 672
        step_size = 24 * 7 * 4     # 672

    if override_horizon_bars is not None:
        horizon_bars = override_horizon_bars

    # =========================
    # 🔹 Label config
    # =========================
    label_threshold = 0.005
    if override_threshold is not None:
        label_threshold = override_threshold

    commission = 0.001

    # =========================
    # 🔹 Features + labels
    # =========================
    feat_df = make_features(df)
    feat_df["y"] = make_labels(
        feat_df,
        horizon=horizon_bars,
        threshold=label_threshold,
    )
    feat_df = feat_df.dropna()

    ohlcv_cols = {"Open", "High", "Low", "Close", "Volume"}
    feature_cols = [c for c in feat_df.columns if c not in ohlcv_cols and c != "y"]
    
    # =========================
    # 🔹 Walk-forward config
    # =========================
    cfg = WalkForwardRunConfig(
        feature_cols=feature_cols,
        label_col="y",
        train_size=train_size,
        test_size=test_size,
        step_size=step_size,
        purge_size=horizon_bars,
        embargo_size=0,
        enable_early_stopping=True,
        early_stopping_rounds=100,
        early_stop_val_frac=0.15,
        calibrate=True,
        calibrator_method="sigmoid",
        calibrator_val_frac=0.15,
        save_models=False,
        save_latest_model_bundle=True,
        latest_model_path=LIVE_MODEL_BUNDLE_PATH,
    )

    # =========================
    # 🔹 Train
    # =========================
    model_factory = get_model_factory(model_type)
    print(f"Model selected -> {model_type}")

    pred_df, diag = walk_forward_train_predict(
        feat_df,
        model_factory,
        cfg,
        time_col=None,
    )

    oos_auc = float(diag.get("oos_auc", float("nan")))
    oos_auc_inverted = float(diag.get("oos_auc_inverted", float("nan")))
    oos_logloss = float(diag.get("oos_logloss", float("nan")))
    fold_diags = diag.get("fold_diags", [])
    fold_summary = summarize_fold_diags(fold_diags)
    print_fold_summary(fold_summary)

    merged = feat_df.join(pred_df, how="inner")

    print(f"Merged rows for backtest: {len(merged)} ({merged.index.min()} -> {merged.index.max()})")

    # diagnostics-only regime tagging happens AFTER OOS predictions are produced
    merged = classify_market_regime(merged, lookback_bars=24, bull_thr=0.02, bear_thr=-0.02)

    regime_signal_df = summarize_market_regime_signal(merged)
    regime_lookup = (
        regime_signal_df.set_index("market_regime")[["auc", "n"]].to_dict("index")
        if not regime_signal_df.empty
        else {}
    )
    print_market_regime_signal_summary(regime_signal_df)

    print_prediction_regime_trade_diagnostic(merged)

    sideways_bucket_df = make_sideways_probability_buckets(merged, n_buckets=10)
    print_sideways_probability_buckets(sideways_bucket_df)

    sideways_threshold_df = make_sideways_threshold_diagnostic(
        merged,
        horizon_bars=horizon_bars,
    )
    print_sideways_threshold_diagnostic(sideways_threshold_df)

    label_return_diagnostic(merged, horizon_bars)
    
    # =========================
    # 🔹 Backtest ablation
    # =========================
    ablation_runs = [
    {
        "name": "short_only_no_gate",
        "strategy_cls": MLSignalStrategyShort,
        "strategy_name": "MLSignalStrategyShort",
        "params": {
            "short_thr": 0.48,
            "short_entry_max_prob": 0.62,
            "exit_thr": 0.50,
            "min_hold_bars": 0,
            "use_prev_bar_signal": True,
            "block_bull_regime": False,
            "sideways_only": False,
        },
    },
    {
        "name": "short_only_block_bull",
        "strategy_cls": MLSignalStrategyShort,
        "strategy_name": "MLSignalStrategyShort",
        "params": {
            "short_thr": 0.48,
            "short_entry_max_prob": 0.62,
            "exit_thr": 0.50,
            "min_hold_bars": 0,
            "use_prev_bar_signal": True,
            "block_bull_regime": True,
            "sideways_only": False,
        },
    },
    {
        "name": "short_only_sideways_only",
        "strategy_cls": MLSignalStrategyShort,
        "strategy_name": "MLSignalStrategyShort",
        "params": {
            "short_thr": 0.48,
            "short_entry_max_prob": 0.62,
            "exit_thr": 0.50,
            "min_hold_bars": 0,
            "use_prev_bar_signal": True,
            "block_bull_regime": False,
            "sideways_only": True,
        },
    },
]
    if skip_ablation:
        ablation_runs = [cfg for cfg in ablation_runs if cfg["name"] == ACTIVE_BASELINE_VARIANT]

    ablation_rows = []
    ablation_stats = {}

    for run_cfg in ablation_runs:
        name = run_cfg["name"]
        strategy_cls = run_cfg["strategy_cls"]
        strategy_name = run_cfg["strategy_name"]
        params = run_cfg["params"]

        print(f"\nRunning strategy variant -> {name}")

        bt = Backtest(
            merged,
            strategy_cls,
            cash=100_000,
            commission=commission,
            exclusive_orders=True,
            finalize_trades=True,
        )

        stats_variant = bt.run(**params)
        ablation_stats[name] = {
            "stats": stats_variant,
            "strategy_cls": strategy_cls,
            "strategy_name": strategy_name,
            "params": params,
        }
        ablation_rows.append(summarize_bt_stats(name, strategy_name, stats_variant, params))

        print(stats_variant)

    if not skip_ablation:
        print_strategy_ablation_summary(ablation_rows)
        print_execution_drag_summary(ablation_rows)
        print_trade_economics_summary(ablation_rows)

    policy_runs = build_execution_policy_runs(policy_run_set=policy_run_set)
    policy_run_lookup = {cfg["name"]: cfg for cfg in policy_runs}
    policy_rows = []

    for run_cfg in policy_runs:
        name = run_cfg["name"]
        strategy_cls = run_cfg["strategy_cls"]
        strategy_name = run_cfg["strategy_name"]
        params = run_cfg["params"]

        print(f"\nRunning execution policy variant -> {name}")

        bt = Backtest(
            merged,
            strategy_cls,
            cash=100_000,
            commission=commission,
            exclusive_orders=True,
            finalize_trades=True,
        )

        stats_variant = bt.run(**params)
        policy_rows.append(summarize_bt_stats(name, strategy_name, stats_variant, params))
        print(stats_variant)

    policy_df = make_execution_policy_diagnostic(policy_rows)
    print_execution_policy_diagnostic(policy_df)
    print_execution_policy_recommendation(policy_df)
    print_trade_economics_summary(policy_rows)

    cost_sensitivity_df = pd.DataFrame()
    temporal_stability_df = pd.DataFrame()
    recent_window_df = pd.DataFrame()
    variants_for_cost = [ACTIVE_POLICY_BASELINE_VARIANT]
    recommended_rows = policy_df[policy_df["is_recommended_candidate"]] if not policy_df.empty else pd.DataFrame()
    if not recommended_rows.empty:
        recommended_variant = str(recommended_rows.iloc[0]["variant"])
        if recommended_variant not in variants_for_cost:
            variants_for_cost.append(recommended_variant)

    cost_rows = []
    commission_multipliers = [1.0, 1.25, 1.5, 2.0]
    for variant in variants_for_cost:
        live_policy_cfg = policy_run_lookup.get(variant)
        if live_policy_cfg is None:
            continue

        for mult in commission_multipliers:
            effective_commission = commission * mult
            bt = Backtest(
                merged,
                live_policy_cfg["strategy_cls"],
                cash=100_000,
                commission=effective_commission,
                exclusive_orders=True,
                finalize_trades=True,
            )
            stats_variant = bt.run(**live_policy_cfg["params"])
            row = summarize_bt_stats(
                variant,
                live_policy_cfg["strategy_name"],
                stats_variant,
                live_policy_cfg["params"],
            )
            row["commission_multiplier"] = float(mult)
            row["commission"] = float(effective_commission)
            cost_rows.append(row)

    if cost_rows:
        cost_sensitivity_df = make_execution_cost_sensitivity_df(cost_rows)
        print_execution_cost_sensitivity(cost_sensitivity_df)

    stability_rows = []
    for variant in variants_for_cost:
        stability_cfg = policy_run_lookup.get(variant)
        if stability_cfg is None:
            continue
        stability_variant_df = evaluate_temporal_stability(
            merged=merged,
            strategy_cls=stability_cfg["strategy_cls"],
            strategy_name=stability_cfg["strategy_name"],
            variant=variant,
            params=stability_cfg["params"],
            commission=commission,
            segment_count=6,
        )
        if not stability_variant_df.empty:
            stability_rows.extend(stability_variant_df.to_dict("records"))

    if stability_rows:
        temporal_stability_df = make_temporal_stability_df(stability_rows)
        print_temporal_stability(temporal_stability_df)

    recent_window_rows = []
    for variant in variants_for_cost:
        recent_cfg = policy_run_lookup.get(variant)
        if recent_cfg is None:
            continue
        recent_variant_df = evaluate_recent_windows(
            merged=merged,
            strategy_cls=recent_cfg["strategy_cls"],
            strategy_name=recent_cfg["strategy_name"],
            variant=variant,
            params=recent_cfg["params"],
            commission=commission,
            trailing_weeks=RECENT_WINDOW_WEEKS,
        )
        if not recent_variant_df.empty:
            recent_window_rows.extend(recent_variant_df.to_dict("records"))

    if recent_window_rows:
        recent_window_df = make_recent_window_df(recent_window_rows)
        print_recent_windows(recent_window_df)

    # choose one canonical variant for logging + plotting
    # active deployment candidate: short-only execution aligned to downside label
    selected_variant = ACTIVE_BASELINE_VARIANT
    selected = ablation_stats[selected_variant]
    stats = selected["stats"]

    print(f"\nSelected variant for logging/plotting -> {selected_variant}")

    enable_plot = os.getenv("ENABLE_BACKTEST_PLOT", "").strip() == "1"
    if enable_plot:
        bt = Backtest(
            merged,
            selected["strategy_cls"],
            cash=100_000,
            commission=commission,
            exclusive_orders=True,
            finalize_trades=True,
        )
        bt.run(**selected["params"])
        bt.plot()
    else:
        print("Backtest plot skipped. Set ENABLE_BACKTEST_PLOT=1 to generate HTML.")

    # =========================
    # 🔹 Metrics
    # =========================
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    git_commit = get_git_commit_hash()

    return_pct = float(stats["Return [%]"])
    max_dd_pct = float(stats["Max. Drawdown [%]"])
    buy_hold_return_pct = float(stats["Buy & Hold Return [%]"])

    config = {
        "run_id": run_id,
        "git_commit": git_commit,
        "data_source": data_source,
        "symbol": symbol,
        "interval": interval,
        "lookback_weeks": lookback_weeks,
        "model": model_type,
        "commission": commission,
        "horizon_bars": horizon_bars,
        "threshold": label_threshold,
        "train_size": train_size,
        "test_size": test_size,
        "step_size": step_size,
        "purge_size": cfg.purge_size,
        "embargo_size": cfg.embargo_size,
        "calibrate": cfg.calibrate,
        "calibrator_method": cfg.calibrator_method,
        "calibrator_val_frac": cfg.calibrator_val_frac,
        "selected_variant": selected_variant,
        "selected_strategy_name": selected["strategy_name"],
        "execution_side": "short",
        "label_target": ACTIVE_LABEL_TARGET,
        "latest_model_path": str(diag.get("latest_model_path", LIVE_MODEL_BUNDLE_PATH)),
        "strategy_short_entry_min_prob": selected["params"]["short_thr"],
        "strategy_short_entry_max_prob": selected["params"]["short_entry_max_prob"],
        "strategy_exit_prob": selected["params"]["exit_thr"],
        "strategy_min_hold_bars": selected["params"]["min_hold_bars"],
        "strategy_max_hold_bars": selected["params"].get("max_hold_bars", -1),
        "strategy_min_price_vs_ema50": selected["params"].get("min_price_vs_ema50", float("-inf")),
        "strategy_max_vol_ratio": selected["params"].get("max_vol_ratio", float("inf")),
        "strategy_exit_on_bull_regime": selected["params"].get("exit_on_bull_regime", False),
        "strategy_exit_price_vs_ema50": selected["params"].get("exit_price_vs_ema50", float("-inf")),
        "strategy_stop_loss_pct": selected["params"].get("stop_loss_pct", -1.0),
        "strategy_use_prev_bar_signal": selected["params"]["use_prev_bar_signal"],
    }

    ablation_lookup = {r["variant"]: r for r in ablation_rows}

    metrics = {
        "rows_backtest": int(len(merged)),
        "oos_auc": oos_auc,
        "oos_auc_inverted": oos_auc_inverted,
        "oos_logloss": oos_logloss,
        "buy_hold_return_pct": buy_hold_return_pct,
        "return_over_bh": return_pct - buy_hold_return_pct,
        "score_ret_dd": return_pct / abs(max_dd_pct) if max_dd_pct != 0 else float("nan"),
        "regime_tag": classify_regime(buy_hold_return_pct),
        "return_pct": return_pct,
        "max_drawdown_pct": max_dd_pct,
        "sharpe": float(stats["Sharpe Ratio"]),
        "profit_factor": float(stats["Profit Factor"]),
        "trades": int(stats["# Trades"]),
        "exposure_pct": float(stats["Exposure Time [%]"]),
        "commissions_paid": float(stats["Commissions [$]"]),
        "equity_final": float(stats["Equity Final [$]"]),
        "fold_count": fold_summary["fold_count"],
        "fold_auc_mean": fold_summary["fold_auc_mean"],
        "fold_auc_median": fold_summary["fold_auc_median"],
        "fold_auc_std": fold_summary["fold_auc_std"],
        "fold_auc_min": fold_summary["fold_auc_min"],
        "fold_auc_max": fold_summary["fold_auc_max"],
        "fold_auc_gt_0_5": fold_summary["fold_auc_gt_0_5"],
        "fold_auc_lt_0_5": fold_summary["fold_auc_lt_0_5"],
        "fold_auc_lt_0_45": fold_summary["fold_auc_lt_0_45"],
        "fold_invauc_mean": fold_summary["fold_invauc_mean"],
        "fold_invauc_median": fold_summary["fold_invauc_median"],
        "fold_invauc_std": fold_summary["fold_invauc_std"],
        "fold_invauc_min": fold_summary["fold_invauc_min"],
        "fold_invauc_max": fold_summary["fold_invauc_max"],
        "fold_logloss_mean": fold_summary["fold_logloss_mean"],
        "fold_logloss_median": fold_summary["fold_logloss_median"],
        "bull_auc": float(regime_lookup.get("bull", {}).get("auc", float("nan"))),
        "bear_auc": float(regime_lookup.get("bear", {}).get("auc", float("nan"))),
        "sideways_auc": float(regime_lookup.get("sideways", {}).get("auc", float("nan"))),
        "bull_n": float(regime_lookup.get("bull", {}).get("n", float("nan"))),
        "bear_n": float(regime_lookup.get("bear", {}).get("n", float("nan"))),
        "sideways_n": float(regime_lookup.get("sideways", {}).get("n", float("nan"))),
        "ablation_no_gate_return_pct": float(ablation_lookup.get("short_only_no_gate", {}).get("return_pct", float("nan"))),
        "ablation_no_gate_dd_pct": float(ablation_lookup.get("short_only_no_gate", {}).get("max_drawdown_pct", float("nan"))),
        "ablation_no_gate_sharpe": float(ablation_lookup.get("short_only_no_gate", {}).get("sharpe", float("nan"))),
        "ablation_no_gate_pf": float(ablation_lookup.get("short_only_no_gate", {}).get("profit_factor", float("nan"))),
        "ablation_no_gate_trades": float(ablation_lookup.get("short_only_no_gate", {}).get("trades", float("nan"))),
        "ablation_no_gate_exposure_pct": float(ablation_lookup.get("short_only_no_gate", {}).get("exposure_pct", float("nan"))),

        "ablation_block_bull_return_pct": float(ablation_lookup.get("short_only_block_bull", {}).get("return_pct", float("nan"))),
        "ablation_block_bull_dd_pct": float(ablation_lookup.get("short_only_block_bull", {}).get("max_drawdown_pct", float("nan"))),
        "ablation_block_bull_sharpe": float(ablation_lookup.get("short_only_block_bull", {}).get("sharpe", float("nan"))),
        "ablation_block_bull_pf": float(ablation_lookup.get("short_only_block_bull", {}).get("profit_factor", float("nan"))),
        "ablation_block_bull_trades": float(ablation_lookup.get("short_only_block_bull", {}).get("trades", float("nan"))),
        "ablation_block_bull_exposure_pct": float(ablation_lookup.get("short_only_block_bull", {}).get("exposure_pct", float("nan"))),

        "ablation_sideways_only_return_pct": float(ablation_lookup.get("short_only_sideways_only", {}).get("return_pct", float("nan"))),
        "ablation_sideways_only_dd_pct": float(ablation_lookup.get("short_only_sideways_only", {}).get("max_drawdown_pct", float("nan"))),
        "ablation_sideways_only_sharpe": float(ablation_lookup.get("short_only_sideways_only", {}).get("sharpe", float("nan"))),
        "ablation_sideways_only_pf": float(ablation_lookup.get("short_only_sideways_only", {}).get("profit_factor", float("nan"))),
        "ablation_sideways_only_trades": float(ablation_lookup.get("short_only_sideways_only", {}).get("trades", float("nan"))),
        "ablation_sideways_only_exposure_pct": float(ablation_lookup.get("short_only_sideways_only", {}).get("exposure_pct", float("nan"))),
    }

    if int(metrics["trades"]) < 30:
        print(f"⚠️ Skipping experiment log: insufficient trades ({int(metrics['trades'])})")
        return
    
        # =========================
    # 🔹 Logging
    # =========================
    if int(metrics["trades"]) < 30:
        print(f"⚠️ Skipping experiment log: insufficient trades ({int(metrics['trades'])})")
    else:
        log_experiment(config, metrics)
        print("Experiment logged -> experiments/experiment_log.csv")

    for r in fold_diags:
        r["git_commit"] = git_commit
        r["data_source"] = data_source
        r["symbol"] = symbol
        r["interval"] = interval

    log_fold_diags(fold_diags, run_id=run_id)
    print("Fold diagnostics logged -> experiments/fold_diagnostics.csv")

    log_market_regime_diags(
        regime_signal_df,
        run_id=run_id,
        git_commit=git_commit,
        data_source=data_source,
        symbol=symbol,
        interval=interval,
    )
    print("Market regime diagnostics logged -> experiments/market_regime_diagnostics.csv")

    log_execution_policy_diags(
        policy_df,
        run_id=run_id,
        git_commit=git_commit,
        data_source=data_source,
        symbol=symbol,
        interval=interval,
        horizon_bars=horizon_bars,
        threshold=label_threshold,
    )
    print("Execution policy diagnostics logged -> experiments/execution_policy_diagnostics.csv")

    log_execution_cost_sensitivity(
        cost_sensitivity_df,
        run_id=run_id,
        git_commit=git_commit,
        data_source=data_source,
        symbol=symbol,
        interval=interval,
        horizon_bars=horizon_bars,
        threshold=label_threshold,
    )
    print(f"Execution cost sensitivity logged -> {EXECUTION_COST_SENSITIVITY_PATH}")

    log_temporal_stability_diags(
        temporal_stability_df,
        run_id=run_id,
        git_commit=git_commit,
        data_source=data_source,
        symbol=symbol,
        interval=interval,
        horizon_bars=horizon_bars,
        threshold=label_threshold,
    )
    print(f"Temporal stability diagnostics logged -> {TEMPORAL_STABILITY_PATH}")

    log_recent_window_diags(
        recent_window_df,
        run_id=run_id,
        git_commit=git_commit,
        data_source=data_source,
        symbol=symbol,
        interval=interval,
        horizon_bars=horizon_bars,
        threshold=label_threshold,
    )
    print(f"Recent window diagnostics logged -> {RECENT_WINDOW_DIAGNOSTICS_PATH}")

    write_live_candidate_policy(
        policy_df,
        run_id=run_id,
        git_commit=git_commit,
        data_source=data_source,
        symbol=symbol,
        interval=interval,
        horizon_bars=horizon_bars,
        threshold=label_threshold,
        cost_sensitivity_df=cost_sensitivity_df,
        temporal_stability_df=temporal_stability_df,
        recent_window_df=recent_window_df,
    )
    print(f"Live candidate policy written -> {LIVE_CANDIDATE_POLICY_PATH}")
    print(f"Live strategy manifest written -> {LIVE_STRATEGY_MANIFEST_PATH}")
    if "latest_model_path" in diag:
        print(f"Live model bundle written -> {diag['latest_model_path']}")

    # =========================
    # 🔹 Snapshot (KEY OUTPUT)
    # =========================
    print_run_snapshot(config, metrics)

if __name__ == "__main__":
    run()

import os
from datetime import datetime
from typing import Optional

import pandas as pd

from src.backtests.run_ml_backtest import run

EXP_PATH = "experiments/experiment_log.csv"
POLICY_PATH = "experiments/execution_policy_diagnostics.csv"
LABEL_SWEEP_SUMMARY_PATH = "experiments/label_geometry_search.csv"


def safe_num(x):
    return pd.to_numeric(x, errors="coerce")


def load_experiment_log() -> pd.DataFrame:
    try:
        df = pd.read_csv(EXP_PATH)
    except Exception as e:
        print(f"⚠️ Could not read experiment log: {e}")
        return pd.DataFrame()

    if df.empty:
        return df

    numeric_cols = [
        "horizon_bars",
        "threshold",
        "strategy_short_entry_min_prob",
        "strategy_short_entry_max_prob",
        "strategy_exit_prob",
        "strategy_min_hold_bars",
        "oos_auc",
        "oos_auc_inverted",
        "oos_logloss",
        "trades",
        "return_pct",
        "max_drawdown_pct",
        "fold_count",
        "fold_auc_mean",
        "fold_auc_median",
        "fold_auc_std",
        "fold_auc_min",
        "fold_auc_max",
        "fold_auc_gt_0_5",
        "fold_auc_lt_0_5",
        "fold_auc_lt_0_45",
        "bull_auc",
        "bear_auc",
        "sideways_auc",
        "bull_n",
        "bear_n",
        "sideways_n",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = safe_num(df[col])

    if "oos_auc" in df.columns and "oos_auc_inverted" in df.columns:
        df["auc_gap"] = df["oos_auc"] - df["oos_auc_inverted"]

    return annotate_experiment_semantics(df)


def load_policy_log() -> pd.DataFrame:
    try:
        df = pd.read_csv(POLICY_PATH)
    except Exception as e:
        print(f"⚠️ Could not read policy log: {e}")
        return pd.DataFrame()

    if df.empty:
        return df

    numeric_cols = [
        "horizon_bars",
        "threshold",
        "short_thr",
        "short_entry_max_prob",
        "exit_thr",
        "min_hold_bars",
        "min_price_vs_ema50",
        "max_vol_ratio",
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
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = safe_num(df[col])

    bool_cols = [
        "use_prev_bar_signal",
        "block_bull_regime",
        "sideways_only",
        "require_above_ema50",
        "passes_promotion_gate",
        "is_recommended_candidate",
        "is_current_policy_baseline",
    ]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].fillna(False).astype(bool)

    return df


def make_policy_practicality_score(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)

    x = df.copy()
    return (
        x["trades"].fillna(0) * 4.0
        + x["trades_per_year"].fillna(0) * 6.0
        + x["return_pct"].clip(lower=0).fillna(0) * 1.5
        + (x["profit_factor"].fillna(0) - 1.0).clip(lower=0) * 80.0
        + x["max_drawdown_pct"].clip(lower=-25.0).fillna(-25.0) * 1.0
        - x["fee_drag_return_pct"].fillna(0) * 1.25
    )


def select_best_policy_for_run(run_policy: pd.DataFrame) -> Optional[pd.Series]:
    if run_policy.empty:
        return None

    x = run_policy.copy()
    x["practicality_score"] = make_policy_practicality_score(x)

    strong_mask = (
        (x["return_pct"].fillna(-1e9) > 0.0)
        & (x["profit_factor"].fillna(0.0) >= 1.05)
        & (x["max_drawdown_pct"].fillna(-1e9) >= -25.0)
        & (x["avg_trade_duration_hours"].fillna(0.0) >= 6.0)
    )

    candidate_pool = x[strong_mask].copy()
    if candidate_pool.empty:
        candidate_pool = x.copy()

    ranked = candidate_pool.sort_values(
        [
            "practicality_score",
            "trades",
            "trades_per_year",
            "return_pct",
            "profit_factor",
            "max_drawdown_pct",
        ],
        ascending=[False, False, False, False, False, False],
    )
    if ranked.empty:
        return None
    return ranked.iloc[0]


def append_label_sweep_row(row: dict, output_path: str = LABEL_SWEEP_SUMMARY_PATH) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    incoming = pd.DataFrame([row])
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        try:
            existing = pd.read_csv(output_path)
            all_cols = list(existing.columns)
            for col in incoming.columns:
                if col not in all_cols:
                    all_cols.append(col)
            existing = existing.reindex(columns=all_cols)
            incoming = incoming.reindex(columns=all_cols)
            out = pd.concat([existing, incoming], ignore_index=True)
        except Exception:
            out = incoming
    else:
        out = incoming

    out.to_csv(output_path, index=False)


def classify_strategy_mode(row: pd.Series) -> str:
    execution_side = str(row.get("execution_side", "")).strip().lower()
    label_target = str(row.get("label_target", "")).strip().lower()

    if execution_side == "short" and label_target == "downside":
        return "short_downside_baseline"
    if execution_side == "long" and label_target == "downside":
        return "long_inverse_experiment"
    if execution_side or label_target:
        return "other_labeled"
    return "legacy_unknown"


def annotate_experiment_semantics(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    x = df.copy()
    x["strategy_mode"] = x.apply(classify_strategy_mode, axis=1)
    x["is_active_baseline"] = x["strategy_mode"] == "short_downside_baseline"
    return x


def filter_active_baseline(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "is_active_baseline" not in df.columns:
        return df

    baseline = df[df["is_active_baseline"]].copy()
    return baseline if not baseline.empty else df


def print_run_snapshot():
    df = load_experiment_log()
    if df.empty:
        print("⚠️ Experiment log is empty.")
        return

    latest = df.sort_values("timestamp", ascending=False).iloc[0]

    auc = latest.get("oos_auc")
    inv_auc = latest.get("oos_auc_inverted")
    logloss = latest.get("oos_logloss")
    trades = latest.get("trades")
    ret = latest.get("return_pct")
    dd = latest.get("max_drawdown_pct")
    fold_count = latest.get("fold_count")
    fold_auc_gt_0_5 = latest.get("fold_auc_gt_0_5")
    fold_auc_lt_0_5 = latest.get("fold_auc_lt_0_5")
    fold_auc_lt_0_45 = latest.get("fold_auc_lt_0_45")
    fold_auc_std = latest.get("fold_auc_std")
    gap = latest.get("auc_gap", float("nan"))

    bull_auc = latest.get("bull_auc", float("nan"))
    bear_auc = latest.get("bear_auc", float("nan"))
    sideways_auc = latest.get("sideways_auc", float("nan"))
    bull_n = latest.get("bull_n", float("nan"))
    bear_n = latest.get("bear_n", float("nan"))
    sideways_n = latest.get("sideways_n", float("nan"))

    print("\n--- RUN SNAPSHOT ---")
    print(f"timestamp      : {latest.get('timestamp')}")
    print(f"source/model   : {latest.get('data_source')} / {latest.get('model')}")
    print(f"market         : {latest.get('symbol')} {latest.get('interval')}")
    if "selected_variant" in latest.index:
        print(f"variant        : {latest.get('selected_variant', 'unknown')}")
    if "strategy_mode" in latest.index:
        print(f"mode           : {latest.get('strategy_mode', 'legacy_unknown')}")
    print(f"horizon/thresh : {latest.get('horizon_bars')} / {latest.get('threshold')}")
    print(f"OOS AUC        : {auc:.4f}" if pd.notna(auc) else "OOS AUC        : nan")
    print(f"OOS invAUC     : {inv_auc:.4f}" if pd.notna(inv_auc) else "OOS invAUC     : nan")
    print(f"AUC gap        : {gap:.4f}" if pd.notna(gap) else "AUC gap        : nan")
    print(f"OOS LogLoss    : {logloss:.6f}" if pd.notna(logloss) else "OOS LogLoss    : nan")
    print(f"Trades         : {int(trades)}" if pd.notna(trades) else "Trades         : nan")
    print(f"Return %       : {ret:.2f}" if pd.notna(ret) else "Return %       : nan")
    print(f"Max DD %       : {dd:.2f}" if pd.notna(dd) else "Max DD %       : nan")
    print(f"Folds          : {int(fold_count)}" if pd.notna(fold_count) else "Folds          : nan")
    print(f"Fold AUC std   : {fold_auc_std:.4f}" if pd.notna(fold_auc_std) else "Fold AUC std   : nan")
    print(f"Fold AUC > 0.5 : {int(fold_auc_gt_0_5)}" if pd.notna(fold_auc_gt_0_5) else "Fold AUC > 0.5 : nan")
    print(f"Fold AUC < 0.5 : {int(fold_auc_lt_0_5)}" if pd.notna(fold_auc_lt_0_5) else "Fold AUC < 0.5 : nan")
    print(f"Fold AUC <0.45 : {int(fold_auc_lt_0_45)}" if pd.notna(fold_auc_lt_0_45) else "Fold AUC <0.45 : nan")
    print(f"Bull AUC       : {bull_auc:.4f}" if pd.notna(bull_auc) else "Bull AUC       : nan")
    print(f"Bear AUC       : {bear_auc:.4f}" if pd.notna(bear_auc) else "Bear AUC       : nan")
    print(f"Sideways AUC   : {sideways_auc:.4f}" if pd.notna(sideways_auc) else "Sideways AUC   : nan")
    print(f"Bull n         : {int(bull_n)}" if pd.notna(bull_n) else "Bull n         : nan")
    print(f"Bear n         : {int(bear_n)}" if pd.notna(bear_n) else "Bear n         : nan")
    print(f"Sideways n     : {int(sideways_n)}" if pd.notna(sideways_n) else "Sideways n     : nan")
    print("--------------------\n")


def make_research_leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    x = filter_active_baseline(df.copy())

    # practical trust filters
    if "fold_count" in x.columns:
        x = x[x["fold_count"].fillna(0) >= 3].copy()

    if "trades" in x.columns:
        x = x[x["trades"].fillna(0) >= 30].copy()

    if x.empty:
        return x

    # rank by robustness, not PnL
    sort_cols = [
        "oos_auc",
        "auc_gap",
        "sideways_auc",
        "oos_logloss",
        "fold_auc_std",
        "fold_auc_lt_0_45",
        "trades",
    ]
    ascending = [False, False, False, True, True, True, False]

    existing_sort_cols = [c for c in sort_cols if c in x.columns]
    existing_ascending = [ascending[i] for i, c in enumerate(sort_cols) if c in x.columns]

    x = x.sort_values(existing_sort_cols, ascending=existing_ascending)

    keep_cols = [
        "timestamp",
        "data_source",
        "model",
        "selected_variant",
        "strategy_mode",
        "symbol",
        "interval",
        "horizon_bars",
        "threshold",
        "oos_auc",
        "oos_auc_inverted",
        "auc_gap",
        "oos_logloss",
        "fold_count",
        "fold_auc_std",
        "fold_auc_lt_0_45",
        "bull_auc",
        "bear_auc",
        "sideways_auc",
        "bull_n",
        "bear_n",
        "sideways_n",
        "trades",
        "return_pct",
        "max_drawdown_pct",
    ]

    keep_cols = [c for c in keep_cols if c in x.columns]
    return x[keep_cols].head(20)


def print_research_leaderboard(df: pd.DataFrame) -> None:
    print("\n=== RESEARCH LEADERBOARD ===")
    if df.empty:
        print("No rows pass robustness filters.")
        print("============================\n")
        return

    for _, row in df.iterrows():
        print(
            f"{row.get('timestamp')} | "
            f"mode={row.get('strategy_mode', 'legacy_unknown')} | "
            f"h={int(row['horizon_bars'])} thr={row['threshold']} | "
            f"auc={row['oos_auc']:.4f} | "
            f"inv={row['oos_auc_inverted']:.4f} | "
            f"gap={row['auc_gap']:.4f} | "
            f"ll={row['oos_logloss']:.6f} | "
            f"sideways_auc={row['sideways_auc']:.4f} | "
            f"bull_auc={row['bull_auc']:.4f} | "
            f"trades={int(row['trades'])} | "
            f"fold_std={row['fold_auc_std']:.4f} | "
            f"ret={row['return_pct']:.2f}% | "
            f"dd={row['max_drawdown_pct']:.2f}%"
        )
    print("============================\n")


def print_label_comparison(df: pd.DataFrame) -> None:
    print("\n=== LABEL COMPARISON SUMMARY ===")
    if df.empty:
        print("No rows available.")
        print("================================\n")
        return

    required = ["horizon_bars", "threshold"]
    for col in required:
        if col not in df.columns:
            print(f"Missing required column: {col}")
            print("================================\n")
            return

    grouped = (
        filter_active_baseline(df)
        .groupby(["horizon_bars", "threshold"], dropna=False)
        .agg(
            runs=("timestamp", "count"),
            auc_mean=("oos_auc", "mean"),
            inv_mean=("oos_auc_inverted", "mean"),
            gap_mean=("auc_gap", "mean"),
            ll_mean=("oos_logloss", "mean"),
            sideways_auc_mean=("sideways_auc", "mean"),
            bull_auc_mean=("bull_auc", "mean"),
            trades_mean=("trades", "mean"),
            fold_std_mean=("fold_auc_std", "mean"),
            ret_mean=("return_pct", "mean"),
            dd_mean=("max_drawdown_pct", "mean"),
        )
        .reset_index()
        .sort_values(
            ["auc_mean", "gap_mean", "sideways_auc_mean", "ll_mean"],
            ascending=[False, False, False, True],
        )
    )

    for _, row in grouped.iterrows():
        print(
            f"h={int(row['horizon_bars'])} thr={row['threshold']} | "
            f"runs={int(row['runs'])} | "
            f"auc_mean={row['auc_mean']:.4f} | "
            f"inv_mean={row['inv_mean']:.4f} | "
            f"gap_mean={row['gap_mean']:.4f} | "
            f"ll_mean={row['ll_mean']:.6f} | "
            f"sideways_auc_mean={row['sideways_auc_mean']:.4f} | "
            f"bull_auc_mean={row['bull_auc_mean']:.4f} | "
            f"trades_mean={row['trades_mean']:.1f} | "
            f"fold_std_mean={row['fold_std_mean']:.4f} | "
            f"ret_mean={row['ret_mean']:.2f}% | "
            f"dd_mean={row['dd_mean']:.2f}%"
        )
    print("================================\n")


def print_policy_search_leaderboard(policy_df: pd.DataFrame, top_n: int = 12) -> None:
    print("\n=== POLICY SEARCH LEADERBOARD ===")
    if policy_df.empty or "run_id" not in policy_df.columns:
        print("No policy rows available.")
        print("=================================\n")
        return

    winners = []
    for _, snapshot in policy_df.groupby("run_id", sort=False):
        best = select_best_policy_for_run(snapshot)
        if best is not None:
            winners.append(best.to_dict())

    if not winners:
        print("No policy winners found.")
        print("=================================\n")
        return

    x = pd.DataFrame(winners)
    x = x.sort_values(
        ["practicality_score", "trades", "return_pct", "profit_factor"],
        ascending=[False, False, False, False],
    ).head(top_n)

    for _, row in x.iterrows():
        print(
            f"run={row.get('run_id')} | "
            f"model={row.get('model', 'n/a')} | "
            f"h={int(row['horizon_bars'])} thr={row['threshold']} | "
            f"variant={row['variant']} | "
            f"score={row['practicality_score']:.1f} | "
            f"trades={int(row['trades'])} | "
            f"trades/yr={row['trades_per_year']:.1f} | "
            f"ret={row['return_pct']:.2f}% | "
            f"pf={row['profit_factor']:.3f} | "
            f"dd={row['max_drawdown_pct']:.2f}% | "
            f"fee_drag={row['fee_drag_return_pct']:.2f}%"
        )
    print("=================================\n")


def run_grid():
    """
    Runs a small label comparison grid.
    Diagnostics first. Do NOT optimize on PnL.
    """

    symbol = "ETH"
    interval = "1h"
    data_source = "binance_futures"
    lookback_weeks = 250

    grid = [
        ("logreg", 6, 0.0035),
        ("logreg", 6, 0.0040),
        ("logreg", 8, 0.0040),
        ("logreg", 8, 0.0050),
        ("logreg", 10, 0.0040),
        ("logreg", 12, 0.0040),
    ]

    total = len(grid)
    print(f"\nRunning label comparison grid: {total} runs\n")

    for run_idx, (model_type, horizon, threshold) in enumerate(grid, start=1):
        print("\n" + "=" * 60)
        print(f"Run {run_idx}/{total}")
        print(f"model_type={model_type}, horizon={horizon}, threshold={threshold}")
        print("=" * 60)

        try:
            run(
                symbol=symbol,
                interval=interval,
                lookback_weeks=lookback_weeks,
                data_source=data_source,
                model_type=model_type,
                override_horizon_bars=horizon,
                override_threshold=threshold,
                policy_run_set="focused",
                skip_ablation=True,
            )
            print_run_snapshot()

            exp = load_experiment_log()
            policy = load_policy_log()
            if exp.empty or policy.empty:
                continue

            exp_latest = exp.sort_values("timestamp", ascending=False).iloc[0]
            latest_run_id = str(exp_latest.get("run_id", ""))
            run_policy = policy[policy["run_id"].astype(str) == latest_run_id].copy()
            best_policy = select_best_policy_for_run(run_policy)
            if best_policy is None:
                continue

            sweep_row = {
                "timestamp": datetime.utcnow().isoformat(),
                "run_id": latest_run_id,
                "git_commit": exp_latest.get("git_commit", ""),
                "data_source": exp_latest.get("data_source", data_source),
                "symbol": exp_latest.get("symbol", symbol),
                "interval": exp_latest.get("interval", interval),
                "model": exp_latest.get("model", model_type),
                "lookback_weeks": exp_latest.get("lookback_weeks", lookback_weeks),
                "horizon_bars": exp_latest.get("horizon_bars", horizon),
                "threshold": exp_latest.get("threshold", threshold),
                "oos_auc": exp_latest.get("oos_auc"),
                "oos_auc_inverted": exp_latest.get("oos_auc_inverted"),
                "auc_gap": exp_latest.get("auc_gap"),
                "oos_logloss": exp_latest.get("oos_logloss"),
                "selected_variant": exp_latest.get("selected_variant", ""),
                "best_policy_variant": best_policy.get("variant"),
                "best_policy_practicality_score": best_policy.get("practicality_score"),
                "best_policy_return_pct": best_policy.get("return_pct"),
                "best_policy_profit_factor": best_policy.get("profit_factor"),
                "best_policy_max_drawdown_pct": best_policy.get("max_drawdown_pct"),
                "best_policy_trades": best_policy.get("trades"),
                "best_policy_trades_per_year": best_policy.get("trades_per_year"),
                "best_policy_avg_trade_duration_hours": best_policy.get("avg_trade_duration_hours"),
                "best_policy_fee_drag_return_pct": best_policy.get("fee_drag_return_pct"),
                "best_policy_short_thr": best_policy.get("short_thr"),
                "best_policy_short_entry_max_prob": best_policy.get("short_entry_max_prob"),
                "best_policy_min_hold_bars": best_policy.get("min_hold_bars"),
                "best_policy_require_above_ema50": best_policy.get("require_above_ema50"),
                "best_policy_min_price_vs_ema50": best_policy.get("min_price_vs_ema50"),
                "best_policy_max_vol_ratio": best_policy.get("max_vol_ratio"),
            }
            append_label_sweep_row(sweep_row)
            print(
                "Best practical policy -> "
                f"{best_policy.get('variant')} | "
                f"trades={int(best_policy.get('trades', 0))} | "
                f"trades/yr={float(best_policy.get('trades_per_year', float('nan'))):.1f} | "
                f"ret={float(best_policy.get('return_pct', float('nan'))):.2f}% | "
                f"pf={float(best_policy.get('profit_factor', float('nan'))):.3f} | "
                f"dd={float(best_policy.get('max_drawdown_pct', float('nan'))):.2f}%"
            )
        except Exception as e:
            print(f"❌ Run failed: {e}")

    df = load_experiment_log()
    policy = load_policy_log()
    leaderboard = make_research_leaderboard(df)
    print_research_leaderboard(leaderboard)
    print_label_comparison(df)
    print_policy_search_leaderboard(policy)


if __name__ == "__main__":
    start = datetime.utcnow()
    print(f"Started at {start}")

    run_grid()

    end = datetime.utcnow()
    print(f"\nFinished at {end}")
    print(f"Total duration: {end - start}")

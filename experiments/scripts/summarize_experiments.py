import math
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box
from src.backtests.run_ml_backtest import annotate_execution_policy_candidates

EXP_PATH = "experiments/experiment_log.csv"
FOLD_PATH = "experiments/fold_diagnostics.csv"
POLICY_PATH = "experiments/execution_policy_diagnostics.csv"
LIVE_POLICY_PATH = "experiments/live_candidate_policy.json"
LIVE_MANIFEST_PATH = "deployment/live_strategy_manifest.json"
CROSS_MARKET_PATH = "experiments/cross_market_diagnostics.csv"

console = Console()


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def fmt_num(x, decimals=3):
    if pd.isna(x):
        return "nan"
    return f"{x:.{decimals}f}"


def fmt_pct(x, decimals=2):
    if pd.isna(x):
        return "nan"
    return f"{x:.{decimals}f}%"


def style_auc(x):
    x = safe_float(x)
    if math.isnan(x):
        return ("nan", "dim")
    if x >= 0.55:
        return (f"{x:.4f}", "bold green")
    if x >= 0.52:
        return (f"{x:.4f}", "bold yellow")
    return (f"{x:.4f}", "bold red")


def style_inv_auc(x):
    x = safe_float(x)
    if math.isnan(x):
        return ("nan", "dim")
    if x <= 0.45:
        return (f"{x:.4f}", "bold green")
    if x <= 0.48:
        return (f"{x:.4f}", "bold yellow")
    return (f"{x:.4f}", "bold red")


def style_gap(auc, inv_auc):
    auc = safe_float(auc)
    inv_auc = safe_float(inv_auc)
    if math.isnan(auc) or math.isnan(inv_auc):
        return ("nan", "dim")
    gap = auc - inv_auc
    if gap >= 0.05:
        return (f"{gap:.4f}", "bold green")
    if gap >= 0.02:
        return (f"{gap:.4f}", "bold yellow")
    return (f"{gap:.4f}", "bold red")


def style_logloss(x):
    x = safe_float(x)
    if math.isnan(x):
        return ("nan", "dim")
    if x <= 0.69:
        return (f"{x:.6f}", "bold green")
    if x <= 0.72:
        return (f"{x:.6f}", "bold yellow")
    return (f"{x:.6f}", "bold red")


def style_return(x):
    x = safe_float(x)
    if math.isnan(x):
        return ("nan", "dim")
    if x > 15:
        return (fmt_pct(x), "bold green")
    if x > 0:
        return (fmt_pct(x), "bold yellow")
    return (fmt_pct(x), "bold red")


def style_dd(x):
    x = safe_float(x)
    if math.isnan(x):
        return ("nan", "dim")
    ax = abs(x)
    if ax <= 10:
        return (fmt_pct(x), "bold green")
    if ax <= 20:
        return (fmt_pct(x), "bold yellow")
    return (fmt_pct(x), "bold red")


def style_sharpe(x):
    x = safe_float(x)
    if math.isnan(x):
        return ("nan", "dim")
    if x >= 1.5:
        return (f"{x:.2f}", "bold green")
    if x >= 0.75:
        return (f"{x:.2f}", "bold yellow")
    return (f"{x:.2f}", "bold red")


def style_pf(x):
    x = safe_float(x)
    if math.isnan(x):
        return ("nan", "dim")
    if x >= 1.5:
        return (f"{x:.2f}", "bold green")
    if x >= 1.0:
        return (f"{x:.2f}", "bold yellow")
    return (f"{x:.2f}", "bold red")


def style_trades(x):
    x = safe_float(x)
    if math.isnan(x):
        return ("nan", "dim")
    if x >= 100:
        return (str(int(x)), "bold green")
    if x >= 30:
        return (str(int(x)), "bold yellow")
    return (str(int(x)), "bold red")


def style_score(x):
    x = safe_float(x)
    if math.isnan(x):
        return ("nan", "dim")
    if x >= 1.5:
        return (f"{x:.2f}", "bold green")
    if x >= 0.75:
        return (f"{x:.2f}", "bold yellow")
    return (f"{x:.2f}", "bold red")


def style_regime(x):
    x = str(x).lower()
    if x == "bull":
        return Text("bull", style="bold green")
    if x == "bear":
        return Text("bear", style="bold red")
    return Text("sideways", style="bold yellow")


def classify_strategy_mode(row) -> str:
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
    x["aligned_edge"] = x["oos_auc"] - 0.5
    x["inverse_edge"] = x["oos_auc_inverted"] - 0.5
    return x


def filter_active_baseline(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "is_active_baseline" not in df.columns:
        return df

    baseline = df[df["is_active_baseline"]].copy()
    return baseline if not baseline.empty else df


def style_strategy_mode(x):
    x = str(x).lower()
    if x == "short_downside_baseline":
        return Text("short/downside", style="bold green")
    if x == "long_inverse_experiment":
        return Text("long/inverse", style="bold yellow")
    if x == "other_labeled":
        return Text("other", style="bold magenta")
    return Text("legacy", style="dim")


def style_policy_status(x):
    x = str(x).lower()
    if x == "recommended":
        return Text("recommended", style="bold green")
    if x == "candidate":
        return Text("candidate", style="bold yellow")
    if x == "baseline":
        return Text("baseline", style="bold cyan")
    if x == "rejected":
        return Text("rejected", style="bold red")
    return Text(str(x), style="dim")


def load_policy_log() -> pd.DataFrame:
    try:
        policy = pd.read_csv(POLICY_PATH)
    except Exception:
        return pd.DataFrame()

    if policy.empty:
        return policy

    numeric_cols = [
        "horizon_bars", "threshold", "short_thr", "short_entry_max_prob", "exit_thr",
        "min_hold_bars", "max_hold_bars", "min_price_vs_ema50", "max_vol_ratio", "exit_price_vs_ema50", "stop_loss_pct", "return_pct", "max_drawdown_pct", "sharpe", "profit_factor",
        "trades", "exposure_pct", "buy_hold_return_pct", "commissions_paid",
        "commission_per_trade", "net_pnl_total", "net_pnl_per_trade",
        "fee_drag_return_pct", "pre_fee_return_pct_est", "pre_fee_pnl_per_trade_est",
        "avg_trade_duration_hours", "trades_per_year",
        "execution_quality_score",
    ]

    for col in numeric_cols:
        if col in policy.columns:
            policy[col] = pd.to_numeric(policy[col], errors="coerce")

    bool_cols = [
        "use_prev_bar_signal",
        "block_bull_regime",
        "sideways_only",
        "require_above_ema50",
        "exit_on_bull_regime",
        "is_current_policy_baseline",
        "passes_promotion_gate",
        "is_recommended_candidate",
    ]
    for col in bool_cols:
        if col in policy.columns:
            policy[col] = policy[col].map(lambda x: str(x).strip().lower() == "true")

    if "run_id" in policy.columns:
        recomputed = []
        for _, snapshot in policy.groupby("run_id", sort=False):
            recomputed.append(annotate_execution_policy_candidates(snapshot.copy()))
        if recomputed:
            policy = pd.concat(recomputed, ignore_index=True)

    return policy


def load_live_policy():
    try:
        with open(LIVE_POLICY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_live_manifest():
    try:
        with open(LIVE_MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def latest_policy_snapshot(policy: pd.DataFrame) -> pd.DataFrame:
    if policy.empty or "run_id" not in policy.columns:
        return policy

    latest_run_id = policy.sort_values("timestamp", ascending=False).iloc[0]["run_id"]
    return policy[policy["run_id"] == latest_run_id].copy()

def classify_signal_regime(row) -> str:
    auc = safe_float(row.get("oos_auc"))
    gap = safe_float(row.get("oos_auc") - row.get("oos_auc_inverted"))
    trades = safe_float(row.get("trades"))

    if math.isnan(auc) or math.isnan(gap) or math.isnan(trades):
        return "unknown"

    if trades < 30:
        return "too_sparse"

    if auc >= 0.54 and gap >= 0.08:
        return "strong"

    if auc >= 0.53 and gap >= 0.06:
        return "moderate"

    return "weak"


def style_signal_regime(x):
    x = str(x).lower()
    if x == "strong":
        return Text("strong", style="bold green")
    if x == "moderate":
        return Text("moderate", style="bold yellow")
    if x == "weak":
        return Text("weak", style="bold red")
    if x == "too_sparse":
        return Text("too_sparse", style="bold magenta")
    return Text("unknown", style="dim")

def make_run_table(row, title):
    table = Table(
        title=title,
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )

    table.add_column("Category", style="bold magenta", no_wrap=True)
    table.add_column("Metric", style="bold white")
    table.add_column("Value", style="white")

    auc_text, auc_style = style_auc(row.get("oos_auc"))
    inv_auc_text, inv_auc_style = style_inv_auc(row.get("oos_auc_inverted"))
    gap_text, gap_style = style_gap(row.get("oos_auc"), row.get("oos_auc_inverted"))
    ll_text, ll_style = style_logloss(row.get("oos_logloss"))
    ret_text, ret_style = style_return(row.get("return_pct"))
    dd_text, dd_style = style_dd(row.get("max_drawdown_pct"))
    sharpe_text, sharpe_style = style_sharpe(row.get("sharpe"))
    pf_text, pf_style = style_pf(row.get("profit_factor"))
    trades_text, trades_style = style_trades(row.get("trades"))
    score_text, score_style = style_score(row.get("score_ret_dd", float("nan")))

    table.add_row("Run", "Timestamp", str(row.get("timestamp", "")))
    table.add_row("Run", "Git Commit", str(row.get("git_commit", ""))[:12])
    table.add_row("Run", "Source", str(row.get("data_source", "unknown")))
    table.add_row("Run", "Market", f"{row.get('symbol', '')} {row.get('interval', '')}")
    table.add_row("Run", "Model", str(row.get("model", "")))
    table.add_row("Run", "Variant", str(row.get("selected_variant", "legacy_unknown")))
    table.add_row("Run", "Mode", style_strategy_mode(row.get("strategy_mode", "legacy_unknown")))
    table.add_row("Run", "Regime", style_regime(row.get("regime_tag", "unknown")))

    table.add_row("Config", "Lookback Weeks", str(int(row["lookback_weeks"])) if not pd.isna(row.get("lookback_weeks")) else "nan")
    table.add_row("Config", "Commission", str(row.get("commission", "")))
    table.add_row("Config", "Horizon Bars", str(int(row["horizon_bars"])) if not pd.isna(row.get("horizon_bars")) else "nan")
    table.add_row("Config", "Threshold", str(row.get("threshold", "")))
    if "strategy_short_entry_min_prob" in row.index:
        table.add_row(
            "Config",
            "Short Entry Min / Max",
            f"{fmt_num(row.get('strategy_short_entry_min_prob', float('nan')), 3)} / "
            f"{fmt_num(row.get('strategy_short_entry_max_prob', float('nan')), 3)}",
        )
    if "strategy_exit_prob" in row.index:
        table.add_row("Config", "Short Exit Prob", fmt_num(row.get("strategy_exit_prob", float("nan")), 3))
    if "strategy_min_hold_bars" in row.index:
        table.add_row("Config", "Min Hold Bars", str(int(row["strategy_min_hold_bars"])) if not pd.isna(row.get("strategy_min_hold_bars")) else "nan")
    if "strategy_max_hold_bars" in row.index:
        max_hold = row.get("strategy_max_hold_bars")
        max_hold_text = "none" if pd.isna(max_hold) or int(max_hold) == -1 else str(int(max_hold))
        table.add_row("Config", "Max Hold Bars", max_hold_text)
    if "strategy_min_price_vs_ema50" in row.index:
        min_p2ema = row.get("strategy_min_price_vs_ema50")
        min_p2ema_text = "none" if pd.isna(min_p2ema) or float(min_p2ema) == float("-inf") else fmt_num(min_p2ema, 4)
        table.add_row("Config", "Min Price vs EMA50", min_p2ema_text)
    if "strategy_max_vol_ratio" in row.index:
        max_vol_ratio = row.get("strategy_max_vol_ratio")
        max_vol_ratio_text = "none" if pd.isna(max_vol_ratio) or float(max_vol_ratio) == float("inf") else fmt_num(max_vol_ratio, 3)
        table.add_row("Config", "Max Vol Ratio", max_vol_ratio_text)
    if "strategy_exit_on_bull_regime" in row.index:
        table.add_row("Config", "Exit On Bull Regime", str(bool(row.get("strategy_exit_on_bull_regime", False))))
    if "strategy_exit_price_vs_ema50" in row.index:
        exit_p2ema = row.get("strategy_exit_price_vs_ema50")
        exit_p2ema_text = "none" if pd.isna(exit_p2ema) or float(exit_p2ema) == float("-inf") else fmt_num(exit_p2ema, 4)
        table.add_row("Config", "Exit Price vs EMA50", exit_p2ema_text)
    if "strategy_stop_loss_pct" in row.index:
        stop_loss = row.get("strategy_stop_loss_pct")
        stop_loss_text = "none" if pd.isna(stop_loss) or float(stop_loss) == -1.0 else fmt_num(stop_loss, 2)
        table.add_row("Config", "Stop Loss %", stop_loss_text)
    if "strategy_use_prev_bar_signal" in row.index:
        table.add_row("Config", "Use Prev Bar Signal", str(row.get("strategy_use_prev_bar_signal", "")))
    table.add_row(
        "Config",
        "Train / Test / Step",
        f"{int(row['train_size'])} / {int(row['test_size'])} / {int(row['step_size'])}"
        if not pd.isna(row.get("train_size")) else "nan",
    )
    table.add_row(
        "Config",
        "Purge / Embargo",
        f"{int(row['purge_size'])} / {int(row['embargo_size'])}"
        if not pd.isna(row.get("purge_size")) else "nan",
    )
    table.add_row(
        "Config",
        "Calibrate",
        f"{row.get('calibrate')} ({row.get('calibrator_method')}, frac={row.get('calibrator_val_frac')})",
    )

    table.add_row("Signal", "OOS AUC", Text(auc_text, style=auc_style))
    table.add_row("Signal", "OOS invAUC", Text(inv_auc_text, style=inv_auc_style))
    table.add_row("Signal", "AUC Gap", Text(gap_text, style=gap_style))
    table.add_row("Signal", "Aligned Edge", fmt_num(row.get("aligned_edge", float("nan")), 4))
    table.add_row("Signal", "OOS LogLoss", Text(ll_text, style=ll_style))

    table.add_row("Backtest", "Return", Text(ret_text, style=ret_style))
    table.add_row("Backtest", "Buy & Hold", fmt_pct(row.get("buy_hold_return_pct", float("nan"))))
    table.add_row("Backtest", "Return - B&H", fmt_pct(row.get("return_over_bh", float("nan"))))
    table.add_row("Backtest", "Max Drawdown", Text(dd_text, style=dd_style))
    table.add_row("Backtest", "Return / |DD|", Text(score_text, style=score_style))
    table.add_row("Backtest", "Sharpe", Text(sharpe_text, style=sharpe_style))
    table.add_row("Backtest", "Profit Factor", Text(pf_text, style=pf_style))
    table.add_row("Backtest", "Trades", Text(trades_text, style=trades_style))
    table.add_row("Backtest", "Exposure", fmt_pct(row.get("exposure_pct", float("nan"))))
    table.add_row("Backtest", "Commissions Paid", f"${fmt_num(row.get('commissions_paid', float('nan')), 2)}")
    table.add_row("Backtest", "Final Equity", f"${fmt_num(row.get('equity_final', float('nan')), 2)}")
    table.add_row("Backtest", "Rows Backtest", str(int(row["rows_backtest"])) if not pd.isna(row.get("rows_backtest")) else "nan")

    return table


def make_dashboard_freshness_table(exp, live_policy, live_manifest):
    table = Table(
        title="Dashboard Freshness",
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )

    table.add_column("Field", style="bold white")
    table.add_column("Value", style="white")

    exp_run_id = str(exp.iloc[0].get("run_id", "missing")) if exp is not None and not exp.empty else "missing"
    exp_commit = str(exp.iloc[0].get("git_commit", "missing"))[:12] if exp is not None and not exp.empty else "missing"
    live_run_id = str((live_policy or {}).get("run_id", "missing"))
    live_commit = str((live_policy or {}).get("git_commit", "missing"))[:12]
    manifest_run_id = str((live_manifest or {}).get("run_id", "missing"))
    manifest_commit = str((live_manifest or {}).get("git_commit", "missing"))[:12]

    table.add_row("Latest Experiment Log Run", f"{exp_run_id} / {exp_commit}")
    table.add_row("Live Candidate Artifact Run", f"{live_run_id} / {live_commit}")
    table.add_row("Live Manifest Run", f"{manifest_run_id} / {manifest_commit}")

    if exp_run_id == live_run_id and exp_commit == live_commit:
        table.add_row("Status", "in sync")
    else:
        table.add_row("Status", "live artifacts and experiment log are from different runs")

    return table


def make_fold_summary_table(folds: pd.DataFrame):
    table = Table(
        title="Fold Diagnostics Summary",
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )

    table.add_column("Run ID", style="bold white")
    table.add_column("Folds", justify="right")
    table.add_column("Mean AUC", justify="right")
    table.add_column("Min AUC", justify="right")
    table.add_column("Median AUC", justify="right")
    table.add_column("Max AUC", justify="right")
    table.add_column("AUC<0.50", justify="right")
    table.add_column("AUC>0.55", justify="right")
    table.add_column("Mean LogLoss", justify="right")
    table.add_column("Mean PosRate", justify="right")

    if folds.empty:
        table.add_row("No folds found", "-", "-", "-", "-", "-", "-", "-", "-", "-")
        return table

    grouped = (
        folds.groupby("run_id")
        .agg(
            folds=("fold_id", "count"),
            auc_mean=("auc", "mean"),
            auc_min=("auc", "min"),
            auc_median=("auc", "median"),
            auc_max=("auc", "max"),
            auc_lt_050=("auc", lambda s: int((s < 0.50).sum())),
            auc_gt_055=("auc", lambda s: int((s > 0.55).sum())),
            logloss_mean=("logloss", "mean"),
            pos_rate_mean=("pos_rate", "mean"),
        )
        .reset_index()
        .sort_values("run_id", ascending=False)
    )

    for _, row in grouped.iterrows():
        auc_mean_text, auc_mean_style = style_auc(row["auc_mean"])
        auc_min_text, auc_min_style = style_auc(row["auc_min"])
        auc_median_text, auc_median_style = style_auc(row["auc_median"])
        auc_max_text, auc_max_style = style_auc(row["auc_max"])
        ll_text, ll_style = style_logloss(row["logloss_mean"])

        table.add_row(
            str(row["run_id"]),
            str(int(row["folds"])),
            Text(auc_mean_text, style=auc_mean_style),
            Text(auc_min_text, style=auc_min_style),
            Text(auc_median_text, style=auc_median_style),
            Text(auc_max_text, style=auc_max_style),
            str(int(row["auc_lt_050"])),
            str(int(row["auc_gt_055"])),
            Text(ll_text, style=ll_style),
            fmt_num(row["pos_rate_mean"], 4),
        )

    return table


def make_signal_leaderboard_table(df: pd.DataFrame, title: str, top_n: int = 10, min_trades: int = 30):
    table = Table(
        title=title,
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=False,
        expand=True,
    )

    table.add_column("Timestamp", style="white")
    table.add_column("Source", style="bold white")
    table.add_column("Model", style="bold white")
    table.add_column("Mode", style="bold white")
    table.add_column("Market", style="bold white")
    table.add_column("Horizon", justify="right")
    table.add_column("Threshold", justify="right")
    table.add_column("AUC", justify="right")
    table.add_column("invAUC", justify="right")
    table.add_column("Gap", justify="right")
    table.add_column("LogLoss", justify="right")
    table.add_column("Trades", justify="right")

    if df.empty:
        table.add_row("No data", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-")
        return table

    filtered = filter_active_baseline(df.copy())
    filtered = filtered[filtered["trades"].fillna(0) >= min_trades].copy()
    if filtered.empty:
        table.add_row("No rows pass min_trades filter", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-")
        return table

    filtered["auc_gap"] = filtered["oos_auc"] - filtered["oos_auc_inverted"]
    ranked = filtered.sort_values(
        ["oos_auc", "auc_gap", "oos_logloss"],
        ascending=[False, False, True],
    ).head(top_n)

    for _, row in ranked.iterrows():
        auc_text, auc_style = style_auc(row["oos_auc"])
        inv_auc_text, inv_auc_style = style_inv_auc(row["oos_auc_inverted"])
        gap_text, gap_style = style_gap(row["oos_auc"], row["oos_auc_inverted"])
        ll_text, ll_style = style_logloss(row["oos_logloss"])
        trades_text, trades_style = style_trades(row["trades"])

        table.add_row(
            str(row["timestamp"]),
            str(row.get("data_source", "unknown")),
            str(row.get("model", "")),
            str(row.get("strategy_mode", "legacy_unknown")),
            f"{row['symbol']} {row['interval']}",
            str(int(row["horizon_bars"])),
            str(row["threshold"]),
            Text(auc_text, style=auc_style),
            Text(inv_auc_text, style=inv_auc_style),
            Text(gap_text, style=gap_style),
            Text(ll_text, style=ll_style),
            Text(trades_text, style=trades_style),
        )

    return table


def make_backtest_leaderboard_table(df: pd.DataFrame, title: str, sort_col: str, ascending: bool = False, top_n: int = 10, min_trades: int = 30):
    table = Table(
        title=title,
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=False,
        expand=True,
    )

    table.add_column("Timestamp", style="white")
    table.add_column("Source", style="bold white")
    table.add_column("Model", style="bold white")
    table.add_column("Mode", style="bold white")
    table.add_column("Market", style="bold white")
    table.add_column("Horizon", justify="right")
    table.add_column("Threshold", justify="right")
    table.add_column("Return", justify="right")
    table.add_column("B&H", justify="right")
    table.add_column("R-|DD|", justify="right")
    table.add_column("Sharpe", justify="right")
    table.add_column("PF", justify="right")
    table.add_column("Trades", justify="right")

    if df.empty:
        table.add_row("No data", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-")
        return table

    filtered = filter_active_baseline(df.copy())
    filtered = filtered[filtered["trades"].fillna(0) >= min_trades].copy()
    if filtered.empty:
        table.add_row("No rows pass min_trades filter", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-")
        return table

    ranked = filtered.sort_values(sort_col, ascending=ascending).head(top_n)

    for _, row in ranked.iterrows():
        ret_text, ret_style = style_return(row["return_pct"])
        sharpe_text, sharpe_style = style_sharpe(row["sharpe"])
        pf_text, pf_style = style_pf(row["profit_factor"])
        trades_text, trades_style = style_trades(row["trades"])
        score_text, score_style = style_score(row.get("score_ret_dd", float("nan")))

        table.add_row(
            str(row["timestamp"]),
            str(row.get("data_source", "unknown")),
            str(row.get("model", "")),
            str(row.get("strategy_mode", "legacy_unknown")),
            f"{row['symbol']} {row['interval']}",
            str(int(row["horizon_bars"])),
            str(row["threshold"]),
            Text(ret_text, style=ret_style),
            fmt_pct(row.get("buy_hold_return_pct", float("nan"))),
            Text(score_text, style=score_style),
            Text(sharpe_text, style=sharpe_style),
            Text(pf_text, style=pf_style),
            Text(trades_text, style=trades_style),
        )

    return table


def make_research_focus_table(df: pd.DataFrame):
    table = Table(
        title="Research Focus: What Matters Next",
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )

    table.add_column("Priority", style="bold magenta", no_wrap=True)
    table.add_column("Metric", style="bold white")
    table.add_column("Value", style="white")

    if df.empty:
        table.add_row("No data", "-", "-")
        return table

    filtered = filter_active_baseline(df)
    filtered = filtered[filtered["trades"].fillna(0) >= 30].copy()
    if filtered.empty:
        filtered = filter_active_baseline(df.copy())

    filtered["auc_gap"] = filtered["oos_auc"] - filtered["oos_auc_inverted"]

    best_signal = filtered.sort_values(
        ["oos_auc", "auc_gap", "oos_logloss"],
        ascending=[False, False, True],
    ).iloc[0]

    table.add_row("Best signal", "Timestamp", str(best_signal["timestamp"]))
    table.add_row("Best signal", "Source", str(best_signal.get("data_source", "unknown")))
    table.add_row("Best signal", "Model", str(best_signal.get("model", "")))
    table.add_row("Best signal", "Market", f"{best_signal['symbol']} {best_signal['interval']}")
    table.add_row("Best signal", "Horizon / Threshold", f"{int(best_signal['horizon_bars'])} / {best_signal['threshold']}")
    table.add_row("Best signal", "OOS AUC", style_auc(best_signal["oos_auc"])[0])
    table.add_row("Best signal", "invAUC", style_inv_auc(best_signal["oos_auc_inverted"])[0])
    table.add_row("Best signal", "AUC Gap", style_gap(best_signal["oos_auc"], best_signal["oos_auc_inverted"])[0])
    table.add_row("Best signal", "LogLoss", style_logloss(best_signal["oos_logloss"])[0])
    table.add_row("Best signal", "Variant", str(best_signal.get("selected_variant", "legacy_unknown")))
    table.add_row("Best signal", "Mode", str(best_signal.get("strategy_mode", "legacy_unknown")))
    table.add_row("Best signal", "Aligned Edge", fmt_num(best_signal.get("aligned_edge", float("nan")), 4))
    table.add_row("Best signal", "Trades", str(int(best_signal["trades"])))

    return table

def make_best_signal_by_regime_table(df: pd.DataFrame):
    table = Table(
        title="Best Signal by Regime Bucket",
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )

    table.add_column("Regime", style="bold magenta")
    table.add_column("Timestamp", style="white")
    table.add_column("Model", style="bold white")
    table.add_column("Mode", style="bold white")
    table.add_column("Market", style="bold white")
    table.add_column("Horizon", justify="right")
    table.add_column("Threshold", justify="right")
    table.add_column("AUC", justify="right")
    table.add_column("invAUC", justify="right")
    table.add_column("Gap", justify="right")
    table.add_column("LogLoss", justify="right")
    table.add_column("Trades", justify="right")

    if df.empty:
        table.add_row("No data", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-")
        return table

    x = filter_active_baseline(df.copy())
    x["auc_gap"] = x["oos_auc"] - x["oos_auc_inverted"]
    x["signal_regime"] = x.apply(classify_signal_regime, axis=1)

    for regime in ["strong", "moderate", "weak", "too_sparse"]:
        bucket = x[x["signal_regime"] == regime].copy()
        if bucket.empty:
            table.add_row(regime, "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-")
            continue

        best = bucket.sort_values(
            ["oos_auc", "auc_gap", "oos_logloss"],
            ascending=[False, False, True],
        ).iloc[0]

        auc_text, auc_style = style_auc(best["oos_auc"])
        inv_auc_text, inv_auc_style = style_inv_auc(best["oos_auc_inverted"])
        gap_text, gap_style = style_gap(best["oos_auc"], best["oos_auc_inverted"])
        ll_text, ll_style = style_logloss(best["oos_logloss"])
        trades_text, trades_style = style_trades(best["trades"])

        table.add_row(
            regime,
            str(best["timestamp"]),
            str(best.get("model", "")),
            str(best.get("strategy_mode", "legacy_unknown")),
            f"{best['symbol']} {best['interval']}",
            str(int(best["horizon_bars"])),
            str(best["threshold"]),
            Text(auc_text, style=auc_style),
            Text(inv_auc_text, style=inv_auc_style),
            Text(gap_text, style=gap_style),
            Text(ll_text, style=ll_style),
            Text(trades_text, style=trades_style),
        )

    return table


def make_execution_policy_summary_table(policy: pd.DataFrame):
    table = Table(
        title="Execution Policy Promotion",
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )

    table.add_column("Role", style="bold magenta", no_wrap=True)
    table.add_column("Metric", style="bold white")
    table.add_column("Value", style="white")

    policy_latest = latest_policy_snapshot(policy)

    if policy_latest.empty:
        table.add_row("No data", "-", "-")
        return table

    baseline = policy_latest[policy_latest["promotion_status"] == "baseline"]
    recommended = policy_latest[policy_latest["promotion_status"] == "recommended"]

    if baseline.empty:
        table.add_row("Baseline", "Status", "missing")
        return table

    b = baseline.iloc[0]
    table.add_row("Baseline", "Variant", str(b["variant"]))
    table.add_row("Baseline", "Hold / Band", f"{int(b['min_hold_bars'])} / {fmt_num(b['short_thr'], 2)}-{fmt_num(b['short_entry_max_prob'], 2)}")
    table.add_row("Baseline", "Trades / Year", fmt_num(b["trades_per_year"], 1))
    table.add_row("Baseline", "Profit Factor", style_pf(b["profit_factor"])[0])
    table.add_row("Baseline", "Max Drawdown", style_dd(b["max_drawdown_pct"])[0])

    if recommended.empty:
        table.add_row("Recommended", "Status", "none")
        return table

    r = recommended.iloc[0]
    table.add_row("Recommended", "Variant", str(r["variant"]))
    table.add_row("Recommended", "Hold / Band", f"{int(r['min_hold_bars'])} / {fmt_num(r['short_thr'], 2)}-{fmt_num(r['short_entry_max_prob'], 2)}")
    table.add_row("Recommended", "Status", style_policy_status(r["promotion_status"]))
    table.add_row("Recommended", "Trades / Year", fmt_num(r["trades_per_year"], 1))
    table.add_row("Recommended", "Profit Factor", style_pf(r["profit_factor"])[0])
    table.add_row("Recommended", "Max Drawdown", style_dd(r["max_drawdown_pct"])[0])
    table.add_row("Recommended", "Return", style_return(r["return_pct"])[0])

    return table


def make_live_candidate_table(live_policy):
    table = Table(
        title="Current Live Candidate",
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )

    table.add_column("Field", style="bold white")
    table.add_column("Value", style="white")

    if not live_policy:
        table.add_row("Status", "missing")
        return table

    candidate = live_policy.get("current_live_candidate") or {}
    metrics = candidate.get("metrics") or {}
    params = candidate.get("params") or {}

    table.add_row("Source", str(live_policy.get("current_live_candidate_source", "unknown")))
    table.add_row("Variant", str(candidate.get("variant", "missing")))
    table.add_row("Execution / Label", f"{live_policy.get('execution_side', 'unknown')} / {live_policy.get('label_target', 'unknown')}")
    table.add_row("Hold / Band", f"{params.get('min_hold_bars', 'nan')} / {fmt_num(safe_float(params.get('short_thr')), 2)}-{fmt_num(safe_float(params.get('short_entry_max_prob')), 2)}")
    table.add_row("Trades / Year", fmt_num(safe_float(metrics.get("trades_per_year")), 1))
    table.add_row("Avg Hold h", fmt_num(safe_float(metrics.get("avg_trade_duration_hours")), 1))
    table.add_row("Profit Factor", style_pf(metrics.get("profit_factor"))[0])
    table.add_row("Max Drawdown", style_dd(metrics.get("max_drawdown_pct"))[0])
    table.add_row("Return", style_return(metrics.get("return_pct"))[0])
    table.add_row("Pre-Fee Return est", fmt_pct(safe_float(metrics.get("pre_fee_return_pct_est")), 2))
    table.add_row("Net / Trade", f"${fmt_num(safe_float(metrics.get('net_pnl_per_trade')), 2)}")
    table.add_row("Pre-Fee / Trade est", f"${fmt_num(safe_float(metrics.get('pre_fee_pnl_per_trade_est')), 2)}")
    table.add_row("Fee Drag", fmt_pct(safe_float(metrics.get("fee_drag_return_pct")), 2))
    table.add_row("Promotion Gate", "passed" if live_policy.get("promotion_gate_has_recommendation") else "baseline fallback")
    table.add_row("Run / Commit", f"{live_policy.get('run_id', 'unknown')} / {str(live_policy.get('git_commit', 'unknown'))[:12]}")

    evidence = live_policy.get("promotion_evidence") or {}
    cost_resilience = live_policy.get("execution_cost_resilience") or {}
    temporal_stability = live_policy.get("temporal_stability") or {}
    recent_window_robustness = live_policy.get("recent_window_robustness") or {}
    if evidence:
        table.add_row("Score Delta", fmt_num(safe_float(evidence.get("execution_quality_score_delta")), 1))
        table.add_row("PF Delta", fmt_num(safe_float(evidence.get("profit_factor_delta")), 3))
        table.add_row("DD Delta", fmt_pct(safe_float(evidence.get("max_drawdown_pct_delta")), 2))
    if cost_resilience:
        if cost_resilience.get("available", True):
            table.add_row("Cost Resilience", "passed" if cost_resilience.get("passes") else "failed")
            table.add_row("Cost Stress Max", f"{cost_resilience.get('stress_window_max_multiplier', 'nan')}x")
        else:
            table.add_row("Cost Resilience", "not tested for current candidate")
    if temporal_stability:
        if temporal_stability.get("available", False):
            table.add_row("Temporal Stability", "available")
            table.add_row("Stable Segments +", fmt_num(safe_float(temporal_stability.get("positive_segment_share")) * 100.0, 1) + "%")
            table.add_row("Stable Segments >=0", fmt_num(safe_float(temporal_stability.get("non_negative_segment_share")) * 100.0, 1) + "%")
            table.add_row("Worst Segment Return", fmt_pct(safe_float(temporal_stability.get("worst_segment_return_pct")), 2))
            table.add_row("Worst Segment DD", fmt_pct(safe_float(temporal_stability.get("worst_segment_drawdown_pct")), 2))
        else:
            table.add_row("Temporal Stability", "not available")
    if recent_window_robustness:
        if recent_window_robustness.get("available", False):
            table.add_row("Recent Robustness", "available")
            table.add_row("Recent Min Return", fmt_pct(safe_float(recent_window_robustness.get("min_window_return_pct")), 2))
            table.add_row("Recent Min PF", fmt_num(safe_float(recent_window_robustness.get("min_window_profit_factor")), 3))
        else:
            table.add_row("Recent Robustness", "not available")

    return table


def make_live_manifest_table(live_manifest):
    table = Table(
        title="Live Strategy Manifest",
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )

    table.add_column("Field", style="bold white")
    table.add_column("Value", style="white")

    if not live_manifest:
        table.add_row("Status", "missing")
        return table

    runtime = live_manifest.get("runtime_params", {})
    validation = live_manifest.get("validation_metrics", {})
    blockers = live_manifest.get("deployment_blockers", [])
    cost_resilience = live_manifest.get("execution_cost_resilience") or {}
    temporal_stability = live_manifest.get("temporal_stability") or {}
    recent_window_robustness = live_manifest.get("recent_window_robustness") or {}

    table.add_row("Variant", str(live_manifest.get("variant", "missing")))
    table.add_row("Strategy", str(live_manifest.get("strategy_name", "missing")))
    table.add_row("Execution / Label", f"{live_manifest.get('execution_side', 'unknown')} / {live_manifest.get('label_target', 'unknown')}")
    table.add_row("Symbol / Interval", f"{live_manifest.get('symbol', '')} / {live_manifest.get('interval', '')}")
    table.add_row("Promotion Source", str(live_manifest.get("promotion_source", "unknown")))
    table.add_row("Promotion Gate", "passed" if live_manifest.get("promotion_gate_passed") else "fallback")
    table.add_row("Deployment Status", str(live_manifest.get("deployment_status", "unknown")))
    table.add_row("Trade Enabled", str(live_manifest.get("trade_enabled", False)))
    if cost_resilience:
        if cost_resilience.get("available", True):
            table.add_row("Cost Resilience", "passed" if cost_resilience.get("passes") else "failed")
            table.add_row("Cost Stress Max", f"{cost_resilience.get('stress_window_max_multiplier', 'nan')}x")
        else:
            table.add_row("Cost Resilience", "not tested for current candidate")
    if temporal_stability:
        if temporal_stability.get("available", False):
            table.add_row("Temporal Stability", "available")
            table.add_row("Stable Segments +", fmt_num(safe_float(temporal_stability.get("positive_segment_share")) * 100.0, 1) + "%")
            table.add_row("Stable Segments >=0", fmt_num(safe_float(temporal_stability.get("non_negative_segment_share")) * 100.0, 1) + "%")
            table.add_row("Worst Segment Return", fmt_pct(safe_float(temporal_stability.get("worst_segment_return_pct")), 2))
            table.add_row("Worst Segment DD", fmt_pct(safe_float(temporal_stability.get("worst_segment_drawdown_pct")), 2))
        else:
            table.add_row("Temporal Stability", "not available")
    if recent_window_robustness:
        if recent_window_robustness.get("available", False):
            table.add_row("Recent Robustness", "available")
            table.add_row("Recent Min Return", fmt_pct(safe_float(recent_window_robustness.get("min_window_return_pct")), 2))
            table.add_row("Recent Min PF", fmt_num(safe_float(recent_window_robustness.get("min_window_profit_factor")), 3))
        else:
            table.add_row("Recent Robustness", "not available")
    table.add_row("Entry Min / Max", f"{fmt_num(safe_float(runtime.get('short_thr')), 3)} / {fmt_num(safe_float(runtime.get('short_entry_max_prob')), 3)}")
    max_hold = runtime.get("max_hold_bars", -1)
    max_hold_text = "none" if safe_float(max_hold) == -1 else str(max_hold)
    table.add_row("Exit / Hold", f"{fmt_num(safe_float(runtime.get('exit_thr')), 3)} / {runtime.get('min_hold_bars', 'nan')}")
    table.add_row("Max Hold Bars", max_hold_text)
    table.add_row("Min Price vs EMA50", fmt_num(safe_float(runtime.get('min_price_vs_ema50')), 4))
    max_vol_ratio = safe_float(runtime.get("max_vol_ratio"))
    table.add_row("Max Vol Ratio", "none" if max_vol_ratio == float("inf") else fmt_num(max_vol_ratio, 3))
    exit_p2ema = safe_float(runtime.get("exit_price_vs_ema50"))
    table.add_row("Exit Price vs EMA50", "none" if exit_p2ema == float("-inf") else fmt_num(exit_p2ema, 4))
    stop_loss = safe_float(runtime.get("stop_loss_pct"))
    table.add_row("Stop Loss %", "none" if stop_loss == -1.0 else fmt_num(stop_loss, 2))
    table.add_row(
        "Prev / Block / EMA / ExitBull",
        f"{runtime.get('use_prev_bar_signal')} / {runtime.get('block_bull_regime')} / {runtime.get('require_above_ema50', False)} / {runtime.get('exit_on_bull_regime', False)}",
    )
    table.add_row("Trades / Year", fmt_num(safe_float(validation.get("trades_per_year")), 1))
    table.add_row("Profit Factor", style_pf(validation.get("profit_factor"))[0])
    table.add_row("Max Drawdown", style_dd(validation.get("max_drawdown_pct"))[0])
    table.add_row("Return", style_return(validation.get("return_pct"))[0])
    table.add_row("Pre-Fee Return est", fmt_pct(safe_float(validation.get("pre_fee_return_pct_est")), 2))
    table.add_row("Net / Trade", f"${fmt_num(safe_float(validation.get('net_pnl_per_trade')), 2)}")
    table.add_row("Pre-Fee / Trade est", f"${fmt_num(safe_float(validation.get('pre_fee_pnl_per_trade_est')), 2)}")
    table.add_row("Fee Drag", fmt_pct(safe_float(validation.get("fee_drag_return_pct")), 2))
    table.add_row("Run / Commit", f"{live_manifest.get('run_id', 'unknown')} / {str(live_manifest.get('git_commit', 'unknown'))[:12]}")
    if blockers:
        table.add_row("Deployment Blockers", "\n".join(blockers))

    return table


def make_cross_market_table(cross_market: pd.DataFrame):
    table = Table(
        title="Cross-Market Portability",
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )
    table.add_column("Market", style="bold white")
    table.add_column("Source", style="white")
    table.add_column("AUC", justify="right")
    table.add_column("Return", justify="right")
    table.add_column("PF", justify="right")
    table.add_column("DD", justify="right")
    table.add_column("Trades/Yr", justify="right")
    table.add_column("Seg >=0", justify="right")
    table.add_column("Recent Min Ret", justify="right")
    table.add_column("Recent Min PF", justify="right")

    if cross_market is None or cross_market.empty:
        table.add_row("missing", "-", "-", "-", "-", "-", "-", "-", "-", "-")
        return table

    latest = cross_market.copy()
    sort_cols = [c for c in ["timestamp", "run_id"] if c in latest.columns]
    if sort_cols:
        latest = latest.sort_values(sort_cols)
    group_cols = [c for c in ["symbol", "data_source", "interval", "lookback_weeks"] if c in latest.columns]
    if group_cols:
        latest = latest.groupby(group_cols, as_index=False, sort=False).tail(1)
    latest = latest.sort_values(["symbol", "data_source"], ascending=[True, True])

    for _, row in latest.iterrows():
        table.add_row(
            str(row.get("symbol", "")),
            str(row.get("data_source", "")),
            style_auc(row.get("oos_auc"))[0],
            style_return(row.get("return_pct"))[0],
            style_pf(row.get("profit_factor"))[0],
            style_dd(row.get("max_drawdown_pct"))[0],
            fmt_num(safe_float(row.get("trades_per_year")), 1),
            fmt_num(safe_float(row.get("non_negative_segment_share")) * 100.0, 1) + "%",
            fmt_pct(safe_float(row.get("recent_min_return_pct")), 2),
            fmt_num(safe_float(row.get("recent_min_profit_factor")), 3),
        )
    return table


def make_execution_policy_table(policy: pd.DataFrame):
    table = Table(
        title="Execution Policy Leaderboard",
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=False,
        expand=True,
    )

    table.add_column("Variant", style="bold white")
    table.add_column("Status", style="bold white")
    table.add_column("Hold", justify="right")
    table.add_column("Band", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Return", justify="right")
    table.add_column("Trades/Yr", justify="right")
    table.add_column("Comm/Trade", justify="right")
    table.add_column("Avg Hold h", justify="right")
    table.add_column("PF", justify="right")
    table.add_column("DD", justify="right")

    policy_latest = latest_policy_snapshot(policy)

    if policy_latest.empty:
        table.add_row("No data", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-")
        return table

    policy_latest = policy_latest.sort_values(
        ["execution_quality_score", "profit_factor", "trades_per_year"],
        ascending=[False, False, True],
    )

    for _, row in policy_latest.iterrows():
        pf_text, pf_style = style_pf(row["profit_factor"])
        dd_text, dd_style = style_dd(row["max_drawdown_pct"])
        table.add_row(
            str(row["variant"]),
            style_policy_status(row.get("promotion_status", "unknown")),
            str(int(row["min_hold_bars"])),
            f"{fmt_num(row['short_thr'], 2)}-{fmt_num(row['short_entry_max_prob'], 2)}",
            fmt_num(row["execution_quality_score"], 1),
            style_return(row["return_pct"])[0],
            fmt_num(row["trades_per_year"], 1),
            f"${fmt_num(row['commission_per_trade'], 2)}",
            fmt_num(row["avg_trade_duration_hours"], 1),
            Text(pf_text, style=pf_style),
            Text(dd_text, style=dd_style),
        )

    return table

def make_signal_leaderboard_for_regime(df: pd.DataFrame, regime: str, top_n: int = 5, min_trades: int = 30):
    title = f"Signal Leaderboard: {regime} regime"

    table = Table(
        title=title,
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=False,
        expand=True,
    )

    table.add_column("Timestamp", style="white")
    table.add_column("Source", style="bold white")
    table.add_column("Model", style="bold white")
    table.add_column("Mode", style="bold white")
    table.add_column("Market", style="bold white")
    table.add_column("Horizon", justify="right")
    table.add_column("Threshold", justify="right")
    table.add_column("AUC", justify="right")
    table.add_column("invAUC", justify="right")
    table.add_column("Gap", justify="right")
    table.add_column("LogLoss", justify="right")
    table.add_column("Trades", justify="right")

    if df.empty:
        table.add_row("No data", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-")
        return table

    x = filter_active_baseline(df.copy())
    x["auc_gap"] = x["oos_auc"] - x["oos_auc_inverted"]
    x["signal_regime"] = x.apply(classify_signal_regime, axis=1)
    x = x[(x["trades"].fillna(0) >= min_trades) & (x["signal_regime"] == regime)].copy()

    if x.empty:
        table.add_row("No rows", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-")
        return table

    ranked = x.sort_values(
        ["oos_auc", "auc_gap", "oos_logloss"],
        ascending=[False, False, True],
    ).head(top_n)

    for _, row in ranked.iterrows():
        auc_text, auc_style = style_auc(row["oos_auc"])
        inv_auc_text, inv_auc_style = style_inv_auc(row["oos_auc_inverted"])
        gap_text, gap_style = style_gap(row["oos_auc"], row["oos_auc_inverted"])
        ll_text, ll_style = style_logloss(row["oos_logloss"])
        trades_text, trades_style = style_trades(row["trades"])

        table.add_row(
            str(row["timestamp"]),
            str(row.get("data_source", "unknown")),
            str(row.get("model", "")),
            str(row.get("strategy_mode", "legacy_unknown")),
            f"{row['symbol']} {row['interval']}",
            str(int(row["horizon_bars"])),
            str(row["threshold"]),
            Text(auc_text, style=auc_style),
            Text(inv_auc_text, style=inv_auc_style),
            Text(gap_text, style=gap_style),
            Text(ll_text, style=ll_style),
            Text(trades_text, style=trades_style),
        )

    return table

def export_html_dashboard(exp: pd.DataFrame, policy=None, live_policy=None, live_manifest=None):
    import os
    import webbrowser

    os.makedirs("experiments/reports", exist_ok=True)
    path = "experiments/reports/dashboard.html"

    df = exp.copy()
    policy = pd.DataFrame() if policy is None else policy.copy()

    df = annotate_experiment_semantics(df)

    # core metrics
    df["auc_gap"] = df["oos_auc"] - df["oos_auc_inverted"]
    df["signal_regime"] = df.apply(classify_signal_regime, axis=1)

    df = df.sort_values("timestamp", ascending=False).reset_index(drop=True)

    def color(val, good, mid):
        if pd.isna(val):
            return "gray"
        if val >= good:
            return "limegreen"
        if val >= mid:
            return "orange"
        return "red"

    def color_inv(val, good, mid):
        if pd.isna(val):
            return "gray"
        if val <= good:
            return "limegreen"
        if val <= mid:
            return "orange"
        return "red"

    def regime_html(x):
        x = str(x).lower()
        if x == "strong":
            return "<span style='color:limegreen;font-weight:bold;'>strong</span>"
        if x == "moderate":
            return "<span style='color:orange;font-weight:bold;'>moderate</span>"
        if x == "weak":
            return "<span style='color:red;font-weight:bold;'>weak</span>"
        if x == "too_sparse":
            return "<span style='color:magenta;font-weight:bold;'>too_sparse</span>"
        return "<span style='color:gray;'>unknown</span>"

    def fmt_int(x):
        if pd.isna(x):
            return "nan"
        return str(int(x))

    def fmt_float(x, decimals=4):
        if pd.isna(x):
            return "nan"
        return f"{x:.{decimals}f}"

    def fmt_pct_html(x, decimals=2):
        if pd.isna(x):
            return "nan"
        return f"{x:.{decimals}f}%"

    def row_html(row):
        return f"""
        <tr>
            <td>{row.get('timestamp', '')}</td>
            <td>{row.get('data_source', 'unknown')}</td>
            <td>{row.get('model', '')}</td>
            <td>{row.get('strategy_mode', 'legacy_unknown')}</td>
            <td>{row.get('symbol', '')} {row.get('interval', '')}</td>
            <td>{fmt_int(row.get('horizon_bars'))}</td>
            <td>{row.get('threshold', 'nan')}</td>
            <td>{regime_html(row.get('signal_regime', 'unknown'))}</td>

            <td style='color:{color(row.get("oos_auc"), 0.55, 0.52)}'>{fmt_float(row.get("oos_auc"), 4)}</td>
            <td style='color:{color_inv(row.get("oos_auc_inverted"), 0.45, 0.48)}'>{fmt_float(row.get("oos_auc_inverted"), 4)}</td>
            <td style='color:{color(row.get("auc_gap"), 0.05, 0.02)}'>{fmt_float(row.get("auc_gap"), 4)}</td>
            <td>{fmt_float(row.get("aligned_edge"), 4)}</td>

            <td style='color:{color(-row.get("oos_logloss") if not pd.isna(row.get("oos_logloss")) else float("nan"), -0.69, -0.72)}'>{fmt_float(row.get("oos_logloss"), 4)}</td>

            <td style='color:{color(row.get("return_pct"), 15, 0)}'>{fmt_pct_html(row.get("return_pct"), 2)}</td>
            <td style='color:{color(-abs(row.get("max_drawdown_pct")) if not pd.isna(row.get("max_drawdown_pct")) else float("nan"), -10, -20)}'>{fmt_pct_html(row.get("max_drawdown_pct"), 2)}</td>

            <td>{fmt_int(row.get("trades"))}</td>
        </tr>
        """

    def make_table(title, df_slice, empty_msg="No rows"):
        if df_slice.empty:
            rows = f"""
            <tr>
                <td colspan="16" style="text-align:center;color:gray;">{empty_msg}</td>
            </tr>
            """
        else:
            rows = "".join([row_html(r) for _, r in df_slice.iterrows()])

        return f"""
        <h2>{title}</h2>
        <table>
        <tr>
            <th>Time</th><th>Source</th><th>Model</th><th>Mode</th><th>Market</th>
            <th>H</th><th>Thr</th><th>SigRegime</th>
            <th>AUC</th><th>invAUC</th><th>Gap</th><th>AlignedEdge</th>
            <th>LogLoss</th><th>Return</th><th>DD</th><th>Trades</th>
        </tr>
        {rows}
        </table>
        """

    def make_policy_table(title, df_slice, empty_msg="No policy rows"):
        if df_slice.empty:
            rows = f"""
            <tr>
                <td colspan="10" style="text-align:center;color:gray;">{empty_msg}</td>
            </tr>
            """
        else:
            rows = "".join(
                [
                    f"""
                    <tr>
                        <td>{row.get('variant', '')}</td>
                        <td>{row.get('promotion_status', '')}</td>
                        <td>{fmt_int(row.get('min_hold_bars'))}</td>
                        <td>{fmt_float(row.get('short_entry_max_prob'), 2)}</td>
                        <td>{fmt_float(row.get('execution_quality_score'), 1)}</td>
                        <td>{fmt_float(row.get('trades_per_year'), 1)}</td>
                        <td>${fmt_float(row.get('commission_per_trade'), 2)}</td>
                        <td>{fmt_float(row.get('avg_trade_duration_hours'), 1)}</td>
                        <td>{fmt_float(row.get('profit_factor'), 3)}</td>
                        <td>{fmt_pct_html(row.get('max_drawdown_pct'), 2)}</td>
                    </tr>
                    """
                    for _, row in df_slice.iterrows()
                ]
            )

        return f"""
        <h2>{title}</h2>
        <table>
        <tr>
            <th>Variant</th><th>Status</th><th>Hold</th><th>Cap</th><th>Score</th>
            <th>Trades/Yr</th><th>Comm/Trade</th><th>Avg Hold h</th><th>PF</th><th>DD</th>
        </tr>
        {rows}
        </table>
        """

    # sections
    latest = df.head(10)
    baseline_df = filter_active_baseline(df)
    policy_latest = policy.sort_values("timestamp", ascending=False).copy() if not policy.empty else policy
    policy_baseline = policy_latest[policy_latest["promotion_status"] == "baseline"].head(1) if not policy.empty else policy
    policy_recommended = policy_latest[policy_latest["promotion_status"] == "recommended"].head(1) if not policy.empty else policy
    policy_board = policy_latest.head(10) if not policy.empty else policy
    live_candidate = (live_policy or {}).get("current_live_candidate") if live_policy else None
    live_candidate_metrics = live_candidate.get("metrics", {}) if live_candidate else {}
    live_candidate_params = live_candidate.get("params", {}) if live_candidate else {}
    live_manifest_runtime = (live_manifest or {}).get("runtime_params", {}) if live_manifest else {}
    live_manifest_validation = (live_manifest or {}).get("validation_metrics", {}) if live_manifest else {}
    live_manifest_blockers = (live_manifest or {}).get("deployment_blockers", []) if live_manifest else []
    live_policy_cost_resilience = (live_policy or {}).get("execution_cost_resilience", {}) if live_policy else {}
    live_manifest_cost_resilience = (live_manifest or {}).get("execution_cost_resilience", {}) if live_manifest else {}
    live_policy_temporal_stability = (live_policy or {}).get("temporal_stability", {}) if live_policy else {}
    live_manifest_temporal_stability = (live_manifest or {}).get("temporal_stability", {}) if live_manifest else {}
    live_policy_recent_window_robustness = (live_policy or {}).get("recent_window_robustness", {}) if live_policy else {}
    live_manifest_recent_window_robustness = (live_manifest or {}).get("recent_window_robustness", {}) if live_manifest else {}

    def make_live_candidate_html():
        if not live_policy or not live_candidate:
            return """
            <h2>Current Live Candidate</h2>
            <table>
            <tr><th>Field</th><th>Value</th></tr>
            <tr><td>Status</td><td>missing</td></tr>
            </table>
            """

        rows = [
            ("Source", live_policy.get("current_live_candidate_source", "")),
            ("Variant", live_candidate.get("variant", "")),
            ("Execution / Label", f"{live_policy.get('execution_side', '')} / {live_policy.get('label_target', '')}"),
            ("Hold / Cap", f"{live_candidate_params.get('min_hold_bars', '')} / {fmt_float(live_candidate_params.get('short_entry_max_prob'), 2)}"),
            ("Trades / Year", fmt_float(live_candidate_metrics.get("trades_per_year"), 1)),
            ("Avg Hold h", fmt_float(live_candidate_metrics.get("avg_trade_duration_hours"), 1)),
            ("Profit Factor", fmt_float(live_candidate_metrics.get("profit_factor"), 3)),
            ("Max Drawdown", fmt_pct_html(live_candidate_metrics.get("max_drawdown_pct"), 2)),
            ("Return", fmt_pct_html(live_candidate_metrics.get("return_pct"), 2)),
            ("Pre-Fee Return est", fmt_pct_html(live_candidate_metrics.get("pre_fee_return_pct_est"), 2)),
            ("Net / Trade", f"${fmt_float(live_candidate_metrics.get('net_pnl_per_trade'), 2)}"),
            ("Pre-Fee / Trade est", f"${fmt_float(live_candidate_metrics.get('pre_fee_pnl_per_trade_est'), 2)}"),
            ("Fee Drag", fmt_pct_html(live_candidate_metrics.get("fee_drag_return_pct"), 2)),
            ("Promotion Gate", "passed" if live_policy.get("promotion_gate_has_recommendation") else "baseline fallback"),
            ("Run / Commit", f"{live_policy.get('run_id', '')} / {str(live_policy.get('git_commit', ''))[:12]}"),
        ]

        evidence = live_policy.get("promotion_evidence") or {}
        if evidence:
            rows.extend([
                ("Score Delta", fmt_float(evidence.get("execution_quality_score_delta"), 1)),
                ("PF Delta", fmt_float(evidence.get("profit_factor_delta"), 3)),
                ("DD Delta", fmt_pct_html(evidence.get("max_drawdown_pct_delta"), 2)),
            ])
        if live_policy_cost_resilience:
            if live_policy_cost_resilience.get("available", True):
                rows.extend([
                    ("Cost Resilience", "passed" if live_policy_cost_resilience.get("passes") else "failed"),
                    ("Cost Stress Max", f"{live_policy_cost_resilience.get('stress_window_max_multiplier', '')}x"),
                ])
            else:
                rows.append(("Cost Resilience", "not tested for current candidate"))
        if live_policy_temporal_stability:
            if live_policy_temporal_stability.get("available", False):
                rows.extend([
                    ("Temporal Stability", "available"),
                    ("Stable Segments +", fmt_pct_html(safe_float(live_policy_temporal_stability.get("positive_segment_share")) * 100.0, 1)),
                    ("Stable Segments >=0", fmt_pct_html(safe_float(live_policy_temporal_stability.get("non_negative_segment_share")) * 100.0, 1)),
                    ("Worst Segment Return", fmt_pct_html(live_policy_temporal_stability.get("worst_segment_return_pct"), 2)),
                    ("Worst Segment DD", fmt_pct_html(live_policy_temporal_stability.get("worst_segment_drawdown_pct"), 2)),
                ])
            else:
                rows.append(("Temporal Stability", "not available"))
        if live_policy_recent_window_robustness:
            if live_policy_recent_window_robustness.get("available", False):
                rows.extend([
                    ("Recent Robustness", "available"),
                    ("Recent Min Return", fmt_pct_html(live_policy_recent_window_robustness.get("min_window_return_pct"), 2)),
                    ("Recent Min PF", fmt_float(live_policy_recent_window_robustness.get("min_window_profit_factor"), 3)),
                ])
            else:
                rows.append(("Recent Robustness", "not available"))

        row_html = "".join([f"<tr><td>{label}</td><td>{value}</td></tr>" for label, value in rows])
        return f"""
        <h2>Current Live Candidate</h2>
        <table>
        <tr><th>Field</th><th>Value</th></tr>
        {row_html}
        </table>
        """

    def make_live_manifest_html():
        if not live_manifest:
            return """
            <h2>Live Strategy Manifest</h2>
            <table>
            <tr><th>Field</th><th>Value</th></tr>
            <tr><td>Status</td><td>missing</td></tr>
            </table>
            """

        rows = [
            ("Variant", live_manifest.get("variant", "")),
            ("Strategy", live_manifest.get("strategy_name", "")),
            ("Execution / Label", f"{live_manifest.get('execution_side', '')} / {live_manifest.get('label_target', '')}"),
            ("Symbol / Interval", f"{live_manifest.get('symbol', '')} / {live_manifest.get('interval', '')}"),
            ("Promotion Source", live_manifest.get("promotion_source", "")),
            ("Promotion Gate", "passed" if live_manifest.get("promotion_gate_passed") else "fallback"),
            ("Deployment Status", live_manifest.get("deployment_status", "")),
            ("Trade Enabled", str(live_manifest.get("trade_enabled", False))),
            ("Entry Min / Max", f"{fmt_float(live_manifest_runtime.get('short_thr'), 3)} / {fmt_float(live_manifest_runtime.get('short_entry_max_prob'), 3)}"),
            ("Exit / Hold", f"{fmt_float(live_manifest_runtime.get('exit_thr'), 3)} / {live_manifest_runtime.get('min_hold_bars', '')}"),
            ("Max Hold Bars", "none" if safe_float(live_manifest_runtime.get('max_hold_bars')) == -1 else str(live_manifest_runtime.get('max_hold_bars', ''))),
            ("Min Price vs EMA50", fmt_float(live_manifest_runtime.get('min_price_vs_ema50'), 4)),
            ("Max Vol Ratio", "none" if safe_float(live_manifest_runtime.get('max_vol_ratio')) == float("inf") else fmt_float(live_manifest_runtime.get('max_vol_ratio'), 3)),
            ("Exit Price vs EMA50", "none" if safe_float(live_manifest_runtime.get('exit_price_vs_ema50')) == -1 * float("inf") else fmt_float(live_manifest_runtime.get('exit_price_vs_ema50'), 4)),
            ("Stop Loss %", "none" if safe_float(live_manifest_runtime.get('stop_loss_pct')) == -1.0 else fmt_float(live_manifest_runtime.get('stop_loss_pct'), 2)),
            (
                "Prev / Block / EMA / ExitBull",
                f"{live_manifest_runtime.get('use_prev_bar_signal')} / {live_manifest_runtime.get('block_bull_regime')} / {live_manifest_runtime.get('require_above_ema50', False)} / {live_manifest_runtime.get('exit_on_bull_regime', False)}",
            ),
            ("Trades / Year", fmt_float(live_manifest_validation.get("trades_per_year"), 1)),
            ("Profit Factor", fmt_float(live_manifest_validation.get("profit_factor"), 3)),
            ("Max Drawdown", fmt_pct_html(live_manifest_validation.get("max_drawdown_pct"), 2)),
            ("Return", fmt_pct_html(live_manifest_validation.get("return_pct"), 2)),
            ("Pre-Fee Return est", fmt_pct_html(live_manifest_validation.get("pre_fee_return_pct_est"), 2)),
            ("Net / Trade", f"${fmt_float(live_manifest_validation.get('net_pnl_per_trade'), 2)}"),
            ("Pre-Fee / Trade est", f"${fmt_float(live_manifest_validation.get('pre_fee_pnl_per_trade_est'), 2)}"),
            ("Fee Drag", fmt_pct_html(live_manifest_validation.get("fee_drag_return_pct"), 2)),
            ("Run / Commit", f"{live_manifest.get('run_id', '')} / {str(live_manifest.get('git_commit', ''))[:12]}"),
        ]
        if live_manifest_cost_resilience:
            if live_manifest_cost_resilience.get("available", True):
                rows.extend([
                    ("Cost Resilience", "passed" if live_manifest_cost_resilience.get("passes") else "failed"),
                    ("Cost Stress Max", f"{live_manifest_cost_resilience.get('stress_window_max_multiplier', '')}x"),
                ])
            else:
                rows.append(("Cost Resilience", "not tested for current candidate"))
        if live_manifest_temporal_stability:
            if live_manifest_temporal_stability.get("available", False):
                rows.extend([
                    ("Temporal Stability", "available"),
                    ("Stable Segments +", fmt_pct_html(safe_float(live_manifest_temporal_stability.get("positive_segment_share")) * 100.0, 1)),
                    ("Stable Segments >=0", fmt_pct_html(safe_float(live_manifest_temporal_stability.get("non_negative_segment_share")) * 100.0, 1)),
                    ("Worst Segment Return", fmt_pct_html(live_manifest_temporal_stability.get("worst_segment_return_pct"), 2)),
                    ("Worst Segment DD", fmt_pct_html(live_manifest_temporal_stability.get("worst_segment_drawdown_pct"), 2)),
                ])
            else:
                rows.append(("Temporal Stability", "not available"))
        if live_manifest_recent_window_robustness:
            if live_manifest_recent_window_robustness.get("available", False):
                rows.extend([
                    ("Recent Robustness", "available"),
                    ("Recent Min Return", fmt_pct_html(live_manifest_recent_window_robustness.get("min_window_return_pct"), 2)),
                    ("Recent Min PF", fmt_float(live_manifest_recent_window_robustness.get("min_window_profit_factor"), 3)),
                ])
            else:
                rows.append(("Recent Robustness", "not available"))
        if live_manifest_blockers:
            rows.append(("Deployment Blockers", "<br>".join(live_manifest_blockers)))
        row_html = "".join([f"<tr><td>{label}</td><td>{value}</td></tr>" for label, value in rows])
        return f"""
        <h2>Live Strategy Manifest</h2>
        <table>
        <tr><th>Field</th><th>Value</th></tr>
        {row_html}
        </table>
        """

    # enforce sparse filter in HTML best signal section
    best_signal = baseline_df[baseline_df["trades"].fillna(0) >= 30].sort_values(
        ["oos_auc", "auc_gap", "oos_logloss"],
        ascending=[False, False, True]
    ).head(10)

    best_edge = baseline_df[baseline_df["trades"].fillna(0) >= 30].sort_values(
        ["aligned_edge", "oos_auc", "auc_gap"],
        ascending=[False, False, False]
    ).head(10)

    best_return = baseline_df[baseline_df["trades"].fillna(0) >= 30].sort_values(
        "return_pct", ascending=False
    ).head(10)

    strong_signal = baseline_df[
        (baseline_df["trades"].fillna(0) >= 30) &
        (baseline_df["signal_regime"] == "strong")
    ].sort_values(
        ["oos_auc", "auc_gap", "oos_logloss"],
        ascending=[False, False, True]
    ).head(5)

    moderate_signal = baseline_df[
        (baseline_df["trades"].fillna(0) >= 30) &
        (baseline_df["signal_regime"] == "moderate")
    ].sort_values(
        ["oos_auc", "auc_gap", "oos_logloss"],
        ascending=[False, False, True]
    ).head(5)

    html = f"""
    <html>
    <head>
        <title>ML Trading Dashboard</title>
        <meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
        <meta http-equiv="Pragma" content="no-cache">
        <meta http-equiv="Expires" content="0">
        <style>
            body {{
                font-family: Arial;
                background-color: #111;
                color: #eee;
                padding: 20px;
            }}
            table {{
                border-collapse: collapse;
                width: 100%;
                margin-bottom: 40px;
            }}
            th, td {{
                border: 1px solid #333;
                padding: 6px;
                text-align: right;
            }}
            th {{
                background-color: #222;
            }}
            h1, h2 {{
                color: cyan;
            }}
        </style>
    </head>
    <body>

    <h1>📊 ML Trading Research Dashboard</h1>

    {make_table("Latest Experiment Log Runs", latest)}
    {make_live_candidate_html()}
    {make_live_manifest_html()}
    {make_policy_table("Execution Policy: Baseline", policy_baseline, "No baseline policy row")}
    {make_policy_table("Execution Policy: Recommended Candidate", policy_recommended, "No recommended policy candidate")}
    {make_policy_table("Execution Policy Leaderboard", policy_board)}
    {make_table("Active Baseline: Best Signal (AUC, trades>=30)", best_signal, "No active-baseline rows pass trades>=30")}
    {make_table("Active Baseline: Best Aligned Edge (trades>=30)", best_edge, "No active-baseline rows pass trades>=30")}
    {make_table("Active Baseline: Best Return (trades>=30)", best_return, "No active-baseline rows pass trades>=30")}
    {make_table("Active Baseline: strong signal regime", strong_signal, "No strong active-baseline rows")}
    {make_table("Active Baseline: moderate signal regime", moderate_signal, "No moderate active-baseline rows")}

    </body>
    </html>
    """

    with open(path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"📊 Dashboard updated -> {path}")

    webbrowser.open(f"file://{os.path.abspath(path)}")

def main():
    try:
        exp = pd.read_csv(EXP_PATH)
    except FileNotFoundError:
        console.print(Panel(f"[bold red]Missing {EXP_PATH}[/bold red]", expand=False))
        return

    try:
        folds = pd.read_csv(FOLD_PATH, on_bad_lines="skip")
    except Exception as e:
        print(f"⚠️ Failed to read fold diagnostics: {e}")
        folds = pd.DataFrame()

    policy = load_policy_log()
    live_policy = load_live_policy()
    live_manifest = load_live_manifest()
    cross_market = pd.read_csv(CROSS_MARKET_PATH) if Path(CROSS_MARKET_PATH).exists() else pd.DataFrame()

    numeric_cols = [
        "commission", "lookback_weeks", "horizon_bars", "threshold", "train_size", "test_size", "step_size",
        "purge_size", "embargo_size", "calibrator_val_frac", "strategy_short_entry_min_prob",
        "strategy_short_entry_max_prob", "strategy_exit_prob", "strategy_min_hold_bars", "strategy_max_hold_bars",
        "strategy_exit_price_vs_ema50", "strategy_stop_loss_pct", "rows_backtest", "oos_auc",
        "oos_auc_inverted", "oos_logloss", "buy_hold_return_pct", "return_over_bh",
        "score_ret_dd", "return_pct", "max_drawdown_pct", "sharpe",
        "profit_factor", "trades", "exposure_pct", "commissions_paid", "equity_final"
    ]

    for col in numeric_cols:
        if col in exp.columns:
            exp[col] = pd.to_numeric(exp[col], errors="coerce")

    for col in ["fold_id", "auc", "auc_inverted", "logloss", "pos_rate", "n"]:
        if col in folds.columns:
            folds[col] = pd.to_numeric(folds[col], errors="coerce")

    if exp.empty:
        console.print(Panel("[bold red]No experiment rows found.[/bold red]", expand=False))
        return

    exp = exp.sort_values("timestamp", ascending=False).reset_index(drop=True)

    exp = annotate_experiment_semantics(exp)
    baseline_exp = filter_active_baseline(exp)

    latest = exp.iloc[0]
    best_signal = baseline_exp.assign(auc_gap=baseline_exp["oos_auc"] - baseline_exp["oos_auc_inverted"]).sort_values(
        ["oos_auc", "auc_gap", "oos_logloss"],
        ascending=[False, False, True],
    ).iloc[0]
    best_return = baseline_exp.sort_values("return_pct", ascending=False).iloc[0]
    best_score = baseline_exp.sort_values("score_ret_dd", ascending=False).iloc[0] if "score_ret_dd" in baseline_exp.columns else latest

    console.print(Panel("[bold green]Experiment Research Dashboard[/bold green]", expand=False))
    console.print(make_research_focus_table(exp))
    console.print(make_dashboard_freshness_table(exp, live_policy, live_manifest))
    console.print(make_live_candidate_table(live_policy))
    console.print(make_live_manifest_table(live_manifest))
    console.print(make_cross_market_table(cross_market))
    console.print(make_execution_policy_summary_table(policy))
    console.print(make_execution_policy_table(policy))
    console.print(make_best_signal_by_regime_table(exp))
    console.print(make_run_table(latest, "Latest Run"))
    console.print(make_run_table(best_signal, "Best Active Baseline by Signal Quality"))
    console.print(make_run_table(best_return, "Best Active Baseline by Return"))
    console.print(make_run_table(best_score, "Best Active Baseline by Return / |Drawdown|"))
    console.print(make_signal_leaderboard_table(exp, "Leaderboard: Active Baseline Signal Quality (trades>=30)", top_n=10, min_trades=30))
    console.print(make_signal_leaderboard_for_regime(exp, "strong", top_n=5, min_trades=30))
    console.print(make_signal_leaderboard_for_regime(exp, "moderate", top_n=5, min_trades=30))
    console.print(make_backtest_leaderboard_table(exp, "Leaderboard: Active Baseline Best Return (trades>=30)", "return_pct", ascending=False, min_trades=30))
    console.print(make_backtest_leaderboard_table(exp, "Leaderboard: Active Baseline Return / |DD| (trades>=30)", "score_ret_dd", ascending=False, min_trades=30))
    console.print(make_fold_summary_table(folds))

    # 🔥 export dashboard
    export_html_dashboard(exp, policy, live_policy, live_manifest)

if __name__ == "__main__":
    main()

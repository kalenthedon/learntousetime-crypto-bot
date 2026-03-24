from typing import Optional


ACTION_HOLD = "hold"
ACTION_ENTER_SHORT = "enter_short"
ACTION_EXIT_SHORT = "exit_short"


def validate_short_policy_params(params: dict) -> dict:
    short_thr = float(params.get("short_thr", float("nan")))
    short_entry_max_prob = float(params.get("short_entry_max_prob", float("nan")))
    exit_thr = float(params.get("exit_thr", float("nan")))
    min_hold_bars = int(params.get("min_hold_bars", 0))
    max_hold_bars = int(params.get("max_hold_bars", -1))
    min_price_vs_ema50 = float(params.get("min_price_vs_ema50", float("-inf")))
    max_vol_ratio = float(params.get("max_vol_ratio", float("inf")))
    exit_on_bull_regime = bool(params.get("exit_on_bull_regime", False))
    exit_price_vs_ema50 = float(params.get("exit_price_vs_ema50", float("-inf")))
    stop_loss_pct = float(params.get("stop_loss_pct", -1.0))

    if not (0.0 <= short_thr <= 1.0):
        raise ValueError("short_thr must be within [0, 1].")
    if not (0.0 <= short_entry_max_prob <= 1.0):
        raise ValueError("short_entry_max_prob must be within [0, 1].")
    if short_entry_max_prob < short_thr:
        raise ValueError("short_entry_max_prob must be >= short_thr.")
    if not (0.0 <= exit_thr <= 1.0):
        raise ValueError("exit_thr must be within [0, 1].")
    if min_hold_bars < 0:
        raise ValueError("min_hold_bars must be >= 0.")
    if max_hold_bars == 0 or max_hold_bars < -1:
        raise ValueError("max_hold_bars must be -1 or >= 1.")
    if max_hold_bars != -1 and max_hold_bars < min_hold_bars:
        raise ValueError("max_hold_bars must be -1 or >= min_hold_bars.")
    if min_price_vs_ema50 != min_price_vs_ema50:
        raise ValueError("min_price_vs_ema50 must not be NaN.")
    if max_vol_ratio != max_vol_ratio:
        raise ValueError("max_vol_ratio must not be NaN.")
    if exit_price_vs_ema50 != exit_price_vs_ema50:
        raise ValueError("exit_price_vs_ema50 must not be NaN.")
    if stop_loss_pct != stop_loss_pct:
        raise ValueError("stop_loss_pct must not be NaN.")
    if stop_loss_pct != -1.0 and stop_loss_pct <= 0.0:
        raise ValueError("stop_loss_pct must be -1 or > 0.")

    return {
        "short_thr": short_thr,
        "short_entry_max_prob": short_entry_max_prob,
        "exit_thr": exit_thr,
        "min_hold_bars": min_hold_bars,
        "max_hold_bars": max_hold_bars,
        "use_prev_bar_signal": bool(params.get("use_prev_bar_signal", True)),
        "block_bull_regime": bool(params.get("block_bull_regime", False)),
        "sideways_only": bool(params.get("sideways_only", False)),
        "require_above_ema50": bool(params.get("require_above_ema50", False)),
        "min_price_vs_ema50": min_price_vs_ema50,
        "max_vol_ratio": max_vol_ratio,
        "exit_on_bull_regime": exit_on_bull_regime,
        "exit_price_vs_ema50": exit_price_vs_ema50,
        "stop_loss_pct": stop_loss_pct,
    }


def decide_short_signal_action(
    probability: float,
    params: dict,
    regime: Optional[str] = None,
    price_vs_ema50: Optional[float] = None,
    vol_ratio: Optional[float] = None,
    unrealized_return_pct: Optional[float] = None,
    in_short_position: bool = False,
    held_bars: int = 0,
) -> str:
    cfg = validate_short_policy_params(params)

    if probability != probability:
        return ACTION_HOLD

    regime_norm = None if regime is None else str(regime).strip().lower()

    if in_short_position:
        if cfg["max_hold_bars"] != -1 and held_bars >= cfg["max_hold_bars"]:
            if held_bars < cfg["min_hold_bars"]:
                return ACTION_HOLD
            return ACTION_EXIT_SHORT
        if cfg["stop_loss_pct"] != -1.0:
            if unrealized_return_pct is not None and unrealized_return_pct == unrealized_return_pct:
                if float(unrealized_return_pct) <= -cfg["stop_loss_pct"]:
                    if held_bars < cfg["min_hold_bars"]:
                        return ACTION_HOLD
                    return ACTION_EXIT_SHORT
        if cfg["exit_on_bull_regime"] and regime_norm == "bull":
            if held_bars < cfg["min_hold_bars"]:
                return ACTION_HOLD
            return ACTION_EXIT_SHORT
        if cfg["exit_price_vs_ema50"] != float("-inf"):
            if price_vs_ema50 is not None and price_vs_ema50 == price_vs_ema50:
                if float(price_vs_ema50) <= cfg["exit_price_vs_ema50"]:
                    if held_bars < cfg["min_hold_bars"]:
                        return ACTION_HOLD
                    return ACTION_EXIT_SHORT
        if probability < cfg["exit_thr"]:
            if held_bars < cfg["min_hold_bars"]:
                return ACTION_HOLD
            return ACTION_EXIT_SHORT
        return ACTION_HOLD

    if (cfg["block_bull_regime"] or cfg["sideways_only"]) and regime_norm is None:
        return ACTION_HOLD

    if cfg["sideways_only"] and regime_norm != "sideways":
        return ACTION_HOLD

    if cfg["block_bull_regime"] and regime_norm == "bull":
        return ACTION_HOLD

    if cfg["require_above_ema50"]:
        if price_vs_ema50 is None or price_vs_ema50 != price_vs_ema50:
            return ACTION_HOLD
        if float(price_vs_ema50) <= 0.0:
            return ACTION_HOLD

    if cfg["min_price_vs_ema50"] != float("-inf"):
        if price_vs_ema50 is None or price_vs_ema50 != price_vs_ema50:
            return ACTION_HOLD
        if float(price_vs_ema50) < cfg["min_price_vs_ema50"]:
            return ACTION_HOLD

    if cfg["max_vol_ratio"] != float("inf"):
        if vol_ratio is None or vol_ratio != vol_ratio:
            return ACTION_HOLD
        if float(vol_ratio) > cfg["max_vol_ratio"]:
            return ACTION_HOLD

    if cfg["short_thr"] < probability < cfg["short_entry_max_prob"]:
        return ACTION_ENTER_SHORT

    return ACTION_HOLD

import numpy as np
from backtesting import Strategy
from src.deployment.short_signal_policy import (
    ACTION_ENTER_SHORT,
    ACTION_EXIT_SHORT,
    decide_short_signal_action,
    validate_short_policy_params,
)


class MLSignalStrategyShort(Strategy):
    """
    SHORT-only strategy aligned to a downside label.

    Current label:
      y = 1 when future return over horizon is below -threshold

    Therefore:
      high probability => downside risk => short bias
    """

    short_thr = 0.48
    short_entry_max_prob = 0.62
    exit_thr = 0.50
    min_hold_bars = 0
    max_hold_bars = -1
    use_prev_bar_signal = True

    block_bull_regime = False
    sideways_only = False
    require_above_ema50 = False
    min_price_vs_ema50 = float("-inf")
    max_vol_ratio = float("inf")
    exit_on_bull_regime = False
    exit_price_vs_ema50 = float("-inf")
    stop_loss_pct = -1.0

    def init(self):
        df = self.data.df
        self.prob_col = "proba_cal" if "proba_cal" in df.columns else "proba_raw"
        self.has_market_regime = "market_regime" in df.columns
        self.has_price_vs_ema50 = "price_vs_ema50" in df.columns
        self.has_vol_ratio = "vol_ratio" in df.columns
        self.entry_bar = None
        validated = validate_short_policy_params(
            {
                "short_thr": self.short_thr,
                "short_entry_max_prob": self.short_entry_max_prob,
                "exit_thr": self.exit_thr,
                "min_hold_bars": self.min_hold_bars,
                "max_hold_bars": self.max_hold_bars,
                "use_prev_bar_signal": self.use_prev_bar_signal,
                "block_bull_regime": self.block_bull_regime,
                "sideways_only": self.sideways_only,
                "require_above_ema50": self.require_above_ema50,
                "min_price_vs_ema50": self.min_price_vs_ema50,
                "max_vol_ratio": self.max_vol_ratio,
                "exit_on_bull_regime": self.exit_on_bull_regime,
                "exit_price_vs_ema50": self.exit_price_vs_ema50,
                "stop_loss_pct": self.stop_loss_pct,
            }
        )
        self.short_thr = validated["short_thr"]
        self.short_entry_max_prob = validated["short_entry_max_prob"]
        self.exit_thr = validated["exit_thr"]
        self.min_hold_bars = validated["min_hold_bars"]
        self.max_hold_bars = validated["max_hold_bars"]
        self.use_prev_bar_signal = validated["use_prev_bar_signal"]
        self.block_bull_regime = validated["block_bull_regime"]
        self.sideways_only = validated["sideways_only"]
        self.require_above_ema50 = validated["require_above_ema50"]
        self.min_price_vs_ema50 = validated["min_price_vs_ema50"]
        self.max_vol_ratio = validated["max_vol_ratio"]
        self.exit_on_bull_regime = validated["exit_on_bull_regime"]
        self.exit_price_vs_ema50 = validated["exit_price_vs_ema50"]
        self.stop_loss_pct = validated["stop_loss_pct"]

    def next(self):
        df = self.data.df

        idx = -2 if self.use_prev_bar_signal else -1
        if len(df) < 2 and idx == -2:
            return

        p = float(df[self.prob_col].iloc[idx])
        if np.isnan(p):
            return

        regime = None
        if self.has_market_regime:
            regime = str(df["market_regime"].iloc[idx]).lower()
        price_vs_ema50 = None
        if self.has_price_vs_ema50:
            price_vs_ema50 = float(df["price_vs_ema50"].iloc[idx])
        vol_ratio = None
        if self.has_vol_ratio:
            vol_ratio = float(df["vol_ratio"].iloc[idx])

        if not self.position and self.entry_bar is not None:
            self.entry_bar = None

        # exits always allowed
        held_bars = 0 if self.entry_bar is None else len(df) - self.entry_bar
        unrealized_return_pct = None
        if self.position and self.position.is_short:
            unrealized_return_pct = float(self.position.pl_pct) * 100.0
        action = decide_short_signal_action(
            probability=p,
            regime=regime,
            price_vs_ema50=price_vs_ema50,
            vol_ratio=vol_ratio,
            unrealized_return_pct=unrealized_return_pct,
            in_short_position=bool(self.position and self.position.is_short),
            held_bars=held_bars,
            params={
                "short_thr": self.short_thr,
                "short_entry_max_prob": self.short_entry_max_prob,
                "exit_thr": self.exit_thr,
                "min_hold_bars": self.min_hold_bars,
                "max_hold_bars": self.max_hold_bars,
                "use_prev_bar_signal": self.use_prev_bar_signal,
                "block_bull_regime": self.block_bull_regime,
                "sideways_only": self.sideways_only,
                "require_above_ema50": self.require_above_ema50,
                "min_price_vs_ema50": self.min_price_vs_ema50,
                "max_vol_ratio": self.max_vol_ratio,
                "exit_on_bull_regime": self.exit_on_bull_regime,
                "exit_price_vs_ema50": self.exit_price_vs_ema50,
                "stop_loss_pct": self.stop_loss_pct,
            },
        )

        if action == ACTION_EXIT_SHORT and self.position and self.position.is_short:
            self.position.close()
            return

        if action == ACTION_ENTER_SHORT and not self.position:
            self.entry_bar = len(df)
            self.sell()

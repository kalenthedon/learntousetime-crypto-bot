from src.deployment.live_strategy_manifest import load_live_strategy_manifest, validate_live_strategy_manifest
from src.deployment.short_signal_policy import decide_short_signal_action


def decide_action_from_manifest(
    probability: float,
    regime: str = None,
    price_vs_ema50: float = None,
    vol_ratio: float = None,
    unrealized_return_pct: float = None,
    in_short_position: bool = False,
    held_bars: int = 0,
    manifest: dict = None,
    manifest_path: str = None,
    allow_unapproved: bool = False,
) -> str:
    if manifest is None:
        manifest = load_live_strategy_manifest(path=manifest_path) if manifest_path else load_live_strategy_manifest()
    else:
        manifest = validate_live_strategy_manifest(manifest)

    if not allow_unapproved and not bool(manifest.get("trade_enabled", False)):
        return "hold"

    return decide_short_signal_action(
        probability=probability,
        params=manifest["runtime_params"],
        regime=regime,
        price_vs_ema50=price_vs_ema50,
        vol_ratio=vol_ratio,
        unrealized_return_pct=unrealized_return_pct,
        in_short_position=in_short_position,
        held_bars=held_bars,
    )

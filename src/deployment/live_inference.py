import joblib
import pandas as pd

from src.analysis.market_regime import classify_market_regime
from src.ml.features import make_features


LIVE_MODEL_BUNDLE_PATH = "deployment/live_model_bundle.joblib"


def load_live_model_bundle(path: str = LIVE_MODEL_BUNDLE_PATH) -> dict:
    bundle = joblib.load(path)
    if "model" not in bundle:
        raise ValueError("Live model bundle missing 'model'.")
    if "feature_cols" not in bundle:
        raise ValueError("Live model bundle missing 'feature_cols'.")
    return bundle


def predict_live_probability_from_bars(
    raw_bars: pd.DataFrame,
    bundle_path: str = LIVE_MODEL_BUNDLE_PATH,
) -> dict:
    if raw_bars.empty:
        raise ValueError("raw_bars must not be empty.")

    bundle = load_live_model_bundle(bundle_path)
    enriched_bars = classify_market_regime(raw_bars.copy())
    feat_df = make_features(enriched_bars)
    if feat_df.empty:
        raise ValueError("Feature builder returned no rows; provide more history.")

    feature_cols = bundle["feature_cols"]
    missing_cols = [c for c in feature_cols if c not in feat_df.columns]
    if missing_cols:
        raise ValueError(f"Missing feature columns in live feature frame: {missing_cols}")

    latest_ts = feat_df.index[-1]
    latest_x = feat_df.iloc[[-1]][feature_cols].astype(float)

    model = bundle["model"]
    proba_raw = float(model.predict_proba(latest_x)[:, 1][0])

    calibrator = bundle.get("calibrator")
    uses_calibrator = bool(bundle.get("uses_calibrator", False) and calibrator is not None)
    proba = float(calibrator.predict_proba(latest_x)[:, 1][0]) if uses_calibrator else proba_raw

    return {
        "timestamp": latest_ts,
        "proba_raw": proba_raw,
        "proba": proba,
        "market_regime": str(feat_df.iloc[-1].get("market_regime", "")),
        "price_vs_ema50": float(feat_df.iloc[-1].get("price_vs_ema50", float("nan"))),
        "vol_ratio": float(feat_df.iloc[-1].get("vol_ratio", float("nan"))),
        "uses_calibrator": uses_calibrator,
        "feature_count": len(feature_cols),
        "fold_id": bundle.get("fold_id"),
    }

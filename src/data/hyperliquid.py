import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

HYPERLIQUID_URL = "https://api.hyperliquid.xyz/info"
HYPERLIQUID_MAX_CANDLES_PER_REQUEST = 5000


def _to_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _interval_to_timedelta(interval: str) -> timedelta:
    if interval.endswith("m"):
        return timedelta(minutes=int(interval[:-1]))
    if interval.endswith("h"):
        return timedelta(hours=int(interval[:-1]))
    if interval.endswith("d"):
        return timedelta(days=int(interval[:-1]))
    raise ValueError(f"Unsupported interval: {interval}")


def _floor_dt_to_interval(dt: datetime, interval: str) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)

    if interval.endswith("m"):
        minutes = int(interval[:-1])
        floored_minute = (dt.minute // minutes) * minutes
        return dt.replace(minute=floored_minute, second=0, microsecond=0)

    if interval.endswith("h"):
        hours = int(interval[:-1])
        floored_hour = (dt.hour // hours) * hours
        return dt.replace(hour=floored_hour, minute=0, second=0, microsecond=0)

    if interval.endswith("d"):
        days = int(interval[:-1])
        floored_day = ((dt.day - 1) // days) * days + 1
        return dt.replace(day=floored_day, hour=0, minute=0, second=0, microsecond=0)

    raise ValueError(f"Unsupported interval: {interval}")


def fetch_candles_window(
    symbol: str,
    interval: str,
    start_dt: datetime,
    end_dt: datetime,
    session: "requests.Session" = None,
) -> list:
    payload = {
        "type": "candleSnapshot",
        "req": {
            "coin": symbol,
            "interval": interval,
            "startTime": _to_ms(start_dt),
            "endTime": _to_ms(end_dt),
        },
    }

    client = session or requests
    r = client.post(
        HYPERLIQUID_URL,
        headers={"Content-Type": "application/json"},
        json=payload,
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()

    if isinstance(data, dict) and "candles" in data:
        return data["candles"]
    if isinstance(data, list):
        return data
    return []


def candles_to_df(candles: list) -> pd.DataFrame:
    if not candles:
        return pd.DataFrame()

    df = pd.DataFrame(
        [
            {
                "timestamp": datetime.fromtimestamp(c["t"] / 1000, tz=timezone.utc),
                "Open": c["o"],
                "High": c["h"],
                "Low": c["l"],
                "Close": c["c"],
                "Volume": c["v"],
            }
            for c in candles
        ]
    )

    df = df.set_index("timestamp").sort_index()

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()
    df = df[~df.index.duplicated(keep="first")]
    return df


def _is_cache_sufficient(df: pd.DataFrame, lookback_weeks: int, interval: str) -> bool:
    if df.empty:
        return False

    bar_delta = _interval_to_timedelta(interval)
    now_floor = _floor_dt_to_interval(datetime.now(timezone.utc), interval)
    target_start = now_floor - timedelta(weeks=lookback_weeks)

    actual_start = df.index.min()
    actual_end = df.index.max()

    covers_start = actual_start <= (target_start + bar_delta)
    recent_enough_end = actual_end >= (now_floor - 2 * bar_delta)

    return covers_start and recent_enough_end


def max_history_weeks(interval: str, max_candles: int = HYPERLIQUID_MAX_CANDLES_PER_REQUEST) -> float:
    bar_delta = _interval_to_timedelta(interval)
    return (bar_delta * (max_candles - 1)) / timedelta(weeks=1)


def validate_history_request(interval: str, lookback_weeks: int) -> None:
    supported_weeks = max_history_weeks(interval)
    if lookback_weeks > supported_weeks:
        raise RuntimeError(
            "Hyperliquid candleSnapshot only provides the most recent "
            f"{HYPERLIQUID_MAX_CANDLES_PER_REQUEST} candles. "
            f"Requested {lookback_weeks}w of {interval}, but the practical maximum is about "
            f"{supported_weeks:.2f}w. Deep history is not available from Hyperliquid candles."
        )


def fetch_history_paginated(
    symbol: str,
    interval: str,
    lookback_weeks: int,
    out_csv_path: str,
    max_per_call: int = 5000,
    sleep_s: float = 0.25,
) -> pd.DataFrame:
    validate_history_request(interval, lookback_weeks)
    bar_delta = _interval_to_timedelta(interval)
    end_dt = _floor_dt_to_interval(datetime.now(timezone.utc), interval)
    start_target = end_dt - timedelta(weeks=lookback_weeks)
    window = bar_delta * (max_per_call - 1)

    all_chunks = []
    seen_earliest_ts = None

    session = requests.Session()

    iter_count = 0
    while end_dt >= start_target:
        iter_count += 1
        start_dt = max(start_target, end_dt - window)

        print(f"[{iter_count}] Fetch {symbol} {interval} {start_dt} -> {end_dt}")

        candles = fetch_candles_window(symbol, interval, start_dt, end_dt, session=session)
        df = candles_to_df(candles)

        if df.empty:
            print("No more data returned by API (empty). Stopping.")
            break

        first_ts = df.index.min()
        last_ts = df.index.max()

        if seen_earliest_ts is not None and first_ts >= seen_earliest_ts:
            raise RuntimeError(
                f"Pagination stuck: earliest timestamp did not move backward. "
                f"prev={seen_earliest_ts}, current={first_ts}"
            )

        expected_max_rows = int((end_dt - start_dt) / bar_delta) + 1
        print(
            f"    returned rows={len(df)} range=({first_ts} -> {last_ts}) "
            f"expected_max~{expected_max_rows}"
        )

        all_chunks.append(df)
        seen_earliest_ts = first_ts

        # Move back exactly one full bar to stay on candle boundaries.
        end_dt = first_ts - bar_delta

        if end_dt < start_target:
            break

        time.sleep(sleep_s)

    session.close()

    if not all_chunks:
        return pd.DataFrame()

    full = pd.concat(all_chunks).sort_index()
    full = full[~full.index.duplicated(keep="first")]

    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    full.to_csv(out_csv_path)
    print(f"Saved {len(full)} rows to {out_csv_path} ({full.index.min()} -> {full.index.max()})")
    return full


def load_or_fetch(
    symbol: str,
    interval: str,
    lookback_weeks: int,
    data_dir: str = "centralized_data",
) -> pd.DataFrame:
    validate_history_request(interval, lookback_weeks)
    path = os.path.join(data_dir, f"{symbol}-{interval}-{lookback_weeks}w.csv")

    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["timestamp"])
        df = df.set_index("timestamp").sort_index()

        for col in ["Open", "High", "Low", "Close", "Volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna()
        df = df[~df.index.duplicated(keep="first")]

        print(f"Loaded {len(df)} rows from {path} ({df.index.min()} -> {df.index.max()})")

        if _is_cache_sufficient(df, lookback_weeks, interval):
            print("Cache coverage OK.")
            return df

        print("Cache coverage insufficient for requested lookback -> refetching.")
        os.remove(path)

    return fetch_history_paginated(symbol, interval, lookback_weeks, out_csv_path=path)

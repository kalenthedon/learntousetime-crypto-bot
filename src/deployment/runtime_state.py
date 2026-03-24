import json
import os
from datetime import datetime
import csv
import fcntl


RUNTIME_STATE_PATH = "deployment/runtime_state.json"
SIGNAL_LOG_PATH = "deployment/signal_log.csv"


def load_runtime_state(path: str = RUNTIME_STATE_PATH) -> dict:
    if not os.path.exists(path):
        return {
            "in_short_position": False,
            "held_bars": 0,
            "entry_price": None,
            "last_bar_timestamp": None,
            "last_signal": None,
            "updated_at": None,
        }

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_runtime_state(state: dict, path: str = RUNTIME_STATE_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = dict(state)
    state["updated_at"] = datetime.utcnow().isoformat()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)


def append_signal_log(row: dict, path: str = SIGNAL_LOG_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        "timestamp",
        "bar_timestamp",
        "action",
        "shadow_action",
        "trade_enabled",
        "deployment_status",
        "proba",
        "proba_raw",
        "price_vs_ema50",
        "regime",
        "in_short_before",
        "held_bars_before",
        "in_short_after",
        "held_bars_after",
        "entry_price",
        "current_price",
        "unrealized_return_pct",
        "manifest_variant",
        "model_fold_id",
        "runtime_data_source",
    ]

    def normalize_duplicate_headers() -> None:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return

        with open(path, "r", newline="", encoding="utf-8") as src:
            rows = list(csv.reader(src))

        if not rows:
            return

        header = rows[0]
        cleaned = [header]
        for r in rows[1:]:
            if r == header:
                continue
            cleaned.append(r)

        if cleaned != rows:
            with open(path, "w", newline="", encoding="utf-8") as dst:
                writer = csv.writer(dst)
                writer.writerows(cleaned)

    with open(path, "a+", newline="", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        normalize_duplicate_headers()
        f.seek(0)
        existing_rows = list(csv.reader(f))
        if existing_rows and existing_rows[0] != fieldnames:
            f.seek(0)
            f.truncate()
        f.seek(0, os.SEEK_END)
        file_exists = f.tell() > 0
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})
        f.flush()
        os.fsync(f.fileno())
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

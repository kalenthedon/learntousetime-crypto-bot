from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import eth_account
from hyperliquid.exchange import Exchange
from hyperliquid.info import Info
from hyperliquid.utils import constants


HYPERLIQUID_TESTNET_SECRET_KEY_ENV = "HYPERLIQUID_TESTNET_SECRET_KEY"
HYPERLIQUID_TESTNET_ACCOUNT_ADDRESS_ENV = "HYPERLIQUID_TESTNET_ACCOUNT_ADDRESS"
HYPERLIQUID_TESTNET_VAULT_ADDRESS_ENV = "HYPERLIQUID_TESTNET_VAULT_ADDRESS"
HYPERLIQUID_TESTNET_ENV_PATH = Path("deployment/hyperliquid_testnet.env")
EMPTY_SPOT_META = {"universe": [], "tokens": []}


def load_local_env_file(path: Path = HYPERLIQUID_TESTNET_ENV_PATH) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def load_testnet_credentials() -> dict:
    load_local_env_file()
    return {
        "secret_key": require_env(HYPERLIQUID_TESTNET_SECRET_KEY_ENV),
        "account_address": require_env(HYPERLIQUID_TESTNET_ACCOUNT_ADDRESS_ENV),
        "vault_address": os.getenv(HYPERLIQUID_TESTNET_VAULT_ADDRESS_ENV, "").strip() or None,
    }


def make_testnet_info(timeout: float | None = 30.0) -> Info:
    # The SDK's default testnet constructor path can choke on spot metadata.
    # We only need perp markets for this bot, so force a perp-only view.
    return Info(constants.TESTNET_API_URL, skip_ws=True, spot_meta=EMPTY_SPOT_META, timeout=timeout)


def make_testnet_exchange(timeout: float | None = 30.0) -> tuple[Exchange, Info, dict]:
    creds = load_testnet_credentials()
    wallet = eth_account.Account.from_key(creds["secret_key"])
    info = make_testnet_info(timeout=timeout)
    exchange = Exchange(
        wallet=wallet,
        base_url=constants.TESTNET_API_URL,
        account_address=creds["account_address"],
        vault_address=creds["vault_address"],
        spot_meta=EMPTY_SPOT_META,
        timeout=timeout,
    )
    return exchange, info, creds


def round_size_for_symbol(info: Info, symbol: str, size: float) -> float:
    asset = info.coin_to_asset[symbol]
    decimals = int(info.asset_to_sz_decimals[asset])
    factor = 10 ** decimals
    return math.floor(float(size) * factor) / factor


def fetch_account_snapshot(info: Info, account_address: str) -> dict:
    user_state = info.user_state(account_address)
    margin = user_state.get("marginSummary") or {}
    spot_snapshot = fetch_spot_snapshot(info, account_address)
    perp_account_value = float(margin.get("accountValue", 0.0))
    spot_usdc_total = float(spot_snapshot.get("usdc_total", 0.0))
    account_value_source = "perp_margin_summary"
    effective_account_value = perp_account_value
    if effective_account_value <= 0.0 and spot_usdc_total > 0.0:
        effective_account_value = spot_usdc_total
        account_value_source = "spot_usdc_fallback"
    return {
        "account_value_usd": effective_account_value,
        "perp_account_value_usd": perp_account_value,
        "total_margin_used_usd": float(margin.get("totalMarginUsed", 0.0)),
        "withdrawable_usd": float(user_state.get("withdrawable", 0.0)),
        "spot_usdc_total": spot_usdc_total,
        "spot_balances": spot_snapshot.get("balances", {}),
        "account_value_source": account_value_source,
        "raw": user_state,
        "spot_raw": spot_snapshot.get("raw"),
    }


def fetch_spot_snapshot(info: Info, account_address: str) -> dict:
    spot_state = info.spot_user_state(account_address)
    balances = list(spot_state.get("balances", []) or [])
    by_coin = {}
    total_usdc = 0.0
    for row in balances:
        coin = str(row.get("coin", "")).upper()
        total = float(row.get("total", 0.0))
        hold = float(row.get("hold", 0.0))
        entry = {"total": total, "hold": hold}
        by_coin[coin] = entry
        if coin == "USDC":
            total_usdc = total
    return {
        "balances": by_coin,
        "usdc_total": total_usdc,
        "raw": spot_state,
    }


def fetch_position_snapshot(info: Info, account_address: str, symbol: str) -> dict:
    user_state = info.user_state(account_address)
    for wrapped in user_state.get("assetPositions", []):
        position = wrapped.get("position") or {}
        if str(position.get("coin", "")).upper() != str(symbol).upper():
            continue
        size = float(position.get("szi", 0.0))
        entry_px = position.get("entryPx")
        return {
            "coin": symbol,
            "size": size,
            "in_short_position": size < 0,
            "entry_price": float(entry_px) if entry_px not in (None, "") else None,
            "position_value_usd": float(position.get("positionValue", 0.0)),
            "unrealized_pnl_usd": float(position.get("unrealizedPnl", 0.0)),
            "margin_used_usd": float(position.get("marginUsed", 0.0)),
            "raw": wrapped,
        }
    return {
        "coin": symbol,
        "size": 0.0,
        "in_short_position": False,
        "entry_price": None,
        "position_value_usd": 0.0,
        "unrealized_pnl_usd": 0.0,
        "margin_used_usd": 0.0,
        "raw": None,
    }


def current_mid_price(info: Info, symbol: str) -> float:
    mids = info.all_mids()
    if symbol not in mids:
        raise RuntimeError(f"Hyperliquid testnet does not have mid price for symbol: {symbol}")
    return float(mids[symbol])


def calculate_order_size(info: Info, symbol: str, notional_usd: float) -> tuple[float, float]:
    mid = current_mid_price(info, symbol)
    size = round_size_for_symbol(info, symbol, float(notional_usd) / mid)
    if size <= 0:
        raise RuntimeError(f"Calculated size is zero for {symbol} at notional {notional_usd}")
    return size, mid


def cap_notional_to_account_size(
    requested_notional_usd: float,
    account_value_usd: float,
    max_account_leverage: float = 3.0,
    min_notional_usd: float = 100.0,
) -> float:
    requested_notional_usd = float(requested_notional_usd)
    account_value_usd = float(account_value_usd)
    if requested_notional_usd <= 0:
        raise RuntimeError("requested_notional_usd must be positive")
    if account_value_usd <= 0:
        return requested_notional_usd
    capped_notional = min(requested_notional_usd, account_value_usd * float(max_account_leverage))
    if capped_notional <= 0:
        return requested_notional_usd
    return max(float(min_notional_usd), capped_notional)


def extract_order_errors(response: dict | None) -> list[str]:
    if not isinstance(response, dict):
        return []
    root = (response.get("response") or {}).get("data") or {}
    statuses = list(root.get("statuses") or [])
    errors = []
    for status in statuses:
        error = status.get("error")
        if error:
            errors.append(str(error))
    return errors


def order_has_fill(response: dict | None) -> bool:
    if not isinstance(response, dict):
        return False
    root = (response.get("response") or {}).get("data") or {}
    statuses = list(root.get("statuses") or [])
    for status in statuses:
        if status.get("filled"):
            return True
    return False


def submit_short_entry(exchange: Exchange, info: Info, symbol: str, notional_usd: float, slippage_bps: float) -> dict:
    size, mid = calculate_order_size(info, symbol, notional_usd)
    response = exchange.market_open(symbol, is_buy=False, sz=size, slippage=float(slippage_bps) / 10_000.0)
    return {
        "symbol": symbol,
        "requested_notional_usd": float(notional_usd),
        "requested_size": size,
        "mid_price": mid,
        "slippage_bps": float(slippage_bps),
        "response": response,
    }


def submit_short_entry_with_retries(
    exchange: Exchange,
    info: Info,
    symbol: str,
    notional_usd: float,
    slippage_bps_ladder: list[float],
) -> dict:
    attempts = []
    for slippage_bps in slippage_bps_ladder:
        attempt = submit_short_entry(
            exchange=exchange,
            info=info,
            symbol=symbol,
            notional_usd=notional_usd,
            slippage_bps=slippage_bps,
        )
        attempt["errors"] = extract_order_errors(attempt.get("response"))
        attempt["filled"] = order_has_fill(attempt.get("response"))
        attempts.append(attempt)
        if attempt["filled"]:
            final_attempt = dict(attempt)
            final_attempt["attempts"] = attempts
            final_attempt["attempt_count"] = len(attempts)
            final_attempt["used_retry"] = len(attempts) > 1
            return final_attempt
    final_attempt = dict(attempts[-1]) if attempts else {}
    final_attempt["attempts"] = attempts
    final_attempt["attempt_count"] = len(attempts)
    final_attempt["used_retry"] = len(attempts) > 1
    return final_attempt


def submit_short_exit(exchange: Exchange, symbol: str, slippage_bps: float) -> dict:
    response = exchange.market_close(symbol, slippage=float(slippage_bps) / 10_000.0)
    return {
        "symbol": symbol,
        "slippage_bps": float(slippage_bps),
        "response": response,
    }


def transfer_spot_usdc_to_perps(exchange: Exchange, amount_usd: float) -> dict:
    response = exchange.usd_class_transfer(amount=float(amount_usd), to_perp=True)
    return {
        "amount_usd": float(amount_usd),
        "direction": "spot_to_perp",
        "response": response,
    }


def dump_json_compact(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, default=str)

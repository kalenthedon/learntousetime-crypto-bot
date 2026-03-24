from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.deployment.hyperliquid_testnet import (
    fetch_account_snapshot,
    fetch_spot_snapshot,
    load_testnet_credentials,
    make_testnet_exchange,
    transfer_spot_usdc_to_perps,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transfer Hyperliquid testnet USDC from spot to perps.")
    parser.add_argument("amount_usd", type=float, help="USDC amount to transfer from spot to perps.")
    parser.add_argument("--settle-wait-seconds", type=float, default=2.0)
    args = parser.parse_args()

    exchange, info, creds = make_testnet_exchange()
    before_spot = fetch_spot_snapshot(info, creds["account_address"])
    before_perp = fetch_account_snapshot(info, creds["account_address"])
    transfer = transfer_spot_usdc_to_perps(exchange, amount_usd=args.amount_usd)
    if args.settle_wait_seconds > 0:
        time.sleep(args.settle_wait_seconds)
    after_spot = fetch_spot_snapshot(info, creds["account_address"])
    after_perp = fetch_account_snapshot(info, creds["account_address"])

    print(
        json.dumps(
            {
                "account_address": load_testnet_credentials()["account_address"],
                "before_spot_usdc": before_spot["usdc_total"],
                "before_perp_account_value_usd": before_perp["account_value_usd"],
                "transfer": transfer,
                "after_spot_usdc": after_spot["usdc_total"],
                "after_perp_account_value_usd": after_perp["account_value_usd"],
                "after_perp_withdrawable_usd": after_perp["withdrawable_usd"],
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
    )


if __name__ == "__main__":
    main()

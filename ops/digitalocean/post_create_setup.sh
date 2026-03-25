#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 root@DROPLET_IP [local_env_file]" >&2
  exit 1
fi

REMOTE="$1"
LOCAL_ENV_FILE="${2:-deployment/hyperliquid_testnet.env}"
LOCAL_KEY="${KTD_DO_SSH_KEY:-$HOME/.ssh/ktd_do_ed25519}"

if [[ ! -f "$LOCAL_ENV_FILE" ]]; then
  echo "missing local env file: $LOCAL_ENV_FILE" >&2
  exit 1
fi

if [[ ! -f "$LOCAL_KEY" ]]; then
  echo "missing ssh key: $LOCAL_KEY" >&2
  exit 1
fi

ssh -i "$LOCAL_KEY" -o StrictHostKeyChecking=accept-new "$REMOTE" "mkdir -p /etc/ktd"
scp -i "$LOCAL_KEY" "$LOCAL_ENV_FILE" "$REMOTE:/tmp/hyperliquid-testnet.env"
ssh -i "$LOCAL_KEY" "$REMOTE" <<'EOF'
set -euo pipefail
install -m 600 /tmp/hyperliquid-testnet.env /etc/ktd/hyperliquid-testnet.env
rm -f /tmp/hyperliquid-testnet.env
systemctl daemon-reload
systemctl enable --now ktd-hyperliquid-testnet.timer
systemctl status --no-pager ktd-hyperliquid-testnet.timer
/opt/KalenTheDon/.venv/bin/python /opt/KalenTheDon/src/deployment/hyperliquid_testnet_runner.py --slippage-bps 10.0
/opt/KalenTheDon/.venv/bin/python /opt/KalenTheDon/src/deployment/hyperliquid_testnet_status.py
EOF

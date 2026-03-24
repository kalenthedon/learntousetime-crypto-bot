# Hyperliquid Testnet VPS Setup

This repo now includes a server-ready hourly service for Hyperliquid testnet execution.

## Assumptions

- Ubuntu 24.04 or similar
- repo path on server: `/opt/KalenTheDon`
- systemd available

## Bootstrap

```bash
sudo apt update
sudo apt install -y git python3 python3-venv
sudo mkdir -p /opt
cd /opt
sudo git clone https://github.com/kalenthedon/KalenTheDon.git
sudo chown -R "$USER":"$USER" /opt/KalenTheDon
cd /opt/KalenTheDon
python3 -m venv .venv
./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -r requirements.txt
./.venv/bin/pip install hyperliquid-python-sdk
```

## Secrets

Create the env file:

```bash
sudo mkdir -p /etc/ktd
sudo cp /opt/KalenTheDon/deployment/hyperliquid_testnet.env.example /etc/ktd/hyperliquid-testnet.env
sudo chmod 600 /etc/ktd/hyperliquid-testnet.env
sudo nano /etc/ktd/hyperliquid-testnet.env
```

Required values:
- `HYPERLIQUID_TESTNET_SECRET_KEY`
- `HYPERLIQUID_TESTNET_ACCOUNT_ADDRESS`

## Install Service

```bash
sudo cp /opt/KalenTheDon/ops/systemd/ktd-hyperliquid-testnet.service /etc/systemd/system/
sudo cp /opt/KalenTheDon/ops/systemd/ktd-hyperliquid-testnet.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ktd-hyperliquid-testnet.timer
systemctl list-timers | grep ktd-hyperliquid-testnet
```

## Manual Smoke Test

```bash
cd /opt/KalenTheDon
set -a
source /etc/ktd/hyperliquid-testnet.env
set +a
./.venv/bin/python src/deployment/hyperliquid_testnet_runner.py --slippage-bps 10.0
./.venv/bin/python src/deployment/hyperliquid_testnet_status.py
```

## Logs

- runner log: `/opt/KalenTheDon/deployment/hyperliquid_testnet_runner.log`
- state: `/opt/KalenTheDon/deployment/hyperliquid_testnet_state.json`
- signal log: `/opt/KalenTheDon/deployment/hyperliquid_testnet_signal_log.csv`
- order log: `/opt/KalenTheDon/deployment/hyperliquid_testnet_order_log.csv`

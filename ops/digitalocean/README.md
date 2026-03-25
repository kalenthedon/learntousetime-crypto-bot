# DigitalOcean Setup

This is the provider-specific path for hosting the working Hyperliquid testnet bot on a DigitalOcean Droplet.

## What Is Already Ready

- Hyperliquid testnet execution runner
- systemd service + timer
- provider bootstrap files in this folder
- dedicated SSH key created locally at:
  - `/Users/kalenthedon/.ssh/ktd_do_ed25519`
  - `/Users/kalenthedon/.ssh/ktd_do_ed25519.pub`

Public key:

```text
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICwUbdgct5VJES4m92BoXMj2vmC3oYKNPpiDo6OdyKz1 ktd-digitalocean
```

## Recommended Droplet

- provider: DigitalOcean
- image: Ubuntu 24.04 LTS
- size: Basic / Regular / 1 vCPU / 2 GB RAM
- region: whichever is closest to you or Hyperliquid connectivity you prefer
- auth: SSH key only

## Create The Droplet In The UI

1. Add the SSH public key above to DigitalOcean.
2. Create a Droplet with Ubuntu 24.04.
3. Paste [cloud-init.yaml](/Users/kalenthedon/KalenTheDon/ops/digitalocean/cloud-init.yaml) into the user-data / cloud-init field.
4. Create the Droplet.
5. Wait a minute or two for cloud-init to finish.

## First SSH Test

```bash
ssh -i ~/.ssh/ktd_do_ed25519 root@YOUR_DROPLET_IP
```

Check that bootstrap completed:

```bash
cloud-init status --wait
ls /opt/KalenTheDon
systemctl status --no-pager ktd-hyperliquid-testnet.timer || true
```

## Push Secrets And Enable The Bot

From your local repo:

```bash
chmod +x ops/digitalocean/post_create_setup.sh
ops/digitalocean/post_create_setup.sh root@YOUR_DROPLET_IP
```

That script will:
- copy `deployment/hyperliquid_testnet.env` to `/etc/ktd/hyperliquid-testnet.env`
- install permissions
- enable the timer
- run one manual Hyperliquid testnet cycle
- print status

## Ongoing Commands On The Droplet

```bash
systemctl list-timers | grep ktd-hyperliquid-testnet
systemctl status --no-pager ktd-hyperliquid-testnet.timer
journalctl -u ktd-hyperliquid-testnet.service -n 100 --no-pager
cat /opt/KalenTheDon/deployment/hyperliquid_testnet_runner.log
/opt/KalenTheDon/.venv/bin/python /opt/KalenTheDon/src/deployment/hyperliquid_testnet_status.py
```

## Dashboard

A lightweight status dashboard can run continuously on the Droplet.

Service file:
- [ktd-hyperliquid-dashboard.service](/Users/kalenthedon/KalenTheDon/ops/systemd/ktd-hyperliquid-dashboard.service)

It serves:
- `/` HTML dashboard
- `/status.json` JSON status

Default URL:

```text
http://YOUR_DROPLET_IP:8787
```

Install it on the Droplet:

```bash
cp /opt/KalenTheDon/ops/systemd/ktd-hyperliquid-dashboard.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now ktd-hyperliquid-dashboard.service
systemctl status --no-pager ktd-hyperliquid-dashboard.service
```

If you use a DigitalOcean firewall, allow inbound TCP `8787` from your IP only.

## Local Shortcuts

After opening a new local terminal:

```bash
ktd-do-ssh
ktd-do-timer
ktd-do-logs
ktd-do-hl-check
ktd-do-hl-once
ktd-do-dashboard-status
ktd-do-dashboard-logs
```

These are defined in [project_aliases.zsh](/Users/kalenthedon/KalenTheDon/project_aliases.zsh).

## Operating The Droplet

Normal day-to-day:
- let `ktd-hyperliquid-testnet.timer` run automatically
- use `ktd-do-hl-check` to see current exchange state
- use `ktd-do-logs` if a cycle fails

When updating the repo on the server:

```bash
ktd-do-ssh
cd /opt/KalenTheDon
git pull origin main
./.venv/bin/pip install -r requirements.txt
systemctl daemon-reload
systemctl restart ktd-hyperliquid-testnet.timer
```

When you want one immediate cycle outside the schedule:

```bash
ktd-do-hl-once
```

If you need to pause the bot:

```bash
ktd-do-ssh
systemctl stop ktd-hyperliquid-testnet.timer
systemctl disable ktd-hyperliquid-testnet.timer
```

To resume:

```bash
ktd-do-ssh
systemctl enable --now ktd-hyperliquid-testnet.timer
```

## Notes

- runtime signal source on the VPS will be Hyperliquid live bars
- research source remains Binance Futures
- the VPS should use the real trading account address plus your testnet signing wallet secret via `/etc/ktd/hyperliquid-testnet.env`
- sklearn is pinned to `1.6.1` to match the saved model bundle

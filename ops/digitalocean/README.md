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

## Notes

- runtime signal source on the VPS will be Hyperliquid live bars
- research source remains Binance Futures
- the VPS should use the real trading account address plus your testnet signing wallet secret via `/etc/ktd/hyperliquid-testnet.env`

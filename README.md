# Learn To Use Time Crypto Bot

Crypto trading research and deployment repo for Learn To Use Time Academy.

This repo focuses on:
- walk-forward validated ML trading systems
- crypto market research and promotion gates
- paper trading and exchange-execution validation
- VPS-based bot operations

## Current Live Research Focus

Primary approved path:
- market: `ETH`
- venue for research: `Binance Futures`
- venue for paper execution: `Hyperliquid testnet`
- style: short-term ML-assisted short bot

In plain English:
- the bot looks for short-term downside probability
- it prefers sideways conditions over strong bullish trends
- it avoids unusually high-volatility setups
- it exits when the edge fades or the market flips bullish

## Repo Structure

- `src/data/`
  - market data ingestion
- `src/ml/`
  - features, labels, and walk-forward training
- `src/backtests/`
  - full research and validation entrypoints
- `src/deployment/`
  - live manifests, paper execution, Hyperliquid testnet runner, and runtime state
- `src/analysis/`
  - diagnostics and market-regime analysis
- `experiments/`
  - research artifacts and summary outputs
- `ops/`
  - VPS and operational helpers

## Main Commands

Run the main backtest pipeline:

```bash
./.venv/bin/python -m src.backtests.run_ml_backtest
```

Run one live signal cycle:

```bash
./.venv/bin/python src/deployment/signal_runner.py
```

Run one Hyperliquid testnet execution cycle:

```bash
./.venv/bin/python src/deployment/hyperliquid_testnet_runner.py
```

Check Hyperliquid readiness:

```bash
./.venv/bin/python src/deployment/hyperliquid_testnet_readiness.py
```

## Notes

- This repo is intentionally crypto-only.
- The SPY options bot lives in a separate repo:
  - `https://github.com/kalenthedon/learntousetime-spy-options-bot`
- Operational details live in [SOP.MD](/Users/kalenthedon/Projects/LearnToUseTime-CryptoBot/SOP.MD).

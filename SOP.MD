# KalenTheDon Trading Research + Ops SOP

## Mission

Build and operate crypto trading bots that are:

- walk-forward validated
- robust to fees and regime changes
- reproducible
- promoted only when they clear explicit live gates

Current operating rule:
- ETH on Binance Futures is the only approved live candidate.
- LTC on Binance Futures is the best separate-bot research candidate, but it is not approved yet.

## Current Strategy In Plain English

The approved ETH bot is a short-term shorting bot.

What it does:
- watches the model’s probability that price will drop over the next few hours
- only considers shorts when the market is sideways instead of strongly bullish
- prefers setups where price is slightly above its 50-bar average
- avoids unusually high-volatility conditions
- exits when the short edge fades or the market flips bullish

In simple terms:
- it tries to short temporary overextension, not call huge macro crashes

## Current Approved ETH Bot

Source of truth:
- [live_strategy_manifest.json](/Users/kalenthedon/KalenTheDon/deployment/live_strategy_manifest.json)
- [live_candidate_policy.json](/Users/kalenthedon/KalenTheDon/experiments/live_candidate_policy.json)

Current approved variant:
- `policy_sideways_above_ema50_pvfloor_0p0025_vrmax_1p00_hold_6_band_0.49_0.70_exitbull`

Key metrics:
- return: `+22.83%`
- profit factor: `1.337`
- max drawdown: `-18.36%`
- trades: `91`
- trades/year: `20.8`
- recent-window robustness: passed
- temporal stability: passed
- cost resilience: passed through `1.5x` commission stress

## Current Separate-Bot Research Status

ETH / Binance Futures:
- approved for paper trading now

LTC / Binance Futures:
- strongest second-bot candidate
- latest portability result:
  - return `+92.77%`
  - profit factor `1.824`
  - max drawdown `-24.40%`
  - trades `117`
- not approved yet because worst segment return is still too weak

Other tested markets:
- BTC, SOL, XRP, DOGE, ADA, AVAX, BNB, LINK do not currently justify their own bot on the ETH template

## Commands You Will Actually Use

These aliases are auto-loaded from [project_aliases.zsh](/Users/kalenthedon/KalenTheDon/project_aliases.zsh) through `~/.zshrc`.

Open a new VS Code terminal, then use:

- `ktd-cd`
  - go to the repo
- `ktd-status`
  - quick repo status + latest commit
- `ktd-dashboard`
  - rebuild and open the research dashboard summary
- `ktd-backtest`
  - run the full backtest / promotion pipeline
- `ktd-portability`
  - run the saved cross-market portability script
- `ktd-signal`
  - run one live signal cycle against the current manifest
- `ktd-paper-once`
  - refresh market data and run one paper-trading cycle
- `ktd-paper-daemon`
  - keep paper trading running continuously for the approved bot
- `ktd-paper-check`
  - readable paper account/performance/last-signal report
- `ktd-paper-check-json`
  - machine-readable paper report for scripts/debugging
- `ktd-paper-report`
  - same readable report as `ktd-paper-check`
- `ktd-paper-signals`
  - inspect the latest paper-trading signal decisions
- `ktd-paper-trades`
  - inspect completed paper trades
- `ktd-paper-state`
  - inspect current paper position/equity state

## Restarting VS Code

When VS Code restarts, you do not need to rebuild everything.

What to do:

1. Open a fresh terminal.
2. Run `ktd-status`.
3. Run `ktd-dashboard` if you want the latest research summary.
4. If paper trading should be active:
   - either start `ktd-paper-daemon`
   - or confirm the hourly cron scheduler is active outside VS Code
5. Run `ktd-paper-check`.

Why:
- aliases are loaded automatically in new terminals from `~/.zshrc`
- the approved manifest already exists on disk
- the paper trader uses persistent files in `deployment/`, so it can resume state
- `ktd-paper-check` tells you whether paper trading has actually been advancing

## Paper Trading

### What Exists Now

Paper trading is implemented in:
- [paper_trade_runner.py](/Users/kalenthedon/KalenTheDon/src/deployment/paper_trade_runner.py)
- [paper_trade_daemon.py](/Users/kalenthedon/KalenTheDon/src/deployment/paper_trade_daemon.py)

Paper-trading files:
- state: [paper_runtime_state.json](/Users/kalenthedon/KalenTheDon/deployment/paper_runtime_state.json)
- signal log: [paper_signal_log.csv](/Users/kalenthedon/KalenTheDon/deployment/paper_signal_log.csv)
- trade log: [paper_trade_log.csv](/Users/kalenthedon/KalenTheDon/deployment/paper_trade_log.csv)

### What `ktd-paper-once` Does

On each run it:
- refreshes the market data CSV for the manifest symbol
- runs one approved signal cycle
- applies the manifest commission assumption
- applies the configured paper slippage assumption
- updates paper position state
- records realized paper trades, fill prices, fees, slippage, and equity when exits happen

Current paper realism defaults:
- commission: pulled from the approved live manifest cost block
- slippage: `5 bps` per side by default in [paper_trade_runner.py](/Users/kalenthedon/KalenTheDon/src/deployment/paper_trade_runner.py)

Important:
- cron itself does **not** model fees or slippage
- cron is only the scheduler
- the realism comes from the paper-trade runner logic and its assumptions

### What `ktd-paper-daemon` Does

It is a long-running loop.

It:
- runs once immediately
- then sleeps until just after the next 1h candle should be closed
- refreshes market data
- runs the next paper cycle
- repeats forever

This means:
- you do **not** need to manually trigger it every hour
- “schedule it hourly” means “run one decision per new hourly candle,” not “sit there and click it by hand”

## Scheduler vs Perpetual Process

For a 1h strategy, there are two valid operating models:

### Option A: Scheduler

Run one cycle every hour a few minutes after the candle closes.

Pros:
- simpler
- more fault-tolerant
- easier to restart

Example cron:

```bash
5 * * * * cd /Users/kalenthedon/KalenTheDon && ./.venv/bin/python src/deployment/paper_trade_runner.py --slippage-bps 5.0 >> deployment/paper_trade_runner.log 2>&1
```

### Option B: Perpetual Process

Run:

```bash
ktd-paper-daemon
```

Pros:
- one command
- no external scheduler needed

Cons:
- if the terminal/process dies, paper trading stops until restarted

Recommended:
- use the scheduler for reliability
- use the daemon while actively monitoring from VS Code

Installed on this machine now:

```cron
5 * * * * cd /Users/kalenthedon/KalenTheDon && ./.venv/bin/python src/deployment/paper_trade_runner.py --slippage-bps 5.0 >> deployment/paper_trade_runner.log 2>&1
```

## What To Run And Why

### Daily / Normal Ops

- `ktd-paper-daemon` or the hourly scheduler
  - keeps ETH paper trading active
- `ktd-paper-check`
  - confirms the paper engine is updating and shows equity, PnL, fees, win rate, PF, and latest decision
- `ktd-paper-check-json`
  - same information in JSON form
- `ktd-paper-signals`
  - confirms what the bot is deciding
- `ktd-paper-trades`
  - shows realized paper fills/PnL

### Research / Strategy Updates

- `ktd-backtest`
  - refreshes experiments, promotion logic, live candidate artifacts, and manifest
- `ktd-dashboard`
  - inspect latest leaderboard, live candidate, portability, and freshness sections
- `ktd-portability`
  - evaluate whether a different market deserves its own separate bot

## Promotion Rule

Do not treat a strategy as operationally ready unless it clears:

- trade count floor
- trades/year floor
- profit factor floor
- drawdown floor
- temporal stability
- recent-window robustness
- cost resilience

Paper trading is the bridge between:
- “approved on research artifacts”
- and “safe enough to consider real execution”

To make paper trading more realistic:
- keep commission and slippage assumptions explicit
- compare paper fills against the backtest cost assumptions
- increase slippage assumptions before risking capital
- eventually move from local cron to an always-on server or VPS

If your PC is off:
- local cron will not run
- true always-on trading requires a separate machine that stays on, such as a VPS, cloud VM, or dedicated server
- local paper trading is fine for now, but live money should not depend on your laptop staying awake

## Current Recommendation

Do now:
- paper trade ETH
- continue LTC research as a separate bot candidate

Do not do yet:
- deploy LTC live
- treat cross-asset portability as solved
- assume a single multi-coin bot is better than separate bots

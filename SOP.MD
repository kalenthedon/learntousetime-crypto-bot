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
- stock options are now a separate research branch, not part of the current crypto deployment path

Execution venue note:
- the approved ETH strategy is still validated on Binance Futures data
- Hyperliquid can now be used as the paper-execution venue
- Hyperliquid testnet execution now uses live Hyperliquid bars for runtime inference, while Binance remains the research / backtest source of truth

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

## Options Bot Status

Options are now treated as their own bot family.

Current state:
- no approved options bot yet
- no options paper/live execution venue is wired yet
- the repo now contains an options research bootstrap only

Starter files:
- env template: [alpaca_options.env.example](/Users/kalenthedon/KalenTheDon/deployment/alpaca_options.env.example)
- [alpaca_options.py](/Users/kalenthedon/KalenTheDon/src/data/alpaca_options.py)
- [contracts.py](/Users/kalenthedon/KalenTheDon/src/options/contracts.py)
- [features.py](/Users/kalenthedon/KalenTheDon/src/options/features.py)
- [labels.py](/Users/kalenthedon/KalenTheDon/src/options/labels.py)
- [capture_alpaca_option_chain.py](/Users/kalenthedon/KalenTheDon/src/options/capture_alpaca_option_chain.py)
- [collect_alpaca_option_history.py](/Users/kalenthedon/KalenTheDon/src/options/collect_alpaca_option_history.py)
- [universe.py](/Users/kalenthedon/KalenTheDon/src/options/universe.py)
- [run_options_research.py](/Users/kalenthedon/KalenTheDon/src/backtests/run_options_research.py)
- [options_bot_plan.md](/Users/kalenthedon/KalenTheDon/ops/options/options_bot_plan.md)

What this branch does now:
- captures a live filtered option chain from Alpaca
- can append repeated filtered snapshots into a local history CSV
- validates a flat option-chain snapshot dataset
- builds option-specific features
- builds a first-pass premium-return label
- runs walk-forward ML research with logistic regression
- writes a summary JSON to `experiments/options_research_summary.json`

What it does not do yet:
- model assignment / exercise
- place paper or live option orders
- run a full options PnL backtest with strike/expiry roll logic

Chosen first path:
- underlying: `SPY`
- structure: `single-leg long puts`
- contract window: roughly `7-21 DTE`
- liquidity bias: moderate-delta puts with tighter spreads and meaningful open interest

Reason:
- `SPY` has the cleanest retail options liquidity
- ETF options avoid single-stock earnings noise as the first build
- long puts keep max loss capped at premium paid
- this aligns with the downside-prediction DNA already proven in the crypto branch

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
- `ktd-options-research`
  - run the starter options ML research pipeline on a chain-snapshot CSV
- `ktd-options-capture`
  - capture the current filtered Alpaca option chain for the SPY long-put branch
- `ktd-options-collect`
  - append one filtered SPY put-chain snapshot into the local options history CSV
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
- `ktd-hl-testnet-once`
  - run one Hyperliquid testnet execution cycle for the approved bot
- `ktd-hl-testnet-daemon`
  - keep Hyperliquid testnet execution running continuously
- `ktd-hl-testnet-transfer <amount>`
  - transfer testnet USDC from spot to perps
- `ktd-hl-testnet-check`
  - readable Hyperliquid testnet status report
- `ktd-hl-testnet-check-json`
  - machine-readable Hyperliquid testnet status
- `ktd-hl-testnet-readiness`
  - go-live readiness summary based on Hyperliquid testnet logs
- `ktd-do-ssh`
  - SSH into the DigitalOcean Droplet
- `ktd-do-timer`
  - show the VPS timer status
- `ktd-do-logs`
  - show the last VPS service logs
- `ktd-do-hl-check`
  - show the VPS Hyperliquid bot status
- `ktd-do-hl-once`
  - force one immediate VPS Hyperliquid cycle
- `ktd-do-hl-readiness`
  - show the VPS Hyperliquid go-live readiness summary
- `ktd-do-dashboard`
  - open the VPS dashboard in a browser
- `ktd-do-dashboard-status`
  - show the VPS dashboard service status
- `ktd-do-dashboard-logs`
  - show the VPS dashboard logs
- `ktd-notion-check`
  - verify the Notion integration token and parent-page access
- `ktd-notion-bootstrap-dry`
  - preview which course pages would be created under the selected Notion parent page
- `ktd-notion-bootstrap`
  - create the saved Learn To Use Time course shell in Notion without touching existing child pages
- `ktd-notion-bootstrap-support-dry`
  - preview creation of support pages like the student project template and capstone checklist
- `ktd-notion-bootstrap-support`
  - create the saved support pages under the selected Notion parent page
- `ktd-notion-course-map-dry`
  - preview creation of the clean Course Map page in Notion
- `ktd-notion-course-map`
  - create the clean Course Map page that maps old pages into the new module structure
- `ktd-notion-lessons-dry`
  - preview rewriting selected lesson pages with saved student-ready content
- `ktd-notion-lessons`
  - replace selected lesson scaffolds with richer student-ready lesson content
- `ktd-notion-finishers-dry`
  - preview appending standardized review and next-step sections to lesson pages
- `ktd-notion-finishers`
  - append standardized review and next-step sections to lesson pages without replacing the main lesson body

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

Hyperliquid testnet execution is implemented in:
- [hyperliquid_testnet.py](/Users/kalenthedon/KalenTheDon/src/deployment/hyperliquid_testnet.py)
- [hyperliquid_testnet_runner.py](/Users/kalenthedon/KalenTheDon/src/deployment/hyperliquid_testnet_runner.py)
- [hyperliquid_testnet_daemon.py](/Users/kalenthedon/KalenTheDon/src/deployment/hyperliquid_testnet_daemon.py)
- [hyperliquid_testnet_status.py](/Users/kalenthedon/KalenTheDon/src/deployment/hyperliquid_testnet_status.py)
- [hyperliquid_testnet_readiness.py](/Users/kalenthedon/KalenTheDon/src/deployment/hyperliquid_testnet_readiness.py)

Hyperliquid testnet files:
- env template: [hyperliquid_testnet.env.example](/Users/kalenthedon/KalenTheDon/deployment/hyperliquid_testnet.env.example)
- state: [hyperliquid_testnet_state.json](/Users/kalenthedon/KalenTheDon/deployment/hyperliquid_testnet_state.json)
- signal log: [hyperliquid_testnet_signal_log.csv](/Users/kalenthedon/KalenTheDon/deployment/hyperliquid_testnet_signal_log.csv)
- order log: [hyperliquid_testnet_order_log.csv](/Users/kalenthedon/KalenTheDon/deployment/hyperliquid_testnet_order_log.csv)

Unified-account note:
- when the Hyperliquid account is flat, perp margin can read as `0` even though unified spot USDC still exists
- the Hyperliquid status command and web dashboard therefore show both perp account value and spot USDC, plus which source is currently driving the displayed account value

Execution note:
- Hyperliquid testnet entries now retry with a slippage ladder of `10,20,50,100 bps`
- this is to avoid false paper failures where the signal is valid but the first market-open attempt does not cross the resting book
- treat frequent retries or order rejects as an execution warning, not as proof that the strategy edge is broken

## What We Need Before Live Capital

This bot is low-frequency. The approved ETH branch only does about `20.8` trades per year in research, so paper trading will accumulate evidence slowly.

Minimum standard before tiny live capital:
- at least `30` calendar days of clean Hyperliquid paper execution
- at least `3` actionable signals on Hyperliquid
- at least `3` exchange order attempts
- no unresolved auth / scheduling / data-source / state-sync issues
- order fill rate at least `90%`
- no recurring rejected-order pattern
- paper behavior should broadly match the approved logic:
  - mostly sideways-regime entries
  - no obvious drift in signal frequency
  - no repeated disagreement between local signal state and exchange position state

Better standard before meaningful live capital:
- `90+` calendar days on Hyperliquid
- roughly `8-10` completed trades or more
- execution logs remain stable through multiple entries and exits
- realized paper fills still look acceptable after fees and realistic slippage
- no major drift versus the approved research profile

Use:
- `ktd-hl-testnet-readiness`
- `ktd-do-hl-readiness`

Interpretation:
- if the strategy is profitable in backtests but paper execution keeps failing to fill or syncing incorrectly, do **not** go live
- if execution is clean but the live signal mix looks materially different from the research profile, keep paper trading longer
- the purpose of this stage is to validate operational reality, not to re-prove the entire strategy from scratch

## Notion Setup

Files:
- env template: [notion.env.example](/Users/kalenthedon/KalenTheDon/deployment/notion.env.example)
- course structure: [course_structure.json](/Users/kalenthedon/KalenTheDon/ops/notion/course_structure.json)
- support pages: [course_support_pages.json](/Users/kalenthedon/KalenTheDon/ops/notion/course_support_pages.json)
- course map: [course_map.json](/Users/kalenthedon/KalenTheDon/ops/notion/course_map.json)
- lesson pages: [lesson_pages_foundations.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_pages_foundations.json)
- advanced lesson pages: [lesson_pages_advanced.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_pages_advanced.json)
- core deep-dive pages: [lesson_pages_core_deepdive.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_pages_core_deepdive.json)
- ops polish pages: [lesson_pages_ops_polish.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_pages_ops_polish.json)
- navigation pages: [lesson_pages_navigation.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_pages_navigation.json)
- lesson finishers: [lesson_page_finishers.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_page_finishers.json)
- launch track pages: [lesson_pages_launch_track.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_pages_launch_track.json)
- labs deep-dive pages: [lesson_pages_labs_deepdive.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_pages_labs_deepdive.json)
- common mistakes pages: [lesson_page_common_mistakes.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_page_common_mistakes.json)
- visual summary pages: [lesson_pages_visual_summaries.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_pages_visual_summaries.json)
- case study pages: [lesson_pages_case_studies.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_pages_case_studies.json)
- academy rollout pages: [lesson_pages_academy_rollout.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_pages_academy_rollout.json)
- academy script pages: [lesson_pages_academy_scripts.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_pages_academy_scripts.json)
- publishing asset pages: [lesson_pages_publishing_assets.json](/Users/kalenthedon/KalenTheDon/ops/notion/lesson_pages_publishing_assets.json)
- sync script: [notion_sync.py](/Users/kalenthedon/KalenTheDon/src/ops/notion_sync.py)

Setup flow:
1. Create a Notion internal integration.
2. Copy [notion.env.example](/Users/kalenthedon/KalenTheDon/deployment/notion.env.example) to `deployment/notion.env`.
3. Put the integration token in `NOTION_API_TOKEN`.
4. Put the root course page id in `NOTION_PARENT_PAGE_ID`.
5. Share that Notion root page with the integration.
6. Run `ktd-notion-check`.
7. Run `ktd-notion-bootstrap-dry`.
8. Run `ktd-notion-bootstrap` once the preview looks correct.
9. Run `ktd-notion-bootstrap-support` to create supporting course pages.
10. Run `ktd-notion-course-map` to create the clean top-level course map page.
11. Run `ktd-notion-lessons` to hydrate the teaching pages from the saved lesson specs.

Behavior:
- the bootstrap command creates only missing child pages under the chosen parent page
- it does not delete or overwrite existing child pages
- this is intentional so we can compare your current workspace to the target structure before making bigger edits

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

## Hyperliquid Testnet Setup

Use this when you want exchange-level paper execution instead of local simulated fills.

1. Create a Hyperliquid testnet wallet or API wallet.
2. Fund it with the official testnet faucet.
3. Copy [hyperliquid_testnet.env.example](/Users/kalenthedon/KalenTheDon/deployment/hyperliquid_testnet.env.example) to `deployment/hyperliquid_testnet.env`.
4. Export the variables into your shell:

```bash
set -a
source deployment/hyperliquid_testnet.env
set +a
```

5. Run one cycle:

```bash
ktd-hl-testnet-once
```

If the account has spot USDC but perp balance is still zero:

```bash
ktd-hl-testnet-transfer 100
```

6. Check status:

```bash
ktd-hl-testnet-check
```

Practical note:
- this tests the real exchange order/account flow
- it uses Hyperliquid live bars for runtime signal generation
- it does not mean the strategy itself is now validated on deep Hyperliquid history
- current validation still comes from Binance ETH 1h research artifacts

## VPS Path

Server-ready files now exist:
- service: [ktd-hyperliquid-testnet.service](/Users/kalenthedon/KalenTheDon/ops/systemd/ktd-hyperliquid-testnet.service)
- timer: [ktd-hyperliquid-testnet.timer](/Users/kalenthedon/KalenTheDon/ops/systemd/ktd-hyperliquid-testnet.timer)
- guide: [README.md](/Users/kalenthedon/KalenTheDon/ops/vps/README.md)
- DigitalOcean guide: [README.md](/Users/kalenthedon/KalenTheDon/ops/digitalocean/README.md)
- DigitalOcean cloud-init: [cloud-init.yaml](/Users/kalenthedon/KalenTheDon/ops/digitalocean/cloud-init.yaml)
- DigitalOcean post-create helper: [post_create_setup.sh](/Users/kalenthedon/KalenTheDon/ops/digitalocean/post_create_setup.sh)

The intended next hosting model is:
- keep research local
- run Hyperliquid testnet execution from a VPS using the systemd timer

Current VPS host:
- DigitalOcean Droplet `167.71.215.65`
- SSH key: `/Users/kalenthedon/.ssh/ktd_do_ed25519`

Daily VPS operations:
- `ktd-do-timer`
  - confirm the hourly timer is still active
- `ktd-do-hl-check`
  - confirm current exchange position/state
- `ktd-do-logs`
  - inspect recent failures or warnings
- `ktd-do-hl-once`
  - run one immediate manual cycle
- `ktd-do-dashboard-status`
  - confirm the web dashboard service is running
- `ktd-do-dashboard`
  - open the dashboard page in a browser

When updating the server after repo changes:
1. `ktd-do-ssh`
2. `cd /opt/KalenTheDon`
3. `git pull origin main`
4. `./.venv/bin/pip install -r requirements.txt`
5. `systemctl daemon-reload`
6. `systemctl restart ktd-hyperliquid-testnet.timer`

Runtime compatibility note:
- sklearn is pinned to `1.6.1` because the saved live model bundle was built with that version

Dashboard note:
- the Droplet can now host a lightweight status page
- recommended access pattern is to expose port `8787` only to your IP through the DigitalOcean firewall

## Current Recommendation

Do now:
- paper trade ETH
- continue LTC research as a separate bot candidate

Do not do yet:
- deploy LTC live
- treat cross-asset portability as solved
- assume a single multi-coin bot is better than separate bots

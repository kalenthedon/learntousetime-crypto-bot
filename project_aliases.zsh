export KTD_REPO="/Users/kalenthedon/KalenTheDon"
export KTD_PY="$KTD_REPO/.venv/bin/python"

alias ktd-cd='cd "$KTD_REPO"'
alias ktd-venv='source "$KTD_REPO/.venv/bin/activate"'
alias ktd-status='cd "$KTD_REPO" && git status --short && git log --oneline -1'
alias ktd-dashboard='cd "$KTD_REPO" && "$KTD_PY" experiments/scripts/summarize_experiments.py'
alias ktd-backtest='cd "$KTD_REPO" && "$KTD_PY" -m src.backtests.run_ml_backtest'
alias ktd-portability='cd "$KTD_REPO" && "$KTD_PY" experiments/scripts/run_cross_market_portability.py --policy-source HEAD'
alias ktd-signal='cd "$KTD_REPO" && "$KTD_PY" src/deployment/signal_runner.py'
alias ktd-paper-once='cd "$KTD_REPO" && "$KTD_PY" src/deployment/paper_trade_runner.py'
alias ktd-paper-daemon='cd "$KTD_REPO" && "$KTD_PY" src/deployment/paper_trade_daemon.py --run-immediately'
alias ktd-paper-check='cd "$KTD_REPO" && "$KTD_PY" src/deployment/paper_trade_status.py'
alias ktd-paper-check-json='cd "$KTD_REPO" && "$KTD_PY" src/deployment/paper_trade_status.py --json'
alias ktd-paper-report='cd "$KTD_REPO" && "$KTD_PY" src/deployment/paper_trade_status.py'
alias ktd-paper-signals='cd "$KTD_REPO" && tail -n 20 deployment/paper_signal_log.csv'
alias ktd-paper-trades='cd "$KTD_REPO" && tail -n 20 deployment/paper_trade_log.csv'
alias ktd-paper-state='cd "$KTD_REPO" && cat deployment/paper_runtime_state.json'

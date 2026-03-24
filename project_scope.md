Ultimate goal: produce a profitable, robust, and eventually live-deployable automated trading strategy. Research, diagnostics, and validation are only valuable insofar as they improve the odds of real-world trading success.

Read this project context first and treat it as the governing SOP/spec for the repo work:
[Paste PROJECT_SCOPE.md or your SOP file here if not already in repo]

Then inspect the current repository before changing anything.

Core mission:
Build a profitable, robust, and eventually deployable automated trading strategy for live trading.
Research is not being done for its own sake. Research, validation, and diagnostics exist to produce a strategy that can survive real-market deployment.

Priority order:
1. correctness
2. robustness
3. reproducibility
4. deployability
5. operational simplicity
6. speed
7. PnL optimization only after the above are satisfied

Non-negotiables:
- no leakage
- no lookahead bias
- no PnL-led model selection
- no fake robustness
- diagnostics first
- strategy must be capable of eventual live implementation
- preserve a path toward production deployment, not just notebook-grade experimentation

Trading objective:
We are trying to discover and refine a strategy that can eventually be automated in a real environment.
That means all changes should be evaluated not just for research cleanliness, but also for:
- signal stability
- execution realism
- maintainability
- ability to integrate into a real trading pipeline later
- consistency across market regimes
- acceptable trade frequency and sample size

Current active interpretation:
- current label is a downside label; do NOT flip it
- short-only downside-aligned execution is the active valid path
- long-only should be treated only as an inverse/downside-interpretation experiment, not the deployment baseline
- trades >= 30 remains a practical minimum filter, but the bigger goal is discovering a repeatable edge that could survive live automation

Your task:
1. Inspect git status and current branch
2. Read the exact current contents of the key files involved
3. Summarize the current implementation state against the mission above
4. Identify what is already correct, what is outdated, and what still blocks eventual real deployment
5. Do not make blind edits
6. Preserve backward compatibility with experiment logging CSVs unless a schema change is explicitly justified

Primary objective for this phase:
Promote short-only downside-aligned execution as the active research/deployment candidate and clean up logging/dashboard/leaderboard logic so long vs short results are represented correctly.

Secondary objective:
Flag anything in the current implementation that would make future live deployment harder, such as:
- misleading metrics
- unclear signal interpretation
- weak separation between experiment logic and deployable logic
- brittle logging/reporting
- unrealistic assumptions in evaluation

Before editing:
- give me a concise audit of the relevant files
- list the exact changes you want to make
- explain why each change is needed
- explicitly state how each proposed change helps either correctness, robustness, or eventual deployment readiness

Then:
- apply the patch carefully
- show diffs or summarize exact file edits
- run the relevant verification command(s)
- report whether the dashboard/leaderboard/logging now reflects the intended short-only baseline correctly
- note any remaining blockers between current research code and eventual live automation

Deployment awareness rules:
- Prefer implementations that can later be ported into live execution
- Avoid research code that cannot realistically map to production
- Separate exploratory logic from deployable strategy logic when possible
- Favor stable, interpretable signals over fragile overfit behavior
- Track metrics that matter for real trading, not just backtest cosmetics
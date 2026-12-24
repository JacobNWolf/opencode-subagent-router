---
'@jacobwolf/opencode-subagent-router': minor
---

Add retry-adjusted utility routing, structured fallback evaluation, rework signals, collapsed automatic ladders, and telemetry CLI commands:

- Limit automatic cross-model ladders to at most 3 rungs: cheapest `lookup`, strongest cross-model `bounded`, and optional same-model `focused`. Keep explicit `routes` unchanged.
- Replace index selection in the fallback evaluator with a model-agnostic 5-field JSON assessment (`kind`, `scope`, `reasoning`, `edits`, `confidence`), and map each task upward-only onto the active ladder.
- Add top-level `costWeight` (`0` to `2`, default `0.25`) and hierarchical two-tier escalation across all telemetry users: check similarity-weighted vector neighbors first (`>= 3` samples), then fall back to per-`(canonical_model, agent)` SQLite aggregates (`>= 5` samples). Use a 90% one-sided Wilson upper bound and observed `cost_usd` ratios to step up across healthy rungs until utility passes or the parent model is used.
- Add SQLite migration `0005` (`canonical_model`, `qualified_model`, `canonical_resolved`, `parent_canonical_model`, `parent_canonical_resolved`, `cost_ratio`, `settled_at`, `outcome_updated_at`), detect loop thrash on `>= 4` same-file step edits or `>= 20` steps on `bounded` runs, and mark downgraded `ok` runs as `rework` when the parent session or a strictly higher-tier subagent edits the same files within 2 minutes.
- Add read-only `stats` and `eval` CLI subcommands (`npx @jacobwolf/opencode-subagent-router@latest stats|eval`) to inspect Wilson 80% CIs, TTFT, cache hits, cost savings, and offline `costWeight` replay.

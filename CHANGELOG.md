# @jacobwolf/opencode-subagent-router

## 0.8.0

### Minor Changes

- bf6917f: Add rich step telemetry, a short-TTL circuit breaker, per-session instruction pinning, and lower-effort lookup defaults:

  - Record token usage (input, output, reasoning, cache read, and cache write), cost in USD, step-1 time to first token, finish reason, and changed files for each subagent run in SQLite (migration `0004`). Classify runs that end with finish reason `length` as `thrash`.
  - Classify transient provider errors (HTTP `408`, `429`, `5xx`, `529`, or positive `retryAfterMs`) as `provider_error`, exclude them from vector history escalation, and trip a short in-memory cooldown per model so native `subagent`, fallback evaluator, and T3 `delegate_task` calls step up to the next healthy rung or parent model. Clear cooldowns only after a newer confirmed child success.
  - Pin routing instructions per root session and parent model so background catalog refreshes do not rewrite `session.instructions` mid-session and break the parent KV prefix cache, while keeping the circuit breaker and catalog price/variant checks active.
  - Prefer `none`, then `minimal`, then `low` reasoning effort on `lookup` rungs when supported by the model, and filter explicit route variants against known catalog models.

- b598013: Add retry-adjusted utility routing, structured fallback evaluation, rework signals, collapsed automatic ladders, and telemetry CLI commands:

  - Limit automatic cross-model ladders to at most 3 rungs: cheapest `lookup`, strongest cross-model `bounded`, and optional same-model `focused`. Keep explicit `routes` unchanged.
  - Replace index selection in the fallback evaluator with a model-agnostic 5-field JSON assessment (`kind`, `scope`, `reasoning`, `edits`, `confidence`), and map each task upward-only onto the active ladder.
  - Add top-level `costWeight` (`0` to `2`, default `0.25`) and hierarchical two-tier escalation across all telemetry users: check similarity-weighted vector neighbors first (`>= 3` samples), then fall back to per-`(canonical_model, agent)` SQLite aggregates (`>= 5` samples). Use a 90% one-sided Wilson upper bound and observed `cost_usd` ratios to step up across healthy rungs until utility passes or the parent model is used.
  - Add SQLite migration `0005` (`canonical_model`, `qualified_model`, `canonical_resolved`, `parent_canonical_model`, `parent_canonical_resolved`, `cost_ratio`, `settled_at`, `outcome_updated_at`), detect loop thrash on `>= 4` same-file step edits or `>= 20` steps on `bounded` runs, and mark downgraded `ok` runs as `rework` when the parent session or a strictly higher-tier subagent edits the same files within 2 minutes.
  - Add read-only `stats` and `eval` CLI subcommands (`npx @jacobwolf/opencode-subagent-router@latest stats|eval`) to inspect Wilson 80% CIs, TTFT, cache hits, cost savings, and offline `costWeight` replay.

## 0.7.2

### Patch Changes

- 37356b8: Wait for background `subagent` sessions to finish before settling telemetry runs. Record actual duration, step counts, tool errors, and execution outcomes when OpenCode emits `session.execution.succeeded`, `session.execution.failed`, or `session.execution.interrupted`.

  Allow compatible subagent downgrades when a candidate supports at least `min(parent.output, 32_768)` output tokens and preserves coding-relevant input modalities (`text`, `image`, and `pdf`) without requiring parent-only `audio` or `video` inputs.

  Resolve upstream Models.dev list prices for subscription providers beyond `claude-agent`, while keeping explicit gateway prices, gateway context tiers, and free models on mixed gateways.

## 0.7.1

### Patch Changes

- edaef69: Steer read-only research to cheaper ladder rungs, retry with live Models.dev metadata when OpenCode's cached catalog lacks a cheaper model such as Gemini 4 Hydrogen, and include the ladder and chosen rung in `parent_downgraded` logs.

## 0.7.0

### Minor Changes

- 7998d1c: Classify interrupted subagent runs by OpenCode's interrupt reason so a user changing their mind no longer counts as a model failure. Only `inactivity` interrupts, and user interrupts followed by a similar re-asked task, now count toward vector escalation. Shutdown and superseded runs record `cancelled`, other user interrupts record `abandoned`, and existing unretried `interrupted` history is reclassified as `abandoned`.

### Patch Changes

- 99f8634: Accept the `opencode` prefix in CLI version output during installation and dry runs. Report unparseable output with explicit override guidance separately from unsupported OpenCode versions.

## 0.6.1

### Patch Changes

- aff6cea: Retry ladder resolution with live Models.dev metadata when OpenCode's cached `models.json` cannot resolve the parent model, so newly released parents (such as Fable 5.2) route to cheaper same-generation models instead of only their own low-effort variant.

## 0.6.0

### Minor Changes

- a92c5d5: Fixes subagent ladder resolution by reading OpenCode's local `models.json` cache (with event-driven invalidation and an 8s live-fetch timeout), excluding `-fast`/`-flex`/`-ultrafast` service-tier siblings, preventing newer expensive models from superseding cheaper same-family models, and appending `parent#low` as the top downgrade rung with semantic rung tiers.
- 4bafa2b: Replaces Jev and OpenRouter with a native same-provider fallback evaluator via OpenCode V2's `experimental.generate.text` API:

  - Adds `src/evaluate.ts` with ladder-aware prompt building, `Effect.Schema` JSON decoding, timeout handling, and verdict mapping.
  - Adds `evaluator` option (`'lowest' | 'none' | ModelRef` or model spec string, defaulting to `'lowest'`) and updates default `timeoutMs` (`3000`) and `confidenceMin` (`0.6`).
  - Removes `src/jev.ts`, `src/decide.ts`, OpenRouter API key resolution, and the installer's OpenRouter auth notice.

- e8605f3: Adds parent-assisted subagent routing via OpenCode V2's keyed `session.instructions` API and `tool.execute.before` guardrails:

  - Adds `mode` option (`'hybrid' | 'parent' | 'classifier'`, defaulting to `'hybrid'`).
  - Syncs capability-labeled downgrade ladders into root session instructions on `session.hook('prompt')` with memoized updates and `session.deleted` cache eviction.
  - Validates parent-chosen models on native `subagent` and T3 `delegate_task` calls, logging `parent_kept`, `parent_downgraded`, `pinned_model`, `parent_omitted`, or stripping invalid models (`invalid_parent_model`) to fail open.

- 9b6b719: Adds local SQLite telemetry (`@effect/sql-sqlite-bun`) and an Effect-based outcome tracker for subagent routing runs:

  - Records routing decisions and post-execution outcome signals (`ok`, `thrash`, `error`, `interrupted`, `retried`) in `$XDG_DATA_HOME/opencode/subagent-router.db` (default `~/.local/share/opencode/subagent-router.db`) via inline migrations and a scoped SQLite client.
  - Tracks active runs (`pending -> running -> settled`) in an Effect `Ref` with child-session event correlation (`session.created`, `session.step.ended`, `session.tool.failed`, `session.execution.interrupted`), 120s retry detection, and a non-blocking bounded `Queue` drained on scope close.
  - Adds `telemetry` (default `true`) and optional `telemetryPath` router options, failing open if telemetry is disabled or database initialization fails.

- 238ca2e: Adds an opt-in vector-assisted escalation guard powered by pure-TypeScript Model2Vec embeddings and SQLite BLOB storage:

  - Adds SQLite migration `0002_create_prompt_vectors` and repository queries (`insertVector`, `findSettledVectors`) storing L2-normalized `Float32Array` embeddings as `BLOB`s indexed by canonical model identity (`resolveModelIdentity`, matching across OpenRouter, OpenAI, Anthropic, and Claude Agent with a resolution-guarded provider-qualified fallback) and zero native dependencies.
  - Implements a hardened pure-TS Model2Vec engine (`src/telemetry/model2vec.ts`) using `@huggingface/tokenizers`, Effect's `FetchHttpClient` and `Stream`, a verified model manifest pinned to immutable 40-character Hugging Face commit SHAs (`minishlab/potion-base-2M` and `minishlab/potion-base-8M`), HTTPS-only host-allowlisted manual redirect handling, streaming byte-size caps, Bun `CryptoHasher` SHA-256 verification on both downloads and cache reads, path-traversal containment, non-fatal `0o600`/`0o700` atomic cache writes, and bounds-checked Safetensors parsing.
  - Adds an offline zero-download `ngram` fallback embedder (`Bun.hash.murmur32v3`), non-blocking single-flight `Deferred` initialization (`createEmbedderHandle`), a separate bounded vector worker in `makeTelemetryTracker`, and conservative confirmed-failure step-up escalation (`shouldEscalate`, `stepUpTarget`) gated behind `options.vectors` (default `{ enabled: false, backend: 'model2vec', model: 'minishlab/potion-base-2M' }`).
  - Integrates history-based escalation into `execute.before` for both parent-chosen and fallback-evaluator downgrades across native `subagent` and T3 `delegate_task`, logging `history_escalated` and recording `decisionSource: 'escalated'`.

- d1583a4: Removes support for OpenCode V1

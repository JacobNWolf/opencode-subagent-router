# OpenCode Subagent Router

Adaptive, self-learning subagent routing for OpenCode V2. Simple subagent tasks run on faster, cheaper models; hard work stays on the parent — and when a cheap model struggles on a class of task, the router remembers locally and automatically steps up a rung next time.

## Why

By default, OpenCode subagents [inherit the calling agent's model](https://opencode.ai/docs/agents/#model) unless you pin a specific model. Running a frontier reasoning model such as Astra or Fable for a `grep` search or a documentation lookup increases cost and latency. Pinning one cheap model to every subagent does not work either because agents like `@general` handle both simple lookups and complex tasks.

Static routing rules also have a limit: some tasks look simple from the prompt alone, yet a smaller model fails or thrashes on them.

This plugin solves both problems without a third-party router or extra API keys:

1. In each root session, the plugin builds a compact 1–3 rung capability-labeled downgrade ladder (`lookup`, `bounded`, optional `focused`) from your enabled OpenCode models. It writes that ladder to the session with OpenCode V2's keyed `session.instructions` API and pins it while the parent model stays unchanged so background metadata refreshes do not invalidate the parent session's prompt prefix cache.
2. If the parent model omits `model`, a stateless structured-attribute fallback evaluator classifies task `kind`, `scope`, `reasoning`, `edits`, and `confidence` on the cheapest healthy rung through OpenCode's native `experimental.generate.text` API, and deterministic rules map those attributes upward onto the ladder.
3. The plugin records each routing decision, step usage (`input_tokens`, `output_tokens`, `reasoning_tokens`, `cache_read_tokens`, `cache_write_tokens`, `cost_usd`, `ttft_ms`, `finish_reason`, `files_touched`), and post-execution outcome (`ok`, `thrash`, `rework`, `error`, `provider_error`, `interrupted`, `retried`, `cancelled`, `abandoned`) in a local SQLite database.
4. When a cheap rung fails with a transient provider error (HTTP `408`, `429`, `5xx`, `529`, or `Retry-After`), the plugin records `provider_error` (excluding it from capability escalation history) and opens a short in-memory circuit breaker that steps subsequent calls up to the next healthy rung until cooldown expires.
5. Before running a cheap rung, the plugin checks empirical history using a Wilson confidence bound and retry-adjusted utility score (`U(m) = P_upper(success) - costWeight * (costRatio + (1 - P_upper(success)))`), using similarity-weighted vector neighbors when `vectors` is enabled and falling back to per-`(canonical_model, agent)` SQLite aggregates. Underperforming rungs step up to the next healthy, utility-passing rung or back to the parent model.

The plugin never upgrades above the parent model, never overrides an explicit valid model or variant outside the ladder, and never routes nested subagents. If a timeout or provider error occurs, the plugin fails open to the parent model; if a Model2Vec download fails, the vector check is disabled and ordinary routing continues without vector escalation.

## Install

Requires OpenCode V2 and Node.js 20 or newer:

```bash
npx @jacobwolf/opencode-subagent-router@latest install
```

The installer detects `opencode --version` and adds the package to `plugins`. It reads `OPENCODE_CONFIG` if set; otherwise it uses `$XDG_CONFIG_HOME/opencode` (default `~/.config/opencode`). It prefers an existing `opencode.jsonc` file over `opencode.json`. The installer preserves comments and unrelated settings, creates a backup before editing, and skips duplicate entries. OpenCode downloads the plugin directly and links nothing into `npx`'s temporary cache.

```bash
# Current project only
npx @jacobwolf/opencode-subagent-router@latest install --project

# Preview without changing files
npx @jacobwolf/opencode-subagent-router@latest install --dry-run

# Explicit config and version, if OpenCode is not on PATH
npx @jacobwolf/opencode-subagent-router@latest install --config ./opencode.jsonc --opencode-version 2
```

OpenCode reloads configuration automatically. Run `/reload` if the plugin does not appear.

To install manually, add the package to `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": ["@jacobwolf/opencode-subagent-router"]
}
```

The plugin needs no separate API key or external classifier service. It writes all routing and escalation logs under the `subagent-router` service in the OpenCode server log.

Before a child session starts, the plugin sets `model` on the `subagent` tool (or `target.model` and `variant` on T3 `delegate_task`). It skips follow-ups to existing subagents and tasks that pin a model outside the downgrade ladder.

## Learning from past runs

Telemetry is enabled by default and writes to `$XDG_DATA_HOME/opencode/subagent-router.db` (default `~/.local/share/opencode/subagent-router.db`). When you enable `vectors`, the plugin stores prompt embeddings alongside those runs as SQLite BLOBs. It runs in pure TypeScript and requires no ONNX runtime, WASM binary, or native addon.

The escalation guard only steps up. It never uses history to downgrade a task, so a familiar topic does not force a hard task onto a small model. History checks run in two tiers:

1. **Vector neighbors** (when `vectors.enabled` is `true` and at least `3` settled runs exist with cosine similarity `>= 0.85` for the same `agent`, canonical model, and `#variant`).
2. **SQLite aggregates** (when vectors are off or sparse and at least `5` settled runs exist for the same `agent`, canonical model, and `#variant`).

In either tier, the router computes the 90% one-sided Wilson upper bound `P_upper(m)` on success probability (counting `thrash`, `rework`, `retried`, `error`, and `interrupted` as failures, while excluding `cancelled`, `abandoned`, and `provider_error`) and compares retry-adjusted utility `U(m) = P_upper(m) - costWeight * (c_m + (1 - P_upper(m)))` against the parent baseline. Observed `cost_usd` ratios override static price ratios when available so verbose cheaper models are priced accurately. If a rung loses to the parent, the router steps up to the next healthy rung whose utility passes (cold-start rungs remain eligible) or falls back to the parent.

Additional failure signals tracked automatically:

- **Loop thrash (`thrash`)**: `>= 3` tool errors, `>= 12` steps on `lookup`, `>= 20` steps on `bounded`, editing the same file across `>= 4` steps in one run, or finishing with `finish_reason = 'length'`.
- **File rework (`rework`)**: if a downgraded `ok` subagent modifies files and within 2 minutes the parent session or a strictly higher-tier subagent edits any of those same files, the earlier run is marked `rework` (peer same-tier subagents do not trigger rework).

### Inspecting telemetry and tuning `costWeight`

Use the CLI subcommands (requires Bun to read the local SQLite database read-only):

```bash
# View grouped success rates, Wilson 80% CIs, failure breakdown, median TTFT, cache hits, and cost
npx @jacobwolf/opencode-subagent-router@latest stats [--days 30] [--json]

# Replay historical runs offline to test costWeight (lambda) and min-samples settings
npx @jacobwolf/opencode-subagent-router@latest eval --lambda 0.25 --min-samples 5 [--days 30] [--json]
```

Interrupts count as failures only when they show the model struggled. OpenCode reports why a child session was interrupted, and the router classifies each reason:

| Interrupt reason         | Outcome       | Counts toward escalation?                                       |
| ------------------------ | ------------- | --------------------------------------------------------------- |
| `inactivity`             | `interrupted` | Yes: the model stalled.                                         |
| `shutdown`, `superseded` | `cancelled`   | No: excluded from history.                                      |
| `user` (or no reason)    | `abandoned`   | Only if the parent re-issues a similar prompt within 2 minutes. |

A user interrupt after the run already thrashed (3+ tool errors, or 12+ steps on a lookup task) records `thrash`. If the parent re-asks a similar task after a user interrupt, the user still wanted the work, so the run becomes `interrupted`. Otherwise the router treats it as a change of mind and excludes it from escalation.

The plugin normalizes each model to its canonical identity while preserving `#variant`, so history transfers across providers. For example, `openrouter/openai/gpt-6-luna#low` matches `openai/gpt-6-luna#low`. Likewise, `claude-agent/haiku#low`, `openrouter/anthropic/claude-haiku-4.5#low`, and `anthropic/claude-haiku-4-5#low` share the same history.

Model weights load asynchronously in the background when the plugin starts. If a subagent runs before the weights finish loading, the plugin skips the vector check with zero delay and embeds the queued run after the weights load. Once loaded, embedding takes under 0.2ms per prompt, and scanning local SQLite history takes a few milliseconds.

### Choosing an embedding model

Because Model2Vec runs in pure TypeScript on your CPU, choose a model based on available RAM and disk space:

| Backend / Model                                    | Dimensions | Disk cache |              Steady heap RAM | Peak load RSS | SQLite per 10k runs | Recommended hardware                                                                                                                   |
| -------------------------------------------------- | ---------: | ---------: | ---------------------------: | ------------: | ------------------: | -------------------------------------------------------------------------------------------------------------------------------------- |
| `model2vec` / `minishlab/potion-base-2M` (default) |        64d |    ~7.9 MB |  ~12–15 MB (~7.2 MB weights) |     ~35–40 MB |             ~2.5 MB | 8 GB+ RAM (most laptops, desktops, and VMs).                                                                                           |
| `model2vec` / `minishlab/potion-base-8M`           |       256d |   ~29.5 MB | ~33–40 MB (~28.8 MB weights) |     ~60–75 MB |              ~10 MB | 16 GB+ RAM desktops and workstations that need higher accuracy on paraphrased prompts.                                                 |
| `ngram`                                            |       256d |       0 MB |                        <1 MB |         <1 MB |              ~10 MB | Air-gapped networks, CI, or low-RAM containers. Downloads nothing and hashes tokens and character trigrams with `Bun.hash.murmur32v3`. |

Use `minishlab/potion-base-2M` by default. Switch to `minishlab/potion-base-8M` if you have extra RAM and want 256-dimensional vectors. Use `ngram` if you need offline operation with zero downloads.

Add this block to `opencode.json` to enable vector escalation:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    {
      "package": "@jacobwolf/opencode-subagent-router",
      "options": {
        "vectors": {
          "enabled": true,
          "backend": "model2vec",
          "model": "minishlab/potion-base-2M"
        }
      }
    }
  ]
}
```

### Model download security

When `backend` is `model2vec`, the plugin downloads `tokenizer.json` and `model.safetensors` once into `$XDG_CACHE_HOME/opencode/subagent-router/models/`. The plugin enforces these checks on every download and cache read:

- **Pinned manifest**: The plugin accepts only `minishlab/potion-base-2M` and `minishlab/potion-base-8M`. Each entry pins an immutable 40-character Hugging Face commit SHA and SHA-256 digest. The plugin rejects arbitrary repos and mutable refs such as `main`.
- **Restricted HTTP transport**: Downloads use Effect's `FetchHttpClient` over HTTPS only, with `redirect: "manual"`, `credentials: "omit"`, and trace propagation disabled. The plugin allows at most 5 redirects and requires every hop to stay on `huggingface.co`, `*.hf.co`, or `*.huggingface.co`.
- **Bounded streams and atomic cache writes**: Response streams fail if they exceed the artifact's byte limit. The plugin validates the cache path against path traversal and writes files atomically with `0700` directory and `0600` file permissions.
- **Digest verification on every load**: The plugin computes the SHA-256 digest with `Bun.CryptoHasher` before caching and again on every cache read. If a cached file changes or truncates, the plugin discards it and downloads a verified copy.

## How the router selects a fast target

The router builds the downgrade ladder from OpenCode's enabled provider catalog in this order:

1. The last matching route override, if it changes the model or lowers reasoning effort and uses a supported variant.
2. Compatible, strictly cheaper models in the same lab generation, collapsed to at most two cross-model rungs (cheapest `lookup` plus strongest cross-model `bounded`) so ladders stay sharp at 1–3 rungs total. `lookup` rungs prefer `none`, then `minimal`, then `low` effort when available; `bounded` and `focused` rungs use `low`.
3. The same model at `low` effort (`parent#low`) when the parent uses `high`, `xhigh`, or `max`, appended as the top `focused` rung.
4. The cheapest eligible exact-family sibling.

Cross-model selection stays on the same enabled OpenCode provider. The router infers lab, lineage, and major version from Models.dev metadata. It reads OpenCode's local `models.json` cache first, then falls back to live Models.dev, then to the bundled snapshot.

A candidate model must meet all of these requirements:

- Input and output prices are no higher than the parent at every compared context tier, with at least one price strictly lower.
- The model preserves the parent's tool-calling support, output modalities, and coding-relevant input modalities (`text`, `image`, `pdf`), allowing parent-only `audio`/`video` extras to drop.
- The context window is at least `min(parent.context, 200_000)` tokens and the output limit is at least `min(parent.output, 32_768)` tokens.

The router excludes service-tier variants (`-fast`, `-flex`, `-ultrafast`) and collapses same-price aliases into one candidate. Subscription or zero-priced providers fall back to upstream Models.dev list prices. If identity or cost metadata is ambiguous, the router skips only the cross-model step.

The fallback evaluator runs only when the parent omits `model` and a fast target exists. Search, read-only research, mechanical edits, review, and bounded implementation can downgrade to a matching rung. Architecture, diagnosis, low-confidence results, and tasks that need deep reasoning stay on the parent model.

### Claude Agent

OpenCode's Claude Agent provider (`claude-agent`) uses a Claude subscription through the Agent SDK and works like any other provider. The plugin matches its models (`opus`, `sonnet`, `haiku`, `fable`, and full IDs such as `claude-sonnet-5`) to Anthropic entries on Models.dev by ID or display name. Because subscriptions report no price, the plugin compares Anthropic list prices instead. For example, `claude-agent/fable` routes simple work to `claude-agent/haiku#low` or `claude-agent/opus#low`.

## Options

All options are optional. Use route overrides when catalog metadata is incomplete:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    {
      "package": "@jacobwolf/opencode-subagent-router",
      "options": {
        "mode": "hybrid",
        "evaluator": "lowest",
        "timeoutMs": 3000,
        "confidenceMin": 0.6,
        "costWeight": 0.25,
        "telemetry": true,
        "vectors": {
          "enabled": true,
          "backend": "model2vec",
          "model": "minishlab/potion-base-2M"
        },
        "routes": [
          {
            "parent": {
              "model": "anthropic/claude-fable-5.1",
              "variant": ["high", "max"]
            },
            "fast": [{ "model": "anthropic/claude-haiku-5-5" }, { "model": "anthropic/claude-opus-5-5" }]
          }
        ]
      }
    }
  ]
}
```

- `mode`: `"hybrid"` (default; parent instructions and fallback evaluator), `"parent"` (instructions and validation only), or `"classifier"` (fallback evaluator only).
- `evaluator`: `"lowest"` (default; uses the cheapest rung on the ladder), `"none"` (disables the fallback evaluator), or an explicit model spec such as `"openai/gpt-6-luna#low"`.
- `timeoutMs`: Timeout in milliseconds for the fallback evaluator and catalog load (default `3000`).
- `confidenceMin`: Minimum confidence from `0` to `1` (default `0.6`) required for the fallback evaluator to downgrade.
- `costWeight`: Cost-sensitivity weight `λ` from `0` to `2` (default `0.25`) used by Wilson + retry-adjusted utility routing. Lower values put less weight on cost savings relative to reliability (the exact reliability threshold depends on the rung's cost ratio and parent baseline); tune offline with `eval --lambda`.
- `telemetry`: `true` (default). Records routing decisions and outcomes in local SQLite (`$XDG_DATA_HOME/opencode/subagent-router.db`, or `telemetryPath` if set).
- `vectors`: `{ "enabled": false, "backend": "model2vec", "model": "minishlab/potion-base-2M" }` (default). Enables local prompt embeddings and history-based escalation when `telemetry` is `true`.
- `routes`: Explicit `provider/model` overrides. Set `fast` to one target or a cheapest-first ladder. The last matching route wins. Omit `parent.variant` to match every variant of that parent model.

## Contributing

Issues and PRs are welcome. For user-facing changes, run `bun run changeset` and commit the generated release note with your PR. See [the release guide](.changeset/README.md) for choosing a version bump and preparing a release through the tag-triggered npm publishing workflow.

CI runs these checks:

```bash
bun install
bun run fmt:check
bun run lint
bun run lint:ts
bun run typecheck
bun run test:coverage
```

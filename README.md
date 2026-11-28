# OpenCode Subagent Router

Adaptive, self-learning subagent routing for OpenCode V2. Simple subagent tasks run on faster, cheaper models; hard work stays on the parent — and when a cheap model struggles on a class of task, the router remembers locally and automatically steps up a rung next time.

## Why

OpenCode is a fantastic tool, with one flaw: Subagents [inherit the calling agent's model](https://opencode.ai/docs/agents/#model) unless you pin one. This leads to unnecessarily expensive and slow sessions. Why does a frontier, high-reasoning model like Astra or Fable need to run a grep command or query an MCP for documentation? Pinning a cheap model on every subagent is too coarse: the same `@general` does both.

Static rules only get you halfway there, though. Every codebase has tasks that look cheap on paper and still trip up a smaller model.

This plugin handles both sides without a third-party router or extra API keys. On root sessions, it computes a capability-labeled downgrade ladder from your enabled OpenCode models and injects it through OpenCode V2's keyed `session.instructions` API, letting the parent model pick a cheaper tier directly at zero added latency. If the parent omits `model`, a stateless fallback evaluator runs on the cheapest rung through OpenCode's native `experimental.generate.text` API. Every decision and post-execution outcome (`ok`, `thrash`, `error`, `interrupted`, `retried`) is logged to local SQLite. When vector escalation is enabled, the plugin embeds prompts locally in pure TypeScript and automatically steps future similar tasks up a rung, or back to the parent, when a cheap model has a track record of failing on them.

It never upgrades above the parent, never overrides a subagent that already has an explicit valid model or variant, and does not route nested subagents. Timeouts, download errors, and provider errors fail open to the inherited parent model.

## Learning from past runs

Telemetry is on by default and writes to `$XDG_DATA_HOME/opencode/subagent-router.db` (default `~/.local/share/opencode/subagent-router.db`). Enabling `vectors` pairs those outcomes with local prompt embeddings stored as SQLite BLOBs. No ONNX runtime, WASM binary, or native addon is required.

The escalation guard is deliberately conservative. Vectors are never used to downgrade a task, which avoids mistaking a familiar topic for an easy job. They only step a downgrade up one rung on the ladder, or back to the parent model, when at least two settled runs for the same `agent` and model have cosine similarity of `0.85` or higher and at least 50% ended in a non-`ok` outcome.

Model names are normalized to their canonical identity (while keeping `#variant`), so learned history carries across providers. Failures recorded under `openrouter/openai/gpt-6-luna#low` apply when you switch to `openai/gpt-6-luna#low`, and `claude-agent/haiku#low`, `openrouter/anthropic/claude-haiku-4.5#low`, and `anthropic/claude-haiku-4-5#low` all share the same history.

Weights load asynchronously in the background when the plugin starts. If a subagent runs before the model finishes loading, the router skips the lookup with no added delay and embeds the queued run once the weights are ready. After load, embedding a prompt is a vocabulary lookup, mean pool, and L2 normalization (<0.2ms), and scanning personal history in SQLite runs in a few milliseconds.

### Choosing an embedding model

Because Model2Vec runs in pure TypeScript on your CPU, the main trade-off is RAM and disk space versus embedding dimensionality:

| Backend / Model                                    | Dimensions | Disk cache |              Steady heap RAM | Peak load RSS | SQLite per 10k runs | Good fit                                                                                                                               |
| -------------------------------------------------- | ---------: | ---------: | ---------------------------: | ------------: | ------------------: | -------------------------------------------------------------------------------------------------------------------------------------- |
| `model2vec` / `minishlab/potion-base-2M` (default) |        64d |    ~7.9 MB |  ~12–15 MB (~7.2 MB weights) |     ~35–40 MB |             ~2.5 MB | Most machines (8 GB+ RAM, laptops, VMs). Fast load and low overhead.                                                                   |
| `model2vec` / `minishlab/potion-base-8M`           |       256d |   ~29.5 MB | ~33–40 MB (~28.8 MB weights) |     ~60–75 MB |              ~10 MB | 16 GB+ RAM desktops and workstations where you want finer matching on paraphrased prompts.                                             |
| `ngram`                                            |       256d |       0 MB |                        <1 MB |         <1 MB |              ~10 MB | Air-gapped networks, CI, or tight containers. Zero downloads; hashes tokens and character trigrams locally with `Bun.hash.murmur32v3`. |

Start with `minishlab/potion-base-2M` unless you specifically want offline operation (`ngram`) or have memory to spare and want 256-dimensional vectors (`minishlab/potion-base-8M`).

To turn it on in `opencode.json`:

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

When `backend` is `model2vec`, the plugin downloads `tokenizer.json` and `model.safetensors` once into `$XDG_CACHE_HOME/opencode/subagent-router/models/`. Only the built-in manifest models (`minishlab/potion-base-2M` and `minishlab/potion-base-8M`) are accepted, and each is pinned to an immutable 40-character Hugging Face commit SHA and SHA-256 checksum. Mutable branch refs like `main` and arbitrary repo names are rejected.

Downloads go through Effect's `FetchHttpClient` over HTTPS only, with `redirect: "manual"`, `credentials: "omit"`, and trace propagation disabled. Redirects are capped at 5 hops and every hop must stay on `huggingface.co`, `*.hf.co`, or `*.huggingface.co`. Response streams enforce a hard byte ceiling, files are written atomically with `0700` directory and `0600` file permissions inside a containment-checked cache path, and cached files are re-verified against their SHA-256 digest on every load. If a cached file is modified or truncated, the plugin ignores it and fetches a clean copy.

## Install

Requires OpenCode V2 and Node.js 20 or newer:

```bash
npx @jacobwolf/opencode-subagent-router@latest install
```

The installer detects `opencode --version` and adds the package to `plugins`. It uses `OPENCODE_CONFIG` when set, otherwise the global config under `$XDG_CONFIG_HOME/opencode` (default `~/.config/opencode`). Existing `opencode.jsonc` is preferred over `opencode.json`. Comments and unrelated settings are preserved, an existing file is backed up before changes, and re-running does not add duplicate entries. OpenCode downloads the plugin itself; nothing is linked to npx's temporary cache.

```bash
# Current project only
npx @jacobwolf/opencode-subagent-router@latest install --project

# Preview without changing files
npx @jacobwolf/opencode-subagent-router@latest install --dry-run

# Explicit config and version, if OpenCode is not on PATH
npx @jacobwolf/opencode-subagent-router@latest install --config ./opencode.jsonc --opencode-version 2
```

Configuration reloads automatically; use `/reload` if needed.

Alternatively, add it to `opencode.json` manually:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": ["@jacobwolf/opencode-subagent-router"]
}
```

No separate API key or third-party classifier service is required. Every outcome is logged under the `subagent-router` service in the OpenCode server log.

The router fills the `subagent` tool's `model` (and T3 `delegate_task`'s `target.model` and `variant`) before the child session starts. It skips follow-ups to an existing subagent and tasks whose call or agent already pins a model outside the downgrade ladder.

### Claude Agent

OpenCode's Claude Agent provider (`claude-agent`), which uses a Claude subscription through the Agent SDK, works like any other provider. Its models (`opus`, `sonnet`, `haiku`, `fable`, and full IDs such as `claude-sonnet-5`) are matched to their Anthropic entries on Models.dev by ID or display name, and compared at Anthropic list prices because the subscription reports no cost. For example, `claude-agent/fable` routes cheap work to `claude-agent/haiku#low` or `claude-agent/opus#low`.

## How a fast target is chosen

The downgrade ladder comes from OpenCode's enabled provider catalog, in this order:

1. The last matching route override, if it changes the model or lowers effort.
2. Every compatible, strictly cheaper model in the same inferred lab generation, cheapest first; models that can't be ordered by price are skipped.
3. The same model at `low` effort when the parent uses `high`, `xhigh`, or `max`, appended as the top `focused` rung.
4. The cheapest eligible exact-family sibling.

Cross-model selection stays on the same enabled OpenCode provider. It infers lab, lineage, and major version from Models.dev metadata rather than a table of model names, reading OpenCode's local `models.json` cache first before falling back to live Models.dev or the bundled snapshot. Input and output prices must be no higher at every compared context tier, with at least one price strictly lower, and the candidate must preserve the parent's agent-critical capabilities and output limit. Because a subagent starts with an empty context, its context window only needs to reach the parent's or 200k tokens, whichever is smaller. Service-tier variants (`-fast`, `-flex`, `-ultrafast`) and same-price aliases count as one candidate. Subscription or other non-list rates fall back to Models.dev list prices instead of disabling this step. Ambiguous identity or cost data disables only this step.

The fallback evaluator is only called when the parent omits a model and a fast target exists. Search, read-only research, mechanical edits, review, and bounded implementation can downgrade to a matching rung. Architecture, diagnosis, low-confidence results, and anything that needs deep reasoning stay on the parent.

## Options

Optional settings and route overrides remain the escape hatch when metadata is incomplete:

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

- `mode`: `"hybrid"` (default, parent instructions plus fallback evaluator), `"parent"` (instructions and validation only), or `"classifier"` (fallback evaluator only).
- `evaluator`: `"lowest"` (default, uses the cheapest rung on the ladder), `"none"` (disables the fallback evaluator), or an explicit model spec such as `"openai/gpt-6-luna#low"`.
- `timeoutMs`: Timeout in milliseconds for the fallback evaluator and catalog load (default `3000`).
- `confidenceMin`: Minimum confidence (`0` to `1`, default `0.6`) required for the fallback evaluator to downgrade.
- `telemetry`: `true` (default). Records routing decisions and outcomes in local SQLite (`$XDG_DATA_HOME/opencode/subagent-router.db`, or `telemetryPath` if set).
- `vectors`: `{ "enabled": false, "backend": "model2vec", "model": "minishlab/potion-base-2M" }` (default). Enables local prompt embeddings and history-based escalation when `telemetry` is on.
- `routes`: Explicit `provider/model` overrides. `fast` is one target, or a ladder ordered cheapest first; a single object still works. The last matching route wins. Omitting `parent.variant` matches every variant of that parent model.

## Contributing

Issues and PRs are welcome. For user-facing changes, run `bun run changeset` and commit the generated release note with your PR. See [the release guide](.changeset/README.md) for choosing a version bump and preparing a release through the existing tag-triggered npm staged-publishing workflow.

CI runs these same checks:

```bash
bun install
bun run fmt:check
bun run lint
bun run lint:ts
bun run typecheck
bun run test:coverage
```

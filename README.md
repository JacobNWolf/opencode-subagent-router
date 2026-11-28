# OpenCode Subagent Router

Route simple OpenCode subagent tasks onto a faster, cheaper model. Hard work stays on the parent.

## Why

OpenCode is a fantastic tool, with one flaw: Subagents [inherit the calling agent's model](https://opencode.ai/docs/agents/#model) unless you pin one. This leads to unnecessarily expensive and slow sessions. Why does a frontier, high-reasoning model like Astra or Fable need to run a grep command or query a MCP for documentation? Pinning a cheap model on every subagent is too coarse: the same `@general` does both.

This plugin injects a capability-labeled downgrade ladder into root sessions via OpenCode V2's keyed instructions API so the parent model can pick a cheaper subagent model directly. When a **direct child** call omits `model`, a stateless fallback evaluator runs on the lowest model in the parent's same generation via OpenCode's native `experimental.generate.text` API and downgrades only when the work looks cheap **and** a fast target exists. Ambiguous, low-confidence, and high-reasoning tasks keep the parent.

It never upgrades a model, never overrides a subagent that already has an explicit valid model or variant, and does not route nested subagents. Timeouts and provider errors fail open to the inherited parent model.

## Install

Requires OpenCode V2 and Node.js 20 or newer:

```bash
npx @jacobwolf/opencode-subagent-router@latest install
```

The installer detects `opencode --version` and adds the package to `plugins`.
It uses `OPENCODE_CONFIG` when set, otherwise the global config under `$XDG_CONFIG_HOME/opencode`
(default `~/.config/opencode`). Existing `opencode.jsonc` is preferred over `opencode.json`.
Comments and unrelated settings are preserved, an existing file is backed up before changes,
and re-running does not add duplicate entries. OpenCode downloads the plugin itself; nothing
is linked to npx's temporary cache.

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

No separate API key or third-party classifier service is required — the fallback evaluator runs through OpenCode's already-authenticated provider.

Every outcome is logged under the `subagent-router` service in the OpenCode server log.

The router fills the `subagent` tool's `model` before the child session starts. It skips follow-ups to an existing subagent and tasks whose call or agent already sets a model.

### Claude Agent

OpenCode's Claude Agent provider (`claude-agent`), which uses a Claude subscription through the Agent SDK, works like any other provider. Its models (`opus`, `sonnet`, `haiku`, `fable`, and full IDs such as `claude-sonnet-5`) are matched to their Anthropic entries on Models.dev by ID or display name, and compared at Anthropic list prices because the subscription reports no cost. For example, `claude-agent/fable` routes cheap work to `claude-agent/haiku#low` or `claude-agent/opus#low`.

## How a fast target is chosen

The cheap model comes from OpenCode's enabled provider catalog, in this order:

1. The last matching route override, if it changes the model or lowers effort.
2. Every compatible, strictly cheaper model in the same inferred lab generation, cheapest first; models that can't be
   ordered by price are skipped.
3. The same model at `low` effort when the parent uses `high`, `xhigh`, or `max`.
4. The cheapest eligible exact-family sibling.

Cross-model selection stays on the same enabled OpenCode provider. It infers lab, lineage, and major version from Models.dev metadata rather than a table of model names. Input and output prices must be no higher at every compared context tier, with at least one price strictly lower, and the candidate must preserve the parent's agent-critical capabilities and output limit. Because a subagent starts with an empty context, its context window only needs to reach the parent's or 200k tokens, whichever is smaller. Same-price aliases of one model, such as `-fast` speed tiers, count as one candidate. OpenCode subscription or other non-list rates fall back to Models.dev list prices instead of disabling this step. Ambiguous identity or cost data disables only this step.

A Models.dev network failure uses the package snapshot. If metadata is missing entirely, the router falls back to same-model `low` and the older exact-family rule.

The fallback evaluator is only called when the parent omits a model and a fast target exists. Search, read-only research, mechanical edits, review, and bounded implementation can downgrade to a matching rung. Architecture, diagnosis, low-confidence results, and anything that needs deep reasoning stay on the parent.

Optional settings and route overrides remain the escape hatch when metadata is incomplete:

```json
{
  "plugins": [
    {
      "package": "@jacobwolf/opencode-subagent-router",
      "options": {
        "mode": "hybrid",
        "evaluator": "lowest",
        "timeoutMs": 3000,
        "confidenceMin": 0.6,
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

- `mode`: `"hybrid"` (default — parent instructions + fallback evaluator), `"parent"` (instructions + validation only), or `"classifier"` (fallback evaluator only).
- `evaluator`: `"lowest"` (default — uses the cheapest rung on the ladder), `"none"` (disables the fallback evaluator), or an explicit model spec such as `"openai/gpt-6-luna#low"`.
- Routes use `provider/model` identifiers. `fast` is one target, or a ladder ordered cheapest first; a single object still works. The last matching route wins. Omitting `parent.variant` matches every variant of that parent model.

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

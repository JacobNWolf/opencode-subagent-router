---
'@jacobwolf/opencode-subagent-router': minor
---

Adds parent-assisted subagent routing via OpenCode V2's keyed `session.instructions` API and `tool.execute.before` guardrails:

- Adds `mode` option (`'hybrid' | 'parent' | 'classifier'`, defaulting to `'hybrid'`).
- Syncs capability-labeled downgrade ladders into root session instructions on `session.hook('prompt')` with memoized updates and `session.deleted` cache eviction.
- Validates parent-chosen models on native `subagent` and T3 `delegate_task` calls, logging `parent_kept`, `parent_downgraded`, `pinned_model`, `parent_omitted`, or stripping invalid models (`invalid_parent_model`) to fail open.

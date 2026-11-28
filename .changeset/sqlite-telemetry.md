---
'@jacobwolf/opencode-subagent-router': minor
---

Adds local SQLite telemetry (`@effect/sql-sqlite-bun`) and an Effect-based outcome tracker for subagent routing runs:

- Records routing decisions and post-execution outcome signals (`ok`, `thrash`, `error`, `interrupted`, `retried`) in `$XDG_DATA_HOME/opencode/subagent-router.db` (default `~/.local/share/opencode/subagent-router.db`) via inline migrations and a scoped SQLite client.
- Tracks active runs (`pending -> running -> settled`) in an Effect `Ref` with child-session event correlation (`session.created`, `session.step.ended`, `session.tool.failed`, `session.execution.interrupted`), 120s retry detection, and a non-blocking bounded `Queue` drained on scope close.
- Adds `telemetry` (default `true`) and optional `telemetryPath` router options, failing open if telemetry is disabled or database initialization fails.

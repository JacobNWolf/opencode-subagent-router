import { Effect } from 'effect';
import { Migrator, SqlClient } from 'effect/sql';

export const telemetryMigrations = Migrator.fromRecord({
  '0001_create_routing_runs': Effect.gen(function* () {
    const sql = yield* SqlClient.SqlClient;
    yield* sql`
      CREATE TABLE IF NOT EXISTS routing_runs (
        id              TEXT PRIMARY KEY,
        created_at      INTEGER NOT NULL,
        parent_session  TEXT NOT NULL,
        child_session   TEXT,
        transport       TEXT NOT NULL,
        agent           TEXT,
        parent_model    TEXT NOT NULL,
        chosen_model    TEXT NOT NULL,
        chosen_tier     TEXT NOT NULL,
        decision_source TEXT NOT NULL,
        prompt_hash     TEXT NOT NULL,
        prompt_preview  TEXT NOT NULL,
        prompt_chars    INTEGER NOT NULL,
        status          TEXT,
        duration_ms     INTEGER,
        child_steps     INTEGER NOT NULL DEFAULT 0,
        tool_errors     INTEGER NOT NULL DEFAULT 0,
        parent_retried  INTEGER NOT NULL DEFAULT 0,
        outcome         TEXT
      )
    `;
    yield* sql`CREATE INDEX IF NOT EXISTS idx_runs_model_outcome ON routing_runs(chosen_model, outcome)`;
    yield* sql`CREATE INDEX IF NOT EXISTS idx_runs_parent_session ON routing_runs(parent_session, created_at)`;
  }),
});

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
  '0002_create_prompt_vectors': Effect.gen(function* () {
    const sql = yield* SqlClient.SqlClient;
    yield* sql`
      CREATE TABLE IF NOT EXISTS prompt_vectors (
        run_id             TEXT PRIMARY KEY REFERENCES routing_runs(id) ON DELETE CASCADE,
        model_name         TEXT NOT NULL,
        canonical_model    TEXT NOT NULL,
        qualified_model    TEXT NOT NULL,
        canonical_resolved INTEGER NOT NULL DEFAULT 0,
        dims               INTEGER NOT NULL,
        vec                BLOB NOT NULL
      )
    `;
    yield* sql`CREATE INDEX IF NOT EXISTS idx_vectors_lookup ON prompt_vectors(model_name, canonical_model)`;
    yield* sql`CREATE INDEX IF NOT EXISTS idx_vectors_qualified ON prompt_vectors(model_name, qualified_model)`;
  }),
  // Earlier versions recorded every interrupt as a failure without its reason, so only re-asked ones are kept.
  '0003_reclassify_unattributed_interrupts': Effect.gen(function* () {
    const sql = yield* SqlClient.SqlClient;
    yield* sql`UPDATE routing_runs SET outcome = 'abandoned' WHERE outcome = 'interrupted' AND parent_retried = 0`;
  }),
  '0004_add_rich_step_telemetry': Effect.gen(function* () {
    const sql = yield* SqlClient.SqlClient;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN input_tokens INTEGER`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN output_tokens INTEGER`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN reasoning_tokens INTEGER`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN cache_read_tokens INTEGER`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN cache_write_tokens INTEGER`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN cost_usd REAL`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN ttft_ms INTEGER`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN finish_reason TEXT`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN files_touched TEXT`;
  }),
  '0005_add_routing_identity_and_cost_ratio': Effect.gen(function* () {
    const sql = yield* SqlClient.SqlClient;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN canonical_model TEXT`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN qualified_model TEXT`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN canonical_resolved INTEGER NOT NULL DEFAULT 0`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN parent_canonical_model TEXT`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN parent_canonical_resolved INTEGER NOT NULL DEFAULT 0`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN cost_ratio REAL`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN settled_at INTEGER`;
    yield* sql`ALTER TABLE routing_runs ADD COLUMN outcome_updated_at INTEGER`;
    yield* sql`CREATE INDEX IF NOT EXISTS idx_runs_canonical_agent_outcome ON routing_runs(canonical_model, agent, outcome)`;
    yield* sql`CREATE INDEX IF NOT EXISTS idx_runs_qualified_agent_outcome ON routing_runs(qualified_model, agent, outcome)`;
  }),
});

import { mkdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';

import { SqliteClient, SqliteMigrator } from '@effect/sql-sqlite-bun';
import { Effect, Layer, Match, References, Schema } from 'effect';
import { SqlClient, SqlSchema } from 'effect/sql';

import { telemetryMigrations } from './migrations';

export function defaultTelemetryDbPath(env: Readonly<Record<string, string | undefined>> = process.env): string {
  const dataHome = env.XDG_DATA_HOME?.trim() || join(homedir(), '.local', 'share');
  return join(dataHome, 'opencode', 'subagent-router.db');
}

export function telemetryLayer(filename: string) {
  const ensureDir = Match.value(filename).pipe(
    Match.when(':memory:', () => Effect.void),
    Match.orElse((path) =>
      Effect.try(() => {
        mkdirSync(dirname(path), { recursive: true });
      }),
    ),
  );

  const clientLayer = Layer.unwrap(ensureDir.pipe(Effect.as(SqliteClient.layer({ filename }))));
  const migrateLayer = SqliteMigrator.layer({ loader: telemetryMigrations }).pipe(
    Layer.provide(Layer.succeed(References.MinimumLogLevel, 'Warn')),
  );
  return Layer.provideMerge(migrateLayer, clientLayer);
}

export const makeTelemetryLayer = telemetryLayer;

export const ChosenTierSchema = Schema.Literals(['lookup', 'bounded', 'focused', 'parent']);
export type ChosenTier = typeof ChosenTierSchema.Type;

export const DecisionSourceSchema = Schema.Literals([
  'parent',
  'evaluator',
  'escalated',
  'circuit_breaker',
  'fallback_keep',
]);
export type DecisionSource = typeof DecisionSourceSchema.Type;

export const RunStatusSchema = Schema.Literals(['completed', 'error', 'interrupted']);
export type RunStatus = typeof RunStatusSchema.Type;

export const FinishReasonSchema = Schema.Literals([
  'stop',
  'length',
  'tool-calls',
  'content-filter',
  'error',
  'unknown',
]);
export type FinishReason = typeof FinishReasonSchema.Type;

export const OutcomeSchema = Schema.Literals([
  'ok',
  'thrash',
  'error',
  'provider_error',
  'interrupted',
  'retried',
  'rework',
  'cancelled',
  'abandoned',
]);
export type Outcome = typeof OutcomeSchema.Type;

export const RoutingRunInsertSchema = Schema.Struct({
  id: Schema.String,
  createdAt: Schema.Int,
  parentSession: Schema.String,
  transport: Schema.Literals(['native', 't3']),
  agent: Schema.NullOr(Schema.String),
  parentModel: Schema.String,
  parentCanonicalModel: Schema.optionalKey(Schema.NullOr(Schema.String)),
  parentCanonicalResolved: Schema.optionalKey(Schema.Int),
  chosenModel: Schema.String,
  canonicalModel: Schema.NullOr(Schema.String),
  qualifiedModel: Schema.NullOr(Schema.String),
  canonicalResolved: Schema.Int,
  costRatio: Schema.NullOr(Schema.Finite),
  chosenTier: ChosenTierSchema,
  decisionSource: DecisionSourceSchema,
  promptHash: Schema.String,
  promptPreview: Schema.String,
  promptChars: Schema.Int,
});
export type RoutingRunInsert = typeof RoutingRunInsertSchema.Type;

export const RoutingRunSettleSchema = Schema.Struct({
  id: Schema.String,
  childSession: Schema.NullOr(Schema.String),
  status: RunStatusSchema,
  durationMs: Schema.Int,
  childSteps: Schema.Int,
  toolErrors: Schema.Int,
  parentRetried: Schema.Int,
  outcome: OutcomeSchema,
  inputTokens: Schema.NullOr(Schema.Int),
  outputTokens: Schema.NullOr(Schema.Int),
  reasoningTokens: Schema.NullOr(Schema.Int),
  cacheReadTokens: Schema.NullOr(Schema.Int),
  cacheWriteTokens: Schema.NullOr(Schema.Int),
  costUsd: Schema.NullOr(Schema.Finite),
  ttftMs: Schema.NullOr(Schema.Int),
  finishReason: Schema.NullOr(FinishReasonSchema),
  filesTouched: Schema.NullOr(Schema.String),
  outcomeUpdatedAt: Schema.optionalKey(Schema.NullOr(Schema.Int)),
});
export type RoutingRunSettle = typeof RoutingRunSettleSchema.Type;

export const PromptVectorInsertSchema = Schema.Struct({
  runId: Schema.String,
  modelName: Schema.String,
  canonicalModel: Schema.String,
  qualifiedModel: Schema.String,
  canonicalResolved: Schema.Int,
  dims: Schema.Int,
  vec: Schema.Uint8Array,
});
export type PromptVectorInsert = typeof PromptVectorInsertSchema.Type;

export const SettledVectorQuerySchema = Schema.Struct({
  modelName: Schema.String,
  dims: Schema.Int,
  canonicalModel: Schema.String,
  qualifiedModel: Schema.NullOr(Schema.String),
  canonicalResolved: Schema.Int,
  agent: Schema.NullOr(Schema.String),
  limit: Schema.Int,
});
export type SettledVectorQuery = typeof SettledVectorQuerySchema.Type;

export const SettledVectorRowSchema = Schema.Struct({
  runId: Schema.String,
  agent: Schema.NullOr(Schema.String),
  chosenModel: Schema.String,
  qualifiedModel: Schema.String,
  canonicalResolved: Schema.Int,
  outcome: OutcomeSchema,
  costUsd: Schema.NullOr(Schema.Finite),
  dims: Schema.Int,
  vec: Schema.Uint8Array,
});
export type SettledVectorRow = typeof SettledVectorRowSchema.Type;

export const ModelOutcomeQuerySchema = Schema.Struct({
  canonicalModel: Schema.String,
  qualifiedModel: Schema.NullOr(Schema.String),
  canonicalResolved: Schema.Int,
  agent: Schema.NullOr(Schema.String),
  limit: Schema.Int,
});
export type ModelOutcomeQuery = typeof ModelOutcomeQuerySchema.Type;

export const ParentOutcomeQuerySchema = Schema.Struct({
  canonicalModel: Schema.String,
  qualifiedModel: Schema.NullOr(Schema.String),
  canonicalResolved: Schema.Int,
  limit: Schema.Int,
});
export type ParentOutcomeQuery = typeof ParentOutcomeQuerySchema.Type;

export const SettledOutcomeRowSchema = Schema.Struct({
  outcome: OutcomeSchema,
  costUsd: Schema.NullOr(Schema.Finite),
});
export type SettledOutcomeRow = typeof SettledOutcomeRowSchema.Type;

export const telemetryRepo = Effect.gen(function* () {
  const sql = yield* SqlClient.SqlClient;

  const insertRun = SqlSchema.void({
    Request: RoutingRunInsertSchema,
    execute: (run) => sql`
      INSERT OR REPLACE INTO routing_runs (
        id, created_at, parent_session, transport, agent, parent_model,
        parent_canonical_model, parent_canonical_resolved, chosen_model,
        canonical_model, qualified_model, canonical_resolved, cost_ratio,
        chosen_tier, decision_source, prompt_hash, prompt_preview, prompt_chars
      ) VALUES (
        ${run.id}, ${run.createdAt}, ${run.parentSession}, ${run.transport}, ${run.agent},
        ${run.parentModel}, ${run.parentCanonicalModel ?? null}, ${run.parentCanonicalResolved ?? 0},
        ${run.chosenModel}, ${run.canonicalModel}, ${run.qualifiedModel},
        ${run.canonicalResolved}, ${run.costRatio}, ${run.chosenTier}, ${run.decisionSource},
        ${run.promptHash}, ${run.promptPreview}, ${run.promptChars}
      )
    `,
  });

  const settleRun = SqlSchema.void({
    Request: RoutingRunSettleSchema,
    execute: (req) => sql`
      UPDATE routing_runs
      SET child_session = ${req.childSession}, status = ${req.status}, duration_ms = ${req.durationMs},
          child_steps = ${req.childSteps}, tool_errors = ${req.toolErrors},
          parent_retried = ${req.parentRetried}, outcome = ${req.outcome},
          input_tokens = ${req.inputTokens}, output_tokens = ${req.outputTokens},
          reasoning_tokens = ${req.reasoningTokens}, cache_read_tokens = ${req.cacheReadTokens},
          cache_write_tokens = ${req.cacheWriteTokens}, cost_usd = ${req.costUsd},
          ttft_ms = ${req.ttftMs}, finish_reason = ${req.finishReason}, files_touched = ${req.filesTouched},
          outcome_updated_at = COALESCE(${req.outcomeUpdatedAt ?? null}, outcome_updated_at)
      WHERE id = ${req.id}
    `,
  });

  const markRetried = SqlSchema.void({
    Request: Schema.Struct({
      id: Schema.String,
      updatedAt: Schema.optionalKey(Schema.NullOr(Schema.Int)),
    }),
    execute: ({ id, updatedAt }) => sql`
      UPDATE routing_runs
      SET parent_retried = 1,
          outcome_updated_at = CASE
            WHEN outcome IN ('ok', 'abandoned') AND ${updatedAt ?? null} IS NOT NULL THEN ${updatedAt ?? null}
            ELSE outcome_updated_at
          END,
          outcome = CASE
            WHEN outcome = 'abandoned' THEN 'interrupted'
            WHEN outcome IN ('error', 'provider_error', 'interrupted', 'thrash', 'cancelled', 'rework') THEN outcome
            ELSE 'retried'
          END
      WHERE id = ${id}
    `,
  });

  const markRework = SqlSchema.void({
    Request: Schema.Struct({
      id: Schema.String,
      updatedAt: Schema.optionalKey(Schema.NullOr(Schema.Int)),
    }),
    execute: ({ id, updatedAt }) => sql`
      UPDATE routing_runs
      SET outcome = 'rework',
          outcome_updated_at = COALESCE(${updatedAt ?? null}, outcome_updated_at)
      WHERE id = ${id} AND outcome = 'ok'
    `,
  });

  const insertVector = SqlSchema.void({
    Request: PromptVectorInsertSchema,
    execute: (req) => sql`
      INSERT OR REPLACE INTO prompt_vectors (
        run_id, model_name, canonical_model, qualified_model, canonical_resolved, dims, vec
      )
      VALUES (
        ${req.runId}, ${req.modelName}, ${req.canonicalModel}, ${req.qualifiedModel},
        ${req.canonicalResolved}, ${req.dims}, ${req.vec}
      )
    `,
  });

  const findSettledVectors = SqlSchema.findAll({
    Request: SettledVectorQuerySchema,
    Result: SettledVectorRowSchema,
    execute: (req) => sql`
      SELECT
        rr.id AS runId,
        rr.agent AS agent,
        pv.canonical_model AS chosenModel,
        pv.qualified_model AS qualifiedModel,
        pv.canonical_resolved AS canonicalResolved,
        rr.outcome AS outcome,
        rr.cost_usd AS costUsd,
        pv.dims AS dims,
        pv.vec AS vec
      FROM prompt_vectors pv
      INNER JOIN routing_runs rr ON rr.id = pv.run_id
      WHERE pv.model_name = ${req.modelName}
        AND pv.dims = ${req.dims}
        AND (
          pv.canonical_model = ${req.canonicalModel}
          OR (
            ${req.qualifiedModel} IS NOT NULL
            AND pv.qualified_model = ${req.qualifiedModel}
            AND (pv.canonical_resolved = 0 OR ${req.canonicalResolved} = 0)
          )
        )
        AND rr.agent IS ${req.agent}
        AND rr.outcome NOT IN ('cancelled', 'abandoned', 'provider_error')
      ORDER BY rr.created_at DESC
      LIMIT ${req.limit}
    `,
  });

  const findModelOutcomes = SqlSchema.findAll({
    Request: ModelOutcomeQuerySchema,
    Result: SettledOutcomeRowSchema,
    execute: (req) => sql`
      SELECT rr.outcome AS outcome, rr.cost_usd AS costUsd
      FROM routing_runs rr
      WHERE rr.agent IS ${req.agent}
        AND rr.outcome IS NOT NULL
        AND rr.outcome NOT IN ('cancelled', 'abandoned', 'provider_error')
        AND (
          rr.canonical_model = ${req.canonicalModel}
          OR (
            ${req.qualifiedModel} IS NOT NULL
            AND rr.qualified_model = ${req.qualifiedModel}
            AND (rr.canonical_resolved = 0 OR ${req.canonicalResolved} = 0)
          )
          OR (
            rr.canonical_model IS NULL
            AND (
              LOWER(rr.chosen_model) = LOWER(${req.canonicalModel})
              OR (${req.qualifiedModel} IS NOT NULL AND LOWER(rr.chosen_model) = LOWER(${req.qualifiedModel}))
            )
          )
        )
      ORDER BY rr.created_at DESC
      LIMIT ${req.limit}
    `,
  });

  const findParentOutcomes = SqlSchema.findAll({
    Request: ParentOutcomeQuerySchema,
    Result: SettledOutcomeRowSchema,
    execute: (req) => sql`
      SELECT rr.outcome AS outcome, rr.cost_usd AS costUsd
      FROM routing_runs rr
      WHERE rr.chosen_tier = 'parent'
        AND rr.outcome IS NOT NULL
        AND rr.outcome NOT IN ('cancelled', 'abandoned', 'provider_error')
        AND (
          rr.canonical_model = ${req.canonicalModel}
          OR (
            ${req.qualifiedModel} IS NOT NULL
            AND rr.qualified_model = ${req.qualifiedModel}
            AND (rr.canonical_resolved = 0 OR ${req.canonicalResolved} = 0)
          )
          OR (
            rr.canonical_model IS NULL
            AND (
              LOWER(rr.chosen_model) = LOWER(${req.canonicalModel})
              OR (${req.qualifiedModel} IS NOT NULL AND LOWER(rr.chosen_model) = LOWER(${req.qualifiedModel}))
            )
          )
        )
      ORDER BY rr.created_at DESC
      LIMIT ${req.limit}
    `,
  });

  return {
    insertRun,
    settleRun,
    markRetried,
    markRework,
    insertVector,
    findSettledVectors,
    findModelOutcomes,
    findParentOutcomes,
  };
});

export const makeTelemetryRepo = telemetryRepo;

export type TelemetryRepo = Effect.Success<typeof telemetryRepo>;

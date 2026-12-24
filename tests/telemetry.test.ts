import { Database } from 'bun:sqlite';
import { describe, expect, test } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';

import { Deferred, Effect, Exit, Layer, Queue, Scope, Stream } from 'effect';
import { SqlClient } from 'effect/sql';

import { defaultTelemetryDbPath, makeTelemetryLayer, makeTelemetryRepo } from '../src/telemetry/db';
import {
  bindChildSessionInStore,
  ChildExecutionTerminal,
  classifyOutcome,
  createInMemoryTracker,
  emptyTrackerStore,
  forgetChildSessionInStore,
  hashPrompt,
  makeTelemetryTracker,
  noopTelemetryTracker,
  promptsOverlap,
  recordChildEventInStore,
  recordParentStepFilesInStore,
  settleRunInStore,
  startRunInStore,
  TelemetryWrite,
  tokenizePrompt,
  trackChildSessionInStore,
} from '../src/telemetry/tracker';
import type { SettledRunNotice } from '../src/telemetry/tracker';
import { opus, setupPlugin, sonnet } from './plugin-fixture';

type RunRow = {
  id: string;
  created_at: number;
  parent_session: string;
  child_session: string | null;
  transport: string;
  agent: string | null;
  parent_model: string;
  parent_canonical_model: string | null;
  parent_canonical_resolved: number;
  chosen_model: string;
  canonical_model: string | null;
  qualified_model: string | null;
  canonical_resolved: number;
  cost_ratio: number | null;
  chosen_tier: string;
  decision_source: string;
  prompt_hash: string;
  prompt_preview: string;
  prompt_chars: number;
  status: string | null;
  duration_ms: number | null;
  child_steps: number;
  tool_errors: number;
  parent_retried: number;
  outcome: string | null;
  settled_at: number | null;
  outcome_updated_at: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  reasoning_tokens: number | null;
  cache_read_tokens: number | null;
  cache_write_tokens: number | null;
  cost_usd: number | null;
  ttft_ms: number | null;
  finish_reason: string | null;
  files_touched: string | null;
};

const emptyStepMetrics = {
  inputTokens: null,
  outputTokens: null,
  reasoningTokens: null,
  cacheReadTokens: null,
  cacheWriteTokens: null,
  costUsd: null,
  ttftMs: null,
  finishReason: null,
  filesTouched: null,
} as const;

type SubagentTaskInput = {
  agent: string;
  prompt: string;
  model?: string;
};

const listFilesTask = (): SubagentTaskInput => ({
  agent: 'explore',
  prompt: 'list files',
});

const startStepRun = (store: typeof emptyTrackerStore, id: string, transport: 'native' | 't3', now: number) =>
  startRunInStore(
    store,
    {
      id,
      parentSession: 'ses_root',
      transport,
      agent: 'explore',
      parentModel: 'anthropic/claude-opus#high',
      chosenModel: 'anthropic/claude-sonnet#low',
      chosenTier: 'lookup',
      decisionSource: 'parent',
      prompt: `task ${id}`,
    },
    now,
  );

function readRuns(dbPath: string): Array<RunRow> {
  const db = new Database(dbPath, { readonly: true });
  try {
    return db.query<RunRow, []>('SELECT * FROM routing_runs ORDER BY created_at ASC, id ASC').all();
  } finally {
    db.close();
  }
}

describe('telemetry db', () => {
  test('resolves default DB path from XDG_DATA_HOME or home directory', () => {
    expect(defaultTelemetryDbPath({ XDG_DATA_HOME: '/custom/data' })).toBe(
      join('/custom/data', 'opencode', 'subagent-router.db'),
    );
    expect(defaultTelemetryDbPath({ XDG_DATA_HOME: '   ' })).toBe(
      join(homedir(), '.local', 'share', 'opencode', 'subagent-router.db'),
    );
    expect(defaultTelemetryDbPath({})).toBe(join(homedir(), '.local', 'share', 'opencode', 'subagent-router.db'));
  });

  test('runs migrations and supports insert, settle, and markRetried in memory', async () => {
    const rows = await Effect.runPromise(
      Effect.gen(function* () {
        const repo = yield* makeTelemetryRepo;
        const sql = yield* SqlClient.SqlClient;

        yield* repo.insertRun({
          id: 'run_1',
          createdAt: 1000,
          parentSession: 'ses_root',
          transport: 'native',
          agent: 'explore',
          parentModel: 'claude-agent/opus#high',
          chosenModel: 'claude-agent/opus#low',
          canonicalModel: 'anthropic/claude-opus-5-5#low',
          qualifiedModel: 'claude-agent/opus#low',
          canonicalResolved: 1,
          costRatio: 1,
          chosenTier: 'focused',
          decisionSource: 'evaluator',
          promptHash: hashPrompt('find all routes'),
          promptPreview: 'find all routes',
          promptChars: 15,
        });

        yield* repo.settleRun({
          id: 'run_1',
          childSession: 'ses_child_1',
          status: 'completed',
          durationMs: 450,
          childSteps: 4,
          toolErrors: 1,
          parentRetried: 0,
          outcome: 'ok',
          inputTokens: 2100,
          outputTokens: 90,
          reasoningTokens: 15,
          cacheReadTokens: 1800,
          cacheWriteTokens: 200,
          costUsd: 0.0042,
          ttftMs: 140,
          finishReason: 'stop',
          filesTouched: '["src/index.ts"]',
        });

        yield* repo.markRetried({ id: 'run_1', updatedAt: 2500 });

        return yield* sql<RunRow>`SELECT * FROM routing_runs WHERE id = 'run_1'`;
      }).pipe(Effect.provide(makeTelemetryLayer(':memory:'))),
    );

    expect(rows).toEqual([
      {
        id: 'run_1',
        created_at: 1000,
        parent_session: 'ses_root',
        child_session: 'ses_child_1',
        transport: 'native',
        agent: 'explore',
        parent_model: 'claude-agent/opus#high',
        parent_canonical_model: null,
        parent_canonical_resolved: 0,
        chosen_model: 'claude-agent/opus#low',
        canonical_model: 'anthropic/claude-opus-5-5#low',
        qualified_model: 'claude-agent/opus#low',
        canonical_resolved: 1,
        cost_ratio: 1,
        chosen_tier: 'focused',
        decision_source: 'evaluator',
        prompt_hash: hashPrompt('find all routes'),
        prompt_preview: 'find all routes',
        prompt_chars: 15,
        status: 'completed',
        duration_ms: 450,
        child_steps: 4,
        tool_errors: 1,
        parent_retried: 1,
        outcome: 'retried',
        settled_at: null,
        outcome_updated_at: 2500,
        input_tokens: 2100,
        output_tokens: 90,
        reasoning_tokens: 15,
        cache_read_tokens: 1800,
        cache_write_tokens: 200,
        cost_usd: 0.0042,
        ttft_ms: 140,
        finish_reason: 'stop',
        files_touched: '["src/index.ts"]',
      },
    ]);
  });

  test('markRetried preserves failure, provider_error, and cancelled outcomes and confirms abandoned runs as interrupted', async () => {
    const rows = await Effect.runPromise(
      Effect.gen(function* () {
        const repo = yield* makeTelemetryRepo;
        const sql = yield* SqlClient.SqlClient;

        for (const [id, status, outcome] of [
          ['run_err', 'error', 'error'],
          ['run_provider_err', 'error', 'provider_error'],
          ['run_int', 'interrupted', 'interrupted'],
          ['run_thrash', 'completed', 'thrash'],
          ['run_rework', 'completed', 'rework'],
          ['run_ok', 'completed', 'ok'],
          ['run_abandoned', 'interrupted', 'abandoned'],
          ['run_cancelled', 'interrupted', 'cancelled'],
        ] as const) {
          yield* repo.insertRun({
            id,
            createdAt: 1000,
            parentSession: 'ses_root',
            transport: 'native',
            agent: 'explore',
            parentModel: 'claude-agent/opus#high',
            chosenModel: 'claude-agent/opus#low',
            canonicalModel: null,
            qualifiedModel: null,
            canonicalResolved: 0,
            costRatio: null,
            chosenTier: 'focused',
            decisionSource: 'evaluator',
            promptHash: hashPrompt(id),
            promptPreview: id,
            promptChars: id.length,
          });
          yield* repo.settleRun({
            id,
            childSession: null,
            status,
            durationMs: 100,
            childSteps: 1,
            toolErrors: 0,
            parentRetried: 0,
            outcome,
            ...emptyStepMetrics,
          });
          yield* repo.markRetried({ id });
        }

        return yield* sql<{
          id: string;
          parent_retried: number;
          outcome: string;
        }>`SELECT id, parent_retried, outcome FROM routing_runs ORDER BY id ASC`;
      }).pipe(Effect.provide(makeTelemetryLayer(':memory:'))),
    );

    expect(rows).toEqual([
      { id: 'run_abandoned', parent_retried: 1, outcome: 'interrupted' },
      { id: 'run_cancelled', parent_retried: 1, outcome: 'cancelled' },
      { id: 'run_err', parent_retried: 1, outcome: 'error' },
      { id: 'run_int', parent_retried: 1, outcome: 'interrupted' },
      { id: 'run_ok', parent_retried: 1, outcome: 'retried' },
      { id: 'run_provider_err', parent_retried: 1, outcome: 'provider_error' },
      { id: 'run_rework', parent_retried: 1, outcome: 'rework' },
      { id: 'run_thrash', parent_retried: 1, outcome: 'thrash' },
    ]);
  });

  test('migrations 0003 and 0004 upgrade a pre-0003 database cleanly and reclassify unretried legacy interrupts', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-migrate-'));
    const dbPath = join(dir, 'runs.db');
    try {
      const db = new Database(dbPath);
      db.run(`CREATE TABLE effect_sql_migrations (
        migration_id INTEGER PRIMARY KEY NOT NULL,
        created_at DATETIME NOT NULL DEFAULT current_timestamp,
        name VARCHAR(255) NOT NULL
      )`);
      db.run(`INSERT INTO effect_sql_migrations (migration_id, name) VALUES
        (1, 'create_routing_runs'),
        (2, 'create_prompt_vectors')`);
      db.run(`CREATE TABLE routing_runs (
        id TEXT PRIMARY KEY, created_at INTEGER NOT NULL, parent_session TEXT NOT NULL, child_session TEXT,
        transport TEXT NOT NULL, agent TEXT, parent_model TEXT NOT NULL, chosen_model TEXT NOT NULL,
        chosen_tier TEXT NOT NULL, decision_source TEXT NOT NULL, prompt_hash TEXT NOT NULL,
        prompt_preview TEXT NOT NULL, prompt_chars INTEGER NOT NULL, status TEXT, duration_ms INTEGER,
        child_steps INTEGER NOT NULL DEFAULT 0, tool_errors INTEGER NOT NULL DEFAULT 0,
        parent_retried INTEGER NOT NULL DEFAULT 0, outcome TEXT
      )`);
      db.run(`INSERT INTO routing_runs (
        id, created_at, parent_session, transport, parent_model, chosen_model, chosen_tier,
        decision_source, prompt_hash, prompt_preview, prompt_chars, status, parent_retried, outcome
      ) VALUES
        ('legacy_unretried', 1, 'ses', 'native', 'p', 'c', 'lookup', 'parent', 'h', 'x', 1, 'interrupted', 0, 'interrupted'),
        ('legacy_retried', 1, 'ses', 'native', 'p', 'c', 'lookup', 'parent', 'h', 'x', 1, 'interrupted', 1, 'interrupted')`);
      db.close();

      await Effect.runPromise(Effect.void.pipe(Effect.provide(makeTelemetryLayer(dbPath))));

      expect(
        readRuns(dbPath).map(({ id, outcome, input_tokens, files_touched }) => ({
          id,
          outcome,
          input_tokens,
          files_touched,
        })),
      ).toEqual([
        { id: 'legacy_retried', outcome: 'interrupted', input_tokens: null, files_touched: null },
        { id: 'legacy_unretried', outcome: 'abandoned', input_tokens: null, files_touched: null },
      ]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('findSettledVectors excludes cancelled, abandoned, and provider_error runs from escalation history', async () => {
    const outcomes = await Effect.runPromise(
      Effect.gen(function* () {
        const repo = yield* makeTelemetryRepo;
        for (const [outcome, status] of [
          ['error', 'error'],
          ['provider_error', 'error'],
          ['cancelled', 'interrupted'],
          ['abandoned', 'interrupted'],
          ['ok', 'completed'],
        ] as const) {
          yield* repo.insertRun({
            id: outcome,
            createdAt: 1000,
            parentSession: 'ses_root',
            transport: 'native',
            agent: 'explore',
            parentModel: 'p',
            chosenModel: 'c',
            canonicalModel: null,
            qualifiedModel: null,
            canonicalResolved: 0,
            costRatio: null,
            chosenTier: 'lookup',
            decisionSource: 'parent',
            promptHash: hashPrompt(outcome),
            promptPreview: outcome,
            promptChars: outcome.length,
          });
          yield* repo.settleRun({
            id: outcome,
            childSession: null,
            status,
            durationMs: 1,
            childSteps: 1,
            toolErrors: 0,
            parentRetried: 0,
            outcome,
            ...emptyStepMetrics,
          });
          yield* repo.insertVector({
            runId: outcome,
            modelName: 'm',
            canonicalModel: 'c',
            qualifiedModel: 'c',
            canonicalResolved: 1,
            dims: 1,
            vec: new Uint8Array(4),
          });
        }
        const rows = yield* repo.findSettledVectors({
          modelName: 'm',
          dims: 1,
          canonicalModel: 'c',
          qualifiedModel: null,
          canonicalResolved: 1,
          agent: 'explore',
          limit: 10,
        });
        return rows.map((row) => row.outcome).toSorted();
      }).pipe(Effect.provide(makeTelemetryLayer(':memory:'))),
    );

    expect(outcomes).toEqual(['error', 'ok']);
  });
});

describe('telemetry tracker reducer', () => {
  test('classifies outcomes by status, retry, and thrash thresholds', () => {
    expect(
      classifyOutcome({ status: 'error', chosenTier: 'lookup', childSteps: 0, toolErrors: 0, parentRetried: false }),
    ).toBe('error');
    for (const [interruptReason, childSteps, toolErrors, expected] of [
      ['inactivity', 2, 0, 'interrupted'],
      ['shutdown', 2, 3, 'cancelled'],
      ['superseded', 2, 0, 'cancelled'],
      ['user', 2, 0, 'abandoned'],
      [undefined, 2, 0, 'abandoned'],
      ['user', 2, 3, 'thrash'],
      ['user', 12, 0, 'thrash'],
    ] as const) {
      expect(
        classifyOutcome({
          status: 'interrupted',
          interruptReason,
          chosenTier: 'lookup',
          childSteps,
          toolErrors,
          parentRetried: false,
        }),
      ).toBe(expected);
    }
    expect(
      classifyOutcome({ status: 'completed', chosenTier: 'lookup', childSteps: 2, toolErrors: 0, parentRetried: true }),
    ).toBe('retried');
    expect(
      classifyOutcome({
        status: 'completed',
        chosenTier: 'bounded',
        childSteps: 5,
        toolErrors: 3,
        parentRetried: false,
      }),
    ).toBe('thrash');
    expect(
      classifyOutcome({
        status: 'completed',
        chosenTier: 'lookup',
        childSteps: 12,
        toolErrors: 0,
        parentRetried: false,
      }),
    ).toBe('thrash');
    expect(
      classifyOutcome({
        status: 'error',
        transientError: true,
        chosenTier: 'lookup',
        childSteps: 0,
        toolErrors: 0,
        parentRetried: false,
      }),
    ).toBe('provider_error');
    expect(
      classifyOutcome({
        status: 'completed',
        finishReason: 'length',
        chosenTier: 'bounded',
        childSteps: 1,
        toolErrors: 0,
        parentRetried: false,
      }),
    ).toBe('thrash');
    expect(
      classifyOutcome({
        status: 'completed',
        chosenTier: 'bounded',
        childSteps: 12,
        toolErrors: 2,
        parentRetried: false,
      }),
    ).toBe('ok');
  });

  test('detects overlapping prompt tokens for retry matching', () => {
    expect(
      promptsOverlap(tokenizePrompt('find all auth middleware files'), tokenizePrompt('auth middleware files')),
    ).toBe(true);
    expect(promptsOverlap(tokenizePrompt('grep router'), tokenizePrompt('grep router'))).toBe(true);
    expect(promptsOverlap(tokenizePrompt('router'), tokenizePrompt('router'))).toBe(true);
    expect(promptsOverlap(tokenizePrompt('rename foo'), tokenizePrompt('build docker image'))).toBe(false);
    expect(promptsOverlap(tokenizePrompt('a b'), tokenizePrompt('a b'))).toBe(false);
  });

  test('tracks pending -> running -> settled and marks retried downgraded runs within 120s', () => {
    const [writes1, s1] = startRunInStore(
      emptyTrackerStore,
      {
        id: 'call_1',
        parentSession: 'ses_root',
        transport: 'native',
        agent: 'explore',
        parentModel: 'openai/gpt-6.1-sol#high',
        chosenModel: 'openai/gpt-6-luna#low',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'search the auth middleware for session validation',
      },
      1000,
    );
    expect(writes1.map((w) => w._tag)).toEqual(['Insert']);

    const s2 = trackChildSessionInStore(s1, {
      childSession: 'ses_child_1',
      parentSession: 'ses_root',
    });
    let [, s3] = recordChildEventInStore(s2, { type: 'session.step.ended', childSession: 'ses_child_1' }, 1500);
    [, s3] = recordChildEventInStore(s3, { type: 'session.step.ended', childSession: 'ses_child_1' }, 2000);
    [, s3] = recordChildEventInStore(s3, { type: 'session.tool.failed', childSession: 'ses_child_1' }, 2200);

    const [[settleWrite], s4] = settleRunInStore(
      s3,
      { id: 'call_1', status: 'completed', childSession: 'ses_child_1' },
      2500,
    );
    expect(settleWrite?._tag).toBe('Settle');
    if (settleWrite?._tag === 'Settle') {
      expect(settleWrite.settled).toEqual({
        id: 'call_1',
        childSession: 'ses_child_1',
        status: 'completed',
        durationMs: 1500,
        childSteps: 2,
        toolErrors: 1,
        parentRetried: 0,
        outcome: 'ok',
        settledAt: 2500,
        ...emptyStepMetrics,
      });
    }

    // Retry within 120s on overlapping prompt marks call_1 as retried.
    const [writes2, s5] = startRunInStore(
      s4,
      {
        id: 'call_2',
        parentSession: 'ses_root',
        transport: 'native',
        agent: 'explore',
        parentModel: 'openai/gpt-6.1-sol#high',
        chosenModel: 'openai/gpt-6.1-sol#high',
        chosenTier: 'parent',
        decisionSource: 'parent',
        prompt: 're-check auth middleware session validation carefully',
      },
      30_000,
    );
    expect(writes2.map((w) => w._tag)).toEqual(['MarkRetried', 'Insert']);
    expect(s5.recent).toEqual([]);
  });

  test('attributes concurrent out-of-order child sessions accurately and supports tool.progress binding on error', () => {
    const [, s1] = startRunInStore(
      emptyTrackerStore,
      {
        id: 'call_a',
        parentSession: 'ses_root',
        transport: 'native',
        agent: 'explore',
        parentModel: 'openai/gpt-6.1-sol#high',
        chosenModel: 'openai/gpt-6-luna#low',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'first concurrent task',
      },
      1000,
    );
    const [, s2] = startRunInStore(
      s1,
      {
        id: 'call_b',
        parentSession: 'ses_root',
        transport: 'native',
        agent: 'explore',
        parentModel: 'openai/gpt-6.1-sol#high',
        chosenModel: 'openai/gpt-6-luna#low',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'second concurrent task',
      },
      1005,
    );

    // call_b creates its child session before call_a does.
    let s = trackChildSessionInStore(s2, { childSession: 'ses_child_b', parentSession: 'ses_root' });
    s = trackChildSessionInStore(s, { childSession: 'ses_child_a', parentSession: 'ses_root' });
    s = bindChildSessionInStore(s, { id: 'call_b', childSession: 'ses_child_b' });

    [, s] = recordChildEventInStore(s, { type: 'session.step.ended', childSession: 'ses_child_b' }, 1100);
    [, s] = recordChildEventInStore(s, { type: 'session.tool.failed', childSession: 'ses_child_b' }, 1200);
    [, s] = recordChildEventInStore(s, { type: 'session.tool.failed', childSession: 'ses_child_b' }, 1300);
    [, s] = recordChildEventInStore(s, { type: 'session.tool.failed', childSession: 'ses_child_b' }, 1400);

    [, s] = recordChildEventInStore(s, { type: 'session.step.ended', childSession: 'ses_child_a' }, 1500);
    [, s] = recordChildEventInStore(s, { type: 'session.step.ended', childSession: 'ses_child_a' }, 1600);

    // call_b fails without execute.after metadata, using its unambiguous tool.progress binding.
    const [[settleB], afterB] = settleRunInStore(s, { id: 'call_b', status: 'error', childSession: undefined }, 2005);
    expect(settleB?._tag).toBe('Settle');
    if (settleB?._tag === 'Settle') {
      expect(settleB.settled).toMatchObject({
        id: 'call_b',
        childSession: 'ses_child_b',
        status: 'error',
        childSteps: 1,
        toolErrors: 3,
        outcome: 'error',
      });
    }

    // call_a completes with its own metadata and counters.
    const [[settleA]] = settleRunInStore(
      afterB,
      { id: 'call_a', status: 'completed', childSession: 'ses_child_a' },
      2500,
    );
    expect(settleA?._tag).toBe('Settle');
    if (settleA?._tag === 'Settle') {
      expect(settleA.settled).toMatchObject({
        id: 'call_a',
        childSession: 'ses_child_a',
        status: 'completed',
        childSteps: 2,
        toolErrors: 0,
        outcome: 'ok',
      });
    }
  });

  test('ignores untracked sessions, duplicate registrations, unknown runs, and cleans up forgotten sessions', async () => {
    expect(
      trackChildSessionInStore(emptyTrackerStore, { childSession: 'ses_orphan', parentSession: 'ses_missing' }),
    ).toBe(emptyTrackerStore);
    expect(bindChildSessionInStore(emptyTrackerStore, { id: 'call_missing', childSession: 'ses_child' })).toBe(
      emptyTrackerStore,
    );
    expect(
      recordChildEventInStore(emptyTrackerStore, { type: 'session.step.ended', childSession: 'ses_unknown' }, 100)[1],
    ).toBe(emptyTrackerStore);
    expect(forgetChildSessionInStore(emptyTrackerStore, 'ses_unknown', 100)[1]).toBe(emptyTrackerStore);
    expect(
      settleRunInStore(emptyTrackerStore, { id: 'call_missing', status: 'completed', childSession: undefined }, 100)[0],
    ).toEqual([]);

    const [, started] = startRunInStore(
      emptyTrackerStore,
      {
        id: 'call_1',
        parentSession: 'ses_root',
        transport: 'native',
        agent: 'explore',
        parentModel: 'openai/gpt-6.1-sol#high',
        chosenModel: 'openai/gpt-6-luna#low',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'check cleanup',
      },
      1000,
    );
    const tracked = trackChildSessionInStore(started, { childSession: 'ses_child', parentSession: 'ses_root' });
    expect(trackChildSessionInStore(tracked, { childSession: 'ses_child', parentSession: 'ses_root' })).toBe(tracked);

    const [, interrupted] = recordChildEventInStore(
      tracked,
      {
        type: 'session.execution.interrupted',
        childSession: 'ses_child',
        reason: 'inactivity',
      },
      1500,
    );
    expect(interrupted.childCounters.get('ses_child')?.terminal).toEqual(
      ChildExecutionTerminal.Interrupted({ reason: 'inactivity', endedAt: 1500 }),
    );

    const [forgetWrites, forgotten] = forgetChildSessionInStore(interrupted, 'ses_child', 1600);
    expect(forgetWrites).toEqual([]);
    // Already-terminal speculative entry stays frozen while call_1 is still pending, then drops when no pending run exists.
    expect(forgotten).toBe(interrupted);
    const [, afterOrphanCleanup] = forgetChildSessionInStore({ ...interrupted, active: new Map() }, 'ses_child', 1700);
    expect(afterOrphanCleanup.childCounters.has('ses_child')).toBe(false);

    // No-op tracker methods all resolve cleanly.
    await Effect.runPromise(
      Effect.all([
        noopTelemetryTracker.recordStart({
          id: 'call_noop',
          parentSession: 'ses_root',
          transport: 'native',
          agent: 'explore',
          parentModel: 'p',
          chosenModel: 'c',
          chosenTier: 'parent',
          decisionSource: 'parent',
          prompt: 'noop',
        }),
        noopTelemetryTracker.trackChildSession({ childSession: 'c', parentSession: 'p' }),
        noopTelemetryTracker.bindChildSession({ id: 'call_noop', childSession: 'c' }),
        noopTelemetryTracker.recordChildEvent({ type: 'session.step.ended', childSession: 'c' }),
        noopTelemetryTracker.recordParentStepFiles({ parentSession: 'p', files: ['a.ts'] }),
        noopTelemetryTracker.forgetChildSession('c'),
        noopTelemetryTracker.recordEnd({ id: 'call_noop', status: 'completed', childSession: undefined }),
        noopTelemetryTracker.checkEscalation({ chosenModel: 'c', agent: 'explore', prompt: 'noop' }),
      ]),
    );
  });

  test('drains queued writes cleanly when tracker scope closes', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-telemetry-'));
    const dbPath = join(dir, 'telemetry.db');
    let now = 10_000;

    try {
      const scope = Effect.runSync(Scope.make());
      const tracker = await Effect.runPromise(
        Effect.gen(function* () {
          const context = yield* Layer.build(makeTelemetryLayer(dbPath));
          const repo = yield* Effect.provide(makeTelemetryRepo, context);
          return yield* makeTelemetryTracker(repo, () => now);
        }).pipe(Scope.provide(scope)),
      );

      await Effect.runPromise(
        tracker.recordStart({
          id: 'call_scope',
          parentSession: 'ses_1',
          transport: 't3',
          agent: 'research',
          parentModel: 'claude-agent/opus#high',
          chosenModel: 'claude-agent/opus#low',
          canonicalModel: 'anthropic/claude-opus-5-5#low',
          qualifiedModel: 'claude-agent/opus#low',
          canonicalResolved: true,
          costRatio: 1,
          chosenTier: 'focused',
          decisionSource: 'evaluator',
          prompt: 'inspect config files',
        }),
      );
      now = 10_800;
      await Effect.runPromise(
        tracker.recordEnd({
          id: 'call_scope',
          status: 'completed',
          childSession: 'ses_child_meta',
        }),
      );

      await Effect.runPromise(Scope.close(scope, Exit.void));

      const rows = readRuns(dbPath);
      expect(rows).toHaveLength(1);
      expect(rows[0]).toMatchObject({
        id: 'call_scope',
        child_session: 'ses_child_meta',
        transport: 't3',
        status: 'completed',
        duration_ms: 800,
        outcome: 'ok',
      });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('plugin telemetry integration', () => {
  test('records routing decisions, correlates child session events, and persists settled outcomes', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-plugin-'));
    const dbPath = join(dir, 'runs.db');
    const eventQueue = Effect.runSync(Queue.unbounded<unknown>());

    try {
      const fixture = await setupPlugin({
        models: [opus, sonnet],
        events: Stream.fromQueue(eventQueue),
        options: { telemetry: true, telemetryPath: dbPath },
      });

      // 1. Evaluator downgrades subagent call, child runs 2 steps + 3 tool errors -> thrash
      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'search auth middleware for session expiry' },
        'ses_root',
        'call_thrash',
      );
      await Effect.runPromise(
        Queue.offer(eventQueue, {
          type: 'session.created',
          data: { sessionID: 'ses_child_1', parentID: 'ses_root', agent: 'explore' },
        }),
      );
      await Effect.runPromise(
        Queue.offer(eventQueue, { type: 'session.step.ended', data: { sessionID: 'ses_child_1' } }),
      );
      await Effect.runPromise(
        Queue.offer(eventQueue, { type: 'session.step.ended', data: { sessionID: 'ses_child_1' } }),
      );
      await Effect.runPromise(
        Queue.offer(eventQueue, { type: 'session.tool.failed', data: { sessionID: 'ses_child_1' } }),
      );
      await Effect.runPromise(
        Queue.offer(eventQueue, { type: 'session.tool.failed', data: { sessionID: 'ses_child_1' } }),
      );
      await Effect.runPromise(
        Queue.offer(eventQueue, { type: 'session.tool.failed', data: { sessionID: 'ses_child_1' } }),
      );
      await Bun.sleep(15);

      await fixture.after({
        id: 'call_thrash',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_child_1' } },
      });

      // 2. Parent retries overlapping prompt with parent model -> sets parent_retried = 1 while preserving thrash
      await fixture.run(
        'subagent',
        {
          agent: 'explore',
          prompt: 'search auth middleware for session expiry bugs',
          model: 'claude-agent/opus#high',
        },
        'ses_root',
        'call_retry',
      );
      await fixture.after({
        id: 'call_retry',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_child_2' } },
      });

      // 3. Root session.created (no parentID), tool.progress (with & without metadata), non-subagent after, and error settlement
      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'run that errors after tool progress' },
        'ses_root',
        'call_progress_err',
      );
      await Effect.runPromise(
        Queue.offer(eventQueue, { type: 'session.created', data: { sessionID: 'ses_new_root' } }),
      );
      await Effect.runPromise(
        Queue.offer(eventQueue, {
          type: 'session.tool.progress',
          data: { id: 'call_progress_err', metadata: {} },
        }),
      );
      await Effect.runPromise(
        Queue.offer(eventQueue, {
          type: 'session.tool.progress',
          data: { id: 'call_progress_err', metadata: { sessionID: 'ses_child_err' } },
        }),
      );
      await Effect.runPromise(
        Queue.offer(eventQueue, { type: 'session.step.ended', data: { sessionID: 'ses_child_err' } }),
      );
      await Bun.sleep(15);

      await fixture.after({ id: 'call_other', tool: 'read', status: 'completed' });
      await fixture.after({
        id: 'call_progress_err',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'error',
      });

      await fixture.close();

      const rows = readRuns(dbPath);
      expect(rows).toHaveLength(3);

      const first = rows.find((row) => row.id === 'call_thrash');
      expect(first).toMatchObject({
        parent_session: 'ses_root',
        child_session: 'ses_child_1',
        transport: 'native',
        agent: 'explore',
        parent_model: 'claude-agent/opus#high',
        chosen_model: 'claude-agent/opus#low',
        canonical_model: 'claude-agent/opus#low',
        qualified_model: 'claude-agent/opus#low',
        canonical_resolved: 0,
        cost_ratio: 1,
        chosen_tier: 'focused',
        decision_source: 'evaluator',
        status: 'completed',
        child_steps: 2,
        tool_errors: 3,
        parent_retried: 1,
        outcome: 'thrash',
      });

      const second = rows.find((row) => row.id === 'call_retry');
      expect(second).toMatchObject({
        parent_session: 'ses_root',
        child_session: 'ses_child_2',
        chosen_model: 'claude-agent/opus#high',
        chosen_tier: 'parent',
        decision_source: 'parent',
        status: 'completed',
        parent_retried: 0,
        outcome: 'ok',
      });

      const third = rows.find((row) => row.id === 'call_progress_err');
      expect(third).toMatchObject({
        child_session: 'ses_child_err',
        status: 'error',
        child_steps: 1,
        outcome: 'error',
      });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('classifies child interrupts by reason and confirms user interrupts only when re-asked', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-interrupts-'));
    const dbPath = join(dir, 'runs.db');
    const eventQueue = Effect.runSync(Queue.unbounded<unknown>());
    const offer = (event: unknown) => Effect.runPromise(Queue.offer(eventQueue, event));

    try {
      const fixture = await setupPlugin({
        models: [opus, sonnet],
        events: Stream.fromQueue(eventQueue),
        options: { telemetry: true, telemetryPath: dbPath },
      });

      const interruptedRun = async (id: string, prompt: string, reason?: string) => {
        const childSession = `ses_${id}`;
        await fixture.run('subagent', { agent: 'explore', prompt }, 'ses_root', id);
        await offer({ type: 'session.created', data: { sessionID: childSession, parentID: 'ses_root' } });
        await offer({
          type: 'session.execution.interrupted',
          data: reason === undefined ? { sessionID: childSession } : { sessionID: childSession, reason },
        });
        await Bun.sleep(15);
        await fixture.after({
          id,
          tool: 'subagent',
          sessionID: 'ses_root',
          status: 'completed',
          result: { metadata: { sessionID: childSession } },
        });
      };

      await interruptedRun('call_stalled', 'summarize changelog entries', 'inactivity');
      await interruptedRun('call_shutdown', 'count typescript exports', 'shutdown');
      await interruptedRun('call_changed_mind', 'list docker volumes', 'user');
      await interruptedRun('call_legacy_host', 'describe vector schema');
      await interruptedRun('call_future_host', 'inspect snapshot payload', 'future_reason');
      await interruptedRun('call_stuck', 'locate websocket reconnect handler', 'user');
      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'locate websocket reconnect handler again' },
        'ses_root',
        'call_reask',
      );

      await fixture.close();

      const outcomes = Object.fromEntries(readRuns(dbPath).map((row) => [row.id, [row.status, row.outcome]]));
      expect(outcomes).toMatchObject({
        call_stalled: ['interrupted', 'interrupted'],
        call_shutdown: ['interrupted', 'cancelled'],
        call_changed_mind: ['interrupted', 'abandoned'],
        call_legacy_host: ['interrupted', 'abandoned'],
        call_future_host: ['interrupted', 'abandoned'],
        call_stuck: ['interrupted', 'interrupted'],
      });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('records configured agent model on invalid native model fallback, or parent model when absent', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-invalid-fallback-'));
    const dbPath = join(dir, 'runs.db');

    try {
      const configuredFixture = await setupPlugin({
        models: [opus, sonnet],
        agentModel: { providerID: 'claude-agent', id: 'opus', variant: 'low' },
        options: { telemetry: true, telemetryPath: dbPath },
      });
      await configuredFixture.run(
        'subagent',
        { agent: 'explore', prompt: 'check invalid fallback', model: 'claude-agent/nonexistent' },
        'ses_root',
        'call_agent_configured',
      );
      await configuredFixture.after({
        id: 'call_agent_configured',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
      });
      await configuredFixture.close();

      const unconfiguredFixture = await setupPlugin({
        models: [opus, sonnet],
        agentFails: true,
        options: { telemetry: true, telemetryPath: dbPath },
      });
      await unconfiguredFixture.run(
        'subagent',
        { agent: 'explore', prompt: 'check parent fallback', model: 'claude-agent/nonexistent' },
        'ses_root',
        'call_parent_fallback',
      );
      await unconfiguredFixture.after({
        id: 'call_parent_fallback',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
      });
      await unconfiguredFixture.close();

      const rows = readRuns(dbPath);
      expect(rows.find((row) => row.id === 'call_agent_configured')).toMatchObject({
        chosen_model: 'claude-agent/opus#low',
        chosen_tier: 'focused',
        decision_source: 'fallback_keep',
      });
      expect(rows.find((row) => row.id === 'call_parent_fallback')).toMatchObject({
        chosen_model: 'claude-agent/opus#high',
        chosen_tier: 'parent',
        decision_source: 'fallback_keep',
      });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('fails open when telemetry is disabled or DB path cannot be opened', async () => {
    const disabled = await setupPlugin({
      options: { telemetry: false },
    });
    expect(await disabled.run('subagent', listFilesTask())).toEqual({
      agent: 'explore',
      prompt: 'list files',
      model: 'claude-agent/opus#low',
    });
    await disabled.close();

    // Passing a directory as the SQLite filename forces DB open failure; plugin should still route.
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-bad-db-'));
    try {
      const broken = await setupPlugin({
        options: { telemetry: true, telemetryPath: dir },
      });
      expect(broken.logs).toContain('telemetry_init_failed');
      expect(await broken.run('subagent', listFilesTask())).toEqual({
        agent: 'explore',
        prompt: 'list files',
        model: 'claude-agent/opus#low',
      });
      await broken.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('defers settlement for async background subagents until child execution finishes', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-async-'));
    const dbPath = join(dir, 'runs.db');
    const eventQueue = Effect.runSync(
      Queue.unbounded<{ readonly event?: unknown; readonly barrier?: Deferred.Deferred<void> }>(),
    );
    const events = Stream.fromQueue(eventQueue).pipe(
      Stream.mapEffect(({ event, barrier }) =>
        barrier ? Deferred.succeed(barrier, undefined).pipe(Effect.as(undefined)) : Effect.succeed(event),
      ),
      Stream.filter((event): event is NonNullable<typeof event> => event !== undefined),
    );
    const emit = (event: unknown) =>
      Effect.runPromise(
        Effect.gen(function* () {
          const barrier = yield* Deferred.make<void>();
          yield* Queue.offer(eventQueue, { event });
          yield* Queue.offer(eventQueue, { barrier });
          yield* Deferred.await(barrier);
        }),
      );

    try {
      const fixture = await setupPlugin({
        models: [opus, sonnet],
        events,
        options: { telemetry: true, telemetryPath: dbPath },
      });

      // 1. Async subagent launches and returns status="running" before child steps execute.
      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'search async telemetry handlers' },
        'ses_root',
        'call_async_thrash',
      );
      await emit({ type: 'session.created', data: { sessionID: 'ses_async_1', parentID: 'ses_root' } });
      await fixture.after({
        id: 'call_async_thrash',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_async_1', status: 'running' } },
      });

      // Child runs asynchronously AFTER execute.after has returned, with rich step usage and TTFT events.
      await emit({ type: 'session.step.started', data: { sessionID: 'ses_async_1' } });
      await emit({ type: 'session.step.started', data: { sessionID: 'ses_async_1' } });
      await emit({ type: 'session.step.first-token', data: { sessionID: 'ses_async_1' } });
      await emit({ type: 'session.step.first-token', data: { sessionID: 'ses_async_1' } });
      await emit({
        type: 'session.step.ended',
        data: {
          sessionID: 'ses_async_1',
          finish: 'tool-calls',
          cost: 0.002,
          tokens: { input: 2000, output: 50, reasoning: 10, cache: { read: 0, write: 100 } },
          files: ['src/index.ts'],
        },
      });
      await emit({
        type: 'session.step.ended',
        data: {
          sessionID: 'ses_async_1',
          finish: 'stop',
          cost: 0.001,
          tokens: { input: 500, output: 20, reasoning: 5, cache: { read: 1900, write: 0 } },
          files: ['src/index.ts', 'src/telemetry/tracker.ts'],
        },
      });
      await emit({ type: 'session.tool.failed', data: { sessionID: 'ses_async_1' } });
      await emit({ type: 'session.tool.failed', data: { sessionID: 'ses_async_1' } });
      await emit({ type: 'session.tool.failed', data: { sessionID: 'ses_async_1' } });
      await emit({ type: 'session.execution.succeeded', data: { sessionID: 'ses_async_1' } });

      // 2. Async subagent fails after execute.after.
      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'inspect broken provider route' },
        'ses_root',
        'call_async_fail',
      );
      await fixture.after({
        id: 'call_async_fail',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_async_2', status: 'running' } },
      });
      await emit({ type: 'session.step.ended', data: { sessionID: 'ses_async_2' } });
      await emit({ type: 'session.execution.failed', data: { sessionID: 'ses_async_2' } });

      // 3. Async subagent finishes fast (execution.succeeded arrives BEFORE execute.after).
      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'quick cached file lookup' },
        'ses_root',
        'call_async_race',
      );
      await emit({ type: 'session.created', data: { sessionID: 'ses_async_3', parentID: 'ses_root' } });
      await emit({ type: 'session.step.ended', data: { sessionID: 'ses_async_3' } });
      await emit({ type: 'session.execution.succeeded', data: { sessionID: 'ses_async_3' } });
      await fixture.after({
        id: 'call_async_race',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_async_3', status: 'running' } },
      });

      // 4. Async subagent interrupted after execute.after and re-asked within 120s.
      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'trace websocket reconnect loop' },
        'ses_root',
        'call_async_interrupt',
      );
      await fixture.after({
        id: 'call_async_interrupt',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_async_4', status: 'running' } },
      });
      await emit({
        type: 'session.execution.interrupted',
        data: { sessionID: 'ses_async_4', reason: 'user' },
      });
      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'trace websocket reconnect loop carefully' },
        'ses_root',
        'call_async_reask',
      );

      // 5. T3 delegate_task with status="running" settles immediately (never deferred to native execution events).
      await fixture.run(
        'mcp__t3_code__delegate_task',
        { role: 'research', task: 'check t3 delegate settlement' },
        'ses_root',
        'call_t3_running',
      );
      await fixture.after({
        id: 'call_t3_running',
        tool: 'mcp__t3_code__delegate_task',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_t3_1', status: 'running' } },
      });

      // 6. Native running launch with no correlatable childSession settles as cancelled rather than false ok.
      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'uncorrelatable background launch' },
        'ses_root',
        'call_uncorrelatable',
      );
      await fixture.after({
        id: 'call_uncorrelatable',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { status: 'running' } },
      });

      // 7. Deferred async run settles as cancelled when its session is deleted, and on scope shutdown.
      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'deferred run whose child session is deleted' },
        'ses_root',
        'call_async_deleted',
      );
      await fixture.after({
        id: 'call_async_deleted',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_async_deleted', status: 'running' } },
      });
      await emit({ type: 'session.deleted', data: { sessionID: 'ses_async_deleted' } });

      // 8. Malformed optional fields on active child events preserve valid TTFT, cost, finish, files, and error: null settlement.
      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'active child with malformed optional event fields' },
        'ses_root',
        'call_malformed_fields',
      );
      await fixture.after({
        id: 'call_malformed_fields',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_malformed', status: 'running' } },
      });
      await emit({
        type: 'session.step.started',
        created: 1000,
        data: { sessionID: 'ses_malformed', assistantMessageID: 123, started: 'bad' },
      });
      await emit({
        type: 'session.step.first-token',
        created: 1125,
        data: { sessionID: 'ses_malformed', assistantMessageID: 123 },
      });
      await emit({
        type: 'session.step.ended',
        data: {
          sessionID: 'ses_malformed',
          assistantMessageID: 123,
          tokens: { input: 'bad' },
          cost: 0.005,
          finish: 'length',
          files: ['src/index.ts'],
        },
      });
      await emit({
        type: 'session.execution.failed',
        data: { sessionID: 'ses_malformed', error: null },
      });

      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'deferred run active at scope shutdown' },
        'ses_root',
        'call_async_shutdown',
      );
      await fixture.after({
        id: 'call_async_shutdown',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_async_shutdown', status: 'running' } },
      });

      await fixture.close();

      const rows = Object.fromEntries(readRuns(dbPath).map((row) => [row.id, row]));
      expect(rows.call_async_thrash).toMatchObject({
        child_session: 'ses_async_1',
        status: 'completed',
        child_steps: 2,
        tool_errors: 3,
        outcome: 'thrash',
        input_tokens: 2500,
        output_tokens: 70,
        reasoning_tokens: 15,
        cache_read_tokens: 1900,
        cache_write_tokens: 100,
        cost_usd: 0.003,
        finish_reason: 'stop',
        files_touched: '["src/index.ts","src/telemetry/tracker.ts"]',
      });
      expect(rows.call_async_thrash?.ttft_ms).toBeGreaterThanOrEqual(0);
      expect(rows.call_async_fail).toMatchObject({
        child_session: 'ses_async_2',
        status: 'error',
        child_steps: 1,
        outcome: 'error',
      });
      expect(rows.call_async_race).toMatchObject({
        child_session: 'ses_async_3',
        status: 'completed',
        child_steps: 1,
        outcome: 'ok',
      });
      expect(rows.call_async_interrupt).toMatchObject({
        child_session: 'ses_async_4',
        status: 'interrupted',
        parent_retried: 1,
        outcome: 'interrupted',
      });
      expect(rows.call_t3_running).toMatchObject({
        child_session: 'ses_t3_1',
        status: 'completed',
        outcome: 'ok',
      });
      expect(rows.call_uncorrelatable).toMatchObject({
        child_session: null,
        status: 'interrupted',
        outcome: 'cancelled',
      });
      expect(rows.call_async_deleted).toMatchObject({
        child_session: 'ses_async_deleted',
        status: 'interrupted',
        outcome: 'cancelled',
      });
      expect(rows.call_malformed_fields).toMatchObject({
        child_session: 'ses_malformed',
        status: 'error',
        child_steps: 1,
        ttft_ms: 125,
        cost_usd: 0.005,
        input_tokens: null,
        finish_reason: 'length',
        files_touched: '["src/index.ts"]',
        outcome: 'error',
      });
      expect(rows.call_async_shutdown).toMatchObject({
        child_session: 'ses_async_shutdown',
        status: 'interrupted',
        outcome: 'cancelled',
      });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('enforces monotonic async phase, frozen terminals, sibling isolation, early-terminal timestamps, and deletion settlement', () => {
    const parentSession = 'ses_root';
    const start = (store: typeof emptyTrackerStore, id: string, prompt: string, now: number) =>
      startRunInStore(
        store,
        {
          id,
          parentSession,
          transport: 'native',
          agent: 'explore',
          parentModel: 'openai/gpt-6.3-astra#high',
          chosenModel: 'openai/gpt-6-luna#low',
          chosenTier: 'lookup',
          decisionSource: 'parent',
          prompt,
        },
        now,
      );

    // 1. Delayed tool.progress after execute.after cannot demote async -> running; unrelated sibling session is ignored.
    const [, s1] = start(emptyTrackerStore, 'call_a', 'first async task', 1000);
    const [afterA, s2] = settleRunInStore(
      s1,
      { id: 'call_a', status: 'completed', childSession: 'ses_a', childRunning: true },
      1020,
    );
    expect(afterA).toEqual([]);
    expect(bindChildSessionInStore(s2, { id: 'call_a', childSession: 'ses_a' })).toBe(s2);
    expect(trackChildSessionInStore(s2, { childSession: 'ses_unrelated', parentSession: 'ses_root' })).toBe(s2);

    const [, s3] = recordChildEventInStore(s2, { type: 'session.step.ended', childSession: 'ses_a' }, 1500);
    const [[settleA], s4] = recordChildEventInStore(
      s3,
      { type: 'session.execution.succeeded', childSession: 'ses_a' },
      2500,
    );
    expect(settleA?._tag).toBe('Settle');
    if (settleA?._tag === 'Settle') {
      expect(settleA.settled).toMatchObject({
        id: 'call_a',
        childSession: 'ses_a',
        durationMs: 1500,
        childSteps: 1,
        outcome: 'ok',
      });
    }

    // 2. Duplicate terminal events and trailing steps before execute.after freeze on the first terminal event and timestamp.
    const [, f1] = start(s4, 'call_freeze', 'verify frozen terminal state', 10_000);
    const f2 = trackChildSessionInStore(f1, { childSession: 'ses_freeze', parentSession: 'ses_root' });
    const [, f3] = recordChildEventInStore(f2, { type: 'session.step.ended', childSession: 'ses_freeze' }, 10_500);
    const [, f4] = recordChildEventInStore(
      f3,
      { type: 'session.execution.failed', childSession: 'ses_freeze' },
      11_200,
    );
    const [, f5] = recordChildEventInStore(
      f4,
      { type: 'session.execution.succeeded', childSession: 'ses_freeze' },
      11_800,
    );
    const [, f6] = recordChildEventInStore(f5, { type: 'session.step.ended', childSession: 'ses_freeze' }, 11_900);
    expect(f5).toBe(f4);
    expect(f6).toBe(f4);

    const [[settleFreeze], f7] = settleRunInStore(
      f6,
      { id: 'call_freeze', status: 'completed', childSession: 'ses_freeze', childRunning: true },
      12_500,
    );
    expect(settleFreeze?._tag).toBe('Settle');
    if (settleFreeze?._tag === 'Settle') {
      expect(settleFreeze.settled).toMatchObject({
        id: 'call_freeze',
        status: 'error',
        durationMs: 1200,
        childSteps: 1,
        outcome: 'error',
      });
    }

    // Early terminal timestamp (11_200) controls the 120s retry window (131_201 is past cutoff, even though after ran at 12_500).
    const [retryAfterWindow] = start(f7, 'call_late_retry', 'verify frozen terminal state', 131_201);
    expect(retryAfterWindow.map((write) => write._tag)).toEqual(['Insert']);

    // 3. Deletion before execute.after (bound running) freezes terminal (preserving tool-error precedence); deletion after deferral or on parent settles async runs as cancelled.
    const [, d1] = start(emptyTrackerStore, 'call_del_running', 'delete before after', 5000);
    const d2 = bindChildSessionInStore(d1, { id: 'call_del_running', childSession: 'ses_del_run' });
    const [delRunWrites, d3] = forgetChildSessionInStore(d2, 'ses_del_run', 5500);
    expect(delRunWrites).toEqual([]);
    const [[delRunAfterWrite], d3Settled] = settleRunInStore(
      d3,
      { id: 'call_del_running', status: 'completed', childSession: 'ses_del_run', childRunning: true },
      5600,
    );
    expect(delRunAfterWrite?._tag).toBe('Settle');
    if (delRunAfterWrite?._tag === 'Settle') {
      expect(delRunAfterWrite.settled).toMatchObject({
        id: 'call_del_running',
        childSession: 'ses_del_run',
        status: 'interrupted',
        durationMs: 500,
        outcome: 'cancelled',
      });
    }
    expect(d3Settled.active.has('call_del_running')).toBeFalse();

    const [, de1] = start(emptyTrackerStore, 'call_del_err', 'delete before error after', 5000);
    const de2 = bindChildSessionInStore(de1, { id: 'call_del_err', childSession: 'ses_del_err' });
    const [, de3] = forgetChildSessionInStore(de2, 'ses_del_err', 5400);
    const [[delErrWrite]] = settleRunInStore(
      de3,
      { id: 'call_del_err', status: 'error', childSession: undefined },
      5500,
    );
    expect(delErrWrite?._tag).toBe('Settle');
    if (delErrWrite?._tag === 'Settle') {
      expect(delErrWrite.settled).toMatchObject({
        id: 'call_del_err',
        childSession: 'ses_del_err',
        status: 'error',
        outcome: 'error',
      });
    }

    const [, d4] = start(emptyTrackerStore, 'call_del_async', 'delete after deferral', 6000);
    const [, d5] = settleRunInStore(
      d4,
      { id: 'call_del_async', status: 'completed', childSession: 'ses_del_async', childRunning: true },
      6010,
    );
    const [[delAsyncWrite], d6] = forgetChildSessionInStore(d5, 'ses_del_async', 7000);
    expect(delAsyncWrite?._tag).toBe('Settle');
    if (delAsyncWrite?._tag === 'Settle') {
      expect(delAsyncWrite.settled).toMatchObject({
        id: 'call_del_async',
        childSession: 'ses_del_async',
        status: 'interrupted',
        durationMs: 1000,
        outcome: 'cancelled',
      });
    }
    expect(d6.active.has('call_del_async')).toBeFalse();
    expect(d6.childCounters.has('ses_del_async')).toBeFalse();

    // Parent deletion settles deferred async children on that parent without affecting other parents.
    const [, pd1] = start(emptyTrackerStore, 'call_parent_del', 'parent deleted while async running', 7100);
    const [, pd2] = settleRunInStore(
      pd1,
      { id: 'call_parent_del', status: 'completed', childSession: 'ses_parent_del_child', childRunning: true },
      7120,
    );
    const [, pd3] = startRunInStore(
      pd2,
      {
        id: 'call_other_parent',
        parentSession: 'ses_other_root',
        transport: 'native',
        agent: 'explore',
        parentModel: 'openai/gpt-6.3-astra#high',
        chosenModel: 'openai/gpt-6-luna#low',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'unrelated parent async task',
      },
      7130,
    );
    const [, pd4] = settleRunInStore(
      pd3,
      { id: 'call_other_parent', status: 'completed', childSession: 'ses_other_child', childRunning: true },
      7140,
    );
    const [[parentDelWrite], pd5] = forgetChildSessionInStore(pd4, parentSession, 7600);
    expect(parentDelWrite?._tag).toBe('Settle');
    if (parentDelWrite?._tag === 'Settle') {
      expect(parentDelWrite.settled).toMatchObject({
        id: 'call_parent_del',
        childSession: 'ses_parent_del_child',
        status: 'interrupted',
        durationMs: 500,
        outcome: 'cancelled',
      });
    }
    expect(pd5.active.has('call_parent_del')).toBeFalse();
    expect(pd5.active.has('call_other_parent')).toBeTrue();

    // 4. Unbound session.created -> session.deleted -> execute.after(running) settles immediately (preserving early failure).
    const [, u1] = start(emptyTrackerStore, 'call_del_unbound', 'delete before after unbound', 8000);
    const u2 = trackChildSessionInStore(u1, { childSession: 'ses_del_unbound', parentSession });
    const [uDelWrites, u3] = forgetChildSessionInStore(u2, 'ses_del_unbound', 8300);
    expect(uDelWrites).toEqual([]);
    const [[uAfterWrite], u4] = settleRunInStore(
      u3,
      { id: 'call_del_unbound', status: 'completed', childSession: 'ses_del_unbound', childRunning: true },
      8400,
    );
    expect(uAfterWrite?._tag).toBe('Settle');
    if (uAfterWrite?._tag === 'Settle') {
      expect(uAfterWrite.settled).toMatchObject({
        id: 'call_del_unbound',
        childSession: 'ses_del_unbound',
        status: 'interrupted',
        durationMs: 300,
        outcome: 'cancelled',
      });
    }
    expect(u4.active.size).toBe(0);
    expect(u4.childCounters.size).toBe(0);

    const [, uf1] = start(emptyTrackerStore, 'call_fail_del', 'fail then delete before after', 9000);
    const uf2 = trackChildSessionInStore(uf1, { childSession: 'ses_fail_del', parentSession });
    const [, uf3] = recordChildEventInStore(
      uf2,
      { type: 'session.execution.failed', childSession: 'ses_fail_del' },
      9200,
    );
    const [, uf4] = forgetChildSessionInStore(uf3, 'ses_fail_del', 9300);
    const [[ufAfterWrite], uf5] = settleRunInStore(
      uf4,
      { id: 'call_fail_del', status: 'completed', childSession: 'ses_fail_del', childRunning: true },
      9400,
    );
    expect(ufAfterWrite?._tag).toBe('Settle');
    if (ufAfterWrite?._tag === 'Settle') {
      expect(ufAfterWrite.settled).toMatchObject({
        id: 'call_fail_del',
        childSession: 'ses_fail_del',
        status: 'error',
        durationMs: 200,
        outcome: 'error',
      });
    }
    expect(uf5.active.size).toBe(0);
    expect(uf5.childCounters.size).toBe(0);

    // 5. Unrelated sibling created while a legitimate run is pending is pruned once the last pending run binds or settles.
    const [, p1] = start(emptyTrackerStore, 'call_legit', 'legit pending run', 10_000);
    const p2 = trackChildSessionInStore(p1, { childSession: 'ses_legit', parentSession });
    const p3 = trackChildSessionInStore(p2, { childSession: 'ses_stray_sibling', parentSession });
    expect(p3.childCounters.has('ses_stray_sibling')).toBeTrue();
    const [, p4] = settleRunInStore(
      p3,
      { id: 'call_legit', status: 'completed', childSession: 'ses_legit', childRunning: true },
      10_010,
    );
    expect(p4.childCounters.has('ses_legit')).toBeTrue();
    expect(p4.childCounters.has('ses_stray_sibling')).toBeFalse();
  });

  test('preserves confirmed transient provider errors on tool errors, isolates TTFT to step 1 using host timestamps, and tracks tokens/cost independently', async () => {
    // 1. Synchronous tool error after confirmed transient 429 preserves provider_error and retryAfterMs.
    const [, t1] = startStepRun(emptyTrackerStore, 'call_sync_429', 'native', 1000);
    const t2 = bindChildSessionInStore(t1, { id: 'call_sync_429', childSession: 'ses_sync_429' });
    const [, t3] = recordChildEventInStore(
      t2,
      { type: 'session.execution.failed', childSession: 'ses_sync_429', transient: true, retryAfterMs: 60_000 },
      1400,
    );
    const [[sync429Write]] = settleRunInStore(
      t3,
      { id: 'call_sync_429', status: 'error', childSession: 'ses_sync_429' },
      1500,
    );
    expect(sync429Write?._tag).toBe('Settle');
    if (sync429Write?._tag === 'Settle') {
      expect(sync429Write.settled).toMatchObject({
        status: 'error',
        durationMs: 400,
        outcome: 'provider_error',
      });
      expect(sync429Write.notice).toEqual({
        chosenModel: 'anthropic/claude-sonnet#low',
        outcome: 'provider_error',
        confirmedSuccess: false,
        settledAt: 1400,
        retryAfterMs: 60_000,
      });
    }

    // Non-transient child failure + tool error preserves ordinary error precedence.
    const [, n1] = startStepRun(emptyTrackerStore, 'call_sync_err', 'native', 2000);
    const n2 = bindChildSessionInStore(n1, { id: 'call_sync_err', childSession: 'ses_sync_err' });
    const [, n3] = recordChildEventInStore(
      n2,
      { type: 'session.execution.failed', childSession: 'ses_sync_err', transient: false },
      2200,
    );
    const [[syncErrWrite]] = settleRunInStore(
      n3,
      { id: 'call_sync_err', status: 'error', childSession: 'ses_sync_err' },
      2500,
    );
    expect(syncErrWrite?._tag).toBe('Settle');
    if (syncErrWrite?._tag === 'Settle') {
      expect(syncErrWrite.settled).toMatchObject({ status: 'error', durationMs: 500, outcome: 'error' });
    }

    // 2. TTFT uses host timestamps and never crosses step boundaries.
    const [, m1] = startStepRun(emptyTrackerStore, 'call_ttft_host', 'native', 100);
    const m2 = bindChildSessionInStore(m1, { id: 'call_ttft_host', childSession: 'ses_ttft_host' });
    const [, m3] = recordChildEventInStore(
      m2,
      { type: 'session.step.started', childSession: 'ses_ttft_host', stepId: 'msg_1', startedAt: 100 },
      5000,
    );
    const [, m4] = recordChildEventInStore(
      m3,
      { type: 'session.step.first-token', childSession: 'ses_ttft_host', stepId: 'msg_1', at: 240 },
      5500,
    );
    const [[ttftHostWrite]] = settleRunInStore(
      m4,
      { id: 'call_ttft_host', status: 'completed', childSession: 'ses_ttft_host' },
      5600,
    );
    expect(ttftHostWrite?._tag).toBe('Settle');
    if (ttftHostWrite?._tag === 'Settle') {
      expect(ttftHostWrite.settled.ttftMs).toBe(140);
    }

    // Step 1 ends without first-token; step 2's first-token must not produce a cross-step TTFT.
    const [, c1] = startStepRun(emptyTrackerStore, 'call_cross_step', 'native', 100);
    const c2 = bindChildSessionInStore(c1, { id: 'call_cross_step', childSession: 'ses_cross_step' });
    const [, c3] = recordChildEventInStore(
      c2,
      { type: 'session.step.started', childSession: 'ses_cross_step', stepId: 'msg_1', startedAt: 100 },
      100,
    );
    const [, c4] = recordChildEventInStore(
      c3,
      { type: 'session.step.ended', childSession: 'ses_cross_step', stepId: 'msg_1', costUsd: 0 },
      110,
    );
    const [, c5] = recordChildEventInStore(
      c4,
      { type: 'session.step.started', childSession: 'ses_cross_step', stepId: 'msg_2', startedAt: 800 },
      800,
    );
    const [, c6] = recordChildEventInStore(
      c5,
      { type: 'session.step.first-token', childSession: 'ses_cross_step', stepId: 'msg_2', at: 900 },
      900,
    );
    const [[crossStepWrite]] = settleRunInStore(
      c6,
      { id: 'call_cross_step', status: 'completed', childSession: 'ses_cross_step' },
      950,
    );
    expect(crossStepWrite?._tag).toBe('Settle');
    if (crossStepWrite?._tag === 'Settle') {
      // Cost-only 0 must not fabricate zero token counts, and TTFT remains null.
      expect(crossStepWrite.settled).toMatchObject({
        ttftMs: null,
        costUsd: 0,
        inputTokens: null,
        outputTokens: null,
        reasoningTokens: null,
        cacheReadTokens: null,
        cacheWriteTokens: null,
      });
    }

    // Step 2 starting with a different stepId before step 1 ends closes step 1; step 1 ending without started blocks step 2 start.
    const [, b1] = startStepRun(emptyTrackerStore, 'call_step_switch', 'native', 100);
    const b2 = bindChildSessionInStore(b1, { id: 'call_step_switch', childSession: 'ses_step_switch' });
    const [, b3] = recordChildEventInStore(
      b2,
      { type: 'session.step.started', childSession: 'ses_step_switch', stepId: 'msg_1', startedAt: 100 },
      100,
    );
    const [, b4] = recordChildEventInStore(
      b3,
      { type: 'session.step.started', childSession: 'ses_step_switch', stepId: 'msg_2', startedAt: 500 },
      500,
    );
    const [, b5] = recordChildEventInStore(
      b4,
      { type: 'session.step.first-token', childSession: 'ses_step_switch', stepId: 'msg_2', at: 600 },
      600,
    );
    const [, b6] = recordChildEventInStore(
      b5,
      {
        type: 'session.step.ended',
        childSession: 'ses_step_switch',
        tokens: { input: 100, output: 20, reasoning: 0, cacheRead: 10, cacheWrite: 5 },
      },
      700,
    );
    const [, b7] = recordChildEventInStore(
      b6,
      {
        type: 'session.step.ended',
        childSession: 'ses_step_switch',
        tokens: { input: -5, output: 1, reasoning: 0, cacheRead: 0, cacheWrite: 0 },
        costUsd: -1,
        finish: 'length',
        files: ['src/a.ts'],
      },
      800,
    );
    const [[stepSwitchWrite]] = settleRunInStore(
      b7,
      { id: 'call_step_switch', status: 'completed', childSession: 'ses_step_switch' },
      850,
    );
    expect(stepSwitchWrite?._tag).toBe('Settle');
    if (stepSwitchWrite?._tag === 'Settle') {
      // Tokens without valid cost keep costUsd null; negative tokens/cost are ignored while valid finish/files persist.
      expect(stepSwitchWrite.settled).toMatchObject({
        ttftMs: null,
        inputTokens: 100,
        outputTokens: 20,
        reasoningTokens: 0,
        cacheReadTokens: 10,
        cacheWriteTokens: 5,
        costUsd: null,
        finishReason: 'length',
        filesTouched: '["src/a.ts"]',
        outcome: 'thrash',
      });
    }

    // Step 1 ends without step.started; later step.started does not attach to step 1.
    const [, ns1] = startStepRun(emptyTrackerStore, 'call_no_start', 't3', 100);
    const ns2 = bindChildSessionInStore(ns1, { id: 'call_no_start', childSession: 'ses_no_start' });
    const [, ns3] = recordChildEventInStore(ns2, { type: 'session.step.ended', childSession: 'ses_no_start' }, 150);
    const [, ns4] = recordChildEventInStore(
      ns3,
      { type: 'session.step.started', childSession: 'ses_no_start', stepId: 'msg_2', startedAt: 200 },
      200,
    );
    expect(ns4).toBe(ns3);
    const [[t3Write]] = settleRunInStore(
      ns4,
      { id: 'call_no_start', status: 'completed', childSession: undefined },
      250,
    );
    expect(t3Write?._tag).toBe('Settle');
    if (t3Write?._tag === 'Settle') {
      expect(t3Write.notice?.confirmedSuccess).toBeFalse();
    }

    // Native run settling completed WITHOUT a Succeeded child terminal is not confirmedSuccess.
    const [, unconf1] = startStepRun(emptyTrackerStore, 'call_unconfirmed_native', 'native', 300);
    const unconf2 = bindChildSessionInStore(unconf1, {
      id: 'call_unconfirmed_native',
      childSession: 'ses_unconfirmed_native',
    });
    const [[unconfWrite]] = settleRunInStore(
      unconf2,
      { id: 'call_unconfirmed_native', status: 'completed', childSession: 'ses_unconfirmed_native' },
      350,
    );
    expect(unconfWrite?._tag).toBe('Settle');
    if (unconfWrite?._tag === 'Settle') {
      expect(unconfWrite.notice?.confirmedSuccess).toBeFalse();
    }

    // 3. In-memory tracker delivers settlement notices without SQLite.
    const notices: Array<SettledRunNotice> = [];
    let now = 1000;
    const mem = await Effect.runPromise(
      createInMemoryTracker(
        () => now,
        (notice) => notices.push(notice),
      ),
    );
    await Effect.runPromise(
      Effect.gen(function* () {
        yield* mem.recordStart({
          id: 'mem_1',
          parentSession: 'ses_root',
          transport: 'native',
          agent: 'explore',
          parentModel: 'anthropic/claude-opus#high',
          chosenModel: 'anthropic/claude-sonnet#low',
          chosenTier: 'lookup',
          decisionSource: 'parent',
          prompt: 'in memory test',
        });
        yield* mem.trackChildSession({ childSession: 'ses_mem_1', parentSession: 'ses_root' });
        yield* mem.bindChildSession({ id: 'mem_1', childSession: 'ses_mem_1' });
        yield* mem.recordEnd({ id: 'mem_1', status: 'completed', childSession: 'ses_mem_1', childRunning: true });
        now = 1500;
        yield* mem.recordChildEvent({
          type: 'session.execution.failed',
          childSession: 'ses_mem_1',
          transient: true,
          retryAfterMs: 15_000,
        });
        yield* mem.recordParentStepFiles({ parentSession: 'ses_root', files: ['src/index.ts'] });
        yield* mem.recordStart({
          id: 'mem_2',
          parentSession: 'ses_root',
          transport: 'native',
          agent: 'explore',
          parentModel: 'anthropic/claude-opus#high',
          chosenModel: 'anthropic/claude-sonnet#low',
          chosenTier: 'lookup',
          decisionSource: 'parent',
          prompt: 'deleted async run',
        });
        yield* mem.recordEnd({ id: 'mem_2', status: 'completed', childSession: 'ses_mem_2', childRunning: true });
        yield* mem.forgetChildSession('ses_mem_2');
        expect(
          yield* mem.checkEscalation({ chosenModel: 'anthropic/claude-sonnet', agent: 'explore', prompt: 'test' }),
        ).toBeUndefined();
      }),
    );
    expect(notices).toEqual([
      {
        chosenModel: 'anthropic/claude-sonnet#low',
        outcome: 'provider_error',
        confirmedSuccess: false,
        settledAt: 1500,
        retryAfterMs: 15_000,
      },
      { chosenModel: 'anthropic/claude-sonnet#low', outcome: 'cancelled', confirmedSuccess: false, settledAt: 1500 },
    ]);
  });

  test('detects loop-thrash (same file >= 4 steps or bounded >= 20 steps) and file-rework (parent or strictly higher-tier follow-up, ignoring peers)', async () => {
    // 1. Loop-thrash: same file edited across 4 steps -> thrash; bounded >= 20 steps -> thrash.
    expect(
      classifyOutcome({
        status: 'completed',
        chosenTier: 'bounded',
        childSteps: 20,
        toolErrors: 0,
        parentRetried: false,
      }),
    ).toBe('thrash');
    expect(
      classifyOutcome({
        status: 'completed',
        chosenTier: 'focused',
        childSteps: 4,
        toolErrors: 0,
        maxFileEdits: 4,
        parentRetried: false,
      }),
    ).toBe('thrash');

    let [, loopStore] = startStepRun(emptyTrackerStore, 'call_loop', 'native', 1000);
    loopStore = bindChildSessionInStore(loopStore, { id: 'call_loop', childSession: 'ses_loop' });
    for (let i = 0; i < 4; i += 1) {
      [, loopStore] = recordChildEventInStore(
        loopStore,
        { type: 'session.step.ended', childSession: 'ses_loop', files: ['src/churn.ts', 'src/churn.ts'] },
        1100 + i * 100,
      );
    }
    const [[loopWrite]] = settleRunInStore(
      loopStore,
      { id: 'call_loop', status: 'completed', childSession: 'ses_loop' },
      1600,
    );
    expect(loopWrite?._tag).toBe('Settle');
    if (loopWrite?._tag === 'Settle') {
      expect(loopWrite.settled.outcome).toBe('thrash');
    }

    // 2. File-rework via parent step files (and ignored when called for a child session or with empty files).
    let [, rwStore] = startStepRun(emptyTrackerStore, 'call_rw_parent', 'native', 2000);
    rwStore = bindChildSessionInStore(rwStore, { id: 'call_rw_parent', childSession: 'ses_rw_1' });
    [, rwStore] = recordChildEventInStore(
      rwStore,
      { type: 'session.step.ended', childSession: 'ses_rw_1', files: ['src/auth.ts'] },
      2100,
    );
    expect(
      recordParentStepFilesInStore(rwStore, { parentSession: 'ses_rw_1', files: ['src/auth.ts'] }, 2150)[0],
    ).toEqual([]);
    [, rwStore] = settleRunInStore(
      rwStore,
      { id: 'call_rw_parent', status: 'completed', childSession: 'ses_rw_1' },
      2200,
    );
    expect(recordParentStepFilesInStore(rwStore, { parentSession: 'ses_root', files: [] }, 2250)[0]).toEqual([]);
    expect(
      recordParentStepFilesInStore(rwStore, { parentSession: 'ses_root', files: ['src/other.ts'] }, 2260)[0],
    ).toEqual([]);

    const [parentReworkWrites, afterParentRework] = recordParentStepFilesInStore(
      rwStore,
      { parentSession: 'ses_root', files: ['src/auth.ts'] },
      5000,
    );
    expect(parentReworkWrites).toEqual([TelemetryWrite.MarkRework({ id: 'call_rw_parent', updatedAt: 5000 })]);
    // Second overlapping parent step does not re-emit MarkRework.
    expect(
      recordParentStepFilesInStore(afterParentRework, { parentSession: 'ses_root', files: ['src/auth.ts'] }, 6000)[0],
    ).toEqual([]);

    // 3. Peer lookup subagent touching same file does NOT mark rework, while strictly higher-tier bounded subagent DOES.
    let [, peerStore] = startRunInStore(
      emptyTrackerStore,
      {
        id: 'call_lookup_1',
        parentSession: 'ses_root',
        transport: 'native',
        agent: 'explore',
        parentModel: 'anthropic/claude-opus#high',
        chosenModel: 'anthropic/claude-sonnet#low',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'scan authentication routes',
      },
      10_000,
    );
    peerStore = bindChildSessionInStore(peerStore, { id: 'call_lookup_1', childSession: 'ses_l1' });
    [, peerStore] = recordChildEventInStore(
      peerStore,
      { type: 'session.step.ended', childSession: 'ses_l1', files: ['src/shared.ts'] },
      10_100,
    );
    [, peerStore] = settleRunInStore(
      peerStore,
      { id: 'call_lookup_1', status: 'completed', childSession: 'ses_l1' },
      10_200,
    );

    // Same-tier peer lookup with distinct prompt
    [, peerStore] = startRunInStore(
      peerStore,
      {
        id: 'call_lookup_peer',
        parentSession: 'ses_root',
        transport: 'native',
        agent: 'explore',
        parentModel: 'anthropic/claude-opus#high',
        chosenModel: 'anthropic/claude-sonnet#low',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'inspect database migrations',
      },
      10_300,
    );
    peerStore = bindChildSessionInStore(peerStore, { id: 'call_lookup_peer', childSession: 'ses_l2' });
    [, peerStore] = recordChildEventInStore(
      peerStore,
      { type: 'session.step.ended', childSession: 'ses_l2', files: ['src/shared.ts'] },
      10_400,
    );
    const [peerWrites, afterPeer] = settleRunInStore(
      peerStore,
      { id: 'call_lookup_peer', status: 'completed', childSession: 'ses_l2' },
      10_500,
    );
    expect(peerWrites.map((w) => w._tag)).toEqual(['Settle']);

    // Strictly higher-tier bounded follow-up touching same file marks both earlier lookup runs as rework!
    let [, higherStore] = startRunInStore(
      afterPeer,
      {
        id: 'call_bounded_fix',
        parentSession: 'ses_root',
        transport: 'native',
        agent: 'general',
        parentModel: 'anthropic/claude-opus#high',
        chosenModel: 'anthropic/claude-sonnet#low',
        chosenTier: 'bounded',
        decisionSource: 'parent',
        prompt: 'fix bug in shared.ts',
      },
      11_000,
    );
    higherStore = bindChildSessionInStore(higherStore, { id: 'call_bounded_fix', childSession: 'ses_b1' });
    [, higherStore] = recordChildEventInStore(
      higherStore,
      { type: 'session.step.ended', childSession: 'ses_b1', files: ['src/shared.ts'] },
      11_100,
    );
    const [higherWrites] = settleRunInStore(
      higherStore,
      { id: 'call_bounded_fix', status: 'completed', childSession: 'ses_b1' },
      11_200,
    );
    expect(higherWrites.map((w) => w._tag)).toEqual(['MarkRework', 'MarkRework', 'Settle']);

    // 4. End-to-end SQLite persistence: parent step touching subagent file updates SQLite outcome to 'rework',
    // and aggregate Wilson+utility routing escalates even with vectors.enabled: false!
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-rework-agg-'));
    const dbPath = join(dir, 'runs.db');
    const queue = Effect.runSync(
      Queue.unbounded<{ readonly event?: unknown; readonly barrier?: Deferred.Deferred<void> }>(),
    );
    const events = Stream.fromQueue(queue).pipe(
      Stream.mapEffect(({ event, barrier }) =>
        barrier ? Deferred.succeed(barrier, undefined).pipe(Effect.as(undefined)) : Effect.succeed(event),
      ),
      Stream.filter((event): event is NonNullable<typeof event> => event !== undefined),
    );
    const emit = (event: unknown) =>
      Effect.runPromise(
        Effect.gen(function* () {
          const barrier = yield* Deferred.make<void>();
          yield* Queue.offer(queue, { event });
          yield* Queue.offer(queue, { barrier });
          yield* Deferred.await(barrier);
        }),
      );

    try {
      const fixture = await setupPlugin({
        models: [opus, sonnet],
        events,
        options: {
          telemetry: true,
          telemetryPath: dbPath,
          vectors: { enabled: false },
          routes: [
            {
              parent: { model: 'claude-agent/opus' },
              fast: [
                { model: 'claude-agent/sonnet', variant: 'low' },
                { model: 'claude-agent/opus', variant: 'low' },
              ],
            },
          ],
        },
      });

      // Seed a parent baseline run + 5 reworked runs on sonnet#low (vectors disabled!) -> parent edits same file after each run.
      await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'parent baseline work', model: 'claude-agent/opus#high' },
        'ses_root',
        'agg_parent_1',
      );
      await emit({
        type: 'session.tool.progress',
        data: { id: 'agg_parent_1', metadata: { sessionID: 'ses_agg_p1' } },
      });
      await emit({ type: 'session.step.ended', data: { sessionID: 'ses_agg_p1', cost: 0.2 } });
      await emit({ type: 'session.execution.succeeded', data: { sessionID: 'ses_agg_p1' } });
      await fixture.after({
        id: 'agg_parent_1',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_agg_p1' } },
      });

      for (let i = 1; i <= 5; i += 1) {
        const callId = `agg_rw_${i}`;
        const childId = `ses_agg_${i}`;
        const file = `src/mod_${i}.ts`;
        await fixture.run(
          'subagent',
          { agent: 'explore', prompt: `edit ${file}`, model: 'claude-agent/sonnet#low' },
          'ses_root',
          callId,
        );
        await emit({ type: 'session.tool.progress', data: { id: callId, metadata: { sessionID: childId } } });
        await emit({ type: 'session.step.ended', data: { sessionID: childId, files: [file], cost: 0.01 } });
        await emit({ type: 'session.execution.succeeded', data: { sessionID: childId } });
        await fixture.after({
          id: callId,
          tool: 'subagent',
          sessionID: 'ses_root',
          status: 'completed',
          result: { metadata: { sessionID: childId } },
        });
        await emit({ type: 'session.step.ended', data: { sessionID: 'ses_root', files: [file] } });
      }

      // Wait for SQLite writer to commit all 5 rework outcomes.
      const deadline = Date.now() + 5000;
      while (Date.now() < deadline) {
        if (readRuns(dbPath).filter((row) => row.outcome === 'rework').length >= 5) {
          break;
        }
        await Bun.sleep(10);
      }
      expect(readRuns(dbPath).filter((row) => row.outcome === 'rework')).toHaveLength(5);

      // 6th call on sonnet#low escalates via SQLite aggregate Wilson+utility (even with vectors disabled)!
      const escalated = await fixture.run(
        'subagent',
        { agent: 'explore', prompt: 'completely new unrelated task', model: 'claude-agent/sonnet#low' },
        'ses_root',
        'agg_esc_6',
      );
      expect(escalated.model).toBe('claude-agent/opus#low');
      expect(fixture.logs.at(-1)).toBe('history_escalated');
      await fixture.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('evaluates rework strictly by edit timestamp, normalizes paths, and isolates prototype property names', () => {
    // 1. Bounded sibling edits `a` at t=1 BEFORE lookup settles at t=10; bounded settles at t=20 -> NO rework.
    let store = emptyTrackerStore;
    [, store] = startRunInStore(
      store,
      {
        id: 'b_early',
        parentSession: 'ses_p',
        transport: 'native',
        agent: 'general',
        parentModel: 'p',
        chosenModel: 'b',
        chosenTier: 'bounded',
        decisionSource: 'parent',
        prompt: 'bounded work on alpha',
      },
      0,
    );
    store = trackChildSessionInStore(store, { childSession: 'ses_b_early', parentSession: 'ses_p' });
    store = bindChildSessionInStore(store, { id: 'b_early', childSession: 'ses_b_early' });
    [, store] = recordChildEventInStore(
      store,
      { type: 'session.step.ended', childSession: 'ses_b_early', files: ['src/a.ts'] },
      1,
    );

    [, store] = startRunInStore(
      store,
      {
        id: 'l_mid',
        parentSession: 'ses_p',
        transport: 'native',
        agent: 'explore',
        parentModel: 'p',
        chosenModel: 'l',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'lookup edit on alpha',
      },
      5,
    );
    store = trackChildSessionInStore(store, { childSession: 'ses_l_mid', parentSession: 'ses_p' });
    store = bindChildSessionInStore(store, { id: 'l_mid', childSession: 'ses_l_mid' });
    [, store] = recordChildEventInStore(
      store,
      { type: 'session.step.ended', childSession: 'ses_l_mid', files: ['./src/sub/../a.ts'] },
      8,
    );
    [, store] = settleRunInStore(store, { id: 'l_mid', status: 'completed', childSession: 'ses_l_mid' }, 10);

    const [earlySettleWrites, afterEarly] = settleRunInStore(
      store,
      { id: 'b_early', status: 'completed', childSession: 'ses_b_early' },
      20,
    );
    expect(earlySettleWrites.map((w) => w._tag)).toEqual(['Settle']);

    // 2. Bounded edits `a` at t=13 (within 120s of l_mid settledAt=10), defers async, another run starts at t=120_012
    //    (must NOT falsely trigger MarkRetried), then bounded settles at t=120_015 -> DOES trigger MarkRework!
    let lateStore = afterEarly;
    [, lateStore] = startRunInStore(
      lateStore,
      {
        id: 'b_late',
        parentSession: 'ses_p',
        transport: 'native',
        agent: 'general',
        parentModel: 'p',
        chosenModel: 'b',
        chosenTier: 'bounded',
        decisionSource: 'parent',
        prompt: 'follow up fix',
      },
      11,
    );
    lateStore = trackChildSessionInStore(lateStore, { childSession: 'ses_b_late', parentSession: 'ses_p' });
    lateStore = bindChildSessionInStore(lateStore, { id: 'b_late', childSession: 'ses_b_late' });
    [, lateStore] = recordChildEventInStore(
      lateStore,
      { type: 'session.step.ended', childSession: 'ses_b_late', files: [String.raw`src\a.ts`] },
      13,
    );
    [, lateStore] = settleRunInStore(
      lateStore,
      { id: 'b_late', status: 'completed', childSession: 'ses_b_late', childRunning: true },
      14,
    );

    const [unrelatedStartWrites, afterUnrelated] = startRunInStore(
      lateStore,
      {
        id: 'l_expired_retry',
        parentSession: 'ses_p',
        transport: 'native',
        agent: 'explore',
        parentModel: 'p',
        chosenModel: 'l',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'lookup edit on alpha',
      },
      120_012,
    );
    expect(unrelatedStartWrites.map((w) => w._tag)).toEqual(['Insert']);

    const [lateSettleWrites] = recordChildEventInStore(
      afterUnrelated,
      { type: 'session.execution.succeeded', childSession: 'ses_b_late' },
      120_015,
    );
    expect(lateSettleWrites.map((w) => w._tag)).toEqual(['MarkRework', 'Settle']);

    // 3. Edit AFTER 120s window (t=120_025 vs settledAt=10 and 20) does NOT trigger rework.
    const expiredStore = afterEarly;
    const [expiredParentWrites] = recordParentStepFilesInStore(
      expiredStore,
      { parentSession: 'ses_p', files: ['src/a.ts'] },
      120_025,
    );
    expect(expiredParentWrites).toEqual([]);

    // Normalized empty/dot paths are ignored cleanly.
    const [dotParentWrites] = recordParentStepFilesInStore(
      expiredStore,
      { parentSession: 'ses_p', files: ['  ', '.', './'] },
      25,
    );
    expect(dotParentWrites).toEqual([]);

    // Trailing whitespace in real filenames is preserved (distinct from trimmed filename).
    const [spaceParentWrites] = recordParentStepFilesInStore(
      expiredStore,
      { parentSession: 'ses_p', files: ['src/a.ts '] },
      25,
    );
    expect(spaceParentWrites).toEqual([]);

    // Parent editing normalized alias path within window triggers rework for both recent subagents that touched src/a.ts.
    const [normParentWrites] = recordParentStepFilesInStore(
      expiredStore,
      { parentSession: 'ses_p', files: ['./src/nested/../a.ts'] },
      25,
    );
    expect(normParentWrites.map((w) => w._tag)).toEqual(['MarkRework', 'MarkRework']);

    // 4. Prototype property names (`toString`, `__proto__`) and alias deduplication in one step.
    let protoStore = emptyTrackerStore;
    [, protoStore] = startRunInStore(
      protoStore,
      {
        id: 'proto_run',
        parentSession: 'ses_proto',
        transport: 'native',
        agent: 'general',
        parentModel: 'p',
        chosenModel: 'c',
        chosenTier: 'bounded',
        decisionSource: 'parent',
        prompt: 'edit special filenames',
      },
      100,
    );
    protoStore = trackChildSessionInStore(protoStore, { childSession: 'ses_c_proto', parentSession: 'ses_proto' });
    protoStore = bindChildSessionInStore(protoStore, { id: 'proto_run', childSession: 'ses_c_proto' });
    for (let step = 0; step < 4; step += 1) {
      [, protoStore] = recordChildEventInStore(
        protoStore,
        {
          type: 'session.step.ended',
          childSession: 'ses_c_proto',
          files: ['toString', './toString', '__proto__', ' '],
        },
        200 + step * 10,
      );
    }
    const [[protoSettle]] = settleRunInStore(
      protoStore,
      { id: 'proto_run', status: 'completed', childSession: 'ses_c_proto' },
      300,
    );
    expect(protoSettle?._tag === 'Settle' && protoSettle.settled.outcome).toBe('thrash');

    // 5. Event `created` timestamp controls rework (NOT local processing time):
    //    lookup settles at t=10; parent edit created at t=9 (processed at t=11) -> NO rework;
    //    parent edit created at t=120_009 (processed at t=120_011) -> MARKS rework!
    let tsStore = emptyTrackerStore;
    [, tsStore] = startRunInStore(
      tsStore,
      {
        id: 'ts_lookup',
        parentSession: 'ses_ts',
        transport: 'native',
        agent: 'explore',
        parentModel: 'p',
        chosenModel: 'l',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'lookup edit with host timestamps',
      },
      0,
    );
    tsStore = trackChildSessionInStore(tsStore, { childSession: 'ses_ts_l', parentSession: 'ses_ts' });
    tsStore = bindChildSessionInStore(tsStore, { id: 'ts_lookup', childSession: 'ses_ts_l' });
    [, tsStore] = recordChildEventInStore(
      tsStore,
      { type: 'session.step.ended', childSession: 'ses_ts_l', files: ['src/ts.ts'], at: 8 },
      9,
    );
    [, tsStore] = recordChildEventInStore(
      tsStore,
      { type: 'session.execution.succeeded', childSession: 'ses_ts_l', at: 10 },
      10,
    );
    [, tsStore] = settleRunInStore(tsStore, { id: 'ts_lookup', status: 'completed', childSession: 'ses_ts_l' }, 10);

    const [earlyCreatedWrites] = recordParentStepFilesInStore(
      tsStore,
      { parentSession: 'ses_ts', files: ['src/ts.ts'], at: 9 },
      11,
    );
    expect(earlyCreatedWrites).toEqual([]);

    const [lateProcessedWrites] = recordParentStepFilesInStore(
      tsStore,
      { parentSession: 'ses_ts', files: ['src/ts.ts'], at: 120_009 },
      120_011,
    );
    expect(lateProcessedWrites).toEqual([TelemetryWrite.MarkRework({ id: 'ts_lookup', updatedAt: 120_011 })]);

    // 6. Out-of-order finalization: lookup succeeds at t=3, bounded edits same file at t=4 and settles at t=5,
    //    then lookup's execute.after arrives at t=6 -> lookup settles directly as 'rework'!
    let oooStore = emptyTrackerStore;
    [, oooStore] = startRunInStore(
      oooStore,
      {
        id: 'ooo_lookup',
        parentSession: 'ses_ooo',
        transport: 'native',
        agent: 'explore',
        parentModel: 'p',
        chosenModel: 'l',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'first lookup edit',
      },
      0,
    );
    oooStore = trackChildSessionInStore(oooStore, { childSession: 'ses_ooo_l', parentSession: 'ses_ooo' });
    oooStore = bindChildSessionInStore(oooStore, { id: 'ooo_lookup', childSession: 'ses_ooo_l' });
    [, oooStore] = recordChildEventInStore(
      oooStore,
      { type: 'session.step.ended', childSession: 'ses_ooo_l', files: ['src/ooo.ts'], at: 2 },
      2,
    );
    [, oooStore] = recordChildEventInStore(
      oooStore,
      { type: 'session.execution.succeeded', childSession: 'ses_ooo_l', at: 3 },
      3,
    );

    [, oooStore] = startRunInStore(
      oooStore,
      {
        id: 'ooo_bounded',
        parentSession: 'ses_ooo',
        transport: 'native',
        agent: 'general',
        parentModel: 'p',
        chosenModel: 'b',
        chosenTier: 'bounded',
        decisionSource: 'parent',
        prompt: 'bounded follow up edit',
      },
      3,
    );
    oooStore = trackChildSessionInStore(oooStore, { childSession: 'ses_ooo_b', parentSession: 'ses_ooo' });
    oooStore = bindChildSessionInStore(oooStore, { id: 'ooo_bounded', childSession: 'ses_ooo_b' });
    [, oooStore] = recordChildEventInStore(
      oooStore,
      { type: 'session.step.ended', childSession: 'ses_ooo_b', files: ['src/ooo.ts'], at: 4 },
      4,
    );
    [, oooStore] = settleRunInStore(oooStore, { id: 'ooo_bounded', status: 'completed', childSession: 'ses_ooo_b' }, 5);

    const [[oooLookupSettle]] = settleRunInStore(
      oooStore,
      { id: 'ooo_lookup', status: 'completed', childSession: 'ses_ooo_l' },
      6,
    );
    expect(oooLookupSettle?._tag === 'Settle' && oooLookupSettle.settled.outcome).toBe('rework');
    expect(oooLookupSettle?._tag === 'Settle' && oooLookupSettle.settled.settledAt).toBe(6);

    // 7. Long-running higher-tier task retains qualifying edits while lower-tier runs remain active:
    //    lookup succeeds at 10, bounded edits at 23 and finalizes at 120_024, then lookup finalizes at 120_025 -> 'rework'!
    let longStore = emptyTrackerStore;
    [, longStore] = startRunInStore(
      longStore,
      {
        id: 'long_lookup',
        parentSession: 'ses_long',
        transport: 'native',
        agent: 'explore',
        parentModel: 'p',
        chosenModel: 'l',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'first lookup edit',
      },
      0,
    );
    longStore = trackChildSessionInStore(longStore, { childSession: 'ses_long_l', parentSession: 'ses_long' });
    longStore = bindChildSessionInStore(longStore, { id: 'long_lookup', childSession: 'ses_long_l' });
    [, longStore] = recordChildEventInStore(
      longStore,
      { type: 'session.step.ended', childSession: 'ses_long_l', files: ['src/long.ts'], at: 8 },
      8,
    );
    [, longStore] = recordChildEventInStore(
      longStore,
      { type: 'session.execution.succeeded', childSession: 'ses_long_l', at: 10 },
      10,
    );
    // Also add an unbound pending lookup run + a same-tier bounded run to exercise retainRecentEdit filters.
    [, longStore] = startRunInStore(
      longStore,
      {
        id: 'long_pending',
        parentSession: 'ses_long',
        transport: 'native',
        agent: 'explore',
        parentModel: 'p',
        chosenModel: 'l',
        chosenTier: 'lookup',
        decisionSource: 'parent',
        prompt: 'unrelated pending run',
      },
      5,
    );
    [, longStore] = startRunInStore(
      longStore,
      {
        id: 'long_bounded_peer',
        parentSession: 'ses_long',
        transport: 'native',
        agent: 'general',
        parentModel: 'p',
        chosenModel: 'b',
        chosenTier: 'bounded',
        decisionSource: 'parent',
        prompt: 'peer bounded run',
      },
      11,
    );
    [, longStore] = startRunInStore(
      longStore,
      {
        id: 'long_bounded',
        parentSession: 'ses_long',
        transport: 'native',
        agent: 'general',
        parentModel: 'p',
        chosenModel: 'b',
        chosenTier: 'bounded',
        decisionSource: 'parent',
        prompt: 'long running bounded edit',
      },
      12,
    );
    longStore = trackChildSessionInStore(longStore, { childSession: 'ses_long_b', parentSession: 'ses_long' });
    longStore = bindChildSessionInStore(longStore, { id: 'long_bounded', childSession: 'ses_long_b' });
    [, longStore] = recordChildEventInStore(
      longStore,
      { type: 'session.step.ended', childSession: 'ses_long_b', files: ['src/long.ts'], at: 23 },
      23,
    );
    [, longStore] = settleRunInStore(
      longStore,
      { id: 'long_bounded', status: 'completed', childSession: 'ses_long_b' },
      120_024,
    );
    // Finalize pending run so only bound `long_lookup` keeps the edit alive, then finalize `long_lookup`.
    [, longStore] = settleRunInStore(
      longStore,
      { id: 'long_pending', status: 'completed', childSession: undefined },
      120_024,
    );
    const [[longLookupSettle]] = settleRunInStore(
      longStore,
      { id: 'long_lookup', status: 'completed', childSession: 'ses_long_l' },
      120_025,
    );
    expect(longLookupSettle?._tag === 'Settle' && longLookupSettle.settled.outcome).toBe('rework');
    expect(longLookupSettle?._tag === 'Settle' && longLookupSettle.settled.settledAt).toBe(120_025);
  });
});

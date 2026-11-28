import { Database } from 'bun:sqlite';
import { describe, expect, test } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';

import { Effect, Exit, Layer, Queue, Scope, Stream } from 'effect';
import { SqlClient } from 'effect/sql';

import { defaultTelemetryDbPath, makeTelemetryLayer, makeTelemetryRepo } from '../src/telemetry/db';
import {
  applyChildEventInStore,
  attachChildSessionInStore,
  classifyOutcome,
  emptyTrackerStore,
  hashPrompt,
  makeTelemetryTracker,
  promptsOverlap,
  settleRunInStore,
  startRunInStore,
  tokenizePrompt,
} from '../src/telemetry/tracker';
import { opus, setupPlugin, sonnet } from './plugin-fixture';

type RunRow = {
  id: string;
  created_at: number;
  parent_session: string;
  child_session: string | null;
  transport: string;
  agent: string | null;
  parent_model: string;
  chosen_model: string;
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
};

type SubagentTaskInput = {
  agent: string;
  prompt: string;
  model?: string;
};

const listFilesTask = (): SubagentTaskInput => ({
  agent: 'explore',
  prompt: 'list files',
});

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
        });

        yield* repo.markRetried({ id: 'run_1' });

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
        chosen_model: 'claude-agent/opus#low',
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
      },
    ]);
  });
});

describe('telemetry tracker reducer', () => {
  test('classifies outcomes by status, retry, and thrash thresholds', () => {
    expect(
      classifyOutcome({ status: 'error', chosenTier: 'lookup', childSteps: 0, toolErrors: 0, parentRetried: false }),
    ).toBe('error');
    expect(
      classifyOutcome({
        status: 'interrupted',
        chosenTier: 'lookup',
        childSteps: 2,
        toolErrors: 0,
        parentRetried: false,
      }),
    ).toBe('interrupted');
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

    const s2 = attachChildSessionInStore(s1, {
      childSession: 'ses_child_1',
      parentSession: 'ses_root',
      agent: 'explore',
    });
    let s3 = applyChildEventInStore(s2, { type: 'session.step.ended', childSession: 'ses_child_1' });
    s3 = applyChildEventInStore(s3, { type: 'session.step.ended', childSession: 'ses_child_1' });
    s3 = applyChildEventInStore(s3, { type: 'session.tool.failed', childSession: 'ses_child_1' });

    const [settleWrite, s4] = settleRunInStore(
      s3,
      { id: 'call_1', status: 'completed', childSession: undefined },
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

      // 2. Parent retries overlapping prompt with parent model -> marks call_thrash as retried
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

      await fixture.close();

      const rows = readRuns(dbPath);
      expect(rows).toHaveLength(2);

      const first = rows.find((row) => row.id === 'call_thrash');
      expect(first).toMatchObject({
        parent_session: 'ses_root',
        child_session: 'ses_child_1',
        transport: 'native',
        agent: 'explore',
        parent_model: 'claude-agent/opus#high',
        chosen_model: 'claude-agent/opus#low',
        chosen_tier: 'focused',
        decision_source: 'evaluator',
        status: 'completed',
        child_steps: 2,
        tool_errors: 3,
        parent_retried: 1,
        outcome: 'retried',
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
});

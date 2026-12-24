import { Database } from 'bun:sqlite';
import { describe, expect, test } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { Effect } from 'effect';

import { runTelemetryCli } from '../../src/cli';
import {
  computeStats,
  formatEvalReport,
  formatStatsReport,
  readAnalyticsRuns,
  replayUtilityEval,
} from '../../src/telemetry/analytics';
import type { AnalyticsRunRow } from '../../src/telemetry/analytics';
import { makeTelemetryLayer, makeTelemetryRepo } from '../../src/telemetry/db';
import { hashPrompt } from '../../src/telemetry/tracker';

const sampleRow = (overrides: Partial<AnalyticsRunRow> = {}): AnalyticsRunRow => ({
  id: 'r1',
  createdAt: 10_000,
  parentModel: 'anthropic/claude-opus#high',
  chosenModel: 'anthropic/claude-haiku#none',
  canonicalModel: 'anthropic/claude-haiku-5-5#none',
  qualifiedModel: 'anthropic/claude-haiku#none',
  canonicalResolved: 1,
  costRatio: 0.05,
  chosenTier: 'lookup',
  agent: 'explore',
  outcome: 'ok',
  inputTokens: 1000,
  outputTokens: 100,
  reasoningTokens: 0,
  cacheReadTokens: 3000,
  cacheWriteTokens: 0,
  costUsd: 0.005,
  ttftMs: 120,
  ...overrides,
});

describe('telemetry analytics, offline eval replay, and CLI', () => {
  test('computes grouped stats with Wilson CIs, median TTFT, cache-hit ratio, and savings vs parent', () => {
    const empty = computeStats([]);
    expect(formatStatsReport(empty)).toContain('No settled subagent runs');

    const runs: ReadonlyArray<AnalyticsRunRow> = [
      sampleRow({
        id: 'p1',
        chosenModel: 'anthropic/claude-opus#high',
        chosenTier: 'parent',
        costRatio: 1,
        costUsd: 0.1,
        ttftMs: 500,
      }),
      sampleRow({ id: 'l1', ttftMs: 100, costUsd: 0.005 }),
      sampleRow({ id: 'l2', ttftMs: 200, costUsd: 0.005, outcome: 'rework' }),
      sampleRow({ id: 'l3', ttftMs: 150, costUsd: 0.005, outcome: 'provider_error' }),
      sampleRow({
        id: 'l4',
        ttftMs: null,
        costUsd: 0.01,
        costRatio: null,
        agent: null,
        inputTokens: null,
        cacheReadTokens: null,
      }),
    ];

    const report = computeStats(runs);
    expect(report.totalRuns).toBe(5);
    expect(report.evaluatedRuns).toBe(4);
    expect(report.totalCostUsd).toBeCloseTo(0.125, 6);
    expect(report.estimatedSavingsUsd).toBeGreaterThan(0.3);

    const lookupGroup = report.groups.find((g) => g.tier === 'lookup' && g.agent === 'explore');
    expect(lookupGroup).toBeDefined();
    expect(lookupGroup?.runs).toBe(3);
    expect(lookupGroup?.evaluatedRuns).toBe(2);
    expect(lookupGroup?.failures.rework).toBe(1);
    expect(lookupGroup?.failures.providerError).toBe(1);
    expect(lookupGroup?.medianTtftMs).toBe(150);
    expect(lookupGroup?.cacheHitRatio).toBe(0.75);

    const text = formatStatsReport(report);
    expect(text).toContain('Subagent Router Stats');
    expect(text).toContain('anthropic/claude-haiku#none');
    expect(text).toContain('150ms');
    expect(text).toContain('75.0%');
    expect(text).toContain('default');
  });

  test('replays settled runs chronologically through Wilson + utility policy', () => {
    expect(formatEvalReport(replayUtilityEval([]))).toContain('No evaluated downgraded runs');

    const runs: ReadonlyArray<AnalyticsRunRow> = [
      // Parent baseline (5 ok runs)
      ...Array.from({ length: 5 }, (_, i) =>
        sampleRow({
          id: `p_${i}`,
          createdAt: 1000 + i,
          chosenModel: 'anthropic/claude-opus#high',
          canonicalModel: 'anthropic/claude-opus-5-5#high',
          chosenTier: 'parent',
          costRatio: 1,
          costUsd: 0.1,
        }),
      ),
      // 3 initial failures on lookup (meets minSamples=3), then 2 more failures + 1 success + 1 excluded provider_error
      sampleRow({ id: 'f1', createdAt: 2001, outcome: 'error' }),
      sampleRow({ id: 'f2', createdAt: 2002, outcome: 'thrash' }),
      sampleRow({ id: 'f3', createdAt: 2003, outcome: 'rework' }),
      sampleRow({ id: 'pe', createdAt: 2004, outcome: 'provider_error' }),
      sampleRow({ id: 'f4', createdAt: 2005, outcome: 'error' }),
      sampleRow({ id: 'ok5', createdAt: 2006, outcome: 'ok', costRatio: null, costUsd: null }),
    ];

    const report = replayUtilityEval(runs, { costWeight: 0.25, minSamples: 3 });
    expect(report.evaluatedDowngradedRuns).toBe(5);
    expect(report.kept).toBe(3);
    expect(report.steppedUp).toBe(2);
    expect(report.avoidedFailures).toBe(1);
    expect(report.falsePositives).toBe(1);
    expect(report.projectedFailureRate).toBeLessThan(report.actualFailureRate);

    const text = formatEvalReport(report);
    expect(text).toContain('Offline Utility Replay');
    expect(text).toContain('1 avoided failures, 1 false positives');
  });

  test('reads current and legacy SQLite DBs read-only and executes stats/eval CLI subcommands', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-cli-'));
    const dbPath = join(dir, 'runs.db');
    const legacyPath = join(dir, 'legacy.db');
    const emptyPath = join(dir, 'empty.db');

    try {
      // 1. Seed a full migrated DB
      await Effect.runPromise(
        Effect.gen(function* () {
          const repo = yield* makeTelemetryRepo;
          for (let i = 1; i <= 4; i += 1) {
            yield* repo.insertRun({
              id: `cli_${i}`,
              createdAt: Date.now() - i * 1000,
              parentSession: 'ses_root',
              transport: 'native',
              agent: 'explore',
              parentModel: 'anthropic/claude-opus#high',
              chosenModel: 'anthropic/claude-haiku#none',
              canonicalModel: 'anthropic/claude-haiku-5-5#none',
              qualifiedModel: 'anthropic/claude-haiku#none',
              canonicalResolved: 1,
              costRatio: 0.05,
              chosenTier: 'lookup',
              decisionSource: 'parent',
              promptHash: hashPrompt(`prompt ${i}`),
              promptPreview: `prompt ${i}`,
              promptChars: 8,
            });
            yield* repo.settleRun({
              id: `cli_${i}`,
              childSession: null,
              status: i === 4 ? 'error' : 'completed',
              durationMs: 250,
              childSteps: 2,
              toolErrors: 0,
              parentRetried: 0,
              outcome: i === 4 ? 'error' : 'ok',
              inputTokens: 500,
              outputTokens: 50,
              reasoningTokens: 0,
              cacheReadTokens: 500,
              cacheWriteTokens: 0,
              costUsd: 0.002,
              ttftMs: 90,
              finishReason: 'stop',
              filesTouched: null,
            });
          }
        }).pipe(Effect.provide(makeTelemetryLayer(dbPath))),
      );

      // 2. Legacy pre-0004/0005 DB + empty DB without routing_runs table
      const legacyDb = new Database(legacyPath);
      legacyDb.run(`CREATE TABLE routing_runs (
        id TEXT PRIMARY KEY, created_at INTEGER NOT NULL, parent_model TEXT NOT NULL,
        chosen_model TEXT NOT NULL, chosen_tier TEXT NOT NULL, agent TEXT, outcome TEXT
      )`);
      legacyDb.run(`INSERT INTO routing_runs VALUES ('old_1', 1000, 'p', 'c', 'lookup', 'explore', 'ok')`);
      legacyDb.close();
      expect(readAnalyticsRuns(legacyPath)).toHaveLength(1);

      const emptyDb = new Database(emptyPath);
      emptyDb.close();
      expect(readAnalyticsRuns(emptyPath)).toEqual([]);

      // 3. CLI stats & eval (text + JSON + --days + help + validation errors)
      expect(runTelemetryCli(['--help'])).toContain('Usage: opencode-subagent-router');
      expect(() => runTelemetryCli(['unknown'])).toThrow('Usage:');
      const previousXdg = process.env.XDG_DATA_HOME;
      process.env.XDG_DATA_HOME = join(dir, 'isolated-xdg');
      try {
        expect(() => runTelemetryCli(['stats'])).toThrow('not found');
      } finally {
        if (previousXdg === undefined) {
          delete process.env.XDG_DATA_HOME;
        } else {
          process.env.XDG_DATA_HOME = previousXdg;
        }
      }
      expect(() => runTelemetryCli(['stats', '--db', join(dir, 'missing.db')])).toThrow('not found');
      expect(() => runTelemetryCli(['stats', '--db', dbPath, '--days', '0'])).toThrow('--days');
      expect(() => runTelemetryCli(['eval', '--db', dbPath, '--lambda=-1'])).toThrow('--lambda');
      expect(() => runTelemetryCli(['eval', '--db', dbPath, '--min-samples', '0'])).toThrow('--min-samples');

      const statsText = runTelemetryCli(['stats', '--db', dbPath, '--days', '7']);
      expect(statsText).toContain('Subagent Router Stats (4 runs, 4 evaluated)');

      expect(JSON.parse(runTelemetryCli(['stats', '--db', dbPath, '--json']))).toMatchObject({ totalRuns: 4 });

      const evalText = runTelemetryCli(['eval', '--db', dbPath, '--lambda', '0.3', '--min-samples', '2']);
      expect(evalText).toContain('Offline Utility Replay (costWeight=0.3, minSamples=2)');

      expect(JSON.parse(runTelemetryCli(['eval', '--db', dbPath, '--json']))).toMatchObject({
        evaluatedDowngradedRuns: 4,
      });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

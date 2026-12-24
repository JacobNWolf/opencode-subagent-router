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
  durationMs: 0,
  parentModel: 'anthropic/claude-opus#high',
  parentCanonicalModel: null,
  parentCanonicalResolved: 0,
  chosenModel: 'anthropic/claude-haiku#none',
  canonicalModel: 'anthropic/claude-haiku-5-5#none',
  qualifiedModel: 'anthropic/claude-haiku#none',
  canonicalResolved: 1,
  costRatio: 0.05,
  chosenTier: 'lookup',
  agent: 'explore',
  outcome: 'ok',
  settledAt: null,
  outcomeUpdatedAt: null,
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

  test('replay respects settlement times, canonical/legacy identity parity, history caps, and observed costs', () => {
    // 1. Temporal settlement ordering (including out-of-order settlement): 5 failing runs start at t=0 and finish at t=60_000;
    //    6th starts at t=100 (finishes at t=150), 7th starts at t=200 (sees only 6th -> kept), 8th starts at t=60_005 (escalates!).
    const temporalRuns: ReadonlyArray<AnalyticsRunRow> = [
      ...Array.from({ length: 5 }, (_, i) =>
        sampleRow({ id: `slow_${i}`, createdAt: i, durationMs: 60_000, outcome: 'error' }),
      ),
      sampleRow({ id: 'mid_overlap', createdAt: 100, durationMs: 50, outcome: 'ok' }),
      sampleRow({ id: 'mid_after_ok', createdAt: 200, durationMs: 50, outcome: 'ok' }),
      sampleRow({ id: 'after_settle', createdAt: 60_005, durationMs: 50, outcome: 'error' }),
    ];
    const temporalReport = replayUtilityEval(temporalRuns, { minSamples: 5 });
    expect(temporalReport.kept).toBe(7);
    expect(temporalReport.steppedUp).toBe(1);
    expect(temporalReport.avoidedFailures).toBe(1);

    // 2. Identity parity (legacy + unresolved + canonical aliases, ignoring unrelated models) and history cap (maxHistory):
    const identityRuns: ReadonlyArray<AnalyticsRunRow> = [
      // Parent canonical alias: resolved parent under prov-a/p shares canonical lab/p
      sampleRow({
        id: 'pa_1',
        createdAt: 100,
        chosenTier: 'parent',
        parentModel: 'prov-a/p',
        chosenModel: 'prov-a/p',
        canonicalModel: 'lab/p',
        qualifiedModel: 'prov-a/p',
        canonicalResolved: 1,
        costUsd: 1,
        costRatio: 1,
        outcome: 'ok',
      }),
      // Unrelated model in history must not match prov/c
      sampleRow({
        id: 'other_1',
        createdAt: 150,
        parentModel: 'prov-a/p',
        chosenModel: 'other/m',
        canonicalModel: 'other/m',
        qualifiedModel: 'other/m',
        canonicalResolved: 1,
        outcome: 'ok',
      }),
      // 3 legacy rows + 2 unresolved rows on prov/c fail, followed by resolved lab/c with qualified prov/c -> escalates!
      ...Array.from({ length: 3 }, (_, i) =>
        sampleRow({
          id: `leg_${i}`,
          createdAt: 200 + i,
          parentModel: 'prov-a/p',
          chosenModel: 'prov/c',
          canonicalModel: null,
          qualifiedModel: null,
          canonicalResolved: 0,
          outcome: 'error',
        }),
      ),
      ...Array.from({ length: 2 }, (_, i) =>
        sampleRow({
          id: `unres_${i}`,
          createdAt: 300 + i,
          parentModel: 'prov-a/p',
          chosenModel: 'prov/c',
          canonicalModel: 'prov/c',
          qualifiedModel: 'prov/c',
          canonicalResolved: 0,
          outcome: 'error',
        }),
      ),
      sampleRow({
        id: 'resolved_next',
        createdAt: 400,
        parentModel: 'prov-a/p',
        chosenModel: 'prov/c',
        canonicalModel: 'lab/c',
        qualifiedModel: 'prov/c',
        canonicalResolved: 1,
        outcome: 'error',
      }),
    ];
    const idReport = replayUtilityEval(identityRuns, { minSamples: 5 });
    expect(idReport.steppedUp).toBe(1);

    // History cap: 10 old failures followed by 10 recent successes with maxHistory=10 recovers once old failures age out!
    const capRuns: ReadonlyArray<AnalyticsRunRow> = [
      ...Array.from({ length: 10 }, (_, i) => sampleRow({ id: `old_f_${i}`, createdAt: 1000 + i, outcome: 'error' })),
      ...Array.from({ length: 10 }, (_, i) => sampleRow({ id: `new_ok_${i}`, createdAt: 2000 + i, outcome: 'ok' })),
      sampleRow({ id: 'after_window', createdAt: 3000, outcome: 'ok' }),
    ];
    const capReport = replayUtilityEval(capRuns, { minSamples: 5, maxHistory: 10 });
    const uncappedReport = replayUtilityEval(capRuns, { minSamples: 5, maxHistory: 100 });
    expect(capReport.steppedUp).toBe(11);
    expect(capReport.steppedUp).toBeLessThan(uncappedReport.steppedUp);

    // 3. Observed cost accounting matches utility decision (candidate $2 vs parent $1 overrides static ratio 0.1).
    const costRuns: ReadonlyArray<AnalyticsRunRow> = [
      sampleRow({
        id: 'cost_p',
        createdAt: 10,
        chosenTier: 'parent',
        chosenModel: 'anthropic/claude-opus#high',
        canonicalModel: 'anthropic/claude-opus-5-5#high',
        qualifiedModel: 'anthropic/claude-opus#high',
        costUsd: 1,
        costRatio: 1,
      }),
      ...Array.from({ length: 6 }, (_, i) =>
        sampleRow({ id: `cost_c_${i}`, createdAt: 100 + i, costUsd: 2, costRatio: 0.1, outcome: 'ok' }),
      ),
    ];
    const costReport = replayUtilityEval(costRuns, { minSamples: 5 });
    expect(costReport.actualCostUnits).toBe(12);
    expect(costReport.steppedUp).toBe(1);
    expect(costReport.projectedCostUnits).toBe(11);

    // 4. Retroactive outcome transitions (rework/retried/abandoned->interrupted) only take effect strictly AFTER outcomeUpdatedAt,
    //    so the triggering retry run at t=500 does not see its own retry transition, while t=501 escalates.
    const retroRuns: ReadonlyArray<AnalyticsRunRow> = [
      ...Array.from({ length: 5 }, (_, i) =>
        sampleRow({
          id: `retro_${i}`,
          createdAt: i,
          durationMs: 100,
          outcome: i === 0 ? 'interrupted' : i % 2 === 0 ? 'rework' : 'retried',
          outcomeUpdatedAt: 500,
        }),
      ),
      sampleRow({ id: 'retro_mid_kept', createdAt: 200, durationMs: 10, outcome: 'ok' }),
      sampleRow({ id: 'retro_same_ts_kept', createdAt: 500, durationMs: 10, outcome: 'ok' }),
      sampleRow({ id: 'retro_after_escalated', createdAt: 501, durationMs: 10, outcome: 'error' }),
    ];
    const retroReport = replayUtilityEval(retroRuns, { minSamples: 5 });
    expect(retroReport.kept).toBe(7);
    expect(retroReport.steppedUp).toBe(1);
    expect(retroReport.avoidedFailures).toBe(1);

    // 5. Parent-tier runs count toward candidate history when the same model+agent is later used as a downgrade.
    const parentAsCandidateRuns: ReadonlyArray<AnalyticsRunRow> = [
      ...Array.from({ length: 5 }, (_, i) =>
        sampleRow({
          id: `psmall_${i}`,
          createdAt: 100 + i,
          chosenTier: 'parent',
          parentModel: 'p/small',
          chosenModel: 'p/small',
          canonicalModel: 'p/small',
          qualifiedModel: 'p/small',
          canonicalResolved: 0,
          agent: 'explore',
          outcome: 'error',
        }),
      ),
      sampleRow({
        id: 'downgrade_psmall',
        createdAt: 200,
        chosenTier: 'lookup',
        parentModel: 'p/large',
        chosenModel: 'p/small',
        canonicalModel: 'p/small',
        qualifiedModel: 'p/small',
        canonicalResolved: 0,
        agent: 'explore',
        outcome: 'error',
      }),
    ];
    const pacReport = replayUtilityEval(parentAsCandidateRuns, { minSamples: 5 });
    expect(pacReport.steppedUp).toBe(1);

    // 6. Parent canonical aliases match across providers (direct OpenAI parent runs matched by OpenRouter parent alias).
    const aliasParentRuns: ReadonlyArray<AnalyticsRunRow> = [
      ...Array.from({ length: 5 }, (_, i) =>
        sampleRow({
          id: `openai_p_${i}`,
          createdAt: 10 + i,
          chosenTier: 'parent',
          parentModel: 'openai/gpt-6-sol#high',
          parentCanonicalModel: 'openai/gpt-6-sol#high',
          parentCanonicalResolved: 1,
          chosenModel: 'openai/gpt-6-sol#high',
          canonicalModel: 'openai/gpt-6-sol#high',
          qualifiedModel: 'openai/gpt-6-sol#high',
          canonicalResolved: 1,
          costUsd: 1,
          costRatio: 1,
        }),
      ),
      ...Array.from({ length: 6 }, (_, i) =>
        sampleRow({
          id: `or_c_${i}`,
          createdAt: 100 + i,
          parentModel: 'openrouter/openai/gpt-6-sol#high',
          parentCanonicalModel: 'openai/gpt-6-sol#high',
          parentCanonicalResolved: 1,
          costUsd: 2,
          costRatio: 0.1,
          outcome: 'ok',
        }),
      ),
    ];
    const aliasReport = replayUtilityEval(aliasParentRuns, { minSamples: 5 });
    expect(aliasReport.actualCostUnits).toBe(12);
    expect(aliasReport.steppedUp).toBe(1);
    expect(aliasReport.projectedCostUnits).toBe(11);

    // 7. Pre-transition abandoned rows (future interrupted) do not consume maxHistory capacity.
    const abandonedCapRuns: ReadonlyArray<AnalyticsRunRow> = [
      ...Array.from({ length: 5 }, (_, i) => sampleRow({ id: `ab_f_${i}`, createdAt: 10 + i, outcome: 'error' })),
      sampleRow({ id: 'ab_future_int', createdAt: 50, durationMs: 10, outcome: 'interrupted', outcomeUpdatedAt: 9999 }),
      sampleRow({ id: 'ab_next', createdAt: 100, outcome: 'error' }),
    ];
    const abandonedCapReport = replayUtilityEval(abandonedCapRuns, { minSamples: 5, maxHistory: 5 });
    expect(abandonedCapReport.steppedUp).toBe(2); // ab_future_int (at 50) + ab_next (at 100) both see all 5 failures!

    // 8. Same-millisecond settlement + retry (settledAt === outcomeUpdatedAt === 20): triggering run at t=20 sees 'ok', t=21 escalates.
    const sameMsRetryRuns: ReadonlyArray<AnalyticsRunRow> = [
      ...Array.from({ length: 5 }, (_, i) =>
        sampleRow({
          id: `same_ms_${i}`,
          createdAt: i,
          durationMs: 20 - i,
          settledAt: 20,
          outcome: 'retried',
          outcomeUpdatedAt: 20,
        }),
      ),
      sampleRow({ id: 'same_ms_trigger', createdAt: 20, settledAt: 25, outcome: 'ok' }),
      sampleRow({ id: 'same_ms_after', createdAt: 21, settledAt: 26, outcome: 'error' }),
    ];
    const sameMsReport = replayUtilityEval(sameMsRetryRuns, { minSamples: 5 });
    expect(sameMsReport.kept).toBe(6);
    expect(sameMsReport.steppedUp).toBe(1);
    expect(sameMsReport.avoidedFailures).toBe(1);

    // 9. Direct rework finalized late (terminal at t=10, settledAt=25, outcomeUpdatedAt=null): unavailable at t=20, visible at t=25.
    const delayedDirectRuns: ReadonlyArray<AnalyticsRunRow> = [
      ...Array.from({ length: 4 }, (_, i) =>
        sampleRow({ id: `dd_f_${i}`, createdAt: i, settledAt: 5, outcome: 'error' }),
      ),
      sampleRow({ id: 'dd_direct_rework', createdAt: 5, durationMs: 5, settledAt: 25, outcome: 'rework' }),
      sampleRow({ id: 'dd_before_final', createdAt: 20, settledAt: 22, outcome: 'ok' }),
      sampleRow({ id: 'dd_after_final', createdAt: 25, settledAt: 30, outcome: 'error' }),
    ];
    const delayedDirectReport = replayUtilityEval(delayedDirectRuns, { minSamples: 5 });
    expect(delayedDirectReport.kept).toBe(6); // dd_before_final sees only 4 failures (< minSamples=5) -> kept!
    expect(delayedDirectReport.steppedUp).toBe(1); // dd_after_final sees 4 errors + 1 rework + 1 ok (5/6 fail) -> escalated!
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
      expect(() => runTelemetryCli(['stats', '--db', dbPath, '--days='])).toThrow('--days');
      expect(() => runTelemetryCli(['stats', '--db', dbPath, '--days=abc'])).toThrow('--days');
      expect(() => runTelemetryCli(['eval', '--db', dbPath, '--lambda=-1'])).toThrow('--lambda');
      expect(() => runTelemetryCli(['eval', '--db', dbPath, '--lambda=3'])).toThrow('--lambda');
      expect(() => runTelemetryCli(['eval', '--db', dbPath, '--lambda='])).toThrow('--lambda');
      expect(() => runTelemetryCli(['eval', '--db', dbPath, '--min-samples', '0'])).toThrow('--min-samples');
      expect(() => runTelemetryCli(['eval', '--db', dbPath, '--min-samples=0.4'])).toThrow('--min-samples');
      expect(() => runTelemetryCli(['eval', '--db', dbPath, '--min-samples=1.5'])).toThrow('--min-samples');

      const statsText = runTelemetryCli(['stats', '--db', dbPath, '--days', '7']);
      expect(statsText).toContain('Subagent Router Stats (4 runs, 4 evaluated)');

      expect(JSON.parse(runTelemetryCli(['stats', '--db', dbPath, '--json']))).toMatchObject({ totalRuns: 4 });

      const evalText = runTelemetryCli(['eval', '--db', dbPath, '--lambda', '0.3', '--min-samples', '2']);
      expect(evalText).toContain(
        'Offline Utility Replay (costWeight=0.3, minSamples=2; aggregate outcomes only, vector-neighbor routing not replayed)',
      );

      expect(JSON.parse(runTelemetryCli(['eval', '--db', dbPath, '--json']))).toMatchObject({
        evaluatedDowngradedRuns: 4,
      });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

import { Database } from 'bun:sqlite';

import { countBy, groupBy, mean, meanBy, median, orderBy, round, sum, sumBy } from 'es-toolkit';

import { DEFAULT_COST_WEIGHT } from '../runtime';
import type { ChosenTier, Outcome } from './db';
import {
  DEFAULT_AGGREGATE_MIN_SAMPLES,
  DEFAULT_PARENT_SUCCESS_PRIOR,
  effectiveCostRatio,
  estimateParentBaseline,
  evaluateCandidateUtility,
  isEvaluatedOutcome,
  isFailureOutcome,
  summarizeOutcomes,
  wilsonBounds,
} from './utility';
import type { OutcomeSample } from './utility';

const MS_PER_DAY = 86_400_000;

export type AnalyticsRunRow = {
  readonly id: string;
  readonly createdAt: number;
  readonly parentModel: string;
  readonly chosenModel: string;
  readonly canonicalModel: string | null;
  readonly qualifiedModel: string | null;
  readonly canonicalResolved: number;
  readonly costRatio: number | null;
  readonly chosenTier: ChosenTier;
  readonly agent: string | null;
  readonly outcome: Outcome;
  readonly inputTokens: number | null;
  readonly outputTokens: number | null;
  readonly reasoningTokens: number | null;
  readonly cacheReadTokens: number | null;
  readonly cacheWriteTokens: number | null;
  readonly costUsd: number | null;
  readonly ttftMs: number | null;
};

type SqliteColumnInfo = { readonly name: string };

/** Reads settled runs from the telemetry SQLite DB without mutating or migrating it. */
export function readAnalyticsRuns(
  dbPath: string,
  options: { readonly days?: number | undefined; readonly now?: number | undefined } = {},
): ReadonlyArray<AnalyticsRunRow> {
  const db = new Database(dbPath, { readonly: true });
  try {
    const columns = new Set(
      db
        .query<SqliteColumnInfo, []>('PRAGMA table_info(routing_runs)')
        .all()
        .map((c) => c.name),
    );
    if (columns.size === 0) {
      return [];
    }

    const col = (name: string, alias: string, fallback = 'NULL') =>
      columns.has(name) ? `${name} AS ${alias}` : `${fallback} AS ${alias}`;

    const select = [
      'id AS id',
      'created_at AS createdAt',
      'parent_model AS parentModel',
      'chosen_model AS chosenModel',
      col('canonical_model', 'canonicalModel'),
      col('qualified_model', 'qualifiedModel'),
      col('canonical_resolved', 'canonicalResolved', '0'),
      col('cost_ratio', 'costRatio'),
      'chosen_tier AS chosenTier',
      'agent AS agent',
      'outcome AS outcome',
      col('input_tokens', 'inputTokens'),
      col('output_tokens', 'outputTokens'),
      col('reasoning_tokens', 'reasoningTokens'),
      col('cache_read_tokens', 'cacheReadTokens'),
      col('cache_write_tokens', 'cacheWriteTokens'),
      col('cost_usd', 'costUsd'),
      col('ttft_ms', 'ttftMs'),
    ].join(', ');

    const cutoff =
      options.days !== undefined && Number.isFinite(options.days) && options.days > 0
        ? Math.floor((options.now ?? Date.now()) - options.days * MS_PER_DAY)
        : undefined;

    if (cutoff !== undefined) {
      return db
        .query<AnalyticsRunRow, [number]>(
          `SELECT ${select} FROM routing_runs WHERE outcome IS NOT NULL AND created_at >= ? ORDER BY created_at ASC, id ASC`,
        )
        .all(cutoff);
    }

    return db
      .query<AnalyticsRunRow, []>(
        `SELECT ${select} FROM routing_runs WHERE outcome IS NOT NULL ORDER BY created_at ASC, id ASC`,
      )
      .all();
  } finally {
    db.close();
  }
}

export type StatsGroup = {
  readonly model: string;
  readonly tier: ChosenTier;
  readonly agent: string;
  readonly runs: number;
  readonly evaluatedRuns: number;
  readonly ok: number;
  readonly failures: {
    readonly thrash: number;
    readonly rework: number;
    readonly retried: number;
    readonly error: number;
    readonly interrupted: number;
    readonly providerError: number;
  };
  readonly successRate: number;
  readonly wilsonLower: number;
  readonly wilsonUpper: number;
  readonly medianTtftMs: number | null;
  readonly cacheHitRatio: number | null;
  readonly totalCostUsd: number;
  readonly avgCostUsd: number | null;
  readonly estimatedSavingsUsd: number;
};

export type StatsReport = {
  readonly totalRuns: number;
  readonly evaluatedRuns: number;
  readonly totalCostUsd: number;
  readonly estimatedSavingsUsd: number;
  readonly groups: ReadonlyArray<StatsGroup>;
};

function estimatedParentCostUsd(run: AnalyticsRunRow, parentAvgCosts: ReadonlyMap<string, number>): number | undefined {
  if (run.costUsd !== null && run.costRatio !== null && run.costRatio > 0 && run.costRatio <= 1) {
    return run.costUsd / run.costRatio;
  }
  return parentAvgCosts.get(run.parentModel);
}

export function computeStats(runs: ReadonlyArray<AnalyticsRunRow>): StatsReport {
  const parentRunsByModel = groupBy(
    runs.filter(
      (run): run is AnalyticsRunRow & { readonly costUsd: number } =>
        run.chosenTier === 'parent' && run.costUsd !== null,
    ),
    (run) => run.parentModel,
  );
  const parentAvgCosts = new Map<string, number>();
  for (const [parentModel, parentRuns] of Object.entries(parentRunsByModel)) {
    parentAvgCosts.set(
      parentModel,
      meanBy(parentRuns, (run) => run.costUsd),
    );
  }

  const grouped = new Map<string, [AnalyticsRunRow, ...Array<AnalyticsRunRow>]>();
  for (const run of runs) {
    const key = `${run.chosenModel}\u0000${run.chosenTier}\u0000${run.agent ?? 'default'}`;
    const existing = grouped.get(key);
    if (existing) {
      existing.push(run);
    } else {
      grouped.set(key, [run]);
    }
  }

  const groups: Array<StatsGroup> = [...grouped.values()].map((entries) => {
    const [first] = entries;
    const outcomes = countBy(entries, (entry) => entry.outcome);
    const summary = summarizeOutcomes(entries.map((entry) => ({ outcome: entry.outcome, costUsd: entry.costUsd })));
    const bounds = wilsonBounds(summary.successWeight, summary.totalWeight);

    const ttfts = entries.flatMap((entry) => (entry.ttftMs !== null && entry.ttftMs >= 0 ? [entry.ttftMs] : []));
    const costs = entries.flatMap((entry) => (entry.costUsd !== null && entry.costUsd >= 0 ? [entry.costUsd] : []));
    const inputTotal = sumBy(entries, (entry) => entry.inputTokens ?? 0);
    const cacheReadTotal = sumBy(entries, (entry) => entry.cacheReadTokens ?? 0);
    const promptTokenTotal = inputTotal + cacheReadTotal;

    const savings = sumBy(entries, (entry) => {
      if (entry.chosenTier === 'parent' || entry.costUsd === null) {
        return 0;
      }
      const parentCost = estimatedParentCostUsd(entry, parentAvgCosts);
      return parentCost !== undefined && parentCost > entry.costUsd ? parentCost - entry.costUsd : 0;
    });

    return {
      model: first.chosenModel,
      tier: first.chosenTier,
      agent: first.agent ?? 'default',
      runs: entries.length,
      evaluatedRuns: summary.sampleCount,
      ok: outcomes.ok ?? 0,
      failures: {
        thrash: outcomes.thrash ?? 0,
        rework: outcomes.rework ?? 0,
        retried: outcomes.retried ?? 0,
        error: outcomes.error ?? 0,
        interrupted: outcomes.interrupted ?? 0,
        providerError: outcomes.provider_error ?? 0,
      },
      successRate: round(bounds.rate, 4),
      wilsonLower: round(bounds.lower, 4),
      wilsonUpper: round(bounds.upper, 4),
      medianTtftMs: ttfts.length > 0 ? Math.round(median(ttfts)) : null,
      cacheHitRatio: promptTokenTotal > 0 ? round(cacheReadTotal / promptTokenTotal, 4) : null,
      totalCostUsd: round(sum(costs), 6),
      avgCostUsd: costs.length > 0 ? round(mean(costs), 6) : null,
      estimatedSavingsUsd: round(savings, 6),
    };
  });

  const sorted = orderBy(groups, ['runs', 'model'], ['desc', 'asc']);

  return {
    totalRuns: runs.length,
    evaluatedRuns: sumBy(sorted, (group) => group.evaluatedRuns),
    totalCostUsd: round(
      sumBy(sorted, (group) => group.totalCostUsd),
      6,
    ),
    estimatedSavingsUsd: round(
      sumBy(sorted, (group) => group.estimatedSavingsUsd),
      6,
    ),
    groups: sorted,
  };
}

export type EvalReplayOptions = {
  readonly costWeight?: number | undefined;
  readonly minSamples?: number | undefined;
};

export type EvalReport = {
  readonly costWeight: number;
  readonly minSamples: number;
  readonly evaluatedDowngradedRuns: number;
  readonly kept: number;
  readonly steppedUp: number;
  readonly avoidedFailures: number;
  readonly falsePositives: number;
  readonly actualFailureRate: number;
  readonly projectedFailureRate: number;
  readonly actualCostUnits: number;
  readonly projectedCostUnits: number;
  readonly costDeltaRatio: number;
};

function modelHistoryKey(run: AnalyticsRunRow): string {
  const model = run.canonicalModel ?? run.chosenModel.toLowerCase();
  return `${model}\u0000${run.agent ?? ''}`;
}

/** Replays settled runs chronologically through the Wilson + retry-adjusted utility policy. */
export function replayUtilityEval(runs: ReadonlyArray<AnalyticsRunRow>, options: EvalReplayOptions = {}): EvalReport {
  const costWeight = options.costWeight ?? DEFAULT_COST_WEIGHT;
  const minSamples = options.minSamples ?? DEFAULT_AGGREGATE_MIN_SAMPLES;

  const modelHistory = new Map<string, Array<OutcomeSample>>();
  const parentHistory = new Map<string, Array<OutcomeSample>>();

  let evaluatedDowngradedRuns = 0;
  let kept = 0;
  let steppedUp = 0;
  let avoidedFailures = 0;
  let falsePositives = 0;
  let actualFailures = 0;
  let projectedFailures = 0;
  let actualCostUnits = 0;
  let projectedCostUnits = 0;

  for (const run of runs) {
    if (!isEvaluatedOutcome(run.outcome)) {
      continue;
    }

    const sample: OutcomeSample = { outcome: run.outcome, costUsd: run.costUsd };
    const parentSamples = parentHistory.get(run.parentModel) ?? [];

    if (run.chosenTier === 'parent') {
      parentSamples.push(sample);
      parentHistory.set(run.parentModel, parentSamples);
      continue;
    }

    const key = modelHistoryKey(run);
    const pastSamples = modelHistory.get(key) ?? [];
    const parentBaseline =
      parentSamples.length > 0
        ? estimateParentBaseline(parentSamples, minSamples)
        : { successProb: DEFAULT_PARENT_SUCCESS_PRIOR, avgCostUsd: undefined };

    const summary = summarizeOutcomes(pastSamples);
    const ratio = effectiveCostRatio(summary.avgCostUsd, parentBaseline.avgCostUsd, run.costRatio ?? undefined);
    const decision = evaluateCandidateUtility({
      summary,
      minSamples,
      costRatio: ratio,
      costWeight,
      parentSuccessProb: parentBaseline.successProb,
    });

    const failed = isFailureOutcome(run.outcome);
    const runCost = run.costRatio ?? ratio;
    const retryCost = failed ? runCost + 1 : runCost;

    evaluatedDowngradedRuns += 1;
    if (failed) {
      actualFailures += 1;
    }
    actualCostUnits += retryCost;

    if (decision.escalate) {
      steppedUp += 1;
      if (failed) {
        avoidedFailures += 1;
      } else {
        falsePositives += 1;
      }
      projectedFailures += 1 - parentBaseline.successProb;
      projectedCostUnits += 1;
    } else {
      kept += 1;
      if (failed) {
        projectedFailures += 1;
      }
      projectedCostUnits += retryCost;
    }

    pastSamples.push(sample);
    modelHistory.set(key, pastSamples);
  }

  const actualFailureRate = evaluatedDowngradedRuns > 0 ? actualFailures / evaluatedDowngradedRuns : 0;
  const projectedFailureRate = evaluatedDowngradedRuns > 0 ? projectedFailures / evaluatedDowngradedRuns : 0;
  const costDeltaRatio = actualCostUnits > 0 ? (projectedCostUnits - actualCostUnits) / actualCostUnits : 0;

  return {
    costWeight,
    minSamples,
    evaluatedDowngradedRuns,
    kept,
    steppedUp,
    avoidedFailures,
    falsePositives,
    actualFailureRate: round(actualFailureRate, 4),
    projectedFailureRate: round(projectedFailureRate, 4),
    actualCostUnits: round(actualCostUnits, 4),
    projectedCostUnits: round(projectedCostUnits, 4),
    costDeltaRatio: round(costDeltaRatio, 4),
  };
}

function pct(value: number): string {
  return `${round(value * 100, 1).toFixed(1)}%`;
}

export function formatStatsReport(report: StatsReport): string {
  if (report.totalRuns === 0) {
    return 'No settled subagent runs recorded yet.';
  }

  const lines = [
    `Subagent Router Stats (${report.totalRuns} runs, ${report.evaluatedRuns} evaluated)`,
    `Total cost: $${report.totalCostUsd.toFixed(4)} | Estimated savings vs parent: $${report.estimatedSavingsUsd.toFixed(4)}`,
    '',
    'Model | Tier | Agent | Runs | Success (Wilson 90% CI) | Failures (T/RW/RT/E/I/PE) | Med TTFT | Cache Hit | Cost',
    '--- | --- | --- | --- | --- | --- | --- | --- | ---',
    ...report.groups.map((group) => {
      const ci = `${pct(group.successRate)} [${pct(group.wilsonLower)}, ${pct(group.wilsonUpper)}]`;
      const f = group.failures;
      const failBreakdown = `${f.thrash}/${f.rework}/${f.retried}/${f.error}/${f.interrupted}/${f.providerError}`;
      const ttft = group.medianTtftMs === null ? '-' : `${group.medianTtftMs}ms`;
      const cache = group.cacheHitRatio === null ? '-' : pct(group.cacheHitRatio);
      return `${group.model} | ${group.tier} | ${group.agent} | ${group.runs} | ${ci} | ${failBreakdown} | ${ttft} | ${cache} | $${group.totalCostUsd.toFixed(4)}`;
    }),
  ];
  return lines.join('\n');
}

export function formatEvalReport(report: EvalReport): string {
  if (report.evaluatedDowngradedRuns === 0) {
    return 'No evaluated downgraded runs found for replay.';
  }

  const deltaSign = report.costDeltaRatio >= 0 ? '+' : '';
  return [
    `Offline Utility Replay (costWeight=${report.costWeight}, minSamples=${report.minSamples})`,
    `Evaluated downgraded runs: ${report.evaluatedDowngradedRuns} | Kept: ${report.kept} | Stepped up: ${report.steppedUp}`,
    `Stepped-up breakdown: ${report.avoidedFailures} avoided failures, ${report.falsePositives} false positives`,
    `Failure rate: ${pct(report.actualFailureRate)} -> ${pct(report.projectedFailureRate)}`,
    `Expected cost (parent units): ${report.actualCostUnits.toFixed(2)} -> ${report.projectedCostUnits.toFixed(2)} (${deltaSign}${pct(report.costDeltaRatio)})`,
  ].join('\n');
}

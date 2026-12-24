import { clamp, mean, sumBy } from 'es-toolkit';

import type { Outcome } from './db';

/** 90% one-sided Wilson z-score used for statistically confident rejection of underperforming rungs. */
export const WILSON_Z_90 = 1.28;
export const DEFAULT_PARENT_SUCCESS_PRIOR = 0.95;
export const DEFAULT_VECTOR_MIN_SAMPLES = 3;
export const DEFAULT_AGGREGATE_MIN_SAMPLES = 5;

const CONFIRMED_FAILURE_OUTCOMES: ReadonlySet<Outcome> = new Set([
  'thrash',
  'error',
  'interrupted',
  'retried',
  'rework',
]);

const EXCLUDED_OUTCOMES: ReadonlySet<Outcome> = new Set(['cancelled', 'abandoned', 'provider_error']);

export function isFailureOutcome(outcome: Outcome): boolean {
  return CONFIRMED_FAILURE_OUTCOMES.has(outcome);
}

export function isEvaluatedOutcome(outcome: Outcome): boolean {
  return !EXCLUDED_OUTCOMES.has(outcome);
}

export type WilsonBounds = {
  readonly lower: number;
  readonly upper: number;
  readonly rate: number;
};

/** Computes the Wilson score confidence interval for `successes / total` (supports weighted counts). */
export function wilsonBounds(successes: number, total: number, z = WILSON_Z_90): WilsonBounds {
  if (!Number.isFinite(total) || total <= 0) {
    return { lower: 0, upper: 1, rate: 0 };
  }

  const bounded = clamp(Number.isFinite(successes) ? successes : 0, 0, total);
  const rate = bounded / total;
  const z2 = z * z;
  const denom = 1 + z2 / total;
  const center = (rate + z2 / (2 * total)) / denom;
  const margin = (z * Math.sqrt((rate * (1 - rate) + z2 / (4 * total)) / total)) / denom;
  return {
    lower: clamp(center - margin, 0, 1),
    upper: clamp(center + margin, 0, 1),
    rate,
  };
}

export function effectiveCostRatio(
  observedModelCostUsd: number | undefined,
  observedParentCostUsd: number | undefined,
  staticCostRatio: number | undefined,
): number {
  if (
    observedModelCostUsd !== undefined &&
    observedParentCostUsd !== undefined &&
    Number.isFinite(observedModelCostUsd) &&
    Number.isFinite(observedParentCostUsd) &&
    observedModelCostUsd >= 0 &&
    observedParentCostUsd > 0
  ) {
    return clamp(observedModelCostUsd / observedParentCostUsd, 0, 2);
  }
  const fallback = staticCostRatio !== undefined && Number.isFinite(staticCostRatio) ? staticCostRatio : 1;
  return clamp(fallback, 0, 2);
}

export function expectedRetryCost(costRatio: number, successProb: number): number {
  return costRatio + (1 - clamp(successProb, 0, 1));
}

export function utilityScore(successProb: number, costRatio: number, costWeight: number): number {
  return successProb - costWeight * expectedRetryCost(costRatio, successProb);
}

export function parentUtilityScore(parentSuccessProb: number, costWeight: number): number {
  return parentSuccessProb - costWeight;
}

export type OutcomeSample = {
  readonly outcome: Outcome;
  readonly costUsd?: number | null | undefined;
  readonly weight?: number | undefined;
};

export type OutcomeSummary = {
  readonly sampleCount: number;
  readonly totalWeight: number;
  readonly successWeight: number;
  readonly avgCostUsd: number | undefined;
};

export function summarizeOutcomes(samples: ReadonlyArray<OutcomeSample>): OutcomeSummary {
  const evaluated = samples.filter((sample) => isEvaluatedOutcome(sample.outcome));
  const totalWeight = sumBy(evaluated, (sample) => sample.weight ?? 1);
  const successWeight = sumBy(evaluated, (sample) => (isFailureOutcome(sample.outcome) ? 0 : (sample.weight ?? 1)));
  const costs = evaluated.flatMap((sample) =>
    sample.costUsd !== null && sample.costUsd !== undefined && Number.isFinite(sample.costUsd) && sample.costUsd >= 0
      ? [sample.costUsd]
      : [],
  );

  return {
    sampleCount: evaluated.length,
    totalWeight,
    successWeight,
    avgCostUsd: costs.length > 0 ? mean(costs) : undefined,
  };
}

export type ParentBaseline = {
  readonly successProb: number;
  readonly avgCostUsd: number | undefined;
};

export function estimateParentBaseline(
  samples: ReadonlyArray<OutcomeSample>,
  minSamples = DEFAULT_AGGREGATE_MIN_SAMPLES,
): ParentBaseline {
  const summary = summarizeOutcomes(samples);
  const successProb =
    summary.sampleCount >= minSamples && summary.totalWeight > 0
      ? Math.min(DEFAULT_PARENT_SUCCESS_PRIOR, summary.successWeight / summary.totalWeight)
      : DEFAULT_PARENT_SUCCESS_PRIOR;

  return {
    successProb,
    avgCostUsd: summary.avgCostUsd,
  };
}

export type UtilityDecision = {
  readonly escalate: boolean;
  readonly coldStart: boolean;
  readonly samples: number;
  readonly successRate: number;
  readonly failureRate: number;
  readonly wilsonLower: number;
  readonly wilsonUpper: number;
  readonly effectiveCostRatio: number;
  readonly utility: number;
  readonly parentUtility: number;
};

/**
 * Evaluates a candidate rung against the parent using UCB retry-adjusted utility.
 * Escalates only when even the candidate's optimistic Wilson upper bound loses to the parent,
 * preventing single fluke failures from over-escalating cheap rungs while catching real degradation.
 */
export function evaluateCandidateUtility(input: {
  readonly summary: OutcomeSummary;
  readonly minSamples: number;
  readonly costRatio: number;
  readonly costWeight: number;
  readonly parentSuccessProb?: number | undefined;
  readonly z?: number | undefined;
}): UtilityDecision {
  const parentSuccess = input.parentSuccessProb ?? DEFAULT_PARENT_SUCCESS_PRIOR;
  const uParent = parentUtilityScore(parentSuccess, input.costWeight);

  if (input.summary.sampleCount < input.minSamples || input.summary.totalWeight <= 0) {
    return {
      escalate: false,
      coldStart: true,
      samples: input.summary.sampleCount,
      successRate: 1,
      failureRate: 0,
      wilsonLower: 0,
      wilsonUpper: 1,
      effectiveCostRatio: input.costRatio,
      utility: uParent,
      parentUtility: uParent,
    };
  }

  const bounds = wilsonBounds(input.summary.successWeight, input.summary.totalWeight, input.z);
  const uCandidate = utilityScore(bounds.upper, input.costRatio, input.costWeight);

  return {
    escalate: uCandidate < uParent,
    coldStart: false,
    samples: input.summary.sampleCount,
    successRate: bounds.rate,
    failureRate: 1 - bounds.rate,
    wilsonLower: bounds.lower,
    wilsonUpper: bounds.upper,
    effectiveCostRatio: input.costRatio,
    utility: uCandidate,
    parentUtility: uParent,
  };
}

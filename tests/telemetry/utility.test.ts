import { describe, expect, test } from 'bun:test';

import {
  DEFAULT_PARENT_SUCCESS_PRIOR,
  effectiveCostRatio,
  estimateParentBaseline,
  evaluateCandidateUtility,
  expectedRetryCost,
  isEvaluatedOutcome,
  isFailureOutcome,
  parentUtilityScore,
  summarizeOutcomes,
  utilityScore,
  wilsonBounds,
} from '../../src/telemetry/utility';

describe('Wilson bounds and retry-adjusted utility', () => {
  test('classifies failure and evaluated outcomes accurately', () => {
    expect(isFailureOutcome('thrash')).toBeTrue();
    expect(isFailureOutcome('rework')).toBeTrue();
    expect(isFailureOutcome('retried')).toBeTrue();
    expect(isFailureOutcome('error')).toBeTrue();
    expect(isFailureOutcome('interrupted')).toBeTrue();
    expect(isFailureOutcome('ok')).toBeFalse();
    expect(isFailureOutcome('provider_error')).toBeFalse();

    expect(isEvaluatedOutcome('ok')).toBeTrue();
    expect(isEvaluatedOutcome('rework')).toBeTrue();
    expect(isEvaluatedOutcome('cancelled')).toBeFalse();
    expect(isEvaluatedOutcome('abandoned')).toBeFalse();
    expect(isEvaluatedOutcome('provider_error')).toBeFalse();
  });

  test('computes clamped Wilson confidence intervals and handles edge cases', () => {
    expect(wilsonBounds(0, 0)).toEqual({ lower: 0, upper: 1, rate: 0 });
    expect(wilsonBounds(Number.NaN, 5)).toEqual({ lower: 0, upper: wilsonBounds(0, 5).upper, rate: 0 });

    const perfect5 = wilsonBounds(5, 5);
    expect(perfect5.rate).toBe(1);
    expect(perfect5.upper).toBe(1);
    expect(perfect5.lower).toBeGreaterThan(0.7);

    const flaky = wilsonBounds(1, 3);
    expect(flaky.rate).toBeCloseTo(1 / 3, 5);
    expect(flaky.upper).toBeLessThan(0.7);
  });

  test('computes observed vs static cost ratios and retry-adjusted utility', () => {
    expect(effectiveCostRatio(0.05, 0.25, 0.01)).toBeCloseTo(0.2, 6);
    expect(effectiveCostRatio(1, 0.25, 0.01)).toBe(2);
    expect(effectiveCostRatio(undefined, 0.25, 0.1)).toBe(0.1);
    expect(effectiveCostRatio(undefined, undefined, undefined)).toBe(1);

    expect(expectedRetryCost(0.05, 0.8)).toBeCloseTo(0.25, 6);
    expect(utilityScore(0.8, 0.05, 0.25)).toBeCloseTo(0.8 - 0.25 * 0.25, 6);
    expect(parentUtilityScore(0.95, 0.25)).toBeCloseTo(0.7, 6);
  });

  test('summarizes weighted outcomes, estimates parent baseline, and evaluates cold-start vs confident degradation', () => {
    const summary = summarizeOutcomes([
      { outcome: 'ok', costUsd: 0.01, weight: 0.9 },
      { outcome: 'rework', costUsd: 0.02, weight: 0.95 },
      { outcome: 'provider_error', costUsd: 0.03, weight: 1 },
      { outcome: 'cancelled', costUsd: null },
    ]);
    expect(summary.sampleCount).toBe(2);
    expect(summary.totalWeight).toBeCloseTo(1.85, 6);
    expect(summary.successWeight).toBeCloseTo(0.9, 6);
    expect(summary.avgCostUsd).toBeCloseTo(0.015, 6);

    // Parent baseline defaults to 0.95 on cold start and uses empirical rate (capped at 0.95) with enough samples.
    expect(estimateParentBaseline([{ outcome: 'error', costUsd: 0.2 }], 5)).toEqual({
      successProb: DEFAULT_PARENT_SUCCESS_PRIOR,
      avgCostUsd: 0.2,
    });
    const weakParent = estimateParentBaseline(
      [
        { outcome: 'ok', costUsd: 0.2 },
        { outcome: 'ok', costUsd: 0.2 },
        { outcome: 'ok', costUsd: 0.2 },
        { outcome: 'error', costUsd: 0.2 },
        { outcome: 'error', costUsd: 0.2 },
      ],
      5,
    );
    expect(weakParent.successProb).toBeCloseTo(0.6, 6);
    expect(weakParent.avgCostUsd).toBeCloseTo(0.2, 6);

    // Cold start -> never escalates.
    const cold = evaluateCandidateUtility({
      summary,
      minSamples: 3,
      costRatio: 0.05,
      costWeight: 0.25,
    });
    expect(cold).toMatchObject({ escalate: false, coldStart: true, samples: 2 });

    // 1 single fluke failure out of 5 on a 20x cheaper model does NOT escalate.
    const fluke = evaluateCandidateUtility({
      summary: summarizeOutcomes([
        { outcome: 'ok' },
        { outcome: 'ok' },
        { outcome: 'ok' },
        { outcome: 'ok' },
        { outcome: 'error' },
      ]),
      minSamples: 5,
      costRatio: 0.05,
      costWeight: 0.25,
    });
    expect(fluke.escalate).toBeFalse();

    // 3 failures out of 5 confidently escalates.
    const bad = evaluateCandidateUtility({
      summary: summarizeOutcomes([
        { outcome: 'ok' },
        { outcome: 'ok' },
        { outcome: 'rework' },
        { outcome: 'thrash' },
        { outcome: 'error' },
      ]),
      minSamples: 5,
      costRatio: 0.05,
      costWeight: 0.25,
    });
    expect(bad.escalate).toBeTrue();
    expect(bad.utility).toBeLessThan(bad.parentUtility);
  });
});

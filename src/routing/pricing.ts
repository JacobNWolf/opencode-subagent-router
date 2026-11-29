import type { ModelCost } from '@opencode-ai/models';
import { compact, median as calculateMedian, uniq } from 'es-toolkit';

import type { CostEstimate, ModelProfile, PriceBand, PriceSchedule, TokenPrice } from './types';

export function median(values: ReadonlyArray<number>): number | undefined {
  const finite = values.filter((value) => Number.isFinite(value) && value > 0);

  if (finite.length === 0) {
    return undefined;
  }
  return calculateMedian(finite);
}

export function tokenPriceOf(cost: Pick<ModelCost, 'input' | 'output'>): TokenPrice | undefined {
  if (!Number.isFinite(cost.input) || !Number.isFinite(cost.output)) {
    return undefined;
  }
  if (cost.input < 0 || cost.output < 0) {
    return undefined;
  }

  return { input: cost.input, output: cost.output };
}

export function priceScheduleOf(cost?: ModelCost): PriceSchedule | undefined {
  if (!cost) {
    return undefined;
  }

  const base = tokenPriceOf(cost);
  if (!base) {
    return undefined;
  }

  const tiers: Array<PriceBand> = [];
  for (const tier of cost.tiers ?? []) {
    const price = tokenPriceOf(tier);
    if (!price) {
      return undefined;
    }
    tiers.push({ fromContext: tier.tier.size, price });
  }

  return {
    bands: [{ fromContext: 0, price: base }, ...tiers].toSorted((left, right) => left.fromContext - right.fromContext),
  };
}

export function priceAt(schedule: PriceSchedule, contextTokens: number): TokenPrice | undefined {
  let selected: PriceBand | undefined;

  for (const band of schedule.bands) {
    if (band.fromContext > contextTokens) {
      break;
    }
    selected = band;
  }

  return selected?.price;
}

export function medianPrice(prices: ReadonlyArray<TokenPrice>): TokenPrice | undefined {
  const input = median(prices.map((price) => price.input));
  const output = median(prices.map((price) => price.output));

  if (input === undefined || output === undefined) {
    return undefined;
  }

  return { input, output };
}

export function scheduleThresholds(schedules: ReadonlyArray<PriceSchedule>): Array<number> {
  return uniq(schedules.flatMap((schedule) => schedule.bands.map((band) => band.fromContext))).toSorted(
    (left, right) => left - right,
  );
}

export function marketCost(
  providerSchedules: ReadonlyMap<string, ReadonlyArray<PriceSchedule>>,
): CostEstimate | undefined {
  const allSchedules = [...providerSchedules.values()].flat();
  const thresholds = scheduleThresholds(allSchedules);
  let providerSamples = Number.POSITIVE_INFINITY;

  const bands: Array<PriceBand> = [];
  for (const fromContext of thresholds) {
    const representatives = compact(
      [...providerSchedules.values()].map((aliases) =>
        medianPrice(compact(aliases.map((schedule) => priceAt(schedule, fromContext)))),
      ),
    );

    providerSamples = Math.min(providerSamples, representatives.length);
    const price = medianPrice(representatives);
    if (price === undefined) {
      return undefined;
    }

    bands.push({ fromContext, price });
  }

  if (bands.length === 0) {
    return undefined;
  }

  return {
    schedule: { bands },
    providerSamples,
  };
}

export function isCheaperOrEqual(candidate: TokenPrice, parent: TokenPrice): boolean {
  return candidate.input <= parent.input && candidate.output <= parent.output;
}

export function isStrictlyCheaper(candidate: TokenPrice, parent: TokenPrice): boolean {
  return isCheaperOrEqual(candidate, parent) && (candidate.input < parent.input || candidate.output < parent.output);
}

function compareSchedules(
  candidate: PriceSchedule,
  parent: PriceSchedule,
  maxContext: number,
  requireStrict: boolean,
): boolean {
  const points = scheduleThresholds([candidate, parent]).filter((point) => point <= maxContext);
  let foundStrictSaving = false;

  for (const point of points) {
    const candidatePrice = priceAt(candidate, point);
    const parentPrice = priceAt(parent, point);
    if (!candidatePrice || !parentPrice || !isCheaperOrEqual(candidatePrice, parentPrice)) {
      return false;
    }
    if (isStrictlyCheaper(candidatePrice, parentPrice)) {
      foundStrictSaving = true;
    }
  }

  return requireStrict ? foundStrictSaving : points.length > 0;
}

export function scheduleIsCheaperOrEqual(candidate: PriceSchedule, parent: PriceSchedule, maxContext: number): boolean {
  return compareSchedules(candidate, parent, maxContext, false);
}

export function scheduleIsStrictlyCheaper(
  candidate: PriceSchedule,
  parent: PriceSchedule,
  maxContext: number,
): boolean {
  return compareSchedules(candidate, parent, maxContext, true);
}

/**
 * Incomparable candidates are excluded, but an ambiguous cheapest price rejects the entire ladder.
 */
export function cheapestChain(candidates: ReadonlyArray<ModelProfile>, maxContext: number): Array<ModelProfile> {
  const cheaper = (a: ModelProfile, b: ModelProfile) =>
    a.marketCost !== undefined &&
    b.marketCost !== undefined &&
    a.enabled.cost !== undefined &&
    b.enabled.cost !== undefined &&
    scheduleIsStrictlyCheaper(a.marketCost.schedule, b.marketCost.schedule, maxContext) &&
    scheduleIsStrictlyCheaper(a.enabled.cost, b.enabled.cost, maxContext);

  const chain = candidates
    .filter((candidate) =>
      candidates.every((other) => other === candidate || cheaper(candidate, other) || cheaper(other, candidate)),
    )
    .toSorted((left, right) => Number(cheaper(right, left)) - Number(cheaper(left, right)));

  const [floor] = chain;
  if (!floor || candidates.filter((other) => cheaper(floor, other)).length !== candidates.length - 1) {
    return [];
  }
  return chain;
}

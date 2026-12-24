import { Iterable, Option } from 'effect';
import { clamp } from 'es-toolkit';

import { EscalatedTarget } from '../telemetry/vectors';
import type { LadderRung, ModelRef } from './types';

export const DEFAULT_COOLDOWN_MS = 30_000;
export const MIN_COOLDOWN_MS = 5000;
export const MAX_COOLDOWN_MS = 300_000;

export type ProviderFailureInfo = {
  readonly status?: number | undefined;
  readonly retryAfterMs?: number | undefined;
};

/** Classifies transient infrastructure/rate-limit failures separately from model capability failures. */
export function isTransientProviderError(error: ProviderFailureInfo | undefined): boolean {
  if (!error) {
    return false;
  }

  const { status, retryAfterMs } = error;
  if (retryAfterMs !== undefined && Number.isFinite(retryAfterMs) && retryAfterMs > 0) {
    return true;
  }
  return status === 408 || status === 429 || status === 529 || (status !== undefined && status >= 500 && status < 600);
}

export function cooldownDurationMs(retryAfterMs?: number): number {
  const raw =
    retryAfterMs !== undefined && Number.isFinite(retryAfterMs) && retryAfterMs > 0
      ? retryAfterMs
      : DEFAULT_COOLDOWN_MS;
  return Math.round(clamp(raw, MIN_COOLDOWN_MS, MAX_COOLDOWN_MS));
}

export function modelCooldownKey(ref: Pick<ModelRef, 'providerID' | 'modelID'>): string {
  return `${ref.providerID}/${ref.modelID}`.toLowerCase();
}

export function modelCooldownKeyFromSpec(modelSpec: string): string {
  const hash = modelSpec.indexOf('#');
  return (hash === -1 ? modelSpec : modelSpec.slice(0, hash)).toLowerCase();
}

export type CircuitBreaker = {
  readonly isOpen: (ref: Pick<ModelRef, 'providerID' | 'modelID'>) => boolean;
  readonly cooldownUntil: (ref: Pick<ModelRef, 'providerID' | 'modelID'>) => number | undefined;
  readonly trip: (modelKey: string, retryAfterMs?: number) => number;
  readonly recordSuccess: (modelKey: string) => void;
  readonly selectHealthyStepUp: (
    parent: ModelRef,
    ladder: ReadonlyArray<LadderRung>,
    chosenIndex: number,
  ) => EscalatedTarget;
};

export function createCircuitBreaker(clock: () => number = Date.now): CircuitBreaker {
  const openUntil = new Map<string, number>();

  const cooldownUntil = (ref: Pick<ModelRef, 'providerID' | 'modelID'>): number | undefined => {
    const key = modelCooldownKey(ref);
    const until = openUntil.get(key);
    if (until === undefined) {
      return undefined;
    }
    if (clock() >= until) {
      openUntil.delete(key);
      return undefined;
    }
    return until;
  };

  const isOpen = (ref: Pick<ModelRef, 'providerID' | 'modelID'>): boolean => cooldownUntil(ref) !== undefined;

  return {
    isOpen,
    cooldownUntil,
    trip: (modelKey, retryAfterMs) => {
      const key = modelCooldownKeyFromSpec(modelKey);
      const nextUntil = clock() + cooldownDurationMs(retryAfterMs);
      const existing = openUntil.get(key);
      const until = existing !== undefined && existing > nextUntil ? existing : nextUntil;
      openUntil.set(key, until);
      return until;
    },
    recordSuccess: (modelKey) => {
      openUntil.delete(modelCooldownKeyFromSpec(modelKey));
    },
    selectHealthyStepUp: (parent, ladder, chosenIndex) => {
      const candidate = Option.getOrUndefined(
        Iterable.findFirst(
          ladder.slice(chosenIndex + 1).entries(),
          ([, rung]) => (rung.costRatio === undefined || rung.costRatio <= 1) && !isOpen(rung.ref),
        ),
      );
      if (candidate) {
        const [offset, rung] = candidate;
        return EscalatedTarget.Rung({ rung, index: chosenIndex + 1 + offset });
      }
      return EscalatedTarget.Parent({ ref: parent });
    },
  };
}

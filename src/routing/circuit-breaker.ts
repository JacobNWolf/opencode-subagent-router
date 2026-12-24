import { clamp } from 'es-toolkit';

import { stepUpTarget } from '../telemetry/vectors';
import type { EscalatedTarget } from '../telemetry/vectors';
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
  readonly trip: (modelKey: string, retryAfterMs?: number, trippedAt?: number) => number;
  readonly recordSuccess: (modelKey: string, completedAt?: number) => void;
  readonly selectHealthyStepUp: (
    parent: ModelRef,
    ladder: ReadonlyArray<LadderRung>,
    chosenIndex: number,
  ) => EscalatedTarget;
};

type CooldownEntry = {
  readonly until: number;
  readonly trippedAt: number;
};

export function createCircuitBreaker(clock: () => number = Date.now): CircuitBreaker {
  const openUntil = new Map<string, CooldownEntry>();
  const lastSuccessAt = new Map<string, number>();

  const cooldownUntil = (ref: Pick<ModelRef, 'providerID' | 'modelID'>): number | undefined => {
    const key = modelCooldownKey(ref);
    const entry = openUntil.get(key);
    if (entry === undefined) {
      return undefined;
    }
    if (clock() >= entry.until) {
      openUntil.delete(key);
      return undefined;
    }
    return entry.until;
  };

  const isOpen = (ref: Pick<ModelRef, 'providerID' | 'modelID'>): boolean => cooldownUntil(ref) !== undefined;

  return {
    isOpen,
    cooldownUntil,
    trip: (modelKey, retryAfterMs, trippedAt) => {
      const now = clock();
      for (const [existingKey, existingEntry] of openUntil) {
        if (now >= existingEntry.until) {
          openUntil.delete(existingKey);
        }
      }
      const key = modelCooldownKeyFromSpec(modelKey);
      const nextTrippedAt = trippedAt ?? now;
      const latestSuccess = lastSuccessAt.get(key);
      if (latestSuccess !== undefined && latestSuccess > nextTrippedAt) {
        return openUntil.get(key)?.until ?? now;
      }
      const nextUntil = now + cooldownDurationMs(retryAfterMs);
      const existing = openUntil.get(key);
      const until = existing !== undefined && existing.until > nextUntil ? existing.until : nextUntil;
      const latestTrippedAt = existing !== undefined ? Math.max(existing.trippedAt, nextTrippedAt) : nextTrippedAt;
      openUntil.set(key, { until, trippedAt: latestTrippedAt });
      return until;
    },
    recordSuccess: (modelKey, completedAt) => {
      const key = modelCooldownKeyFromSpec(modelKey);
      const successAt = completedAt ?? clock();
      const prevSuccess = lastSuccessAt.get(key);
      if (prevSuccess === undefined || successAt > prevSuccess) {
        lastSuccessAt.set(key, successAt);
      }
      const existing = openUntil.get(key);
      if (!existing) {
        return;
      }
      if (completedAt !== undefined && completedAt <= existing.trippedAt) {
        return;
      }
      openUntil.delete(key);
    },
    selectHealthyStepUp: (parent, ladder, chosenIndex) =>
      stepUpTarget(parent, ladder, chosenIndex, (rung) => !isOpen(rung.ref)),
  };
}

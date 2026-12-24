import { describe, expect, test } from 'bun:test';

import {
  cooldownDurationMs,
  createCircuitBreaker,
  DEFAULT_COOLDOWN_MS,
  isTransientProviderError,
  MAX_COOLDOWN_MS,
  MIN_COOLDOWN_MS,
  modelCooldownKey,
  modelCooldownKeyFromSpec,
} from '../../src/routing/circuit-breaker';
import type { LadderRung, ModelRef } from '../../src/routing/types';
import { EscalatedTarget } from '../../src/telemetry/vectors';

describe('circuit breaker', () => {
  test('classifies transient provider errors separately from non-transient errors', () => {
    expect(isTransientProviderError(undefined)).toBeFalse();
    expect(isTransientProviderError({})).toBeFalse();
    expect(isTransientProviderError({ status: 400 })).toBeFalse();
    expect(isTransientProviderError({ status: 401 })).toBeFalse();
    expect(isTransientProviderError({ status: 404, retryAfterMs: 0 })).toBeFalse();

    expect(isTransientProviderError({ status: 408 })).toBeTrue();
    expect(isTransientProviderError({ status: 429 })).toBeTrue();
    expect(isTransientProviderError({ status: 500 })).toBeTrue();
    expect(isTransientProviderError({ status: 503 })).toBeTrue();
    expect(isTransientProviderError({ status: 529 })).toBeTrue();
    expect(isTransientProviderError({ retryAfterMs: 12_000 })).toBeTrue();
  });

  test('clamps cooldown durations and normalizes model keys without variant', () => {
    expect(cooldownDurationMs()).toBe(DEFAULT_COOLDOWN_MS);
    expect(cooldownDurationMs(0)).toBe(DEFAULT_COOLDOWN_MS);
    expect(cooldownDurationMs(Number.NaN)).toBe(DEFAULT_COOLDOWN_MS);
    expect(cooldownDurationMs(1000)).toBe(MIN_COOLDOWN_MS);
    expect(cooldownDurationMs(45_000)).toBe(45_000);
    expect(cooldownDurationMs(999_999)).toBe(MAX_COOLDOWN_MS);

    expect(modelCooldownKey({ providerID: 'OpenAI', modelID: 'GPT-6-Luna' })).toBe('openai/gpt-6-luna');
    expect(modelCooldownKeyFromSpec('OpenAI/GPT-6-Luna#none')).toBe('openai/gpt-6-luna');
    expect(modelCooldownKeyFromSpec('OpenAI/GPT-6-Luna')).toBe('openai/gpt-6-luna');
  });

  test('tracks cooldowns, preserves longer Retry-After windows, expires automatically, and steps up past open rungs', () => {
    let now = 100_000;
    const breaker = createCircuitBreaker(() => now);
    const parent: ModelRef = { providerID: 'openai', modelID: 'gpt-6.3-astra', variant: 'high' };
    const luna: LadderRung = {
      ref: { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'none' },
      tier: 'lookup',
      costRatio: 0.013,
      label: 'openai/gpt-6-luna#none',
    };
    const sol: LadderRung = {
      ref: { providerID: 'openai', modelID: 'gpt-6.2-sol', variant: 'low' },
      tier: 'bounded',
      costRatio: 0.25,
      label: 'openai/gpt-6.2-sol#low',
    };
    const focused: LadderRung = {
      ref: { providerID: 'openai', modelID: 'gpt-6.3-astra', variant: 'low' },
      tier: 'focused',
      costRatio: 1,
      label: 'openai/gpt-6.3-astra#low',
    };
    const ladder = [luna, sol, focused];

    expect(breaker.isOpen(luna.ref)).toBeFalse();
    expect(breaker.cooldownUntil(luna.ref)).toBeUndefined();

    // Trip with 60s Retry-After; a shorter 30s default trip does not shorten the active window.
    expect(breaker.trip('openai/gpt-6-luna#none', 60_000)).toBe(160_000);
    expect(breaker.trip('openai/gpt-6-luna#low')).toBe(160_000);
    expect(breaker.isOpen(luna.ref)).toBeTrue();
    expect(breaker.cooldownUntil(luna.ref)).toBe(160_000);

    // Steps up from open luna -> healthy sol.
    expect(breaker.selectHealthyStepUp(parent, ladder, 0)).toEqual(EscalatedTarget.Rung({ rung: sol, index: 1 }));

    // If sol is also open, skips sol -> focused.
    breaker.trip('openai/gpt-6.2-sol#low');
    expect(breaker.selectHealthyStepUp(parent, ladder, 0)).toEqual(EscalatedTarget.Rung({ rung: focused, index: 2 }));

    // If focused is also open, falls back to parent.
    breaker.trip('openai/gpt-6.3-astra#low');
    expect(breaker.selectHealthyStepUp(parent, ladder, 0)).toEqual(EscalatedTarget.Parent({ ref: parent }));

    // Success clears cooldown immediately.
    breaker.recordSuccess('openai/gpt-6.2-sol#low');
    expect(breaker.isOpen(sol.ref)).toBeFalse();
    expect(breaker.selectHealthyStepUp(parent, ladder, 0)).toEqual(EscalatedTarget.Rung({ rung: sol, index: 1 }));

    // Advancing past Retry-After expires luna automatically, and later trips prune stale entries.
    now = 160_000;
    expect(breaker.isOpen(luna.ref)).toBeFalse();
    expect(breaker.cooldownUntil(luna.ref)).toBeUndefined();
    expect(breaker.trip('openai/gpt-6.2-sol#low', 10_000, 160_000)).toBe(170_000);
    // Older OR same-millisecond success timestamps must not clear a cooldown; only a strictly newer success clears it.
    breaker.recordSuccess('openai/gpt-6.2-sol#low', 159_999);
    breaker.recordSuccess('openai/gpt-6.2-sol#low', 160_000);
    expect(breaker.isOpen(sol.ref)).toBeTrue();
    // A delayed failure settling after a newer confirmed success (even when no cooldown existed) must not reopen the circuit.
    breaker.recordSuccess('openai/gpt-6-luna#none', 165_000);
    expect(breaker.trip('openai/gpt-6-luna#none', 10_000, 164_999)).toBe(160_000);
    expect(breaker.isOpen(luna.ref)).toBeFalse();
    now = 170_000;
    expect(breaker.trip('openai/gpt-6-luna#none', 10_000, 170_000)).toBe(180_000);
    expect(breaker.isOpen(sol.ref)).toBeFalse();
    breaker.recordSuccess('openai/gpt-6-luna#none', 170_001);
    expect(breaker.isOpen(luna.ref)).toBeFalse();
  });
});

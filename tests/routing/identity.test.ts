import { describe, expect, test } from 'bun:test';

import type { Catalog, ModelMetadata } from '@opencode-ai/models';

import {
  canonicalIdentityOf,
  canonicalModelKey,
  generationKeyOf,
  majorGenerationOf,
  preservesCapabilities,
  qualifiedModelKey,
  resolveCanonicalID,
  resolveModelIdentity,
  sameGeneration,
  stripTrailingDate,
} from '../../src/routing/identity';
import type { EnabledModel, ModelCapabilities, ModelLimits } from '../../src/routing/types';

const capabilities = (overrides: Partial<ModelCapabilities> = {}): ModelCapabilities => ({
  attachment: true,
  reasoning: true,
  toolCall: true,
  structuredOutput: true,
  input: new Set(['text']),
  output: new Set(['text']),
  ...overrides,
});

const limits = (overrides: Partial<ModelLimits> = {}): ModelLimits => ({
  context: 100_000,
  output: 16_000,
  ...overrides,
});

function enabled(
  providerID: string,
  modelID: string,
  overrides: Omit<Partial<EnabledModel>, 'providerID' | 'modelID'> = {},
): EnabledModel {
  return {
    providerID,
    modelID,
    variants: new Set(),
    ...overrides,
  };
}

function catalog(models: ReadonlyArray<ModelMetadata>): Catalog {
  return {
    providers: {},
    models: Object.fromEntries(models.map((model) => [model.id, model])),
  };
}

function metadata(id: string, family: string, overrides: Partial<ModelMetadata> = {}): ModelMetadata {
  const base: ModelMetadata = {
    id,
    name: overrides.name ?? id.slice(id.indexOf('/') + 1),
    description: id,
    ...overrides,
  };
  return Object.assign(base, { family });
}

function claudeAgent(modelID: string, name?: string): EnabledModel {
  if (name) {
    return enabled('claude-agent', modelID, { sourceID: modelID, name });
  }
  return enabled('claude-agent', modelID, { sourceID: modelID });
}

describe('resolveCanonicalID', () => {
  test('resolves native provider and model keys', () => {
    const models = [metadata('openai/gpt-6-luna', 'gpt-luna')];
    expect(resolveCanonicalID(enabled('openai', 'gpt-6-luna'), catalog(models))).toBe('openai/gpt-6-luna');
    expect(resolveCanonicalID(enabled('openai', 'luna', { sourceID: 'gpt-6-luna' }), catalog(models))).toBe(
      'openai/gpt-6-luna',
    );
  });

  test('resolves canonically prefixed gateway IDs including OpenRouter dotted versions and route suffixes', () => {
    const models = catalog([
      metadata('openai/gpt-6-luna', 'gpt-luna'),
      metadata('openai/gpt-4.1-mini', 'gpt-mini'),
      metadata('anthropic/claude-haiku-4-5', 'claude-haiku'),
    ]);
    expect(resolveCanonicalID(enabled('openrouter', 'openai/gpt-6-luna'), models)).toBe('openai/gpt-6-luna');
    expect(resolveCanonicalID(enabled('openrouter', 'openai/gpt-6-luna:free'), models)).toBe('openai/gpt-6-luna');
    expect(resolveCanonicalID(enabled('openrouter', 'openai/gpt-4.1-mini'), models)).toBe('openai/gpt-4.1-mini');
    expect(resolveCanonicalID(enabled('openrouter', 'anthropic/claude-haiku-4.5'), models)).toBe(
      'anthropic/claude-haiku-4-5',
    );
    expect(resolveCanonicalID(enabled('openrouter', 'anthropic/claude-haiku-4.5:nitro'), models)).toBe(
      'anthropic/claude-haiku-4-5',
    );
  });

  test('resolves a unique exact fingerprint', () => {
    const models = [
      metadata('acme/nebula-9-grand', 'nebula-grand', {
        name: 'Nebula Grand',
        release_date: '2030-01-01',
        limit: { context: 100_000 },
      }),
    ];
    expect(
      resolveCanonicalID(
        enabled('gateway', 'alias', {
          name: 'nebula grand',
          family: 'nebula-grand',
          releaseDate: '2030-01-01',
          limits: limits(),
        }),
        catalog(models),
      ),
    ).toBe('acme/nebula-9-grand');
  });

  test('treats two matching fingerprints as ambiguous', () => {
    const models = [
      metadata('acme/nebula-9-grand', 'nebula-grand', {
        name: 'Nebula',
        release_date: '2030-01-01',
        limit: { context: 100_000 },
      }),
      metadata('acme/nebula-9-grand-alias', 'nebula-grand', {
        name: 'Nebula',
        release_date: '2030-01-01',
        limit: { context: 100_000 },
      }),
    ];
    expect(
      resolveCanonicalID(
        enabled('gateway', 'alias', {
          name: 'Nebula',
          family: 'nebula-grand',
          releaseDate: '2030-01-01',
          limits: limits(),
        }),
        catalog(models),
      ),
    ).toBeUndefined();
  });

  test('prefers EnabledModel.canonical before upstream and catalog lookups', () => {
    const models = catalog([
      metadata('anthropic/claude-opus-5-5', 'claude-opus', { name: 'Claude Opus 5.5' }),
      metadata('openai/gpt-6-luna', 'gpt-luna'),
    ]);
    expect(resolveCanonicalID(enabled('gateway', 'custom-luna', { canonical: 'openai/gpt-6-luna' }), models)).toBe(
      'openai/gpt-6-luna',
    );
    expect(
      resolveCanonicalID(enabled('custom-harness', 'opus', { canonical: 'anthropic', name: 'Opus 5.5' }), models),
    ).toBe('anthropic/claude-opus-5-5');
    expect(resolveCanonicalID(enabled('openai', 'gpt-6-luna', { canonical: 'nonexistent-provider' }), models)).toBe(
      'openai/gpt-6-luna',
    );
  });

  test('returns undefined without throwing when nothing matches', () => {
    expect(resolveCanonicalID(enabled('openai', 'missing'), catalog([]))).toBeUndefined();
  });

  test('maps Claude Agent IDs and short names onto Anthropic models', () => {
    const models = catalog([
      metadata('anthropic/claude-opus-5-5', 'claude-opus', { name: 'Claude Opus 5.5' }),
      metadata('anthropic/claude-sonnet-5', 'claude-sonnet', { name: 'Claude Sonnet 5' }),
      metadata('anthropic/claude-haiku-4-5', 'claude-haiku', { name: 'Claude Haiku 4.5 (latest)' }),
      metadata('anthropic/claude-haiku-4-5-20251001', 'claude-haiku', { name: 'Claude Haiku 4.5' }),
      metadata('openrouter/opus-5-5', 'claude-opus', { name: 'Opus 5.5' }),
    ]);
    expect(resolveCanonicalID(claudeAgent('claude-sonnet-5', 'Sonnet 5'), models)).toBe('anthropic/claude-sonnet-5');
    expect(resolveCanonicalID(claudeAgent('opus', 'Opus 5.5'), models)).toBe('anthropic/claude-opus-5-5');
    expect(resolveCanonicalID(claudeAgent('haiku-alias', 'Haiku 4.5'), models)).toBe(
      'anthropic/claude-haiku-4-5-20251001',
    );
    expect(resolveCanonicalID(claudeAgent('mystery', 'Mystery 1'), models)).toBeUndefined();
    expect(resolveCanonicalID(claudeAgent('unnamed'), models)).toBeUndefined();
    expect(resolveCanonicalID(enabled('claude-agent', 'claude-sonnet-5'), models)).toBe('anthropic/claude-sonnet-5');
  });

  test('normalizes canonicalModelKey consistently across OpenAI, OpenRouter, Anthropic, and Claude Agent', () => {
    const models = catalog([
      metadata('openai/gpt-6-luna', 'gpt-luna', { name: 'GPT-6 Luna' }),
      metadata('openai/gpt-4.1-mini', 'gpt-mini', { name: 'GPT-4.1 Mini' }),
      metadata('anthropic/claude-haiku-4-5', 'claude-haiku', { name: 'Claude Haiku 4.5 (latest)' }),
      metadata('anthropic/claude-haiku-4-5-20251001', 'claude-haiku', { name: 'Claude Haiku 4.5' }),
      metadata('google/gemini-4-neon', 'gemini', { name: 'Gemini 4 Neon' }),
      metadata('google/gemini-4-hydrogen', 'gemini', { name: 'Gemini 4 Hydrogen' }),
    ]);
    const enabledList = [
      enabled('openai', 'gpt-6-luna'),
      enabled('openrouter', 'openai/gpt-6-luna'),
      enabled('openrouter', 'openai/gpt-6-luna:free'),
      claudeAgent('haiku', 'Haiku 4.5'),
      enabled('openrouter', 'anthropic/claude-haiku-4.5'),
      enabled('openrouter', 'google/gemini-4-neon'),
      enabled('google', 'gemini-4-hydrogen'),
      enabled('anthropic', 'claude-haiku-4-5'),
      enabled('gateway', 'custom-haiku', { canonical: 'anthropic/claude-haiku-4-5' }),
    ];

    // OpenAI official <-> OpenRouter OpenAI (with and without modelsDev)
    expect(
      canonicalModelKey({ providerID: 'openai', modelID: 'gpt-6-luna', variant: 'low' }, enabledList, models),
    ).toBe('openai/gpt-6-luna#low');
    expect(
      canonicalModelKey(
        { providerID: 'openrouter', modelID: 'openai/gpt-6-luna', variant: 'low' },
        enabledList,
        models,
      ),
    ).toBe('openai/gpt-6-luna#low');
    expect(
      canonicalModelKey(
        { providerID: 'openrouter', modelID: 'openai/gpt-6-luna:free', variant: 'low' },
        enabledList,
        models,
      ),
    ).toBe('openai/gpt-6-luna#low');
    expect(canonicalModelKey({ providerID: 'openrouter', modelID: 'openai/gpt-6-luna', variant: 'low' })).toBe(
      'openai/gpt-6-luna#low',
    );
    expect(canonicalModelKey({ providerID: 'openai', modelID: 'gpt-6-luna', variant: 'low' })).toBe(
      'openai/gpt-6-luna#low',
    );

    // Claude Agent <-> OpenRouter Anthropic <-> Anthropic direct (including dated ID stripping)
    expect(
      canonicalModelKey({ providerID: 'claude-agent', modelID: 'haiku', variant: 'low' }, enabledList, models),
    ).toBe('anthropic/claude-haiku-4-5#low');
    expect(
      canonicalModelKey(
        { providerID: 'openrouter', modelID: 'anthropic/claude-haiku-4.5', variant: 'low' },
        enabledList,
        models,
      ),
    ).toBe('anthropic/claude-haiku-4-5#low');
    expect(
      canonicalModelKey({ providerID: 'anthropic', modelID: 'claude-haiku-4-5', variant: 'low' }, enabledList, models),
    ).toBe('anthropic/claude-haiku-4-5#low');
    expect(canonicalModelKey({ providerID: 'openrouter', modelID: 'anthropic/claude-haiku-4.5', variant: 'low' })).toBe(
      'anthropic/claude-haiku-4-5#low',
    );
    expect(canonicalModelKey({ providerID: 'gateway', modelID: 'custom-haiku' }, enabledList)).toBe(
      'anthropic/claude-haiku-4-5',
    );

    // OpenRouter Gemini <-> Google direct
    expect(
      canonicalModelKey(
        { providerID: 'openrouter', modelID: 'google/gemini-4-neon', variant: 'low' },
        enabledList,
        models,
      ),
    ).toBe('google/gemini-4-neon#low');
    expect(
      canonicalModelKey({ providerID: 'google', modelID: 'gemini-4-hydrogen', variant: 'low' }, enabledList, models),
    ).toBe('google/gemini-4-hydrogen#low');

    expect(
      resolveModelIdentity({ providerID: 'claude-agent', modelID: 'haiku', variant: 'low' }, enabledList, models),
    ).toEqual({
      canonical: 'anthropic/claude-haiku-4-5#low',
      qualified: 'claude-agent/haiku#low',
      resolved: true,
    });
    expect(resolveModelIdentity({ providerID: 'claude-agent', modelID: 'haiku', variant: 'low' }, enabledList)).toEqual(
      {
        canonical: 'claude-agent/haiku#low',
        qualified: 'claude-agent/haiku#low',
        resolved: false,
      },
    );
    expect(qualifiedModelKey({ providerID: 'Anthropic', modelID: 'claude-haiku-4-5-20251001' })).toBe(
      'anthropic/claude-haiku-4-5-20251001',
    );

    expect(canonicalModelKey({ providerID: 'custom-a', modelID: 'org/my-model', variant: 'low' })).toBe(
      'custom-a/org/my-model#low',
    );
    expect(canonicalModelKey({ providerID: 'custom-b', modelID: 'org/my-model', variant: 'low' })).toBe(
      'custom-b/org/my-model#low',
    );
    expect(canonicalModelKey({ providerID: 'openrouter', modelID: 'nested/org/my-model' })).toBe(
      'openrouter/nested/org/my-model',
    );
  });
});

describe('generation inference', () => {
  test('strips trailing dates and reads the first version token', () => {
    expect(stripTrailingDate('claude-3-5-sonnet-20241022')).toBe('claude-3-5-sonnet');
    expect(majorGenerationOf('openai/gpt-6-astra')).toBe(6);
    expect(majorGenerationOf('anthropic/claude-fable-5-1')).toBe(5);
    expect(majorGenerationOf('anthropic/claude-sonnet-5')).toBe(5);
    expect(majorGenerationOf('anthropic/claude-3-5-sonnet-20241022')).toBe(3);
    expect(majorGenerationOf('acme/nebula')).toBeUndefined();
    expect(majorGenerationOf('acme/nebula-99999999999999999999')).toBeUndefined();
    expect(canonicalIdentityOf('acme/nebula-9', undefined)).toBeUndefined();
  });

  test('builds keys from invented names rather than known brands', () => {
    expect(generationKeyOf('acme/nebula-9-grand', 'nebula-grand')).toEqual({
      lab: 'acme',
      lineage: 'nebula',
      major: 9,
    });
    expect(generationKeyOf('acme/nebula-9-small', 'nebula-small')).toEqual({
      lab: 'acme',
      lineage: 'nebula',
      major: 9,
    });
    expect(generationKeyOf('acme/nebula-8-small', 'nebula-small')).toEqual({
      lab: 'acme',
      lineage: 'nebula',
      major: 8,
    });
    expect(generationKeyOf('nebula-9-grand', 'nebula-grand')).toBeUndefined();
    expect(generationKeyOf('acme/nebula-9-grand')).toBeUndefined();
  });

  test('compares generation identity', () => {
    const grand = canonicalIdentityOf('acme/nebula-9-grand', 'nebula-grand');
    const small = canonicalIdentityOf('acme/nebula-9-small', 'nebula-small');
    const older = canonicalIdentityOf('acme/nebula-8-small', 'nebula-small');
    expect(grand && small && sameGeneration(grand, small)).toBeTrue();
    expect(grand && older && sameGeneration(grand, older)).toBeFalse();
  });
});

describe('preservesCapabilities', () => {
  const parent = enabled('acme', 'nebula-9-grand', { capabilities: capabilities(), limits: limits() });

  test('rejects missing tool calling, text output, and smaller context', () => {
    expect(
      preservesCapabilities(
        parent,
        enabled('acme', 'small', { capabilities: capabilities({ toolCall: false }), limits: limits() }),
      ),
    ).toBeFalse();
    expect(
      preservesCapabilities(
        parent,
        enabled('acme', 'small', { capabilities: capabilities({ output: new Set() }), limits: limits() }),
      ),
    ).toBeFalse();
    expect(
      preservesCapabilities(
        parent,
        enabled('acme', 'small', { capabilities: capabilities(), limits: limits({ context: 1 }) }),
      ),
    ).toBeFalse();
  });

  test('accepts a smaller context down to a 200k floor and smaller output down to a 32k floor', () => {
    const wide = enabled('acme', 'wide', {
      capabilities: capabilities(),
      limits: limits({ context: 628_000, output: 128_000 }),
    });
    const atContext = (context: number) =>
      preservesCapabilities(
        wide,
        enabled('acme', 'small', { capabilities: capabilities(), limits: limits({ context, output: 64_000 }) }),
      );
    const atOutput = (output: number) =>
      preservesCapabilities(
        wide,
        enabled('acme', 'small', { capabilities: capabilities(), limits: limits({ context: 200_000, output }) }),
      );

    expect([400_000, 200_000, 199_999].map(atContext)).toEqual([true, true, false]);
    expect([128_000, 64_000, 32_768, 32_767].map(atOutput)).toEqual([true, true, true, false]);
  });

  test('preserves text, image, and pdf input modalities while allowing audio/video-only parent extras to drop', () => {
    const imageParent = enabled('acme', 'vision', {
      capabilities: capabilities({ input: new Set(['text', 'image', 'pdf']) }),
      limits: limits(),
    });
    expect(
      preservesCapabilities(
        imageParent,
        enabled('acme', 'text-only', { capabilities: capabilities(), limits: limits() }),
      ),
    ).toBeFalse();
    expect(
      preservesCapabilities(
        imageParent,
        enabled('acme', 'no-pdf', {
          capabilities: capabilities({ input: new Set(['text', 'image']) }),
          limits: limits(),
        }),
      ),
    ).toBeFalse();
    expect(
      preservesCapabilities(
        imageParent,
        enabled('acme', 'no-image', {
          capabilities: capabilities({ input: new Set(['text', 'pdf']) }),
          limits: limits(),
        }),
      ),
    ).toBeFalse();

    const multimodalParent = enabled('openai', 'gpt-6.3-astra', {
      capabilities: capabilities({ input: new Set(['text', 'image', 'pdf', 'audio', 'video']) }),
      limits: limits({ context: 400_000, output: 128_000 }),
    });
    expect(
      preservesCapabilities(
        multimodalParent,
        enabled('openai', 'gpt-6-luna', {
          capabilities: capabilities({ input: new Set(['text', 'image', 'pdf']) }),
          limits: limits({ context: 400_000, output: 128_000 }),
        }),
      ),
    ).toBeTrue();
  });

  test('does not require equal reasoning support', () => {
    expect(
      preservesCapabilities(
        parent,
        enabled('acme', 'small', { capabilities: capabilities({ reasoning: false }), limits: limits() }),
      ),
    ).toBeTrue();
  });

  test('rejects deprecated candidates', () => {
    expect(
      preservesCapabilities(
        parent,
        enabled('acme', 'old', { status: 'deprecated', capabilities: capabilities(), limits: limits() }),
      ),
    ).toBeFalse();
  });

  test('rejects missing metadata, output modalities, attachments, and structured output', () => {
    expect(preservesCapabilities(parent, enabled('acme', 'bare'))).toBeFalse();
    expect(
      preservesCapabilities(
        enabled('acme', 'audio-out', {
          capabilities: capabilities({ output: new Set(['text', 'audio']) }),
          limits: limits(),
        }),
        enabled('acme', 'text-out', { capabilities: capabilities(), limits: limits() }),
      ),
    ).toBeFalse();
    expect(
      preservesCapabilities(
        enabled('acme', 'files', { capabilities: capabilities({ attachment: true }), limits: limits() }),
        enabled('acme', 'no-files', { capabilities: capabilities({ attachment: false }), limits: limits() }),
      ),
    ).toBeFalse();
    expect(
      preservesCapabilities(
        enabled('acme', 'json', { capabilities: capabilities({ structuredOutput: true }), limits: limits() }),
        enabled('acme', 'no-json', { capabilities: capabilities({ structuredOutput: false }), limits: limits() }),
      ),
    ).toBeFalse();
    expect(
      preservesCapabilities(
        parent,
        enabled('acme', 'small-out', { capabilities: capabilities(), limits: limits({ output: 1000 }) }),
      ),
    ).toBeFalse();
  });
});

import { describe, expect, test } from 'bun:test';

import type { Catalog, Model, ModelCost, ModelMetadata } from '@opencode-ai/models';
import { omit } from 'es-toolkit';

import {
  formatModelRef,
  labelLadder,
  matchRoute,
  resolveFast,
  resolveFastDecision,
} from '../../src/routing/resolve-fast';
import type { EnabledModel, ModelRef, PriceSchedule, Route } from '../../src/routing/types';

const sol: ModelRef = { providerID: 'openai', modelID: 'gpt-sol', variant: 'high' };

const capabilities = {
  attachment: true,
  reasoning: true,
  toolCall: true,
  structuredOutput: true,
  input: new Set(['text'] as const),
  output: new Set(['text'] as const),
};

function baseSchedule(input: number, output: number): PriceSchedule {
  return { bands: [{ fromContext: 0, price: { input, output } }] };
}

function enabledModel(
  providerID: string,
  modelID: string,
  cost: PriceSchedule,
  overrides: Omit<Partial<EnabledModel>, 'providerID' | 'modelID' | 'cost'> = {},
): EnabledModel {
  return {
    providerID,
    modelID,
    sourceID: modelID,
    name: modelID,
    family: 'nebula-tier',
    releaseDate: '2030-01-01',
    status: 'active',
    cost,
    capabilities,
    limits: { context: 100_000, output: 16_000 },
    variants: new Set(['low', 'high']),
    ...overrides,
  };
}

function legacyModel(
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

const self = legacyModel('openai', 'gpt-sol', {
  family: 'gpt',
  capabilities: { ...capabilities, toolCall: true },
  cost: baseSchedule(10, 10),
  variants: new Set(['low', 'high']),
});

function metadata(id: string, family: string): ModelMetadata {
  const name = id.slice(id.indexOf('/') + 1);
  const base: ModelMetadata = {
    id,
    name,
    description: id,
    release_date: '2030-01-01',
    limit: { context: 100_000 },
  };
  return Object.assign(base, { family });
}

function providerModel(id: string, family: string, cost: ModelCost, overrides: Partial<Model> = {}): Model {
  const base: Model = {
    id,
    name: id,
    description: id,
    attachment: true,
    reasoning: true,
    tool_call: true,
    structured_output: true,
    release_date: '2030-01-01',
    last_updated: '2030-01-01',
    modalities: { input: ['text'], output: ['text'] },
    open_weights: false,
    limit: { context: 100_000, output: 16_000 },
    cost,
    ...overrides,
  };
  return Object.assign(base, { family });
}

function claudeAgentModel(modelID: string, name: string) {
  return omit(enabledModel('claude-agent', modelID, baseSchedule(0, 0), { name }), ['cost', 'family', 'releaseDate']);
}

function nebulaCatalog(modelID: string, cost: ModelCost) {
  return syntheticCatalog([
    { canonicalID: 'acme/nebula-9-grand', family: 'nebula-grand', cost: { input: 12, output: 48 } },
    { canonicalID: `acme/${modelID}`, family: 'nebula-small', cost },
  ]);
}

function syntheticCatalog(
  entries: ReadonlyArray<{
    readonly canonicalID: string;
    readonly family: string;
    readonly cost: ModelCost;
    readonly releaseDate?: string;
    readonly providerID?: string;
    readonly modelID?: string;
  }>,
): Catalog {
  const models: Record<string, ModelMetadata> = {};
  const providers: Catalog['providers'] = {};

  for (const entry of entries) {
    const released = entry.releaseDate === undefined ? {} : { release_date: entry.releaseDate };
    models[entry.canonicalID] = { ...metadata(entry.canonicalID, entry.family), ...released };
    const providerID = entry.providerID ?? entry.canonicalID.slice(0, entry.canonicalID.indexOf('/'));
    const modelID = entry.modelID ?? entry.canonicalID.slice(entry.canonicalID.indexOf('/') + 1);
    const provider = providers[providerID] ?? {
      id: providerID,
      env: [],
      npm: 'none',
      name: providerID,
      doc: 'https://example.test',
      models: {},
    };
    provider.models[modelID] = providerModel(modelID, entry.family, entry.cost, released);
    providers[providerID] = provider;
  }

  return { models, providers };
}

describe('matchRoute', () => {
  test('uses the last wildcard or variant match', () => {
    const routes: Array<Route> = [
      { parent: { model: 'openai/gpt-sol' }, fast: { model: 'openai/gpt-luna', variant: 'low' } },
      {
        parent: { model: 'openai/gpt-sol', variant: ['high', 'max'] },
        fast: { model: 'openai/gpt-terra' },
      },
    ];
    expect(matchRoute(sol, routes)).toEqual([{ providerID: 'openai', modelID: 'gpt-terra' }]);
    expect(matchRoute({ ...sol, variant: 'medium' }, routes)).toEqual([
      {
        providerID: 'openai',
        modelID: 'gpt-luna',
        variant: 'low',
      },
    ]);
  });

  test('supports string and implicit default variants', () => {
    const route: Route = {
      parent: { model: 'openai/gpt-sol', variant: 'default' },
      fast: { model: 'openai/gpt-luna' },
    };
    expect(matchRoute({ providerID: 'openai', modelID: 'gpt-sol' }, [route])).toEqual([
      {
        providerID: 'openai',
        modelID: 'gpt-luna',
      },
    ]);
    expect(matchRoute(sol, [{ ...route, parent: { ...route.parent, variant: 'low' } }])).toEqual([]);
  });

  test('ignores unrelated and malformed targets', () => {
    const routes: Array<Route> = [
      { parent: { model: 'other/gpt-sol' }, fast: { model: 'openai/gpt-luna' } },
      { parent: { model: 'openai/gpt-sol' }, fast: { model: '/missing-provider' } },
      { parent: { model: 'openai/gpt-sol' }, fast: { model: 'missing-model/' } },
    ];
    expect(matchRoute(sol, routes)).toEqual([]);
  });

  test('falls back past malformed targets without changing the configured route order', () => {
    const routes: Array<Route> = [
      { parent: { model: 'openai/gpt-sol' }, fast: { model: 'openai/gpt-luna' } },
      { parent: { model: 'openai/gpt-sol' }, fast: [{ model: '/missing-provider' }] },
    ];
    const original = routes.slice();
    expect(matchRoute(sol, routes)).toEqual([{ providerID: 'openai', modelID: 'gpt-luna' }]);
    expect(routes).toEqual(original);
  });
});

describe('resolveFast', () => {
  test('prefers a model or provider override', () => {
    expect(
      resolveFast(sol, [self], {
        routes: [{ parent: { model: 'openai/gpt-sol' }, fast: { model: 'other/gpt-luna' } }],
      }),
    ).toEqual({ providerID: 'other', modelID: 'gpt-luna' });
    expect(
      resolveFast(sol, [self], {
        routes: [{ parent: { model: 'openai/gpt-sol' }, fast: { model: 'openai/gpt-sol', variant: 'low' } }],
      }),
    ).toEqual({ ...sol, variant: 'low' });
  });

  test('rejects a same-or-higher override and lowers a high parent variant', () => {
    expect(
      resolveFast(sol, [self], {
        routes: [{ parent: { model: 'openai/gpt-sol' }, fast: { model: 'openai/gpt-sol', variant: 'max' } }],
      }),
    ).toEqual({ ...sol, variant: 'low' });
    expect(resolveFast({ ...sol, variant: 'unexpected' }, [self])).toBeUndefined();
  });

  test('returns nothing without parent family metadata', () => {
    expect(resolveFast({ providerID: 'openai', modelID: 'unknown' }, [])).toBeUndefined();
    expect(
      resolveFast({ providerID: 'openai', modelID: 'gpt-sol' }, [
        legacyModel('openai', 'gpt-sol', { cost: baseSchedule(10, 10) }),
      ]),
    ).toBeUndefined();
  });

  test('applies parent price ceiling to exact-family sibling fallback', () => {
    const inverted = legacyModel('openai', 'inverted', {
      family: 'gpt',
      capabilities: { ...capabilities, toolCall: true },
      cost: baseSchedule(1, 50),
    });
    const eligible = legacyModel('openai', 'eligible', {
      family: 'gpt',
      capabilities: { ...capabilities, toolCall: true },
      cost: baseSchedule(5, 8),
    });

    // Rejects lower-input/higher-output sibling and picks another eligible sibling instead
    expect(resolveFastDecision({ ...sol, variant: 'medium' }, [self, inverted, eligible])).toMatchObject({
      reason: 'exact_family_sibling',
      rungs: [{ providerID: 'openai', modelID: 'eligible' }],
    });

    // Returns no_fast_target when no sibling passes the parent price ceiling
    expect(resolveFastDecision({ ...sol, variant: 'medium' }, [self, inverted])).toMatchObject({
      reason: 'no_fast_target',
      rungs: [],
    });
  });

  test('chooses the cheapest eligible same-family sibling', () => {
    const catalog: Array<EnabledModel> = [
      self,
      legacyModel('other', 'wrong-provider', { family: 'gpt', cost: baseSchedule(0, 0) }),
      legacyModel('openai', 'wrong-family', { family: 'other', cost: baseSchedule(0, 0) }),
      legacyModel('openai', 'no-tools', {
        family: 'gpt',
        capabilities: { ...capabilities, toolCall: false },
        cost: baseSchedule(0, 0),
      }),
      legacyModel('openai', 'unknown-tools', { family: 'gpt', cost: baseSchedule(0, 0) }),
      legacyModel('openai', 'old', { family: 'gpt', status: 'deprecated', cost: baseSchedule(0, 0) }),
      legacyModel('openai', 'same-price', { family: 'gpt', cost: baseSchedule(10, 10) }),
      legacyModel('openai', 'terra', {
        family: 'gpt',
        capabilities: { ...capabilities, toolCall: true },
        cost: baseSchedule(5, 5),
      }),
      legacyModel('openai', 'luna', {
        family: 'gpt',
        capabilities: { ...capabilities, toolCall: true },
        cost: baseSchedule(1, 1),
        variants: new Set(['low']),
      }),
    ];
    expect(resolveFast({ ...sol, variant: 'medium' }, catalog)).toEqual({
      providerID: 'openai',
      modelID: 'luna',
      variant: 'low',
    });
  });

  test('handles missing costs and a sibling without variants', () => {
    const expensiveWithoutCost = legacyModel('openai', 'gpt-sol', {
      family: 'gpt',
      capabilities: { ...capabilities, toolCall: true },
    });
    const cheap = legacyModel('openai', 'luna', {
      family: 'gpt',
      capabilities: { ...capabilities, toolCall: true },
      cost: baseSchedule(1, 1),
    });
    expect(resolveFast({ providerID: 'openai', modelID: 'gpt-sol' }, [expensiveWithoutCost, cheap])).toEqual({
      providerID: 'openai',
      modelID: 'luna',
    });
    expect(resolveFast({ providerID: 'openai', modelID: 'gpt-sol' }, [self])).toBeUndefined();
  });

  test('keeps catalog order when eligible siblings have equal costs', () => {
    const first = legacyModel('openai', 'first', {
      family: 'gpt',
      capabilities: { ...capabilities, toolCall: true },
      cost: baseSchedule(1, 1),
    });
    const second = legacyModel('openai', 'second', {
      family: 'gpt',
      capabilities: { ...capabilities, toolCall: true },
      cost: baseSchedule(1, 1),
    });
    expect(resolveFast({ ...sol, variant: 'medium' }, [self, first, second])).toEqual({
      providerID: 'openai',
      modelID: 'first',
    });
  });

  test('chooses a cheaper compatible model in the same inferred generation', () => {
    const parent = { providerID: 'acme', modelID: 'nebula-9-grand', variant: 'high' as const };
    const enabled = [
      enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48), { family: 'nebula-grand' }),
      enabledModel('acme', 'nebula-9-middle', baseSchedule(4, 16), { family: 'nebula-middle' }),
      enabledModel('acme', 'nebula-9-small', baseSchedule(1, 4), { family: 'nebula-small' }),
    ];
    const modelsDev = syntheticCatalog([
      { canonicalID: 'acme/nebula-9-grand', family: 'nebula-grand', cost: { input: 12, output: 48 } },
      { canonicalID: 'acme/nebula-9-middle', family: 'nebula-middle', cost: { input: 4, output: 16 } },
      { canonicalID: 'acme/nebula-9-small', family: 'nebula-small', cost: { input: 1, output: 4 } },
    ]);

    expect(resolveFast(parent, enabled, { modelsDev })).toEqual({
      providerID: 'acme',
      modelID: 'nebula-9-small',
      variant: 'low',
    });
  });

  test('routes GPT-6 Astra and Sol to Luna from local naming shapes', () => {
    const enabled = [
      enabledModel('openai', 'gpt-6-astra', baseSchedule(10, 50), { family: 'gpt-astra' }),
      enabledModel('openai', 'gpt-6-sol', baseSchedule(2.5, 15), { family: 'gpt-sol' }),
      enabledModel('openai', 'gpt-6-luna', baseSchedule(0.1, 0.5), { family: 'gpt-luna' }),
    ];
    const modelsDev = syntheticCatalog([
      { canonicalID: 'openai/gpt-6-astra', family: 'gpt-astra', cost: { input: 10, output: 50 } },
      { canonicalID: 'openai/gpt-6-sol', family: 'gpt-sol', cost: { input: 2.5, output: 15 } },
      { canonicalID: 'openai/gpt-6-luna', family: 'gpt-luna', cost: { input: 0.1, output: 0.5 } },
    ]);
    expect(
      resolveFast({ providerID: 'openai', modelID: 'gpt-6-astra', variant: 'high' }, enabled, { modelsDev }),
    ).toEqual({
      providerID: 'openai',
      modelID: 'gpt-6-luna',
      variant: 'low',
    });
    expect(
      resolveFast({ providerID: 'openai', modelID: 'gpt-6-sol', variant: 'high' }, enabled, { modelsDev }),
    ).toEqual({
      providerID: 'openai',
      modelID: 'gpt-6-luna',
      variant: 'low',
    });
    const astra = { providerID: 'openai', modelID: 'gpt-6-astra', variant: 'high' };
    expect(resolveFastDecision(astra, enabled, { modelsDev }).rungs).toEqual([
      { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'low' },
      { providerID: 'openai', modelID: 'gpt-6-sol', variant: 'low' },
      { providerID: 'openai', modelID: 'gpt-6-astra', variant: 'low' },
    ]);
    expect(
      resolveFastDecision({ ...astra, modelID: 'gpt-6-sol' }, enabled, { modelsDev }).rungs.map((r) => r.modelID),
    ).toEqual(['gpt-6-luna', 'gpt-6-sol']);
  });

  test('routes Claude Fable 5.1 and Opus 5.5 to Sonnet 5', () => {
    const enabled = [
      enabledModel('anthropic', 'claude-fable-5-1', baseSchedule(5, 25), { family: 'claude-fable' }),
      enabledModel('anthropic', 'claude-opus-5-5', baseSchedule(5, 25), { family: 'claude-opus' }),
      enabledModel('anthropic', 'claude-sonnet-5', baseSchedule(1, 5), { family: 'claude-sonnet' }),
    ];
    const modelsDev = syntheticCatalog([
      { canonicalID: 'anthropic/claude-fable-5-1', family: 'claude-fable', cost: { input: 5, output: 25 } },
      { canonicalID: 'anthropic/claude-opus-5-5', family: 'claude-opus', cost: { input: 5, output: 25 } },
      { canonicalID: 'anthropic/claude-sonnet-5', family: 'claude-sonnet', cost: { input: 1, output: 5 } },
    ]);
    expect(
      resolveFast({ providerID: 'anthropic', modelID: 'claude-fable-5-1', variant: 'high' }, enabled, { modelsDev }),
    ).toEqual({ providerID: 'anthropic', modelID: 'claude-sonnet-5', variant: 'low' });
    expect(
      resolveFast({ providerID: 'anthropic', modelID: 'claude-opus-5-5', variant: 'high' }, enabled, { modelsDev }),
    ).toEqual({ providerID: 'anthropic', modelID: 'claude-sonnet-5', variant: 'low' });
    expect(
      resolveFastDecision({ providerID: 'anthropic', modelID: 'claude-fable-5-1', variant: 'high' }, enabled, {
        modelsDev,
      }).rungs.map((r) => r.modelID),
    ).toEqual(['claude-sonnet-5', 'claude-fable-5-1']);
  });

  test('routes Claude Agent aliases with subscription pricing to the cheapest same-generation model', () => {
    const modelsDev = syntheticCatalog([
      { canonicalID: 'anthropic/claude-fable-5-1', family: 'claude-fable', cost: { input: 10, output: 50 } },
      { canonicalID: 'anthropic/claude-opus-5-5', family: 'claude-opus', cost: { input: 4, output: 20 } },
      { canonicalID: 'anthropic/claude-haiku-5-5', family: 'claude-haiku', cost: { input: 0.1, output: 0.5 } },
    ]);
    for (const [id, name] of [
      ['anthropic/claude-fable-5-1', 'Claude Fable 5.1'],
      ['anthropic/claude-opus-5-5', 'Claude Opus 5.5'],
      ['anthropic/claude-haiku-5-5', 'Claude Haiku 5.5'],
    ] as const) {
      modelsDev.models[id] = { ...modelsDev.models[id]!, name };
    }
    const enabled = [
      claudeAgentModel('fable', 'Fable 5.1'),
      claudeAgentModel('opus', 'Opus 5.5'),
      claudeAgentModel('haiku', 'Haiku 5.5'),
    ];

    expect(resolveFastDecision({ providerID: 'claude-agent', modelID: 'fable' }, enabled, { modelsDev })).toEqual({
      rungs: [
        { providerID: 'claude-agent', modelID: 'haiku', variant: 'low' },
        { providerID: 'claude-agent', modelID: 'opus', variant: 'low' },
      ],
      ladder: [
        {
          ref: { providerID: 'claude-agent', modelID: 'haiku', variant: 'low' },
          tier: 'lookup',
          costRatio: 0.01,
          label: 'claude-agent/haiku#low',
        },
        {
          ref: { providerID: 'claude-agent', modelID: 'opus', variant: 'low' },
          tier: 'bounded',
          costRatio: 0.4,
          label: 'claude-agent/opus#low',
        },
      ],
      reason: 'same_generation_cheaper',
    });
    expect(resolveFastDecision({ providerID: 'claude-agent', modelID: 'opus' }, enabled, { modelsDev })).toEqual({
      rungs: [{ providerID: 'claude-agent', modelID: 'haiku', variant: 'low' }],
      ladder: [
        {
          ref: { providerID: 'claude-agent', modelID: 'haiku', variant: 'low' },
          tier: 'lookup',
          costRatio: 0.025,
          label: 'claude-agent/haiku#low',
        },
      ],
      reason: 'same_generation_cheaper',
    });
  });

  test('does not select an older major generation', () => {
    const enabled = [
      enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48), { family: 'nebula-grand' }),
      enabledModel('acme', 'nebula-8-small', baseSchedule(1, 4), { family: 'nebula-small' }),
    ];
    const modelsDev = syntheticCatalog([
      { canonicalID: 'acme/nebula-9-grand', family: 'nebula-grand', cost: { input: 12, output: 48 } },
      { canonicalID: 'acme/nebula-8-small', family: 'nebula-small', cost: { input: 1, output: 4 } },
    ]);
    expect(
      resolveFast({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'high' }, enabled, { modelsDev }),
    ).toEqual({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'low' });
  });

  test('rejects a candidate that exists only on another provider', () => {
    const enabled = [
      enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48), { family: 'nebula-grand' }),
      enabledModel('other', 'nebula-9-small', baseSchedule(1, 4), { family: 'nebula-small' }),
    ];
    const modelsDev = syntheticCatalog([
      { canonicalID: 'acme/nebula-9-grand', family: 'nebula-grand', cost: { input: 12, output: 48 } },
      { canonicalID: 'other/nebula-9-small', family: 'nebula-small', cost: { input: 1, output: 4 } },
    ]);
    expect(
      resolveFast({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'high' }, enabled, { modelsDev }),
    ).toEqual({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'low' });
  });

  test('rejects missing tools, smaller context, deprecated status, and inverted prices', () => {
    const parent = enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48), { family: 'nebula-grand' });

    const noTools = enabledModel('acme', 'nebula-9-small', baseSchedule(1, 4), {
      family: 'nebula-small',
      capabilities: { ...capabilities, toolCall: false },
    });
    expect(
      resolveFast({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'high' }, [parent, noTools], {
        modelsDev: nebulaCatalog('nebula-9-small', { input: 1, output: 4 }),
      }),
    ).toEqual({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'low' });

    const smallContext = enabledModel('acme', 'nebula-9-small', baseSchedule(1, 4), {
      family: 'nebula-small',
      limits: { context: 1000, output: 16_000 },
    });
    expect(
      resolveFast({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'high' }, [parent, smallContext], {
        modelsDev: nebulaCatalog('nebula-9-small', { input: 1, output: 4 }),
      }),
    ).toEqual({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'low' });

    const deprecated = enabledModel('acme', 'nebula-9-small', baseSchedule(1, 4), {
      family: 'nebula-small',
      status: 'deprecated',
    });
    expect(
      resolveFast({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'high' }, [parent, deprecated], {
        modelsDev: nebulaCatalog('nebula-9-small', { input: 1, output: 4 }),
      }),
    ).toEqual({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'low' });

    const inverted = enabledModel('acme', 'nebula-9-small', baseSchedule(1, 80), { family: 'nebula-small' });
    expect(
      resolveFast({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'high' }, [parent, inverted], {
        modelsDev: nebulaCatalog('nebula-9-small', { input: 1, output: 80 }),
      }),
    ).toEqual({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'low' });
  });

  test('prefers cross-model over same-model low, and explicit routes over both', () => {
    const enabled = [
      enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48), { family: 'nebula-grand' }),
      enabledModel('acme', 'nebula-9-small', baseSchedule(1, 4), { family: 'nebula-small' }),
    ];
    const modelsDev = syntheticCatalog([
      { canonicalID: 'acme/nebula-9-grand', family: 'nebula-grand', cost: { input: 12, output: 48 } },
      { canonicalID: 'acme/nebula-9-small', family: 'nebula-small', cost: { input: 1, output: 4 } },
    ]);
    const parent = { providerID: 'acme', modelID: 'nebula-9-grand', variant: 'high' as const };
    expect(resolveFast(parent, enabled, { modelsDev })).toEqual({
      providerID: 'acme',
      modelID: 'nebula-9-small',
      variant: 'low',
    });
    expect(
      resolveFast(parent, enabled, {
        modelsDev,
        routes: [{ parent: { model: 'acme/nebula-9-grand' }, fast: { model: 'other/forced' } }],
      }),
    ).toEqual({ providerID: 'other', modelID: 'forced' });
  });

  test('falls back to same-model low when metadata is absent', () => {
    const enabled = [enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48), { family: 'nebula-grand' })];
    const parent = { providerID: 'acme', modelID: 'nebula-9-grand', variant: 'high' as const };
    expect(resolveFast(parent, enabled)).toEqual({
      providerID: 'acme',
      modelID: 'nebula-9-grand',
      variant: 'low',
    });
    expect(resolveFastDecision(parent, enabled).details).toEqual({ crossModel: 'models_dev_unavailable' });
  });

  test('uses Models.dev list prices when OpenCode reports subscription cost', () => {
    const modelsDev = syntheticCatalog([
      { canonicalID: 'openai/gpt-5.6-sol', family: 'gpt-sol', cost: { input: 4, output: 20 } },
      { canonicalID: 'openai/gpt-5.6-luna', family: 'gpt-luna', cost: { input: 0.2, output: 1.2 } },
    ]);
    const parent = { providerID: 'openai', modelID: 'gpt-5.6-sol', variant: 'high' as const };
    const luna = enabledModel('openai', 'gpt-5.6-luna', baseSchedule(0, 0), { family: 'gpt-luna' });
    const subscribed = enabledModel('openai', 'gpt-5.6-sol', baseSchedule(0, 0), { family: 'gpt-sol' });
    expect(resolveFast(parent, [subscribed, luna], { modelsDev })).toEqual({
      providerID: 'openai',
      modelID: 'gpt-5.6-luna',
      variant: 'low',
    });
  });

  test('explains why a cheaper model in another major is not selected', () => {
    const enabled = [
      enabledModel('openai', 'gpt-5.6-sol', baseSchedule(4, 20), { family: 'gpt-sol' }),
      enabledModel('openai', 'gpt-6-luna', baseSchedule(0.1, 0.5), { family: 'gpt-luna' }),
    ];
    const modelsDev = syntheticCatalog([
      { canonicalID: 'openai/gpt-5.6-sol', family: 'gpt-sol', cost: { input: 4, output: 20 } },
      { canonicalID: 'openai/gpt-6-luna', family: 'gpt-luna', cost: { input: 0.1, output: 0.5 } },
    ]);
    const decision = resolveFastDecision({ providerID: 'openai', modelID: 'gpt-5.6-sol', variant: 'high' }, enabled, {
      modelsDev,
    });
    expect(decision).toMatchObject({
      reason: 'same_model_low',
      rungs: [{ providerID: 'openai', modelID: 'gpt-5.6-sol', variant: 'low' }],
      details: { crossModel: 'no_eligible_candidate' },
    });
  });

  test('fills family from source or canonical metadata', () => {
    const parent = { providerID: 'acme', modelID: 'nebula-9-grand', variant: 'high' as const };
    const enabled = [
      enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48)),
      enabledModel('acme', 'nebula-9-small', baseSchedule(1, 4)),
    ].map((model) => omit(model, ['family']));
    const modelsDev = syntheticCatalog([
      { canonicalID: 'acme/nebula-9-grand', family: 'nebula-grand', cost: { input: 12, output: 48 } },
      { canonicalID: 'acme/nebula-9-small', family: 'nebula-small', cost: { input: 1, output: 4 } },
    ]);
    const cheaper = { providerID: 'acme', modelID: 'nebula-9-small', variant: 'low' };

    expect(resolveFast(parent, enabled, { modelsDev })).toEqual(cheaper);

    const sourceWithoutFamily = structuredClone(modelsDev);
    for (const provider of Object.values(sourceWithoutFamily.providers)) {
      for (const model of Object.values(provider.models)) {
        delete (model as { family?: string }).family;
      }
    }
    expect(resolveFast(parent, enabled, { modelsDev: sourceWithoutFamily })).toEqual(cheaper);

    const unresolved = { ...sourceWithoutFamily, models: {} };
    expect(resolveFast(parent, enabled, { modelsDev: unresolved })).toEqual({
      providerID: 'acme',
      modelID: 'nebula-9-grand',
      variant: 'low',
    });
  });

  test('rejects a cheaper list price that is not cheaper on the market', () => {
    const enabled = [
      enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48), { family: 'nebula-grand' }),
      enabledModel('acme', 'nebula-9-small', baseSchedule(1, 4), { family: 'nebula-small' }),
    ];
    const modelsDev = structuredClone(
      syntheticCatalog([
        { canonicalID: 'acme/nebula-9-grand', family: 'nebula-grand', cost: { input: 12, output: 48 } },
        { canonicalID: 'acme/nebula-9-small', family: 'nebula-small', cost: { input: 1, output: 4 } },
      ]),
    );
    const expensive = providerModel('nebula-9-small', 'nebula-small', { input: 20, output: 80 });
    for (const id of ['other', 'third']) {
      modelsDev.providers[id] = {
        id,
        env: [],
        npm: 'none',
        name: id,
        doc: 'https://example.test',
        models: { 'nebula-9-small': expensive },
      };
    }

    expect(
      resolveFastDecision({ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'high' }, enabled, { modelsDev }),
    ).toMatchObject({
      reason: 'same_model_low',
      rungs: [{ providerID: 'acme', modelID: 'nebula-9-grand', variant: 'low' }],
      details: { crossModel: 'no_eligible_candidate' },
    });
  });

  test('builds a three-rung ladder for a four-tier family and drops superseded versions', () => {
    const tiers = [
      // Live Models.dev prices, 2026-11.
      ['claude-fable-5-2', 'claude-fable', 8, 40, '2026-11-09'],
      ['claude-fable-5-1', 'claude-fable', 10, 50, '2026-09-01'],
      ['claude-opus-5', 'claude-opus', 5, 25, '2026-07-24'],
      ['claude-opus-5-5', 'claude-opus', 4, 20, '2026-09-22'],
      ['claude-sonnet-5', 'claude-sonnet', 2, 10, '2026-06-29'],
      ['claude-sonnet-5-5', 'claude-sonnet', 2, 10, '2026-09-28'],
      ['claude-haiku-5-5', 'claude-haiku', 0.1, 0.5, '2026-10-07'],
    ] as const;
    const enabled = tiers.map(([id, family, input, output, releaseDate]) =>
      enabledModel('anthropic', id, baseSchedule(input, output), { family, releaseDate }),
    );
    const modelsDev = syntheticCatalog(
      tiers.map(([id, family, input, output, releaseDate]) => ({
        canonicalID: `anthropic/${id}`,
        family,
        cost: { input, output },
        releaseDate,
      })),
    );
    const decision = resolveFastDecision(
      { providerID: 'anthropic', modelID: 'claude-fable-5-2', variant: 'high' },
      enabled,
      { modelsDev },
    );
    // Sonnet 5 and 5.5 tie on price (superseded drops older versions); >2 cross-model rungs collapse to [cheapest, strongest] + focused.
    expect(decision.rungs.map((rung) => rung.modelID)).toEqual([
      'claude-haiku-5-5',
      'claude-opus-5-5',
      'claude-fable-5-2',
    ]);
    // Fable 5.1 costs more than the parent, so it is excluded on price rather than superseded.
    expect(decision.details).toEqual({ superseded: 2 });

    // Mid-cost automatic candidates (all above 0.15 ratio) still assign lookup to the cheapest rung when >=2 cross-model rungs exist.
    const midCostEnabled = [
      enabledModel('acme', 'nova-5-grand', baseSchedule(10, 100), { family: 'nova-grand' }),
      enabledModel('acme', 'nova-5-fast', baseSchedule(2, 20), { family: 'nova-fast' }),
      enabledModel('acme', 'nova-5-mid', baseSchedule(3.5, 35), { family: 'nova-mid' }),
      enabledModel('acme', 'nova-5-strong', baseSchedule(6, 60), { family: 'nova-strong' }),
    ];
    const midCostCatalog = syntheticCatalog([
      { canonicalID: 'acme/nova-5-grand', family: 'nova-grand', cost: { input: 10, output: 100 } },
      { canonicalID: 'acme/nova-5-fast', family: 'nova-fast', cost: { input: 2, output: 20 } },
      { canonicalID: 'acme/nova-5-mid', family: 'nova-mid', cost: { input: 3.5, output: 35 } },
      { canonicalID: 'acme/nova-5-strong', family: 'nova-strong', cost: { input: 6, output: 60 } },
    ]);
    const midCostDecision = resolveFastDecision(
      { providerID: 'acme', modelID: 'nova-5-grand', variant: 'high' },
      midCostEnabled,
      { modelsDev: midCostCatalog },
    );
    expect(midCostDecision.ladder.map((rung) => [rung.ref.modelID, rung.tier])).toEqual([
      ['nova-5-fast', 'lookup'],
      ['nova-5-strong', 'bounded'],
      ['nova-5-grand', 'focused'],
    ]);
  });

  test('does not restore superseded or capability-rejected models through legacy fallback', () => {
    const parent = enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48));
    const incompatibleCatalog = syntheticCatalog([
      { canonicalID: 'acme/nebula-9-grand', family: 'nebula-tier', cost: { input: 12, output: 48 } },
      { canonicalID: 'acme/nebula-9-small', family: 'nebula-tier', cost: { input: 1, output: 4 } },
    ]);
    const incompatible = enabledModel('acme', 'nebula-9-small', baseSchedule(1, 4), {
      limits: { context: 1000, output: 16_000 },
    });
    const ref = { providerID: 'acme', modelID: parent.modelID };

    expect(resolveFast(ref, [parent, incompatible], { modelsDev: incompatibleCatalog })).toBeUndefined();
    expect(
      resolveFast({ ...ref, variant: 'high' }, [parent, incompatible], { modelsDev: incompatibleCatalog }),
    ).toEqual({ ...ref, variant: 'low' });
    expect(resolveFast(ref, [parent, incompatible])).toEqual({
      ...ref,
      modelID: incompatible.modelID,
      variant: 'low',
    });

    const supersededCatalog = syntheticCatalog([
      { canonicalID: 'acme/nebula-9-grand', family: 'nebula-tier', cost: { input: 12, output: 48 } },
      { canonicalID: 'acme/nebula-9-alpha', family: 'nebula-tier', cost: { input: 2, output: 20 } },
      { canonicalID: 'acme/nebula-9-beta', family: 'nebula-tier', cost: { input: 6, output: 8 } },
      {
        canonicalID: 'acme/nebula-9-older',
        family: 'nebula-tier',
        cost: { input: 8, output: 20 },
        releaseDate: '2029-01-01',
      },
    ]);
    const alpha = omit(enabledModel('acme', 'nebula-9-alpha', baseSchedule(2, 20)), ['family']);
    const beta = omit(enabledModel('acme', 'nebula-9-beta', baseSchedule(6, 8)), ['family']);
    const older = enabledModel('acme', 'nebula-9-older', baseSchedule(8, 20), { releaseDate: '2029-01-01' });

    expect(resolveFast(ref, [parent, alpha, beta, older], { modelsDev: supersededCatalog })).toBeUndefined();
    expect(resolveFast(ref, [parent, older])).toEqual({ ...ref, modelID: older.modelID, variant: 'low' });
    expect(resolveFast(ref, [parent, older], { modelsDev: { models: {}, providers: {} } })).toEqual({
      ...ref,
      modelID: older.modelID,
      variant: 'low',
    });
  });

  test('preserves legacy fallback for siblings without supersession or capability exclusions', () => {
    const parent = enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48));
    const incompatible = enabledModel('acme', 'nebula-9-small', baseSchedule(1, 4), {
      limits: { context: 1000, output: 16_000 },
    });
    const legacy = enabledModel('acme', 'nebula-8-small', baseSchedule(2, 8));
    const modelsDev = syntheticCatalog([
      { canonicalID: 'acme/nebula-9-grand', family: 'nebula-tier', cost: { input: 12, output: 48 } },
      { canonicalID: 'acme/nebula-9-small', family: 'nebula-tier', cost: { input: 1, output: 4 } },
      { canonicalID: 'acme/nebula-8-small', family: 'nebula-tier', cost: { input: 2, output: 8 } },
    ]);

    expect(
      resolveFastDecision({ providerID: 'acme', modelID: parent.modelID }, [parent, incompatible, legacy], {
        modelsDev,
      }),
    ).toMatchObject({
      reason: 'exact_family_sibling',
      rungs: [{ providerID: 'acme', modelID: legacy.modelID, variant: 'low' }],
    });
  });

  test('reports incomparable candidates dropped from the ladder', () => {
    const enabled = [
      enabledModel('openai', 'gpt-6-astra', baseSchedule(10, 50), { family: 'gpt-astra' }),
      enabledModel('openai', 'gpt-6-sol', baseSchedule(2, 20), { family: 'gpt-sol' }),
      enabledModel('openai', 'gpt-6-terra', baseSchedule(6, 8), { family: 'gpt-terra' }),
      enabledModel('openai', 'gpt-6-luna', baseSchedule(0.1, 0.5), { family: 'gpt-luna' }),
    ];
    const modelsDev = syntheticCatalog([
      { canonicalID: 'openai/gpt-6-astra', family: 'gpt-astra', cost: { input: 10, output: 50 } },
      { canonicalID: 'openai/gpt-6-sol', family: 'gpt-sol', cost: { input: 2, output: 20 } },
      { canonicalID: 'openai/gpt-6-terra', family: 'gpt-terra', cost: { input: 6, output: 8 } },
      { canonicalID: 'openai/gpt-6-luna', family: 'gpt-luna', cost: { input: 0.1, output: 0.5 } },
    ]);
    expect(
      resolveFastDecision({ providerID: 'openai', modelID: 'gpt-6-astra', variant: 'high' }, enabled, { modelsDev }),
    ).toEqual({
      rungs: [
        { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'low' },
        { providerID: 'openai', modelID: 'gpt-6-astra', variant: 'low' },
      ],
      ladder: [
        {
          ref: { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'low' },
          tier: 'lookup',
          costRatio: 0.01,
          label: 'openai/gpt-6-luna#low',
        },
        {
          ref: { providerID: 'openai', modelID: 'gpt-6-astra', variant: 'low' },
          tier: 'focused',
          costRatio: 1,
          label: 'openai/gpt-6-astra#low',
        },
      ],
      reason: 'same_generation_cheaper',
      details: { crossModel: 'incomparable_candidates', dropped: 2 },
    });
  });

  test('treats a same-price speed alias as one candidate and picks the base ID', () => {
    const enabled = [
      enabledModel('openai', 'gpt-6-sol', baseSchedule(2, 10), { family: 'gpt-sol' }),
      enabledModel('openai', 'gpt-6-terra-fast', baseSchedule(1, 5), { family: 'gpt-terra', sourceID: 'gpt-6-terra' }),
      enabledModel('openai', 'gpt-6-terra', baseSchedule(1, 5), { family: 'gpt-terra' }),
    ];
    const modelsDev = syntheticCatalog([
      { canonicalID: 'openai/gpt-6-sol', family: 'gpt-sol', cost: { input: 2, output: 10 } },
      { canonicalID: 'openai/gpt-6-terra', family: 'gpt-terra', cost: { input: 1, output: 5 } },
    ]);

    expect(
      resolveFastDecision({ providerID: 'openai', modelID: 'gpt-6-sol', variant: 'high' }, enabled, { modelsDev }),
    ).toEqual({
      rungs: [
        { providerID: 'openai', modelID: 'gpt-6-terra', variant: 'low' },
        { providerID: 'openai', modelID: 'gpt-6-sol', variant: 'low' },
      ],
      ladder: [
        {
          ref: { providerID: 'openai', modelID: 'gpt-6-terra', variant: 'low' },
          tier: 'bounded',
          costRatio: 0.5,
          label: 'openai/gpt-6-terra#low',
        },
        {
          ref: { providerID: 'openai', modelID: 'gpt-6-sol', variant: 'low' },
          tier: 'focused',
          costRatio: 1,
          label: 'openai/gpt-6-sol#low',
        },
      ],
      reason: 'same_generation_cheaper',
    });
  });

  test('keeps explicit route order and drops invalid rungs', () => {
    const routes: Array<Route> = [
      {
        parent: { model: 'openai/gpt-sol' },
        fast: [
          { model: 'openai/gpt-luna', variant: 'low' },
          { model: 'openai/gpt-sol', variant: 'max' },
          { model: 'openai/gpt-terra' },
        ],
      },
    ];
    expect(resolveFastDecision(sol, [], { routes })).toEqual({
      rungs: [
        { providerID: 'openai', modelID: 'gpt-luna', variant: 'low' },
        { providerID: 'openai', modelID: 'gpt-terra' },
      ],
      ladder: [
        {
          ref: { providerID: 'openai', modelID: 'gpt-luna', variant: 'low' },
          tier: 'lookup',
          label: 'openai/gpt-luna#low',
        },
        {
          ref: { providerID: 'openai', modelID: 'gpt-terra' },
          tier: 'bounded',
          label: 'openai/gpt-terra',
        },
      ],
      reason: 'explicit_route',
    });
  });

  test('drops explicit route rungs priced above the parent model while keeping cheaper or unpriced rungs', () => {
    const parent = enabledModel('openai', 'gpt-6-sol', baseSchedule(2, 10), { family: 'gpt-sol' });
    const cheaper = enabledModel('openai', 'gpt-6-luna', baseSchedule(0.1, 0.5), { family: 'gpt-luna' });
    const pricier = enabledModel('openai', 'gpt-6-astra', baseSchedule(10, 50), { family: 'gpt-astra' });
    const pricierInput = enabledModel('openai', 'gpt-6-inverted', baseSchedule(3, 5), { family: 'gpt-inverted' });

    const routes: Array<Route> = [
      {
        parent: { model: 'openai/gpt-6-sol' },
        fast: [
          { model: 'openai/gpt-6-luna', variant: 'low' },
          { model: 'openai/gpt-6-astra', variant: 'low' },
          { model: 'openai/gpt-6-inverted', variant: 'low' },
          { model: 'custom/unpriced-model', variant: 'low' },
        ],
      },
    ];

    expect(
      resolveFastDecision(
        { providerID: 'openai', modelID: 'gpt-6-sol', variant: 'high' },
        [parent, cheaper, pricier, pricierInput],
        { routes },
      ),
    ).toMatchObject({
      reason: 'explicit_route',
      rungs: [
        { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'low' },
        { providerID: 'custom', modelID: 'unpriced-model', variant: 'low' },
      ],
    });

    expect(
      resolveFastDecision({ providerID: 'openai', modelID: 'gpt-6-sol', variant: 'high' }, [parent, pricier], {
        routes: [{ parent: { model: 'openai/gpt-6-sol' }, fast: [{ model: 'openai/gpt-6-astra', variant: 'low' }] }],
      }),
    ).toMatchObject({
      reason: 'same_model_low',
      rungs: [{ providerID: 'openai', modelID: 'gpt-6-sol', variant: 'low' }],
    });

    // Explicit route variants that are no longer supported by the known catalog model are dropped.
    const lunaNoneOnly: EnabledModel = { ...cheaper, variants: new Set(['none']) };
    expect(
      resolveFastDecision({ providerID: 'openai', modelID: 'gpt-6-sol', variant: 'high' }, [parent, lunaNoneOnly], {
        routes: [
          {
            parent: { model: 'openai/gpt-6-sol' },
            fast: [
              { model: 'openai/gpt-6-luna', variant: 'low' },
              { model: 'openai/gpt-6-luna', variant: 'none' },
            ],
          },
        ],
      }),
    ).toMatchObject({
      reason: 'explicit_route',
      rungs: [{ providerID: 'openai', modelID: 'gpt-6-luna', variant: 'none' }],
    });
  });

  test('collapses automatic ladders with >2 cross-model candidates to at most 3 rungs (lookup, bounded, focused)', () => {
    const enabled = [
      enabledModel('openai', 'gpt-6-astra', baseSchedule(10, 40), {
        family: 'gpt-astra',
        variants: new Set(['low', 'high']),
      }),
      enabledModel('openai', 'gpt-6-sol', baseSchedule(4, 16), {
        family: 'gpt-sol',
        variants: new Set(['none', 'low', 'high']),
      }),
      enabledModel('openai', 'gpt-6-terra', baseSchedule(1, 4), {
        family: 'gpt-terra',
        variants: new Set(['none', 'low', 'high']),
      }),
      enabledModel('openai', 'gpt-6-luna', baseSchedule(0.1, 0.4), {
        family: 'gpt-luna',
        variants: new Set(['none', 'low', 'high']),
      }),
    ];
    const modelsDev = syntheticCatalog([
      { canonicalID: 'openai/gpt-6-astra', family: 'gpt-astra', cost: { input: 10, output: 40 } },
      { canonicalID: 'openai/gpt-6-sol', family: 'gpt-sol', cost: { input: 4, output: 16 } },
      { canonicalID: 'openai/gpt-6-terra', family: 'gpt-terra', cost: { input: 1, output: 4 } },
      { canonicalID: 'openai/gpt-6-luna', family: 'gpt-luna', cost: { input: 0.1, output: 0.4 } },
    ]);

    const decision = resolveFastDecision({ providerID: 'openai', modelID: 'gpt-6-astra', variant: 'high' }, enabled, {
      modelsDev,
    });
    expect(decision.reason).toBe('same_generation_cheaper');
    expect(decision.ladder).toEqual([
      {
        ref: { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'none' },
        tier: 'lookup',
        costRatio: 0.01,
        label: 'openai/gpt-6-luna#none',
      },
      {
        ref: { providerID: 'openai', modelID: 'gpt-6-sol', variant: 'low' },
        tier: 'bounded',
        costRatio: 0.4,
        label: 'openai/gpt-6-sol#low',
      },
      {
        ref: { providerID: 'openai', modelID: 'gpt-6-astra', variant: 'low' },
        tier: 'focused',
        costRatio: 1,
        label: 'openai/gpt-6-astra#low',
      },
    ]);
  });

  test('falls through when every explicit rung is invalid', () => {
    const routes: Array<Route> = [
      { parent: { model: 'openai/gpt-sol' }, fast: [{ model: 'openai/gpt-sol', variant: 'max' }] },
    ];
    expect(resolveFastDecision(sol, [self], { routes })).toEqual({
      rungs: [{ ...sol, variant: 'low' }],
      ladder: [
        {
          ref: { ...sol, variant: 'low' },
          tier: 'focused',
          costRatio: 1,
          label: 'openai/gpt-sol#low',
        },
      ],
      reason: 'same_model_low',
      details: { crossModel: 'models_dev_unavailable' },
    });
  });

  test('skips decision parents and incomplete candidates cleanly', () => {
    const modelsDev = syntheticCatalog([
      { canonicalID: 'acme/nebula-9-grand', family: 'nebula-grand', cost: { input: 12, output: 48 } },
      { canonicalID: 'acme/nebula-9-free', family: 'nebula-small', cost: { input: 0, output: 0 } },
      { canonicalID: 'acme/nebula-9-router', family: 'nebula-router', cost: { input: 1, output: 4 } },
    ]);
    const routerSource = modelsDev.providers.acme?.models['nebula-9-router'];
    if (routerSource) {
      modelsDev.providers.acme!.models['nebula-9-router'] = { ...routerSource, type: 'decision' };
    }
    const decisionCatalog = syntheticCatalog([
      { canonicalID: 'acme/nebula-9-grand', family: 'nebula-grand', cost: { input: 12, output: 48 } },
    ]);
    const grandSource = decisionCatalog.providers.acme?.models['nebula-9-grand'];
    if (grandSource) {
      decisionCatalog.providers.acme!.models['nebula-9-grand'] = { ...grandSource, type: 'decision' };
    }
    const parent = enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48), { family: 'nebula-grand' });
    expect(
      resolveFastDecision({ providerID: 'acme', modelID: 'nebula-9-grand' }, [parent], { modelsDev: decisionCatalog }),
    ).toEqual({
      rungs: [],
      ladder: [],
      reason: 'no_fast_target',
      details: { crossModel: 'parent_decision_model' },
    });

    const ambiguousSource = enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48), {
      sourceID: 'nebula-9-free',
      family: 'nebula-grand',
    });
    const noCanonical = enabledModel('acme', 'unknown-model', baseSchedule(1, 4));
    const noCost = omit(enabledModel('acme', 'nebula-9-free', baseSchedule(1, 4), { family: 'nebula-small' }), [
      'cost',
    ]);
    const noMarketCost = enabledModel('acme', 'nebula-9-free', baseSchedule(1, 4), { family: 'nebula-small' });
    const decisionCandidate = enabledModel('acme', 'nebula-9-router', baseSchedule(1, 4), { family: 'nebula-router' });
    delete modelsDev.providers.acme?.models['nebula-9-free'];

    expect(
      resolveFastDecision(
        { providerID: 'acme', modelID: 'nebula-9-grand' },
        [parent, noCanonical, noCost, noMarketCost, decisionCandidate],
        { modelsDev },
      ),
    ).toEqual({
      rungs: [],
      ladder: [],
      reason: 'no_fast_target',
      details: { crossModel: 'no_eligible_candidate' },
    });

    const clearedCost = omit(enabledModel('acme', 'nebula-9-grand', baseSchedule(12, 48), { family: 'nebula-grand' }), [
      'cost',
    ]);
    expect(
      resolveFastDecision({ providerID: 'acme', modelID: 'nebula-9-grand' }, [ambiguousSource, clearedCost], {
        modelsDev,
      }),
    ).toEqual({
      rungs: [],
      ladder: [],
      reason: 'no_fast_target',
      details: { crossModel: 'parent_unresolved', missing: ['canonical', 'market_cost'] },
    });
  });

  test('builds openai gpt-6.1-sol#high ladder excluding service-tier variants and appending parent#low', () => {
    const enabled = [
      enabledModel('openai', 'gpt-6.1-sol', baseSchedule(2, 10), {
        family: 'gpt-sol',
        canonical: 'openai/gpt-6.1-sol',
      }),
      enabledModel('openai', 'gpt-6.1-sol-flex', baseSchedule(1, 5), {
        family: 'gpt-sol',
        canonical: 'openai/gpt-6.1-sol',
        speedBase: 'gpt-6.1-sol',
      }),
      enabledModel('openai', 'gpt-6.1-terra', baseSchedule(1, 5), {
        family: 'gpt-terra',
        canonical: 'openai/gpt-6.1-terra',
      }),
      enabledModel('openai', 'gpt-6.1-terra-fast', baseSchedule(2, 10), {
        family: 'gpt-terra',
        canonical: 'openai/gpt-6.1-terra',
      }),
      enabledModel('openai', 'gpt-6.1-terra-flex', baseSchedule(0.5, 2.5), {
        family: 'gpt-terra',
        canonical: 'openai/gpt-6.1-terra',
      }),
      enabledModel('openai', 'gpt-6-luna', baseSchedule(0.1, 0.5), {
        family: 'gpt-luna',
        canonical: 'openai/gpt-6-luna',
      }),
      enabledModel('openai', 'gpt-6-luna-flex', baseSchedule(0.05, 0.25), {
        family: 'gpt-luna',
        canonical: 'openai/gpt-6-luna',
      }),
      enabledModel('openai', 'gpt-6-luna-ultrafast', baseSchedule(0.3, 1.5), {
        family: 'gpt-luna',
        canonical: 'openai/gpt-6-luna',
      }),
    ];
    const modelsDev = syntheticCatalog([
      { canonicalID: 'openai/gpt-6.1-sol', family: 'gpt-sol', cost: { input: 2, output: 10 } },
      { canonicalID: 'openai/gpt-6.1-terra', family: 'gpt-terra', cost: { input: 1, output: 5 } },
      { canonicalID: 'openai/gpt-6-luna', family: 'gpt-luna', cost: { input: 0.1, output: 0.5 } },
    ]);

    const decision = resolveFastDecision({ providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'high' }, enabled, {
      modelsDev,
    });

    expect(decision).toEqual({
      rungs: [
        { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'low' },
        { providerID: 'openai', modelID: 'gpt-6.1-terra', variant: 'low' },
        { providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'low' },
      ],
      ladder: [
        {
          ref: { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'low' },
          tier: 'lookup',
          costRatio: 0.05,
          label: 'openai/gpt-6-luna#low',
        },
        {
          ref: { providerID: 'openai', modelID: 'gpt-6.1-terra', variant: 'low' },
          tier: 'bounded',
          costRatio: 0.5,
          label: 'openai/gpt-6.1-terra#low',
        },
        {
          ref: { providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'low' },
          tier: 'focused',
          costRatio: 1,
          label: 'openai/gpt-6.1-sol#low',
        },
      ],
      reason: 'same_generation_cheaper',
    });

    // Without a base model present on the same provider, a service-tier variant stays usable even if another provider has the base.
    const onlyFlex = [
      ...enabled.filter((model) => model.modelID === 'gpt-6.1-sol' || model.modelID === 'gpt-6-luna-flex'),
      enabledModel('openrouter', 'openai/gpt-6-luna', baseSchedule(0.1, 0.5), {
        family: 'gpt-luna',
        canonical: 'openai/gpt-6-luna',
      }),
    ];
    expect(
      resolveFast({ providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'high' }, onlyFlex, { modelsDev }),
    ).toEqual({ providerID: 'openai', modelID: 'gpt-6-luna-flex', variant: 'low' });

    // An ineligible same-provider base model still suppresses its service-tier variant.
    const withIneligibleBase = [
      enabledModel('openai', 'gpt-6.1-sol', baseSchedule(2, 10), {
        family: 'gpt-sol',
        canonical: 'openai/gpt-6.1-sol',
      }),
      enabledModel('openai', 'gpt-6-luna', baseSchedule(0.1, 0.5), {
        family: 'gpt-luna',
        canonical: 'openai/gpt-6-luna',
        capabilities: { ...capabilities, toolCall: false },
      }),
      enabledModel('openai', 'gpt-6-luna-flex', baseSchedule(0.05, 0.25), {
        family: 'gpt-luna',
        canonical: 'openai/gpt-6-luna',
      }),
    ];
    expect(
      resolveFast({ providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'high' }, withIneligibleBase, {
        modelsDev,
      }),
    ).toEqual({ providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'low' });

    const legacyFlexOnly = enabled.filter(
      (model) => model.modelID === 'gpt-6.1-sol' || model.modelID === 'gpt-6.1-sol-flex',
    );
    expect(resolveFast({ providerID: 'openai', modelID: 'gpt-6.1-sol' }, legacyFlexOnly)).toBeUndefined();
    expect(
      resolveFast({ providerID: 'openai', modelID: 'gpt-6.1-sol-fast' }, [
        ...legacyFlexOnly,
        enabledModel('openai', 'gpt-6.1-sol-fast', baseSchedule(4, 20), { family: 'gpt-sol' }),
      ]),
    ).toEqual({ providerID: 'openai', modelID: 'gpt-6.1-sol-flex', variant: 'low' });
  });

  test('does not let expensive newer models supersede cheaper same-family google gemini-4 models', () => {
    const gemini = [
      ['gemini-4-neon', 'gemini', 3, 15, '2026-11-18', 65_536],
      ['gemini-4-hydrogen', 'gemini', 1.5, 7.5, '2026-11-12', 65_536],
      ['gemini-4-carbon', 'gemini', 2, 10, '2026-11-10', 32_768],
      ['gemini-4-argon', 'gemini', 2, 10, '2026-10-13', 65_536],
    ] as const;

    const enabled = gemini.map(([id, family, input, output, releaseDate, maxOut]) =>
      enabledModel('google', id, baseSchedule(input, output), {
        family,
        releaseDate,
        limits: { context: 1_048_576, output: maxOut },
      }),
    );
    const modelsDev = syntheticCatalog(
      gemini.map(([id, family, input, output, releaseDate]) => ({
        canonicalID: `google/${id}`,
        family,
        cost: { input, output },
        releaseDate,
      })),
    );

    const highDecision = resolveFastDecision(
      { providerID: 'google', modelID: 'gemini-4-neon', variant: 'high' },
      enabled,
      { modelsDev },
    );
    expect(highDecision).toEqual({
      rungs: [
        { providerID: 'google', modelID: 'gemini-4-hydrogen', variant: 'low' },
        { providerID: 'google', modelID: 'gemini-4-neon', variant: 'low' },
      ],
      ladder: [
        {
          ref: { providerID: 'google', modelID: 'gemini-4-hydrogen', variant: 'low' },
          tier: 'bounded',
          costRatio: 0.5,
          label: 'google/gemini-4-hydrogen#low',
        },
        {
          ref: { providerID: 'google', modelID: 'gemini-4-neon', variant: 'low' },
          tier: 'focused',
          costRatio: 1,
          label: 'google/gemini-4-neon#low',
        },
      ],
      reason: 'same_generation_cheaper',
      details: { superseded: 2 },
    });

    const mediumDecision = resolveFastDecision(
      { providerID: 'google', modelID: 'gemini-4-neon', variant: 'medium' },
      enabled,
      { modelsDev },
    );
    expect(mediumDecision.ladder).toEqual([
      {
        ref: { providerID: 'google', modelID: 'gemini-4-hydrogen', variant: 'low' },
        tier: 'lookup',
        costRatio: 0.5,
        label: 'google/gemini-4-hydrogen#low',
      },
    ]);
  });

  test('builds the openrouter Gemini 4 ladder from canonical models.dev metadata', () => {
    const gemini = [
      ['gemini-4-neon', 'gemini', 3, 15, '2026-11-18', 65_536],
      ['gemini-4-hydrogen', 'gemini', 1.5, 7.5, '2026-11-12', 65_536],
      ['gemini-4-carbon', 'gemini', 2, 10, '2026-11-10', 32_768],
      ['gemini-4-argon', 'gemini', 2, 10, '2026-10-13', 65_536],
    ] as const;

    const enabled = gemini.map(([id, family, input, output, releaseDate, maxOut]) =>
      enabledModel('openrouter', `google/${id}`, baseSchedule(input, output), {
        family,
        releaseDate,
        limits: { context: 1_048_576, output: maxOut },
      }),
    );
    const modelsDev = syntheticCatalog(
      gemini.map(([id, family, input, output, releaseDate]) => ({
        canonicalID: `google/${id}`,
        providerID: 'openrouter',
        modelID: `google/${id}`,
        family,
        cost: { input, output },
        releaseDate,
      })),
    );

    const decision = resolveFastDecision(
      { providerID: 'openrouter', modelID: 'google/gemini-4-neon', variant: 'high' },
      enabled,
      { modelsDev },
    );
    expect(decision).toEqual({
      rungs: [
        { providerID: 'openrouter', modelID: 'google/gemini-4-hydrogen', variant: 'low' },
        { providerID: 'openrouter', modelID: 'google/gemini-4-neon', variant: 'low' },
      ],
      ladder: [
        {
          ref: { providerID: 'openrouter', modelID: 'google/gemini-4-hydrogen', variant: 'low' },
          tier: 'bounded',
          costRatio: 0.5,
          label: 'openrouter/google/gemini-4-hydrogen#low',
        },
        {
          ref: { providerID: 'openrouter', modelID: 'google/gemini-4-neon', variant: 'low' },
          tier: 'focused',
          costRatio: 1,
          label: 'openrouter/google/gemini-4-neon#low',
        },
      ],
      reason: 'same_generation_cheaper',
      details: { superseded: 2 },
    });
  });

  test('labels ladder rungs and formats model refs consistently', () => {
    const parent: ModelRef = { providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'high' };
    expect(formatModelRef(parent)).toBe('openai/gpt-6.1-sol#high');
    expect(formatModelRef({ providerID: 'openai', modelID: 'gpt-6-luna' })).toBe('openai/gpt-6-luna');

    const ratios = new Map<string, number>([
      ['openai/gpt-6-luna', 0.05],
      ['openai/gpt-6.1-terra', 0.5],
    ]);
    expect(
      labelLadder(
        parent,
        [
          { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'low' },
          { providerID: 'openai', modelID: 'gpt-6.1-terra', variant: 'low' },
          { providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'low' },
        ],
        ratios,
      ),
    ).toEqual([
      {
        ref: { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'low' },
        tier: 'lookup',
        costRatio: 0.05,
        label: 'openai/gpt-6-luna#low',
      },
      {
        ref: { providerID: 'openai', modelID: 'gpt-6.1-terra', variant: 'low' },
        tier: 'bounded',
        costRatio: 0.5,
        label: 'openai/gpt-6.1-terra#low',
      },
      {
        ref: { providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'low' },
        tier: 'focused',
        costRatio: 1,
        label: 'openai/gpt-6.1-sol#low',
      },
    ]);

    expect(
      labelLadder(
        parent,
        [{ providerID: 'openai', modelID: 'gpt-6.1-terra' }],
        new Map([['openai/gpt-6.1-terra', 0.5]]),
      ),
    ).toEqual([
      {
        ref: { providerID: 'openai', modelID: 'gpt-6.1-terra' },
        tier: 'lookup',
        costRatio: 0.5,
        label: 'openai/gpt-6.1-terra',
      },
    ]);
  });

  test('resolves upstream lab list prices for subscription providers across omitted, zero, and zero-listed costs', () => {
    const baseModelsDev = syntheticCatalog([
      {
        canonicalID: 'google/gemini-4-neon',
        family: 'gemini',
        cost: { input: 3, output: 15 },
        releaseDate: '2026-11-18',
      },
      {
        canonicalID: 'google/gemini-4-hydrogen',
        family: 'gemini',
        cost: { input: 1.5, output: 7.5 },
        releaseDate: '2026-11-12',
      },
    ]);
    for (const [id, name] of [
      ['google/gemini-4-neon', 'Gemini 4 Neon'],
      ['google/gemini-4-hydrogen', 'Gemini 4 Hydrogen'],
    ] as const) {
      baseModelsDev.models[id] = { ...baseModelsDev.models[id]!, name, limit: { context: 1_048_576 } };
    }

    const withZeroProviderListing = structuredClone(baseModelsDev);
    withZeroProviderListing.providers['google-ai-plan'] = {
      id: 'google-ai-plan',
      env: [],
      npm: 'none',
      name: 'Google AI Plan',
      doc: 'https://example.test',
      models: {
        'gemini-4-neon': providerModel('gemini-4-neon', 'gemini', { input: 0, output: 0 }),
        'gemini-4-hydrogen': providerModel('gemini-4-hydrogen', 'gemini', { input: 0, output: 0 }),
      },
    };

    const geminiPlans = [
      ['gemini-4-neon', 'Gemini 4 Neon', '2026-11-18'],
      ['gemini-4-hydrogen', 'Gemini 4 Hydrogen', '2026-11-12'],
    ] as const;

    for (const [includeZeroCost, modelsDev] of [
      [false, baseModelsDev],
      [true, baseModelsDev],
      [false, withZeroProviderListing],
      [true, withZeroProviderListing],
    ] as const) {
      const enabled = geminiPlans.map(([id, name, releaseDate]) => {
        const base = enabledModel('google-ai-plan', id, baseSchedule(0, 0), {
          name,
          family: 'gemini',
          releaseDate,
          limits: { context: 1_048_576, output: 65_536 },
        });
        return includeZeroCost ? base : omit(base, ['cost']);
      });

      expect(
        resolveFastDecision({ providerID: 'google-ai-plan', modelID: 'gemini-4-neon', variant: 'high' }, enabled, {
          modelsDev,
        }),
      ).toMatchObject({
        reason: 'same_generation_cheaper',
        rungs: [
          { providerID: 'google-ai-plan', modelID: 'gemini-4-hydrogen', variant: 'low' },
          { providerID: 'google-ai-plan', modelID: 'gemini-4-neon', variant: 'low' },
        ],
      });
    }
  });

  test('preserves non-zero gateway prices over both upstream and provider listings, and keeps free models on mixed gateways', () => {
    const modelsDev = syntheticCatalog([
      { canonicalID: 'acme/nebula-9-grand', family: 'nebula-grand', cost: { input: 12, output: 48 } },
      { canonicalID: 'acme/nebula-9-small', family: 'nebula-small', cost: { input: 1, output: 4 } },
    ]);
    const withProviderListing = structuredClone(modelsDev);
    withProviderListing.providers['custom-gateway'] = {
      id: 'custom-gateway',
      env: [],
      npm: 'none',
      name: 'Custom Gateway',
      doc: 'https://example.test',
      models: {
        'acme/nebula-9-grand': providerModel('acme/nebula-9-grand', 'nebula-grand', { input: 12, output: 48 }),
        'acme/nebula-9-small': providerModel('acme/nebula-9-small', 'nebula-small', { input: 1, output: 4 }),
      },
    };

    const invertedGateway = [
      enabledModel('custom-gateway', 'acme/nebula-9-grand', baseSchedule(10, 40), { family: 'nebula-grand' }),
      // Gateway prices the small model higher than parent; neither upstream nor provider listing may override it.
      enabledModel('custom-gateway', 'acme/nebula-9-small', baseSchedule(15, 60), { family: 'nebula-small' }),
    ];
    for (const catalog of [modelsDev, withProviderListing]) {
      expect(
        resolveFastDecision(
          { providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'high' },
          invertedGateway,
          { modelsDev: catalog },
        ),
      ).toMatchObject({
        reason: 'same_model_low',
        rungs: [{ providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'low' }],
        details: { crossModel: 'no_eligible_candidate' },
      });
    }

    // Gateway explicit higher-context tiers must not be erased by an untiered provider listing with matching base price.
    const tieredGateway = [
      enabledModel('custom-gateway', 'acme/nebula-9-grand', baseSchedule(10, 40), { family: 'nebula-grand' }),
      enabledModel(
        'custom-gateway',
        'acme/nebula-9-small',
        {
          bands: [
            { fromContext: 0, price: { input: 1, output: 4 } },
            { fromContext: 50_000, price: { input: 15, output: 60 } },
          ],
        },
        { family: 'nebula-small' },
      ),
    ];
    expect(
      resolveFastDecision(
        { providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'high' },
        tieredGateway,
        { modelsDev: withProviderListing },
      ),
    ).toMatchObject({
      reason: 'same_model_low',
      rungs: [{ providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'low' }],
      details: { crossModel: 'no_eligible_candidate' },
    });

    // Conversely, an untiered OpenCode base price that agrees with a tiered Models.dev provider listing adopts those tiers.
    const withTieredProviderListing = structuredClone(withProviderListing);
    withTieredProviderListing.providers['custom-gateway']!.models['acme/nebula-9-small'] = providerModel(
      'acme/nebula-9-small',
      'nebula-small',
      {
        input: 1,
        output: 4,
        tiers: [{ tier: { type: 'context', size: 50_000 }, input: 15, output: 60 }],
      },
    );
    const untieredGateway = [
      enabledModel('custom-gateway', 'acme/nebula-9-grand', baseSchedule(10, 40), { family: 'nebula-grand' }),
      enabledModel('custom-gateway', 'acme/nebula-9-small', baseSchedule(1, 4), { family: 'nebula-small' }),
    ];
    expect(
      resolveFastDecision(
        { providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'high' },
        untieredGateway,
        { modelsDev: withTieredProviderListing },
      ),
    ).toMatchObject({
      reason: 'same_model_low',
      rungs: [{ providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'low' }],
      details: { crossModel: 'no_eligible_candidate' },
    });

    // Mixed free/paid gateway: a genuinely free (0/0) parent must not downgrade to a paid sibling,
    // whether the sibling's price comes from OpenCode or from its provider listing.
    const mixedGateway = [
      enabledModel('custom-gateway', 'acme/nebula-9-grand', baseSchedule(0, 0), { family: 'nebula-grand' }),
      enabledModel('custom-gateway', 'acme/nebula-9-small', baseSchedule(5, 20), { family: 'nebula-small' }),
    ];
    expect(
      resolveFastDecision(
        { providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'high' },
        mixedGateway,
        { modelsDev },
      ),
    ).toMatchObject({
      reason: 'same_model_low',
      rungs: [{ providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'low' }],
      details: { crossModel: 'no_eligible_candidate' },
    });

    const mixedOmittedSibling = [
      enabledModel('custom-gateway', 'acme/nebula-9-grand', baseSchedule(0, 0), { family: 'nebula-grand' }),
      omit(enabledModel('custom-gateway', 'acme/nebula-9-small', baseSchedule(0, 0), { family: 'nebula-small' }), [
        'cost',
      ]),
    ];
    expect(
      resolveFastDecision(
        { providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'high' },
        mixedOmittedSibling,
        { modelsDev: withProviderListing },
      ),
    ).toMatchObject({
      reason: 'same_model_low',
      rungs: [{ providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'low' }],
      details: { crossModel: 'no_eligible_candidate' },
    });

    // Zero-base untiered OpenCode candidate still adopts a matching tiered provider listing (0/0 rising to 15/60 at 50k).
    const withZeroBaseTieredListing = structuredClone(withProviderListing);
    withZeroBaseTieredListing.providers['custom-gateway']!.models['acme/nebula-9-small'] = providerModel(
      'acme/nebula-9-small',
      'nebula-small',
      {
        input: 0,
        output: 0,
        tiers: [{ tier: { type: 'context', size: 50_000 }, input: 15, output: 60 }],
      },
    );
    const zeroBaseTieredGateway = [
      enabledModel('custom-gateway', 'acme/nebula-9-grand', baseSchedule(10, 40), { family: 'nebula-grand' }),
      enabledModel('custom-gateway', 'acme/nebula-9-small', baseSchedule(0, 0), { family: 'nebula-small' }),
    ];
    expect(
      resolveFastDecision(
        { providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'high' },
        zeroBaseTieredGateway,
        { modelsDev: withZeroBaseTieredListing },
      ),
    ).toMatchObject({
      reason: 'same_model_low',
      rungs: [{ providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'low' }],
      details: { crossModel: 'no_eligible_candidate' },
    });

    // On a mixed gateway, an omitted OpenCode parent cost with a 0/0 provider listing stays free instead of falling back to upstream.
    const withFreeParentListing = structuredClone(withProviderListing);
    withFreeParentListing.providers['custom-gateway']!.models['acme/nebula-9-grand'] = providerModel(
      'acme/nebula-9-grand',
      'nebula-grand',
      { input: 0, output: 0 },
    );
    const omittedFreeParent = [
      omit(enabledModel('custom-gateway', 'acme/nebula-9-grand', baseSchedule(0, 0), { family: 'nebula-grand' }), [
        'cost',
      ]),
      enabledModel('custom-gateway', 'acme/nebula-9-small', baseSchedule(1, 4), { family: 'nebula-small' }),
    ];
    expect(
      resolveFastDecision(
        { providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'high' },
        omittedFreeParent,
        { modelsDev: withFreeParentListing },
      ),
    ).toMatchObject({
      reason: 'same_model_low',
      rungs: [{ providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'low' }],
      details: { crossModel: 'no_eligible_candidate' },
    });

    // Combined case: omitted-cost 0/0-listed parent alongside a 0/0 candidate whose provider listing rises to 5/20 at 50k.
    const withCombinedListing = structuredClone(withFreeParentListing);
    withCombinedListing.providers['custom-gateway']!.models['acme/nebula-9-small'] = providerModel(
      'acme/nebula-9-small',
      'nebula-small',
      {
        input: 0,
        output: 0,
        tiers: [{ tier: { type: 'context', size: 50_000 }, input: 5, output: 20 }],
      },
    );
    const combinedMixedGateway = [
      omit(enabledModel('custom-gateway', 'acme/nebula-9-grand', baseSchedule(0, 0), { family: 'nebula-grand' }), [
        'cost',
      ]),
      enabledModel('custom-gateway', 'acme/nebula-9-small', baseSchedule(0, 0), { family: 'nebula-small' }),
    ];
    expect(
      resolveFastDecision(
        { providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'high' },
        combinedMixedGateway,
        { modelsDev: withCombinedListing },
      ),
    ).toMatchObject({
      reason: 'same_model_low',
      rungs: [{ providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'low' }],
      details: { crossModel: 'no_eligible_candidate' },
    });
    expect(
      resolveFastDecision(
        { providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'high' },
        combinedMixedGateway,
        {
          modelsDev: withCombinedListing,
          routes: [
            {
              parent: { model: 'custom-gateway/acme/nebula-9-grand' },
              fast: [{ model: 'custom-gateway/acme/nebula-9-small', variant: 'low' }],
            },
          ],
        },
      ),
    ).toMatchObject({
      reason: 'same_model_low',
      rungs: [{ providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'low' }],
    });

    // On a metered gateway, an unlisted/unpriced parent must not fall back to upstream list prices and admit a paid sibling.
    const unpricedMeteredParent = [
      omit(enabledModel('custom-gateway', 'acme/nebula-9-grand', baseSchedule(0, 0), { family: 'nebula-grand' }), [
        'cost',
      ]),
      enabledModel('custom-gateway', 'acme/nebula-9-small', baseSchedule(5, 20), { family: 'nebula-small' }),
    ];
    expect(
      resolveFastDecision(
        { providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'high' },
        unpricedMeteredParent,
        { modelsDev },
      ),
    ).toMatchObject({
      reason: 'same_model_low',
      rungs: [{ providerID: 'custom-gateway', modelID: 'acme/nebula-9-grand', variant: 'low' }],
      details: { crossModel: 'parent_unresolved', missing: ['cost'] },
    });
  });

  test('downgrades audio-capable flagships and 128k-output parents to compatible coding siblings', () => {
    const modelsDev = syntheticCatalog([
      { canonicalID: 'openai/gpt-6.3-astra', family: 'gpt-astra', cost: { input: 8, output: 40 } },
      { canonicalID: 'openai/gpt-6.2-sol', family: 'gpt-sol', cost: { input: 2, output: 10 } },
      { canonicalID: 'openai/gpt-6-luna', family: 'gpt-luna', cost: { input: 0.1, output: 0.5 } },
      { canonicalID: 'anthropic/claude-opus-4-6', family: 'claude-opus', cost: { input: 5, output: 25 } },
      { canonicalID: 'anthropic/claude-haiku-4-5', family: 'claude-haiku', cost: { input: 1, output: 5 } },
    ]);

    const openaiEnabled = [
      enabledModel('openai', 'gpt-6.3-astra', baseSchedule(8, 40), {
        family: 'gpt-astra',
        capabilities: { ...capabilities, input: new Set(['text', 'image', 'pdf', 'audio'] as const) },
        limits: { context: 400_000, output: 128_000 },
      }),
      enabledModel('openai', 'gpt-6.2-sol', baseSchedule(2, 10), {
        family: 'gpt-sol',
        capabilities: { ...capabilities, input: new Set(['text', 'image', 'pdf'] as const) },
        limits: { context: 628_000, output: 128_000 },
      }),
      enabledModel('openai', 'gpt-6-luna', baseSchedule(0.1, 0.5), {
        family: 'gpt-luna',
        capabilities: { ...capabilities, input: new Set(['text', 'image', 'pdf'] as const) },
        limits: { context: 400_000, output: 128_000 },
      }),
    ];

    expect(
      resolveFastDecision({ providerID: 'openai', modelID: 'gpt-6.3-astra', variant: 'high' }, openaiEnabled, {
        modelsDev,
      }).rungs.map((rung) => rung.modelID),
    ).toEqual(['gpt-6-luna', 'gpt-6.2-sol', 'gpt-6.3-astra']);

    const anthropicEnabled = [
      enabledModel('anthropic', 'claude-opus-4-6', baseSchedule(5, 25), {
        family: 'claude-opus',
        limits: { context: 1_000_000, output: 128_000 },
      }),
      enabledModel('anthropic', 'claude-haiku-4-5', baseSchedule(1, 5), {
        family: 'claude-haiku',
        limits: { context: 200_000, output: 64_000 },
      }),
    ];

    expect(
      resolveFastDecision({ providerID: 'anthropic', modelID: 'claude-opus-4-6', variant: 'high' }, anthropicEnabled, {
        modelsDev,
      }).rungs.map((rung) => rung.modelID),
    ).toEqual(['claude-haiku-4-5', 'claude-opus-4-6']);
  });

  test('prefers none then minimal then low effort on lookup rungs while keeping low on bounded and focused rungs', () => {
    const modelsDev = syntheticCatalog([
      { canonicalID: 'openai/gpt-6.3-astra', family: 'gpt-astra', cost: { input: 8, output: 40 } },
      { canonicalID: 'openai/gpt-6.2-sol', family: 'gpt-sol', cost: { input: 2, output: 10 } },
      { canonicalID: 'openai/gpt-6-luna', family: 'gpt-luna', cost: { input: 0.1, output: 0.5 } },
      { canonicalID: 'google/gemini-4-neon', family: 'gemini', cost: { input: 3, output: 15 } },
      { canonicalID: 'google/gemini-4-lite', family: 'gemini-lite', cost: { input: 0.2, output: 1 } },
    ]);

    const openaiEnabled = [
      enabledModel('openai', 'gpt-6.3-astra', baseSchedule(8, 40), {
        family: 'gpt-astra',
        variants: new Set(['low', 'medium', 'high']),
      }),
      enabledModel('openai', 'gpt-6.2-sol', baseSchedule(2, 10), {
        family: 'gpt-sol',
        variants: new Set(['none', 'low', 'medium', 'high']),
      }),
      enabledModel('openai', 'gpt-6-luna', baseSchedule(0.1, 0.5), {
        family: 'gpt-luna',
        variants: new Set(['none', 'low', 'medium', 'high']),
      }),
    ];

    expect(
      resolveFastDecision({ providerID: 'openai', modelID: 'gpt-6.3-astra', variant: 'high' }, openaiEnabled, {
        modelsDev,
      }).ladder.map((rung) => `${rung.label}:${rung.tier}`),
    ).toEqual(['openai/gpt-6-luna#none:lookup', 'openai/gpt-6.2-sol#low:bounded', 'openai/gpt-6.3-astra#low:focused']);

    const googleEnabled = [
      enabledModel('google', 'gemini-4-neon', baseSchedule(3, 15), {
        family: 'gemini',
        variants: new Set(['low', 'high']),
      }),
      enabledModel('google', 'gemini-4-lite', baseSchedule(0.2, 1), {
        family: 'gemini-lite',
        variants: new Set(['minimal', 'low', 'high']),
      }),
    ];
    expect(
      resolveFastDecision({ providerID: 'google', modelID: 'gemini-4-neon', variant: 'high' }, googleEnabled, {
        modelsDev,
      }).ladder.map((rung) => `${rung.label}:${rung.tier}`),
    ).toEqual(['google/gemini-4-lite#minimal:lookup', 'google/gemini-4-neon#low:focused']);

    // Minimal effort is ranked strictly below low for explicit same-model overrides.
    expect(
      resolveFast({ providerID: 'google', modelID: 'gemini-4-lite', variant: 'low' }, googleEnabled, {
        routes: [
          { parent: { model: 'google/gemini-4-lite' }, fast: { model: 'google/gemini-4-lite', variant: 'minimal' } },
        ],
      }),
    ).toEqual({ providerID: 'google', modelID: 'gemini-4-lite', variant: 'minimal' });
  });
});

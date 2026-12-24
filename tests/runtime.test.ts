import { describe, expect, test } from 'bun:test';

import { catalogFromModels, parseOptions } from '../src/runtime';

const EXPECTED_DISABLED_VECTORS = {
  enabled: false,
  backend: 'model2vec',
  model: 'minishlab/potion-base-2M',
} as const;

describe('parseOptions', () => {
  test('uses defaults for absent or invalid values', () => {
    expect(parseOptions()).toEqual({
      mode: 'hybrid',
      evaluator: 'lowest',
      timeoutMs: 3000,
      confidenceMin: 0.6,
      costWeight: 0.25,
      routes: [],
      telemetry: true,
      vectors: EXPECTED_DISABLED_VECTORS,
    });
    expect(
      parseOptions({
        mode: 'invalid',
        evaluator: 'not-a-model',
        timeoutMs: Number.NaN,
        confidenceMin: 2,
        costWeight: 5,
        routes: 'nope',
        telemetry: 'yes',
        telemetryPath: '   ',
        vectors: 'invalid',
      }),
    ).toEqual({
      mode: 'hybrid',
      evaluator: 'lowest',
      timeoutMs: 3000,
      confidenceMin: 0.6,
      costWeight: 0.25,
      routes: [],
      telemetry: true,
      vectors: EXPECTED_DISABLED_VECTORS,
    });
    expect(
      parseOptions({
        mode: 42,
        evaluator: { providerID: '', modelID: 'gpt-6-luna' },
        timeoutMs: 0,
        confidenceMin: Number.POSITIVE_INFINITY,
        costWeight: -0.1,
        telemetry: 1,
        telemetryPath: 123,
        vectors: { enabled: 'yes', backend: 'onnx', model: '   ' },
      }),
    ).toEqual({
      mode: 'hybrid',
      evaluator: 'lowest',
      timeoutMs: 3000,
      confidenceMin: 0.6,
      costWeight: 0.25,
      routes: [],
      telemetry: true,
      vectors: EXPECTED_DISABLED_VECTORS,
    });
  });

  test('accepts valid values and removes malformed routes', () => {
    const valid = {
      parent: { model: 'openai/sol', variant: ['high', 'max'] },
      fast: { model: 'openai/luna', variant: 'low' },
    };
    const stringVariant = { parent: { model: 'openai/sol', variant: 'high' }, fast: { model: 'openai/luna' } };
    const ladder = {
      parent: { model: 'openai/astra' },
      fast: [{ model: 'openai/luna', variant: 'low' }, { model: 'openai/sol' }],
    };
    expect(
      parseOptions({
        mode: 'parent',
        evaluator: 'none',
        timeoutMs: 500,
        confidenceMin: 0,
        costWeight: 0.4,
        telemetry: false,
        telemetryPath: '/tmp/router.db',
        vectors: { enabled: true, backend: 'ngram', model: 'minishlab/potion-base-8M' },
        routes: [
          null,
          {},
          { parent: null, fast: {} },
          { parent: {}, fast: {} },
          { parent: { model: 1 }, fast: {} },
          { parent: { model: 'x', variant: 3 }, fast: { model: 'y' } },
          { parent: { model: 'x', variant: ['high', 3] }, fast: { model: 'y' } },
          { parent: { model: 'x' }, fast: { model: 3 } },
          { parent: { model: 'x' }, fast: [] },
          { parent: { model: 'x' }, fast: [{ model: 3 }] },
          valid,
          stringVariant,
          ladder,
        ],
      }),
    ).toEqual({
      mode: 'parent',
      evaluator: 'none',
      timeoutMs: 500,
      confidenceMin: 0,
      costWeight: 0.4,
      routes: [valid, stringVariant, ladder],
      telemetry: false,
      telemetryPath: '/tmp/router.db',
      vectors: { enabled: true, backend: 'ngram', model: 'minishlab/potion-base-8M' },
    });
    expect(parseOptions({ vectors: { enabled: true } }).vectors).toEqual({
      enabled: true,
      backend: 'model2vec',
      model: 'minishlab/potion-base-2M',
    });
    expect(parseOptions({ mode: 'classifier' }).mode).toBe('classifier');
    expect(parseOptions({ evaluator: 'openai/gpt-6-luna#low' }).evaluator).toEqual({
      providerID: 'openai',
      modelID: 'gpt-6-luna',
      variant: 'low',
    });
    expect(parseOptions({ evaluator: { providerID: 'openai', modelID: 'gpt-6-luna' } }).evaluator).toEqual({
      providerID: 'openai',
      modelID: 'gpt-6-luna',
    });
  });
});

describe('catalogFromModels', () => {
  test('normalizes V2 model info like the V1 provider catalog', () => {
    expect(
      catalogFromModels([
        {
          id: 'opus',
          modelID: 'opus',
          providerID: 'claude-agent',
          name: 'Opus 5.5',
          status: 'active',
          enabled: true,
          time: { released: 0 },
          capabilities: { tools: true, input: ['text', 'image'], output: ['text'] },
          cost: [],
          limit: { context: 1_000_000, output: 0 },
          variants: [{ id: 'low' }, { id: 'high' }],
        },
        {
          id: 'anthropic/claude-haiku-5.5',
          modelID: 'anthropic/claude-haiku-5.5',
          providerID: 'openrouter',
          family: 'claude-haiku',
          time: { released: Date.UTC(2026, 9, 7) },
          cost: [
            { tier: { type: 'context', size: 200_000 }, input: 0.2, output: 1 },
            { input: 0.1, output: 0.5 },
          ],
        },
        { id: 'hidden', providerID: 'openrouter', enabled: false },
      ]),
    ).toEqual([
      {
        providerID: 'claude-agent',
        modelID: 'opus',
        sourceID: 'opus',
        name: 'Opus 5.5',
        status: 'active',
        capabilities: {
          attachment: false,
          reasoning: false,
          toolCall: true,
          structuredOutput: false,
          input: new Set(['text', 'image']),
          output: new Set(['text']),
        },
        limits: { context: 1_000_000, output: 0 },
        variants: new Set(['low', 'high']),
      },
      {
        providerID: 'openrouter',
        modelID: 'anthropic/claude-haiku-5.5',
        sourceID: 'anthropic/claude-haiku-5.5',
        family: 'claude-haiku',
        releaseDate: '2026-10-07',
        cost: {
          bands: [
            { fromContext: 0, price: { input: 0.1, output: 0.5 } },
            { fromContext: 200_000, price: { input: 0.2, output: 1 } },
          ],
        },
        variants: new Set(),
      },
    ]);
    expect(catalogFromModels(undefined)).toEqual([]);
    expect(
      catalogFromModels([
        {
          id: 'bad-modality',
          providerID: 'acme',
          capabilities: { tools: true, input: ['text', 'smell'], output: ['text'] },
          limit: { context: Number.POSITIVE_INFINITY, output: 1000 },
        },
        {
          id: 'chat-with-canonical',
          providerID: 'gateway',
          canonical: 'openai/gpt-6-luna',
          type: 'chat',
          experimental: { speed: { base: 'gpt-6-luna', id: 'flex', faster: false } },
          cost: [{ input: Number.NaN, output: 1 }],
        },
        {
          id: 'image-gen',
          providerID: 'openai',
          type: 'image',
        },
        {
          id: 'router-model',
          providerID: 'openai',
          type: 'decision',
        },
      ]),
    ).toEqual([
      {
        providerID: 'acme',
        modelID: 'bad-modality',
        variants: new Set(),
      },
      {
        providerID: 'gateway',
        modelID: 'chat-with-canonical',
        canonical: 'openai/gpt-6-luna',
        type: 'chat',
        speedBase: 'gpt-6-luna',
        variants: new Set(),
      },
    ]);
  });
});

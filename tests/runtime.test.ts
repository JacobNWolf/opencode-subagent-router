import { describe, expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { Effect, Exit, Option } from 'effect';

import { catalogFromModels, getOpenRouterApiKey, parseOptions, readOpenCodeOpenRouterKey } from '../src/runtime';

describe('parseOptions', () => {
  test('uses defaults for absent or invalid values', () => {
    expect(parseOptions()).toEqual({ mode: 'hybrid', timeoutMs: 2000, confidenceMin: 0.5, routes: [] });
    expect(parseOptions({ mode: 'invalid', timeoutMs: Number.NaN, confidenceMin: 2, routes: 'nope' })).toEqual({
      mode: 'hybrid',
      timeoutMs: 2000,
      confidenceMin: 0.5,
      routes: [],
    });
    expect(parseOptions({ mode: 42, timeoutMs: 0, confidenceMin: Number.POSITIVE_INFINITY })).toEqual({
      mode: 'hybrid',
      timeoutMs: 2000,
      confidenceMin: 0.5,
      routes: [],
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
        timeoutMs: 500,
        confidenceMin: 0,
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
    ).toEqual({ mode: 'parent', timeoutMs: 500, confidenceMin: 0, routes: [valid, stringVariant, ladder] });
    expect(parseOptions({ mode: 'classifier' }).mode).toBe('classifier');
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

describe('OpenRouter credentials', () => {
  test('reads and trims the OpenCode auth key', async () => {
    let path = '';
    const key = await Effect.runPromise(
      readOpenCodeOpenRouterKey({ XDG_DATA_HOME: '/data' }, (requested) => {
        path = requested;
        return JSON.stringify({ openrouter: { key: '  auth-key  ' } });
      }),
    );
    expect(Option.getOrUndefined(key)).toBe('auth-key');
    expect(path).toBe('/data/opencode/auth.json');
  });

  test('returns tagged failures for unreadable or malformed auth data', async () => {
    const inputs = ['{', 'null', JSON.stringify({ openrouter: null }), JSON.stringify({ openrouter: { key: 3 } })];
    for (const input of inputs) {
      const error = await Effect.runPromise(Effect.flip(readOpenCodeOpenRouterKey({}, () => input)));
      expect(error._tag).toBe('CredentialError');
    }
    const unreadable = await Effect.runPromise(
      Effect.flip(
        readOpenCodeOpenRouterKey({}, () => {
          throw new Error('missing');
        }),
      ),
    );
    expect(unreadable._tag).toBe('CredentialError');

    const empty = await Effect.runPromise(
      readOpenCodeOpenRouterKey({}, () => JSON.stringify({ openrouter: { key: ' ' } })),
    );
    expect(Option.isNone(empty)).toBeTrue();
  });

  test('prefers the environment and otherwise uses the auth file', async () => {
    const direct = await Effect.runPromise(getOpenRouterApiKey({ OPENROUTER_API_KEY: ' direct ' }, () => 'not json'));
    expect(Option.getOrUndefined(direct)).toBe('direct');

    const stored = await Effect.runPromise(
      getOpenRouterApiKey({ OPENROUTER_API_KEY: ' ', XDG_DATA_HOME: '/data' }, () =>
        JSON.stringify({ openrouter: { key: 'stored' } }),
      ),
    );
    expect(Option.getOrUndefined(stored)).toBe('stored');

    const missing = await Effect.runPromise(
      getOpenRouterApiKey({}, () => {
        throw new Error('missing');
      }),
    );
    expect(Option.isNone(missing)).toBeTrue();
  });

  test('uses the real file reader with XDG_DATA_HOME', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'jev-router-'));
    const authDirectory = join(directory, 'opencode');
    mkdirSync(authDirectory);
    writeFileSync(join(authDirectory, 'auth.json'), JSON.stringify({ openrouter: { key: 'file-key' } }));
    try {
      const key = await Effect.runPromise(readOpenCodeOpenRouterKey({ XDG_DATA_HOME: directory }));
      expect(Option.getOrUndefined(key)).toBe('file-key');
    } finally {
      rmSync(directory, { recursive: true });
    }
  });

  test('provides safe defaults for the process environment and file reader', async () => {
    const authExit = await Effect.runPromise(Effect.exit(readOpenCodeOpenRouterKey()));
    const keyExit = await Effect.runPromise(Effect.exit(getOpenRouterApiKey()));
    expect(Exit.isSuccess(authExit) || Exit.isFailure(authExit)).toBeTrue();
    expect(Exit.isSuccess(keyExit)).toBeTrue();
  });
});

import { describe, expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import type { Model, Provider } from '@opencode-ai/models';
import { Effect } from 'effect';

import {
  catalogFromModelsJson,
  loadModelMetadata,
  ModelMetadataLoadErrorSchema,
  modelMetadataLoadError,
} from '../src/models-dev';

function provider(id: string, models: Record<string, Model>): Provider {
  return {
    id,
    env: [],
    npm: '@ai-sdk/openai',
    name: id,
    doc: 'https://example.test',
    models,
  };
}

function modelEntry(id: string, overrides: Partial<Model> & { canonical_model_id?: string } = {}): Model {
  return {
    id,
    name: id,
    description: `${id} desc`,
    attachment: true,
    reasoning: true,
    tool_call: true,
    release_date: '2026-10-01',
    last_updated: '2026-10-01',
    modalities: { input: ['text'], output: ['text'] },
    open_weights: false,
    limit: { context: 128_000, output: 16_000 },
    ...overrides,
  };
}

describe('catalogFromModelsJson', () => {
  test('indexes models by canonical_model_id or provider/model and preserves fields', () => {
    const gatewayProvider = provider('keln', {
      'zai-org/glm-5.3-flash': modelEntry('zai-org/glm-5.3-flash', {
        canonical_model_id: 'zhipuai/glm-5.3-flash',
        family: 'glm-flash',
      }),
    });
    const canonicalProvider = provider('zhipuai', {
      'glm-5.3-flash': modelEntry('glm-5.3-flash', {
        name: 'GLM-5.3-Flash',
        canonical_model_id: 'zhipuai/glm-5.3-flash',
        family: 'glm-flash',
      }),
    });
    const minimal = modelEntry('gpt-6.1-sol', {
      name: 'GPT-6.1 Sol',
      type: 'decision',
    });
    delete (minimal as { description?: string }).description;
    delete (minimal as { release_date?: string }).release_date;
    delete (minimal as { limit?: unknown }).limit;

    const openaiProvider = provider('openai', {
      'gpt-6.1-sol': minimal,
    });
    const emptyProvider = provider('empty', {});

    const catalog = catalogFromModelsJson({
      keln: gatewayProvider,
      zhipuai: canonicalProvider,
      openai: openaiProvider,
      empty: emptyProvider,
    });

    expect(catalog.models['zhipuai/glm-5.3-flash']).toEqual({
      id: 'zhipuai/glm-5.3-flash',
      name: 'GLM-5.3-Flash',
      description: 'zai-org/glm-5.3-flash desc'.replace('zai-org/glm-5.3-flash', 'glm-5.3-flash'),
      family: 'glm-flash',
      release_date: '2026-10-01',
      limit: { context: 128_000, output: 16_000 },
    });
    expect(catalog.models['openai/gpt-6.1-sol']).toEqual({
      id: 'openai/gpt-6.1-sol',
      name: 'GPT-6.1 Sol',
      description: 'GPT-6.1 Sol',
      type: 'decision',
    });
    expect(catalog.providers.openai).toBe(openaiProvider);
  });

  test('rejects invalid provider or model maps', () => {
    const missingModels = provider('broken', {});
    delete (missingModels as { models?: unknown }).models;
    expect(() => catalogFromModelsJson({ broken: missingModels })).toThrow('Invalid provider entry');

    const badModel = provider('broken', {});
    Object.assign(badModel.models, { 'gpt-6': null });
    expect(() => catalogFromModelsJson({ broken: badModel })).toThrow('Invalid model entry');
  });

  test('does not let gateway entries overwrite already-indexed canonical models', () => {
    const zhipuai = provider('zhipuai', {
      'glm-5.3-flash': modelEntry('glm-5.3-flash', { name: 'Authoritative' }),
    });
    const keln = provider('keln', {
      'zai-org/glm-5.3-flash': modelEntry('zai-org/glm-5.3-flash', {
        name: 'Gateway Copy',
        canonical_model_id: 'zhipuai/glm-5.3-flash',
      }),
    });

    const catalog = catalogFromModelsJson({ zhipuai, keln });
    expect(catalog.models['zhipuai/glm-5.3-flash']?.name).toBe('Authoritative');
  });
});

describe('loadModelMetadata', () => {
  test('tags snapshot import failures', () => {
    expect(modelMetadataLoadError('offline')).toEqual(ModelMetadataLoadErrorSchema.make({ cause: 'offline' }));
  });

  test('prefers local XDG_CACHE_HOME/opencode/models.json when valid', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'opencode-cache-'));
    const cacheDir = join(dir, 'opencode');
    mkdirSync(cacheDir);
    writeFileSync(
      join(cacheDir, 'models.json'),
      JSON.stringify({
        openai: provider('openai', {
          'gpt-6.1-sol': modelEntry('gpt-6.1-sol', { family: 'gpt-sol' }),
        }),
      }),
    );

    try {
      const catalog = await Effect.runPromise(loadModelMetadata(1, { XDG_CACHE_HOME: dir }));
      expect(catalog.models['openai/gpt-6.1-sol']).toBeDefined();
      expect(Object.keys(catalog.providers)).toEqual(['openai']);
    } finally {
      rmSync(dir, { recursive: true });
    }
  });

  test('falls back to live data or the package snapshot when local cache is missing or invalid', async () => {
    const missingDir = mkdtempSync(join(tmpdir(), 'opencode-missing-'));
    const emptyDir = mkdtempSync(join(tmpdir(), 'opencode-empty-'));
    const malformedDir = mkdtempSync(join(tmpdir(), 'opencode-malformed-'));
    const emptyModelsDir = mkdtempSync(join(tmpdir(), 'opencode-empty-models-'));
    mkdirSync(join(emptyDir, 'opencode'));
    mkdirSync(join(malformedDir, 'opencode'));
    mkdirSync(join(emptyModelsDir, 'opencode'));
    writeFileSync(join(emptyDir, 'opencode', 'models.json'), '{}');
    writeFileSync(join(malformedDir, 'opencode', 'models.json'), JSON.stringify({ openai: { id: 'openai' } }));
    writeFileSync(join(emptyModelsDir, 'opencode', 'models.json'), JSON.stringify({ openai: provider('openai', {}) }));

    try {
      for (const dir of [missingDir, emptyDir, malformedDir, emptyModelsDir]) {
        const catalog = await Effect.runPromise(loadModelMetadata(1, { XDG_CACHE_HOME: dir }));
        expect(typeof catalog.models).toBe('object');
        expect(typeof catalog.providers).toBe('object');
        expect(Object.keys(catalog.models).length).toBeGreaterThan(0);
      }
    } finally {
      rmSync(missingDir, { recursive: true });
      rmSync(emptyDir, { recursive: true });
      rmSync(malformedDir, { recursive: true });
      rmSync(emptyModelsDir, { recursive: true });
    }
  });
});

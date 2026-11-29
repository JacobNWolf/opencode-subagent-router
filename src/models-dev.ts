import { homedir } from 'node:os';
import { join } from 'node:path';

import { Models } from '@opencode-ai/models';
import type { Catalog, Model, ModelMetadata, Provider } from '@opencode-ai/models';
import { Effect, Schema } from 'effect';
import { isEmptyObject, isPlainObject } from 'es-toolkit';

import { compact } from './compact';
import { withOperationTimeout } from './errors';

export const LIVE_CATALOG_TIMEOUT_MS = 8000;

export const ModelMetadataLoadErrorSchema = Schema.TaggedStruct('ModelMetadataLoadError', {
  cause: Schema.Unknown,
});

export type ModelMetadataLoadError = typeof ModelMetadataLoadErrorSchema.Type;

export const modelMetadataLoadError = (cause: unknown): ModelMetadataLoadError =>
  ModelMetadataLoadErrorSchema.make({ cause });

type CachedModel = Model & { readonly canonical_model_id?: string | undefined };

/** Converts OpenCode's provider-keyed `models.json` cache into a Models.dev `Catalog`. */
export function catalogFromModelsJson(providers: Readonly<Record<string, Provider>>): Catalog {
  const models: Record<string, ModelMetadata> = {};
  for (const [providerID, provider] of Object.entries(providers)) {
    if (!isPlainObject(provider) || !isPlainObject(provider.models)) {
      throw new Error(`Invalid provider entry in models.json: ${providerID}`);
    }

    for (const [modelID, model] of Object.entries(provider.models)) {
      if (!isPlainObject(model)) {
        throw new Error(`Invalid model entry in models.json: ${providerID}/${modelID}`);
      }

      const cached = model as CachedModel;
      const providerModelID = `${providerID}/${modelID}`;
      const id = cached.canonical_model_id ?? providerModelID;
      if (models[id] !== undefined && id !== providerModelID) {
        continue;
      }

      models[id] = compact({
        id,
        name: cached.name,
        description: cached.description ?? cached.name,
        type: cached.type,
        family: cached.family,
        release_date: cached.release_date,
        limit: cached.limit,
      });
    }
  }
  return { providers: { ...providers }, models };
}

const loadOpenCodeCache = (
  env: Readonly<Record<string, string | undefined>> = process.env,
): Effect.Effect<Catalog, ModelMetadataLoadError> =>
  Effect.tryPromise({
    try: async () => {
      const cacheHome = env.XDG_CACHE_HOME?.trim() || join(homedir(), '.cache');
      const parsed: unknown = await Bun.file(join(cacheHome, 'opencode', 'models.json')).json();
      if (!isPlainObject(parsed) || isEmptyObject(parsed)) {
        throw new Error('Invalid OpenCode models.json cache');
      }

      const catalog = catalogFromModelsJson(parsed);
      if (isEmptyObject(catalog.models)) {
        throw new Error('Empty OpenCode models.json cache');
      }

      return catalog;
    },
    catch: modelMetadataLoadError,
  });

const loadModelsDevCatalog: Effect.Effect<Catalog, ModelMetadataLoadError> = Effect.tryPromise({
  try: (signal) => Models.make().catalog({ signal }),
  catch: modelMetadataLoadError,
});

const loadSnapshot: Effect.Effect<Catalog, ModelMetadataLoadError> = Effect.tryPromise({
  try: async () => (await import('@opencode-ai/models/snapshot')).default,
  catch: modelMetadataLoadError,
});

export function loadLiveModelMetadata(timeoutMs = LIVE_CATALOG_TIMEOUT_MS) {
  return withOperationTimeout(loadModelsDevCatalog, 'models_dev_live_load', timeoutMs).pipe(
    Effect.catch(() => loadSnapshot),
  );
}

export function loadModelMetadata(
  timeoutMs = LIVE_CATALOG_TIMEOUT_MS,
  env: Readonly<Record<string, string | undefined>> = process.env,
) {
  return loadOpenCodeCache(env).pipe(Effect.catch(() => loadLiveModelMetadata(timeoutMs)));
}

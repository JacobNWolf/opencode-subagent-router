import { Models } from '@opencode-ai/models';
import type { Catalog } from '@opencode-ai/models';
import { Effect, Schema } from 'effect';

import { withOperationTimeout } from './errors';

export const ModelMetadataLoadErrorSchema = Schema.TaggedStruct('ModelMetadataLoadError', {
  cause: Schema.Unknown,
});

export type ModelMetadataLoadError = typeof ModelMetadataLoadErrorSchema.Type;

export const modelMetadataLoadError = (cause: unknown): ModelMetadataLoadError =>
  ModelMetadataLoadErrorSchema.make({ cause });

const loadModelsDevCatalog: Effect.Effect<Catalog, ModelMetadataLoadError> = Effect.tryPromise({
  try: (signal) => Models.make().catalog({ signal }),
  catch: modelMetadataLoadError,
});

const loadSnapshot: Effect.Effect<Catalog, ModelMetadataLoadError> = Effect.tryPromise({
  try: async () => (await import('@opencode-ai/models/snapshot')).default,
  catch: modelMetadataLoadError,
});

export function loadModelMetadata(timeoutMs: number) {
  return withOperationTimeout(loadModelsDevCatalog, 'models_dev_live_load', timeoutMs).pipe(
    Effect.catch(() => loadSnapshot),
  );
}

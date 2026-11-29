import { mkdirSync } from 'node:fs';
import { chmod, rename, rm } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, isAbsolute, join, relative, resolve } from 'node:path';

import { regex } from 'arkregex';
import { Effect, Function as Fn, Match, Option, Record as EffectRecord, Schema, Stream } from 'effect';
import { FetchHttpClient, HttpClient, HttpClientResponse } from 'effect/http';
import type { HttpClientError } from 'effect/http';

import { compact } from '../compact';
import { withOperationTimeout } from '../errors';
import type { OperationTimeoutError } from '../errors';

export const DEFAULT_DOWNLOAD_TIMEOUT_MS = 30_000;
export const MAX_REDIRECTS = 5;
export const MAX_SAFETENSORS_HEADER_BYTES = 1024 * 1024;
const MAX_WORDPIECE_WORD_LENGTH = 100;

const MODEL_ID_PATTERN = regex.as<string>(String.raw`^[a-zA-Z0-9][a-zA-Z0-9._-]*\/[a-zA-Z0-9][a-zA-Z0-9._-]*$`);
const REVISION_PATTERN = regex.as<string>(String.raw`^[0-9a-f]{40}$`);
const CLEAN_CONTROL_PATTERN = regex.as<string, { flags: 'gu' }>(
  String.raw`(?!\t|\n|\r)[\u0000\uFFFD\p{Cc}\p{Cf}]`,
  'gu',
);
const WHITESPACE_PATTERN = regex.as<string, { flags: 'gu' }>(String.raw`[\t\n\r\p{Zs}]`, 'gu');
const COMBINING_MARK_PATTERN = regex.as<string, { flags: 'gu' }>(String.raw`\p{Mn}`, 'gu');
const WORD_PATTERN = regex.as<string, { flags: 'g' }>(String.raw`[a-z0-9_]+`, 'g');
const REDIRECT_STATUSES: ReadonlySet<number> = new Set([301, 302, 303, 307, 308]);

export const Model2VecErrorReasonSchema = Schema.Literals([
  'untrusted_model',
  'invalid_url',
  'redirect_blocked',
  'download_failed',
  'size_exceeded',
  'integrity_mismatch',
  'invalid_artifact',
  'cache_error',
]);
export type Model2VecErrorReason = typeof Model2VecErrorReasonSchema.Type;

export const Model2VecErrorSchema = Schema.TaggedStruct('Model2VecError', {
  reason: Model2VecErrorReasonSchema,
  detail: Schema.String,
  cause: Schema.optionalKey(Schema.Unknown),
});
export type Model2VecError = typeof Model2VecErrorSchema.Type;

export const model2VecError = (reason: Model2VecErrorReason, detail: string, cause?: unknown): Model2VecError =>
  Model2VecErrorSchema.make(compact({ reason, detail, cause }));

export type VerifiedArtifactSpec = {
  readonly sha256: string;
  readonly maxBytes: number;
};

export type VerifiedModelSpec = {
  readonly revision: string;
  readonly files: {
    readonly 'tokenizer.json': VerifiedArtifactSpec;
    readonly 'model.safetensors': VerifiedArtifactSpec;
  };
};

/**
 * Cryptographically pinned Hugging Face model artifacts (immutable 40-char commit SHA + SHA-256 digests).
 * Prevents supply-chain tampering, mutable branch drift, and arbitrary remote downloads from untrusted configs.
 */
export const VERIFIED_MODEL2VEC_MODELS = {
  'minishlab/potion-base-2M': {
    revision: '389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da',
    files: {
      'tokenizer.json': {
        sha256: 'e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50',
        maxBytes: 1 * 1024 * 1024,
      },
      'model.safetensors': {
        sha256: 'f95ffde02ad06f63ae38eb9d400038cd5ccaf8411ec3cb650c6025113f96cbb8',
        maxBytes: 8 * 1024 * 1024,
      },
    },
  },
  'minishlab/potion-base-8M': {
    revision: 'bf8b056651a2c21b8d2565580b8569da283cab23',
    files: {
      'tokenizer.json': {
        sha256: 'e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50',
        maxBytes: 1 * 1024 * 1024,
      },
      'model.safetensors': {
        sha256: 'f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2',
        maxBytes: 32 * 1024 * 1024,
      },
    },
  },
} as const satisfies Readonly<Record<string, VerifiedModelSpec>>;

export type FetchFn = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

const PositiveInt = Schema.Int.check(Schema.isGreaterThan(0));
const NonNegativeInt = Schema.Int.check(Schema.isGreaterThanOrEqualTo(0));

const TensorMetaSchema = Schema.Struct({
  dtype: Schema.Literals(['F32']),
  shape: Schema.Tuple([PositiveInt, PositiveInt]),
  data_offsets: Schema.Tuple([NonNegativeInt, PositiveInt]),
});

const SafetensorsHeaderSchema = Schema.fromJsonString(Schema.Record(Schema.String, Schema.Unknown));

const TokenizerSchema = Schema.fromJsonString(
  Schema.Struct({
    model: Schema.Struct({
      vocab: Schema.Record(Schema.String, NonNegativeInt),
    }),
  }),
);

export type Model2VecWeights = {
  readonly vocab: ReadonlyMap<string, number>;
  readonly embeddings: Float32Array;
  readonly vocabSize: number;
  readonly dims: number;
};

export function sha256Hex(bytes: Uint8Array): string {
  return new Bun.CryptoHasher('sha256').update(bytes).digest('hex');
}

export function isAllowedModelHost(hostname: string): boolean {
  const lower = hostname.toLowerCase();
  return lower === 'huggingface.co' || lower.endsWith('.hf.co') || lower.endsWith('.huggingface.co');
}

export function validateRemoteUrl(rawUrl: string, baseUrl?: string): Effect.Effect<URL, Model2VecError> {
  return Effect.try({
    try: () => new URL(rawUrl, baseUrl),
    catch: (cause) => model2VecError('invalid_url', `Malformed URL: ${rawUrl}`, cause),
  }).pipe(
    Effect.flatMap((url) => {
      if (url.protocol !== 'https:') {
        return Effect.fail(model2VecError('invalid_url', `Disallowed URL protocol: ${url.protocol}`));
      }
      if (url.username !== '' || url.password !== '') {
        return Effect.fail(model2VecError('invalid_url', 'Credentials in remote model URL are disallowed'));
      }
      if (url.port !== '') {
        return Effect.fail(model2VecError('invalid_url', `Custom port in remote model URL is disallowed: ${url.port}`));
      }
      if (!isAllowedModelHost(url.hostname)) {
        return Effect.fail(model2VecError('invalid_url', `Disallowed remote host: ${url.hostname}`));
      }
      return Effect.succeed(url);
    }),
  );
}

export function defaultModelCacheRoot(env: Readonly<Record<string, string | undefined>> = process.env): string {
  const cacheHome = env.XDG_CACHE_HOME?.trim() || join(homedir(), '.cache');
  return join(cacheHome, 'opencode', 'subagent-router', 'models');
}

export function assertPathWithinRoot(root: string, target: string): Effect.Effect<string, Model2VecError> {
  const resolvedRoot = resolve(root);
  const resolvedTarget = resolve(target);
  const rel = relative(resolvedRoot, resolvedTarget);
  if (rel === '' || rel.startsWith('..') || isAbsolute(rel)) {
    return Effect.fail(model2VecError('untrusted_model', `Cache path escapes cache root: ${target}`));
  }
  return Effect.succeed(resolvedTarget);
}

export function resolveModelCacheDir(model: string, cacheRoot: string): Effect.Effect<string, Model2VecError> {
  if (!MODEL_ID_PATTERN.test(model) || model.includes('..')) {
    return Effect.fail(model2VecError('untrusted_model', `Invalid model identifier: ${model}`));
  }

  const root = resolve(cacheRoot);
  const slash = model.indexOf('/');
  return assertPathWithinRoot(root, resolve(root, model.slice(0, slash), model.slice(slash + 1)));
}

function concatChunks(chunks: ReadonlyArray<Uint8Array>, totalBytes: number): Uint8Array {
  const result = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return result;
}

function cancelResponseBody(response: HttpClientResponse.HttpClientResponse): Effect.Effect<void> {
  const web = Option.getOrUndefined(HttpClientResponse.toWeb(response));
  return Effect.promise(() => web?.body?.cancel() ?? Promise.resolve());
}

function readBoundedResponse(
  response: HttpClientResponse.HttpClientResponse,
  maxBytes: number,
): Effect.Effect<Uint8Array, Model2VecError> {
  const contentLength = response.headers['content-length'];
  if (contentLength !== undefined) {
    const declared = Number(contentLength);
    if (Number.isFinite(declared) && declared > maxBytes) {
      return cancelResponseBody(response).pipe(
        Effect.andThen(
          Effect.fail(model2VecError('size_exceeded', `Declared Content-Length ${declared} exceeds limit ${maxBytes}`)),
        ),
      );
    }
  }

  return Stream.runFoldEffect(
    response.stream.pipe(Stream.mapError((error: HttpClientError.HttpClientError) => error)),
    () => ({ chunks: [] as Array<Uint8Array>, total: 0 }),
    (acc, rawChunk: unknown) => {
      if (!ArrayBuffer.isView(rawChunk)) {
        return Effect.fail(model2VecError('download_failed', 'Unexpected non-binary chunk in response stream'));
      }
      const chunk = new Uint8Array(rawChunk.buffer, rawChunk.byteOffset, rawChunk.byteLength);
      const total = acc.total + chunk.byteLength;
      if (total > maxBytes) {
        return Effect.fail(model2VecError('size_exceeded', `Downloaded size ${total} exceeds limit ${maxBytes}`));
      }
      acc.chunks.push(chunk);
      return Effect.succeed({ chunks: acc.chunks, total });
    },
  ).pipe(
    Effect.map(({ chunks, total }) => concatChunks(chunks, total)),
    Effect.catchTag('HttpClientError', (error) =>
      Match.value(error.reason).pipe(
        Match.tag('EmptyBodyError', () => Effect.succeed(new Uint8Array(0))),
        Match.orElse((reason) =>
          Effect.fail(model2VecError('download_failed', 'Failed while reading response', reason)),
        ),
      ),
    ),
  );
}

export function fetchVerifiedArtifact(input: {
  readonly url: string;
  readonly expectedSha256: string;
  readonly maxBytes: number;
  readonly timeoutMs?: number;
  readonly fetch?: FetchFn;
}): Effect.Effect<Uint8Array, Model2VecError | OperationTimeoutError> {
  const expected = input.expectedSha256.toLowerCase();

  const download = Effect.gen(function* () {
    const client = yield* HttpClient.HttpClient;
    let currentUrl = yield* validateRemoteUrl(input.url);

    for (let redirects = 0; ; redirects += 1) {
      const response = yield* client
        .get(currentUrl)
        .pipe(
          Effect.mapError((cause) =>
            model2VecError('download_failed', `Failed to fetch ${currentUrl.hostname}`, cause),
          ),
        );

      if (REDIRECT_STATUSES.has(response.status)) {
        const location = response.headers.location;
        yield* cancelResponseBody(response);
        if (!location) {
          return yield* Effect.fail(model2VecError('redirect_blocked', 'Redirect missing Location header'));
        }
        if (redirects === MAX_REDIRECTS) {
          return yield* Effect.fail(
            model2VecError('redirect_blocked', `Exceeded maximum redirect limit (${MAX_REDIRECTS})`),
          );
        }
        currentUrl = yield* validateRemoteUrl(location, currentUrl.toString()).pipe(
          Effect.mapError((err) => model2VecError('redirect_blocked', err.detail, err.cause)),
        );
        continue;
      }

      if (response.status < 200 || response.status >= 300) {
        yield* cancelResponseBody(response);
        return yield* Effect.fail(model2VecError('download_failed', `Unexpected HTTP status ${response.status}`));
      }

      const bytes = yield* readBoundedResponse(response, input.maxBytes);
      const actual = sha256Hex(bytes);
      if (actual !== expected) {
        return yield* Effect.fail(
          model2VecError('integrity_mismatch', `SHA-256 mismatch: expected ${expected}, got ${actual}`),
        );
      }

      return bytes;
    }
  }).pipe(
    Effect.provide(FetchHttpClient.layer),
    Effect.provideService(FetchHttpClient.RequestInit, { redirect: 'manual', credentials: 'omit' }),
    Effect.provideService(HttpClient.TracerPropagationEnabled, false),
  );

  const withFetch = Match.value(input.fetch).pipe(
    Match.when(Match.defined, (fn) =>
      Effect.provideService(
        download,
        FetchHttpClient.Fetch,
        Object.assign((url: string | URL | Request, init?: RequestInit) => fn(url, init), {
          preconnect: globalThis.fetch.preconnect,
        }),
      ),
    ),
    Match.orElse(() => download),
  );

  return withOperationTimeout(withFetch, 'model2vec_download', input.timeoutMs ?? DEFAULT_DOWNLOAD_TIMEOUT_MS);
}

export function writeArtifactAtomic(filePath: string, bytes: Uint8Array): Effect.Effect<void, Model2VecError> {
  return Effect.tryPromise({
    try: async () => {
      mkdirSync(dirname(filePath), { recursive: true, mode: 0o700 });
      const tempPath = `${filePath}.${crypto.randomUUID()}.tmp`;
      try {
        await Bun.write(tempPath, bytes);
        await chmod(tempPath, 0o600);
        await rename(tempPath, filePath);
      } catch (error) {
        await rm(tempPath, { force: true });
        throw error;
      }
    },
    catch: (cause) => model2VecError('cache_error', `Failed to write cached artifact: ${filePath}`, cause),
  });
}

function readVerifiedCache(filePath: string, spec: VerifiedArtifactSpec): Effect.Effect<Uint8Array | undefined> {
  return Effect.tryPromise(async () => {
    const file = Bun.file(filePath);
    if (!(await file.exists()) || file.size > spec.maxBytes) {
      return undefined;
    }
    const bytes = await file.bytes();
    return sha256Hex(bytes) === spec.sha256.toLowerCase() ? bytes : undefined;
  }).pipe(Effect.orElseSucceed(Fn.constUndefined));
}

function loadOrDownloadArtifact(input: {
  readonly filePath: string;
  readonly url: string;
  readonly spec: VerifiedArtifactSpec;
  readonly timeoutMs: number;
  readonly fetch?: FetchFn;
  readonly onCacheError?: (error: Model2VecError) => Effect.Effect<void>;
}): Effect.Effect<Uint8Array, Model2VecError | OperationTimeoutError> {
  return Effect.gen(function* () {
    const cached = yield* readVerifiedCache(input.filePath, input.spec);
    if (cached !== undefined) {
      return cached;
    }

    const bytes = yield* fetchVerifiedArtifact(
      compact({
        url: input.url,
        expectedSha256: input.spec.sha256,
        maxBytes: input.spec.maxBytes,
        timeoutMs: input.timeoutMs,
        fetch: input.fetch,
      }),
    );
    yield* writeArtifactAtomic(input.filePath, bytes).pipe(
      Effect.tapError((error) => input.onCacheError?.(error) ?? Effect.void),
      Effect.ignoreCause,
    );
    return bytes;
  });
}

export function parseSafetensors(input: ArrayBufferLike | Uint8Array): Effect.Effect<
  {
    readonly embeddings: Float32Array;
    readonly vocabSize: number;
    readonly dims: number;
  },
  Model2VecError
> {
  const bytes = ArrayBuffer.isView(input)
    ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
    : new Uint8Array(input);
  if (bytes.byteLength < 8) {
    return Effect.fail(model2VecError('invalid_artifact', 'Safetensors payload too short for header length'));
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLenBig = view.getBigUint64(0, true);
  if (headerLenBig === 0n || headerLenBig > BigInt(MAX_SAFETENSORS_HEADER_BYTES)) {
    return Effect.fail(model2VecError('invalid_artifact', `Invalid safetensors header length: ${headerLenBig}`));
  }

  const headerLen = Number(headerLenBig);
  if (8 + headerLen > bytes.byteLength) {
    return Effect.fail(model2VecError('invalid_artifact', 'Safetensors header exceeds payload size'));
  }

  const headerText = new TextDecoder().decode(bytes.subarray(8, 8 + headerLen));

  return Schema.decodeUnknownEffect(SafetensorsHeaderSchema)(headerText).pipe(
    Effect.mapError((cause) => model2VecError('invalid_artifact', 'Malformed safetensors JSON header', cause)),
    Effect.flatMap((header) => {
      const tensorKey = Object.keys(header).find((key) => key !== '__metadata__');
      return Schema.decodeUnknownEffect(TensorMetaSchema)(tensorKey ? header[tensorKey] : undefined).pipe(
        Effect.mapError((cause) => model2VecError('invalid_artifact', 'Invalid safetensors tensor metadata', cause)),
      );
    }),
    Effect.flatMap((meta) => {
      const [vocabSize, dims] = meta.shape;
      const [start, end] = meta.data_offsets;
      const expectedBytes = vocabSize * dims * Float32Array.BYTES_PER_ELEMENT;
      if (end - start !== expectedBytes || 8 + headerLen + end > bytes.byteLength) {
        return Effect.fail(model2VecError('invalid_artifact', 'Safetensors tensor bounds do not match shape/size'));
      }

      const tensorBytes = bytes.slice(8 + headerLen + start, 8 + headerLen + end);
      const embeddings = new Float32Array(tensorBytes.buffer, tensorBytes.byteOffset, vocabSize * dims);
      return Effect.succeed({ embeddings, vocabSize, dims });
    }),
  );
}

export function parseTokenizerVocab(bytes: Uint8Array): Effect.Effect<ReadonlyMap<string, number>, Model2VecError> {
  const text = new TextDecoder().decode(bytes);
  return Schema.decodeUnknownEffect(TokenizerSchema)(text).pipe(
    Effect.mapError((cause) => model2VecError('invalid_artifact', 'Invalid tokenizer.json vocabulary', cause)),
    Effect.flatMap((parsed) => {
      const entries = Object.entries(parsed.model.vocab);
      if (entries.length === 0) {
        return Effect.fail(model2VecError('invalid_artifact', 'Empty tokenizer vocabulary'));
      }
      return Effect.succeed(new Map<string, number>(entries));
    }),
  );
}

/** Applies the pinned `BertNormalizer` pipeline (`clean_text`, `lowercase`, and accent stripping). */
export function normalizeBertText(text: string): string {
  return text
    .replaceAll(CLEAN_CONTROL_PATTERN, '')
    .replaceAll(WHITESPACE_PATTERN, ' ')
    .toLowerCase()
    .normalize('NFD')
    .replaceAll(COMBINING_MARK_PATTERN, '');
}

/** Greedy WordPiece tokenizer over `tokenizer.json`'s `model.vocab` map. */
export function tokenizeWordPiece(text: string, vocab: ReadonlyMap<string, number>): ReadonlyArray<number> {
  const ids: Array<number> = [];
  for (const word of normalizeBertText(text).match(WORD_PATTERN) ?? []) {
    if (word.length > MAX_WORDPIECE_WORD_LENGTH) {
      continue;
    }

    let cursor = 0;
    while (cursor < word.length) {
      let matchedId: number | undefined;
      let matchedEnd = cursor;
      for (let end = word.length; end > cursor; end -= 1) {
        const piece = Match.value(cursor).pipe(
          Match.when(0, () => word.slice(cursor, end)),
          Match.orElse(() => `##${word.slice(cursor, end)}`),
        );
        const id = vocab.get(piece);
        if (id !== undefined) {
          matchedId = id;
          matchedEnd = end;
          break;
        }
      }
      if (matchedId === undefined) {
        break;
      }
      ids.push(matchedId);
      cursor = matchedEnd;
    }
  }
  return ids;
}

export function embedModel2Vec(weights: Model2VecWeights, text: string): Float32Array {
  const out = new Float32Array(weights.dims);
  const tokenIds = tokenizeWordPiece(text, weights.vocab);
  let count = 0;

  for (const id of tokenIds) {
    if (id < 0 || id >= weights.vocabSize) {
      continue;
    }
    const base = id * weights.dims;
    for (let i = 0; i < weights.dims; i += 1) {
      out[i] = (out[i] ?? 0) + (weights.embeddings[base + i] ?? 0);
    }
    count += 1;
  }

  if (count === 0) {
    return out;
  }

  let sumSq = 0;
  for (let i = 0; i < weights.dims; i += 1) {
    const val = (out[i] ?? 0) / count;
    out[i] = val;
    sumSq += val * val;
  }
  const norm = Math.sqrt(sumSq);
  if (norm > 0) {
    for (let i = 0; i < weights.dims; i += 1) {
      out[i] = (out[i] ?? 0) / norm;
    }
  }
  return out;
}

export type LoadModel2VecOptions = {
  readonly model: string;
  readonly cacheRoot?: string;
  readonly timeoutMs?: number;
  readonly fetch?: FetchFn;
  readonly manifest?: Readonly<Record<string, VerifiedModelSpec>>;
  readonly onCacheError?: (error: Model2VecError) => Effect.Effect<void>;
};

export function loadModel2Vec(
  options: LoadModel2VecOptions,
): Effect.Effect<Model2VecWeights, Model2VecError | OperationTimeoutError> {
  const manifest: Readonly<Record<string, VerifiedModelSpec>> = options.manifest ?? VERIFIED_MODEL2VEC_MODELS;
  const spec = Option.getOrUndefined(EffectRecord.get(manifest, options.model));
  if (!spec) {
    return Effect.fail(model2VecError('untrusted_model', `Model is not in the verified manifest: ${options.model}`));
  }

  if (!REVISION_PATTERN.test(spec.revision)) {
    return Effect.fail(
      model2VecError('untrusted_model', `Model revision must be a 40-char commit SHA: ${spec.revision}`),
    );
  }

  const timeoutMs = options.timeoutMs ?? DEFAULT_DOWNLOAD_TIMEOUT_MS;

  return Effect.gen(function* () {
    const cacheDir = yield* resolveModelCacheDir(options.model, options.cacheRoot ?? defaultModelCacheRoot());
    const baseUrl = `https://huggingface.co/${options.model}/resolve/${spec.revision}`;

    const [tokenizerBytes, safetensorsBytes] = yield* Effect.all(
      [
        loadOrDownloadArtifact(
          compact({
            filePath: join(cacheDir, 'tokenizer.json'),
            url: `${baseUrl}/tokenizer.json`,
            spec: spec.files['tokenizer.json'],
            timeoutMs,
            fetch: options.fetch,
            onCacheError: options.onCacheError,
          }),
        ),
        loadOrDownloadArtifact(
          compact({
            filePath: join(cacheDir, 'model.safetensors'),
            url: `${baseUrl}/model.safetensors`,
            spec: spec.files['model.safetensors'],
            timeoutMs,
            fetch: options.fetch,
            onCacheError: options.onCacheError,
          }),
        ),
      ],
      { concurrency: 2 },
    );

    const [vocab, tensor] = yield* Effect.all([
      parseTokenizerVocab(tokenizerBytes),
      parseSafetensors(safetensorsBytes),
    ]);

    return {
      vocab,
      embeddings: tensor.embeddings,
      vocabSize: tensor.vocabSize,
      dims: tensor.dims,
    };
  });
}

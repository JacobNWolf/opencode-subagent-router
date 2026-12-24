import { Database } from 'bun:sqlite';
import { describe, expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';

import { Deferred, Effect, Exit, Layer, Match, Scope } from 'effect';

import type { LadderRung, ModelRef } from '../src/routing/types';
import { makeTelemetryLayer, makeTelemetryRepo } from '../src/telemetry/db';
import {
  assertPathWithinRoot,
  defaultModelCacheRoot,
  embedModel2Vec,
  fetchVerifiedArtifact,
  isAllowedModelHost,
  loadModel2Vec,
  MAX_REDIRECTS,
  MAX_SAFETENSORS_HEADER_BYTES,
  model2VecError,
  parseSafetensors,
  parseTokenizer,
  resolveModelCacheDir,
  sha256Hex,
  validateRemoteUrl,
  VERIFIED_MODEL2VEC_MODELS,
  writeArtifactAtomic,
} from '../src/telemetry/model2vec';
import type { FetchFn, Model2VecError, Model2VecWeights, VerifiedModelSpec } from '../src/telemetry/model2vec';
import { executeTelemetryWrite, hashPrompt, makeTelemetryTracker, TelemetryWrite } from '../src/telemetry/tracker';
import {
  analyzeEscalation,
  createEmbedderHandle,
  decodeVector,
  dotProduct,
  embedNgram,
  encodeVector,
  EscalatedTarget,
  formatEmbeddingText,
  NGRAM_DIMS,
  NGRAM_MODEL_NAME,
  ngramEmbedder,
  rankNeighbors,
  shouldEscalate,
  stepUpTarget,
} from '../src/telemetry/vectors';
import type { EmbedderHandle, NeighborOutcome } from '../src/telemetry/vectors';
import { opus, setupPlugin, sonnet } from './plugin-fixture';

const encoder = new TextEncoder();
const TEST_REVISION = '0123456789abcdef0123456789abcdef01234567';

type SubagentTaskInput = {
  agent: string;
  prompt: string;
  model?: string;
};

type T3TaskInput = {
  role: string;
  task: string;
  target?: {
    model?: string;
    options?: Array<{ id: string; value: string }>;
  };
};

const subagentTask = (input: SubagentTaskInput): SubagentTaskInput => ({ ...input });
const t3Task = (input: T3TaskInput): T3TaskInput => ({ ...input });

function buildSafetensors(rows: ReadonlyArray<ReadonlyArray<number>>, withMetadata = false): Uint8Array {
  const vocabSize = rows.length;
  const dims = rows[0]?.length ?? 0;
  const floats = new Float32Array(vocabSize * dims);
  for (let r = 0; r < vocabSize; r += 1) {
    const row = rows[r] ?? [];
    for (let c = 0; c < dims; c += 1) {
      floats[r * dims + c] = row[c] ?? 0;
    }
  }
  const tensorBytes = new Uint8Array(floats.buffer, floats.byteOffset, floats.byteLength);
  const embeddings = {
    dtype: 'F32',
    shape: [vocabSize, dims],
    data_offsets: [0, tensorBytes.byteLength],
  };
  const headerObj = withMetadata ? { __metadata__: { format: 'pt' }, embeddings } : { embeddings };
  const headerBytes = encoder.encode(JSON.stringify(headerObj));
  const payload = new Uint8Array(8 + headerBytes.byteLength + tensorBytes.byteLength);
  new DataView(payload.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
  payload.set(headerBytes, 8);
  payload.set(tensorBytes, 8 + headerBytes.byteLength);
  return payload;
}

function buildTokenizerBytes(vocab: Readonly<Record<string, number>>): Uint8Array {
  return encoder.encode(
    JSON.stringify({
      version: '1.0',
      added_tokens: [],
      normalizer: {
        type: 'BertNormalizer',
        clean_text: true,
        handle_chinese_chars: true,
        strip_accents: null,
        lowercase: true,
      },
      pre_tokenizer: { type: 'BertPreTokenizer' },
      post_processor: null,
      decoder: { type: 'WordPiece', prefix: '##', cleanup: true },
      model: {
        type: 'WordPiece',
        unk_token: '[UNK]',
        continuing_subword_prefix: '##',
        max_input_chars_per_word: 100,
        vocab,
      },
    }),
  );
}

function buildTestTokenizer(vocab: Readonly<Record<string, number>>) {
  return Effect.runSync(parseTokenizer(buildTokenizerBytes(vocab)));
}

function buildTestManifest(tokenizerBytes: Uint8Array, safetensorsBytes: Uint8Array) {
  return {
    'minishlab/test-model': {
      revision: TEST_REVISION,
      files: {
        'tokenizer.json': { sha256: sha256Hex(tokenizerBytes), maxBytes: tokenizerBytes.byteLength + 1024 },
        'model.safetensors': { sha256: sha256Hex(safetensorsBytes), maxBytes: safetensorsBytes.byteLength + 1024 },
      },
    },
  } satisfies Readonly<Record<string, VerifiedModelSpec>>;
}

function readVectorRows(dbPath: string) {
  const db = new Database(dbPath, { readonly: true });
  try {
    return db
      .query<{ run_id: string; model_name: string; dims: number; vec: Uint8Array }, []>(
        'SELECT run_id, model_name, dims, vec FROM prompt_vectors ORDER BY run_id ASC',
      )
      .all();
  } finally {
    db.close();
  }
}

function readRunRows(dbPath: string) {
  const db = new Database(dbPath, { readonly: true });
  try {
    return db
      .query<
        { id: string; chosen_model: string; chosen_tier: string; decision_source: string; outcome: string | null },
        []
      >(
        'SELECT id, chosen_model, chosen_tier, decision_source, outcome FROM routing_runs ORDER BY created_at ASC, id ASC',
      )
      .all();
  } finally {
    db.close();
  }
}

async function waitUntil(predicate: () => boolean, timeoutMs = 2000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() >= deadline) {
      throw new Error(`Timed out after ${timeoutMs}ms waiting for condition`);
    }
    await Bun.sleep(5);
  }
}

async function waitForSettledVectors(
  dbPath: string,
  ids: ReadonlyArray<string>,
  expectedOutcome: string,
): Promise<void> {
  await waitUntil(() => {
    const runs = readRunRows(dbPath);
    const vectors = readVectorRows(dbPath);
    const vectorIds = new Set(vectors.map((row) => row.run_id));
    return ids.every((id) => runs.some((row) => row.id === id && row.outcome === expectedOutcome) && vectorIds.has(id));
  });
}

describe('model2vec security and artifact loading', () => {
  test('pins built-in verified models to immutable commit SHAs and SHA-256 hashes', () => {
    for (const model of ['minishlab/potion-base-2M', 'minishlab/potion-base-8M'] as const) {
      const spec = VERIFIED_MODEL2VEC_MODELS[model];
      expect(spec.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(spec.files['tokenizer.json'].sha256).toMatch(/^[0-9a-f]{64}$/);
      expect(spec.files['model.safetensors'].sha256).toMatch(/^[0-9a-f]{64}$/);
    }
  });

  test('resolves model cache root and prevents path traversal', async () => {
    expect(defaultModelCacheRoot({ XDG_CACHE_HOME: '/custom/cache' })).toBe(
      join('/custom/cache', 'opencode', 'subagent-router', 'models'),
    );
    expect(defaultModelCacheRoot({ XDG_CACHE_HOME: '   ' })).toBe(
      join(homedir(), '.cache', 'opencode', 'subagent-router', 'models'),
    );
    expect(defaultModelCacheRoot({})).toBe(join(homedir(), '.cache', 'opencode', 'subagent-router', 'models'));

    const valid = await Effect.runPromise(resolveModelCacheDir('minishlab/potion-base-2M', '/tmp/cache-root'));
    expect(valid).toBe(join('/tmp/cache-root', 'minishlab', 'potion-base-2M'));
    expect(Exit.isFailure(await Effect.runPromiseExit(assertPathWithinRoot('/tmp/cache-root', '/tmp/other')))).toBe(
      true,
    );
    expect(
      Exit.isFailure(await Effect.runPromiseExit(assertPathWithinRoot('/tmp/cache-root', '/tmp/cache-root'))),
    ).toBe(true);

    for (const bad of [
      '../etc/passwd',
      'minishlab/..',
      'minishlab/a..b',
      'no-slash',
      'a/b/c',
      '/abs/model',
      'org/model?query=1',
    ]) {
      const exit = await Effect.runPromiseExit(resolveModelCacheDir(bad, '/tmp/cache-root'));
      expect(Exit.isFailure(exit)).toBe(true);
    }
  });

  test('validates remote model URLs against HTTPS and Hugging Face host allowlist', async () => {
    expect(isAllowedModelHost('huggingface.co')).toBe(true);
    expect(isAllowedModelHost('us.aws.cdn.hf.co')).toBe(true);
    expect(isAllowedModelHost('cdn.huggingface.co')).toBe(true);
    expect(isAllowedModelHost('evil-huggingface.co')).toBe(false);

    const ok = await Effect.runPromise(
      validateRemoteUrl('https://huggingface.co/minishlab/potion-base-2M/resolve/abc/tokenizer.json'),
    );
    expect(ok.hostname).toBe('huggingface.co');

    for (const bad of [
      'not-a-valid-url',
      'http://huggingface.co/minishlab/potion-base-2M/resolve/abc/tokenizer.json',
      'file:///etc/passwd',
      'https://user:pass@huggingface.co/minishlab/potion-base-2M',
      'https://huggingface.co:8443/minishlab/potion-base-2M',
      'https://169.254.169.254/latest/meta-data/',
      'https://evil.example.com/model.safetensors',
    ]) {
      const exit = await Effect.runPromiseExit(validateRemoteUrl(bad));
      expect(Exit.isFailure(exit)).toBe(true);
    }
  });

  test('enforces redirect allowlist, manual redirect mode, credentials omit, size caps, and SHA-256 integrity', async () => {
    const payload = encoder.encode('verified-artifact-bytes');
    const digest = sha256Hex(payload);
    const seenInits: Array<RequestInit> = [];

    // 1. Safe redirect from huggingface.co -> us.aws.cdn.hf.co with verified SHA-256
    const invalidWithoutCustomFetch = await Effect.runPromiseExit(
      fetchVerifiedArtifact({
        url: 'http://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: digest,
        maxBytes: 1024,
      }),
    );
    expect(String(invalidWithoutCustomFetch)).toContain('invalid_url');

    const redirectFetch: FetchFn = async (url, init) => {
      if (init) {
        seenInits.push(init);
      }
      if (String(url).startsWith('https://huggingface.co/')) {
        return new Response(null, {
          status: 302,
          headers: { location: 'https://us.aws.cdn.hf.co/xet/object-123' },
        });
      }
      return new Response(payload, { status: 200, headers: { 'content-length': String(payload.byteLength) } });
    };

    const bytes = await Effect.runPromise(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: digest.toUpperCase(),
        maxBytes: 1024,
        fetch: redirectFetch,
      }),
    );
    expect(bytes).toEqual(payload);
    expect(seenInits).toHaveLength(2);
    expect(seenInits[0]?.redirect).toBe('manual');
    expect(seenInits[0]?.credentials).toBe('omit');
    expect(seenInits[0]?.signal).toBeDefined();

    // 2. Empty body response (response.body === null)
    const emptyDigest = sha256Hex(new Uint8Array(0));
    const emptyBytes = await Effect.runPromise(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/empty',
        expectedSha256: emptyDigest,
        maxBytes: 16,
        fetch: async () => new Response(null, { status: 200 }),
      }),
    );
    expect(emptyBytes.byteLength).toBe(0);

    // 3. Disallowed redirect target (SSRF to metadata IP)
    const ssrfExit = await Effect.runPromiseExit(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: digest,
        maxBytes: 1024,
        fetch: async () =>
          new Response(null, { status: 302, headers: { location: 'https://169.254.169.254/latest/meta-data/' } }),
      }),
    );
    expect(Exit.isFailure(ssrfExit)).toBe(true);
    expect(String(ssrfExit)).toContain('redirect_blocked');

    // 4. Redirect missing Location header
    const noLocationExit = await Effect.runPromiseExit(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: digest,
        maxBytes: 1024,
        fetch: async () => new Response(null, { status: 302 }),
      }),
    );
    expect(Exit.isFailure(noLocationExit)).toBe(true);
    expect(String(noLocationExit)).toContain('redirect_blocked');

    // 5. Redirect loop exceeding MAX_REDIRECTS
    let hops = 0;
    const loopExit = await Effect.runPromiseExit(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: digest,
        maxBytes: 1024,
        fetch: async () => {
          hops += 1;
          return new Response(null, {
            status: 302,
            headers: { location: `https://huggingface.co/hop/${hops}` },
          });
        },
      }),
    );
    expect(hops).toBe(MAX_REDIRECTS + 1);
    expect(Exit.isFailure(loopExit)).toBe(true);
    expect(String(loopExit)).toContain('redirect_blocked');

    // 6. HTTP error status and transport error
    const httpErrExit = await Effect.runPromiseExit(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: digest,
        maxBytes: 1024,
        fetch: async () => new Response('not found', { status: 404 }),
      }),
    );
    expect(String(httpErrExit)).toContain('download_failed');

    const netErrExit = await Effect.runPromiseExit(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: digest,
        maxBytes: 1024,
        fetch: () => Promise.reject(new Error('network down')),
      }),
    );
    expect(String(netErrExit)).toContain('download_failed');

    // 7. Declared Content-Length exceeds maxBytes
    const declaredBigExit = await Effect.runPromiseExit(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: digest,
        maxBytes: 10,
        fetch: async () => new Response('x'.repeat(20), { status: 200, headers: { 'content-length': '20' } }),
      }),
    );
    expect(String(declaredBigExit)).toContain('size_exceeded');

    // 8. Streamed payload exceeds maxBytes without Content-Length
    let cancelled = false;
    const streamBigExit = await Effect.runPromiseExit(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: digest,
        maxBytes: 10,
        fetch: async () =>
          new Response(
            new ReadableStream<Uint8Array>({
              pull(controller) {
                controller.enqueue(new Uint8Array(6));
              },
              cancel() {
                cancelled = true;
              },
            }),
            { status: 200 },
          ),
      }),
    );
    expect(cancelled).toBe(true);
    expect(String(streamBigExit)).toContain('size_exceeded');

    // 9. Non-binary stream chunk and stream read error
    const nonBinaryExit = await Effect.runPromiseExit(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: digest,
        maxBytes: 100,
        fetch: async () =>
          new Response(
            new ReadableStream({
              start(controller) {
                controller.enqueue({ bad: true });
                controller.close();
              },
            }),
            { status: 200 },
          ),
      }),
    );
    expect(String(nonBinaryExit)).toContain('download_failed');

    const streamErrExit = await Effect.runPromiseExit(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: digest,
        maxBytes: 100,
        fetch: async () =>
          new Response(
            new ReadableStream<Uint8Array>({
              start(controller) {
                controller.error(new Error('stream aborted'));
              },
            }),
            { status: 200 },
          ),
      }),
    );
    expect(String(streamErrExit)).toContain('download_failed');

    // 10. SHA-256 integrity mismatch
    const hashMismatchExit = await Effect.runPromiseExit(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: '0'.repeat(64),
        maxBytes: 1024,
        fetch: async () => new Response(payload, { status: 200 }),
      }),
    );
    expect(String(hashMismatchExit)).toContain('integrity_mismatch');

    // 11. Download timeout aborts hung requests via FetchHttpClient's AbortSignal
    const timeoutExit = await Effect.runPromiseExit(
      fetchVerifiedArtifact({
        url: 'https://huggingface.co/minishlab/test/resolve/abc/model.safetensors',
        expectedSha256: digest,
        maxBytes: 1024,
        timeoutMs: 15,
        fetch: async (_url, init) =>
          new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener('abort', () => reject(new Error('aborted')));
          }),
      }),
    );
    expect(String(timeoutExit)).toContain('OperationTimeoutError');
  });

  test('downloads once into verified cache, reuses cache on hit, and re-downloads if cache is tampered', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-m2v-'));
    try {
      const tokenizerBytes = buildTokenizerBytes({ auth: 0, bug: 1, '##s': 2 });
      const safetensorsBytes = buildSafetensors(
        [
          [1, 0],
          [0, 1],
          [0, 1],
        ],
        true,
      );
      const manifest = buildTestManifest(tokenizerBytes, safetensorsBytes);
      const fetchedUrls: Array<string> = [];

      const mockFetch: FetchFn = async (url) => {
        const href = String(url);
        fetchedUrls.push(href);
        if (href.endsWith('/tokenizer.json')) {
          return new Response(tokenizerBytes, { status: 200 });
        }
        return new Response(safetensorsBytes, { status: 200 });
      };

      // First load downloads and caches atomically with 0o600 permissions
      const first = await Effect.runPromise(
        loadModel2Vec({ model: 'minishlab/test-model', cacheRoot: dir, fetch: mockFetch, manifest }),
      );
      expect(first.vocabSize).toBe(3);
      expect(first.dims).toBe(2);
      expect(fetchedUrls).toHaveLength(2);
      expect(fetchedUrls[0]).toContain(`/resolve/${TEST_REVISION}/`);

      const tokPath = join(dir, 'minishlab', 'test-model', 'tokenizer.json');
      expect(statSync(tokPath).mode & 0o777).toBe(0o600);

      // Second load hits verified cache with zero network requests
      const second = await Effect.runPromise(
        loadModel2Vec({ model: 'minishlab/test-model', cacheRoot: dir, fetch: mockFetch, manifest }),
      );
      expect(second.dims).toBe(2);
      expect(fetchedUrls).toHaveLength(2);

      // Tampering with cached tokenizer triggers SHA-256 mismatch and clean re-download
      writeFileSync(tokPath, 'tampered');
      const third = await Effect.runPromise(
        loadModel2Vec({ model: 'minishlab/test-model', cacheRoot: dir, fetch: mockFetch, manifest }),
      );
      expect(third.tokenizer.encode('auth', { add_special_tokens: false }).ids).toEqual([0]);
      expect(fetchedUrls).toHaveLength(3);

      // Oversized cached file is also rejected and re-downloaded
      writeFileSync(tokPath, 'x'.repeat(tokenizerBytes.byteLength + 2048));
      await Effect.runPromise(
        loadModel2Vec({ model: 'minishlab/test-model', cacheRoot: dir, fetch: mockFetch, manifest }),
      );
      expect(fetchedUrls).toHaveLength(4);

      // Atomic write error cleans up temp file and surfaces cache_error
      const badTarget = join(dir, 'existing-dir');
      mkdirSync(badTarget);
      const writeExit = await Effect.runPromiseExit(writeArtifactAtomic(badTarget, new Uint8Array([1, 2, 3])));
      expect(String(writeExit)).toContain('cache_error');

      // A directory at the artifact path prevents both cache reads and writes.
      rmSync(tokPath, { force: true });
      mkdirSync(tokPath);
      const cacheErrors: Array<Model2VecError> = [];
      const fromUnwritableCache = await Effect.runPromise(
        loadModel2Vec({
          model: 'minishlab/test-model',
          cacheRoot: dir,
          fetch: mockFetch,
          manifest,
          onCacheError: (error) =>
            Effect.sync(() => {
              cacheErrors.push(error);
            }),
        }),
      );
      expect(fromUnwritableCache.tokenizer.encode('auth', { add_special_tokens: false }).ids).toEqual([0]);
      expect(fromUnwritableCache.dims).toBe(2);
      expect(cacheErrors).toHaveLength(1);
      expect(cacheErrors[0]?.reason).toBe('cache_error');

      const silentUnwritable = await Effect.runPromise(
        loadModel2Vec({ model: 'minishlab/test-model', cacheRoot: dir, fetch: mockFetch, manifest }),
      );
      expect(silentUnwritable.tokenizer.encode('auth', { add_special_tokens: false }).ids).toEqual([0]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('rejects untrusted models, prototype keys, and mutable revisions', async () => {
    for (const model of ['attacker/backdoor-model', 'toString', '__proto__']) {
      const exit = await Effect.runPromiseExit(loadModel2Vec({ model }));
      expect(String(exit)).toContain('untrusted_model');
    }

    const mutableManifest = {
      'minishlab/mutable': {
        revision: 'main',
        files: {
          'tokenizer.json': { sha256: '0'.repeat(64), maxBytes: 1024 },
          'model.safetensors': { sha256: '0'.repeat(64), maxBytes: 1024 },
        },
      },
    } satisfies Readonly<Record<string, VerifiedModelSpec>>;
    const mutableExit = await Effect.runPromiseExit(
      loadModel2Vec({ model: 'minishlab/mutable', manifest: mutableManifest }),
    );
    expect(String(mutableExit)).toContain('untrusted_model');
  });

  test('parses safetensors and tokenizer.json safely and rejects malformed payloads', async () => {
    const validBytes = buildSafetensors([
      [1, 2],
      [3, 4],
    ]);
    const fromUint8 = await Effect.runPromise(parseSafetensors(validBytes));
    expect(fromUint8.vocabSize).toBe(2);
    expect(fromUint8.dims).toBe(2);
    expect(Array.from(fromUint8.embeddings)).toEqual([1, 2, 3, 4]);

    const fromArrayBuffer = await Effect.runPromise(parseSafetensors(validBytes.buffer.slice(0)));
    expect(fromArrayBuffer.dims).toBe(2);

    // Too short
    expect(String(await Effect.runPromiseExit(parseSafetensors(new Uint8Array(4))))).toContain('invalid_artifact');

    // Zero header length
    expect(String(await Effect.runPromiseExit(parseSafetensors(new Uint8Array(8))))).toContain('invalid_artifact');

    // Header length exceeds MAX_SAFETENSORS_HEADER_BYTES
    const hugeHeader = new Uint8Array(16);
    new DataView(hugeHeader.buffer).setBigUint64(0, BigInt(MAX_SAFETENSORS_HEADER_BYTES + 1), true);
    expect(String(await Effect.runPromiseExit(parseSafetensors(hugeHeader)))).toContain('invalid_artifact');

    // Header length exceeds buffer size
    const truncatedHeader = new Uint8Array(12);
    new DataView(truncatedHeader.buffer).setBigUint64(0, 100n, true);
    expect(String(await Effect.runPromiseExit(parseSafetensors(truncatedHeader)))).toContain('invalid_artifact');

    // Malformed JSON header
    const badJson = encoder.encode('{not-json');
    const badJsonBuf = new Uint8Array(8 + badJson.byteLength);
    new DataView(badJsonBuf.buffer).setBigUint64(0, BigInt(badJson.byteLength), true);
    badJsonBuf.set(badJson, 8);
    expect(String(await Effect.runPromiseExit(parseSafetensors(badJsonBuf)))).toContain('invalid_artifact');

    // Metadata only (no tensor key)
    const metaOnly = encoder.encode(JSON.stringify({ __metadata__: { format: 'pt' } }));
    const metaOnlyBuf = new Uint8Array(8 + metaOnly.byteLength);
    new DataView(metaOnlyBuf.buffer).setBigUint64(0, BigInt(metaOnly.byteLength), true);
    metaOnlyBuf.set(metaOnly, 8);
    expect(String(await Effect.runPromiseExit(parseSafetensors(metaOnlyBuf)))).toContain('invalid_artifact');

    // Mismatched offsets vs shape/size
    const badOffsets = encoder.encode(
      JSON.stringify({ embeddings: { dtype: 'F32', shape: [2, 2], data_offsets: [0, 8] } }),
    );
    const badOffsetsBuf = new Uint8Array(8 + badOffsets.byteLength + 16);
    new DataView(badOffsetsBuf.buffer).setBigUint64(0, BigInt(badOffsets.byteLength), true);
    badOffsetsBuf.set(badOffsets, 8);
    expect(String(await Effect.runPromiseExit(parseSafetensors(badOffsetsBuf)))).toContain('invalid_artifact');

    // Tokenizer parsing
    const tokenizer = await Effect.runPromise(parseTokenizer(buildTokenizerBytes({ hello: 0, '##world': 1 })));
    expect(tokenizer.token_to_id('hello')).toBe(0);
    expect(String(await Effect.runPromiseExit(parseTokenizer(encoder.encode('not-json'))))).toContain(
      'invalid_artifact',
    );
    expect(String(await Effect.runPromiseExit(parseTokenizer(encoder.encode('{}'))))).toContain('invalid_artifact');
    expect(String(await Effect.runPromiseExit(parseTokenizer(buildTokenizerBytes({}))))).toContain('invalid_artifact');
  });

  test('computes L2-normalized mean embeddings via @huggingface/tokenizers and skips [UNK]', () => {
    const weights: Model2VecWeights = {
      tokenizer: buildTestTokenizer({
        run: 0,
        '##ning': 1,
        zero: 2,
        '[UNK]': 3,
        oob: 99,
      }),
      embeddings: new Float32Array([1, 0, 0, 1, 0, 0, 10, 10]),
      vocabSize: 4,
      dims: 2,
    };

    // Unknown words map to [UNK] (id 3) and are skipped before pooling, just like Model2Vec StaticModel
    const embedded = embedModel2Vec(weights, 'Running unknownword oob');
    expect(embedded[0]).toBeCloseTo(Math.SQRT1_2, 5);
    expect(embedded[1]).toBeCloseTo(Math.SQRT1_2, 5);

    // All-unknown / whitespace input -> zero vector
    expect(Array.from(embedModel2Vec(weights, 'unknownword'))).toEqual([0, 0]);
    expect(Array.from(embedModel2Vec(weights, '   '))).toEqual([0, 0]);
    // Matched zero-norm vector -> stays zero without NaN
    expect(Array.from(embedModel2Vec(weights, 'zero'))).toEqual([0, 0]);
  });

  test('matches pinned minishlab/potion-base-8M BertNormalizer, BertPreTokenizer, and WordPiece token IDs', async () => {
    // Exact token IDs from pinned minishlab/potion-base-8M@bf8b056651a2c21b8d2565580b8569da283cab23 tokenizer.json
    const tokenizer = await Effect.runPromise(
      parseTokenizer(
        buildTokenizerBytes({
          '[UNK]': 1,
          '!': 5,
          "'": 11,
          ',': 16,
          '-': 17,
          '/': 19,
          ':': 30,
          '=': 33,
          _: 41,
          a: 43,
          b: 44,
          c: 45,
          d: 46,
          t: 62,
          '##s': 1021,
          world: 1094,
          don: 1129,
          '##z': 1486,
          stop: 1650,
          running: 1776,
          bar: 2353,
          search: 2951,
          '42': 3419,
          user: 4316,
          files: 5770,
          hello: 6598,
          cafe: 6674,
          facade: 7514,
          ba: 7676,
          id: 7915,
          resume: 12_752,
          naive: 14_749,
          uber: 18_175,
          fiancee: 18_461,
          cafes: 22_818,
          caf: 23_695,
          foo: 28_385,
        }),
      ),
    );
    const encodeIds = (text: string) => tokenizer.encode(text, { add_special_tokens: false }).ids;

    expect(encodeIds('   ')).toEqual([]);
    expect(encodeIds('café')).toEqual([6674]);
    expect(encodeIds('cafe')).toEqual([6674]);
    expect(encodeIds('CAFÉ')).toEqual([6674]);
    expect(encodeIds('ca\u0000\u200bfé')).toEqual([6674]);
    expect(encodeIds('café!')).toEqual([6674, 5]);
    expect(encodeIds('!!!')).toEqual([5, 5, 5]);
    expect(encodeIds('hello, world!')).toEqual([6598, 16, 1094, 5]);
    expect(encodeIds('foo_bar_baz')).toEqual([28_385, 41, 2353, 41, 7676, 1486]);
    expect(encodeIds('user_id=42')).toEqual([4316, 41, 7915, 33, 3419]);
    expect(encodeIds("don't stop")).toEqual([1129, 11, 62, 1650]);
    expect(encodeIds('a-b/c:d')).toEqual([43, 17, 44, 19, 45, 30, 46]);
    expect(encodeIds('cafés')).toEqual([22_818]);
    expect(encodeIds('cafes')).toEqual([22_818]);
    expect(encodeIds('naïve résumé')).toEqual([14_749, 12_752]);
    expect(encodeIds('naive resume')).toEqual([14_749, 12_752]);
    expect(encodeIds('résumés')).toEqual([12_752, 1021]);
    expect(encodeIds('resumes')).toEqual([12_752, 1021]);
    expect(encodeIds('Über façade fiancée')).toEqual([18_175, 7514, 18_461]);
    expect(encodeIds('Running search files!')).toEqual([1776, 2951, 5770, 5]);
  });
});

describe('vectors, ngram embedder, deferred handle, and escalation policy', () => {
  test('encodes/decodes Float32Array BLOBs, computes dot products, and formats embedding text', () => {
    const raw = new Float32Array([0.1, -0.2, 0.3, 0.4]);
    const sliced = raw.subarray(1, 3);
    const decoded = decodeVector(encodeVector(sliced));
    expect(decoded.length).toBe(2);
    expect(decoded[0]).toBeCloseTo(-0.2, 5);
    expect(decoded[1]).toBeCloseTo(0.3, 5);

    expect(dotProduct(new Float32Array([1, 0]), new Float32Array([0.5, 0.5, 9]))).toBeCloseTo(0.5, 5);

    expect(formatEmbeddingText('find routes')).toBe('find routes');
    expect(formatEmbeddingText('x'.repeat(2500))).toHaveLength(2000);
  });

  test('computes deterministic unit-norm ngram embeddings', () => {
    expect(ngramEmbedder.modelName).toBe(NGRAM_MODEL_NAME);
    expect(ngramEmbedder.dims).toBe(NGRAM_DIMS);

    const a = embedNgram('agent:explore\ndebug race condition in auth middleware');
    const b = embedNgram('agent:explore\ndebug race condition in auth middleware');
    const c = embedNgram('agent:explore\nrename css class button');
    const empty = embedNgram('   !!!   ');

    expect(dotProduct(a, b)).toBeCloseTo(1, 5);
    expect(dotProduct(a, c)).toBeLessThan(0.5);
    expect(dotProduct(empty, empty)).toBe(0);
  });

  test('manages single-flight Deferred embedder handles for ngram, pending model2vec, and failures', async () => {
    const scope = Effect.runSync(Scope.make());
    try {
      // 1. N-gram handle is immediately ready
      const ngramHandle = await Effect.runPromise(
        createEmbedderHandle({ enabled: true, backend: 'ngram', model: 'ignored' }).pipe(Scope.provide(scope)),
      );
      expect(await Effect.runPromise(ngramHandle.poll)).toBe(ngramEmbedder);
      expect(await Effect.runPromise(ngramHandle.await)).toBe(ngramEmbedder);

      // 2. Model2Vec handle stays non-blocking while loading, then becomes ready
      const gate = Effect.runSync(Deferred.make<Model2VecWeights>());
      const weights: Model2VecWeights = {
        tokenizer: buildTestTokenizer({ auth: 0 }),
        embeddings: new Float32Array([1, 0]),
        vocabSize: 1,
        dims: 2,
      };
      const m2vHandle = await Effect.runPromise(
        createEmbedderHandle(
          { enabled: true, backend: 'model2vec', model: 'minishlab/potion-base-2M' },
          {
            cacheRoot: '/tmp/unused',
            timeoutMs: 500,
            loadModel2Vec: () => Deferred.await(gate),
          },
        ).pipe(Scope.provide(scope)),
      );
      expect(await Effect.runPromise(m2vHandle.poll)).toBeUndefined();

      await Effect.runPromise(Deferred.succeed(gate, weights));
      const loaded = await Effect.runPromise(m2vHandle.await);
      expect(loaded?.modelName).toBe('minishlab/potion-base-2M');
      expect(loaded?.dims).toBe(2);
      expect(Array.from(loaded?.embed('auth') ?? [])).toEqual([1, 0]);
      expect((await Effect.runPromise(m2vHandle.poll))?.modelName).toBe('minishlab/potion-base-2M');

      // 3. Model2Vec failure invokes onError and resolves poll/await to undefined
      let errorReported = false;
      const failedHandle = await Effect.runPromise(
        createEmbedderHandle(
          { enabled: true, backend: 'model2vec', model: 'minishlab/potion-base-2M' },
          {
            loadModel2Vec: () => Effect.fail(model2VecError('download_failed', 'offline')),
            onError: () =>
              Effect.sync(() => {
                errorReported = true;
              }),
          },
        ).pipe(Scope.provide(scope)),
      );
      expect(await Effect.runPromise(failedHandle.await)).toBeUndefined();
      expect(await Effect.runPromise(failedHandle.poll)).toBeUndefined();
      expect(errorReported).toBe(true);

      // 4. Cache errors are nonfatal, unlike model load failures above.
      let cacheErrorReported = false;
      const cacheWarnHandle = await Effect.runPromise(
        createEmbedderHandle(
          { enabled: true, backend: 'model2vec', model: 'minishlab/potion-base-2M' },
          {
            loadModel2Vec: (opts) =>
              Effect.gen(function* () {
                if (opts.onCacheError) {
                  yield* opts.onCacheError(model2VecError('cache_error', 'read-only cache'));
                }
                return weights;
              }),
            onError: () =>
              Effect.sync(() => {
                cacheErrorReported = true;
              }),
          },
        ).pipe(Scope.provide(scope)),
      );
      expect((await Effect.runPromise(cacheWarnHandle.await))?.modelName).toBe('minishlab/potion-base-2M');
      expect(cacheErrorReported).toBe(true);
    } finally {
      await Effect.runPromise(Scope.close(scope, Exit.void));
    }
  });

  test('ranks neighbors, evaluates conservative escalation policy, and steps up ladder targets', () => {
    const query = new Float32Array([1, 0]);
    const ranked = rankNeighbors(
      query,
      [
        {
          runId: 'r_low',
          agent: 'explore',
          chosenModel: 'openai/luna#low',
          qualifiedModel: 'openai/luna#low',
          canonicalResolved: 1,
          outcome: 'thrash',
          costUsd: null,
          dims: 2,
          vec: encodeVector(new Float32Array([0.5, Math.sqrt(0.75)])),
        },
        {
          runId: 'r_mid',
          agent: 'explore',
          chosenModel: 'openai/luna#low',
          qualifiedModel: 'openai/luna#low',
          canonicalResolved: 1,
          outcome: 'error',
          costUsd: null,
          dims: 2,
          vec: encodeVector(new Float32Array([0.9, Math.sqrt(0.19)])),
        },
        {
          runId: 'r_top',
          agent: 'explore',
          chosenModel: 'openai/luna#low',
          qualifiedModel: 'openai/luna#low',
          canonicalResolved: 0,
          outcome: 'ok',
          costUsd: null,
          dims: 2,
          vec: encodeVector(new Float32Array([1, 0])),
        },
      ],
      0.85,
    );
    expect(ranked.map((r) => r.runId)).toEqual(['r_top', 'r_mid']);

    // Wilson + retry-adjusted utility requires >= 3 vector samples by default and escalates on confident degradation.
    const neighbors: ReadonlyArray<NeighborOutcome> = [
      { runId: 'r1', agent: 'explore', chosenModel: 'openai/luna#low', outcome: 'thrash', similarity: 0.95 },
      { runId: 'r2', agent: 'explore', chosenModel: 'openai/luna#low', outcome: 'error', similarity: 0.92 },
      { runId: 'r2b', agent: 'explore', chosenModel: 'openai/luna#low', outcome: 'ok', similarity: 0.9 },
      { runId: 'r3', agent: 'general', chosenModel: 'openai/luna#low', outcome: 'error', similarity: 0.99 },
      { runId: 'r4', agent: 'explore', chosenModel: 'openai/terra#low', outcome: 'error', similarity: 0.99 },
    ];
    expect(shouldEscalate('openai/luna#low', 'explore', neighbors)).toBe(true);
    expect(shouldEscalate('openai/luna#low', 'general', neighbors)).toBe(false);
    expect(shouldEscalate('openai/luna#low', undefined, neighbors)).toBe(false);
    expect(
      analyzeEscalation(
        'openai/luna#low',
        'explore',
        [
          { runId: 'ok1', agent: 'explore', chosenModel: 'openai/luna#low', outcome: 'ok', similarity: 0.95 },
          { runId: 'ok2', agent: 'explore', chosenModel: 'openai/luna#low', outcome: 'ok', similarity: 0.93 },
          { runId: 'ok3', agent: 'explore', chosenModel: 'openai/luna#low', outcome: 'ok', similarity: 0.92 },
        ],
        undefined,
        undefined,
        false,
        0.05,
      ),
    ).toMatchObject({ escalate: false, failureRate: 0 });

    // Retried and rework outcomes count as failures in Wilson + utility scoring.
    const reworkNeighbors: ReadonlyArray<NeighborOutcome> = [
      { runId: 'rt1', agent: 'explore', chosenModel: 'openai/luna#low', outcome: 'retried', similarity: 0.95 },
      { runId: 'rt2', agent: 'explore', chosenModel: 'openai/luna#low', outcome: 'rework', similarity: 0.94 },
      { runId: 'rt3', agent: 'explore', chosenModel: 'openai/luna#low', outcome: 'rework', similarity: 0.93 },
    ];
    expect(analyzeEscalation('openai/luna#low', 'explore', reworkNeighbors)).toMatchObject({
      escalate: true,
      failureRate: 1,
    });

    // Qualified fallback matches unresolved <-> resolved, but never matches two different resolved canonical models.
    const driftedNeighbors: ReadonlyArray<NeighborOutcome> = [
      {
        runId: 'd1',
        agent: 'explore',
        chosenModel: 'claude-agent/haiku#low',
        qualifiedModel: 'claude-agent/haiku#low',
        canonicalResolved: false,
        outcome: 'error',
        similarity: 0.95,
      },
      {
        runId: 'd2',
        agent: 'explore',
        chosenModel: 'anthropic/claude-haiku-4-5#low',
        qualifiedModel: 'openrouter/anthropic/claude-haiku-4.5#low',
        canonicalResolved: true,
        outcome: 'interrupted',
        similarity: 0.94,
      },
      {
        runId: 'd3',
        agent: 'explore',
        chosenModel: 'anthropic/claude-haiku-4-5#low',
        qualifiedModel: 'openrouter/anthropic/claude-haiku-4.5#low',
        canonicalResolved: true,
        outcome: 'thrash',
        similarity: 0.93,
      },
    ];
    expect(
      shouldEscalate(
        'anthropic/claude-haiku-4-5#low',
        'explore',
        driftedNeighbors,
        undefined,
        'claude-agent/haiku#low',
        true,
      ),
    ).toBe(true);

    const distinctResolvedNeighbors: ReadonlyArray<NeighborOutcome> = [
      {
        runId: 'h45_1',
        agent: 'explore',
        chosenModel: 'anthropic/claude-haiku-4-5#low',
        qualifiedModel: 'claude-agent/haiku#low',
        canonicalResolved: true,
        outcome: 'error',
        similarity: 0.96,
      },
      {
        runId: 'h45_2',
        agent: 'explore',
        chosenModel: 'anthropic/claude-haiku-4-5#low',
        qualifiedModel: 'claude-agent/haiku#low',
        canonicalResolved: true,
        outcome: 'error',
        similarity: 0.95,
      },
      {
        runId: 'h45_3',
        agent: 'explore',
        chosenModel: 'anthropic/claude-haiku-4-5#low',
        qualifiedModel: 'claude-agent/haiku#low',
        canonicalResolved: true,
        outcome: 'error',
        similarity: 0.94,
      },
    ];
    expect(
      shouldEscalate(
        'anthropic/claude-haiku-5-5#low',
        'explore',
        distinctResolvedNeighbors,
        undefined,
        'claude-agent/haiku#low',
        true,
      ),
    ).toBe(false);
    expect(
      shouldEscalate(
        'claude-agent/haiku#low',
        'explore',
        distinctResolvedNeighbors,
        undefined,
        'claude-agent/haiku#low',
        false,
      ),
    ).toBe(true);

    const parent: ModelRef = { providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'high' };
    const ladder: ReadonlyArray<LadderRung> = [
      {
        ref: { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'low' },
        tier: 'lookup',
        costRatio: 0.1,
        label: 'openai/gpt-6-luna#low',
      },
      {
        ref: { providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'low' },
        tier: 'focused',
        costRatio: 1,
        label: 'openai/gpt-6.1-sol#low',
      },
    ];

    const toNext = stepUpTarget(parent, ladder, 0);
    expect(
      Match.value(toNext).pipe(
        Match.tagsExhaustive({
          Rung: ({ rung, index }) => `${index}:${rung.label}`,
          Parent: ({ ref }) => ref.modelID,
        }),
      ),
    ).toBe('1:openai/gpt-6.1-sol#low');
    expect(stepUpTarget(parent, ladder, 1)).toEqual(EscalatedTarget.Parent({ ref: parent }));

    const ladderWithPricierRung: ReadonlyArray<LadderRung> = [
      ladder[0]!,
      {
        ref: { providerID: 'openai', modelID: 'gpt-6-astra', variant: 'low' },
        tier: 'bounded',
        costRatio: 2.5,
        label: 'openai/gpt-6-astra#low',
      },
      ladder[1]!,
    ];
    expect(stepUpTarget(parent, ladderWithPricierRung, 0)).toEqual(
      EscalatedTarget.Rung({ rung: ladder[1]!, index: 2 }),
    );
    expect(stepUpTarget(parent, [ladder[0]!, ladderWithPricierRung[1]!], 0)).toEqual(
      EscalatedTarget.Parent({ ref: parent }),
    );
  });
});

describe('vector persistence, tracker escalation, and plugin integration', () => {
  test('persists prompt vectors via migration 0002 and handles SaveVector edge cases cleanly', async () => {
    const scope = Effect.runSync(Scope.make());
    try {
      const context = await Effect.runPromise(Layer.build(makeTelemetryLayer(':memory:')).pipe(Scope.provide(scope)));
      const repo = await Effect.runPromise(Effect.provide(makeTelemetryRepo, context));

      await Effect.runPromise(
        repo.insertRun({
          id: 'run_1',
          createdAt: 1000,
          parentSession: 'ses_1',
          transport: 'native',
          agent: null,
          parentModel: 'claude-agent/opus#high',
          chosenModel: 'claude-agent/haiku#low',
          canonicalModel: 'anthropic/claude-haiku-5-5#low',
          qualifiedModel: 'claude-agent/haiku#low',
          canonicalResolved: 1,
          costRatio: 0.1,
          chosenTier: 'lookup',
          decisionSource: 'evaluator',
          promptHash: hashPrompt('debug race'),
          promptPreview: 'debug race',
          promptChars: 10,
        }),
      );
      await Effect.runPromise(
        repo.settleRun({
          id: 'run_1',
          childSession: null,
          status: 'error',
          durationMs: 200,
          childSteps: 1,
          toolErrors: 2,
          parentRetried: 0,
          outcome: 'error',
          inputTokens: null,
          outputTokens: null,
          reasoningTokens: null,
          cacheReadTokens: null,
          cacheWriteTokens: null,
          costUsd: null,
          ttftMs: null,
          finishReason: null,
          filesTouched: null,
        }),
      );

      // SaveVector without embedder is a no-op
      await Effect.runPromise(
        executeTelemetryWrite(
          repo,
          TelemetryWrite.SaveVector({
            runId: 'run_1',
            canonicalModel: 'anthropic/claude-haiku-5-5#low',
            qualifiedModel: 'claude-agent/haiku#low',
            canonicalResolved: true,
            embeddingText: 'debug race',
          }),
        ),
      );

      // SaveVector with failing embedder (no closing deferred) is a no-op
      const failedHandle = {
        poll: Effect.succeed(undefined),
        await: Effect.succeed(undefined),
      };
      await Effect.runPromise(
        executeTelemetryWrite(
          repo,
          TelemetryWrite.SaveVector({
            runId: 'run_1',
            canonicalModel: 'anthropic/claude-haiku-5-5#low',
            qualifiedModel: 'claude-agent/haiku#low',
            canonicalResolved: true,
            embeddingText: 'debug race',
          }),
          {
            embedder: failedHandle,
          },
        ),
      );

      // SaveVector with ready embedder persists BLOB and findSettledVectors matches NULL agent
      const readyHandle = {
        poll: Effect.succeed(ngramEmbedder),
        await: Effect.succeed(ngramEmbedder),
      };
      await Effect.runPromise(
        executeTelemetryWrite(
          repo,
          TelemetryWrite.SaveVector({
            runId: 'run_1',
            canonicalModel: 'anthropic/claude-haiku-5-5#low',
            qualifiedModel: 'claude-agent/haiku#low',
            canonicalResolved: true,
            embeddingText: 'debug race',
          }),
          {
            embedder: readyHandle,
          },
        ),
      );

      const found = await Effect.runPromise(
        repo.findSettledVectors({
          modelName: NGRAM_MODEL_NAME,
          dims: NGRAM_DIMS,
          canonicalModel: 'anthropic/claude-haiku-5-5#low',
          qualifiedModel: null,
          canonicalResolved: 1,
          agent: null,
          limit: 10,
        }),
      );
      expect(found).toHaveLength(1);
      expect(found[0]?.runId).toBe('run_1');
      expect(found[0]?.agent).toBeNull();
      expect(found[0]?.outcome).toBe('error');
      expect(found[0]?.qualifiedModel).toBe('claude-agent/haiku#low');
      expect(found[0]?.canonicalResolved).toBe(1);

      // SQL lookup does not match a different resolved canonical model even with the same qualifiedModel
      expect(
        await Effect.runPromise(
          repo.findSettledVectors({
            modelName: NGRAM_MODEL_NAME,
            dims: NGRAM_DIMS,
            canonicalModel: 'anthropic/claude-haiku-4-5#low',
            qualifiedModel: 'claude-agent/haiku#low',
            canonicalResolved: 1,
            agent: null,
            limit: 10,
          }),
        ),
      ).toHaveLength(0);

      // SQL lookup DOES match when the query is unresolved (canonicalResolved = 0)
      expect(
        await Effect.runPromise(
          repo.findSettledVectors({
            modelName: NGRAM_MODEL_NAME,
            dims: NGRAM_DIMS,
            canonicalModel: 'claude-agent/haiku#low',
            qualifiedModel: 'claude-agent/haiku#low',
            canonicalResolved: 0,
            agent: null,
            limit: 10,
          }),
        ),
      ).toHaveLength(1);

      // checkEscalation fails open when SQLite history queries fail
      const brokenRepo: typeof repo = {
        ...repo,
        findSettledVectors: () => Effect.die(new Error('sqlite busy')),
        findModelOutcomes: () => Effect.die(new Error('sqlite busy')),
        findParentOutcomes: () => Effect.die(new Error('sqlite busy')),
      };
      const tracker = await Effect.runPromise(
        makeTelemetryTracker(brokenRepo, Date.now, { embedder: readyHandle }).pipe(Scope.provide(scope)),
      );
      expect(
        await Effect.runPromise(
          tracker.checkEscalation({
            chosenModel: 'claude-agent/haiku#low',
            parentCanonicalModel: 'claude-agent/opus#high',
            agent: undefined,
            prompt: 'debug race',
          }),
        ),
      ).toBeUndefined();

      // Synchronous embed() exception falls through to SQLite aggregates instead of failing routing
      for (let i = 1; i <= 5; i += 1) {
        await Effect.runPromise(
          repo.insertRun({
            id: `agg_fb_${i}`,
            createdAt: 10_000 + i,
            parentSession: 'ses_root',
            transport: 'native',
            agent: 'explore',
            parentModel: 'claude-agent/opus#high',
            chosenModel: 'claude-agent/haiku#low',
            canonicalModel: 'anthropic/claude-haiku-5-5#low',
            qualifiedModel: 'claude-agent/haiku#low',
            canonicalResolved: 1,
            costRatio: 0.05,
            chosenTier: 'lookup',
            decisionSource: 'parent',
            promptHash: hashPrompt(`agg fail ${i}`),
            promptPreview: `agg fail ${i}`,
            promptChars: 10,
          }),
        );
        await Effect.runPromise(
          repo.settleRun({
            id: `agg_fb_${i}`,
            childSession: null,
            status: 'error',
            durationMs: 100,
            childSteps: 1,
            toolErrors: 0,
            parentRetried: 0,
            outcome: 'error',
            inputTokens: null,
            outputTokens: null,
            reasoningTokens: null,
            cacheReadTokens: null,
            cacheWriteTokens: null,
            costUsd: null,
            ttftMs: null,
            finishReason: null,
            filesTouched: null,
          }),
        );
      }
      const throwingEmbedder: EmbedderHandle = {
        poll: Effect.succeed({
          modelName: 'broken',
          dims: 4,
          embed: () => {
            throw new Error('tokenizer boom');
          },
        }),
        await: Effect.succeed(undefined),
      };
      const fallbackTracker = await Effect.runPromise(
        makeTelemetryTracker(repo, Date.now, { embedder: throwingEmbedder }).pipe(Scope.provide(scope)),
      );
      const aggMatch = await Effect.runPromise(
        fallbackTracker.checkEscalation({
          chosenModel: 'anthropic/claude-haiku-5-5#low',
          qualifiedModel: 'claude-agent/haiku#low',
          canonicalResolved: true,
          costRatio: 0.05,
          agent: 'explore',
          prompt: 'boom prompt',
        }),
      );
      expect(aggMatch?.source).toBe('aggregate');
    } finally {
      await Effect.runPromise(Scope.close(scope, Exit.void));
    }
  });

  test('does not block scope close while model2vec download is still pending', async () => {
    const neverResolves = Effect.runSync(Deferred.make<Model2VecWeights>());
    const scope = Effect.runSync(Scope.make());
    const context = await Effect.runPromise(Layer.build(makeTelemetryLayer(':memory:')).pipe(Scope.provide(scope)));
    const repo = await Effect.runPromise(Effect.provide(makeTelemetryRepo, context));
    const embedder = await Effect.runPromise(
      createEmbedderHandle(
        { enabled: true, backend: 'model2vec', model: 'minishlab/potion-base-2M' },
        { loadModel2Vec: () => Deferred.await(neverResolves) },
      ).pipe(Scope.provide(scope)),
    );
    const tracker = await Effect.runPromise(
      makeTelemetryTracker(repo, Date.now, { embedder }).pipe(Scope.provide(scope)),
    );

    await Effect.runPromise(
      tracker.recordStart({
        id: 'call_pending',
        parentSession: 'ses_1',
        transport: 'native',
        agent: 'explore',
        parentModel: 'claude-agent/opus#high',
        chosenModel: 'claude-agent/opus#low',
        chosenTier: 'focused',
        decisionSource: 'parent',
        prompt: 'prompt while model downloading',
      }),
    );

    // Closing scope completes promptly without waiting for neverResolves
    await Effect.runPromise(Scope.close(scope, Exit.void));
  });

  test('persists Insert, Settle, and MarkRetried writes while model2vec download is still pending', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-nonblocking-'));
    const dbPath = join(dir, 'runs.db');
    const gate = Effect.runSync(Deferred.make<Model2VecWeights>());
    const scope = Effect.runSync(Scope.make());

    try {
      const context = await Effect.runPromise(Layer.build(makeTelemetryLayer(dbPath)).pipe(Scope.provide(scope)));
      const repo = await Effect.runPromise(Effect.provide(makeTelemetryRepo, context));
      const embedder = await Effect.runPromise(
        createEmbedderHandle(
          { enabled: true, backend: 'model2vec', model: 'minishlab/potion-base-2M' },
          { loadModel2Vec: () => Deferred.await(gate) },
        ).pipe(Scope.provide(scope)),
      );
      let now = 1000;
      const tracker = await Effect.runPromise(
        makeTelemetryTracker(repo, () => now, { embedder }).pipe(Scope.provide(scope)),
      );

      await Effect.runPromise(
        tracker.recordStart({
          id: 'run_pending_1',
          parentSession: 'ses_1',
          transport: 'native',
          agent: 'explore',
          parentModel: 'claude-agent/opus#high',
          chosenModel: 'claude-agent/opus#low',
          chosenTier: 'focused',
          decisionSource: 'parent',
          prompt: 'inspect auth middleware race condition',
        }),
      );
      now = 2000;
      await Effect.runPromise(
        tracker.recordEnd({ id: 'run_pending_1', status: 'completed', childSession: 'ses_child_1' }),
      );

      // Prompt overlap marks the first run as retried.
      now = 5000;
      await Effect.runPromise(
        tracker.recordStart({
          id: 'run_pending_2',
          parentSession: 'ses_1',
          transport: 'native',
          agent: 'explore',
          parentModel: 'claude-agent/opus#high',
          chosenModel: 'claude-agent/opus#high',
          chosenTier: 'parent',
          decisionSource: 'parent',
          prompt: 'inspect auth middleware race condition carefully',
        }),
      );

      // Run writes must persist before the model download completes.
      await waitUntil(() => {
        const rows = readRunRows(dbPath);
        return (
          rows.some((r) => r.id === 'run_pending_1' && r.outcome === 'retried') &&
          rows.some((r) => r.id === 'run_pending_2')
        );
      });
      expect(readVectorRows(dbPath)).toHaveLength(0);

      await Effect.runPromise(
        Deferred.succeed(gate, {
          tokenizer: buildTestTokenizer({ inspect: 0, auth: 1 }),
          embeddings: new Float32Array([1, 0, 0, 1]),
          vocabSize: 2,
          dims: 2,
        }),
      );
      await waitUntil(() => readVectorRows(dbPath).length === 2);
      await Effect.runPromise(Scope.close(scope, Exit.void));
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('escalates both evaluator and parent downgrades on native subagent and T3 delegate_task using vector history', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-vectors-'));
    const dbPath = join(dir, 'runs.db');
    const t3Tool = 't3-code_delegate_task';
    const routes = [
      {
        parent: { model: 'claude-agent/opus' },
        fast: [
          { model: 'claude-agent/haiku', variant: 'low' },
          { model: 'claude-agent/sonnet', variant: 'low' },
        ],
      },
    ];
    const haiku = { ...sonnet, id: 'haiku', modelID: 'haiku', name: 'Haiku 5.5' };
    const failingPrompt = 'diagnose intermittent deadlock in distributed worker queue lock';

    try {
      const fixture = await setupPlugin({
        models: [opus, sonnet, haiku],
        options: {
          telemetry: true,
          telemetryPath: dbPath,
          routes,
          vectors: { enabled: true, backend: 'ngram', model: 'ngram-256' },
        },
        evaluation: { kind: 'search', scope: 'single_file', reasoning: 'mechanical', edits: false, confidence: 0.95 },
      });

      // Seed 3 failed runs on haiku#low for agent 'explore' (meets Wilson minSamples=3)
      for (const callId of ['seed_1', 'seed_2', 'seed_3']) {
        expect(
          await fixture.run('subagent', subagentTask({ agent: 'explore', prompt: failingPrompt }), 'ses_root', callId),
        ).toEqual({
          agent: 'explore',
          prompt: failingPrompt,
          model: 'claude-agent/haiku#low',
        });
        await fixture.after({ id: callId, tool: 'subagent', sessionID: 'ses_root', status: 'error' });
      }
      await waitForSettledVectors(dbPath, ['seed_1', 'seed_2', 'seed_3'], 'error');

      // 1. Evaluator downgrade now escalates from haiku#low (rung 0) -> sonnet#low (rung 1)
      expect(
        await fixture.run(
          'subagent',
          subagentTask({ agent: 'explore', prompt: failingPrompt }),
          'ses_root',
          'esc_eval_rung',
        ),
      ).toEqual({
        agent: 'explore',
        prompt: failingPrompt,
        model: 'claude-agent/sonnet#low',
      });
      expect(fixture.logs.at(-1)).toBe('history_escalated');

      // 2. Parent-chosen downgrade on haiku#low also escalates -> sonnet#low
      expect(
        await fixture.run(
          'subagent',
          subagentTask({ agent: 'explore', prompt: failingPrompt, model: 'claude-agent/haiku#low' }),
          'ses_root',
          'esc_parent_rung',
        ),
      ).toEqual({
        agent: 'explore',
        prompt: failingPrompt,
        model: 'claude-agent/sonnet#low',
      });
      expect(fixture.logs.at(-1)).toBe('history_escalated');

      // 3. Different agent does NOT escalate
      expect(
        await fixture.run(
          'subagent',
          subagentTask({ agent: 'general', prompt: failingPrompt }),
          'ses_root',
          'diff_agent',
        ),
      ).toEqual({
        agent: 'general',
        prompt: failingPrompt,
        model: 'claude-agent/haiku#low',
      });
      expect(fixture.logs.at(-1)).toBe('cheap_task');

      // 4. Unrelated prompt with 3 ok vector neighbors trusts the vector signal and does NOT escalate
      const okPrompt = 'list markdown files in docs';
      for (const [index, callId] of ['ok_seed_1', 'ok_seed_2', 'ok_seed_3'].entries()) {
        const sessionID = `ses_ok_${index}`;
        expect(
          await fixture.run('subagent', subagentTask({ agent: 'explore', prompt: okPrompt }), sessionID, callId),
        ).toEqual({
          agent: 'explore',
          prompt: okPrompt,
          model: 'claude-agent/haiku#low',
        });
        await fixture.after({ id: callId, tool: 'subagent', sessionID, status: 'completed' });
      }
      await waitForSettledVectors(dbPath, ['ok_seed_1', 'ok_seed_2', 'ok_seed_3'], 'ok');
      expect(
        await fixture.run('subagent', subagentTask({ agent: 'explore', prompt: okPrompt }), 'ses_root', 'other'),
      ).toEqual({
        agent: 'explore',
        prompt: okPrompt,
        model: 'claude-agent/haiku#low',
      });

      // 5. Seed 3 failed runs on top rung (sonnet#low) so escalation steps all the way up to parent!
      for (const callId of ['seed_top_1', 'seed_top_2', 'seed_top_3']) {
        await fixture.run(
          'subagent',
          subagentTask({ agent: 'explore', prompt: failingPrompt, model: 'claude-agent/sonnet#low' }),
          'ses_root',
          callId,
        );
        await fixture.after({ id: callId, tool: 'subagent', sessionID: 'ses_root', status: 'error' });
      }
      await waitForSettledVectors(dbPath, ['seed_top_1', 'seed_top_2', 'seed_top_3'], 'error');

      // Parent-chosen top rung -> steps up to parent model
      expect(
        await fixture.run(
          'subagent',
          subagentTask({ agent: 'explore', prompt: failingPrompt, model: 'claude-agent/sonnet#low' }),
          'ses_root',
          'esc_parent_top',
        ),
      ).toEqual({
        agent: 'explore',
        prompt: failingPrompt,
        model: 'claude-agent/opus#high',
      });
      expect(fixture.logs.at(-1)).toBe('history_escalated');

      // Multi-rung utility step-up: T3 parent-chosen rung 0 (haiku) skips ALSO-failing rung 1 (sonnet) -> strips to parent!
      expect(
        await fixture.run(
          t3Tool,
          t3Task({
            role: 'explore',
            task: failingPrompt,
            target: { model: 'claude-agent/haiku', options: [{ id: 'variant', value: 'low' }] },
          }),
          'ses_root',
          'esc_t3_rung',
        ),
      ).toEqual({
        role: 'explore',
        task: failingPrompt,
      });
      expect(fixture.logs.at(-1)).toBe('history_escalated');

      // T3 parent-chosen top rung -> strips downgraded target so T3 inherits parent cleanly
      expect(
        await fixture.run(
          t3Tool,
          t3Task({
            role: 'explore',
            task: failingPrompt,
            target: { model: 'claude-agent/sonnet', options: [{ id: 'variant', value: 'low' }] },
          }),
          'ses_root',
          'esc_t3_parent',
        ),
      ).toEqual({
        role: 'explore',
        task: failingPrompt,
      });
      expect(fixture.logs.at(-1)).toBe('history_escalated');

      // T3 parent-chosen rung 0 on a separate role where sonnet is healthy -> steps up cleanly to sonnet!
      const t3OnlyPrompt = 'refactor single config parser helper cleanly';
      for (const callId of ['seed_t3_1', 'seed_t3_2', 'seed_t3_3']) {
        await fixture.run(
          t3Tool,
          t3Task({
            role: 'review',
            task: t3OnlyPrompt,
            target: { model: 'claude-agent/haiku', options: [{ id: 'variant', value: 'low' }] },
          }),
          'ses_root',
          callId,
        );
        await fixture.after({ id: callId, tool: t3Tool, sessionID: 'ses_root', status: 'error' });
      }
      await waitForSettledVectors(dbPath, ['seed_t3_1', 'seed_t3_2', 'seed_t3_3'], 'error');
      expect(
        await fixture.run(
          t3Tool,
          t3Task({
            role: 'review',
            task: t3OnlyPrompt,
            target: { model: 'claude-agent/haiku', options: [{ id: 'variant', value: 'low' }] },
          }),
          'ses_root',
          'esc_t3_step_sonnet',
        ),
      ).toEqual({
        role: 'review',
        task: t3OnlyPrompt,
        target: { model: 'claude-agent/sonnet', options: [{ id: 'variant', value: 'low' }] },
      });
      expect(fixture.logs.at(-1)).toBe('history_escalated');

      await fixture.close();

      // Verify vectors and escalated decision_source persisted in SQLite
      const vectors = readVectorRows(dbPath);
      expect(vectors.length).toBeGreaterThanOrEqual(8);
      expect(vectors.every((row) => row.model_name === NGRAM_MODEL_NAME && row.dims === NGRAM_DIMS)).toBe(true);

      const runs = readRunRows(dbPath);
      expect(runs.find((r) => r.id === 'esc_eval_rung')).toMatchObject({
        chosen_model: 'claude-agent/sonnet#low',
        chosen_tier: 'bounded',
        decision_source: 'escalated',
      });
      expect(runs.find((r) => r.id === 'esc_parent_top')).toMatchObject({
        chosen_model: 'claude-agent/opus#high',
        chosen_tier: 'parent',
        decision_source: 'escalated',
      });
      expect(runs.find((r) => r.id === 'esc_t3_parent')).toMatchObject({
        chosen_model: 'claude-agent/opus#high',
        chosen_tier: 'parent',
        decision_source: 'escalated',
      });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('handles evaluator top-rung escalation to parent, T3 inherited_variant skip on escalation, and deferred model2vec lifecycle', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-vectors-edge-'));
    const dbPath = join(dir, 'runs.db');
    const t3Tool = 't3-code_delegate_task';
    const prompt = 'trace flaky lock acquisition race in worker';

    try {
      // 1. Evaluator picks only rung (opus#low) -> after 2 errors, steps up to parent leaving input.model unset
      const singleRung = await setupPlugin({
        models: [opus],
        options: {
          telemetry: true,
          telemetryPath: dbPath,
          vectors: { enabled: true, backend: 'ngram', model: 'ngram-256' },
        },
      });

      for (const id of ['s1', 's2', 's3_seed']) {
        await singleRung.run('subagent', { agent: 'explore', prompt }, 'ses_root', id);
        await singleRung.after({ id, tool: 'subagent', sessionID: 'ses_root', status: 'error' });
      }
      await waitForSettledVectors(dbPath, ['s1', 's2', 's3_seed'], 'error');

      expect(await singleRung.run('subagent', { agent: 'explore', prompt }, 'ses_root', 's4')).toEqual({
        agent: 'explore',
        prompt,
      });
      expect(singleRung.logs.at(-1)).toBe('history_escalated');
      await singleRung.close();

      // 2. T3 escalation to a rung that triggers inherited_variant skip (same model as parent without variant)
      const t3SkipDb = join(dir, 't3-skip.db');
      const haiku = { ...sonnet, id: 'haiku', modelID: 'haiku', name: 'Haiku 5.5' };
      const t3Skip = await setupPlugin({
        models: [opus, haiku],
        options: {
          telemetry: true,
          telemetryPath: t3SkipDb,
          routes: [
            {
              parent: { model: 'claude-agent/opus' },
              fast: [{ model: 'claude-agent/haiku', variant: 'low' }, { model: 'claude-agent/opus' }],
            },
          ],
          vectors: { enabled: true, backend: 'ngram', model: 'ngram-256' },
        },
        evaluation: { kind: 'search', scope: 'single_file', reasoning: 'mechanical', edits: false, confidence: 0.95 },
      });

      for (const id of ['t1', 't2', 't3']) {
        await t3Skip.run(t3Tool, { role: 'explore', task: prompt }, 'ses_root', id);
        await t3Skip.after({ id, tool: t3Tool, sessionID: 'ses_root', status: 'error' });
      }
      await waitForSettledVectors(t3SkipDb, ['t1', 't2', 't3'], 'error');

      // Evaluator downgrade -> steps up to claude-agent/opus (no variant) -> T3 skips with inherited_variant
      expect(await t3Skip.run(t3Tool, { role: 'explore', task: prompt }, 'ses_root', 't3_eval_skip')).toEqual({
        role: 'explore',
        task: prompt,
      });
      expect(t3Skip.logs.at(-1)).toBe('inherited_variant');

      // Parent-chosen downgrade -> steps up to claude-agent/opus -> T3 strips downgraded target & logs inherited_variant
      expect(
        await t3Skip.run(
          t3Tool,
          t3Task({
            role: 'explore',
            task: prompt,
            target: { model: 'claude-agent/haiku', options: [{ id: 'variant', value: 'low' }] },
          }),
          'ses_root',
          't3_parent_skip',
        ),
      ).toEqual({
        role: 'explore',
        task: prompt,
      });
      expect(t3Skip.logs.at(-1)).toBe('inherited_variant');
      await t3Skip.close();

      // 3. Deferred model2vec: pending skips escalation non-blocking, then embeds asynchronously once ready; failures log embedder_load_failed
      const gate = Effect.runSync(Deferred.make<Model2VecWeights>());
      const pendingDb = join(dir, 'pending.db');
      const m2vFixture = await setupPlugin({
        models: [opus],
        options: {
          telemetry: true,
          telemetryPath: pendingDb,
          vectors: { enabled: true, backend: 'model2vec', model: 'minishlab/potion-base-2M' },
        },
        createEmbedder: (config, opts) =>
          createEmbedderHandle(config, {
            ...opts,
            loadModel2Vec: () => Deferred.await(gate),
          }),
      });

      // While pending: 0ms skip, normal routing works
      expect(
        await m2vFixture.run('subagent', subagentTask({ agent: 'explore', prompt: 'auth bug' }), 'ses_root', 'm1'),
      ).toEqual({
        agent: 'explore',
        prompt: 'auth bug',
        model: 'claude-agent/opus#low',
      });

      // Now finish loading model -> queued vector is embedded & persisted asynchronously
      await Effect.runPromise(
        Deferred.succeed(gate, {
          tokenizer: buildTestTokenizer({ auth: 0, bug: 1 }),
          embeddings: new Float32Array([1, 0, 0, 1]),
          vocabSize: 2,
          dims: 2,
        }),
      );
      await waitUntil(() => readVectorRows(pendingDb).length === 1);
      await m2vFixture.close();
      expect(readVectorRows(pendingDb)).toHaveLength(1);

      // Embedder load failure logs embedder_load_failed and fails open
      const failFixture = await setupPlugin({
        models: [opus],
        options: {
          telemetry: true,
          vectors: { enabled: true, backend: 'model2vec', model: 'minishlab/potion-base-2M' },
        },
        createEmbedder: (config, opts) =>
          createEmbedderHandle(config, {
            ...opts,
            loadModel2Vec: () => Effect.fail(model2VecError('download_failed', 'no internet')),
          }),
      });
      await waitUntil(() => failFixture.logs.includes('embedder_load_failed'));
      expect(failFixture.logs).toContain('embedder_load_failed');
      expect(await failFixture.run('subagent', subagentTask({ agent: 'explore', prompt: 'list files' }))).toEqual({
        agent: 'explore',
        prompt: 'list files',
        model: 'claude-agent/opus#low',
      });
      await failFixture.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('shares vector escalation history across OpenRouter, OpenAI, and Claude Agent via canonical model normalization', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'subagent-router-cross-provider-'));
    const dbPath = join(dir, 'shared.db');
    const prompt = 'debug race condition in concurrent cache invalidation worker';
    const metadata = {
      providers: {},
      models: {
        'openai/gpt-6-luna': { id: 'openai/gpt-6-luna', name: 'GPT-6 Luna', description: 'GPT-6 Luna' },
        'anthropic/claude-haiku-4-5': {
          id: 'anthropic/claude-haiku-4-5',
          name: 'Claude Haiku 4.5 (latest)',
          description: 'Claude Haiku 4.5',
        },
        'anthropic/claude-haiku-4-5-20251001': {
          id: 'anthropic/claude-haiku-4-5-20251001',
          name: 'Claude Haiku 4.5',
          description: 'Claude Haiku 4.5',
        },
      },
    };

    try {
      // 1. OpenRouter OpenAI failures -> escalate official OpenAI session on the same model
      const openRouterOpenAI = await setupPlugin({
        caller: { model: { providerID: 'openrouter', id: 'openai/gpt-6.1-sol', variant: 'high' } },
        models: [
          { ...opus, providerID: 'openrouter', id: 'openai/gpt-6.1-sol', modelID: 'openai/gpt-6.1-sol' },
          { ...sonnet, providerID: 'openrouter', id: 'openai/gpt-6-luna', modelID: 'openai/gpt-6-luna' },
        ],
        loadMetadata: () => Effect.succeed(metadata),
        options: {
          telemetry: true,
          telemetryPath: dbPath,
          routes: [
            {
              parent: { model: 'openrouter/openai/gpt-6.1-sol' },
              fast: { model: 'openrouter/openai/gpt-6-luna', variant: 'low' },
            },
          ],
          vectors: { enabled: true, backend: 'ngram', model: 'ngram-256' },
        },
      });
      for (const id of ['or_oai_1', 'or_oai_2', 'or_oai_3']) {
        expect(
          await openRouterOpenAI.run('subagent', subagentTask({ agent: 'explore', prompt }), 'ses_or', id),
        ).toEqual({
          agent: 'explore',
          prompt,
          model: 'openrouter/openai/gpt-6-luna#low',
        });
        await openRouterOpenAI.after({ id, tool: 'subagent', sessionID: 'ses_or', status: 'error' });
      }
      await openRouterOpenAI.close();

      const officialOpenAI = await setupPlugin({
        caller: { model: { providerID: 'openai', id: 'gpt-6.1-sol', variant: 'high' } },
        models: [
          { ...opus, providerID: 'openai', id: 'gpt-6.1-sol', modelID: 'gpt-6.1-sol' },
          { ...sonnet, providerID: 'openai', id: 'gpt-6-luna', modelID: 'gpt-6-luna' },
        ],
        loadMetadata: () => Effect.succeed(metadata),
        options: {
          telemetry: true,
          telemetryPath: dbPath,
          routes: [
            {
              parent: { model: 'openai/gpt-6.1-sol' },
              fast: [
                { model: 'openai/gpt-6-luna', variant: 'low' },
                { model: 'openai/gpt-6.1-sol', variant: 'low' },
              ],
            },
          ],
          vectors: { enabled: true, backend: 'ngram', model: 'ngram-256' },
        },
      });
      expect(
        await officialOpenAI.run('subagent', subagentTask({ agent: 'explore', prompt }), 'ses_oai', 'oai_escalated'),
      ).toEqual({
        agent: 'explore',
        prompt,
        model: 'openai/gpt-6.1-sol#low',
      });
      expect(officialOpenAI.logs.at(-1)).toBe('history_escalated');
      await officialOpenAI.close();

      // 2. Claude Agent Haiku failures -> escalate OpenRouter Anthropic Haiku session
      const claudeHaiku = { ...sonnet, providerID: 'claude-agent', id: 'haiku', modelID: 'haiku', name: 'Haiku 4.5' };
      const claudeSession = await setupPlugin({
        models: [opus, claudeHaiku],
        loadMetadata: () => Effect.succeed(metadata),
        options: {
          telemetry: true,
          telemetryPath: dbPath,
          routes: [
            {
              parent: { model: 'claude-agent/opus' },
              fast: { model: 'claude-agent/haiku', variant: 'low' },
            },
          ],
          vectors: { enabled: true, backend: 'ngram', model: 'ngram-256' },
        },
      });
      for (const id of ['ca_1', 'ca_2', 'ca_3']) {
        expect(await claudeSession.run('subagent', subagentTask({ agent: 'explore', prompt }), 'ses_ca', id)).toEqual({
          agent: 'explore',
          prompt,
          model: 'claude-agent/haiku#low',
        });
        await claudeSession.after({ id, tool: 'subagent', sessionID: 'ses_ca', status: 'error' });
      }
      await claudeSession.close();

      const openRouterClaude = await setupPlugin({
        caller: { model: { providerID: 'openrouter', id: 'anthropic/claude-opus-5.5', variant: 'high' } },
        models: [
          { ...opus, providerID: 'openrouter', id: 'anthropic/claude-opus-5.5', modelID: 'anthropic/claude-opus-5.5' },
          {
            ...sonnet,
            providerID: 'openrouter',
            id: 'anthropic/claude-haiku-4.5',
            modelID: 'anthropic/claude-haiku-4.5',
          },
        ],
        loadMetadata: () => Effect.succeed(metadata),
        options: {
          telemetry: true,
          telemetryPath: dbPath,
          routes: [
            {
              parent: { model: 'openrouter/anthropic/claude-opus-5.5' },
              fast: [
                { model: 'openrouter/anthropic/claude-haiku-4.5', variant: 'low' },
                { model: 'openrouter/anthropic/claude-opus-5.5', variant: 'low' },
              ],
            },
          ],
          vectors: { enabled: true, backend: 'ngram', model: 'ngram-256' },
        },
      });
      expect(
        await openRouterClaude.run(
          'subagent',
          subagentTask({ agent: 'explore', prompt }),
          'ses_or_ca',
          'or_ca_escalated',
        ),
      ).toEqual({
        agent: 'explore',
        prompt,
        model: 'openrouter/anthropic/claude-opus-5.5#low',
      });
      expect(openRouterClaude.logs.at(-1)).toBe('history_escalated');
      await openRouterClaude.close();

      // 3. Losing metadata must not orphan the same route's history.
      const claudeNoMeta = await setupPlugin({
        models: [opus, claudeHaiku],
        metadataFails: true,
        options: {
          telemetry: true,
          telemetryPath: dbPath,
          routes: [
            {
              parent: { model: 'claude-agent/opus' },
              fast: [
                { model: 'claude-agent/haiku', variant: 'low' },
                { model: 'claude-agent/opus', variant: 'low' },
              ],
            },
          ],
          vectors: { enabled: true, backend: 'ngram', model: 'ngram-256' },
        },
      });
      expect(
        await claudeNoMeta.run(
          'subagent',
          subagentTask({ agent: 'explore', prompt }),
          'ses_ca_nometa',
          'ca_nometa_esc',
        ),
      ).toEqual({
        agent: 'explore',
        prompt,
        model: 'claude-agent/opus#low',
      });
      expect(claudeNoMeta.logs.at(-1)).toBe('history_escalated');
      await claudeNoMeta.close();

      // 4. Same alias resolved to a DIFFERENT canonical model (Haiku 5.5 vs Haiku 4.5) does NOT escalate
      const claudeHaiku55 = { ...sonnet, providerID: 'claude-agent', id: 'haiku', modelID: 'haiku', name: 'Haiku 5.5' };
      const upgradedMetadata = {
        providers: {},
        models: {
          ...metadata.models,
          'anthropic/claude-haiku-5-5': {
            id: 'anthropic/claude-haiku-5-5',
            name: 'Claude Haiku 5.5',
            description: 'Claude Haiku 5.5',
          },
        },
      };
      const claudeUpgraded = await setupPlugin({
        models: [opus, claudeHaiku55],
        loadMetadata: () => Effect.succeed(upgradedMetadata),
        options: {
          telemetry: true,
          telemetryPath: dbPath,
          routes: [
            {
              parent: { model: 'claude-agent/opus' },
              fast: [
                { model: 'claude-agent/haiku', variant: 'low' },
                { model: 'claude-agent/opus', variant: 'low' },
              ],
            },
          ],
          vectors: { enabled: true, backend: 'ngram', model: 'ngram-256' },
        },
      });
      expect(
        await claudeUpgraded.run('subagent', subagentTask({ agent: 'explore', prompt }), 'ses_ca_55', 'ca_55_no_esc'),
      ).toEqual({
        agent: 'explore',
        prompt,
        model: 'claude-agent/haiku#low',
      });
      expect(claudeUpgraded.logs.at(-1)).toBe('cheap_task');
      await claudeUpgraded.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

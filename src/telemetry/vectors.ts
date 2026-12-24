import { regex } from 'arkregex';
import { Cause, Data, Deferred, Effect, Exit, Function as Fn, Iterable, Match, Option } from 'effect';
import type { Scope } from 'effect';
import { meanBy, orderBy } from 'es-toolkit';

import { compact } from '../compact';
import type { OperationTimeoutError } from '../errors';
import type { LadderRung, ModelRef } from '../routing/types';
import type { VectorsConfig } from '../runtime';
import type { Outcome, SettledVectorRow } from './db';
import { embedModel2Vec, loadModel2Vec } from './model2vec';
import type { LoadModel2VecOptions, Model2VecError, Model2VecWeights } from './model2vec';

export const NGRAM_DIMS = 256;
export const NGRAM_MODEL_NAME = 'ngram-256';
const EMBED_TEXT_LIMIT = 2000;
const TOKEN_PATTERN = regex.as<string, { flags: 'g' }>(String.raw`[a-z0-9_]+`, 'g');
const CONFIRMED_FAILURE_OUTCOMES: ReadonlySet<Outcome> = new Set(['thrash', 'error', 'interrupted']);

export function encodeVector(vec: Float32Array): Uint8Array {
  return new Uint8Array(vec.buffer, vec.byteOffset, vec.byteLength);
}

export function decodeVector(blob: Uint8Array): Float32Array {
  const copy = new Uint8Array(blob);
  return new Float32Array(copy.buffer, copy.byteOffset, Math.floor(copy.byteLength / Float32Array.BYTES_PER_ELEMENT));
}

export function dotProduct(a: Float32Array, b: Float32Array): number {
  const len = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < len; i += 1) {
    sum += (a[i] ?? 0) * (b[i] ?? 0);
  }
  return sum;
}

export function formatEmbeddingText(prompt: string): string {
  return prompt.slice(0, EMBED_TEXT_LIMIT);
}

/** Zero-download offline fallback embedder: L2-normalized 256-dim hashed token + character trigram TF vector. */
export function embedNgram(text: string): Float32Array {
  const vec = new Float32Array(NGRAM_DIMS);
  const tokens = text.toLowerCase().match(TOKEN_PATTERN) ?? [];

  for (const token of tokens) {
    const tokenBucket = Bun.hash.murmur32v3(`t:${token}`) % NGRAM_DIMS;
    vec[tokenBucket] = (vec[tokenBucket] ?? 0) + 1;

    if (token.length >= 3) {
      const padded = `^${token}$`;
      for (let i = 0; i <= padded.length - 3; i += 1) {
        const trigramBucket = Bun.hash.murmur32v3(padded.slice(i, i + 3)) % NGRAM_DIMS;
        vec[trigramBucket] = (vec[trigramBucket] ?? 0) + 0.5;
      }
    }
  }

  const norm = Math.sqrt(dotProduct(vec, vec));
  if (norm > 0) {
    for (let i = 0; i < NGRAM_DIMS; i += 1) {
      vec[i] = (vec[i] ?? 0) / norm;
    }
  }
  return vec;
}

export const ngramEmbedder: Embedder = {
  modelName: NGRAM_MODEL_NAME,
  dims: NGRAM_DIMS,
  embed: embedNgram,
};

export type Embedder = {
  readonly modelName: string;
  readonly dims: number;
  readonly embed: (text: string) => Float32Array;
};

export type EmbedderError = Model2VecError | OperationTimeoutError;

export type EmbedderHandle = {
  /** Non-blocking poll: returns the embedder immediately if ready, or undefined while loading / on failure. */
  readonly poll: Effect.Effect<Embedder | undefined>;
  /** Waits for initialization to finish, returning undefined if loading failed or was interrupted. */
  readonly await: Effect.Effect<Embedder | undefined>;
};

export type CreateEmbedderOptions = {
  readonly loadModel2Vec?: (options: LoadModel2VecOptions) => Effect.Effect<Model2VecWeights, EmbedderError>;
  readonly cacheRoot?: string;
  readonly timeoutMs?: number;
  readonly onError?: (cause: Cause.Cause<EmbedderError>) => Effect.Effect<void>;
};

function handleFromDeferred(deferred: Deferred.Deferred<Embedder, EmbedderError>): EmbedderHandle {
  return {
    poll: Deferred.poll(deferred).pipe(
      Effect.flatMap(
        Option.match({
          onNone: () => Effect.succeed(undefined),
          onSome: (result) => result.pipe(Effect.orElseSucceed(Fn.constUndefined)),
        }),
      ),
    ),
    await: Deferred.await(deferred).pipe(Effect.orElseSucceed(Fn.constUndefined)),
  };
}

export function createEmbedderHandle(
  config: VectorsConfig,
  options: CreateEmbedderOptions = {},
): Effect.Effect<EmbedderHandle, never, Scope.Scope> {
  return Match.value(config.backend).pipe(
    Match.when('ngram', () => {
      const ready = Effect.succeed(ngramEmbedder);
      return Effect.succeed({ poll: ready, await: ready });
    }),
    Match.when('model2vec', () =>
      Effect.gen(function* () {
        const deferred = yield* Deferred.make<Embedder, EmbedderError>();
        const loader = options.loadModel2Vec ?? loadModel2Vec;
        const onError = options.onError ?? (() => Effect.void);

        const load = loader(
          compact({
            model: config.model,
            cacheRoot: options.cacheRoot,
            timeoutMs: options.timeoutMs,
            onCacheError: (error: Model2VecError) => onError(Cause.fail(error)),
          }),
        ).pipe(
          Effect.map((weights): Embedder => ({
            modelName: config.model,
            dims: weights.dims,
            embed: (text) => embedModel2Vec(weights, text),
          })),
          Effect.onExit((exit) =>
            Deferred.done(deferred, exit).pipe(
              Effect.andThen(Exit.match(exit, { onFailure: onError, onSuccess: () => Effect.void })),
            ),
          ),
          Effect.ignoreCause,
        );

        yield* Effect.forkScoped(load);
        return handleFromDeferred(deferred);
      }),
    ),
    Match.exhaustive,
  );
}

export type NeighborOutcome = {
  readonly runId: string;
  readonly agent: string | null;
  readonly chosenModel: string;
  readonly qualifiedModel?: string | undefined;
  readonly canonicalResolved?: boolean | undefined;
  readonly outcome: Outcome;
  readonly similarity: number;
};

export type EscalationConfig = {
  readonly minSimilarity: number;
  readonly minSamples: number;
  readonly maxFailureRate: number;
  readonly maxCandidates: number;
};

export const DEFAULT_ESCALATION_CONFIG: EscalationConfig = {
  minSimilarity: 0.85,
  minSamples: 2,
  maxFailureRate: 0.5,
  maxCandidates: 1000,
};

export type EscalationAnalysis = {
  readonly escalate: boolean;
  readonly matches: ReadonlyArray<NeighborOutcome>;
  readonly failureRate: number;
};

export function rankNeighbors(
  query: Float32Array,
  rows: ReadonlyArray<SettledVectorRow>,
  minSimilarity: number,
): ReadonlyArray<NeighborOutcome> {
  const matched: Array<NeighborOutcome> = [];
  for (const row of rows) {
    const candidate = decodeVector(row.vec);
    const similarity = dotProduct(query, candidate);
    if (similarity >= minSimilarity) {
      matched.push({
        runId: row.runId,
        agent: row.agent,
        chosenModel: row.chosenModel,
        qualifiedModel: row.qualifiedModel,
        canonicalResolved: row.canonicalResolved !== 0,
        outcome: row.outcome,
        similarity,
      });
    }
  }
  return orderBy(matched, ['similarity'], ['desc']);
}

export function analyzeEscalation(
  chosenModel: string,
  agent: string | undefined,
  neighbors: ReadonlyArray<NeighborOutcome>,
  config: Pick<EscalationConfig, 'minSimilarity' | 'minSamples' | 'maxFailureRate'> = DEFAULT_ESCALATION_CONFIG,
  qualifiedModel?: string,
  canonicalResolved = false,
): EscalationAnalysis {
  const expectedAgent = agent ?? null;
  const relevant = neighbors.filter(
    (neighbor) =>
      (neighbor.chosenModel === chosenModel ||
        (qualifiedModel !== undefined &&
          neighbor.qualifiedModel === qualifiedModel &&
          (!neighbor.canonicalResolved || !canonicalResolved))) &&
      neighbor.agent === expectedAgent &&
      neighbor.similarity >= config.minSimilarity,
  );

  if (relevant.length < config.minSamples) {
    return { escalate: false, matches: relevant, failureRate: 0 };
  }

  const failureRate = meanBy(relevant, (neighbor) => (CONFIRMED_FAILURE_OUTCOMES.has(neighbor.outcome) ? 1 : 0));
  return {
    escalate: failureRate >= config.maxFailureRate,
    matches: relevant,
    failureRate,
  };
}

export function shouldEscalate(
  chosenModel: string,
  agent: string | undefined,
  neighbors: ReadonlyArray<NeighborOutcome>,
  config: Pick<EscalationConfig, 'minSimilarity' | 'minSamples' | 'maxFailureRate'> = DEFAULT_ESCALATION_CONFIG,
  qualifiedModel?: string,
  canonicalResolved = false,
): boolean {
  return analyzeEscalation(chosenModel, agent, neighbors, config, qualifiedModel, canonicalResolved).escalate;
}

export type EscalatedTarget = Data.TaggedEnum<{
  readonly Rung: { readonly rung: LadderRung; readonly index: number };
  readonly Parent: { readonly ref: ModelRef };
}>;

export const EscalatedTarget = Data.taggedEnum<EscalatedTarget>();

export function stepUpTarget(
  parent: ModelRef,
  ladder: ReadonlyArray<LadderRung>,
  chosenIndex: number,
  isEligible: (rung: LadderRung) => boolean = () => true,
): EscalatedTarget {
  return Iterable.findFirst(
    ladder.entries(),
    ([index, rung]) => index > chosenIndex && (rung.costRatio === undefined || rung.costRatio <= 1) && isEligible(rung),
  ).pipe(
    Option.match({
      onNone: () => EscalatedTarget.Parent({ ref: parent }),
      onSome: ([index, rung]) => EscalatedTarget.Rung({ rung, index }),
    }),
  );
}

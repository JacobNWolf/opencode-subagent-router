import { posix } from 'node:path';

import { regex } from 'arkregex';
import { Data, Deferred, Effect, Fiber, Iterable, Layer, Match, Option, Queue, Ref, Stream } from 'effect';
import type { Cause, Scope } from 'effect';
import { partition, uniq } from 'es-toolkit';

import { compact } from '../compact';
import { telemetryLayer, telemetryRepo } from './db';
import type {
  ChosenTier,
  DecisionSource,
  FinishReason,
  Outcome,
  RoutingRunInsert,
  RoutingRunSettle,
  RunStatus,
  TelemetryRepo,
} from './db';
import { effectiveCostRatio, estimateParentBaseline, evaluateCandidateUtility, summarizeOutcomes } from './utility';
import {
  analyzeEscalation,
  DEFAULT_ESCALATION_CONFIG,
  encodeVector,
  formatEmbeddingText,
  rankNeighbors,
} from './vectors';
import type { EmbedderHandle, EscalationConfig } from './vectors';

const RETRY_WINDOW_MS = 120_000;
const WRITE_QUEUE_CAPACITY = 256;
const PROMPT_PREVIEW_LIMIT = 200;
const LOOP_FILE_EDIT_THRESHOLD = 4;
const BOUNDED_THRASH_STEPS = 20;
const LOOKUP_THRASH_STEPS = 12;
const WORD_SPLIT = regex.as<string>(String.raw`[^a-z0-9]+`);

const TIER_LEVEL: Record<ChosenTier, number> = {
  lookup: 0,
  bounded: 1,
  focused: 2,
  parent: 3,
};

const INTERRUPT_REASONS = ['user', 'shutdown', 'superseded', 'inactivity'] as const;
export type InterruptReason = (typeof INTERRUPT_REASONS)[number];

// Unknown host reasons must not turn a change of mind into a model failure.
export const toInterruptReason = (reason: string | undefined): InterruptReason =>
  INTERRUPT_REASONS.find((known) => known === reason) ?? 'user';

export type StepTokens = {
  readonly input: number;
  readonly output: number;
  readonly reasoning: number;
  readonly cacheRead: number;
  readonly cacheWrite: number;
};

export type ChildExecutionTerminal = Data.TaggedEnum<{
  readonly Succeeded: { readonly endedAt: number };
  readonly Failed: {
    readonly endedAt: number;
    readonly transient?: boolean | undefined;
    readonly retryAfterMs?: number | undefined;
  };
  readonly Interrupted: { readonly reason: InterruptReason; readonly endedAt: number };
}>;

export const ChildExecutionTerminal = Data.taggedEnum<ChildExecutionTerminal>();

export type ChildSessionCounters = {
  readonly childSteps: number;
  readonly toolErrors: number;
  readonly terminal: ChildExecutionTerminal | undefined;
  /** Parent session for speculatively tracked counters; cleared once bound to a run. */
  readonly speculativeParent?: string | undefined;
  readonly hasTokenUsage: boolean;
  readonly hasCost: boolean;
  readonly inputTokens: number;
  readonly outputTokens: number;
  readonly reasoningTokens: number;
  readonly cacheReadTokens: number;
  readonly cacheWriteTokens: number;
  readonly costUsd: number;
  readonly firstStepStartedAt: number | undefined;
  readonly firstStepId: string | undefined;
  readonly firstStepClosed: boolean;
  readonly ttftMs: number | undefined;
  readonly finishReason: FinishReason | undefined;
  readonly filesTouched: ReadonlyArray<string>;
  readonly fileEdits: ReadonlyMap<string, ReadonlyArray<number>>;
};

export const emptyChildCounters: ChildSessionCounters = {
  childSteps: 0,
  toolErrors: 0,
  terminal: undefined,
  hasTokenUsage: false,
  hasCost: false,
  inputTokens: 0,
  outputTokens: 0,
  reasoningTokens: 0,
  cacheReadTokens: 0,
  cacheWriteTokens: 0,
  costUsd: 0,
  firstStepStartedAt: undefined,
  firstStepId: undefined,
  firstStepClosed: false,
  ttftMs: undefined,
  finishReason: undefined,
  filesTouched: [],
  fileEdits: new Map(),
};

function normalizeFilePath(file: string): string | undefined {
  const trimmed = file.trim().replaceAll('\\', '/');
  if (trimmed.length === 0) {
    return undefined;
  }
  const normalized = posix.normalize(trimmed);
  return normalized === '.' ? undefined : normalized;
}

function normalizeStepFiles(files: ReadonlyArray<string> | undefined): ReadonlyArray<string> {
  if (!files || files.length === 0) {
    return [];
  }
  return uniq(
    files.flatMap((file) => {
      const normalized = normalizeFilePath(file);
      return normalized ? [normalized] : [];
    }),
  );
}

type RunBase = {
  readonly id: string;
  readonly parentSession: string;
  readonly agent: string | undefined;
  readonly chosenModel: string;
  readonly chosenTier: ChosenTier;
  readonly promptTokens: ReadonlySet<string>;
  readonly startedAt: number;
};

export type RunState =
  | (RunBase & { readonly phase: 'pending' })
  | (RunBase & { readonly phase: 'running' | 'async'; readonly childSession: string });

export type RecentSettled = {
  readonly id: string;
  readonly parentSession: string;
  readonly agent: string | undefined;
  readonly chosenTier: ChosenTier;
  readonly outcome: Outcome;
  readonly filesTouched: ReadonlyArray<string>;
  readonly promptTokens: ReadonlySet<string>;
  readonly settledAt: number;
};

export type RecentFileEdit = {
  readonly parentSession: string;
  /** Undefined for parent-session edits (strictly higher than any downgraded subagent). */
  readonly tierLevel: number | undefined;
  readonly file: string;
  readonly editedAt: number;
};

export type TrackerStore = {
  readonly active: ReadonlyMap<string, RunState>;
  readonly childCounters: ReadonlyMap<string, ChildSessionCounters>;
  readonly recent: ReadonlyArray<RecentSettled>;
  readonly recentEdits: ReadonlyArray<RecentFileEdit>;
};

export const emptyTrackerStore: TrackerStore = {
  active: new Map(),
  childCounters: new Map(),
  recent: [],
  recentEdits: [],
};

export type ChildSessionEvent =
  | {
      readonly type: 'session.step.started';
      readonly childSession: string;
      readonly stepId?: string | undefined;
      readonly startedAt?: number | undefined;
    }
  | {
      readonly type: 'session.step.first-token';
      readonly childSession: string;
      readonly stepId?: string | undefined;
      readonly at?: number | undefined;
    }
  | {
      readonly type: 'session.step.ended';
      readonly childSession: string;
      readonly stepId?: string | undefined;
      readonly at?: number | undefined;
      readonly tokens?: StepTokens | undefined;
      readonly costUsd?: number | undefined;
      readonly finish?: FinishReason | undefined;
      readonly files?: ReadonlyArray<string> | undefined;
    }
  | { readonly type: 'session.tool.failed'; readonly childSession: string }
  | { readonly type: 'session.execution.succeeded'; readonly childSession: string; readonly at?: number | undefined }
  | {
      readonly type: 'session.execution.failed';
      readonly childSession: string;
      readonly at?: number | undefined;
      readonly transient?: boolean | undefined;
      readonly retryAfterMs?: number | undefined;
    }
  | {
      readonly type: 'session.execution.interrupted';
      readonly childSession: string;
      readonly at?: number | undefined;
      readonly reason: InterruptReason;
    };

function isNonNegativeFinite(value: number | undefined): value is number {
  return value !== undefined && Number.isFinite(value) && value >= 0;
}

function isValidStepTokens(tokens: StepTokens | undefined): tokens is StepTokens {
  return (
    tokens !== undefined &&
    isNonNegativeFinite(tokens.input) &&
    isNonNegativeFinite(tokens.output) &&
    isNonNegativeFinite(tokens.reasoning) &&
    isNonNegativeFinite(tokens.cacheRead) &&
    isNonNegativeFinite(tokens.cacheWrite)
  );
}

export const applyChildEvent = (
  counters: ChildSessionCounters,
  event: ChildSessionEvent,
  now = 0,
): ChildSessionCounters => {
  // Freeze counters on the first terminal event so trailing steps or duplicate terminals cannot rewrite the outcome.
  if (counters.terminal !== undefined) {
    return counters;
  }

  return Match.value(event).pipe(
    Match.discriminatorsExhaustive('type')({
      'session.step.started': ({ stepId, startedAt }) => {
        if (counters.firstStepStartedAt === undefined) {
          return counters.childSteps === 0 && !counters.firstStepClosed
            ? { ...counters, firstStepStartedAt: startedAt ?? now, firstStepId: stepId }
            : counters;
        }
        if (
          !counters.firstStepClosed &&
          counters.firstStepId !== undefined &&
          stepId !== undefined &&
          stepId !== counters.firstStepId
        ) {
          return { ...counters, firstStepClosed: true };
        }
        return counters;
      },
      'session.step.first-token': ({ stepId, at }) => {
        if (
          counters.ttftMs !== undefined ||
          counters.firstStepStartedAt === undefined ||
          counters.firstStepClosed ||
          (counters.firstStepId !== undefined && stepId !== undefined && stepId !== counters.firstStepId)
        ) {
          return counters;
        }
        return { ...counters, ttftMs: Math.max(0, Math.round((at ?? now) - counters.firstStepStartedAt)) };
      },
      'session.step.ended': ({ at, tokens, costUsd, finish, files }) => {
        const validTokens = isValidStepTokens(tokens) ? tokens : undefined;
        const validCost = isNonNegativeFinite(costUsd) ? costUsd : undefined;
        const stepFiles = normalizeStepFiles(files);
        const editedAt = at ?? now;
        let nextFileEdits = counters.fileEdits;
        if (stepFiles.length > 0) {
          const updated = new Map(counters.fileEdits);
          for (const file of stepFiles) {
            updated.set(file, [...(updated.get(file) ?? []), editedAt]);
          }
          nextFileEdits = updated;
        }
        return {
          ...counters,
          childSteps: counters.childSteps + 1,
          firstStepClosed: true,
          hasTokenUsage: counters.hasTokenUsage || validTokens !== undefined,
          hasCost: counters.hasCost || validCost !== undefined,
          inputTokens: counters.inputTokens + (validTokens?.input ?? 0),
          outputTokens: counters.outputTokens + (validTokens?.output ?? 0),
          reasoningTokens: counters.reasoningTokens + (validTokens?.reasoning ?? 0),
          cacheReadTokens: counters.cacheReadTokens + (validTokens?.cacheRead ?? 0),
          cacheWriteTokens: counters.cacheWriteTokens + (validTokens?.cacheWrite ?? 0),
          costUsd: counters.costUsd + (validCost ?? 0),
          finishReason: finish ?? counters.finishReason,
          filesTouched: stepFiles.length > 0 ? [...nextFileEdits.keys()] : counters.filesTouched,
          fileEdits: nextFileEdits,
        };
      },
      'session.tool.failed': () => ({ ...counters, toolErrors: counters.toolErrors + 1 }),
      'session.execution.succeeded': ({ at }) => ({
        ...counters,
        terminal: ChildExecutionTerminal.Succeeded({ endedAt: at ?? now }),
      }),
      'session.execution.failed': ({ at, transient, retryAfterMs }) => ({
        ...counters,
        terminal: ChildExecutionTerminal.Failed(compact({ endedAt: at ?? now, transient, retryAfterMs })),
      }),
      'session.execution.interrupted': ({ at, reason }) => ({
        ...counters,
        terminal: ChildExecutionTerminal.Interrupted({ reason, endedAt: at ?? now }),
      }),
    }),
  );
};

// Keep outcome directly derivable from persisted run fields (status, final finish_reason, child_steps, tool_errors).
export const classifyOutcome = Match.type<{
  readonly status: RunStatus;
  readonly transientError?: boolean | undefined;
  readonly interruptReason?: InterruptReason | undefined;
  readonly finishReason?: FinishReason | undefined;
  readonly chosenTier: ChosenTier;
  readonly childSteps: number;
  readonly toolErrors: number;
  readonly maxFileEdits?: number | undefined;
  readonly parentRetried: boolean;
}>().pipe(
  Match.withReturnType<Outcome>(),
  Match.when({ status: 'error', transientError: true }, () => 'provider_error'),
  Match.when({ status: 'error' }, () => 'error'),
  Match.when({ status: 'interrupted', interruptReason: Match.is('shutdown', 'superseded') }, () => 'cancelled'),
  Match.when({ status: 'interrupted', interruptReason: 'inactivity' }, () => 'interrupted'),
  Match.when(
    (run) =>
      run.toolErrors >= 3 ||
      (run.chosenTier === 'lookup' && run.childSteps >= LOOKUP_THRASH_STEPS) ||
      (run.chosenTier === 'bounded' && run.childSteps >= BOUNDED_THRASH_STEPS) ||
      (run.maxFileEdits ?? 0) >= LOOP_FILE_EDIT_THRESHOLD ||
      run.finishReason === 'length',
    () => 'thrash',
  ),
  Match.when({ status: 'interrupted' }, () => 'abandoned'),
  Match.when({ parentRetried: true }, () => 'retried'),
  Match.orElse(() => 'ok'),
);

export type SettledRunNotice = {
  readonly chosenModel: string;
  readonly outcome: Outcome;
  readonly confirmedSuccess: boolean;
  readonly settledAt: number;
  readonly retryAfterMs?: number | undefined;
};

export type TelemetryWrite = Data.TaggedEnum<{
  readonly Insert: { readonly run: RoutingRunInsert };
  readonly Settle: {
    readonly settled: RoutingRunSettle;
    readonly notice?: SettledRunNotice | undefined;
  };
  readonly MarkRetried: { readonly id: string; readonly updatedAt?: number | undefined };
  readonly MarkRework: { readonly id: string; readonly updatedAt?: number | undefined };
  readonly SaveVector: {
    readonly runId: string;
    readonly canonicalModel: string;
    readonly qualifiedModel: string;
    readonly canonicalResolved: boolean;
    readonly embeddingText: string;
  };
}>;

export const TelemetryWrite = Data.taggedEnum<TelemetryWrite>();

type PendingVector = {
  readonly runId: string;
  readonly canonicalModel: string;
  readonly qualifiedModel: string;
  readonly canonicalResolved: boolean;
  readonly embeddingText: string;
};

type RunWriteJob = {
  readonly write: TelemetryWrite;
  readonly vector?: PendingVector;
};

type WriteRuntime = {
  readonly embedder?: EmbedderHandle;
  readonly closing?: Deferred.Deferred<void>;
};

export const executeTelemetryWrite = (repo: TelemetryRepo, write: TelemetryWrite, runtime: WriteRuntime = {}) =>
  Match.value(write).pipe(
    Match.tagsExhaustive({
      Insert: ({ run }) => repo.insertRun(run),
      Settle: ({ settled }) => repo.settleRun(settled),
      MarkRetried: ({ id, updatedAt }) => repo.markRetried(compact({ id, updatedAt })),
      MarkRework: ({ id, updatedAt }) => repo.markRework(compact({ id, updatedAt })),
      SaveVector: ({ runId, canonicalModel, qualifiedModel, canonicalResolved, embeddingText }) =>
        Effect.gen(function* () {
          const { embedder, closing } = runtime;
          if (!embedder) {
            return;
          }
          const ready =
            (yield* embedder.poll) ??
            (yield* Match.value(closing).pipe(
              Match.when(Match.defined, (signal) =>
                Effect.raceFirst(embedder.await, Deferred.await(signal).pipe(Effect.as(undefined))),
              ),
              Match.orElse(() => embedder.await),
            ));
          if (!ready) {
            return;
          }
          const vec = ready.embed(embeddingText);
          yield* repo.insertVector({
            runId,
            modelName: ready.modelName,
            canonicalModel,
            qualifiedModel,
            canonicalResolved: canonicalResolved ? 1 : 0,
            dims: ready.dims,
            vec: encodeVector(vec),
          });
        }),
    }),
  );

export function hashPrompt(prompt: string): string {
  return new Bun.CryptoHasher('sha256').update(prompt).digest('hex');
}

export function previewPrompt(prompt: string): string {
  return prompt.trim().slice(0, PROMPT_PREVIEW_LIMIT);
}

export function tokenizePrompt(prompt: string): ReadonlySet<string> {
  const tokens = new Set<string>();
  for (const token of prompt.toLowerCase().split(WORD_SPLIT)) {
    if (token.length >= 3) {
      tokens.add(token);
    }
  }
  return tokens;
}

export function promptsOverlap(a: ReadonlySet<string>, b: ReadonlySet<string>): boolean {
  if (a.size === 0 || b.size === 0) {
    return false;
  }

  let shared = 0;
  for (const token of a) {
    if (b.has(token)) {
      shared += 1;
    }
  }

  if (shared === 0) {
    return false;
  }

  const minSize = Math.min(a.size, b.size);
  if (minSize === 1) {
    return shared === 1;
  }

  return shared >= 2 && shared / minSize >= 0.5;
}

export type RecordRunInput = {
  readonly id: string;
  readonly parentSession: string;
  readonly transport: 'native' | 't3';
  readonly agent: string | undefined;
  readonly parentModel: string;
  readonly parentCanonicalModel?: string | undefined;
  readonly parentCanonicalResolved?: boolean | undefined;
  readonly chosenModel: string;
  readonly canonicalModel?: string;
  readonly qualifiedModel?: string;
  readonly canonicalResolved?: boolean;
  readonly costRatio?: number | undefined;
  readonly chosenTier: ChosenTier;
  readonly decisionSource: DecisionSource;
  readonly prompt: string;
};

export type SettleRunInput = {
  readonly id: string;
  readonly status: 'completed' | 'error';
  readonly childSession: string | undefined;
  readonly childRunning?: boolean | undefined;
};

export function startRunInStore(
  store: TrackerStore,
  input: RecordRunInput,
  now: number,
): readonly [writes: ReadonlyArray<TelemetryWrite>, next: TrackerStore] {
  const promptTokens = tokenizePrompt(input.prompt);
  const cutoff = now - RETRY_WINDOW_MS;

  const [retried, nextRecent] = partition(
    store.recent.filter((recent) => retainRecentEntry(recent, cutoff, store.childCounters)),
    (recent) =>
      recent.settledAt >= cutoff &&
      recent.parentSession === input.parentSession &&
      recent.chosenTier !== 'parent' &&
      promptsOverlap(recent.promptTokens, promptTokens),
  );

  const nextActive = new Map(store.active);
  nextActive.set(input.id, {
    phase: 'pending',
    id: input.id,
    parentSession: input.parentSession,
    agent: input.agent,
    chosenModel: input.chosenModel,
    chosenTier: input.chosenTier,
    promptTokens,
    startedAt: now,
  });

  const writes: Array<TelemetryWrite> = [
    ...retried.map(({ id }) => TelemetryWrite.MarkRetried({ id, updatedAt: Math.trunc(now) })),
    TelemetryWrite.Insert({
      run: {
        id: input.id,
        createdAt: Math.trunc(now),
        parentSession: input.parentSession,
        transport: input.transport,
        agent: input.agent ?? null,
        parentModel: input.parentModel,
        parentCanonicalModel: input.parentCanonicalModel ?? null,
        parentCanonicalResolved: input.parentCanonicalResolved ? 1 : 0,
        chosenModel: input.chosenModel,
        canonicalModel: input.canonicalModel ?? null,
        qualifiedModel: input.qualifiedModel ?? null,
        canonicalResolved: input.canonicalResolved ? 1 : 0,
        costRatio: input.costRatio !== undefined && Number.isFinite(input.costRatio) ? input.costRatio : null,
        chosenTier: input.chosenTier,
        decisionSource: input.decisionSource,
        promptHash: hashPrompt(input.prompt),
        promptPreview: previewPrompt(input.prompt),
        promptChars: input.prompt.length,
      },
    }),
  ];

  return [
    writes,
    {
      active: nextActive,
      childCounters: store.childCounters,
      recent: nextRecent,
      recentEdits: pruneRecentEdits(store.recentEdits, cutoff, nextActive, store.childCounters),
    },
  ];
}

function hasPendingRunForParent(active: ReadonlyMap<string, RunState>, parentSession: string): boolean {
  return Iterable.some(active.values(), (run) => run.phase === 'pending' && run.parentSession === parentSession);
}

function pruneSpeculativeCounters(
  counters: ReadonlyMap<string, ChildSessionCounters>,
  active: ReadonlyMap<string, RunState>,
  parentSession: string,
): ReadonlyMap<string, ChildSessionCounters> {
  if (hasPendingRunForParent(active, parentSession)) {
    return counters;
  }

  let next: Map<string, ChildSessionCounters> | undefined;
  for (const [childSession, entry] of counters) {
    if (entry.speculativeParent === parentSession) {
      next ??= new Map(counters);
      next.delete(childSession);
    }
  }
  return next ?? counters;
}

function bindCounters(
  counters: ReadonlyMap<string, ChildSessionCounters>,
  childSession: string,
): Map<string, ChildSessionCounters> {
  const existing = counters.get(childSession);
  const next = new Map(counters);
  next.set(childSession, existing ? { ...existing, speculativeParent: undefined } : emptyChildCounters);
  return next;
}

export function trackChildSessionInStore(
  store: TrackerStore,
  input: { readonly childSession: string; readonly parentSession: string },
): TrackerStore {
  if (store.childCounters.has(input.childSession)) {
    return store;
  }

  // Only admit speculative counters when the parent has an unbound pending run, not an already-bound async sibling.
  if (!hasPendingRunForParent(store.active, input.parentSession)) {
    return store;
  }

  const nextCounters = new Map(store.childCounters);
  nextCounters.set(input.childSession, { ...emptyChildCounters, speculativeParent: input.parentSession });
  return { ...store, childCounters: nextCounters };
}

export function bindChildSessionInStore(
  store: TrackerStore,
  input: { readonly id: string; readonly childSession: string },
): TrackerStore {
  const current = store.active.get(input.id);
  if (!current || current.phase === 'async') {
    return store;
  }

  const nextActive = new Map(store.active);
  nextActive.set(input.id, { ...current, phase: 'running', childSession: input.childSession });

  const boundCounters = bindCounters(store.childCounters, input.childSession);
  const nextCounters = pruneSpeculativeCounters(boundCounters, nextActive, current.parentSession);

  return { ...store, active: nextActive, childCounters: nextCounters };
}

type ResolvedTerminal = {
  readonly status: RunStatus;
  readonly transientError: boolean;
  readonly retryAfterMs: number | undefined;
  readonly interruptReason: InterruptReason | undefined;
  readonly endedAt: number;
};

function resolveTerminal(
  terminal: ChildExecutionTerminal | undefined,
  toolStatus: 'completed' | 'error',
  fallbackNow: number,
): ResolvedTerminal {
  if (toolStatus === 'error') {
    const transientFailure = terminal
      ? Match.value(terminal).pipe(
          Match.tag('Failed', ({ endedAt, transient, retryAfterMs }) =>
            transient === true
              ? {
                  status: 'error' as const,
                  transientError: true,
                  retryAfterMs,
                  interruptReason: undefined,
                  endedAt,
                }
              : undefined,
          ),
          Match.orElse(() => undefined),
        )
      : undefined;
    return (
      transientFailure ?? {
        status: 'error',
        transientError: false,
        retryAfterMs: undefined,
        interruptReason: undefined,
        endedAt: fallbackNow,
      }
    );
  }
  if (!terminal) {
    return {
      status: 'completed',
      transientError: false,
      retryAfterMs: undefined,
      interruptReason: undefined,
      endedAt: fallbackNow,
    };
  }
  return Match.value(terminal).pipe(
    Match.tagsExhaustive({
      Succeeded: ({ endedAt }) => ({
        status: 'completed' as const,
        transientError: false,
        retryAfterMs: undefined,
        interruptReason: undefined,
        endedAt,
      }),
      Failed: ({ endedAt, transient, retryAfterMs }) => ({
        status: 'error' as const,
        transientError: transient === true,
        retryAfterMs,
        interruptReason: undefined,
        endedAt,
      }),
      Interrupted: ({ reason, endedAt }) => ({
        status: 'interrupted' as const,
        transientError: false,
        retryAfterMs: undefined,
        interruptReason: reason,
        endedAt,
      }),
    }),
  );
}

function isConfirmedSuccess(terminal: ChildExecutionTerminal | undefined): boolean {
  return (
    terminal !== undefined &&
    Match.value(terminal).pipe(
      Match.tag('Succeeded', () => true),
      Match.orElse(() => false),
    )
  );
}

function hasReworkOverlap(entry: RecentSettled, fileEdits: ReadonlyMap<string, ReadonlyArray<number>>): boolean {
  return entry.filesTouched.some((file) => {
    const timestamps = fileEdits.get(file);
    return (
      timestamps !== undefined &&
      timestamps.some((editedAt) => editedAt >= entry.settledAt && editedAt - entry.settledAt <= RETRY_WINDOW_MS)
    );
  });
}

function retainRecentEntry(
  entry: RecentSettled,
  cutoff: number,
  childCounters: ReadonlyMap<string, ChildSessionCounters>,
): boolean {
  if (entry.settledAt >= cutoff) {
    return true;
  }
  return (
    entry.chosenTier !== 'parent' &&
    entry.outcome === 'ok' &&
    entry.filesTouched.length > 0 &&
    Iterable.some(childCounters.values(), (counters) => hasReworkOverlap(entry, counters.fileEdits))
  );
}

function retainRecentEdit(
  edit: RecentFileEdit,
  cutoff: number,
  active: ReadonlyMap<string, RunState>,
  childCounters: ReadonlyMap<string, ChildSessionCounters>,
): boolean {
  if (edit.editedAt >= cutoff) {
    return true;
  }
  return Iterable.some(active.values(), (run) => {
    if (
      run.parentSession !== edit.parentSession ||
      run.chosenTier === 'parent' ||
      (edit.tierLevel !== undefined && edit.tierLevel <= TIER_LEVEL[run.chosenTier])
    ) {
      return false;
    }
    if (run.phase === 'pending') {
      return run.startedAt <= edit.editedAt;
    }
    const counters = childCounters.get(run.childSession);
    return counters !== undefined && counters.filesTouched.includes(edit.file);
  });
}

function pruneRecentEdits(
  edits: ReadonlyArray<RecentFileEdit>,
  cutoff: number,
  active: ReadonlyMap<string, RunState>,
  childCounters: ReadonlyMap<string, ChildSessionCounters>,
): ReadonlyArray<RecentFileEdit> {
  return edits.filter((edit) => retainRecentEdit(edit, cutoff, active, childCounters));
}

function wasReworkedByRecentEdits(
  edits: ReadonlyArray<RecentFileEdit>,
  parentSession: string,
  tierLevel: number,
  files: ReadonlyArray<string>,
  settledAt: number,
): boolean {
  return (
    files.length > 0 &&
    edits.some(
      (edit) =>
        edit.parentSession === parentSession &&
        (edit.tierLevel === undefined || edit.tierLevel > tierLevel) &&
        edit.editedAt >= settledAt &&
        edit.editedAt - settledAt <= RETRY_WINDOW_MS &&
        files.includes(edit.file),
    )
  );
}

function collectReworkWrites(
  recent: ReadonlyArray<RecentSettled>,
  parentSession: string,
  fileEdits: ReadonlyMap<string, ReadonlyArray<number>>,
  now: number,
  childCounters: ReadonlyMap<string, ChildSessionCounters>,
  updatedAt: number,
  minTierLevel?: number,
): readonly [writes: ReadonlyArray<TelemetryWrite>, nextRecent: ReadonlyArray<RecentSettled>] {
  const cutoff = now - RETRY_WINDOW_MS;
  if (fileEdits.size === 0) {
    return [[], recent.filter((entry) => retainRecentEntry(entry, cutoff, childCounters))];
  }

  const [reworked, untouched] = partition(
    recent,
    (entry) =>
      entry.parentSession === parentSession &&
      entry.chosenTier !== 'parent' &&
      entry.outcome === 'ok' &&
      (minTierLevel === undefined || minTierLevel > TIER_LEVEL[entry.chosenTier]) &&
      entry.filesTouched.length > 0 &&
      hasReworkOverlap(entry, fileEdits),
  );

  const retainedUntouched = untouched.filter((entry) => retainRecentEntry(entry, cutoff, childCounters));
  if (reworked.length === 0) {
    return [[], retainedUntouched];
  }

  const retainedReworked = reworked
    .filter((entry) => entry.settledAt >= cutoff)
    .map((entry) => ({ ...entry, outcome: 'rework' as const, filesTouched: [] }));

  return [
    reworked.map(({ id }) => TelemetryWrite.MarkRework({ id, updatedAt: Math.trunc(updatedAt) })),
    [...retainedUntouched, ...retainedReworked],
  ];
}

export function recordParentStepFilesInStore(
  store: TrackerStore,
  input: { readonly parentSession: string; readonly files: ReadonlyArray<string>; readonly at?: number | undefined },
  now: number,
): readonly [writes: ReadonlyArray<TelemetryWrite>, next: TrackerStore] {
  if (store.childCounters.has(input.parentSession)) {
    return [[], store];
  }
  const files = normalizeStepFiles(input.files);
  if (files.length === 0) {
    return [[], store];
  }
  const editedAt = input.at ?? now;
  const updatedAt = Math.max(editedAt, now);
  const fileEdits = new Map<string, ReadonlyArray<number>>(files.map((file) => [file, [editedAt]]));
  const [writes, nextRecent] = collectReworkWrites(
    store.recent,
    input.parentSession,
    fileEdits,
    editedAt,
    store.childCounters,
    updatedAt,
  );
  const nextRecentEdits = [
    ...pruneRecentEdits(store.recentEdits, editedAt - RETRY_WINDOW_MS, store.active, store.childCounters),
    ...files.map((file) => ({
      parentSession: input.parentSession,
      tierLevel: undefined,
      file,
      editedAt,
    })),
  ];
  return [writes, { ...store, recent: nextRecent, recentEdits: nextRecentEdits }];
}

function finalizeRun(
  store: TrackerStore,
  current: RunState,
  childSession: string | null,
  counters: ChildSessionCounters,
  toolStatus: 'completed' | 'error',
  now: number,
): readonly [writes: ReadonlyArray<TelemetryWrite>, next: TrackerStore] {
  const { childSteps, toolErrors, terminal } = counters;
  const resolved = resolveTerminal(terminal, toolStatus, now);
  const durationMs = Math.max(0, Math.round(resolved.endedAt - current.startedAt));
  const maxFileEdits = Math.max(0, ...Iterable.map(counters.fileEdits.values(), (times) => times.length));
  const baseOutcome = classifyOutcome({
    status: resolved.status,
    transientError: resolved.transientError,
    interruptReason: resolved.interruptReason,
    finishReason: counters.finishReason,
    chosenTier: current.chosenTier,
    childSteps,
    toolErrors,
    maxFileEdits,
    parentRetried: false,
  });
  const tierLevel = TIER_LEVEL[current.chosenTier];
  const reworkedRetroactively =
    baseOutcome === 'ok' &&
    current.chosenTier !== 'parent' &&
    wasReworkedByRecentEdits(
      store.recentEdits,
      current.parentSession,
      tierLevel,
      counters.filesTouched,
      resolved.endedAt,
    );
  const outcome: Outcome = reworkedRetroactively ? 'rework' : baseOutcome;

  const nextActive = new Map(store.active);
  nextActive.delete(current.id);

  const nextCounters = new Map(store.childCounters);
  if (childSession !== null) {
    nextCounters.delete(childSession);
  }
  const prunedCounters = pruneSpeculativeCounters(nextCounters, nextActive, current.parentSession);

  const [reworkWrites, prunedRecent] = collectReworkWrites(
    store.recent,
    current.parentSession,
    counters.fileEdits,
    resolved.endedAt,
    prunedCounters,
    Math.max(resolved.endedAt, now),
    tierLevel,
  );
  const nextRecent: ReadonlyArray<RecentSettled> = [
    ...prunedRecent,
    {
      id: current.id,
      parentSession: current.parentSession,
      agent: current.agent,
      chosenTier: current.chosenTier,
      outcome,
      filesTouched: counters.filesTouched,
      promptTokens: current.promptTokens,
      settledAt: resolved.endedAt,
    },
  ];
  const newEdits: ReadonlyArray<RecentFileEdit> =
    tierLevel > TIER_LEVEL.lookup
      ? [...counters.fileEdits.entries()].flatMap(([file, timestamps]) =>
          timestamps.map((editedAt) => ({
            parentSession: current.parentSession,
            tierLevel,
            file,
            editedAt,
          })),
        )
      : [];
  const nextRecentEdits = pruneRecentEdits(
    [...store.recentEdits, ...newEdits],
    resolved.endedAt - RETRY_WINDOW_MS,
    nextActive,
    prunedCounters,
  );

  const write = TelemetryWrite.Settle({
    settled: {
      id: current.id,
      childSession,
      status: resolved.status,
      durationMs,
      childSteps,
      toolErrors,
      parentRetried: 0,
      outcome,
      outcomeUpdatedAt: reworkedRetroactively ? Math.trunc(Math.max(resolved.endedAt, now)) : null,
      inputTokens: counters.hasTokenUsage ? Math.round(counters.inputTokens) : null,
      outputTokens: counters.hasTokenUsage ? Math.round(counters.outputTokens) : null,
      reasoningTokens: counters.hasTokenUsage ? Math.round(counters.reasoningTokens) : null,
      cacheReadTokens: counters.hasTokenUsage ? Math.round(counters.cacheReadTokens) : null,
      cacheWriteTokens: counters.hasTokenUsage ? Math.round(counters.cacheWriteTokens) : null,
      costUsd: counters.hasCost ? counters.costUsd : null,
      ttftMs: counters.ttftMs ?? null,
      finishReason: counters.finishReason ?? null,
      filesTouched: counters.filesTouched.length > 0 ? JSON.stringify(counters.filesTouched) : null,
    },
    notice: compact({
      chosenModel: current.chosenModel,
      outcome,
      confirmedSuccess: isConfirmedSuccess(counters.terminal) && outcome === 'ok',
      settledAt: resolved.endedAt,
      retryAfterMs: resolved.retryAfterMs,
    }),
  });

  return [
    [...reworkWrites, write],
    { active: nextActive, childCounters: prunedCounters, recent: nextRecent, recentEdits: nextRecentEdits },
  ];
}

function findBoundRunByChild(store: TrackerStore, childSession: string): RunState | undefined {
  return Option.getOrUndefined(
    Iterable.findFirst(store.active.values(), (run) => run.phase !== 'pending' && run.childSession === childSession),
  );
}

export function recordChildEventInStore(
  store: TrackerStore,
  event: ChildSessionEvent,
  now: number,
): readonly [writes: ReadonlyArray<TelemetryWrite>, next: TrackerStore] {
  const current = store.childCounters.get(event.childSession);
  if (!current) {
    return [[], store];
  }

  const updated = applyChildEvent(current, event, now);
  if (updated === current) {
    return [[], store];
  }

  const bound = updated.terminal ? findBoundRunByChild(store, event.childSession) : undefined;
  if (bound?.phase === 'async') {
    return finalizeRun(store, bound, event.childSession, updated, 'completed', now);
  }

  const nextCounters = new Map(store.childCounters);
  nextCounters.set(event.childSession, updated);
  return [[], { ...store, childCounters: nextCounters }];
}

function withShutdownTerminal(counters: ChildSessionCounters, now: number): ChildSessionCounters {
  return counters.terminal
    ? counters
    : { ...counters, terminal: ChildExecutionTerminal.Interrupted({ reason: 'shutdown', endedAt: now }) };
}

export function settleDeferredRunsInStore(
  store: TrackerStore,
  now: number,
  parentSession?: string,
): readonly [writes: ReadonlyArray<TelemetryWrite>, next: TrackerStore] {
  const writes: Array<TelemetryWrite> = [];
  let nextStore = store;

  for (const run of store.active.values()) {
    if (run.phase !== 'async') {
      continue;
    }
    if (parentSession !== undefined && run.parentSession !== parentSession) {
      continue;
    }

    const counters = withShutdownTerminal(nextStore.childCounters.get(run.childSession) ?? emptyChildCounters, now);
    const [runWrites, updated] = finalizeRun(nextStore, run, run.childSession, counters, 'completed', now);
    writes.push(...runWrites);
    nextStore = updated;
  }

  return [writes, nextStore];
}

export function forgetChildSessionInStore(
  store: TrackerStore,
  sessionID: string,
  now = 0,
): readonly [writes: ReadonlyArray<TelemetryWrite>, next: TrackerStore] {
  const writes: Array<TelemetryWrite> = [];
  let nextStore = store;

  const bound = findBoundRunByChild(nextStore, sessionID);
  if (bound?.phase === 'async') {
    const counters = withShutdownTerminal(nextStore.childCounters.get(sessionID) ?? emptyChildCounters, now);
    const [runWrites, updated] = finalizeRun(nextStore, bound, sessionID, counters, 'completed', now);
    writes.push(...runWrites);
    nextStore = updated;
  } else if (bound?.phase === 'running') {
    // Keep the running entry until execute.after arrives so tool-error precedence matches the unbound path.
    const counters = nextStore.childCounters.get(sessionID) ?? emptyChildCounters;
    const frozen = withShutdownTerminal(counters, now);
    if (frozen !== counters) {
      const nextCounters = new Map(nextStore.childCounters);
      nextCounters.set(sessionID, frozen);
      nextStore = { ...nextStore, childCounters: nextCounters };
    }
  } else {
    const existing = nextStore.childCounters.get(sessionID);
    if (existing) {
      // Retain frozen terminal state while the owning parent still has a pending run so execute.after settles cleanly.
      if (existing.speculativeParent && hasPendingRunForParent(nextStore.active, existing.speculativeParent)) {
        const frozen = withShutdownTerminal(existing, now);
        if (frozen !== existing) {
          const nextCounters = new Map(nextStore.childCounters);
          nextCounters.set(sessionID, frozen);
          nextStore = { ...nextStore, childCounters: nextCounters };
        }
      } else {
        const nextCounters = new Map(nextStore.childCounters);
        nextCounters.delete(sessionID);
        nextStore = { ...nextStore, childCounters: nextCounters };
      }
    }
  }

  // Also settle any deferred async children if a parent session is deleted without child deletion events.
  const [parentWrites, afterParent] = settleDeferredRunsInStore(nextStore, now, sessionID);
  writes.push(...parentWrites);
  return [writes, afterParent];
}

export function settleRunInStore(
  store: TrackerStore,
  input: SettleRunInput,
  now: number,
): readonly [writes: ReadonlyArray<TelemetryWrite>, next: TrackerStore] {
  const current = store.active.get(input.id);
  if (!current) {
    return [[], store];
  }

  const childSession = input.childSession ?? (current.phase === 'pending' ? null : current.childSession);
  const counters =
    childSession === null ? emptyChildCounters : (store.childCounters.get(childSession) ?? emptyChildCounters);

  // Async background subagents return from execute.after while the child is still running; wait for child execution to finish.
  if (input.status === 'completed' && input.childRunning === true) {
    if (childSession === null) {
      // Uncorrelatable background launch: settle as cancelled rather than recording a false ok.
      return finalizeRun(store, current, null, withShutdownTerminal(counters, now), 'completed', now);
    }

    if (!counters.terminal) {
      const nextActive = new Map(store.active);
      nextActive.set(current.id, { ...current, phase: 'async', childSession });
      const boundCounters = bindCounters(store.childCounters, childSession);
      const nextCounters = pruneSpeculativeCounters(boundCounters, nextActive, current.parentSession);
      return [[], { ...store, active: nextActive, childCounters: nextCounters }];
    }
  }

  return finalizeRun(store, current, childSession, counters, input.status, now);
}

export type EscalationCheckInput = {
  readonly chosenModel: string;
  readonly qualifiedModel?: string;
  readonly canonicalResolved?: boolean;
  readonly costRatio?: number | undefined;
  readonly costWeight?: number | undefined;
  readonly parentCanonicalModel?: string | undefined;
  readonly parentQualifiedModel?: string | undefined;
  readonly parentCanonicalResolved?: boolean | undefined;
  readonly agent: string | undefined;
  readonly prompt: string;
};

export type EscalationMatch = {
  readonly source: 'vectors' | 'aggregate';
  readonly neighborIds: ReadonlyArray<string>;
  readonly failureRate: number;
  readonly samples: number;
  readonly wilsonUpper: number;
  readonly utility: number;
  readonly parentUtility: number;
};

export type TelemetryTracker = {
  readonly recordStart: (input: RecordRunInput) => Effect.Effect<void>;
  readonly trackChildSession: (input: {
    readonly childSession: string;
    readonly parentSession: string;
  }) => Effect.Effect<void>;
  readonly bindChildSession: (input: { readonly id: string; readonly childSession: string }) => Effect.Effect<void>;
  readonly recordChildEvent: (event: ChildSessionEvent) => Effect.Effect<void>;
  readonly recordParentStepFiles: (input: {
    readonly parentSession: string;
    readonly files: ReadonlyArray<string>;
    readonly at?: number | undefined;
  }) => Effect.Effect<void>;
  readonly forgetChildSession: (childSession: string) => Effect.Effect<void>;
  readonly recordEnd: (input: SettleRunInput) => Effect.Effect<void>;
  readonly checkEscalation: (input: EscalationCheckInput) => Effect.Effect<EscalationMatch | undefined>;
};

export const noopTelemetryTracker: TelemetryTracker = {
  recordStart: () => Effect.void,
  trackChildSession: () => Effect.void,
  bindChildSession: () => Effect.void,
  recordChildEvent: () => Effect.void,
  recordParentStepFiles: () => Effect.void,
  forgetChildSession: () => Effect.void,
  recordEnd: () => Effect.void,
  checkEscalation: () => Effect.succeed(undefined),
};

function notifySettle(write: TelemetryWrite, onSettled: ((notice: SettledRunNotice) => void) | undefined): void {
  if (!onSettled) {
    return;
  }
  Match.value(write).pipe(
    Match.tag('Settle', ({ notice }) => {
      if (notice) {
        onSettled(notice);
      }
    }),
    Match.orElse(() => undefined),
  );
}

/** Tracks in-memory run lifecycle for circuit-breaker callbacks when SQLite persistence is disabled or unavailable. */
export function createInMemoryTracker(
  clock: () => number = Date.now,
  onSettled?: (notice: SettledRunNotice) => void,
): Effect.Effect<TelemetryTracker> {
  return Effect.gen(function* () {
    const storeRef = yield* Ref.make<TrackerStore>(emptyTrackerStore);

    const modifyAndNotify = (
      update: (store: TrackerStore) => readonly [writes: ReadonlyArray<TelemetryWrite>, next: TrackerStore],
    ) =>
      Effect.gen(function* () {
        const writes = yield* Ref.modify(storeRef, update);
        for (const write of writes) {
          notifySettle(write, onSettled);
        }
      });

    return {
      recordStart: (input) =>
        Ref.modify(storeRef, (store) => startRunInStore(store, input, clock())).pipe(Effect.asVoid),
      trackChildSession: (input) => Ref.update(storeRef, (store) => trackChildSessionInStore(store, input)),
      bindChildSession: (input) => Ref.update(storeRef, (store) => bindChildSessionInStore(store, input)),
      recordChildEvent: (event) => modifyAndNotify((store) => recordChildEventInStore(store, event, clock())),
      recordParentStepFiles: (input) =>
        Ref.modify(storeRef, (store) => recordParentStepFilesInStore(store, input, clock())).pipe(Effect.asVoid),
      forgetChildSession: (childSession) =>
        modifyAndNotify((store) => forgetChildSessionInStore(store, childSession, clock())),
      recordEnd: (input) => modifyAndNotify((store) => settleRunInStore(store, input, clock())),
      checkEscalation: () => Effect.succeed(undefined),
    };
  });
}

export type TrackerVectorOptions = {
  readonly embedder?: EmbedderHandle;
  readonly escalation?: Partial<EscalationConfig>;
  readonly onSettled?: (notice: SettledRunNotice) => void;
};

export function makeTelemetryTracker(
  repo: TelemetryRepo,
  clock: () => number = Date.now,
  vectorOptions: TrackerVectorOptions = {},
): Effect.Effect<TelemetryTracker, never, Scope.Scope> {
  return Effect.gen(function* () {
    const storeRef = yield* Ref.make<TrackerStore>(emptyTrackerStore);
    const writeQueue = yield* Queue.dropping<RunWriteJob, Cause.Done>(WRITE_QUEUE_CAPACITY);
    const vectorQueue = yield* Queue.dropping<PendingVector, Cause.Done>(WRITE_QUEUE_CAPACITY);
    const closing = yield* Deferred.make<void>();
    const escalationConfig: EscalationConfig = {
      ...DEFAULT_ESCALATION_CONFIG,
      ...vectorOptions.escalation,
    };
    const writeRuntime: WriteRuntime = compact({
      embedder: vectorOptions.embedder,
      closing,
    });

    const consumer = yield* Stream.fromQueue(writeQueue).pipe(
      Stream.runForEach(({ write, vector }) =>
        executeTelemetryWrite(repo, write).pipe(
          Effect.andThen(vector ? Queue.offer(vectorQueue, vector) : Effect.void),
          Effect.ignoreCause,
        ),
      ),
      Effect.forkDetach,
    );

    const vectorConsumer = yield* Stream.fromQueue(vectorQueue).pipe(
      Stream.runForEach((pending) =>
        executeTelemetryWrite(repo, TelemetryWrite.SaveVector(pending), writeRuntime).pipe(Effect.ignoreCause),
      ),
      Effect.forkDetach,
    );

    const enqueue = (job: RunWriteJob, notify = true) => {
      if (notify) {
        notifySettle(job.write, vectorOptions.onSettled);
      }
      return Queue.offer(writeQueue, job).pipe(Effect.asVoid);
    };

    yield* Effect.addFinalizer(() =>
      Effect.gen(function* () {
        const deferredWrites = yield* Ref.modify(storeRef, (store) => settleDeferredRunsInStore(store, clock()));
        for (const write of deferredWrites) {
          yield* enqueue({ write }, false);
        }
        yield* Deferred.succeed(closing, undefined);
        yield* Queue.end(writeQueue);
        yield* Fiber.await(consumer);
        yield* Queue.end(vectorQueue);
        yield* Fiber.await(vectorConsumer);
      }).pipe(Effect.ignoreCause),
    );

    const modifyAndEnqueue = (
      update: (store: TrackerStore) => readonly [writes: ReadonlyArray<TelemetryWrite>, next: TrackerStore],
    ) =>
      Effect.gen(function* () {
        const writes = yield* Ref.modify(storeRef, update);
        for (const write of writes) {
          yield* enqueue({ write });
        }
      });

    return {
      recordStart: (input) =>
        Effect.gen(function* () {
          const writes = yield* Ref.modify(storeRef, (store) => startRunInStore(store, input, clock()));
          const vector: PendingVector | undefined = vectorOptions.embedder
            ? {
                runId: input.id,
                canonicalModel: input.canonicalModel ?? input.chosenModel.toLowerCase(),
                qualifiedModel: input.qualifiedModel ?? input.chosenModel.toLowerCase(),
                canonicalResolved: input.canonicalResolved ?? false,
                embeddingText: formatEmbeddingText(input.prompt),
              }
            : undefined;
          for (const write of writes) {
            const job: RunWriteJob = Match.value(write).pipe(
              Match.tag('Insert', () => compact({ write, vector })),
              Match.orElse(() => ({ write })),
            );
            yield* enqueue(job);
          }
        }),
      trackChildSession: (input) => Ref.update(storeRef, (store) => trackChildSessionInStore(store, input)),
      bindChildSession: (input) => Ref.update(storeRef, (store) => bindChildSessionInStore(store, input)),
      recordChildEvent: (event) => modifyAndEnqueue((store) => recordChildEventInStore(store, event, clock())),
      recordParentStepFiles: (input) =>
        modifyAndEnqueue((store) => recordParentStepFilesInStore(store, input, clock())),
      forgetChildSession: (childSession) =>
        modifyAndEnqueue((store) => forgetChildSessionInStore(store, childSession, clock())),
      recordEnd: (input) => modifyAndEnqueue((store) => settleRunInStore(store, input, clock())),
      checkEscalation: (input) =>
        Effect.gen(function* () {
          const costWeight = input.costWeight ?? escalationConfig.costWeight;
          const canonicalResolved = input.canonicalResolved ?? false;
          const parentRows = input.parentCanonicalModel
            ? yield* repo
                .findParentOutcomes({
                  canonicalModel: input.parentCanonicalModel,
                  qualifiedModel: input.parentQualifiedModel ?? null,
                  canonicalResolved: input.parentCanonicalResolved ? 1 : 0,
                  limit: escalationConfig.maxCandidates,
                })
                .pipe(Effect.catchCause(() => Effect.succeed([])))
            : [];
          const parentBaseline = estimateParentBaseline(parentRows, escalationConfig.minAggregateSamples);

          // 1. Prefer similarity-weighted vector neighbors when embedder is ready and enough similar runs exist.
          const ready = vectorOptions.embedder ? yield* vectorOptions.embedder.poll : undefined;
          const queryVec = ready
            ? yield* Effect.try(() => ready.embed(formatEmbeddingText(input.prompt))).pipe(
                Effect.catchCause(() => Effect.succeed(undefined)),
              )
            : undefined;
          if (ready && queryVec) {
            const rows = yield* repo
              .findSettledVectors({
                modelName: ready.modelName,
                dims: ready.dims,
                canonicalModel: input.chosenModel,
                qualifiedModel: input.qualifiedModel ?? null,
                canonicalResolved: canonicalResolved ? 1 : 0,
                agent: input.agent ?? null,
                limit: escalationConfig.maxCandidates,
              })
              .pipe(Effect.catchCause(() => Effect.succeed([])));

            const neighbors = rankNeighbors(queryVec, rows, escalationConfig.minSimilarity);
            const analysis = analyzeEscalation(
              input.chosenModel,
              input.agent,
              neighbors,
              {
                minSimilarity: escalationConfig.minSimilarity,
                minSamples: escalationConfig.minSamples,
                costWeight,
              },
              input.qualifiedModel,
              canonicalResolved,
              input.costRatio,
              parentBaseline,
            );
            if (!analysis.coldStart) {
              if (!analysis.escalate) {
                return undefined;
              }
              return {
                source: 'vectors' as const,
                neighborIds: analysis.matches.map((match) => match.runId),
                failureRate: analysis.failureRate,
                samples: analysis.matches.length,
                wilsonUpper: analysis.wilsonUpper,
                utility: analysis.utility,
                parentUtility: analysis.parentUtility,
              };
            }
          }

          // 2. Fall back to per-(canonical_model, agent) SQLite aggregates when vectors are off or sparse.
          const aggregateRows = yield* repo
            .findModelOutcomes({
              canonicalModel: input.chosenModel,
              qualifiedModel: input.qualifiedModel ?? null,
              canonicalResolved: canonicalResolved ? 1 : 0,
              agent: input.agent ?? null,
              limit: escalationConfig.maxCandidates,
            })
            .pipe(Effect.catchCause(() => Effect.succeed([])));

          const summary = summarizeOutcomes(aggregateRows);
          const ratio = effectiveCostRatio(summary.avgCostUsd, parentBaseline.avgCostUsd, input.costRatio);
          const decision = evaluateCandidateUtility({
            summary,
            minSamples: escalationConfig.minAggregateSamples,
            costRatio: ratio,
            costWeight,
            parentSuccessProb: parentBaseline.successProb,
          });
          if (!decision.escalate) {
            return undefined;
          }

          return {
            source: 'aggregate' as const,
            neighborIds: [],
            failureRate: decision.failureRate,
            samples: decision.samples,
            wilsonUpper: decision.wilsonUpper,
            utility: decision.utility,
            parentUtility: decision.parentUtility,
          };
        }),
    };
  });
}

export type OpenTelemetryTrackerOptions = {
  readonly createEmbedder?: () => Effect.Effect<EmbedderHandle, never, Scope.Scope>;
  readonly escalation?: Partial<EscalationConfig>;
  readonly onSettled?: (notice: SettledRunNotice) => void;
};

export function openTelemetryTracker(
  filename: string,
  clock: () => number = Date.now,
  options: OpenTelemetryTrackerOptions = {},
) {
  return Effect.gen(function* () {
    const context = yield* Layer.build(telemetryLayer(filename));
    const repo = yield* Effect.provide(telemetryRepo, context);
    const embedder = yield* Match.value(options.createEmbedder).pipe(
      Match.when(Match.defined, (create) => create()),
      Match.orElse(() => Effect.succeed(undefined)),
    );
    return yield* makeTelemetryTracker(
      repo,
      clock,
      compact({
        embedder,
        escalation: options.escalation,
        onSettled: options.onSettled,
      }),
    );
  });
}

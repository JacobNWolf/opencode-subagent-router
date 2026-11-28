import { regex } from 'arkregex';
import { Data, Effect, Fiber, Layer, Match, Queue, Ref, Stream } from 'effect';
import type { Cause, Scope } from 'effect';
import { minBy, partition } from 'es-toolkit';

import { telemetryLayer, telemetryRepo } from './db';
import type {
  ChosenTier,
  DecisionSource,
  Outcome,
  RoutingRunInsert,
  RoutingRunSettle,
  RunStatus,
  TelemetryRepo,
} from './db';

const RETRY_WINDOW_MS = 120_000;
const WRITE_QUEUE_CAPACITY = 256;
const PROMPT_PREVIEW_LIMIT = 200;
const WORD_SPLIT = regex.as<string>(String.raw`[^a-z0-9]+`);

export type RunState =
  | {
      readonly phase: 'pending';
      readonly id: string;
      readonly parentSession: string;
      readonly agent: string | undefined;
      readonly chosenTier: ChosenTier;
      readonly promptTokens: ReadonlySet<string>;
      readonly startedAt: number;
    }
  | {
      readonly phase: 'running';
      readonly id: string;
      readonly parentSession: string;
      readonly childSession: string;
      readonly agent: string | undefined;
      readonly chosenTier: ChosenTier;
      readonly promptTokens: ReadonlySet<string>;
      readonly startedAt: number;
      readonly childSteps: number;
      readonly toolErrors: number;
      readonly interrupted: boolean;
    };

export type RecentSettled = {
  readonly id: string;
  readonly parentSession: string;
  readonly agent: string | undefined;
  readonly chosenTier: ChosenTier;
  readonly promptTokens: ReadonlySet<string>;
  readonly settledAt: number;
};

export type TrackerStore = {
  readonly active: ReadonlyMap<string, RunState>;
  readonly byChildSession: ReadonlyMap<string, string>;
  readonly recent: ReadonlyArray<RecentSettled>;
};

export const emptyTrackerStore: TrackerStore = {
  active: new Map(),
  byChildSession: new Map(),
  recent: [],
};

export type ChildSessionEvent =
  | { readonly type: 'session.step.ended'; readonly childSession: string }
  | { readonly type: 'session.tool.failed'; readonly childSession: string }
  | { readonly type: 'session.execution.interrupted'; readonly childSession: string };

export const applyChildEvent = (
  run: Extract<RunState, { readonly phase: 'running' }>,
  event: ChildSessionEvent,
): Extract<RunState, { readonly phase: 'running' }> =>
  Match.value(event).pipe(
    Match.discriminatorsExhaustive('type')({
      'session.step.ended': () => ({ ...run, childSteps: run.childSteps + 1 }),
      'session.tool.failed': () => ({ ...run, toolErrors: run.toolErrors + 1 }),
      'session.execution.interrupted': () => ({ ...run, interrupted: true }),
    }),
  );

export const classifyOutcome = Match.type<{
  readonly status: RunStatus;
  readonly chosenTier: ChosenTier;
  readonly childSteps: number;
  readonly toolErrors: number;
  readonly parentRetried: boolean;
}>().pipe(
  Match.withReturnType<Outcome>(),
  Match.when({ status: 'error' }, () => 'error'),
  Match.when({ status: 'interrupted' }, () => 'interrupted'),
  Match.when({ parentRetried: true }, () => 'retried'),
  Match.when(
    (run) => run.toolErrors >= 3 || (run.chosenTier === 'lookup' && run.childSteps >= 12),
    () => 'thrash',
  ),
  Match.orElse(() => 'ok'),
);

export type TelemetryWrite = Data.TaggedEnum<{
  readonly Insert: { readonly run: RoutingRunInsert };
  readonly Settle: { readonly settled: RoutingRunSettle };
  readonly MarkRetried: { readonly id: string };
}>;

export const TelemetryWrite = Data.taggedEnum<TelemetryWrite>();

export const executeTelemetryWrite = (repo: TelemetryRepo, write: TelemetryWrite) =>
  Match.value(write).pipe(
    Match.tagsExhaustive({
      Insert: ({ run }) => repo.insertRun(run),
      Settle: ({ settled }) => repo.settleRun(settled),
      MarkRetried: ({ id }) => repo.markRetried({ id }),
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
  readonly chosenModel: string;
  readonly chosenTier: ChosenTier;
  readonly decisionSource: DecisionSource;
  readonly prompt: string;
};

export type SettleRunInput = {
  readonly id: string;
  readonly status: 'completed' | 'error';
  readonly childSession: string | undefined;
};

export function startRunInStore(
  store: TrackerStore,
  input: RecordRunInput,
  now: number,
): readonly [writes: ReadonlyArray<TelemetryWrite>, next: TrackerStore] {
  const promptTokens = tokenizePrompt(input.prompt);
  const cutoff = now - RETRY_WINDOW_MS;

  const [retried, nextRecent] = partition(
    store.recent.filter((recent) => recent.settledAt >= cutoff),
    (recent) =>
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
    chosenTier: input.chosenTier,
    promptTokens,
    startedAt: now,
  });

  const writes: Array<TelemetryWrite> = [
    ...retried.map(({ id }) => TelemetryWrite.MarkRetried({ id })),
    TelemetryWrite.Insert({
      run: {
        id: input.id,
        createdAt: Math.trunc(now),
        parentSession: input.parentSession,
        transport: input.transport,
        agent: input.agent ?? null,
        parentModel: input.parentModel,
        chosenModel: input.chosenModel,
        chosenTier: input.chosenTier,
        decisionSource: input.decisionSource,
        promptHash: hashPrompt(input.prompt),
        promptPreview: previewPrompt(input.prompt),
        promptChars: input.prompt.length,
      },
    }),
  ];

  return [writes, { active: nextActive, byChildSession: store.byChildSession, recent: nextRecent }];
}

export function attachChildSessionInStore(
  store: TrackerStore,
  input: { readonly childSession: string; readonly parentSession: string; readonly agent?: string | undefined },
): TrackerStore {
  if (store.byChildSession.has(input.childSession)) {
    return store;
  }

  const pending = [...store.active.values()].filter(
    (run): run is Extract<RunState, { readonly phase: 'pending' }> =>
      run.phase === 'pending' && run.parentSession === input.parentSession,
  );
  const [matched, fallback] = partition(pending, (run) => input.agent !== undefined && run.agent === input.agent);
  const target = minBy(matched, (run) => run.startedAt) ?? minBy(fallback, (run) => run.startedAt);
  if (!target) {
    return store;
  }

  const nextActive = new Map(store.active);
  nextActive.set(target.id, {
    phase: 'running',
    id: target.id,
    parentSession: target.parentSession,
    childSession: input.childSession,
    agent: target.agent,
    chosenTier: target.chosenTier,
    promptTokens: target.promptTokens,
    startedAt: target.startedAt,
    childSteps: 0,
    toolErrors: 0,
    interrupted: false,
  });

  const nextByChild = new Map(store.byChildSession);
  nextByChild.set(input.childSession, target.id);

  return { active: nextActive, byChildSession: nextByChild, recent: store.recent };
}

export function applyChildEventInStore(store: TrackerStore, event: ChildSessionEvent): TrackerStore {
  const runId = store.byChildSession.get(event.childSession);
  if (!runId) {
    return store;
  }

  const current = store.active.get(runId);
  if (current?.phase !== 'running') {
    return store;
  }

  const nextActive = new Map(store.active);
  nextActive.set(runId, applyChildEvent(current, event));
  return { active: nextActive, byChildSession: store.byChildSession, recent: store.recent };
}

export function settleRunInStore(
  store: TrackerStore,
  input: SettleRunInput,
  now: number,
): readonly [write: TelemetryWrite | undefined, next: TrackerStore] {
  const current = store.active.get(input.id);
  if (!current) {
    return [undefined, store];
  }

  const childSession = current.phase === 'running' ? current.childSession : (input.childSession ?? null);
  const childSteps = current.phase === 'running' ? current.childSteps : 0;
  const toolErrors = current.phase === 'running' ? current.toolErrors : 0;
  const interrupted = current.phase === 'running' ? current.interrupted : false;
  const status: RunStatus = input.status === 'error' ? 'error' : interrupted ? 'interrupted' : 'completed';
  const durationMs = Math.max(0, Math.round(now - current.startedAt));
  const outcome = classifyOutcome({
    status,
    chosenTier: current.chosenTier,
    childSteps,
    toolErrors,
    parentRetried: false,
  });

  const nextActive = new Map(store.active);
  nextActive.delete(input.id);

  const nextByChild = new Map(store.byChildSession);
  if (current.phase === 'running') {
    nextByChild.delete(current.childSession);
  }

  const cutoff = now - RETRY_WINDOW_MS;
  const nextRecent = [
    ...store.recent.filter((entry) => entry.settledAt >= cutoff),
    {
      id: current.id,
      parentSession: current.parentSession,
      agent: current.agent,
      chosenTier: current.chosenTier,
      promptTokens: current.promptTokens,
      settledAt: now,
    },
  ];

  const write = TelemetryWrite.Settle({
    settled: {
      id: current.id,
      childSession,
      status,
      durationMs,
      childSteps,
      toolErrors,
      parentRetried: 0,
      outcome,
    },
  });

  return [write, { active: nextActive, byChildSession: nextByChild, recent: nextRecent }];
}

export type TelemetryTracker = {
  readonly recordStart: (input: RecordRunInput) => Effect.Effect<void>;
  readonly attachChildSession: (input: {
    readonly childSession: string;
    readonly parentSession: string;
    readonly agent?: string | undefined;
  }) => Effect.Effect<void>;
  readonly recordChildEvent: (event: ChildSessionEvent) => Effect.Effect<void>;
  readonly recordEnd: (input: SettleRunInput) => Effect.Effect<void>;
};

export const noopTelemetryTracker: TelemetryTracker = {
  recordStart: () => Effect.void,
  attachChildSession: () => Effect.void,
  recordChildEvent: () => Effect.void,
  recordEnd: () => Effect.void,
};

export function makeTelemetryTracker(
  repo: TelemetryRepo,
  clock: () => number = Date.now,
): Effect.Effect<TelemetryTracker, never, Scope.Scope> {
  return Effect.gen(function* () {
    const storeRef = yield* Ref.make<TrackerStore>(emptyTrackerStore);
    const writeQueue = yield* Queue.dropping<TelemetryWrite, Cause.Done>(WRITE_QUEUE_CAPACITY);

    const consumer = yield* Stream.fromQueue(writeQueue).pipe(
      Stream.runForEach((write) => executeTelemetryWrite(repo, write).pipe(Effect.ignoreCause)),
      Effect.forkDetach,
    );

    yield* Effect.addFinalizer(() =>
      Queue.end(writeQueue).pipe(Effect.andThen(Fiber.await(consumer)), Effect.ignoreCause),
    );

    const enqueue = (write: TelemetryWrite) => Queue.offer(writeQueue, write).pipe(Effect.asVoid);

    return {
      recordStart: (input) =>
        Effect.gen(function* () {
          const writes = yield* Ref.modify(storeRef, (store) => startRunInStore(store, input, clock()));
          for (const write of writes) {
            yield* enqueue(write);
          }
        }),
      attachChildSession: (input) => Ref.update(storeRef, (store) => attachChildSessionInStore(store, input)),
      recordChildEvent: (event) => Ref.update(storeRef, (store) => applyChildEventInStore(store, event)),
      recordEnd: (input) =>
        Effect.gen(function* () {
          const write = yield* Ref.modify(storeRef, (store) => settleRunInStore(store, input, clock()));
          if (write) {
            yield* enqueue(write);
          }
        }),
    };
  });
}

export function openTelemetryTracker(filename: string, clock: () => number = Date.now) {
  return Effect.gen(function* () {
    const context = yield* Layer.build(telemetryLayer(filename));
    const repo = yield* Effect.provide(telemetryRepo, context);
    return yield* makeTelemetryTracker(repo, clock);
  });
}
